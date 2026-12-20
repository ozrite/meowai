//! Plan-first Fit Engine.
//!
//! Before anything is loaded or downloaded, MeowAI estimates whether a model can
//! live fully in GPU memory, needs a RAM/VRAM hybrid, requires disk streaming,
//! or simply cannot fit. Estimates deliberately leave headroom for the OS and
//! your other work, and are conservative when metadata is missing.

use serde::{Deserialize, Serialize};

use crate::{gguf::GgufInfo, hardware::HardwareSnapshot};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FitTier {
    /// Fits comfortably and can run fully accelerated.
    Great,
    /// Fits with offload/tight headroom or a reduced context.
    Good,
    /// Weights exceed usable memory; only viable by streaming/offloading from SSD.
    Offload,
    /// Does not fit in RAM/VRAM and there is not enough free disk.
    TooBig,
}

impl FitTier {
    pub fn label(&self) -> &'static str {
        match self {
            FitTier::Great => "Runs great",
            FitTier::Good => "Runs with offload",
            FitTier::Offload => "Disk-stream only",
            FitTier::TooBig => "Too big",
        }
    }
    pub fn rank(&self) -> u8 {
        match self {
            FitTier::Great => 0,
            FitTier::Good => 1,
            FitTier::Offload => 2,
            FitTier::TooBig => 3,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FitEstimate {
    pub tier: FitTier,
    pub label: String,
    pub headline: String,
    pub detail: String,
    /// How the estimate was produced: "gguf-metadata" or "file-size-heuristic".
    pub basis: String,
    pub estimated: bool,
    pub is_moe: bool,
    pub disk_streaming: bool,
    pub fully_on_gpu: bool,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub overhead_bytes: u64,
    pub memory_budget_bytes: u64,
    pub gpu_budget_bytes: u64,
    pub recommended_context: u32,
    /// `-1` = let llama.cpp auto-fit, `0` = CPU only, `999` = all layers on GPU.
    pub recommended_gpu_layers: i32,
    pub disk_space_needed_bytes: u64,
    pub available_disk_bytes: u64,
    pub available_ram_bytes: u64,
}

pub struct FitInput<'a> {
    pub size_bytes: u64,
    pub gguf: Option<&'a GgufInfo>,
    pub likely_moe: bool,
    pub already_on_disk: bool,
    pub hardware: &'a HardwareSnapshot,
    pub reserve_ram_mib: u64,
}

const CONTEXT_CANDIDATES: [u32; 7] = [32768, 16384, 8192, 4096, 3072, 2048, 1024];

pub fn estimate(input: FitInput<'_>) -> FitEstimate {
    let hw = input.hardware;
    let total_ram = hw.total_ram_bytes;
    let reserve = (input.reserve_ram_mib.saturating_mul(MIB)).min(total_ram / 3);
    // Use currently available memory, but do not let transient cache pressure
    // collapse the budget; the kernel reclaims inactive pages under load.
    let usable_ram = total_ram
        .saturating_sub(reserve)
        .min(hw.available_ram_bytes.saturating_add(total_ram / 5))
        .saturating_sub(total_ram / 20)
        .max(total_ram / 8);
    let overhead = 640 * MIB;

    let is_moe = input.gguf.map(|g| g.is_moe).unwrap_or(input.likely_moe);
    let (kv_per_token, shape_basis) = match input.gguf {
        Some(g) if g.kv_estimated_from_shape && g.kv_bytes_per_token > 0 => {
            (g.kv_bytes_per_token, true)
        }
        _ => (crate::gguf::heuristic_kv_per_token(input.size_bytes), false),
    };
    let max_context = input
        .gguf
        .and_then(|g| g.context_length)
        .unwrap_or(32768)
        .max(512);
    let ctx_cap = max_context.min(32768);
    let weights = input.size_bytes;

    let disk_need = if input.already_on_disk {
        0
    } else {
        weights.saturating_add(GIB)
    };
    let disk_ok = hw.disk_free_bytes >= disk_need.saturating_add(512 * MIB);

    let gpu = hw.gpus.iter().find(|g| g.backend != "cpu");
    let vram_free = gpu.and_then(|g| g.vram_free_bytes);
    let vram_total = gpu.and_then(|g| g.vram_total_bytes);

    // ---- CPU-only path -----------------------------------------------------
    if gpu.is_none() {
        let budget = usable_ram;
        let chosen = choose_context(
            weights,
            kv_per_token,
            overhead,
            budget,
            max_context,
            ctx_cap,
            1.0,
        );
        let (tier, ctx, detail_extra) = match chosen {
            Some((ctx, comfortable)) if comfortable => {
                (FitTier::Great, ctx, "Fits in system RAM; CPU inference.")
            }
            Some((ctx, _)) => (
                FitTier::Good,
                ctx,
                "Fits in RAM at a reduced context; CPU inference.",
            ),
            None if weights.saturating_add(overhead) <= budget / 2 && disk_ok => (
                FitTier::Offload,
                max_context.min(2048),
                "Only the mapped file subset fits in RAM; disk paging will be slow.",
            ),
            None if disk_ok => (
                FitTier::Offload,
                max_context.min(2048),
                "Streams from SSD; expect slow token generation.",
            ),
            None => (
                FitTier::TooBig,
                max_context.min(2048),
                "Not enough RAM or free disk space for this file.",
            ),
        };
        let kv = kv_per_token.saturating_mul(ctx as u64);
        let disk_streaming = matches!(tier, FitTier::Offload);
        return finish(FinishArgs {
            tier,
            ctx,
            ctx_cap,
            max_context,
            weights,
            kv,
            kv_per_token,
            overhead,
            budget,
            gpu_budget: 0,
            disk_need,
            hw,
            is_moe,
            disk_streaming,
            fully_on_gpu: false,
            gpu_layers: match tier {
                FitTier::Great | FitTier::Good => 0,
                _ => -1,
            },
            shape_basis,
            basis_extra: detail_extra,
            scratch_multiplier: 1.0,
        });
    }

    // ---- Discrete GPU path -------------------------------------------------
    if let Some(vram_free) = vram_free {
        // Leave the fit target margin (1 GiB) described by llama.cpp --fit.
        let vram_budget = vram_free
            .saturating_sub(1024 * MIB)
            .max(vram_free * 3 / 4)
            .min(vram_total.unwrap_or(vram_free).saturating_mul(92) / 100)
            .max(512 * MIB);

        let gpu_ctx = choose_context(
            weights,
            kv_per_token,
            overhead,
            vram_budget,
            max_context,
            ctx_cap,
            1.0,
        );
        if let Some((ctx, comfortable)) = gpu_ctx {
            let kv = kv_per_token.saturating_mul(ctx as u64);
            let tier = if comfortable {
                FitTier::Great
            } else {
                FitTier::Good
            };
            let extra = if comfortable {
                "Weights and KV cache fit fully in GPU memory."
            } else {
                "Fits in GPU memory at a reduced context."
            };
            return finish(FinishArgs {
                tier,
                ctx,
                ctx_cap,
                max_context,
                weights,
                kv,
                kv_per_token,
                overhead,
                budget: vram_budget,
                gpu_budget: vram_budget,
                disk_need,
                hw,
                is_moe,
                disk_streaming: false,
                fully_on_gpu: true,
                gpu_layers: 999,
                shape_basis,
                basis_extra: extra,
                scratch_multiplier: 1.0,
            });
        }

        // Hybrid: some layers on GPU, remainder in CPU RAM.
        let combined = vram_budget.saturating_add(usable_ram.saturating_mul(9) / 10);
        let hybrid_ctx = choose_context(
            weights,
            kv_per_token,
            overhead,
            combined,
            max_context,
            max_context.min(8192),
            1.0,
        );
        if let Some((ctx, _)) = hybrid_ctx {
            let kv = kv_per_token.saturating_mul(ctx as u64);
            let layers = input.gguf.and_then(|g| g.block_count).unwrap_or(32).max(1);
            let bytes_per_layer = weights / layers as u64;
            let gpu_payload = vram_budget
                .saturating_sub(kv.min(vram_budget / 3))
                .saturating_sub(256 * MIB);
            let gpu_layers = gpu_payload
                .checked_div(bytes_per_layer)
                .map_or(0, |n| n.min(layers as u64) as i32);
            return finish(FinishArgs {
                tier: FitTier::Good,
                ctx,
                ctx_cap,
                max_context,
                weights,
                kv,
                kv_per_token,
                overhead,
                budget: combined,
                gpu_budget: vram_budget,
                disk_need,
                hw,
                is_moe,
                disk_streaming: false,
                fully_on_gpu: false,
                gpu_layers,
                shape_basis,
                basis_extra: "Hybrid GPU + CPU RAM placement; partial layer offload.",
                scratch_multiplier: 1.0,
            });
        }
    }

    // ---- Unified memory path (Apple Silicon) or RAM fallback --------------
    let budget = usable_ram;
    let chosen = choose_context(
        weights,
        kv_per_token,
        overhead,
        budget,
        max_context,
        ctx_cap,
        1.0,
    );
    let (tier, ctx, streaming, extra, gpu_layers) = match chosen {
        Some((ctx, comfortable)) if comfortable => (
            FitTier::Great,
            ctx,
            false,
            "Weights and KV cache fit in your usable unified memory budget.",
            999,
        ),
        Some((ctx, _)) => (
            FitTier::Good,
            ctx,
            false,
            "Fits in unified memory at a reduced context; near the practical limit.",
            -1,
        ),
        None if disk_ok => (
            FitTier::Offload,
            max_context.min(4096),
            true,
            if is_moe {
                "Exceeds usable memory. MoE experts stream between RAM and SSD: MeowAI Stream keeps hot experts in a GPU-accessible MoE cache, reads cold experts + Engram tables on demand with direct I/O, and quantizes the KV cache. Expect slower generation than a fully resident model."
            } else {
                "Exceeds usable memory. Weights will page from SSD; expect very slow generation."
            },
            -1,
        ),
        None => (
            FitTier::TooBig,
            max_context.min(2048),
            false,
            "Exceeds usable memory and there is not enough free disk space to keep the model.",
            -1,
        ),
    };
    let kv = kv_per_token.saturating_mul(ctx as u64);
    finish(FinishArgs {
        tier,
        ctx,
        ctx_cap,
        max_context,
        weights,
        kv,
        kv_per_token,
        overhead,
        budget,
        gpu_budget: 0,
        disk_need,
        hw,
        is_moe,
        disk_streaming: streaming,
        fully_on_gpu: !streaming && gpu_layers == 999 && gpu.is_some(),
        gpu_layers,
        shape_basis,
        basis_extra: extra,
        scratch_multiplier: 1.0,
    })
}

struct FinishArgs<'a> {
    tier: FitTier,
    ctx: u32,
    ctx_cap: u32,
    max_context: u32,
    weights: u64,
    kv: u64,
    kv_per_token: u64,
    overhead: u64,
    budget: u64,
    gpu_budget: u64,
    disk_need: u64,
    hw: &'a HardwareSnapshot,
    is_moe: bool,
    disk_streaming: bool,
    fully_on_gpu: bool,
    gpu_layers: i32,
    shape_basis: bool,
    basis_extra: &'static str,
    scratch_multiplier: f64,
}

fn finish(a: FinishArgs<'_>) -> FitEstimate {
    let _ = a.kv_per_token;
    let _ = a.scratch_multiplier;
    let _ = a.ctx_cap;
    let _ = a.max_context;
    let label = a.tier.label().to_string();
    let headline = match a.tier {
        FitTier::Great => "Fits comfortably".to_string(),
        FitTier::Good => "Fits with trade-offs".to_string(),
        FitTier::Offload => "Needs disk streaming".to_string(),
        FitTier::TooBig => "Won't fit on this machine".to_string(),
    };
    let basis = if a.shape_basis {
        "gguf-metadata".to_string()
    } else {
        "file-size-heuristic".to_string()
    };
    let detail = format!(
        "{} Weights {} + KV {} at {} context + working memory {} vs budget {}. {}",
        basis,
        fmt_bytes(a.weights),
        fmt_bytes(a.kv),
        fmt_context(a.ctx),
        fmt_bytes(a.overhead),
        fmt_bytes(a.budget),
        a.basis_extra
    );
    FitEstimate {
        tier: a.tier,
        label,
        headline,
        detail,
        basis,
        estimated: !a.shape_basis,
        is_moe: a.is_moe,
        disk_streaming: a.disk_streaming,
        fully_on_gpu: a.fully_on_gpu,
        weights_bytes: a.weights,
        kv_bytes: a.kv,
        overhead_bytes: a.overhead,
        memory_budget_bytes: a.budget,
        gpu_budget_bytes: a.gpu_budget,
        recommended_context: a.ctx,
        recommended_gpu_layers: a.gpu_layers,
        disk_space_needed_bytes: a.disk_need,
        available_disk_bytes: a.hw.disk_free_bytes,
        available_ram_bytes: a.hw.available_ram_bytes,
    }
}

fn choose_context(
    weights: u64,
    kv_per_token: u64,
    overhead: u64,
    budget: u64,
    max_context: u32,
    cap: u32,
    factor: f64,
) -> Option<(u32, bool)> {
    let base = (weights as f64 + overhead as f64) * factor;
    let budget_f = budget as f64;
    if base > budget_f {
        return None;
    }
    let fitted_cap = cap.min(max_context).max(512);
    let mut candidates: Vec<u32> = CONTEXT_CANDIDATES
        .iter()
        .copied()
        .filter(|c| *c <= fitted_cap)
        .collect();
    candidates.push(fitted_cap);
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    candidates.dedup();
    let mut best_fit: Option<u32> = None;
    for ctx in candidates {
        let need = base + kv_per_token as f64 * ctx as f64;
        if need <= budget_f {
            // Comfortable means we also keep 10% headroom.
            let comfortable = need <= budget_f * 0.9;
            if comfortable {
                return Some((ctx, true));
            }
            if best_fit.is_none() {
                best_fit = Some(ctx);
            }
        }
    }
    best_fit.map(|c| (c, false))
}

pub fn fmt_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} {}", bytes, UNITS[unit])
    } else if value >= 100.0 {
        format!("{:.0} {}", value, UNITS[unit])
    } else if value >= 10.0 {
        format!("{:.1} {}", value, UNITS[unit])
    } else {
        format!("{:.2} {}", value, UNITS[unit])
    }
}

fn fmt_context(ctx: u32) -> String {
    if ctx >= 1024 {
        format!("{}K", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuInfo;

    const GB: u64 = 1024 * 1024 * 1024;

    fn hw(
        total_ram_gb: u64,
        available_gb: u64,
        disk_free_gb: u64,
        unified: bool,
        vram_gb: Option<u64>,
    ) -> HardwareSnapshot {
        let gpus = match vram_gb {
            Some(v) => vec![GpuInfo {
                name: "Test GPU".into(),
                backend: "cuda".into(),
                unified_memory: false,
                vram_total_bytes: Some(v * GB),
                vram_free_bytes: Some(v * GB),
            }],
            None if unified => vec![GpuInfo {
                name: "Apple M3".into(),
                backend: "metal".into(),
                unified_memory: true,
                vram_total_bytes: None,
                vram_free_bytes: None,
            }],
            None => vec![GpuInfo {
                name: "CPU".into(),
                backend: "cpu".into(),
                unified_memory: false,
                vram_total_bytes: None,
                vram_free_bytes: None,
            }],
        };
        HardwareSnapshot {
            os: "test".into(),
            arch: "test".into(),
            cpu_name: "Test CPU".into(),
            physical_cores: 4,
            logical_cores: 8,
            total_ram_bytes: total_ram_gb * GB,
            available_ram_bytes: available_gb * GB,
            unified_memory: unified,
            gpus,
            disk_total_bytes: 1000 * GB,
            disk_free_bytes: disk_free_gb * GB,
            home_disk_free_bytes: disk_free_gb * GB,
            memory_pressure_level: Some(1),
            swap_used_bytes: 0,
            swap_total_bytes: 0,
            captured_at: 0,
        }
    }

    fn gguf(layers: u32, moe: bool, ctx: u32, kv_per_token: u64) -> GgufInfo {
        GgufInfo {
            architecture: Some("test".into()),
            context_length: Some(ctx),
            block_count: Some(layers),
            kv_bytes_per_token: kv_per_token,
            kv_estimated_from_shape: true,
            expert_count: if moe { Some(128) } else { None },
            is_moe: moe,
            ..Default::default()
        }
    }

    #[test]
    fn small_model_great_on_16gb_unified() {
        let h = hw(16, 10, 200, true, None);
        let g = gguf(24, false, 32768, 32 * 1024);
        let f = estimate(FitInput {
            size_bytes: 3 * GB,
            gguf: Some(&g),
            likely_moe: false,
            already_on_disk: false,
            hardware: &h,
            reserve_ram_mib: 2048,
        });
        assert_eq!(f.tier, FitTier::Great);
        assert_eq!(f.recommended_context, 32768);
        assert_eq!(f.recommended_gpu_layers, 999);
    }

    #[test]
    fn huge_moe_needs_disk_offload() {
        let h = hw(16, 10, 240, true, None);
        let g = gguf(60, true, 262144, 512 * 1024);
        let f = estimate(FitInput {
            size_bytes: 23 * GB,
            gguf: Some(&g),
            likely_moe: true,
            already_on_disk: false,
            hardware: &h,
            reserve_ram_mib: 2048,
        });
        assert_eq!(f.tier, FitTier::Offload);
        assert!(f.disk_streaming);
    }

    #[test]
    fn giant_model_too_big_for_disk() {
        let h = hw(16, 10, 100, true, None);
        let f = estimate(FitInput {
            size_bytes: 500 * GB,
            gguf: None,
            likely_moe: true,
            already_on_disk: false,
            hardware: &h,
            reserve_ram_mib: 2048,
        });
        assert_eq!(f.tier, FitTier::TooBig);
    }

    #[test]
    fn discrete_gpu_fits_great() {
        let h = hw(64, 40, 500, false, Some(16));
        let g = gguf(40, true, 32768, 128 * 1024);
        let f = estimate(FitInput {
            size_bytes: 6 * GB,
            gguf: Some(&g),
            likely_moe: true,
            already_on_disk: false,
            hardware: &h,
            reserve_ram_mib: 2048,
        });
        assert_eq!(f.tier, FitTier::Great);
        assert!(f.fully_on_gpu);
    }

    #[test]
    fn discrete_gpu_hybrid() {
        let h = hw(32, 20, 500, false, Some(8));
        let g = gguf(40, true, 32768, 128 * 1024);
        let f = estimate(FitInput {
            size_bytes: 18 * GB,
            gguf: Some(&g),
            likely_moe: true,
            already_on_disk: false,
            hardware: &h,
            reserve_ram_mib: 2048,
        });
        assert_eq!(f.tier, FitTier::Good);
        assert!(!f.fully_on_gpu);
        assert!(f.recommended_gpu_layers > 0);
    }
}
