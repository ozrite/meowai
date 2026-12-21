//! MeowAI Stream Engine — launch planner for sparse MoE models larger than
//! usable memory.
//!
//! The Stream Engine does not replace the inference kernels; it turns the
//! installed llama.cpp runtime into a disk-streaming MoE engine with one
//! guarded, adaptive profile:
//!
//! * hot experts live in a unified-memory MoE cache (`--moe-cache-mib`) sized
//!   from a fraction of the memory left after the OS reserve;
//! * cold experts stay memory-mapped in the GGUF and are read on demand,
//!   bypassing the page cache via direct I/O (`LLAMA_MOE_CACHE_DIRECT_IO=1`)
//!   so they never evict hot weights or KV cache;
//! * KV cache is quantized (q4_0 on 16 GB class machines, q8_0 above 24 GB)
//!   which frees memory for more cached experts and longer context;
//! * Engram / per-layer embedding tables on Qwen4-class models are pinned to
//!   the host and read lazily (`--lazy-mode on`), never competing with the GPU;
//! * if the runtime lacks any required flag, or the streamed launch fails to
//!   start, the supervisor automatically falls back to the standard profile.
//!
//! Everything here is pure planning except [`probe_runtime`], which reads the
//! installed binary's `--help`, so the logic is unit-tested without hardware.

use std::{
    path::Path,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::fit::FitTier;

pub const STANDARD_MODE_LABEL: &str = "llama.cpp";
pub const STREAM_MODE_LABEL: &str = "MeowAI Stream";

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    /// Standard llama.cpp profile: GPU offload + automatic fit.
    #[default]
    Standard,
    /// Disk-streaming MoE profile with hot-expert cache and direct I/O.
    Stream,
}

impl EngineMode {
    pub fn as_str(self) -> &'static str {
        match self {
            EngineMode::Standard => "standard",
            EngineMode::Stream => "stream",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Standard => STANDARD_MODE_LABEL,
            EngineMode::Stream => STREAM_MODE_LABEL,
        }
    }
}

/// Feature flags discovered from `llama-server --help`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeCaps {
    pub fit: bool,
    pub flash_attn: bool,
    pub cpu_moe: bool,
    pub no_repack: bool,
    pub load_mode: bool,
    pub lazy_mode: bool,
    pub moe_cache: bool,
    pub moe_cache_prefetch: bool,
    pub override_tensor: bool,
    pub kv_cache_type: bool,
}

impl RuntimeCaps {
    pub fn from_help(help: &str) -> Self {
        let has = |needle: &str| help.contains(needle);
        Self {
            fit: has("--fit"),
            flash_attn: has("--flash-attn"),
            cpu_moe: has("--cpu-moe"),
            no_repack: has("--no-repack"),
            load_mode: has("--load-mode"),
            lazy_mode: has("--lazy-mode"),
            moe_cache: has("--moe-cache-mib"),
            moe_cache_prefetch: has("--moe-cache-prefetch"),
            override_tensor: has("--override-tensor"),
            kv_cache_type: has("--cache-type-k"),
        }
    }

    /// Everything the Stream profile needs before it is worth attempting.
    pub fn stream_ready(&self) -> bool {
        self.moe_cache
            && self.cpu_moe
            && self.no_repack
            && self.flash_attn
            && self.load_mode
            && self.lazy_mode
            && self.kv_cache_type
    }
}

/// Probe the installed runtime. Missing flags simply disable the Stream mode.
pub async fn probe_runtime(llama: &Path) -> RuntimeCaps {
    use tokio::process::Command;
    let fut = Command::new(llama).arg("--help").output();
    match tokio::time::timeout(Duration::from_secs(5), fut).await {
        Ok(Ok(out)) => {
            let text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            RuntimeCaps::from_help(&text)
        }
        _ => RuntimeCaps::default(),
    }
}

/// Everything the planner needs to decide how to launch one model.
#[derive(Clone, Debug)]
pub struct PlanInput {
    pub group_id: String,
    pub model_path: String,
    pub has_gpu: bool,
    pub is_moe: bool,
    pub tier: FitTier,
    /// Context chosen by the standard fit path.
    pub context_size: u32,
    /// Explicit per-load context override from the caller, if any.
    pub context_override: Option<u32>,
    /// Operator override of the stream context (MEOWAI_STREAM_CTX).
    pub stream_ctx_override: Option<u32>,
    /// Operator override of the MoE cache size in MiB (MEOWAI_STREAM_MIB).
    pub stream_cache_override_mib: Option<u32>,
    /// False when MEOWAI_STREAM=off disables the Stream profile.
    pub stream_enabled: bool,
    pub caps: RuntimeCaps,
    pub total_ram_bytes: u64,
    pub reserve_ram_mib: u64,
    /// FP16 KV bytes per token from GGUF metadata (0 when unknown).
    pub kv_bytes_per_token: u64,
    /// Trained context length from GGUF metadata.
    pub model_max_context: u32,
    pub arch: Option<String>,
    pub model_name: Option<String>,
    pub threads: u32,
    pub disk_ok: bool,
}

/// One concrete launch command produced by the planner.
#[derive(Clone, Debug)]
pub struct LaunchSpec {
    pub mode: EngineMode,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub context_size: u32,
    pub cache_mib: Option<u32>,
    pub streaming: bool,
    /// Human-readable one-line summary written to the log.
    pub summary: String,
}

impl LaunchSpec {
    pub fn has_arg_pair(&self, key: &str, value: &str) -> bool {
        self.args
            .windows(2)
            .any(|w| w[0] == key && w[1] == value)
    }

    pub fn has_flag(&self, flag: &str) -> bool {
        self.args.iter().any(|a| a == flag)
    }
}

/// Build the ordered list of launch attempts: Stream first when eligible,
/// then the standard llama.cpp profile as a guaranteed fallback.
pub fn plan_launch(i: &PlanInput, port: u16) -> Vec<LaunchSpec> {
    let mut specs = Vec::new();
    if let Some(stream) = stream_spec(i, port) {
        specs.push(stream);
    }
    specs.push(standard_spec(i, port));
    specs
}

fn standard_spec(i: &PlanInput, port: u16) -> LaunchSpec {
    let gpu_offload = i.has_gpu && i.tier != FitTier::TooBig;
    let ctx = i.context_size.max(256);
    let batch: u64 = if i.total_ram_bytes >= 16 * GIB { 2048 } else { 1024 };
    let ubatch = (batch / 4).max(128);
    let mut args = base_args(i, port, ctx, i.threads);
    args.extend(strs(&["--batch-size", &batch.to_string()]));
    args.extend(strs(&["--ubatch-size", &ubatch.to_string()]));
    if gpu_offload {
        args.extend(strs(&[
            "--gpu-layers",
            "auto",
            "--fit",
            "on",
            "--fit-target",
            &i.reserve_ram_mib.max(512).to_string(),
            "--fit-ctx",
            &ctx.min(4096).to_string(),
        ]));
    } else {
        args.extend(strs(&["--gpu-layers", "0", "--fit", "off"]));
    }
    LaunchSpec {
        mode: EngineMode::Standard,
        args,
        envs: Vec::new(),
        context_size: ctx,
        cache_mib: None,
        streaming: false,
        summary: format!(
            "standard profile ({} ctx, {}, ffp16 KV)",
            ctx,
            if gpu_offload { "auto GPU layers + fit" } else { "CPU layers" }
        ),
    }
}

fn stream_spec(i: &PlanInput, port: u16) -> Option<LaunchSpec> {
    if !i.stream_enabled || !i.caps.stream_ready() || !i.is_moe || !i.has_gpu {
        return None;
    }
    // Only streamed MoE models need this profile; fully-fitting ones stay fast
    // on the standard path, and models that don't fit the disk can't stream.
    if i.tier != FitTier::Offload || !i.disk_ok {
        return None;
    }

    let reserve_bytes = i.reserve_ram_mib.max(1024) * MIB;
    let usable = i.total_ram_bytes.saturating_sub(reserve_bytes).max(GIB / 2);

    // Hot-expert cache: up to a third of usable memory, capped so the KV cache
    // and compute buffers always have room. 16 GB class -> ~4.7 GB.
    let auto_cache_mib = (usable / 3 / MIB).clamp(1024, 6144) as u32;
    let cache_mib = i
        .stream_cache_override_mib
        .map(|m| m.clamp(512, 16_384))
        .unwrap_or(auto_cache_mib);

    // Quantized KV: q8_0 above 24 GB of RAM, q4_0 on tighter machines.
    let kv_type = if i.total_ram_bytes >= 24 * GIB { "q8_0" } else { "q4_0" };
    let kv_factor = if kv_type == "q8_0" { 0.55 } else { 0.30 };

    let model_max = if i.model_max_context > 0 {
        i.model_max_context.clamp(512, 1_048_576)
    } else {
        32_768
    };
    // Default context window by machine class. The KV cache is quantized and
    // the Stream plan caps the final value by the KV memory budget below, so
    // these defaults stay big enough for real work (long chats, docs, code)
    // instead of starving the model at 8K.
    let default_cap: u32 = if i.total_ram_bytes >= 48 * GIB {
        131_072
    } else if i.total_ram_bytes >= 24 * GIB {
        65_536
    } else {
        32_768
    };
    let desired = i
        .context_override
        .or(i.stream_ctx_override)
        .unwrap_or(default_cap);
    // Keep the quantized KV cache within ~1/6 of usable memory.
    let per_token = ((i.kv_bytes_per_token as f64 * kv_factor).ceil() as u64).max(1024);
    let ctx_by_kv = (usable / 6 / per_token).max(256) as u32;
    let floor: u32 = model_max.min(2048);
    let ctx = desired.min(model_max).min(ctx_by_kv).max(floor);

    let mut args = base_args(i, port, ctx, i.threads);
    args.extend(strs(&[
        "--batch-size",
        "1024",
        "--ubatch-size",
        "512",
        // All layers on GPU/Metal; experts are routed through the MoE cache.
        "--gpu-layers",
        "99",
        "--fit",
        "off",
        "--flash-attn",
        "on",
        // Keep every expert weight on the host side so it can live in the
        // unified-memory MoE cache or be streamed from SSD on demand.
        "--cpu-moe",
        "--no-repack",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--moe-cache-mib",
        &cache_mib.to_string(),
        "--moe-cache-cpu-share",
        "0",
        "--cache-type-k",
        kv_type,
        "--cache-type-v",
        kv_type,
    ]));
    let mut notes = vec![format!("MoE cache {cache_mib} MiB"), format!("{kv_type} KV"), format!("ctx {ctx}")];
    if i.caps.moe_cache_prefetch {
        args.push("--moe-cache-prefetch".to_string());
        notes.push("next-expert prefetch".to_string());
    }
    let is_engram_model = is_engram_model(i);
    if is_engram_model && i.caps.override_tensor {
        // Pin per-layer (Engram) embedding tables to the host so they stay
        // lazily mmap'd from SSD and never occupy Metal workspace.
        args.extend(strs(&["--override-tensor", "per_layer_token_embd=CPU"]));
        notes.push("Engram lazy host tables".to_string());
    }
    notes.push("direct I/O".to_string());

    Some(LaunchSpec {
        mode: EngineMode::Stream,
        args,
        envs: vec![("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), "1".to_string())],
        context_size: ctx,
        cache_mib: Some(cache_mib),
        streaming: true,
        summary: format!("stream profile ({})", notes.join(" · ")),
    })
}

fn base_args(i: &PlanInput, port: u16, ctx: u32, threads: u32) -> Vec<String> {
    let mut args = strs(&[
        "--model",
        &i.model_path,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--alias",
        &i.group_id,
        "--ctx-size",
        &ctx.to_string(),
        "--threads",
        &threads.clamp(1, 32).to_string(),
        "--parallel",
        "1",
        "--jinja",
        "--no-webui",
        "--metrics",
    ]);
    args.shrink_to_fit();
    args
}

fn is_engram_model(i: &PlanInput) -> bool {
    let hay = |s: &str| s.to_ascii_lowercase();
    let fields = [
        i.arch.as_deref().map(hay),
        i.model_name.as_deref().map(hay),
        Some(hay(&i.model_path)),
    ];
    fields
        .into_iter()
        .flatten()
        .any(|s| s.contains("qwen4") || s.contains("engram"))
}

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELP: &str = "--fit [on|off] --flash-attn [on|off|auto] --cpu-moe --no-repack --load-mode MODE --lazy-mode MODE --moe-cache-mib N --moe-cache-cpu-share F --override-tensor PATTERN=BUFFER --cache-type-k TYPE --moe-cache-prefetch";

    fn caps() -> RuntimeCaps {
        RuntimeCaps::from_help(HELP)
    }

    fn base() -> PlanInput {
        PlanInput {
            group_id: "grp_test".into(),
            model_path: "/models/qwen4-35b/Qwen4-35B-A3B-IQ2_XXS.gguf".into(),
            has_gpu: true,
            is_moe: true,
            tier: FitTier::Offload,
            context_size: 4096,
            context_override: None,
            stream_ctx_override: None,
            stream_cache_override_mib: None,
            stream_enabled: true,
            caps: caps(),
            total_ram_bytes: 16 * GIB,
            reserve_ram_mib: 2048,
            kv_bytes_per_token: 65_536,
            model_max_context: 262_144,
            arch: Some("qwen4moe".into()),
            model_name: Some("Qwen4-35B-A3B-IQ2_XXS".into()),
            threads: 8,
            disk_ok: true,
        }
    }

    #[test]
    fn caps_detect_stream_flags() {
        let c = caps();
        assert!(c.stream_ready());
        assert!(c.moe_cache_prefetch);
        assert!(c.fit);
        let old = RuntimeCaps::from_help("--fit --flash-attn --cpu-moe --moe-cache-mib");
        assert!(!old.stream_ready());
    }

    #[test]
    fn offload_moe_16gb_plans_stream_then_standard() {
        let specs = plan_launch(&base(), 18999);
        assert_eq!(specs.len(), 2);
        let s = &specs[0];
        assert_eq!(s.mode, EngineMode::Stream);
        assert!(s.streaming);
        assert_eq!(s.context_size, 32_768);
        // 16 GiB - 2 GiB reserve = 14 GiB usable; /3 = ~4778 MiB cache.
        assert_eq!(s.cache_mib, Some(4778));
        for (k, v) in [
            ("--fit", "off"),
            ("--gpu-layers", "99"),
            ("--flash-attn", "on"),
            ("--load-mode", "mmap"),
            ("--lazy-mode", "on"),
            ("--moe-cache-mib", "4778"),
            ("--moe-cache-cpu-share", "0"),
            ("--cache-type-k", "q4_0"),
            ("--cache-type-v", "q4_0"),
            ("--ctx-size", "32768"),
            ("--batch-size", "1024"),
            ("--ubatch-size", "512"),
            ("--override-tensor", "per_layer_token_embd=CPU"),
        ] {
            assert!(s.has_arg_pair(k, v), "missing {k} {v}: {:?}", s.args);
        }
        for f in ["--cpu-moe", "--no-repack", "--moe-cache-prefetch", "--jinja", "--no-webui", "--metrics"] {
            assert!(s.has_flag(f), "missing {f}");
        }
        assert_eq!(s.envs, vec![("LLAMA_MOE_CACHE_DIRECT_IO".to_string(), "1".to_string())]);
        assert!(s.summary.contains("MoE cache 4778 MiB"));
        let std = &specs[1];
        assert_eq!(std.mode, EngineMode::Standard);
        assert!(std.has_arg_pair("--gpu-layers", "auto"));
        assert!(std.has_arg_pair("--fit", "on"));
        assert_eq!(std.context_size, 4096);
    }

    #[test]
    fn dense_and_fitting_models_stay_standard() {
        let mut i = base();
        i.is_moe = false;
        assert_eq!(plan_launch(&i, 18999).len(), 1);
        let mut i = base();
        i.tier = FitTier::Good;
        assert_eq!(plan_launch(&i, 18999).len(), 1);
        let mut i = base();
        i.disk_ok = false;
        assert_eq!(plan_launch(&i, 18999).len(), 1);
        let mut i = base();
        i.has_gpu = false;
        let specs = plan_launch(&i, 18999);
        assert_eq!(specs.len(), 1);
        assert!(specs[0].has_arg_pair("--gpu-layers", "0"));
    }

    #[test]
    fn stream_can_be_disabled_or_unavailable() {
        let mut i = base();
        i.stream_enabled = false;
        assert_eq!(plan_launch(&i, 18999).len(), 1);
        let mut i = base();
        i.caps = RuntimeCaps::from_help("--fit --flash-attn");
        assert_eq!(plan_launch(&i, 18999).len(), 1);
    }

    #[test]
    fn stream_respects_context_and_cache_overrides() {
        let mut i = base();
        i.context_override = Some(32768);
        i.model_max_context = 16_384;
        i.stream_cache_override_mib = Some(3072);
        let specs = plan_launch(&i, 18999);
        let s = &specs[0];
        assert_eq!(s.context_size, 16_384); // clamped to trained context
        assert_eq!(s.cache_mib, Some(3072));
        let mut i = base();
        i.stream_ctx_override = Some(4096);
        assert_eq!(plan_launch(&i, 18999)[0].context_size, 4096);
        let mut i = base();
        i.stream_cache_override_mib = Some(64);
        assert_eq!(plan_launch(&i, 18999)[0].cache_mib, Some(512)); // floor
    }

    #[test]
    fn mid_range_machines_get_64k_context() {
        let mut i = base();
        i.total_ram_bytes = 32 * GIB;
        let s = &plan_launch(&i, 18999)[0];
        assert_eq!(s.context_size, 65_536);
        assert!(s.has_arg_pair("--ctx-size", "65536"));
    }

    #[test]
    fn larger_machines_use_q8_kv_and_bigger_context() {
        let mut i = base();
        i.total_ram_bytes = 48 * GIB;
        i.reserve_ram_mib = 4096;
        let specs = plan_launch(&i, 18999);
        let s = &specs[0];
        assert!(s.has_arg_pair("--cache-type-k", "q8_0"));
        assert!(s.has_arg_pair("--cache-type-v", "q8_0"));
        assert_eq!(s.context_size, 131_072);
        assert_eq!(s.cache_mib, Some(6144)); // capped
    }

    #[test]
    fn kv_budget_caps_context_on_tight_memory() {
        let mut i = base();
        i.kv_bytes_per_token = 1024 * 1024; // heavy KV: 0.3 MiB q4_0 per token
        let s = &plan_launch(&i, 18999)[0];
        // usable 14 GiB / 6 = 2.5 GiB KV budget; per token 0.3 MiB -> ~7964
        // tokens, strictly below the 32768 default but above the 2048 floor.
        assert!(s.context_size < 32_768 && s.context_size > 2048, "ctx {}", s.context_size);
    }

    #[test]
    fn explicit_context_override_is_capped_by_kv_budget() {
        let mut i = base();
        i.context_override = Some(65_536);
        let s = &plan_launch(&i, 18999)[0];
        // Qwen4-class KV (64 KiB/token FP16 * 0.30 q4_0 = ~19.2 KiB/token):
        // 14 GiB / 6 KV budget easily holds 65,536 tokens, so the override wins.
        assert_eq!(s.context_size, 65_536);
        i.context_override = Some(1_000_000);
        let s = &plan_launch(&i, 18999)[0];
        assert!(s.context_size <= 1_000_000 && s.context_size >= 65_536, "ctx {}", s.context_size);
    }

    #[test]
    fn dense_model_names_skip_engram_override() {
        let mut i = base();
        i.arch = Some("llama".into());
        i.model_name = Some("Llama-3-8B".into());
        i.model_path = "/models/llama-8b.gguf".into();
        let s = &plan_launch(&i, 18999)[0];
        assert!(!s.has_flag("--override-tensor"));
        // ...and no prefetch when the runtime lacks it.
        let mut i = base();
        i.caps.moe_cache_prefetch = false;
        let s = &plan_launch(&i, 18999)[0];
        assert!(!s.has_flag("--moe-cache-prefetch"));
    }
}
