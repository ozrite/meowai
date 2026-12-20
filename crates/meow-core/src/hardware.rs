use std::{
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use sysinfo::{Disks, System};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub unified_memory: bool,
    pub vram_total_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareSnapshot {
    pub os: String,
    pub arch: String,
    pub cpu_name: String,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub unified_memory: bool,
    pub gpus: Vec<GpuInfo>,
    pub disk_total_bytes: u64,
    pub disk_free_bytes: u64,
    pub home_disk_free_bytes: u64,
    pub captured_at: i64,
    /// macOS memory-pressure level: 1 = normal, 2 = warning, 4 = critical.
    #[serde(default)]
    pub memory_pressure_level: Option<u8>,
    #[serde(default)]
    pub swap_used_bytes: u64,
    #[serde(default)]
    pub swap_total_bytes: u64,
}

pub fn capture(home: &Path) -> HardwareSnapshot {
    let sys = System::new_with_specifics(
        sysinfo::RefreshKind::nothing()
            .with_memory(sysinfo::MemoryRefreshKind::everything())
            .with_cpu(sysinfo::CpuRefreshKind::everything()),
    );
    let total_ram = sys.total_memory(); // bytes since sysinfo 0.30
    let available_ram = available_ram(&sys, total_ram);
    let logical = sys.cpus().len().max(1) as u32;
    let cpu_name = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".to_string());
    let physical = sys.physical_core_count().unwrap_or(logical as usize) as u32;
    let gpus = detect_gpus();
    let unified = gpus.iter().any(|g| g.unified_memory)
        || (cfg!(target_os = "macos") && cfg!(target_arch = "aarch64"));

    let (disk_total, disk_free) = disk_for_path(home);
    let (swap_used, swap_total) = (sys.used_swap(), sys.total_swap());
    let pressure = memory_pressure_level();
    HardwareSnapshot {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_name,
        physical_cores: physical.max(1),
        logical_cores: logical.max(1),
        total_ram_bytes: total_ram,
        available_ram_bytes: available_ram.min(total_ram),
        unified_memory: unified,
        gpus,
        disk_total_bytes: disk_total,
        disk_free_bytes: disk_free,
        home_disk_free_bytes: disk_free,
        captured_at: now_secs(),
        memory_pressure_level: pressure,
        swap_used_bytes: swap_used,
        swap_total_bytes: swap_total,
    }
}

/// Refresh only volatile fields (free RAM and disk).
pub fn refresh(snapshot: &HardwareSnapshot, home: &Path) -> HardwareSnapshot {
    let mut out = snapshot.clone();
    let sys = System::new_with_specifics(
        sysinfo::RefreshKind::nothing().with_memory(sysinfo::MemoryRefreshKind::everything()),
    );
    out.total_ram_bytes = sys.total_memory();
    out.available_ram_bytes = available_ram(&sys, out.total_ram_bytes);
    let (disk_total, disk_free) = disk_for_path(home);
    out.disk_total_bytes = disk_total;
    out.disk_free_bytes = disk_free;
    out.home_disk_free_bytes = disk_free;
    out.captured_at = now_secs();
    out.swap_used_bytes = sys.used_swap();
    out.swap_total_bytes = sys.total_swap();
    out.memory_pressure_level = memory_pressure_level();
    out
}

/// Kernel-reported memory pressure on macOS (1 normal, 2 warning, 4 critical).
#[cfg(target_os = "macos")]
fn memory_pressure_level() -> Option<u8> {
    let out = Command::new("sysctl")
        .args(["-n", "kern.memorystatus_vm_pressure_level"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<u8>().ok()
}

#[cfg(not(target_os = "macos"))]
fn memory_pressure_level() -> Option<u8> {
    None
}

/// Available memory, with a macOS `vm_stat` fallback when sysinfo reports
/// zero or an implausibly small figure (observed intermittently on Apple Silicon).
fn available_ram(sys: &System, total: u64) -> u64 {
    let reported = sys.available_memory().min(total);
    if cfg!(target_os = "macos") && reported < total / 20 {
        if let Some(fallback) = macos_available_memory() {
            return fallback.min(total);
        }
    }
    reported
}

#[cfg(target_os = "macos")]
fn macos_available_memory() -> Option<u64> {
    let out = Command::new("vm_stat").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let page_size = text
        .lines()
        .next()
        .and_then(|line| line.split("page size of ").nth(1))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse::<u64>().ok())?;
    let mut pages = 0u64;
    for line in text.lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim();
        if matches!(
            name,
            "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable"
        ) {
            let digits: String = value.chars().filter(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u64>() {
                pages = pages.saturating_add(n);
            }
        }
    }
    (pages > 0).then(|| pages.saturating_mul(page_size))
}

#[cfg(not(target_os = "macos"))]
fn macos_available_memory() -> Option<u64> {
    None
}

fn disk_for_path(path: &Path) -> (u64, u64) {
    let disks = Disks::new_with_refreshed_list();
    let mut best: Option<(usize, u64, u64)> = None;
    for disk in disks.list() {
        let mount = disk.mount_point();
        if path.starts_with(mount) {
            let len = mount.as_os_str().len();
            if best.map(|(l, _, _)| len > l).unwrap_or(true) {
                best = Some((len, disk.total_space(), disk.available_space()));
            }
        }
    }
    if let Some((_, total, free)) = best {
        return (total, free);
    }
    disks
        .list()
        .first()
        .map(|d| (d.total_space(), d.available_space()))
        .unwrap_or((0, 0))
}

fn detect_gpus() -> Vec<GpuInfo> {
    let mut gpus = nvidia_gpus();
    if gpus.is_empty() && cfg!(target_os = "macos") {
        let name = system_profiler_chipset().unwrap_or_else(|| "Apple GPU (Metal)".to_string());
        gpus.push(GpuInfo {
            name,
            backend: "metal".to_string(),
            unified_memory: cfg!(target_arch = "aarch64"),
            vram_total_bytes: None,
            vram_free_bytes: None,
        });
    }
    if gpus.is_empty() {
        gpus.push(GpuInfo {
            name: "CPU inference (no discrete GPU detected)".to_string(),
            backend: "cpu".to_string(),
            unified_memory: false,
            vram_total_bytes: None,
            vram_free_bytes: None,
        });
    }
    gpus
}

fn nvidia_gpus() -> Vec<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 3 {
                return None;
            }
            let total_mib: u64 = parts[1].parse().ok()?;
            let free_mib: u64 = parts[2].parse().ok()?;
            Some(GpuInfo {
                name: parts[0].to_string(),
                backend: "cuda".to_string(),
                unified_memory: false,
                vram_total_bytes: Some(total_mib * 1024 * 1024),
                vram_free_bytes: Some(free_mib * 1024 * 1024),
            })
        })
        .collect()
}

fn system_profiler_chipset() -> Option<String> {
    let output = Command::new("system_profiler")
        .args(["SPDisplaysDataType"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Chipset Model:") {
            let value = rest.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_reports_positive_memory_and_cores() {
        let hw = capture(Path::new("."));
        assert!(hw.total_ram_bytes > 0);
        assert!(hw.logical_cores >= 1);
        assert!(!hw.gpus.is_empty());
    }
}
