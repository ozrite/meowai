use std::{
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result};

/// Central configuration for a MeowAI instance.
///
/// Everything owned by MeowAI lives under `home` (the single accountable folder):
/// `db/`, `models/`, `downloads/`, `bin/`, `logs/`, `cache/`, and `run/`.
#[derive(Clone, Debug)]
pub struct Config {
    pub home: PathBuf,
    pub bind: SocketAddr,
    pub llama_server: Option<PathBuf>,
    pub web_dir: Option<PathBuf>,
    pub hf_endpoint: String,
    pub hf_token: Option<String>,
    pub idle_unload_secs: u64,
    pub allow_local_bootstrap: bool,
    pub reserve_ram_mib: u64,
    pub startup_timeout_secs: u64,
}

impl Config {
    /// Resolve configuration from environment variables.
    ///
    /// Development builds default to `<repo>/.meowai`; release builds default to
    /// `$HOME/.meowai` (or `%USERPROFILE%\.meowai` on Windows). Set
    /// `MEOWAI_HOME` to override and keep a portable, single-folder install.
    pub fn from_env() -> Self {
        let home = std::env::var_os("MEOWAI_HOME")
            .map(PathBuf::from)
            .or_else(dev_repo_home)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".meowai")))
            .or_else(|| std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join(".meowai")))
            .unwrap_or_else(|| PathBuf::from(".meowai"));
        Self::with_home(home)
    }

    pub fn with_home(home: PathBuf) -> Self {
        let home = absolutize(home);
        let bind = std::env::var("MEOWAI_BIND")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 18787)));
        let llama_server = std::env::var_os("MEOWAI_LLAMA_SERVER").map(PathBuf::from);
        let web_dir = std::env::var_os("MEOWAI_WEB_DIR").map(PathBuf::from);
        let hf_endpoint = std::env::var("MEOWAI_HF_ENDPOINT")
            .unwrap_or_else(|_| "https://huggingface.co".to_string())
            .trim_end_matches('/')
            .to_string();
        let hf_token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|v| !v.trim().is_empty());
        let idle_unload_secs = std::env::var("MEOWAI_IDLE_UNLOAD_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(900);
        let allow_local_bootstrap = std::env::var("MEOWAI_LOCAL_BOOTSTRAP")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let reserve_ram_mib = std::env::var("MEOWAI_RESERVE_RAM_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048);
        let startup_timeout_secs = std::env::var("MEOWAI_STARTUP_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300);
        Self {
            home,
            bind,
            llama_server,
            web_dir,
            hf_endpoint,
            hf_token,
            idle_unload_secs,
            allow_local_bootstrap,
            reserve_ram_mib,
            startup_timeout_secs,
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            self.home.clone(),
            self.db_dir(),
            self.models_dir(),
            self.downloads_dir(),
            self.bin_dir(),
            self.logs_dir(),
            self.cache_dir(),
            self.run_dir(),
        ] {
            fs::create_dir_all(&dir)
                .with_context(|| format!("failed to create {}", dir.display()))?;
        }
        Ok(())
    }

    pub fn db_dir(&self) -> PathBuf {
        self.home.join("db")
    }
    pub fn db_path(&self) -> PathBuf {
        self.db_dir().join("meowai.db")
    }
    pub fn models_dir(&self) -> PathBuf {
        self.home.join("models")
    }
    pub fn downloads_dir(&self) -> PathBuf {
        self.home.join("downloads")
    }
    pub fn bin_dir(&self) -> PathBuf {
        self.home.join("bin")
    }
    pub fn logs_dir(&self) -> PathBuf {
        self.home.join("logs")
    }
    pub fn cache_dir(&self) -> PathBuf {
        self.home.join("cache")
    }
    pub fn run_dir(&self) -> PathBuf {
        self.home.join("run")
    }
    pub fn local_key_path(&self) -> PathBuf {
        self.run_dir().join("local-api-key")
    }
    pub fn llama_log_path(&self) -> PathBuf {
        self.logs_dir().join("llama-server.log")
    }
    pub fn llama_runtime_dir(&self) -> PathBuf {
        self.bin_dir().join("llama")
    }
    pub fn startup_timeout(&self) -> Duration {
        Duration::from_secs(self.startup_timeout_secs)
    }

    /// Resolve a path relative to the MeowAI home, refusing escapes.
    pub fn safe_rel_path(&self, rel: &str) -> Result<PathBuf> {
        let rel_path = Path::new(rel);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            anyhow::bail!("path '{}' escapes the MeowAI home", rel);
        }
        Ok(self.home.join(rel_path))
    }

    pub fn to_rel_string(&self, path: &Path) -> Option<String> {
        path.strip_prefix(&self.home)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
    }
}

fn absolutize(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&path))
            .unwrap_or(path)
    }
}

fn dev_repo_home() -> Option<PathBuf> {
    if !cfg!(debug_assertions) {
        return None;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    // crates/meow-core -> repo root
    manifest
        .ancestors()
        .find(|p| p.join("Cargo.toml").is_file() && p.join("crates").is_dir())
        .map(|p| p.join(".meowai"))
}

/// Locate `llama-server` from explicit config, the MeowAI home, dev runtime, or PATH.
pub fn resolve_llama_server(config: &Config) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = &config.llama_server {
        candidates.push(p.clone());
    }
    candidates.push(config.llama_runtime_dir().join(exe));
    candidates.push(config.bin_dir().join(exe));
    candidates.push(
        config
            .bin_dir()
            .join("llama.cpp")
            .join("build")
            .join("bin")
            .join(exe),
    );
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(".runtime").join("llama").join(exe));
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(exe));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}
