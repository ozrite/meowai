//! Engine supervisor: owns llama-server lifecycle and proxies OpenAI-compatible
//! calls to the single resident model. One frontier model at a time by design;
//! switching unloads the previous process first so RAM/VRAM never thrashes.

use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    net::TcpListener,
    process::Stdio,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, Context, Result};
use bytes::Bytes;
use futures_util::{stream::BoxStream, StreamExt};
use reqwest::{header, Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::{Child, Command};
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use crate::{
    config::{resolve_llama_server, Config},
    db::{now_secs, Artifact, Db, STATUS_READY},
    fit::FitTier,
    gguf, hardware, hub,
    inventory::stable_id,
    stream,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedInfo {
    pub group_id: String,
    pub display_name: String,
    pub port: u16,
    pub pid: Option<u32>,
    pub context_size: u32,
    pub fit_tier: FitTier,
    pub fit_label: String,
    pub primary_file: String,
    pub model_path: String,
    pub started_at: i64,
    /// Launch profile that started the engine: `standard` or `stream`.
    #[serde(default)]
    pub mode: String,
    /// Human label for the active profile: `llama.cpp` or `MeowAI Stream`.
    #[serde(default)]
    pub mode_label: String,
    /// True when weights are streamed from SSD via the Stream Engine profile.
    #[serde(default)]
    pub streaming: bool,
    /// Hot-expert cache size in MiB (Stream Engine only).
    #[serde(default)]
    pub cache_mib: Option<u32>,
    /// Extra decoding accelerator active for this launch: `mtp n=4`,
    /// `dflash n=2` (draft head), or `ngram` (lookup speculation).
    #[serde(default)]
    pub spec: Option<String>,
    /// Vision projector loaded for this launch (`--mmproj`), if any.
    #[serde(default)]
    pub vision: Option<String>,
}

pub struct ProxyResponse {
    pub status: StatusCode,
    pub content_type: String,
    pub body: ProxyBody,
}

pub enum ProxyBody {
    Json(Vec<u8>),
    Stream(BoxStream<'static, Result<Bytes, reqwest::Error>>),
}

struct Loaded {
    info: LoadedInfo,
    last_used_epoch: Arc<AtomicU64>,
}

struct EngineState {
    child: Option<Child>,
    /// Tiny `meowd watchdog` companion that kills the llama-server process
    /// group if this daemon disappears for any reason (crash, SIGKILL, force quit).
    watchdog: Option<Child>,
    loaded: Option<Loaded>,
}

pub struct EngineInner {
    config: Config,
    db: Arc<Db>,
    state: tokio::sync::Mutex<EngineState>,
    http: Client,
    /// Requests currently talking to the resident llama-server (loading a
    /// response body or streaming it). Unload waits for this to reach zero so
    /// a model switch/manual unload never cuts an in-flight reply in half.
    active: AtomicUsize,
}

/// Keeps the engine's active-request counter raised for the whole lifetime of
/// an upstream request, including its streamed response body.
struct ActiveGuard {
    inner: Arc<EngineInner>,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.inner.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub struct Engine {
    inner: Arc<EngineInner>,
}

impl Engine {
    pub fn new(config: Config, db: Arc<Db>) -> Result<Self> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("building engine HTTP client")?;
        // If a previous daemon died uncleanly (crash / force quit), its
        // llama-server child may still be holding gigabytes of unified memory.
        // Reap it before accepting any new work.
        cleanup_stale_engine(&config);
        Ok(Self {
            inner: Arc::new(EngineInner {
                config,
                db,
                state: tokio::sync::Mutex::new(EngineState {
                    child: None,
                    watchdog: None,
                    loaded: None,
                }),
                http,
                active: AtomicUsize::new(0),
            }),
        })
    }

    pub async fn loaded(&self) -> Option<LoadedInfo> {
        self.inner
            .state
            .lock()
            .await
            .loaded
            .as_ref()
            .map(|l| l.info.clone())
    }

    pub async fn loaded_idle_secs(&self) -> Option<(String, u64)> {
        let st = self.inner.state.lock().await;
        st.loaded.as_ref().map(|l| {
            let last = l.last_used_epoch.load(Ordering::Relaxed);
            let now = now_secs().max(0) as u64;
            (l.info.group_id.clone(), now.saturating_sub(last))
        })
    }

    async fn unload_locked(&self, st: &mut EngineState) {
        if let Some(mut child) = st.child.take() {
            terminate_child(&mut child).await;
        }
        stop_watchdog(st).await;
        st.loaded = None;
        let _ = std::fs::remove_file(engine_state_path(&self.inner.config));
    }

    fn begin_active(&self) -> ActiveGuard {
        self.inner.active.fetch_add(1, Ordering::SeqCst);
        ActiveGuard {
            inner: self.inner.clone(),
        }
    }

    fn active_requests(&self) -> usize {
        self.inner.active.load(Ordering::SeqCst)
    }

    /// Wait until no upstream request is in flight, up to `timeout`.
    async fn wait_activity_idle(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        loop {
            if self.active_requests() == 0 {
                return true;
            }
            if start.elapsed() >= timeout {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Manual/API unload: drains in-flight requests first (never cuts a reply
    /// mid-stream). Returns false when requests are still running after 30 s
    /// and the model was therefore left loaded.
    pub async fn unload(&self) -> bool {
        let mut st = self.inner.state.lock().await;
        if st.loaded.is_none() {
            self.unload_locked(&mut st).await;
            return true;
        }
        if !self.wait_activity_idle(Duration::from_secs(30)).await {
            tracing::warn!(
                active = self.active_requests(),
                "unload skipped: requests still streaming"
            );
            return false;
        }
        self.unload_locked(&mut st).await;
        true
    }

    /// Immediate teardown for daemon shutdown (no drain; parent is exiting).
    pub async fn unload_now(&self) {
        let mut st = self.inner.state.lock().await;
        self.unload_locked(&mut st).await;
    }

    /// Idle reaper; returns false if nothing was unloaded.
    pub async fn unload_if_idle(&self) -> bool {
        let idle = self.inner.config.idle_unload_secs;
        if idle == 0 {
            return false;
        }
        if self.active_requests() > 0 {
            return false;
        }
        let mut st = self.inner.state.lock().await;
        if self.active_requests() > 0 {
            return false;
        }
        let Some(loaded) = st.loaded.as_ref() else {
            return false;
        };
        let last = loaded.last_used_epoch.load(Ordering::Relaxed) as i64;
        if now_secs().saturating_sub(last) >= idle as i64 {
            let group = loaded.info.group_id.clone();
            self.unload_locked(&mut st).await;
            tracing::info!(%group, "unloaded idle model");
            return true;
        }
        false
    }

    /// Resolve a user-supplied model name (group id, HF repo id, filename,
    /// variant, or "auto") to a ready model group.
    fn resolve_group(&self, model: Option<&str>) -> Result<String> {
        let model = model
            .map(str::trim)
            .filter(|m| !m.is_empty() && *m != "auto");
        let all = self.inner.db.list_artifacts(Some("model"))?;
        let mut groups: BTreeMap<String, Vec<Artifact>> = BTreeMap::new();
        for a in all {
            if let Some(g) = a.group_id.clone() {
                groups.entry(g).or_default().push(a);
            }
        }
        if let Some(m) = model {
            let mut matches: Vec<String> = Vec::new();
            for (gid, arts) in &groups {
                let hit = gid == m
                    || arts.iter().any(|a| {
                        a.repo_id.as_deref() == Some(m)
                            || a.filename == m
                            || a.filename.strip_suffix(".gguf") == Some(m)
                            || a.variant.as_deref() == Some(m)
                            || a.name == m
                    });
                if hit {
                    matches.push(gid.clone());
                }
            }
            if matches.is_empty() {
                return Err(anyhow!("model '{m}' is not installed"));
            }
            if matches.len() > 1 {
                return Err(anyhow!(
                    "model '{m}' is ambiguous; pick one of: {}",
                    matches.join(", ")
                ));
            }
            let gid = matches.remove(0);
            let arts = &groups[&gid];
            if let Some(bad) = arts.iter().find(|a| a.status != STATUS_READY) {
                return Err(anyhow!(
                    "model '{m}' is not ready ({} is {}); finish or resume its download first",
                    bad.filename,
                    bad.status
                ));
            }
            return Ok(gid);
        }
        let ready: Vec<String> = groups
            .iter()
            .filter(|(_, arts)| arts.iter().all(|a| a.status == STATUS_READY))
            .map(|(g, _)| g.clone())
            .collect();
        match ready.len() {
            0 => Err(anyhow!(
                "no model installed yet; download one from the Model Hub"
            )),
            1 => Ok(ready[0].clone()),
            _ => Err(anyhow!(
                "multiple models installed; specify 'model' in the request"
            )),
        }
    }

    /// Ensure a model is loaded for an inference request.
    pub async fn ensure_model(&self, model: Option<&str>) -> Result<LoadedInfo> {
        let mut st = self.inner.state.lock().await;
        if let Some(loaded) = st.loaded.as_ref() {
            let matches = match model.map(str::trim) {
                None | Some("") | Some("auto") => true,
                Some(m) => m == loaded.info.group_id || m == loaded.info.display_name,
            };
            if matches {
                loaded
                    .last_used_epoch
                    .store(now_secs().max(0) as u64, Ordering::Relaxed);
                return Ok(loaded.info.clone());
            }
        }
        let requested = model.map(str::to_string);
        // Drop the state lock only for resolution (DB-only, fast/sync).
        let gid = {
            let _ = &st;
            self.resolve_group(requested.as_deref())?
        };
        if let Some(loaded) = st.loaded.as_ref() {
            if loaded.info.group_id == gid {
                loaded
                    .last_used_epoch
                    .store(now_secs().max(0) as u64, Ordering::Relaxed);
                return Ok(loaded.info.clone());
            }
        }
        self.load_group_locked(&mut st, &gid, None).await
    }

    pub async fn load_group(
        &self,
        group_id: &str,
        ctx_override: Option<u32>,
    ) -> Result<LoadedInfo> {
        let mut st = self.inner.state.lock().await;
        if let Some(loaded) = st.loaded.as_ref() {
            if loaded.info.group_id == group_id && ctx_override.is_none() {
                loaded
                    .last_used_epoch
                    .store(now_secs().max(0) as u64, Ordering::Relaxed);
                return Ok(loaded.info.clone());
            }
        }
        self.load_group_locked(&mut st, group_id, ctx_override)
            .await
    }

    async fn load_group_locked(
        &self,
        st: &mut EngineState,
        group_id: &str,
        ctx_override: Option<u32>,
    ) -> Result<LoadedInfo> {
        let cfg = &self.inner.config;
        let all_arts = self.inner.db.find_artifacts_by_group(group_id)?;
        if all_arts.is_empty() {
            return Err(anyhow!("model '{group_id}' is not installed"));
        }
        // Draft heads are optional acceleration files living in the same group;
        // only the primary model files decide readiness and fit.
        let mut arts: Vec<crate::db::Artifact> = all_arts
            .iter()
            .filter(|a| a.kind == "model")
            .cloned()
            .collect();
        if arts.is_empty() {
            return Err(anyhow!("model '{group_id}' has no model files"));
        }
        if let Some(bad) = arts.iter().find(|a| a.status != STATUS_READY) {
            return Err(anyhow!(
                "model '{group_id}' is not ready: {} is {}",
                bad.filename,
                bad.status
            ));
        }
        // Prefer the MTP draft head (best measured speed-up on Stream models);
        // DFlash is the fallback when a repo only publishes that head.
        let mut drafts: Vec<(String, std::path::PathBuf)> = all_arts
            .iter()
            .filter(|a| a.kind == "draft" && a.status == STATUS_READY)
            .filter_map(|a| {
                cfg.safe_rel_path(&a.rel_path)
                    .ok()
                    .filter(|p| p.is_file())
                    .map(|p| (a.filename.clone(), p))
            })
            .collect();
        drafts.sort_by(|a, b| {
            draft_head_rank(&a.0)
                .cmp(&draft_head_rank(&b.0))
                .then_with(|| draft_quant_quality(&b.0).cmp(&draft_quant_quality(&a.0)))
                .then_with(|| a.0.cmp(&b.0))
        });
        let draft_head = drafts.into_iter().next();
        // Optional multimodal projector (`mmproj`) lets a vision-capable model take images.
        let mut projectors: Vec<(String, std::path::PathBuf)> = all_arts
            .iter()
            .filter(|a| a.kind == "projector" && a.status == STATUS_READY)
            .filter_map(|a| {
                cfg.safe_rel_path(&a.rel_path)
                    .ok()
                    .filter(|p| p.is_file())
                    .map(|p| (a.filename.clone(), p))
            })
            .collect();
        projectors.sort_by(|a, b| a.0.cmp(&b.0));
        let projector = projectors.into_iter().next();
        let use_rust_engine = env_rust_engine();
        let rust_bin = if use_rust_engine {
            Some(resolve_meow_engine(cfg).ok_or_else(|| {
                anyhow!(
                    "MEOWAI_ENGINE=rust but the meow-engine binary was not found. Build it with `cargo build --release -p meow-engine` or set MEOWAI_ENGINE_BIN."
                )
            })?)
        } else {
            None
        };
        let llama = resolve_llama_server(cfg).unwrap_or_default();
        if !use_rust_engine && !llama.is_file() {
            return Err(anyhow!(
                "llama-server runtime was not found. Run scripts/meowai.sh runtime install or set MEOWAI_LLAMA_SERVER."
            ));
        }
        arts.sort_by(|a, b| {
            a.group_order
                .cmp(&b.group_order)
                .then_with(|| a.filename.cmp(&b.filename))
        });
        let primary = arts[0].clone();
        let primary_path = cfg.safe_rel_path(&primary.rel_path)?;
        if !primary_path.is_file() {
            return Err(anyhow!(
                "primary model shard is missing at {}; run repair",
                primary_path.display()
            ));
        }

        // Compute a fresh fit against live free memory before choosing args.
        let hw = hardware::capture(&cfg.home);
        let fit = hub::compute_group_fit_precise(cfg, &arts, &hw, cfg.reserve_ram_mib);
        let has_gpu = hw.gpus.iter().any(|g| g.backend != "cpu");
        let threads = hw.logical_cores.clamp(1, 32);
        let gguf_info = gguf::parse_file(&primary_path).ok();
        let model_max_ctx = gguf_info
            .as_ref()
            .and_then(|g| g.context_length)
            .filter(|&c| c >= 512)
            .unwrap_or(131_072)
            .clamp(512, 1_048_576);
        let requested_ctx = ctx_override
            .map(|c| c.clamp(256, 1_048_576))
            .unwrap_or(fit.recommended_context)
            .max(256);
        // Context window. When the user asks for a specific size:
        //  * Stream Engine (oversized sparse MoE on GPU): allow up to the model's
        //    trained context — the Stream plan caps it by the quantized-KV memory
        //    budget, so a big window never silently blows RAM.
        //  * Standard llama.cpp path: allow at least 2x fit's suggestion (floor
        //    65,536) up to the model max; `--fit` still trims if memory is tight.
        let stream_candidate = fit.is_moe && fit.tier == FitTier::Offload && has_gpu;
        let ctx = if ctx_override.is_some() {
            let cap = if stream_candidate {
                model_max_ctx
            } else {
                fit.recommended_context
                    .saturating_mul(2)
                    .max(65_536)
                    .min(model_max_ctx)
            };
            requested_ctx.min(cap)
        } else {
            requested_ctx.min(model_max_ctx)
        };

        // Replace any resident model first (one model at a time), but let an
        // in-flight reply on the old model finish instead of killing it.
        if !self.wait_activity_idle(Duration::from_secs(180)).await {
            bail!("the engine is still generating with the current model; try again when it finishes");
        }
        self.unload_locked(st).await;

        // Sparse MoE models that do not fit in memory get one guarded attempt
        // with the MeowAI Stream Engine first: hot experts in a GPU-accessible
        // MoE cache, cold experts + Engram tables streamed from SSD with
        // direct I/O. The standard llama.cpp profile stays as the fallback.
        let caps = if stream_candidate && !use_rust_engine {
            stream::probe_runtime(&llama).await
        } else {
            stream::RuntimeCaps::default()
        };
        let plan_input = stream::PlanInput {
            group_id: group_id.to_string(),
            model_path: primary_path.display().to_string(),
            has_gpu,
            is_moe: fit.is_moe,
            tier: fit.tier,
            context_size: ctx,
            context_override: ctx_override,
            stream_ctx_override: env_u32("MEOWAI_STREAM_CTX"),
            stream_cache_override_mib: env_u32("MEOWAI_STREAM_MIB"),
            stream_enabled: !env_flag_disabled("MEOWAI_STREAM"),
            caps,
            total_ram_bytes: hw.total_ram_bytes,
            reserve_ram_mib: cfg.reserve_ram_mib,
            kv_bytes_per_token: gguf_info
                .as_ref()
                .map(|g| g.kv_bytes_per_token)
                .unwrap_or(0),
            model_max_context: gguf_info
                .as_ref()
                .and_then(|g| g.context_length)
                .unwrap_or(32_768),
            arch: gguf_info.as_ref().and_then(|g| g.architecture.clone()),
            model_name: gguf_info
                .as_ref()
                .and_then(|g| g.name.clone())
                .or_else(|| Some(primary.filename.clone())),
            threads,
            disk_ok: fit.disk_space_needed_bytes <= fit.available_disk_bytes,
        };
        // Launch attempts: [Stream, Standard] for streamed MoE, else [Standard].
        // The opt-in native Rust engine has a single launch profile.
        let rust_spec: Option<stream::LaunchSpec> = if use_rust_engine {
            let rust_ctx = if stream_candidate && ctx_override.is_none() {
                ctx.min(32_768).min(model_max_ctx)
            } else {
                ctx
            };
            let cache_mib = env_u32("MEOWAI_STREAM_MIB")
                .or_else(|| env_u32("MEOWAI_EXPERT_CACHE_MIB"))
                .unwrap_or_else(|| {
                    let ram_mib = (hw.total_ram_bytes / (1024 * 1024)) as u32;
                    ram_mib
                        .saturating_sub(cfg.reserve_ram_mib.min(u32::MAX as u64) as u32)
                        .saturating_div(2)
                        .clamp(1024, 6144)
                });
            let mode = if fit.is_moe {
                stream::EngineMode::Stream
            } else {
                stream::EngineMode::Standard
            };
            Some(stream::LaunchSpec {
                mode,
                args: vec![
                    "serve".to_string(),
                    primary_path.display().to_string(),
                    "--host".to_string(),
                    "127.0.0.1".to_string(),
                    "--port".to_string(),
                    "0".to_string(),
                    "--context".to_string(),
                    rust_ctx.to_string(),
                    "--quiet".to_string(),
                ],
                envs: vec![(
                    "MEOWAI_EXPERT_CACHE_MIB".to_string(),
                    cache_mib.to_string(),
                )],
                context_size: rust_ctx,
                cache_mib: Some(cache_mib),
                streaming: fit.is_moe,
                summary: format!(
                    "Rust engine ({})",
                    if fit.is_moe {
                        "MoE expert cache + pread stream"
                    } else {
                        "resident native"
                    }
                ),
            })
        } else {
            None
        };
        let attempt_count = if use_rust_engine {
            1
        } else {
            stream::plan_launch(&plan_input, 1).len()
        };

        let mut log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.llama_log_path())
            .with_context(|| format!("opening log {}", cfg.llama_log_path().display()))?;
        use std::io::Write;
        let mut last_err: Option<anyhow::Error> = None;

        for idx in 0..attempt_count {
            let port = pick_port().context("allocating server port")?;
            let mut spec = if let Some(mut rs) = rust_spec.clone() {
                rs.args[5] = port.to_string();
                rs
            } else {
                stream::plan_launch(&plan_input, port)[idx].clone()
            };
            // KV-shift prompt cache reuse: follow-up turns, regenerations and long
            // chats skip re-evaluating the unchanged prefix (prompt caching is on
            // by default in llama-server). 256 tokens is a good speed/quality point.
            if !use_rust_engine && !spec.args.iter().any(|a| a == "--cache-reuse") {
                spec.args
                    .extend(["--cache-reuse".to_string(), "256".to_string()]);
            }
            // Memory-tight machines: the standard profile uses f16 KV by default.
            // If weights + KV + overhead would not fit in currently available
            // memory, quantize KV (q8_0, or q4_0 when very tight) and turn flash
            // attention on so loading does not push macOS deep into swap.
            if !use_rust_engine
                && spec.mode == stream::EngineMode::Standard
                && !spec.args.iter().any(|a| a == "--cache-type-k")
            {
                let base = fit.weights_bytes.saturating_add(fit.overhead_bytes);
                let avail = hw.available_ram_bytes;
                if base.saturating_add(fit.kv_bytes) > avail {
                    let kv = if base.saturating_add(fit.kv_bytes / 2) <= avail {
                        "q8_0"
                    } else {
                        "q4_0"
                    };
                    spec.args.extend([
                        "--flash-attn".to_string(),
                        "on".to_string(),
                        "--cache-type-k".to_string(),
                        kv.to_string(),
                        "--cache-type-v".to_string(),
                        kv.to_string(),
                    ]);
                    spec.summary = format!("{} + {kv} KV (tight RAM)", spec.summary);
                    tracing::info!(
                        group = group_id,
                        kv,
                        "tight memory: quantizing standard-profile KV cache"
                    );
                }
            }
            let mut spec_label: Option<String> = None;
            let mut vision_label: Option<String> = None;
            // Multimodal projector (`--mmproj`): only on the first attempt; if
            // llama-server rejects the projector/model pairing the retry falls
            // back to text-only so chat keeps working.
            if idx == 0 && !use_rust_engine {
                if let Some((name, path)) = &projector {
                    spec.args.extend([
                        "--mmproj".to_string(),
                        path.display().to_string(),
                    ]);
                    spec.summary = format!("{} + vision", spec.summary);
                    vision_label = Some(format!("vision ({name})"));
                    tracing::info!(
                        group = group_id,
                        projector = %name,
                        "multimodal projector enabled"
                    );
                }
            }
            // Speculative decoding. Two measured profiles:
            //  - Stream Engine (big MoE, weights mostly on SSD): a small MTP/DFlash
            //    draft head on the GPU lifts decode ~25-70% depending on the task.
            //    Drafts must stay on GPU (offloading the draft kills the gain).
            //  - Resident (standard) models: prompt-lookup speculation
            //    (`ngram-simple,ngram-cache`) is free speed on code, edits and
            //    repeated text and roughly neutral on fresh prose.
            if !use_rust_engine && !spec.args.iter().any(|a| a == "--spec-type") {
                if spec.mode == stream::EngineMode::Stream && has_gpu {
                    if let Some((name, path)) = &draft_head {
                        let is_dflash = name.to_ascii_lowercase().contains("dflash");
                        let (stype, nmax, label) = if is_dflash {
                            ("draft-dflash", "2", "dflash n=2")
                        } else {
                            ("draft-mtp", "4", "mtp n=4")
                        };
                        spec.args.extend([
                            "--spec-type".to_string(),
                            stype.to_string(),
                            "--spec-draft-model".to_string(),
                            path.display().to_string(),
                            "--spec-draft-n-max".to_string(),
                            nmax.to_string(),
                        ]);
                        spec.summary = format!("{} + {label} draft", spec.summary);
                        spec_label = Some(label.to_string());
                        tracing::info!(
                            group = group_id,
                            draft = %name,
                            "speculative draft head enabled"
                        );
                    }
                } else if spec.mode == stream::EngineMode::Standard
                    && has_gpu
                    && !env_flag_disabled("MEOWAI_SPEC_NGRAM")
                {
                    spec.args.extend([
                        "--spec-type".to_string(),
                        "ngram-simple,ngram-cache".to_string(),
                    ]);
                    spec.summary = format!("{} + ngram speculation", spec.summary);
                    spec_label = Some("ngram".to_string());
                }
            }
            let spec = &spec;
            let _ = writeln!(
                log,
                "\n[meowai] {} launching group={} file={} mode={} ctx={} fit={:?} ({})",
                now_secs(),
                group_id,
                primary.filename,
                spec.mode.as_str(),
                spec.context_size,
                fit.tier,
                spec.summary
            );
            let log_out = log.try_clone().context("cloning llama log handle")?;
            let log_err = log.try_clone().context("cloning llama log handle")?;

            let exe_path: &std::path::Path = if use_rust_engine {
                rust_bin.as_deref().unwrap_or(&llama)
            } else {
                &llama
            };
            let mut cmd = Command::new(exe_path);
            cmd.args(&spec.args);
            for (key, value) in &spec.envs {
                cmd.env(key, value);
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::from(log_out))
                .stderr(Stdio::from(log_err));
            #[cfg(windows)]
            {
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
            // Put llama-server in its own process group and, on Linux, ask the
            // kernel to SIGKILL it if this daemon dies. macOS has no PDEATHSIG,
            // so a watchdog companion covers every platform (see below).
            #[cfg(unix)]
            unsafe {
                let daemon_pid = std::process::id() as libc::pid_t;
                cmd.pre_exec(move || {
                    let _ = libc::setpgid(0, 0);
                    #[cfg(target_os = "linux")]
                    {
                        let _ = libc::prctl(
                            libc::PR_SET_PDEATHSIG,
                            libc::SIGKILL as libc::c_ulong,
                        );
                        if libc::getppid() != daemon_pid {
                            libc::_exit(1);
                        }
                    }
                    let _ = daemon_pid;
                    Ok(())
                });
            }

            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(e) => {
                    last_err = Some(anyhow!("spawning {}: {e}", exe_path.display()));
                    continue;
                }
            };
            let pid = child.id();
            // Companion watchdog: if this daemon vanishes, it kills the whole
            // llama-server process group, then exits. Reaped on unload.
            let mut watchdog = spawn_orphan_watchdog(pid);

            // Wait for /health, watching for early process exit.
            let deadline = tokio::time::Instant::now() + cfg.startup_timeout();
            let health_url = format!("http://127.0.0.1:{port}/health");
            let mut healthy = false;
            let mut exit_status = None;
            loop {
                if let Ok(Some(status)) = child.try_wait() {
                    exit_status = Some(status);
                    break;
                }
                if let Ok(resp) = self.inner.http.get(&health_url).send().await {
                    if resp.status().is_success() {
                        healthy = true;
                        break;
                    }
                }
                if tokio::time::Instant::now() >= deadline {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            if !healthy {
                terminate_child(&mut child).await;
                stop_watchdog_handle(&mut watchdog).await;
                let tail = log_tail(&cfg.llama_log_path());
                let reason = match exit_status {
                    Some(status) => format!("exited during startup ({status})"),
                    None => format!(
                        "did not become healthy within {}s",
                        cfg.startup_timeout_secs
                    ),
                };
                tracing::warn!(
                    group = group_id,
                    mode = spec.mode.as_str(),
                    "launch attempt failed: {reason}"
                );
                last_err = Some(anyhow!(
                    "llama-server {reason} [{} profile]. Recent log:\n{tail}",
                    spec.mode.label()
                ));
                continue;
            }

            let display_name = primary
                .repo_id
                .clone()
                .unwrap_or_else(|| primary.filename.clone());
            let info = LoadedInfo {
                group_id: group_id.to_string(),
                display_name,
                port,
                pid,
                context_size: spec.context_size,
                fit_tier: fit.tier,
                fit_label: fit.label.clone(),
                primary_file: primary.filename.clone(),
                model_path: primary.rel_path.clone(),
                started_at: now_secs(),
                mode: spec.mode.as_str().to_string(),
                mode_label: spec.mode.label().to_string(),
                streaming: spec.streaming,
                cache_mib: spec.cache_mib,
                spec: spec_label.clone(),
                vision: vision_label.clone(),
            };
            st.child = Some(child);
            st.watchdog = watchdog.take();
            st.loaded = Some(Loaded {
                info: info.clone(),
                last_used_epoch: Arc::new(AtomicU64::new(now_secs().max(0) as u64)),
            });
            write_engine_state(cfg, &info);
            tracing::info!(
                group = group_id,
                port,
                ctx = spec.context_size,
                fit = ?fit.tier,
                mode = spec.mode.as_str(),
                pid = ?pid,
                "model loaded"
            );
            return Ok(info);
        }

        Err(last_err
            .unwrap_or_else(|| anyhow!("no launch profile could start llama-server for {group_id}")))
    }

    async fn upstream(
        &self,
        method: reqwest::Method,
        path_and_query: &str,
        body: Option<&Value>,
    ) -> Result<(LoadedInfo, reqwest::Response, ActiveGuard)> {
        let model = body
            .and_then(|b| b.get("model"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let loaded = self.ensure_model(model.as_deref()).await?;
        let url = format!("http://127.0.0.1:{}{}", loaded.port, path_and_query);
        let mut req = self.inner.http.request(method, url);
        if let Some(b) = body {
            req = req.json(b);
        }
        // Count the request as active before it reaches llama-server so an
        // unload/model-switch waits for the body/stream to finish.
        let guard = self.begin_active();
        let resp = req.send().await.context("calling llama-server")?;
        Ok((loaded, resp, guard))
    }

    pub async fn proxy_json(
        &self,
        method: reqwest::Method,
        path_and_query: &str,
        body: Option<&Value>,
    ) -> Result<ProxyResponse> {
        let (_loaded, resp, _guard) = self.upstream(method, path_and_query, body).await?;
        let status = resp.status();
        let content_type = content_type(&resp);
        let bytes = resp
            .bytes()
            .await
            .context("reading llama-server response")?
            .to_vec();
        Ok(ProxyResponse {
            status,
            content_type,
            body: ProxyBody::Json(bytes),
        })
    }

    /// Proxy an OpenAI-compatible request. Streaming responses are piped as
    /// raw SSE bytes without buffering; `stream:true` is never altered.
    pub async fn proxy_openai(&self, path: &str, body: &Value) -> Result<ProxyResponse> {
        let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let (_loaded, resp, guard) = self
            .upstream(reqwest::Method::POST, path, Some(body))
            .await?;
        let status = resp.status();
        let ctype = content_type(&resp);
        if wants_stream && status.is_success() {
            // Move the active-request guard into the response stream so the
            // engine stays counted as busy until the client consumes it or
            // disconnects (dropping the stream drops the guard).
            let stream = resp.bytes_stream().map(move |item| {
                let _keep = &guard;
                item
            });
            Ok(ProxyResponse {
                status,
                content_type: ctype,
                body: ProxyBody::Stream(Box::pin(stream)),
            })
        } else {
            let bytes = resp
                .bytes()
                .await
                .context("reading llama-server response")?
                .to_vec();
            Ok(ProxyResponse {
                status,
                content_type: ctype,
                body: ProxyBody::Json(bytes),
            })
        }
    }

    pub async fn native_get(&self, path_and_query: &str) -> Result<ProxyResponse> {
        let (_loaded, resp, _guard) = self
            .upstream(reqwest::Method::GET, path_and_query, None)
            .await?;
        let status = resp.status();
        let content_type = content_type(&resp);
        let bytes = resp
            .bytes()
            .await
            .context("reading llama-server response")?
            .to_vec();
        Ok(ProxyResponse {
            status,
            content_type,
            body: ProxyBody::Json(bytes),
        })
    }
}

fn content_type(resp: &reqwest::Response) -> String {
    resp.headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string()
}

fn pick_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

fn log_tail(path: &std::path::Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    if text.len() <= 1800 {
        text
    } else {
        let mut start = text.len() - 1800;
        while !text.is_char_boundary(start) && start < text.len() {
            start += 1;
        }
        format!("…{}", &text[start..])
    }
}

/// Stable API model id helper (for docs/tests).
pub fn model_id_for(repo: &str) -> String {
    stable_id("mdl_", repo)
}

/// Opt-in native Rust engine selection: MEOWAI_ENGINE=rust (or meow-engine/on/1).
fn env_rust_engine() -> bool {
    match std::env::var("MEOWAI_ENGINE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "rust" | "meow-engine" | "native" | "1" | "on" | "true" | "yes"
        ),
        Err(_) => false,
    }
}

/// Locate the native `meow-engine` binary: explicit override, sibling of the
/// daemon executable, MeowAI bin dir, Cargo target dirs, or PATH.
fn resolve_meow_engine(config: &Config) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        "meow-engine.exe"
    } else {
        "meow-engine"
    };
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("MEOWAI_ENGINE_BIN") {
        if !p.trim().is_empty() {
            candidates.push(std::path::PathBuf::from(p));
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            candidates.push(dir.join(exe));
            if let Some(ws) = dir.parent().and_then(|p| p.parent()) {
                candidates.push(ws.join("target").join("release").join(exe));
                candidates.push(ws.join("target").join("debug").join(exe));
            }
        }
    }
    candidates.push(config.bin_dir().join(exe));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("target").join("release").join(exe));
        candidates.push(cwd.join("target").join("debug").join(exe));
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(exe));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Read an optional numeric tuning environment variable (e.g. MEOWAI_STREAM_MIB).
fn env_u32(key: &str) -> Option<u32> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
}

/// True when an opt-out flag is set to a falsy value (MEOWAI_STREAM=off).
fn env_flag_disabled(key: &str) -> bool {
    match std::env::var(key) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "disabled"
        ),
        Err(_) => false,
    }
}

/// Higher is better when several draft heads of the same family are on disk.
fn draft_quant_quality(name: &str) -> u8 {
    let n = name.to_ascii_lowercase();
    const RANKS: [(&str, u8); 12] = [
        ("q8_0", 60),
        ("q6_k", 56),
        ("q5_k_m", 52),
        ("q5_k", 50),
        ("q4_k_m", 46),
        ("q4_k", 42),
        ("q4_0", 40),
        ("bf16", 30),
        ("f16", 30),
        ("f32", 30),
        ("q3_k_m", 22),
        ("q2_k", 10),
    ];
    RANKS
        .iter()
        .find(|(k, _)| n.contains(k))
        .map(|(_, r)| *r)
        .unwrap_or(10)
}

/// Preference order for ready draft heads attached to a model group.
fn draft_head_rank(name: &str) -> u8 {
    let n = name.to_ascii_lowercase();
    if n.contains("mtp") {
        0
    } else if n.contains("dflash") {
        1
    } else {
        2
    }
}

// ---- crash-safe engine state -------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EngineStateFile {
    pid: u32,
    port: u16,
    group_id: String,
    started_at: i64,
}

/// `run/engine.json`: written while a model is resident so a restarted daemon
/// can reap an orphaned llama-server left behind by a crash or force quit.
fn engine_state_path(config: &Config) -> std::path::PathBuf {
    config.run_dir().join("engine.json")
}

fn write_engine_state(config: &Config, info: &LoadedInfo) {
    let Some(pid) = info.pid else { return };
    let state = EngineStateFile {
        pid,
        port: info.port,
        group_id: info.group_id.clone(),
        started_at: info.started_at,
    };
    let path = engine_state_path(config);
    let Ok(text) = serde_json::to_string(&state) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

fn cleanup_stale_engine(config: &Config) {
    let path = engine_state_path(config);
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(state) = serde_json::from_str::<EngineStateFile>(&text) {
            if pid_is_our_llama(state.pid, &state.group_id) {
                tracing::warn!(
                    pid = state.pid,
                    group = %state.group_id,
                    "reaping orphaned llama-server from a previous run"
                );
                terminate_pid(state.pid);
            }
        }
        let _ = std::fs::remove_file(&path);
    }
    // Belt and braces: also reap any orphaned llama-server serving models
    // from this home whose daemon parent is already gone (ppid 0 or 1).
    let reaped = reap_orphaned_llamas(config);
    if reaped > 0 {
        tracing::warn!(count = reaped, "reaped untracked orphan llama-server process(es)");
    }
}

/// Find llama-server processes that serve models from this home and were
/// reparented to init/launchd (their daemon is gone), then kill them.
pub fn reap_orphaned_llamas(config: &Config) -> usize {
    #[cfg(unix)]
    {
        let home = std::fs::canonicalize(&config.home).unwrap_or_else(|_| config.home.clone());
        let models = home.join("models");
        let models = models.to_string_lossy();
        let Ok(out) = std::process::Command::new("ps")
            .args(["-axww", "-o", "pid=,ppid=,command="])
            .output()
        else {
            return 0;
        };
        let mut killed = 0usize;
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let Some((pid, ppid, cmd)) = split_ps_line(line) else {
                continue;
            };
            if pid == std::process::id() || !process_is_orphan(ppid) {
                continue;
            }
            if cmd_is_our_llama(cmd, &models) {
                tracing::warn!(pid, "killing orphan llama-server (daemon parent gone)");
                terminate_pid(pid);
                killed += 1;
            }
        }
        killed
    }
    #[cfg(not(unix))]
    {
        let _ = config;
        0
    }
}

/// Parse one `ps -o pid=,ppid=,command=` line.
fn split_ps_line(line: &str) -> Option<(u32, u32, &str)> {
    let mut rest = line.trim_start();
    let end = rest.find(char::is_whitespace)?;
    let pid: u32 = rest[..end].parse().ok()?;
    rest = rest[end..].trim_start();
    let end = rest.find(char::is_whitespace)?;
    let ppid: u32 = rest[..end].parse().ok()?;
    Some((pid, ppid, rest[end..].trim_start()))
}

/// A process reparented to init/launchd has no daemon watching it any more.
fn process_is_orphan(ppid: u32) -> bool {
    ppid <= 1
}

/// True when a process command line is a llama-server invoked with `--model`
/// inside `models_dir` (`<home>/models`). Guard against PID reuse and against
/// touching a different MeowAI home's processes.
pub fn cmd_is_our_llama(cmd: &str, models_dir: &str) -> bool {
    let exe = cmd
        .split_whitespace()
        .next()
        .and_then(|s| s.rsplit('/').next())
        .unwrap_or("");
    let is_llama = exe == "llama-server" && cmd.contains("--model ");
    let is_rust = exe == "meow-engine"
        && cmd.contains(" serve ")
        && !cmd.contains(" serve --");
    if !is_llama && !is_rust {
        return false;
    }
    let Some(pos) = cmd.find(models_dir) else {
        return false;
    };
    let rest = &cmd[pos + models_dir.len()..];
    rest.is_empty()
        || rest.starts_with('/')
        || rest.starts_with(' ')
        || rest.starts_with('"')
        || rest.starts_with('\'')
}

#[cfg(unix)]
fn pid_is_our_llama(pid: u32, group_id: &str) -> bool {
    let Ok(out) = std::process::Command::new("ps")
        .args(["-ww", "-p", &pid.to_string(), "-o", "command="])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let cmd = String::from_utf8_lossy(&out.stdout);
    // Guard against PID reuse: only signal a process that is unmistakably the
    // llama-server instance launched for this exact model group.
    let exe = cmd
        .split_whitespace()
        .next()
        .and_then(|s| s.rsplit('/').next())
        .unwrap_or("");
    (exe == "llama-server" || (exe == "meow-engine" && cmd.contains(" serve ")))
        && cmd.contains(group_id)
}

/// True when `pid` names a live (or not-yet-reaped) process.
#[cfg(unix)]
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(windows)]
pub fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    std::process::Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains(&format!("\"{pid}\"")))
        .unwrap_or(false)
}

/// Signal `pid` and its process group (every llama-server runs as its own
/// group leader via `setpgid(0, 0)`). ESRCH is harmless.
#[cfg(unix)]
fn signal_group(pid: u32, sig: libc::c_int) {
    if pid == 0 {
        return;
    }
    unsafe {
        libc::kill(-(pid as libc::pid_t), sig);
        libc::kill(pid as libc::pid_t, sig);
    }
}

/// Graceful-then-forced kill of a stray llama-server and its process group.
#[cfg(unix)]
fn terminate_pid(pid: u32) {
    if !process_alive(pid) {
        return;
    }
    signal_group(pid, libc::SIGTERM);
    for _ in 0..18 {
        std::thread::sleep(Duration::from_millis(100));
        if !process_alive(pid) {
            break;
        }
    }
    if process_alive(pid) {
        signal_group(pid, libc::SIGKILL);
    }
}

#[cfg(windows)]
fn terminate_pid(pid: u32) {
    if pid == 0 {
        return;
    }
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .status();
}

#[cfg(not(unix))]
fn pid_is_our_llama(_pid: u32, _group_id: &str) -> bool {
    false
}

// ---- orphan-proof lifecycle ------------------------------------------------

/// Spawn a companion watchdog (`this_exe watchdog --parent <daemon> --target
/// <llama>`) that kills the llama-server process group if this daemon dies
/// for any reason: crash, panic, SIGKILL, OOM or force quit. macOS has no
/// PDEATHSIG, so this makes orphaned models impossible on every platform.
fn spawn_orphan_watchdog(llama_pid: Option<u32>) -> Option<Child> {
    let target = llama_pid?;
    let exe = std::env::current_exe().ok()?;
    let parent = std::process::id();
    let mut cmd = Command::new(exe);
    cmd.arg("watchdog")
        .arg("--parent")
        .arg(parent.to_string())
        .arg("--target")
        .arg(target.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000);
    }
    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "could not spawn orphan watchdog (graceful unload still kills llama-server)"
            );
            None
        }
    }
}

async fn stop_watchdog_handle(watchdog: &mut Option<Child>) {
    if let Some(mut w) = watchdog.take() {
        let _ = w.kill().await;
        let _ = w.wait().await;
    }
}

async fn stop_watchdog(st: &mut EngineState) {
    stop_watchdog_handle(&mut st.watchdog).await;
}

/// SIGTERM the llama-server process group, wait up to 2.5s, then SIGKILL the
/// group and reap the child so nothing lingers.
async fn terminate_child(child: &mut Child) {
    let pid = child.id();
    #[cfg(unix)]
    if let Some(pid) = pid {
        signal_group(pid, libc::SIGTERM);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(2500);
        loop {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                signal_group(pid, libc::SIGKILL);
                break;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// Watchdog loop: `meowd watchdog --parent <pid> --target <pid>`. Exits once
/// either process is gone; if the daemon parent vanished while the model is
/// still alive, kills the model's process group first.
pub fn run_watchdog(parent: u32, target: u32) {
    if parent == 0 || target == 0 || parent == target {
        return;
    }
    loop {
        if !process_alive(parent) {
            tracing::warn!(parent, target, "daemon parent gone: killing orphan llama-server");
            terminate_pid(target);
            break;
        }
        if !process_alive(target) {
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmd_matching_requires_our_home_and_model_flag() {
        let home = "/Users/me/.meowai/models";
        let ours = "/Users/me/.meowai/bin/llama/llama-server --model /Users/me/.meowai/models/repo/file.gguf --port 1";
        assert!(cmd_is_our_llama(ours, home));
        let other_home = "/Users/me/.meowai-test/bin/llama/llama-server --model /Users/me/.meowai-test/models/repo/file.gguf";
        assert!(!cmd_is_our_llama(other_home, home));
        let no_model_flag = "/Users/me/.meowai/bin/llama/llama-server --host 127.0.0.1 --port 1";
        assert!(!cmd_is_our_llama(no_model_flag, home));
        let unrelated = "python train.py --model /Users/me/.meowai/models/x";
        assert!(!cmd_is_our_llama(unrelated, home));
    }

    #[test]
    fn ps_line_parsing() {
        let (pid, ppid, cmd) = split_ps_line(" 1234  1 /usr/bin/llama-server --model /a/models/x").unwrap();
        assert_eq!((pid, ppid), (1234, 1));
        assert!(cmd.starts_with("/usr/bin/llama-server"));
        assert!(split_ps_line("garbage").is_none());
    }

    #[test]
    fn orphan_parent_rule() {
        assert!(process_is_orphan(0));
        assert!(process_is_orphan(1));
        assert!(!process_is_orphan(std::process::id()));
    }

    #[test]
    fn process_alive_checks_real_and_bogus_pids() {
        assert!(process_alive(std::process::id()));
        assert!(!process_alive(0));
        assert!(!process_alive(999_999_999));
    }
    #[test]
    fn cmd_matching_accepts_rust_engine_only_in_home() {
        let models = "/tmp/meow-home/models";
        assert!(cmd_is_our_llama(
            "/x/meow-engine serve /tmp/meow-home/models/repo/q4.gguf --port 1",
            models
        ));
        assert!(!cmd_is_our_llama(
            "/x/meow-engine serve /tmp/other/models/repo/q4.gguf --port 1",
            models
        ));
        assert!(!cmd_is_our_llama(
            "/bin/sh -c meow-engine serve /tmp/meow-home/models/repo/q4.gguf",
            models
        ));
        assert!(!cmd_is_our_llama(
            "/x/meow-engine serve --port 1 /tmp/meow-home/models/repo/q4.gguf",
            models
        ));
    }

}
