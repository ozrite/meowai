//! Engine supervisor: owns llama-server lifecycle and proxies OpenAI-compatible
//! calls to the single resident model. One frontier model at a time by design;
//! switching unloads the previous process first so RAM/VRAM never thrashes.

use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    net::TcpListener,
    process::Stdio,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use futures_util::stream::BoxStream;
use reqwest::{header, Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::{Child, Command};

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
    loaded: Option<Loaded>,
}

pub struct EngineInner {
    config: Config,
    db: Arc<Db>,
    state: tokio::sync::Mutex<EngineState>,
    http: Client,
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
                    loaded: None,
                }),
                http,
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
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        st.loaded = None;
        let _ = std::fs::remove_file(engine_state_path(&self.inner.config));
    }

    pub async fn unload(&self) {
        let mut st = self.inner.state.lock().await;
        self.unload_locked(&mut st).await;
    }

    /// Idle reaper; returns false if nothing was unloaded.
    pub async fn unload_if_idle(&self) -> bool {
        let idle = self.inner.config.idle_unload_secs;
        if idle == 0 {
            return false;
        }
        let mut st = self.inner.state.lock().await;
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
        let llama = resolve_llama_server(cfg).ok_or_else(|| {
            anyhow!(
                "llama-server runtime was not found. Run scripts/meowai.sh runtime install or set MEOWAI_LLAMA_SERVER."
            )
        })?;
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
        let requested_ctx = ctx_override
            .map(|c| c.clamp(256, 1_048_576))
            .unwrap_or(fit.recommended_context)
            .max(256);
        // Never let an arbitrarily tall context silently blow the budget: if the
        // user asks for more than fit recommends, allow up to 2x before clamping.
        let ctx = if ctx_override.is_some() {
            requested_ctx.min(fit.recommended_context.saturating_mul(2).max(32768))
        } else {
            requested_ctx
        };

        // Replace any resident model first (one model at a time).
        self.unload_locked(st).await;

        let has_gpu = hw.gpus.iter().any(|g| g.backend != "cpu");
        let threads = hw.logical_cores.clamp(1, 32);

        // Sparse MoE models that do not fit in memory get one guarded attempt
        // with the MeowAI Stream Engine first: hot experts in a GPU-accessible
        // MoE cache, cold experts + Engram tables streamed from SSD with
        // direct I/O. The standard llama.cpp profile stays as the fallback.
        let caps = if fit.is_moe && fit.tier == FitTier::Offload && has_gpu {
            stream::probe_runtime(&llama).await
        } else {
            stream::RuntimeCaps::default()
        };
        let gguf_info = gguf::parse_file(&primary_path).ok();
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
        let attempt_count = stream::plan_launch(&plan_input, 1).len();

        let mut log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.llama_log_path())
            .with_context(|| format!("opening log {}", cfg.llama_log_path().display()))?;
        use std::io::Write;
        let mut last_err: Option<anyhow::Error> = None;

        for idx in 0..attempt_count {
            let port = pick_port().context("allocating llama-server port")?;
            let specs = stream::plan_launch(&plan_input, port);
            let mut spec = specs[idx].clone();
            // KV-shift prompt cache reuse: follow-up turns, regenerations and long
            // chats skip re-evaluating the unchanged prefix (prompt caching is on
            // by default in llama-server). 256 tokens is a good speed/quality point.
            if !spec.args.iter().any(|a| a == "--cache-reuse") {
                spec.args
                    .extend(["--cache-reuse".to_string(), "256".to_string()]);
            }
            // Memory-tight machines: the standard profile uses f16 KV by default.
            // If weights + KV + overhead would not fit in currently available
            // memory, quantize KV (q8_0, or q4_0 when very tight) and turn flash
            // attention on so loading does not push macOS deep into swap.
            if spec.mode == stream::EngineMode::Standard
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
            // Speculative decoding. Two measured profiles:
            //  - Stream Engine (big MoE, weights mostly on SSD): a small MTP/DFlash
            //    draft head on the GPU lifts decode ~25-70% depending on the task.
            //    Drafts must stay on GPU (offloading the draft kills the gain).
            //  - Resident (standard) models: prompt-lookup speculation
            //    (`ngram-simple,ngram-cache`) is free speed on code, edits and
            //    repeated text and roughly neutral on fresh prose.
            if !spec.args.iter().any(|a| a == "--spec-type") {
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

            let mut cmd = Command::new(&llama);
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

            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(e) => {
                    last_err = Some(anyhow!("spawning {}: {e}", llama.display()));
                    continue;
                }
            };
            let pid = child.id();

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
                let _ = child.kill().await;
                let _ = child.wait().await;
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
            };
            st.child = Some(child);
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
    ) -> Result<(LoadedInfo, reqwest::Response)> {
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
        let resp = req.send().await.context("calling llama-server")?;
        Ok((loaded, resp))
    }

    pub async fn proxy_json(
        &self,
        method: reqwest::Method,
        path_and_query: &str,
        body: Option<&Value>,
    ) -> Result<ProxyResponse> {
        let (_loaded, resp) = self.upstream(method, path_and_query, body).await?;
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
        let (_loaded, resp) = self
            .upstream(reqwest::Method::POST, path, Some(body))
            .await?;
        let status = resp.status();
        let ctype = content_type(&resp);
        if wants_stream && status.is_success() {
            let stream = resp.bytes_stream();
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
        let (_loaded, resp) = self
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
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    match serde_json::from_str::<EngineStateFile>(&text) {
        Ok(state) => {
            if pid_is_our_llama(state.pid, &state.group_id) {
                tracing::warn!(
                    pid = state.pid,
                    group = %state.group_id,
                    "reaping orphaned llama-server from a previous run"
                );
                terminate_pid(state.pid);
            }
            let _ = std::fs::remove_file(&path);
        }
        Err(_) => {
            let _ = std::fs::remove_file(&path);
        }
    }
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
    cmd.contains("llama-server") && cmd.contains(group_id)
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(unix)]
fn terminate_pid(pid: u32) {
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status();
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(100));
        if !pid_alive(pid) {
            return;
        }
    }
    let _ = std::process::Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status();
}

#[cfg(not(unix))]
fn pid_is_our_llama(_pid: u32, _group_id: &str) -> bool {
    false
}

#[cfg(not(unix))]
fn terminate_pid(_pid: u32) {}
