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
    hardware, hub,
    inventory::stable_id,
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
        let mut arts = self.inner.db.find_artifacts_by_group(group_id)?;
        if arts.is_empty() {
            return Err(anyhow!("model '{group_id}' is not installed"));
        }
        if let Some(bad) = arts.iter().find(|a| a.status != STATUS_READY) {
            return Err(anyhow!(
                "model '{group_id}' is not ready: {} is {}",
                bad.filename,
                bad.status
            ));
        }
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

        let port = pick_port().context("allocating llama-server port")?;
        let mut log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(cfg.llama_log_path())
            .with_context(|| format!("opening log {}", cfg.llama_log_path().display()))?;
        use std::io::Write;
        let _ = writeln!(
            log,
            "\n[meowai] {} launching group={} file={} ctx={} fit={:?}",
            now_secs(),
            group_id,
            primary.filename,
            ctx,
            fit.tier
        );
        let log_err = log.try_clone().context("cloning llama log handle")?;

        let has_gpu = hw.gpus.iter().any(|g| g.backend != "cpu");
        let gpu_offload = has_gpu && fit.tier != FitTier::TooBig;
        let threads = hw.logical_cores.clamp(1, 32).to_string();

        let mut cmd = Command::new(&llama);
        cmd.arg("--model")
            .arg(&primary_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--alias")
            .arg(group_id)
            .arg("--ctx-size")
            .arg(ctx.to_string())
            .arg("--threads")
            .arg(&threads)
            .arg("--parallel")
            .arg("1")
            .arg("--jinja")
            .arg("--no-webui")
            .arg("--metrics");
        let batch = if hw.total_ram_bytes >= 16 * 1024 * 1024 * 1024 {
            2048
        } else {
            1024
        };
        cmd.arg("--batch-size").arg(batch.to_string());
        cmd.arg("--ubatch-size")
            .arg((batch / 4).max(128).to_string());
        if gpu_offload {
            // Let llama.cpp choose the split and automatically fit unset args
            // against live device memory, preserving OS headroom.
            cmd.arg("--gpu-layers")
                .arg("auto")
                .arg("--fit")
                .arg("on")
                .arg("--fit-target")
                .arg(cfg.reserve_ram_mib.max(512).to_string())
                .arg("--fit-ctx")
                .arg(ctx.min(4096).to_string());
        } else {
            cmd.arg("--gpu-layers").arg("0").arg("--fit").arg("off");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err));
        #[cfg(windows)]
        {
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", llama.display()))?;
        let pid = child.id();

        // Wait for /health, watching for early process exit.
        let deadline = tokio::time::Instant::now() + cfg.startup_timeout();
        let health_url = format!("http://127.0.0.1:{port}/health");
        let mut healthy = false;
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = log_tail(&cfg.llama_log_path());
                return Err(anyhow!(
                    "llama-server exited during startup ({status}). Recent log:\n{tail}"
                ));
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
            return Err(anyhow!(
                "llama-server did not become healthy within {}s. Recent log:\n{tail}",
                cfg.startup_timeout_secs
            ));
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
            context_size: ctx,
            fit_tier: fit.tier,
            fit_label: fit.label.clone(),
            primary_file: primary.filename.clone(),
            model_path: primary.rel_path.clone(),
            started_at: now_secs(),
        };
        st.child = Some(child);
        st.loaded = Some(Loaded {
            info: info.clone(),
            last_used_epoch: Arc::new(AtomicU64::new(now_secs().max(0) as u64)),
        });
        tracing::info!(group = group_id, port, ctx, fit = ?fit.tier, pid = ?pid, "model loaded");
        Ok(info)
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
