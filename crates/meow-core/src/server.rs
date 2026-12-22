//! Axum HTTP gateway: OpenAI-compatible API, authenticated admin API, static
//! web UI, Hugging Face hub routes, and the accountable-storage endpoints.

use std::{collections::BTreeMap, net::SocketAddr, sync::Arc, time::Duration};

use anyhow::Context;
use axum::{
    body::Body,
    extract::{ConnectInfo, DefaultBodyLimit, Extension, Path, Query, Request, State},
    http::{header, HeaderName, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, patch, post},
    Json, Router,
};
use futures_util::StreamExt;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower::Layer as _;
use tower_http::{
    cors::{AllowOrigin, CorsLayer},
    services::{ServeDir, ServeFile},
};

use crate::{
    config::Config,
    context,
    db::{
        now_secs, Artifact, Db, Extension as ExtensionRecord, STATUS_DOWNLOADING, STATUS_FAILED,
        STATUS_INTERRUPTED, STATUS_MISSING, STATUS_PENDING, STATUS_READY, STATUS_VERIFYING,
    },
    engine::{Engine, LoadedInfo, ProxyBody, ProxyResponse},
    fit::FitEstimate,
    hardware::{self, HardwareSnapshot},
    hub::{self, Hub, HubModelDetail, HubPreset},
    inventory::{self, DoctorReport, IncompleteGroup, InventoryStats, OrphanFile},
    keys::{AuthInfo, KeyManager, ALL_SCOPES},
    tools, voice,
    VERSION,
};

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub db: Arc<Db>,
    pub keys: Arc<KeyManager>,
    pub hub: Hub,
    pub engine: Engine,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub started_at: i64,
}

impl AppState {
    pub fn new(config: Config) -> anyhow::Result<Self> {
        config.ensure_dirs()?;
        let db = Arc::new(Db::open(&config.db_path())?);
        let keys = Arc::new(KeyManager::new(config.clone(), db.clone()));
        keys.ensure_local_key()?;
        let reconcile = inventory::reconcile(&config, &db)?;
        tracing::info!(%reconcile.ready, %reconcile.registered_local, "artifact ledger reconciled");
        if let Err(e) = tools::ensure_builtins(&db) {
            tracing::warn!("could not register builtin tools: {e:#}");
        }
        let hub = Hub::new(config.clone(), db.clone())?;
        let engine = Engine::new(config.clone(), db.clone())?;
        let hardware = hardware::capture(&config.home);
        Ok(Self {
            config: Arc::new(config),
            db,
            keys,
            hub,
            engine,
            hardware: Arc::new(RwLock::new(hardware)),
            started_at: now_secs(),
        })
    }

    pub fn live_hardware(&self) -> HardwareSnapshot {
        let mut guard = self.hardware.write();
        *guard = hardware::refresh(&guard, &self.config.home);
        guard.clone()
    }
}

pub struct ApiError {
    pub status: StatusCode,
    pub message: String,
}

impl ApiError {
    pub fn bad(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: msg.into(),
        }
    }
    pub fn conflict(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: msg.into(),
        }
    }
    pub fn internal(e: anyhow::Error) -> Self {
        tracing::error!(error = %e, "request failed");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: e.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": if self.status == StatusCode::UNAUTHORIZED { "authentication_error" } else { "invalid_request_error" },
                "code": self.status.as_u16(),
            }
        });
        (self.status, Json(body)).into_response()
    }
}

type ApiResult<T> = Result<T, ApiError>;

fn require(auth: &AuthInfo, scope: &str) -> ApiResult<()> {
    if auth.allows(scope) {
        Ok(())
    } else {
        Err(ApiError::forbidden(format!(
            "this API key lacks the '{scope}' scope"
        )))
    }
}

fn require_admin(auth: &AuthInfo) -> ApiResult<()> {
    require(auth, "admin")
}

pub fn build_router(state: AppState) -> Router {
    let api = Router::new()
        .route("/health", get(health))
        .route("/api/bootstrap", get(bootstrap))
        .route("/api/overview", get(overview))
        .route("/api/hardware", get(hardware_snapshot))
        .route("/api/models", get(list_models))
        .route("/api/models/load", post(load_model))
        .route("/api/models/unload", post(unload_model))
        .route("/api/models/delete", post(delete_model))
        .route("/api/models/resume", post(resume_models))
        .route("/api/models/draft", post(model_draft))
        .route("/api/models/draft/remove", post(model_draft_remove))
        .route("/api/models/projector", post(model_projector))
        .route("/api/models/projector/remove", post(model_projector_remove))
        .route("/api/hub/presets", get(hub_presets))
        .route("/api/hub/search", get(hub_search))
        .route("/api/hub/model", get(hub_model))
        .route("/api/hub/download", post(hub_download))
        .route("/api/hub/cancel", post(hub_cancel))
        .route("/api/inventory", get(inventory_view))
        .route("/api/doctor", get(doctor_view))
        .route("/api/repair", post(repair_view))
        .route("/api/keys", get(list_keys).post(create_key))
        .route("/api/keys/{id}", delete(revoke_key))
        .route("/api/extensions", get(list_extensions).post(save_extension))
        .route(
            "/api/extensions/{id}",
            patch(patch_extension).delete(delete_extension),
        )
        .route("/api/tools", get(list_tools))
        .route("/api/tools/call", post(call_tool))
        .route("/api/context/sessions", get(context_sessions_list))
        .route(
            "/api/context/sessions/{id}",
            get(context_session_get)
                .put(context_session_put)
                .delete(context_session_delete),
        )
        .route("/api/context/graph/{id}", post(context_graph_put))
        .route("/api/voice/voices", get(voice_voices))
        .route("/api/voice/speak", post(voice_speak))
        .route("/api/voice/stream", post(voice_stream))
        .route("/api/voice/transcribe", post(voice_transcribe))
        .route("/api/settings", get(settings_view))
        .route("/v1/models", get(openai_models))
        .route("/v1/models/{id}", get(openai_model_one))
        .route("/v1/chat/completions", post(openai_chat))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/v1/responses", post(openai_responses));

    let mut app = api;

    // Serve the built web UI from apps/web/dist when present; otherwise provide
    // a tiny landing page so API-only installs still explain how to connect.
    let web_dir = find_web_dir(&state.config);
    if let Some(dir) = web_dir {
        let index = dir.join("index.html");
        let static_svc = ServeDir::new(&dir).not_found_service(ServeFile::new(index));
        // Always revalidate index.html so an upgraded daemon never pairs a
        // fresh index with stale hashed asset references in the browser.
        let static_svc = axum::middleware::from_fn(html_no_cache).layer(static_svc);
        app = app.fallback_service(static_svc);
    } else {
        app = app.fallback(root_landing);
    }

    let allowed_origin = AllowOrigin::predicate(|origin: &HeaderValue, _| {
        let Ok(o) = origin.to_str() else { return false };
        o.starts_with("http://localhost")
            || o.starts_with("http://127.0.0.1")
            || o.starts_with("https://tauri.localhost")
            || o.starts_with("http://tauri.localhost")
            || o.starts_with("tauri://localhost")
    });
    let cors = CorsLayer::new()
        .allow_origin(allowed_origin)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            header::ACCEPT,
            HeaderName::from_static("x-api-key"),
        ]);

    app.layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .layer(cors)
        .with_state(state)
}

fn find_web_dir(config: &Config) -> Option<std::path::PathBuf> {
    // 1. Explicit override, then the bundled UI that ships next to the daemon
    //    binary (macOS .app: Contents/MacOS/meowd -> Contents/Resources/web;
    //    Windows/Linux installs: web/ or resources/web beside the exe).
    let mut candidates = Vec::new();
    if let Some(d) = &config.web_dir {
        candidates.push(d.clone());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("../Resources/web"));
            candidates.push(dir.join("resources/web"));
            candidates.push(dir.join("web"));
        }
    }
    candidates.push(config.home.join("web"));
    candidates.push(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../apps/web/dist"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("apps/web/dist"));
        candidates.push(cwd.join("web"));
    }
    candidates
        .into_iter()
        .find(|d| d.join("index.html").is_file())
}

async fn auth_middleware(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let protected = (path.starts_with("/api/") || path == "/api" || path.starts_with("/v1/"))
        && path != "/api/bootstrap"
        && req.method() != Method::OPTIONS;
    if !protected {
        return next.run(req).await;
    }
    let token = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            req.headers()
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
        })
        .map(str::to_string);
    let Some(token) = token else {
        return ApiError {
            status: StatusCode::UNAUTHORIZED,
            message: "Missing API key. Send Authorization: Bearer <key> or x-api-key: <key>."
                .into(),
        }
        .into_response();
    };
    match state.keys.authenticate(&token) {
        Ok(Some(info)) => {
            req.extensions_mut().insert(info);
            next.run(req).await
        }
        Ok(None) => ApiError {
            status: StatusCode::UNAUTHORIZED,
            message: "Invalid or revoked API key.".into(),
        }
        .into_response(),
        Err(e) => ApiError::internal(e).into_response(),
    }
}

// ---- public pages ---------------------------------------------------------

/// Static UI assets can be cached, but `index.html` must always be revalidated
/// so an upgraded daemon never pairs a fresh index with stale hashed assets.
async fn html_no_cache(req: Request, next: axum::middleware::Next) -> axum::response::Response {
    let mut res = next.run(req).await;
    let is_html = res
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.starts_with("text/html"))
        .unwrap_or(false);
    if is_html {
        res.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static("no-cache"),
        );
    }
    res
}

async fn root_landing() -> Html<&'static str> {
    Html(
        r#"<!doctype html><html><head><meta charset="utf-8"><title>MeowAI</title>
<style>body{font-family:ui-sans-serif,system-ui;background:#101114;color:#f4efe6;max-width:760px;margin:10vh auto;padding:0 24px;line-height:1.6}code{background:#1d2027;padding:2px 6px;border-radius:6px}a{color:#f4a261}</style></head>
<body><h1>MeowAI daemon is running</h1>
<p>The API is live. The web UI has not been built yet, or <code>MEOWAI_WEB_DIR</code> does not point at <code>index.html</code>.</p>
<p>Build it with <code>npm install && npm run build</code>, or use the API directly:</p>
<pre><code>KEY=$(cat ~/.meowai/run/local-api-key)
curl http://127.0.0.1:18787/v1/models -H "Authorization: Bearer $KEY"</code></pre>
<p>Health: <a href="/health">/health</a> · Docs: <code>docs/</code></p>
</body></html>"#,
    )
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let llama = crate::config::resolve_llama_server(&state.config);
    Json(json!({
        "status": "ok",
        "name": "MeowAI",
        "version": VERSION,
        "home": state.config.home,
        "uptimeSeconds": now_secs().saturating_sub(state.started_at),
        "llamaServer": llama.as_ref().map(|p| p.display().to_string()),
        "llamaVersion": llama.as_deref().and_then(inventory::llama_version),
        "loaded": state.engine.loaded().await,
    }))
}

async fn bootstrap(
    State(state): State<AppState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
) -> ApiResult<Json<Value>> {
    if !peer.ip().is_loopback() {
        return Err(ApiError::forbidden(
            "The desktop bootstrap key is only available on loopback. Enter an API key manually from a remote device.",
        ));
    }
    if !state.config.allow_local_bootstrap {
        return Err(ApiError::forbidden(
            "Local bootstrap is disabled. Set MEOWAI_LOCAL_BOOTSTRAP=1 or read run/local-api-key on the host.",
        ));
    }
    let key = state.keys.local_key().map_err(ApiError::internal)?;
    let base_url = format!("http://{}", state.config.bind);
    Ok(Json(json!({
        "baseUrl": base_url,
        "apiKey": key,
        "home": state.config.home,
        "version": VERSION,
        "openaiBaseUrl": format!("{base_url}/v1"),
    })))
}

/// Live download progress for every group that is currently downloading or
/// verifying, derived from the same ledger rows the Model Hub renders. The
/// desktop shell and top bar use this for persistent progress indicators.
fn download_progress_json(artifacts: &[Artifact]) -> Vec<Value> {
    let mut groups: BTreeMap<String, Vec<&Artifact>> = BTreeMap::new();
    for a in artifacts {
        let gid = a
            .group_id
            .clone()
            .unwrap_or_else(|| inventory::stable_id("mdl_", &format!("local::{}", a.rel_path)));
        groups.entry(gid).or_default().push(a);
    }
    let mut out = Vec::new();
    for (group_id, mut files) in groups {
        files.sort_by(|a, b| a.group_order.cmp(&b.group_order).then_with(|| a.filename.cmp(&b.filename)));
        let verifying = files.iter().any(|a| a.status == STATUS_VERIFYING);
        let downloading = files.iter().any(|a| a.status == STATUS_DOWNLOADING);
        if !verifying && !downloading {
            continue;
        }
        let total: u64 = files.iter().map(|a| a.expected_bytes.unwrap_or(a.downloaded_bytes)).sum();
        let done: u64 = files
            .iter()
            .map(|a| {
                if a.status == STATUS_READY {
                    a.expected_bytes.unwrap_or(a.downloaded_bytes)
                } else {
                    a.downloaded_bytes
                }
            })
            .sum();
        let primary = files[0];
        let quant = primary
            .variant
            .as_deref()
            .and_then(crate::gguf::quant_from_filename)
            .or_else(|| crate::gguf::quant_from_filename(&primary.filename));
        let (repo_id, variant, name) = if primary.kind == "model" {
            let repo = primary.repo_id.clone();
            let variant = primary.variant.clone();
            let short = repo
                .as_deref()
                .and_then(|r| r.split('/').nth(1))
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    primary
                        .filename
                        .trim_end_matches(".gguf")
                        .trim_end_matches(".GGUF")
                        .to_string()
                });
            let name = match variant.as_deref().filter(|v| !v.is_empty()) {
                Some(v) => format!("{short} · {v}"),
                None => short,
            };
            (repo, variant, name)
        } else {
            (primary.repo_id.clone(), primary.variant.clone(), primary.name.clone())
        };
        let progress = if total == 0 { 0.0 } else { (done as f64 / total as f64).clamp(0.0, 1.0) };
        out.push(json!({
            "groupId": group_id,
            "name": name,
            "repoId": repo_id,
            "variant": variant,
            "quant": quant,
            "kind": primary.kind,
            "status": if verifying { "verifying" } else { "downloading" },
            "progress": progress,
            "downloadedBytes": done,
            "totalBytes": total,
        }));
    }
    out
}

// ---- overview / hardware --------------------------------------------------

async fn overview(State(state): State<AppState>) -> Json<Value> {
    let hw = state.live_hardware();
    let artifacts = state.db.list_artifacts(None).unwrap_or_default();
    let stats = inventory::stats_of(&artifacts, &state.config);
    let loaded = state.engine.loaded().await;
    let active = state.hub.active_groups();
    Json(json!({
        "name": "MeowAI",
        "version": VERSION,
        "home": state.config.home,
        "startedAt": state.started_at,
        "uptimeSeconds": now_secs().saturating_sub(state.started_at),
        "hardware": hw,
        "stats": stats,
        "loaded": loaded,
        "activeDownloads": active,
        "downloads": download_progress_json(&artifacts),
        "openaiBaseUrl": format!("http://{}/v1", state.config.bind),
        "license": "MIT",
        "llamaServer": crate::config::resolve_llama_server(&state.config).map(|p| p.display().to_string()),
    }))
}

async fn hardware_snapshot(State(state): State<AppState>) -> Json<HardwareSnapshot> {
    Json(state.live_hardware())
}

// ---- model groups / lifecycle ---------------------------------------------

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelFileView {
    id: String,
    filename: String,
    size: Option<u64>,
    downloaded_bytes: u64,
    status: String,
    error: Option<String>,
    sha256: Option<String>,
    shard_index: Option<u32>,
    shard_total: Option<u32>,
    rel_path: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DraftView {
    id: String,
    filename: String,
    label: String,
    kind: String,
    size: Option<u64>,
    downloaded_bytes: u64,
    status: String,
    error: Option<String>,
    progress: f64,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelGroupView {
    group_id: String,
    name: String,
    repo_id: Option<String>,
    variant: Option<String>,
    quant: Option<String>,
    status: String,
    active: bool,
    ready: bool,
    loaded: bool,
    loaded_context: Option<u32>,
    total_bytes: u64,
    downloaded_bytes: u64,
    progress: f64,
    fit: FitEstimate,
    primary_file: Option<String>,
    files: Vec<ModelFileView>,
    draft: Option<DraftView>,
    /// Multimodal projector (`mmproj`) attached to this group for image input.
    projector: Option<DraftView>,
    created_at: i64,
    updated_at: i64,
}

fn group_status(files: &[Artifact]) -> &'static str {
    if files.iter().all(|a| a.status == STATUS_READY) {
        return "ready";
    }
    if files
        .iter()
        .any(|a| a.status == STATUS_DOWNLOADING || a.status == STATUS_VERIFYING)
    {
        return "downloading";
    }
    if files.iter().any(|a| a.status == STATUS_FAILED) {
        return "failed";
    }
    if files.iter().any(|a| a.status == STATUS_INTERRUPTED) {
        return "interrupted";
    }
    if files.iter().any(|a| a.status == STATUS_MISSING) {
        return "missing";
    }
    if files.iter().any(|a| a.status == STATUS_PENDING) {
        return "pending";
    }
    "partial"
}

fn build_group_views(state: &AppState, loaded: &Option<LoadedInfo>) -> Vec<ModelGroupView> {
    let hw = state.live_hardware();
    let all = state.db.list_artifacts(None).unwrap_or_default();
    let mut groups: BTreeMap<String, Vec<Artifact>> = BTreeMap::new();
    let mut draft_groups: BTreeMap<String, Vec<Artifact>> = BTreeMap::new();
    let mut projector_groups: BTreeMap<String, Vec<Artifact>> = BTreeMap::new();
    for a in all {
        if a.kind != "model" && a.kind != "draft" && a.kind != "projector" {
            continue;
        }
        let gid = a
            .group_id
            .clone()
            .unwrap_or_else(|| inventory::stable_id("mdl_", &format!("local::{}", a.rel_path)));
        if a.kind == "draft" {
            draft_groups.entry(gid).or_default().push(a);
        } else if a.kind == "projector" {
            projector_groups.entry(gid).or_default().push(a);
        } else {
            groups.entry(gid).or_default().push(a);
        }
    }
    let active = state.hub.active_groups();
    let mut out = Vec::new();
    for (group_id, mut files) in groups {
        files.sort_by(|a, b| {
            a.group_order
                .cmp(&b.group_order)
                .then_with(|| a.filename.cmp(&b.filename))
        });
        let total_bytes: u64 = files
            .iter()
            .map(|a| a.expected_bytes.unwrap_or(a.downloaded_bytes))
            .sum();
        let downloaded_bytes: u64 = files
            .iter()
            .map(|a| {
                if a.status == STATUS_READY {
                    a.expected_bytes.unwrap_or(a.downloaded_bytes)
                } else {
                    a.downloaded_bytes
                }
            })
            .sum();
        let status = group_status(&files);
        let fit = hub::compute_group_fit_precise(
            &state.config,
            &files,
            &hw,
            state.config.reserve_ram_mib,
        );
        let primary = files.first();
        let repo_id = primary.and_then(|a| a.repo_id.clone());
        let variant = primary.and_then(|a| a.variant.clone());
        let short = repo_id
            .as_deref()
            .and_then(|r| r.split('/').nth(1))
            .unwrap_or_else(|| {
                primary
                    .map(|a| a.filename.trim_end_matches(".gguf"))
                    .unwrap_or("Model")
            });
        let name = match &variant {
            Some(v) if !v.is_empty() => format!("{short} · {v}"),
            _ => short.to_string(),
        };
        let quant = primary
            .map(|a| crate::gguf::quant_from_filename(&a.filename))
            .unwrap_or(None)
            .or_else(|| {
                variant
                    .as_deref()
                    .and_then(crate::gguf::quant_from_filename)
            });
        let is_loaded = loaded
            .as_ref()
            .map(|l| l.group_id == group_id)
            .unwrap_or(false);
        let progress = if total_bytes == 0 {
            if status == "ready" {
                1.0
            } else {
                0.0
            }
        } else {
            (downloaded_bytes as f64 / total_bytes as f64).clamp(0.0, 1.0)
        };
        let draft = draft_groups.remove(&group_id).and_then(|mut ds| {
            ds.sort_by(|a, b| {
                a.group_order
                    .cmp(&b.group_order)
                    .then_with(|| a.filename.cmp(&b.filename))
            });
            let d = ds.into_iter().next()?;
            let fname_l = d.filename.to_ascii_lowercase();
            let kind = if fname_l.contains("dflash") {
                "dflash".to_string()
            } else {
                "mtp".to_string()
            };
            let total = d.expected_bytes.unwrap_or(d.downloaded_bytes);
            let done = if d.status == STATUS_READY {
                total
            } else {
                d.downloaded_bytes
            };
            let dprogress = if total == 0 {
                if d.status == STATUS_READY { 1.0 } else { 0.0 }
            } else {
                (done as f64 / total as f64).clamp(0.0, 1.0)
            };
            Some(DraftView {
                id: d.id.clone(),
                label: d
                    .variant
                    .clone()
                    .unwrap_or_else(|| format!("{} draft head", kind.to_ascii_uppercase())),
                filename: d.filename.clone(),
                kind,
                size: d.expected_bytes,
                downloaded_bytes: d.downloaded_bytes,
                status: d.status.clone(),
                error: d.error.clone(),
                progress: dprogress,
            })
        });
        let projector = projector_groups.remove(&group_id).and_then(|mut ps| {
            ps.sort_by(|a, b| {
                a.group_order
                    .cmp(&b.group_order)
                    .then_with(|| a.filename.cmp(&b.filename))
            });
            let p = ps.into_iter().next()?;
            let total = p.expected_bytes.unwrap_or(p.downloaded_bytes);
            let done = if p.status == STATUS_READY {
                total
            } else {
                p.downloaded_bytes
            };
            let pprogress = if total == 0 {
                if p.status == STATUS_READY { 1.0 } else { 0.0 }
            } else {
                (done as f64 / total as f64).clamp(0.0, 1.0)
            };
            Some(DraftView {
                id: p.id.clone(),
                label: p
                    .variant
                    .clone()
                    .unwrap_or_else(|| "Vision projector".to_string()),
                filename: p.filename.clone(),
                kind: "projector".to_string(),
                size: p.expected_bytes,
                downloaded_bytes: p.downloaded_bytes,
                status: p.status.clone(),
                error: p.error.clone(),
                progress: pprogress,
            })
        });
        out.push(ModelGroupView {
            group_id: group_id.clone(),
            name,
            repo_id,
            variant,
            quant,
            status: status.to_string(),
            active: active.iter().any(|g| g == &group_id) && status != "ready",
            ready: status == "ready",
            loaded: is_loaded,
            loaded_context: loaded
                .as_ref()
                .filter(|_| is_loaded)
                .map(|l| l.context_size),
            total_bytes,
            downloaded_bytes,
            progress,
            fit,
            primary_file: primary.map(|a| a.filename.clone()),
            files: files
                .iter()
                .map(|a| ModelFileView {
                    id: a.id.clone(),
                    filename: a.filename.clone(),
                    size: a.expected_bytes,
                    downloaded_bytes: a.downloaded_bytes,
                    status: a.status.clone(),
                    error: a.error.clone(),
                    sha256: a.sha256.clone(),
                    shard_index: a.shard_index,
                    shard_total: a.shard_total,
                    rel_path: a.rel_path.clone(),
                })
                .collect(),
            draft,
            projector,
            created_at: files.first().map(|a| a.created_at).unwrap_or(0),
            updated_at: files.iter().map(|a| a.updated_at).max().unwrap_or(0),
        });
    }
    out.sort_by(|a, b| {
        b.loaded
            .cmp(&a.loaded)
            .then_with(|| (a.status != "ready").cmp(&(b.status != "ready")))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
    });
    out
}

async fn list_models(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    let loaded = state.engine.loaded().await;
    let groups = build_group_views(&state, &loaded);
    Ok(Json(json!({ "models": groups, "loaded": loaded })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoadRequest {
    group_id: String,
    context_size: Option<u32>,
}

async fn load_model(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<LoadRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    let info = state
        .engine
        .load_group(req.group_id.trim(), req.context_size)
        .await
        .map_err(ApiError::internal)?;
    Ok(Json(json!({ "loaded": info })))
}

async fn unload_model(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    if state.engine.unload().await {
        return Ok(Json(json!({ "loaded": null, "unloaded": true })));
    }
    // Don't cut an in-flight reply in half: report busy and leave it loaded.
    let loaded = state.engine.loaded().await;
    Ok(Json(json!({
        "loaded": loaded,
        "unloaded": false,
        "busy": true,
        "note": "The model is still generating a reply and will stay loaded until it finishes."
    })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GroupRequest {
    group_id: String,
}

async fn delete_model(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<GroupRequest>,
) -> ApiResult<Json<Value>> {
    // Deleting a multi-GB model and its partials is destructive; require admin.
    require_admin(&auth)?;
    let gid = req.group_id.trim();
    state.hub.stop_group(gid).await;
    if state
        .engine
        .loaded()
        .await
        .map(|l| l.group_id == gid)
        .unwrap_or(false)
    {
        if !state.engine.unload().await {
            return Err(ApiError::conflict(
                "The model is still generating a reply; try deleting it again when it finishes.",
            ));
        }
    }
    let removed =
        inventory::remove_model_group(&state.config, &state.db, gid).map_err(ApiError::internal)?;
    Ok(Json(json!({ "removed": removed })))
}

async fn resume_models(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    body: Option<Json<GroupRequest>>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let mut started = Vec::new();
    match body {
        Some(Json(req)) => {
            if state
                .hub
                .resume_group(req.group_id.trim())
                .map_err(ApiError::internal)?
            {
                started.push(req.group_id.trim().to_string());
            }
        }
        None => {
            let all = state
                .db
                .list_artifacts(Some("model"))
                .map_err(ApiError::internal)?;
            let mut seen = std::collections::BTreeSet::new();
            for a in all {
                let Some(gid) = a.group_id else { continue };
                if a.status == STATUS_READY || !seen.insert(gid.clone()) {
                    continue;
                }
                if state.hub.resume_group(&gid).unwrap_or(false) {
                    started.push(gid);
                }
            }
        }
    }
    Ok(Json(json!({ "started": started })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DraftRequest {
    group_id: String,
    filename: Option<String>,
}

/// Fetch a speculative draft head (MTP / DFlash GGUF) for an installed model group.
async fn model_draft(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<DraftRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let gid = req.group_id.trim();
    let model_art = state
        .db
        .find_artifacts_by_group(gid)
        .map_err(ApiError::internal)?
        .into_iter()
        .find(|a| a.kind == "model")
        .ok_or_else(|| ApiError::not_found("model not found"))?;
    let repo_id = model_art.repo_id.clone().ok_or_else(|| {
        ApiError::bad(
            "This model was added locally and has no Hugging Face repository to fetch a draft head from.",
        )
    })?;
    let hw = state.live_hardware();
    let wanted = req
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (filename, started) = state
        .hub
        .start_draft_download(&repo_id, gid, wanted, &hw)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(
        json!({ "groupId": gid, "filename": filename, "started": started }),
    ))
}

async fn model_draft_remove(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<GroupRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let gid = req.group_id.trim();
    if let Some(l) = state.engine.loaded().await {
        if l.group_id == gid {
            return Err(ApiError::bad(
                "Unload the model before removing its draft head.",
            ));
        }
    }
    let removed =
        inventory::remove_draft_heads(&state.config, &state.db, gid).map_err(ApiError::internal)?;
    Ok(Json(json!({ "removed": removed, "groupId": gid })))
}

/// Fetch the repository's multimodal projector (`mmproj`) for an installed model group.
async fn model_projector(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<DraftRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let gid = req.group_id.trim();
    let model_art = state
        .db
        .find_artifacts_by_group(gid)
        .map_err(ApiError::internal)?
        .into_iter()
        .find(|a| a.kind == "model")
        .ok_or_else(|| ApiError::not_found("model not found"))?;
    let repo_id = model_art.repo_id.clone().ok_or_else(|| {
        ApiError::bad(
            "This model was added locally and has no Hugging Face repository to fetch a vision projector from.",
        )
    })?;
    let hw = state.live_hardware();
    let wanted = req
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (filename, started) = state
        .hub
        .start_projector_download(&repo_id, gid, wanted, &hw)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(
        json!({ "groupId": gid, "filename": filename, "started": started }),
    ))
}

async fn model_projector_remove(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<GroupRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let gid = req.group_id.trim();
    if let Some(l) = state.engine.loaded().await {
        if l.group_id == gid {
            return Err(ApiError::bad(
                "Unload the model before removing its vision projector.",
            ));
        }
    }
    let removed =
        inventory::remove_projectors(&state.config, &state.db, gid).map_err(ApiError::internal)?;
    Ok(Json(json!({ "removed": removed, "groupId": gid })))
}

// ---- Hub ------------------------------------------------------------------

async fn hub_presets() -> Json<Vec<HubPreset>> {
    Json(hub::presets())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchQuery {
    q: Option<String>,
    limit: Option<usize>,
    uncensored_only: Option<bool>,
    recommended: Option<bool>,
}

async fn hub_search(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Query(q): Query<SearchQuery>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    let query = q.q.unwrap_or_default();
    let lim = q.limit.unwrap_or(20);
    let unc = q.uncensored_only.unwrap_or(false);
    let hw = state.live_hardware();
    let items = state
        .hub
        .search(&query, lim, unc, &hw, q.recommended.unwrap_or(true))
        .await
        .map_err(ApiError::internal)?;
    let recommended_count = items.iter().filter(|i| i.recommended).count();
    Ok(Json(json!({
        "items": items,
        "query": query,
        "recommendedCount": recommended_count,
        "machine": {
            "cpu": hw.cpu_name,
            "totalRamBytes": hw.total_ram_bytes,
            "availableRamBytes": hw.available_ram_bytes,
            "unifiedMemory": hw.unified_memory,
            "gpu": hw.gpus.first().map(|g| g.name.clone()),
        },
    })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelQuery {
    repo_id: String,
}

async fn hub_model(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Query(q): Query<ModelQuery>,
) -> ApiResult<Json<HubModelDetail>> {
    require(&auth, "models:read")?;
    let hw = state.live_hardware();
    let detail = state
        .hub
        .model_detail(q.repo_id.trim(), &hw)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(detail))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DownloadRequest {
    repo_id: String,
    variant_key: String,
    /// Also fetch the repository's best speculative draft head (MTP / DFlash) when available.
    #[serde(default)]
    with_draft: bool,
    /// Also fetch the repository's multimodal projector (`mmproj`) for image input when available.
    #[serde(default)]
    with_projector: bool,
}

async fn hub_download(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<DownloadRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let hw = state.live_hardware();
    let (group_id, started) = state
        .hub
        .start_download(
            req.repo_id.trim(),
            req.variant_key.trim(),
            &hw,
            req.with_draft,
            req.with_projector,
        )
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({ "groupId": group_id, "started": started })))
}

async fn hub_cancel(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<GroupRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let cancelled = state.hub.cancel_group(req.group_id.trim());
    Ok(Json(
        json!({ "cancelled": cancelled, "groupId": req.group_id }),
    ))
}

// ---- inventory / doctor / repair ------------------------------------------

async fn inventory_view(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    let artifacts = state.db.list_artifacts(None).map_err(ApiError::internal)?;
    let stats: InventoryStats = inventory::stats_of(&artifacts, &state.config);
    let orphans: Vec<OrphanFile> = inventory::orphan_partials(&state.config, &artifacts);
    let incomplete: Vec<IncompleteGroup> = inventory::incomplete_groups(&artifacts);
    let partials: Vec<Value> = artifacts
        .iter()
        .filter(|a| a.status != STATUS_READY)
        .map(|a| {
            json!({
                "id": a.id, "name": a.name, "filename": a.filename, "group_id": a.group_id,
                "status": a.status, "error": a.error, "expected_bytes": a.expected_bytes,
                "downloaded_bytes": a.downloaded_bytes,
            })
        })
        .collect();
    Ok(Json(json!({
        "home": state.config.home,
        "artifacts": artifacts,
        "stats": stats,
        "orphanPartials": orphans,
        "incompleteGroups": incomplete,
        "incompleteFiles": partials,
        "generatedAt": now_secs(),
    })))
}

async fn doctor_view(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<DoctorReport>> {
    require(&auth, "models:read")?;
    let active: std::collections::HashSet<String> = state.hub.active_groups().into_iter().collect();
    let report = inventory::doctor_with_active(&state.config, &state.db, &active)
        .map_err(ApiError::internal)?;
    Ok(Json(report))
}

async fn repair_view(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:download")?;
    let active: std::collections::HashSet<String> = state.hub.active_groups().into_iter().collect();
    let reconciled = inventory::reconcile_with_active(&state.config, &state.db, &active)
        .map_err(ApiError::internal)?;
    // Remove only orphaned `.part` files inside our managed downloads folder
    // that are not referenced by any ledger row. This frees leaked disk space.
    let artifacts = state.db.list_artifacts(None).map_err(ApiError::internal)?;
    let mut removed_orphans = Vec::new();
    for orphan in inventory::orphan_partials(&state.config, &artifacts) {
        if let Ok(path) = state.config.safe_rel_path(&orphan.rel_path) {
            let in_downloads = path.starts_with(state.config.downloads_dir());
            if in_downloads && std::fs::remove_file(&path).is_ok() {
                removed_orphans.push(orphan.rel_path);
            }
        }
    }
    let started = resume_models(State(state.clone()), Extension(auth), None)
        .await?
        .0;
    Ok(Json(json!({
        "reconciled": reconciled,
        "removedOrphanPartials": removed_orphans,
        "resume": started,
    })))
}

// ---- API keys -------------------------------------------------------------

async fn list_keys(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require_admin(&auth)?;
    let keys = state.keys.list_keys().map_err(ApiError::internal)?;
    Ok(Json(json!({ "keys": keys, "availableScopes": ALL_SCOPES })))
}

#[derive(Deserialize)]
struct CreateKeyRequest {
    name: String,
    #[serde(default)]
    scopes: Vec<String>,
}

async fn create_key(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<CreateKeyRequest>,
) -> ApiResult<Json<Value>> {
    require_admin(&auth)?;
    let scopes = if req.scopes.is_empty() {
        vec!["chat".to_string(), "models:read".to_string()]
    } else {
        req.scopes
    };
    let (record, token) = state
        .keys
        .create_key(&req.name, &scopes)
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({
        "key": token,
        "record": record,
        "notice": "Copy this key now. MeowAI stores only its Argon2id hash and cannot show it again.",
    })))
}

async fn revoke_key(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    require_admin(&auth)?;
    if state.keys.is_desktop_session(&id) {
        return Err(ApiError::bad(
            "This is the desktop session key used by this app, so it cannot be revoked from here. To rotate it, delete run/local-api-key and restart MeowAI.",
        ));
    }
    let revoked = state.keys.revoke(&id).map_err(ApiError::internal)?;
    if !revoked {
        return Err(ApiError::not_found("API key not found or already revoked"));
    }
    Ok(Json(json!({ "revoked": true, "id": id })))
}

// ---- extensions (features, MCP servers, skills) ---------------------------

fn validate_extension_kind(kind: &str) -> ApiResult<()> {
    matches!(kind, "feature" | "mcp" | "skill" | "tool")
        .then_some(())
        .ok_or_else(|| ApiError::bad("kind must be one of: feature, mcp, skill, tool"))
}

async fn list_extensions(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "extensions")?;
    let extensions = state.db.list_extensions().map_err(ApiError::internal)?;
    Ok(Json(json!({ "extensions": extensions })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExtensionRequest {
    id: Option<String>,
    kind: String,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    config: Value,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_source")]
    source: String,
    version: Option<String>,
}

fn default_true() -> bool {
    true
}
fn default_source() -> String {
    "local".into()
}

async fn save_extension(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<ExtensionRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "extensions")?;
    validate_extension_kind(&req.kind)?;
    let name = req.name.trim();
    if name.is_empty() {
        return Err(ApiError::bad("extension name is required"));
    }
    let now = now_secs();
    let id = req
        .id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| inventory::stable_id("ext_", &format!("{}::{}", req.kind, name)));
    let existing = state.db.get_extension(&id).map_err(ApiError::internal)?;
    let ext = ExtensionRecord {
        id: id.clone(),
        kind: req.kind,
        name: name.to_string(),
        description: req.description,
        config: if req.config.is_null() {
            json!({})
        } else {
            req.config
        },
        enabled: req.enabled,
        source: req.source,
        version: req.version,
        installed_at: existing.as_ref().map(|e| e.installed_at).unwrap_or(now),
        updated_at: now,
    };
    state.db.save_extension(&ext).map_err(ApiError::internal)?;
    tools::invalidate_mcp_cache(&id);
    Ok(Json(json!({ "extension": ext })))
}

#[derive(Deserialize)]
struct ToggleExtension {
    enabled: bool,
}

async fn patch_extension(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
    Json(req): Json<ToggleExtension>,
) -> ApiResult<Json<Value>> {
    require(&auth, "extensions")?;
    let changed = state
        .db
        .set_extension_enabled(&id, req.enabled, now_secs())
        .map_err(ApiError::internal)?;
    if !changed {
        return Err(ApiError::not_found("extension not found"));
    }
    tools::invalidate_mcp_cache(&id);
    let ext = state.db.get_extension(&id).map_err(ApiError::internal)?;
    Ok(Json(json!({ "extension": ext })))
}

async fn delete_extension(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    require(&auth, "extensions")?;
    if let Some(ext) = state.db.get_extension(&id).map_err(ApiError::internal)? {
        if ext.source == "builtin" {
            return Err(ApiError::bad(
                "Built-in tools can be turned off but not deleted. Toggle them off in Extensions instead.",
            ));
        }
    }
    let removed = state.db.delete_extension(&id).map_err(ApiError::internal)?;
    tools::invalidate_mcp_cache(&id);
    if !removed {
        return Err(ApiError::not_found("extension not found"));
    }
    Ok(Json(json!({ "removed": true, "id": id })))
}

// ---- agent tools (internet, browser, computer, MCP) -----------------------

async fn list_tools(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    let tools = tools::all_tools(&state.db).await;
    Ok(Json(json!({ "tools": tools })))
}

async fn call_tool(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<tools::ToolCall>,
) -> ApiResult<Json<Value>> {
    // Tools can read the computer and browse the web, so invoking them requires
    // the "extensions" scope (the desktop session key has it; chat-only keys don't).
    require(&auth, "extensions")?;
    let name = req.name.clone();
    match tools::execute_tool(&state.config, &state.db, &name, req.arguments).await {
        Ok(result) => Ok(Json(json!({ "ok": true, "name": name, "result": result }))),
        Err(e) => Ok(Json(json!({ "ok": false, "name": name, "error": format!("{e:#}") }))),
    }
}


// ---- conversation context store (Context Streaming Engine archive) --------

async fn context_sessions_list(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    let sessions = context::list_sessions(&state.config).map_err(ApiError::internal)?;
    let (files, bytes) = context::disk_usage(&state.config);
    Ok(Json(json!({
        "sessions": sessions,
        "dir": context::sessions_dir(&state.config),
        "files": files,
        "bytes": bytes,
    })))
}

async fn context_session_get(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    if !context::valid_session_id(&id) {
        return Err(ApiError::bad("invalid session id"));
    }
    match context::get_session(&state.config, &id).map_err(ApiError::internal)? {
        Some(session) => Ok(Json(json!({ "session": session }))),
        None => Err(ApiError::not_found("session not found")),
    }
}

async fn context_session_put(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    if !context::valid_session_id(&id) {
        return Err(ApiError::bad("invalid session id"));
    }
    if body.len() > context::MAX_SESSION_BYTES {
        return Err(ApiError::bad(format!(
            "session is too large ({} MB; limit {} MB)",
            body.len() / (1024 * 1024),
            context::MAX_SESSION_BYTES / (1024 * 1024)
        )));
    }
    let value: Value =
        serde_json::from_slice(&body).map_err(|e| ApiError::bad(format!("invalid JSON body: {e}")))?;
    let meta = context::put_session(&state.config, &id, &value, &body)
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({ "session": meta })))
}

async fn context_session_delete(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    if !context::valid_session_id(&id) {
        return Err(ApiError::bad("invalid session id"));
    }
    let removed = context::delete_session(&state.config, &id).map_err(ApiError::internal)?;
    Ok(Json(json!({ "removed": removed, "id": id })))
}

/// Persist a client-built Graph Memory snapshot under `context/graph/<id>.json`.
async fn context_graph_put(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
    body: axum::body::Bytes,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    if !context::valid_session_id(&id) {
        return Err(ApiError::bad("invalid session id"));
    }
    if body.len() > context::MAX_GRAPH_BYTES {
        return Err(ApiError::bad(format!(
            "graph snapshot is too large ({} MB; limit {} MB)",
            body.len() / (1024 * 1024),
            context::MAX_GRAPH_BYTES / (1024 * 1024)
        )));
    }
    let path = context::put_graph(&state.config, &id, &body)
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({
        "saved": true,
        "bytes": body.len(),
        "path": path.display().to_string(),
    })))
}

// ---- voice: spoken replies + dictation -----------------------------------

async fn voice_voices(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    let voices = voice::list_voices().await;
    Ok(Json(json!({
        "tts": voice::tts_available(),
        "voices": voices,
        "speakChars": voice::MAX_SPEAK_CHARS,
        "whisper": voice::whisper_status(&state.config),
    })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpeakRequest {
    text: String,
    voice: Option<String>,
    rate: Option<i64>,
}

async fn voice_speak(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<SpeakRequest>,
) -> ApiResult<Response> {
    require(&auth, "chat")?;
    let bytes = voice::synth_wav(&state.config, &req.text, req.voice.as_deref(), req.rate)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::CONTENT_LENGTH, bytes.len().to_string())
        .body(Body::from(bytes))
        .map_err(|e| ApiError::internal(anyhow::anyhow!("could not build audio response: {e}")))
}

/// Streaming speech: returns raw PCM (LEI16, mono, 22050 Hz) as `say`
/// synthesises it, so playback can start in under a second instead of waiting
/// for the whole WAV. Sample format is advertised in `x-meowai-*` headers.
async fn voice_stream(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<SpeakRequest>,
) -> ApiResult<Response> {
    require(&auth, "chat")?;
    let rx = voice::spawn_pcm_stream(&state.config, &req.text, req.voice.as_deref(), req.rate)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CACHE_CONTROL, "no-store")
        .header("x-meowai-sample-rate", "22050")
        .header("x-meowai-channels", "1")
        .header("x-meowai-bits", "16")
        .body(Body::from_stream(stream))
        .map_err(|e| ApiError::internal(anyhow::anyhow!("could not build audio stream: {e}")))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TranscribeRequest {
    audio: String,
    language: Option<String>,
}

async fn voice_transcribe(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(req): Json<TranscribeRequest>,
) -> ApiResult<Json<Value>> {
    require(&auth, "chat")?;
    let text = voice::transcribe(&state.config, &req.audio, req.language.as_deref())
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({ "text": text })))
}

async fn settings_view(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    Ok(Json(json!({
        "home": state.config.home,
        "bind": state.config.bind.to_string(),
        "idleUnloadSecs": state.config.idle_unload_secs,
        "reserveRamMib": state.config.reserve_ram_mib,
        "startupTimeoutSecs": state.config.startup_timeout_secs,
        "hfEndpoint": state.config.hf_endpoint,
        "hfTokenConfigured": state.config.hf_token.is_some(),
        "localBootstrapEnabled": state.config.allow_local_bootstrap,
        "license": "MIT",
        "version": VERSION,
    })))
}

// ---- OpenAI-compatible gateway --------------------------------------------

fn openai_model_value(view: &ModelGroupView, created_at: i64) -> Value {
    json!({
        "id": view.group_id,
        "object": "model",
        "created": created_at,
        "owned_by": "meowai",
        "root": view.group_id,
        "repoId": view.repo_id,
        "variant": view.variant,
        "quantization": view.quant,
        "contextLength": view.fit.recommended_context,
        "fitTier": view.fit.tier,
        "fitLabel": view.fit.label,
        "status": view.status,
        "loaded": view.loaded,
    })
}

async fn openai_models(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    let loaded = state.engine.loaded().await;
    let groups = build_group_views(&state, &loaded);
    let data: Vec<Value> = groups
        .iter()
        .filter(|g| g.ready)
        .map(|g| openai_model_value(g, g.created_at))
        .collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn openai_model_one(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    require(&auth, "models:read")?;
    let loaded = state.engine.loaded().await;
    let groups = build_group_views(&state, &loaded);
    let view = groups
        .iter()
        .find(|g| g.group_id == id && g.ready)
        .ok_or_else(|| ApiError::not_found(format!("model '{id}' not found")))?;
    Ok(Json(openai_model_value(view, view.created_at)))
}

async fn openai_proxy(
    state: &AppState,
    auth: &AuthInfo,
    path: &str,
    mut body: Value,
) -> ApiResult<Response> {
    require(auth, "chat")?;
    if !body.is_object() {
        return Err(ApiError::bad("request body must be a JSON object"));
    }
    let requested = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let loaded = state
        .engine
        .ensure_model(requested.as_deref())
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    // Use the loaded model's canonical alias so any groupId/repo/filename works.
    body["model"] = json!(loaded.group_id);
    let proxy = state
        .engine
        .proxy_openai(path, &body)
        .await
        .map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(into_response(proxy))
}

fn into_response(proxy: ProxyResponse) -> Response {
    let mut builder = Response::builder().status(proxy.status);
    let headers = builder.headers_mut().expect("response builder");
    if let Ok(v) = HeaderValue::from_str(&proxy.content_type) {
        headers.insert(header::CONTENT_TYPE, v);
    }
    match proxy.body {
        ProxyBody::Json(bytes) => builder.body(Body::from(bytes)).unwrap_or_else(|_| {
            (StatusCode::INTERNAL_SERVER_ERROR, "invalid response").into_response()
        }),
        ProxyBody::Stream(stream) => {
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            headers.insert(
                HeaderName::from_static("x-accel-buffering"),
                HeaderValue::from_static("no"),
            );
            let mapped = stream.map(|item| item.map_err(|e| std::io::Error::other(e.to_string())));
            builder
                .body(Body::from_stream(mapped))
                .unwrap_or_else(|_| (StatusCode::BAD_GATEWAY, "stream error").into_response())
        }
    }
}

async fn openai_chat(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    openai_proxy(&state, &auth, "/v1/chat/completions", body).await
}

async fn openai_completions(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    openai_proxy(&state, &auth, "/v1/completions", body).await
}

async fn openai_embeddings(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    openai_proxy(&state, &auth, "/v1/embeddings", body).await
}

async fn openai_responses(
    State(state): State<AppState>,
    Extension(auth): Extension<AuthInfo>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    openai_proxy(&state, &auth, "/v1/responses", body).await
}

/// Start the HTTP server and background idle reaper.
pub async fn serve(state: AppState) -> anyhow::Result<()> {
    let addr = state.config.bind;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    let local = listener.local_addr()?;
    tracing::info!(%local, home = %state.config.home.display(), "MeowAI daemon listening");

    let reaper_state = state.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(30));
        loop {
            tick.tick().await;
            reaper_state.engine.unload_if_idle().await;
        }
    });

    // Pick unfinished downloads back up after a daemon/app restart so an
    // interrupted transfer never needs manual intervention.
    let resume_state = state.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1200)).await;
        let mut groups: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for a in resume_state.db.list_artifacts(Some("model")).unwrap_or_default() {
            if a.status == STATUS_INTERRUPTED && a.downloaded_bytes > 0 {
                if let Some(gid) = a.group_id {
                    groups.insert(gid);
                }
            }
        }
        for gid in groups {
            match resume_state.hub.resume_group(&gid) {
                Ok(true) => tracing::info!(group = %gid, "auto-resumed interrupted download"),
                Ok(false) => {}
                Err(e) => tracing::warn!(group = %gid, error = %e, "could not auto-resume download"),
            }
        }
    });

    let shutdown_state = state.clone();
    let app = build_router(state);
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
    .context("HTTP server error")?;
    // Tier down the model process on exit so no orphan llama-server stays alive.
    shutdown_state.engine.unload_now().await;
    // Last line of defence: sweep any orphaned llama-server for this home.
    let reaped = crate::engine::reap_orphaned_llamas(&shutdown_state.config);
    if reaped > 0 {
        tracing::warn!(count = reaped, "reaped stray llama-server during shutdown");
    }
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    // Desktop lifecycle: the Tauri shell passes MEOWAI_PARENT_PID. If the
    // shell disappears for any reason (crash, SIGKILL, force quit), the
    // daemon stops serving and unloads its model instead of lingering.
    let parent_gone = async {
        let parent = std::env::var("MEOWAI_PARENT_PID")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok());
        let Some(parent) = parent else {
            std::future::pending::<()>().await;
            return;
        };
        loop {
            tokio::time::sleep(Duration::from_millis(400)).await;
            if !crate::engine::process_alive(parent) {
                tracing::warn!(parent, "desktop parent exited; shutting down daemon");
                break;
            }
        }
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
        _ = parent_gone => {},
    }
}

// Avoid dead-code warnings for route helpers imported for completeness.
#[allow(dead_code)]
fn _type_checks() {
    let _ = Duration::from_secs(0);
    dotenv_placeholder();
    let _ = STATUS_FAILED;
}

fn dotenv_placeholder() {}
