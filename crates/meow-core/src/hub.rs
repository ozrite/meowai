//! Hugging Face model hub client + accountable, resumable download manager.
//!
//! Every downloaded byte lands inside the MeowAI root:
//!   downloads/<artifact-id>.part  →  models/<repo>/<filename>
//! SQLite records the expected size/hash, progress, status, and shard group.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use reqwest::{header, Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

use crate::{
    config::Config,
    db::{
        now_secs, Artifact, Db, STATUS_DOWNLOADING, STATUS_FAILED, STATUS_INTERRUPTED,
        STATUS_PENDING, STATUS_READY, STATUS_VERIFYING,
    },
    fit::{self, FitEstimate, FitInput, FitTier},
    gguf::{self, parse_shard},
    hardware::HardwareSnapshot,
    inventory::stable_id,
};

const USER_AGENT: &str = concat!(
    "MeowAI/",
    env!("CARGO_PKG_VERSION"),
    " (open-source local inference)"
);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubFile {
    pub filename: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub shard_index: Option<u32>,
    pub shard_total: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubVariant {
    pub key: String,
    pub label: String,
    pub quant: Option<String>,
    pub files: Vec<HubFile>,
    pub total_bytes: u64,
    pub group_id: String,
    pub fit: FitEstimate,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubModelDetail {
    pub repo_id: String,
    pub author: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub last_modified: Option<String>,
    pub gated: Value,
    pub tags: Vec<String>,
    pub uncensored: bool,
    pub license: Option<String>,
    pub total_repo_bytes: u64,
    /// Variant key the Fit Engine recommends for this machine (best quality that fits).
    pub recommended_variant_key: Option<String>,
    pub variants: Vec<HubVariant>,
    /// Optional speculative-decoding draft heads (MTP / DFlash) published by the repo.
    /// Downloading one lets the engine decode Stream models noticeably faster.
    #[serde(default)]
    pub draft_heads: Vec<DraftHead>,
    /// Optional multimodal projector (`mmproj-*.gguf`) that unlocks image input.
    #[serde(default)]
    pub projectors: Vec<Projector>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Projector {
    pub filename: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    pub label: String,
    pub quant: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftHead {
    pub filename: String,
    pub size: Option<u64>,
    pub sha256: Option<String>,
    /// "mtp" (multi-token prediction head) or "dflash" (diffusion-style draft head).
    pub kind: String,
    pub label: String,
    pub quant: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubSearchItem {
    pub id: String,
    pub author: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub last_modified: Option<String>,
    pub gated: Value,
    pub tags: Vec<String>,
    pub uncensored: bool,
    pub approx_repo_bytes: u64,
    /// Machine-aware recommendation computed from the repo's real GGUF variants.
    #[serde(default)]
    pub fit: Option<FitEstimate>,
    #[serde(default)]
    pub best_variant_key: Option<String>,
    #[serde(default)]
    pub best_variant_label: Option<String>,
    #[serde(default)]
    pub best_variant_bytes: Option<u64>,
    #[serde(default)]
    pub variant_count: usize,
    #[serde(default)]
    pub params_b: Option<f64>,
    #[serde(default)]
    pub is_moe: bool,
    /// True when the best variant fits fully (or with careful offload) on THIS machine.
    #[serde(default)]
    pub recommended: bool,
    /// 0–100 suitability score for the machine underneath (higher is better).
    #[serde(default)]
    pub suitability: u8,
    /// Human-readable explanation of the pick, e.g. "Fits fully on this machine — best pick: …".
    #[serde(default)]
    pub recommendation: Option<String>,
}

/// Result of picking the most suitable quant for the current machine.
#[derive(Clone, Debug)]
pub struct SearchPick {
    pub index: usize,
    pub score: u8,
    pub recommended: bool,
    pub reason: String,
}

/// Best-fit quant policy for a search result on the current machine:
/// - if any variant runs *great*, pick the highest-quality one (then smallest);
/// - else if any fits with offload, pick the highest-quality one;
/// - else if disk-streaming is possible, pick the smallest (least streaming);
/// - else pick the smallest "too big" variant and do not recommend it.
pub fn choose_recommended_variant(variants: &[HubVariant], downloads: u64) -> Option<SearchPick> {
    let candidates: Vec<(usize, &HubVariant)> = variants
        .iter()
        .enumerate()
        .filter(|(_, v)| v.total_bytes > 0)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    let tier_of = |tier: FitTier| -> Vec<(usize, &HubVariant)> {
        candidates
            .iter()
            .filter(|(_, v)| v.fit.tier == tier)
            .map(|(i, v)| (*i, *v))
            .collect()
    };
    let pick_best_quality = |list: &[(usize, &HubVariant)]| -> usize {
        let mut best = list[0];
        for &(i, v) in list.iter().skip(1) {
            let qa = quant_quality_rank(best.1.quant.as_deref(), &best.1.label);
            let qb = quant_quality_rank(v.quant.as_deref(), &v.label);
            if qb > qa || (qb == qa && v.total_bytes < best.1.total_bytes) {
                best = (i, v);
            }
        }
        best.0
    };
    let great = tier_of(FitTier::Great);
    let good = tier_of(FitTier::Good);
    let offload = tier_of(FitTier::Offload);
    let (idx, tier_rank) = if !great.is_empty() {
        (pick_best_quality(&great), 0u8)
    } else if !good.is_empty() {
        (pick_best_quality(&good), 1u8)
    } else if !offload.is_empty() {
        let smallest = offload.iter().min_by_key(|(_, v)| v.total_bytes)?;
        (smallest.0, 2u8)
    } else {
        let smallest = candidates.iter().min_by_key(|(_, v)| v.total_bytes)?;
        (smallest.0, 3u8)
    };
    let v = &variants[idx];
    let q = quant_quality_rank(v.quant.as_deref(), &v.label);
    let pop = ((downloads.max(1) as f64).log10() * 1.6).min(8.0);
    // Sparse-MoE models that exceed memory are still first-class on MeowAI: the
    // Stream Engine keeps a hot-expert cache on GPU and streams cold experts from SSD.
    let stream_recommended = tier_rank == 2 && v.fit.is_moe;
    let base = match tier_rank {
        0 => 92.0,
        1 => 78.0,
        2 if stream_recommended => 66.0,
        2 => 48.0,
        _ => 12.0,
    };
    let qbonus = if tier_rank <= 1 {
        ((q - 1).max(0) as f64 * 0.11).min(7.0)
    } else {
        0.0
    };
    let score = ((base + qbonus + pop).min(100.0)).round().clamp(0.0, 100.0) as u8;
    let recommended = tier_rank <= 1 || stream_recommended;
    let reason = match tier_rank {
        0 => format!("Fits fully on this machine — best pick: {}", v.label),
        1 => format!("Fits with careful context sizing — best pick: {}", v.label),
        2 if stream_recommended => format!(
            "Larger than memory — runs via the MeowAI Stream Engine ({})",
            v.label
        ),
        2 => format!("Larger than memory — will spill to RAM/SSD ({})", v.label),
        _ => format!("Too large for this machine's memory budget ({})", v.label),
    };
    Some(SearchPick {
        index: idx,
        score,
        recommended,
        reason,
    })
}

/// Quality ordering for quant labels (tenths: 900 = Q8_0 … 100 = IQ1). Used to pick
/// the *best-quality* quant that still fits the machine, not merely the first one.
pub fn quant_quality_rank(quant: Option<&str>, label: &str) -> i32 {
    let text = format!("{} {}", quant.unwrap_or(""), label).to_uppercase();
    let has = |needle: &str| text.contains(needle);
    if has("Q8_0") || has("Q8_K") {
        900
    } else if has("Q6_K") {
        800
    } else if has("Q5_K_M") || has("Q5_K_XL") {
        750
    } else if has("Q5_K_S") || has("Q5_1") {
        700
    } else if has("Q5_0") {
        680
    } else if has("UD-Q4_K_XL") || has("Q4_K_XL") || has("Q4_K_M") || has("UD-Q4_K_M") {
        650
    } else if has("Q4_K_S") || has("Q4_1") {
        600
    } else if has("Q4_0") {
        570
    } else if has("IQ4_XS") || has("IQ4_NL") {
        550
    } else if has("Q3_K_L") {
        500
    } else if has("UD-Q3_K_XL") || has("Q3_K_XL") {
        480
    } else if has("Q3_K_M") || has("IQ3_M") {
        450
    } else if has("Q3_K_S") || has("IQ3_S") || has("IQ3_XS") || has("IQ3_XXS") {
        380
    } else if has("Q2_K") {
        300
    } else if has("IQ2_M") {
        240
    } else if has("IQ2_S") || has("IQ2_XS") || has("IQ2_XXS") {
        200
    } else if has("IQ1") {
        100
    } else {
        400
    }
}

/// Parse a parameter count like "35B", "0.8B", "1.5B" or "2.8T" out of a repo id or tags.
pub fn parse_params_b(repo_id: &str, tags: &[String]) -> Option<f64> {
    fn scan(text: &str) -> Option<f64> {
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let c = bytes[i] as char;
            let prev_alnum = i > 0 && (bytes[i - 1] as char).is_ascii_alphanumeric();
            if c.is_ascii_digit() && !prev_alnum {
                let start = i;
                while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() {
                    let unit = (bytes[i] as char).to_ascii_uppercase();
                    let next_ok = i + 1 >= bytes.len() || !(bytes[i + 1] as char).is_ascii_alphanumeric();
                    if (unit == 'B' || unit == 'T') && next_ok {
                        if let Ok(n) = text[start..i].parse::<f64>() {
                            if n > 0.0 && n <= 2000.0 {
                                return Some(if unit == 'T' { n * 1000.0 } else { n });
                            }
                        }
                    }
                }
                continue;
            }
            i += 1;
        }
        None
    }
    let base = repo_id.rsplit('/').next().unwrap_or(repo_id);
    scan(base).or_else(|| tags.iter().find_map(|t| scan(t)))
}

fn apply_recommendation(item: &mut HubSearchItem, detail: &HubModelDetail) {
    item.variant_count = detail.variants.len();
    item.params_b = parse_params_b(&item.id, &item.tags);
    item.is_moe = detail.variants.iter().any(|v| v.fit.is_moe);
    if let Some(pick) = choose_recommended_variant(&detail.variants, item.downloads) {
        let v = &detail.variants[pick.index];
        if v.fit.is_moe {
            item.is_moe = true;
        }
        item.fit = Some(v.fit.clone());
        item.best_variant_key = Some(v.key.clone());
        item.best_variant_label = Some(v.label.clone());
        item.best_variant_bytes = Some(v.total_bytes);
        item.suitability = pick.score;
        item.recommended = pick.recommended;
        item.recommendation = Some(pick.reason);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubPreset {
    pub id: String,
    pub title: String,
    pub repo_id: String,
    pub blurb: String,
    pub tags: Vec<String>,
    pub featured: bool,
}

pub fn presets() -> Vec<HubPreset> {
    vec![
        HubPreset {
            id: "qwen4-35b-uncensored".into(),
            title: "Qwen4 35B-A3B Uncensored".into(),
            repo_id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            blurb: "Sparse MoE, abliterated community GGUFs. Pick IQ2/IQ3 for 16 GB; IQ4_XS+ shines with a GPU.".into(),
            tags: vec!["uncensored".into(), "moe".into(), "35B-A3B".into(), "gguf".into()],
            featured: true,
        },
        HubPreset {
            id: "qwen35-4b-heretic".into(),
            title: "Qwen3.5 4B UNCENSORED heretic".into(),
            repo_id: "mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF".into(),
            blurb: "Small, fast uncensored dense model with single-file GGUF quants. Great starter on 8–16 GB machines.".into(),
            tags: vec!["uncensored".into(), "starter".into(), "4B".into(), "gguf".into()],
            featured: true,
        },
        HubPreset {
            id: "qwen35-9b-heretic".into(),
            title: "Qwen3.5 9B UNCENSORED heretic".into(),
            repo_id: "mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF".into(),
            blurb: "Bigger sibling of the 4B heretic — noticeably stronger, still comfortable on a 16 GB machine at Q3_K_M/Q4_K_M.".into(),
            tags: vec!["uncensored".into(), "9B".into(), "gguf".into()],
            featured: false,
        },
        HubPreset {
            id: "deepseek-v41-flash".into(),
            title: "DeepSeek V4.1 Flash 1214".into(),
            repo_id: "unsloth/DeepSeek-V4.1-Flash-1214-GGUF".into(),
            blurb: "Frontier sparse MoE. Needs substantial RAM/VRAM; MeowAI reports honest fit before download.".into(),
            tags: vec!["frontier".into(), "moe".into(), "deepseek".into(), "gguf".into()],
            featured: true,
        },
        HubPreset {
            id: "kimi-k3".into(),
            title: "Kimi K3".into(),
            repo_id: "unsloth/Kimi-K3-GGUF".into(),
            blurb: "2.8T-parameter sparse MoE. On small machines it can only disk-stream; expect seconds per token.".into(),
            tags: vec!["frontier".into(), "moe".into(), "kimi".into(), "gguf".into()],
            featured: false,
        },
    ]
}

#[derive(Clone)]
pub struct Hub {
    config: Config,
    db: Arc<Db>,
    http: Client,
    endpoint: String,
    hf_token: Option<String>,
    reserve_ram_mib: u64,
    active: Arc<Mutex<HashMap<String, CancellationToken>>>,
    /// Repo metadata cache (raw Hugging Face JSON, 10-minute TTL) so search
    /// enrichment and opening a repo don't refetch the same repo repeatedly.
    meta_cache: Arc<RwLock<HashMap<String, (Instant, Arc<Value>)>>>,
}

const META_CACHE_TTL: Duration = Duration::from_secs(600);

impl Hub {
    pub fn new(config: Config, db: Arc<Db>) -> Result<Self> {
        let http = Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(300))
            .build()
            .context("building HTTP client")?;
        Ok(Self {
            endpoint: config.hf_endpoint.clone(),
            hf_token: config.hf_token.clone(),
            reserve_ram_mib: config.reserve_ram_mib,
            config,
            db,
            http,
            active: Arc::new(Mutex::new(HashMap::new())),
            meta_cache: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.hf_token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    pub fn active_groups(&self) -> Vec<String> {
        self.active.lock().keys().cloned().collect()
    }

    pub fn group_id_for(repo_id: &str, variant_key: &str) -> String {
        stable_id("mdl_", &format!("{repo_id}::{variant_key}"))
    }

    fn encode_path(path: &str) -> String {
        path.split('/')
            .map(|seg| urlencoding::encode(seg).into_owned())
            .collect::<Vec<_>>()
            .join("/")
    }

    pub async fn search(
        &self,
        query: &str,
        limit: usize,
        uncensored_only: bool,
        hardware: &HardwareSnapshot,
        sort_by_fit: bool,
    ) -> Result<Vec<HubSearchItem>> {
        let limit = limit.clamp(1, 50);
        let mut req = self
            .http
            .get(format!("{}/api/models", self.endpoint))
            .query(&[
                ("search", query.trim().to_string()),
                ("filter", "gguf".to_string()),
                ("sort", "downloads".to_string()),
                ("direction", "-1".to_string()),
                ("limit", limit.to_string()),
                ("full", "false".to_string()),
            ]);
        req = self.auth(req);
        let resp = req.send().await.context("searching Hugging Face")?;
        if !resp.status().is_success() {
            return Err(anyhow!("Hugging Face returned HTTP {}", resp.status()));
        }
        let rows: Vec<Value> = resp.json().await.context("decoding Hugging Face search")?;
        let mut out = Vec::new();
        for row in rows {
            let id = row
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if id.is_empty() {
                continue;
            }
            let tags = value_strings(row.get("tags"));
            let uncensored = looks_uncensored(&id, &tags);
            if uncensored_only && !uncensored {
                continue;
            }
            out.push(HubSearchItem {
                author: id.split('/').next().map(str::to_string),
                id,
                downloads: row.get("downloads").and_then(Value::as_u64).unwrap_or(0),
                likes: row.get("likes").and_then(Value::as_u64).unwrap_or(0),
                pipeline_tag: row
                    .get("pipeline_tag")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                last_modified: row
                    .get("lastModified")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                gated: row.get("gated").cloned().unwrap_or(Value::Bool(false)),
                tags,
                uncensored,
                approx_repo_bytes: row
                    .get("usedStorage")
                    .or_else(|| row.get("used_storage"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                fit: None,
                best_variant_key: None,
                best_variant_label: None,
                best_variant_bytes: None,
                variant_count: 0,
                params_b: None,
                is_moe: false,
                recommended: false,
                suitability: 0,
                recommendation: None,
            });
        }

        // Machine-aware enrichment: pull each repo's file list (cached, bounded
        // concurrency) and estimate how the best quant fits *this* machine.
        // Recommendations describe what the machine can run (total RAM / VRAM,
        // like a compatibility badge), not the transient free memory right now.
        let mut cap_hw = hardware.clone();
        cap_hw.available_ram_bytes = cap_hw.total_ram_bytes;
        for g in &mut cap_hw.gpus {
            if let Some(total) = g.vram_total_bytes {
                g.vram_free_bytes = Some(total);
            }
        }
        let sem = Arc::new(tokio::sync::Semaphore::new(8));
        let tasks: Vec<_> = out
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let this = self;
                let sem = sem.clone();
                let repo_id = item.id.clone();
                let hw = cap_hw.clone();
                async move {
                    let _permit = sem.acquire().await.ok()?;
                    let body = this.fetch_repo_value(&repo_id).await.ok()?;
                    let detail = build_model_detail(&repo_id, &body, &hw, this.reserve_ram_mib);
                    Some((idx, detail))
                }
            })
            .collect();
        let enriched = futures_util::future::join_all(tasks).await;
        for (idx, detail) in enriched.into_iter().flatten() {
            if let Some(item) = out.get_mut(idx) {
                apply_recommendation(item, &detail);
            }
        }

        if sort_by_fit {
            let rank_of = |item: &HubSearchItem| {
                item.fit
                    .as_ref()
                    .map(|f| f.tier.rank())
                    .unwrap_or(u8::MAX)
            };
            out.sort_by(|a, b| {
                b.recommended
                    .cmp(&a.recommended)
                    .then_with(|| rank_of(a).cmp(&rank_of(b)))
                    .then_with(|| b.suitability.cmp(&a.suitability))
                    .then_with(|| b.downloads.cmp(&a.downloads))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
        Ok(out)
    }

    /// Fetch a repo's full metadata JSON (`?blobs=true`), cached in memory for 10 minutes.
    async fn fetch_repo_value(&self, repo_id: &str) -> Result<Arc<Value>> {
        validate_repo_id(repo_id)?;
        if let Some((at, body)) = self.meta_cache.read().get(repo_id).cloned() {
            if at.elapsed() < META_CACHE_TTL {
                return Ok(body);
            }
        }
        let url = format!(
            "{}/api/models/{}?blobs=true",
            self.endpoint,
            Self::encode_path(repo_id)
        );
        let resp = self
            .auth(self.http.get(url))
            .send()
            .await
            .with_context(|| format!("fetching {repo_id}"))?;
        if resp.status() == StatusCode::UNAUTHORIZED || resp.status() == StatusCode::FORBIDDEN {
            return Err(anyhow!(
                "Hugging Face refused access to {repo_id} (HTTP {}). Set HF_TOKEN for gated/private repositories.",
                resp.status().as_u16()
            ));
        }
        if !resp.status().is_success() {
            return Err(anyhow!(
                "Hugging Face returned HTTP {} for {repo_id}",
                resp.status().as_u16()
            ));
        }
        let body: Value = resp.json().await.context("decoding model metadata")?;
        let body = Arc::new(body);
        let mut cache = self.meta_cache.write();
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(repo_id.to_string(), (Instant::now(), body.clone()));
        Ok(body)
    }

    pub async fn model_detail(
        &self,
        repo_id: &str,
        hardware: &HardwareSnapshot,
    ) -> Result<HubModelDetail> {
        let body = self.fetch_repo_value(repo_id).await?;
        Ok(build_model_detail(
            repo_id,
            &body,
            hardware,
            self.reserve_ram_mib,
        ))
    }

    /// Create (or reuse) artifact records for one variant and start/resume downloads.
    /// When `with_draft` is true and the repo publishes a draft head, the best one is
    /// queued in the same group so the engine can accelerate decoding automatically.
    pub async fn start_download(
        &self,
        repo_id: &str,
        variant_key: &str,
        hardware: &HardwareSnapshot,
        with_draft: bool,
        with_projector: bool,
    ) -> Result<(String, bool)> {
        let detail = self.model_detail(repo_id, hardware).await?;
        let variant = detail
            .variants
            .iter()
            .find(|v| v.key == variant_key)
            .ok_or_else(|| anyhow!("variant '{variant_key}' was not found in {repo_id}"))?;
        let now = now_secs();
        for (order, f) in variant.files.iter().enumerate() {
            validate_filename(&f.filename)?;
            let id = stable_id("art_", &format!("{repo_id}::{}", f.filename));
            let existing = self.db.get_artifact(&id)?;
            let artifact = Artifact {
                id,
                kind: "model".into(),
                source: "hub".into(),
                repo_id: Some(repo_id.to_string()),
                filename: f.filename.clone(),
                name: repo_id.to_string(),
                rel_path: format!("models/{}/{}", repo_id, f.filename),
                url: format!(
                    "{}/{}/resolve/main/{}?download=true",
                    self.endpoint,
                    Self::encode_path(repo_id),
                    Self::encode_path(&f.filename)
                ),
                expected_bytes: f.size,
                downloaded_bytes: existing.as_ref().map(|e| e.downloaded_bytes).unwrap_or(0),
                sha256: f.sha256.clone(),
                status: if existing
                    .as_ref()
                    .map(|e| e.status == STATUS_READY)
                    .unwrap_or(false)
                {
                    STATUS_READY.to_string()
                } else {
                    STATUS_PENDING.to_string()
                },
                error: None,
                group_id: Some(variant.group_id.clone()),
                group_order: order as i32,
                shard_index: f.shard_index,
                shard_total: f.shard_total,
                variant: Some(variant.label.clone()),
                created_at: existing.as_ref().map(|e| e.created_at).unwrap_or(now),
                updated_at: now,
                completed_at: existing.as_ref().and_then(|e| e.completed_at),
            };
            self.db.save_artifact(&artifact)?;
        }
        if with_draft {
            if let Some(head) = detail.draft_heads.first() {
                self.save_draft_artifact(repo_id, &variant.group_id, head, 1000, now)?;
            }
        }
        if with_projector {
            if let Some(proj) = detail.projectors.first() {
                self.save_projector_artifact(repo_id, &variant.group_id, proj, 1001, now)?;
            }
        }
        let started = self.spawn_worker(variant.group_id.clone());
        Ok((variant.group_id.clone(), started))
    }

    fn save_draft_artifact(
        &self,
        repo_id: &str,
        group_id: &str,
        head: &DraftHead,
        order: i32,
        now: i64,
    ) -> Result<()> {
        validate_filename(&head.filename)?;
        let id = stable_id("art_", &format!("{repo_id}::{}", head.filename));
        let existing = self.db.get_artifact(&id)?;
        let artifact = Artifact {
            id,
            kind: "draft".into(),
            source: "hub".into(),
            repo_id: Some(repo_id.to_string()),
            filename: head.filename.clone(),
            name: repo_id.to_string(),
            rel_path: format!("models/{}/{}", repo_id, head.filename),
            url: format!(
                "{}/{}/resolve/main/{}?download=true",
                self.endpoint,
                Self::encode_path(repo_id),
                Self::encode_path(&head.filename)
            ),
            expected_bytes: head.size,
            downloaded_bytes: existing.as_ref().map(|e| e.downloaded_bytes).unwrap_or(0),
            sha256: head.sha256.clone(),
            status: if existing
                .as_ref()
                .map(|e| e.status == STATUS_READY)
                .unwrap_or(false)
            {
                STATUS_READY.to_string()
            } else {
                STATUS_PENDING.to_string()
            },
            error: None,
            group_id: Some(group_id.to_string()),
            group_order: order,
            shard_index: None,
            shard_total: None,
            variant: Some(head.label.clone()),
            created_at: existing.as_ref().map(|e| e.created_at).unwrap_or(now),
            updated_at: now,
            completed_at: existing.as_ref().and_then(|e| e.completed_at),
        };
        self.db.save_artifact(&artifact)?;
        Ok(())
    }

    /// Fetch the best draft head (MTP / DFlash) for an already-known model group.
    pub async fn start_draft_download(
        &self,
        repo_id: &str,
        group_id: &str,
        filename: Option<&str>,
        hardware: &HardwareSnapshot,
    ) -> Result<(String, bool)> {
        let detail = self.model_detail(repo_id, hardware).await?;
        let head = match filename {
            Some(f) => detail
                .draft_heads
                .iter()
                .find(|h| h.filename == f)
                .ok_or_else(|| anyhow!("'{f}' is not a draft head published by {repo_id}"))?,
            None => detail
                .draft_heads
                .first()
                .ok_or_else(|| anyhow!("{repo_id} does not publish an MTP or DFlash draft head"))?,
        };
        if self.db.find_artifacts_by_group(group_id)?.is_empty() {
            return Err(anyhow!("model group not found"));
        }
        self.save_draft_artifact(repo_id, group_id, head, 1000, now_secs())?;
        let started = self.spawn_worker(group_id.to_string());
        Ok((head.filename.clone(), started))
    }

    /// Fetch the best multimodal projector (`mmproj`) for an already-known model group.
    pub async fn start_projector_download(
        &self,
        repo_id: &str,
        group_id: &str,
        filename: Option<&str>,
        hardware: &HardwareSnapshot,
    ) -> Result<(String, bool)> {
        let detail = self.model_detail(repo_id, hardware).await?;
        let proj = match filename {
            Some(f) => detail
                .projectors
                .iter()
                .find(|p| p.filename == f)
                .ok_or_else(|| anyhow!("'{f}' is not a vision projector published by {repo_id}"))?,
            None => detail
                .projectors
                .first()
                .ok_or_else(|| anyhow!("{repo_id} does not publish a multimodal projector (mmproj)"))?,
        };
        if self.db.find_artifacts_by_group(group_id)?.is_empty() {
            return Err(anyhow!("model group not found"));
        }
        self.save_projector_artifact(repo_id, group_id, proj, 1001, now_secs())?;
        let started = self.spawn_worker(group_id.to_string());
        Ok((proj.filename.clone(), started))
    }

    fn save_projector_artifact(
        &self,
        repo_id: &str,
        group_id: &str,
        proj: &Projector,
        order: i32,
        now: i64,
    ) -> Result<()> {
        validate_filename(&proj.filename)?;
        let id = stable_id("art_", &format!("{repo_id}::{}", proj.filename));
        let existing = self.db.get_artifact(&id)?;
        let artifact = Artifact {
            id,
            kind: "projector".into(),
            source: "hub".into(),
            repo_id: Some(repo_id.to_string()),
            filename: proj.filename.clone(),
            name: repo_id.to_string(),
            rel_path: format!("models/{}/{}", repo_id, proj.filename),
            url: format!(
                "{}/{}/resolve/main/{}?download=true",
                self.endpoint,
                Self::encode_path(repo_id),
                Self::encode_path(&proj.filename)
            ),
            expected_bytes: proj.size,
            downloaded_bytes: existing.as_ref().map(|e| e.downloaded_bytes).unwrap_or(0),
            sha256: proj.sha256.clone(),
            status: if existing
                .as_ref()
                .map(|e| e.status == STATUS_READY)
                .unwrap_or(false)
            {
                STATUS_READY.to_string()
            } else {
                STATUS_PENDING.to_string()
            },
            error: None,
            group_id: Some(group_id.to_string()),
            group_order: order,
            shard_index: None,
            shard_total: None,
            variant: Some(proj.label.clone()),
            created_at: existing.as_ref().map(|e| e.created_at).unwrap_or(now),
            updated_at: now,
            completed_at: existing.as_ref().and_then(|e| e.completed_at),
        };
        self.db.save_artifact(&artifact)?;
        Ok(())
    }

    /// Resume a previously interrupted/failed group using its stored artifacts.
    pub fn resume_group(&self, group_id: &str) -> Result<bool> {
        let artifacts = self.db.find_artifacts_by_group(group_id)?;
        if artifacts.is_empty() {
            return Err(anyhow!("model group not found"));
        }
        if artifacts.iter().all(|a| a.status == STATUS_READY) {
            return Ok(false);
        }
        Ok(self.spawn_worker(group_id.to_string()))
    }

    fn spawn_worker(&self, group_id: String) -> bool {
        {
            let mut active = self.active.lock();
            if active.contains_key(&group_id) {
                return false;
            }
            active.insert(group_id.clone(), CancellationToken::new());
        }
        let this = self.clone();
        let token = self.active.lock().get(&group_id).cloned().expect("token");
        tokio::spawn(async move {
            if let Err(e) = this.run_worker(&group_id, &token).await {
                tracing::warn!(group = %group_id, error = %e, "download worker ended with error");
            }
            this.active.lock().remove(&group_id);
        });
        true
    }

    pub fn cancel_group(&self, group_id: &str) -> bool {
        if let Some(tok) = self.active.lock().get(group_id) {
            tok.cancel();
            true
        } else {
            false
        }
    }

    pub async fn stop_group(&self, group_id: &str) {
        if !self.cancel_group(group_id) {
            return;
        }
        for _ in 0..100 {
            if !self.active.lock().contains_key(group_id) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn run_worker(&self, group_id: &str, token: &CancellationToken) -> Result<()> {
        let artifacts = self.db.find_artifacts_by_group(group_id)?;
        for a in artifacts {
            if a.status == STATUS_READY {
                continue;
            }
            if token.is_cancelled() {
                self.mark_interrupted(&a, "Cancelled; partial kept for resume")?;
                return Ok(());
            }
            let mut attempt = 0u32;
            loop {
                attempt += 1;
                match self.download_one(&a, token).await {
                    Ok(()) => break,
                    Err(DownloadError::Cancelled) => {
                        self.mark_interrupted(&a, "Cancelled; partial kept for resume")?;
                        return Ok(());
                    }
                    Err(DownloadError::Other(e)) => {
                        let msg = e.to_string();
                        let fatal = msg.contains("unauthorized")
                            || msg.contains("SHA-256 mismatch")
                            || msg.contains("rejected resume range");
                        if fatal || attempt >= MAX_DOWNLOAD_ATTEMPTS {
                            self.patch(&a, |x| {
                                x.status = STATUS_FAILED.into();
                                x.error = Some(msg);
                            })?;
                            return Err(e);
                        }
                        // Transient network or server hiccup: stay in the
                        // "downloading" state and resume from what is already
                        // on disk instead of failing the whole download.
                        tracing::warn!(
                            group = %group_id,
                            file = %a.filename,
                            attempt,
                            error = %msg,
                            "download interrupted; retrying from partial"
                        );
                        self.patch(&a, |x| {
                            x.status = STATUS_DOWNLOADING.into();
                            x.error = None;
                        })?;
                        let wait = Duration::from_secs((1u64 << (attempt - 1).min(3)).min(8));
                        tokio::select! {
                            _ = token.cancelled() => {
                                self.mark_interrupted(&a, "Cancelled; partial kept for resume")?;
                                return Ok(());
                            }
                            _ = tokio::time::sleep(wait) => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn mark_interrupted(&self, a: &Artifact, why: &str) -> Result<()> {
        let existing = self
            .db
            .get_artifact(&a.id)?
            .ok_or_else(|| anyhow!("artifact vanished"))?;
        if existing.status == STATUS_READY {
            return Ok(());
        }
        self.patch(&existing, |x| {
            x.status = STATUS_INTERRUPTED.into();
            x.error = Some(why.into());
        })
    }

    fn patch(&self, a: &Artifact, f: impl FnOnce(&mut Artifact)) -> Result<()> {
        let mut cur = self
            .db
            .get_artifact(&a.id)?
            .ok_or_else(|| anyhow!("artifact '{}' no longer in ledger", a.filename))?;
        f(&mut cur);
        cur.updated_at = now_secs();
        self.db.save_artifact(&cur)
    }

    async fn download_one(
        &self,
        a: &Artifact,
        token: &CancellationToken,
    ) -> Result<(), DownloadError> {
        let final_path = self
            .config
            .safe_rel_path(&a.rel_path)
            .map_err(DownloadError::Other)?;
        let part_rel = a.part_rel_path();
        let part_path = self
            .config
            .safe_rel_path(&part_rel)
            .map_err(DownloadError::Other)?;
        if let Some(parent) = final_path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
        }
        if let Some(parent) = part_path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
        }

        // Already-final file from a previous attempt: verify in place.
        if final_path.is_file() {
            let existing_len = tokio::fs::metadata(&final_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);
            let size_ok = a.expected_bytes.map(|e| e == existing_len).unwrap_or(true);
            if !size_ok {
                let _ = tokio::fs::remove_file(&final_path).await;
            } else {
                self.patch(a, |x| {
                    x.status = STATUS_VERIFYING.into();
                    x.error = None;
                    x.downloaded_bytes = existing_len;
                })
                .map_err(DownloadError::Other)?;
                return self
                    .verify_and_promote(a, &part_path, &final_path, false)
                    .await;
            }
        }

        let mut offset = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);
        let mut expected = a.expected_bytes;
        if let Some(exp) = expected {
            if offset > exp {
                let _ = tokio::fs::remove_file(&part_path).await;
                offset = 0;
            }
        }

        // A `.part` file whose length matches the expected size is only
        // complete for legacy sequential downloads. Parallel downloads
        // pre-size the file to the full length, so when the chunk journal is
        // present the file is resumable, not finished.
        let has_journal = tokio::fs::metadata(part_state_path(&part_path)).await.is_ok();
        if expected.map(|e| e == offset).unwrap_or(false) && offset > 0 && !has_journal {
            self.patch(a, |x| {
                x.status = STATUS_VERIFYING.into();
                x.error = None;
                x.downloaded_bytes = offset;
            })
            .map_err(DownloadError::Other)?;
            return self
                .verify_and_promote(a, &part_path, &final_path, true)
                .await;
        }

        // Large files with a known size use the parallel ranged downloader.
        // On servers that ignore Range requests it reports Fallback and the
        // plain single-stream code below takes over.
        if let Some(total) = expected {
            let connections = download_connections();
            if connections > 1 && total >= PARALLEL_MIN_BYTES {
                match self
                    .download_parallel(a, &part_path, total, token, connections)
                    .await
                {
                    Ok(ParallelOutcome::Done) => return Ok(()),
                    Ok(ParallelOutcome::Fallback) => {
                        let _ = tokio::fs::remove_file(&part_path).await;
                        let _ = tokio::fs::remove_file(part_state_path(&part_path)).await;
                        offset = 0;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        self.patch(a, |x| {
            x.status = STATUS_DOWNLOADING.into();
            x.error = None;
            x.downloaded_bytes = offset;
        })
        .map_err(DownloadError::Other)?;

        let mut req = self.http.get(&a.url);
        req = self.auth(req);
        if offset > 0 {
            req = req.header(header::RANGE, format!("bytes={offset}-"));
        }
        // The API detail request may have a shorter timeout than a multi-GB body;
        // the stream itself is not bounded by the request-level timeout once headers arrive.
        let resp = tokio::select! {
            _ = token.cancelled() => return Err(DownloadError::Cancelled),
            r = req.send() => r.map_err(|e| DownloadError::Other(e.into()))?,
        };

        let append;
        if resp.status() == StatusCode::PARTIAL_CONTENT {
            append = offset > 0;
        } else if resp.status().is_success() {
            // Server ignored Range: restart cleanly.
            append = false;
            offset = 0;
        } else if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE {
            if expected == Some(offset) && offset > 0 {
                return self
                    .verify_and_promote(a, &part_path, &final_path, true)
                    .await;
            }
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(DownloadError::Other(anyhow!(
                "server rejected resume range (HTTP 416); partial file reset, retry download"
            )));
        } else if resp.status() == StatusCode::UNAUTHORIZED
            || resp.status() == StatusCode::FORBIDDEN
        {
            return Err(DownloadError::Other(anyhow!(
                "download unauthorized (HTTP {}). Set HF_TOKEN if this repository is gated.",
                resp.status().as_u16()
            )));
        } else {
            return Err(DownloadError::Other(anyhow!(
                "download failed with HTTP {} for {}",
                resp.status().as_u16(),
                a.filename
            )));
        }

        if expected.is_none() {
            if let Some(total) = resp
                .headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.rsplit('/').next())
                .and_then(|s| s.parse::<u64>().ok())
            {
                expected = Some(total);
            } else if let Some(len) = resp.content_length() {
                expected = Some(len + offset);
            }
            if let Some(exp) = expected {
                let art = a.clone();
                self.patch(&art, |x| x.expected_bytes = Some(exp))
                    .map_err(DownloadError::Other)?;
            }
        }

        let mut opts = tokio::fs::OpenOptions::new();
        opts.create(true).write(true);
        if append {
            opts.append(true);
        } else {
            opts.truncate(true);
        }
        let mut file = opts
            .open(&part_path)
            .await
            .map_err(|e| DownloadError::Other(e.into()))?;
        let mut stream = resp.bytes_stream();
        let mut written = offset;
        let mut last_save = Instant::now();
        let mut last_saved_bytes = written;

        loop {
            let next = tokio::select! {
                _ = token.cancelled() => {
                    let _ = file.flush().await;
                    let art = a.clone();
                    let _ = self.patch(&art, |x| { x.downloaded_bytes = written; });
                    return Err(DownloadError::Cancelled);
                }
                n = stream.next() => n,
            };
            match next {
                Some(Ok(chunk)) => {
                    file.write_all(&chunk)
                        .await
                        .map_err(|e| DownloadError::Other(e.into()))?;
                    written += chunk.len() as u64;
                    let every_bytes = 32 * 1024 * 1024;
                    if last_save.elapsed() >= Duration::from_secs(1)
                        || written.saturating_sub(last_saved_bytes) >= every_bytes
                    {
                        file.flush()
                            .await
                            .map_err(|e| DownloadError::Other(e.into()))?;
                        let art = a.clone();
                        self.patch(&art, |x| {
                            x.downloaded_bytes = written;
                            x.status = STATUS_DOWNLOADING.into();
                        })
                        .map_err(DownloadError::Other)?;
                        last_save = Instant::now();
                        last_saved_bytes = written;
                    }
                }
                Some(Err(e)) => {
                    let _ = file.flush().await;
                    let art = a.clone();
                    let _ = self.patch(&art, |x| {
                        x.downloaded_bytes = written;
                    });
                    return Err(DownloadError::Other(e.into()));
                }
                None => break,
            }
        }
        file.flush()
            .await
            .map_err(|e| DownloadError::Other(e.into()))?;
        file.sync_data()
            .await
            .map_err(|e| DownloadError::Other(e.into()))?;
        drop(file);

        if let Some(exp) = expected {
            if written != exp {
                let art = a.clone();
                let _ = self.patch(&art, |x| {
                    x.downloaded_bytes = written;
                    x.error = Some(format!(
                        "Expected {exp} bytes but received {written}; partial kept for resume"
                    ));
                });
                return Err(DownloadError::Other(anyhow!(
                    "size mismatch for {}: expected {exp}, received {written}",
                    a.filename
                )));
            }
        }

        self.patch(a, |x| {
            x.status = STATUS_VERIFYING.into();
            x.downloaded_bytes = written;
            x.error = None;
        })
        .map_err(DownloadError::Other)?;
        self.verify_and_promote(a, &part_path, &final_path, true)
            .await
    }

    /// Parallel, independently-resumable ranged download.
    ///
    /// Large files are split into fixed-size chunks fetched over several
    /// connections at once. Completed chunk indices are journaled to a
    /// `<artifact>.part.json` sidecar so pausing, cancelling or a crash only
    /// costs the chunks that were in flight. Servers that ignore Range requests
    /// (HTTP 200 instead of 206) make this return `Fallback` so the caller can
    /// use the plain single-stream path.
    async fn download_parallel(
        &self,
        a: &Artifact,
        part_path: &Path,
        total: u64,
        token: &CancellationToken,
        connections: usize,
    ) -> Result<ParallelOutcome, DownloadError> {
        let chunk = PARALLEL_CHUNK_BYTES;
        let chunk_count = total.div_ceil(chunk) as u32;
        let state_path = part_state_path(part_path);

        // Restore completed chunks from the sidecar journal when it matches.
        let mut completed: HashSet<u32> = HashSet::new();
        let mut done_initial: u64 = 0;
        if let Ok(raw) = tokio::fs::read_to_string(&state_path).await {
            if let Ok(saved) = serde_json::from_str::<PartState>(&raw) {
                if saved.chunk_bytes == chunk && saved.total_bytes == total {
                    for idx in saved.completed {
                        if idx < chunk_count && completed.insert(idx) {
                            let start = idx as u64 * chunk;
                            done_initial += chunk.min(total - start);
                        }
                    }
                }
            }
        }
        // Never trust a journal whose `.part` file is gone or truncated.
        if !completed.is_empty() {
            match tokio::fs::metadata(part_path).await {
                Ok(m) if m.len() >= total => {}
                _ => {
                    completed.clear();
                    done_initial = 0;
                    let _ = tokio::fs::remove_file(&state_path).await;
                }
            }
        }
        // Migrate a legacy single-stream partial (no journal): its bytes were
        // written sequentially from offset 0, so every fully covered chunk is
        // intact and can be kept. A file already at full length without a
        // journal cannot be trusted (it may be pre-sized zeros), so restart it.
        if completed.is_empty() {
            if let Ok(meta) = tokio::fs::metadata(part_path).await {
                if meta.len() >= total {
                    let _ = tokio::fs::remove_file(part_path).await;
                } else if meta.len() > 0 {
                    let full_chunks = (meta.len() / chunk).min(total / chunk) as u32;
                    if full_chunks > 0 {
                        for idx in 0..full_chunks {
                            if completed.insert(idx) {
                                done_initial += chunk.min(total - idx as u64 * chunk);
                            }
                        }
                    } else {
                        let _ = tokio::fs::remove_file(part_path).await;
                    }
                }
            }
        }
        if let Some(parent) = part_path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
        }
        // Journal the current state *before* pre-sizing the file, so a crash
        // right after pre-sizing never looks like a complete/legacy partial.
        let mut initial: Vec<u32> = completed.iter().copied().collect();
        initial.sort_unstable();
        write_journal(&state_path, chunk, total, &initial).await;
        // Pre-size the file so workers can write at arbitrary offsets.
        {
            let file = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(part_path)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
            file.set_len(total)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
        }
        self.patch(a, |x| {
            x.status = STATUS_DOWNLOADING.into();
            x.error = None;
            x.downloaded_bytes = done_initial;
            x.expected_bytes = Some(total);
        })
        .map_err(DownloadError::Other)?;

        if done_initial >= total {
            let _ = tokio::fs::remove_file(&state_path).await;
            self.patch(a, |x| {
                x.status = STATUS_VERIFYING.into();
                x.downloaded_bytes = total;
                x.error = None;
            })
            .map_err(DownloadError::Other)?;
            let final_path = self
                .config
                .safe_rel_path(&a.rel_path)
                .map_err(DownloadError::Other)?;
            return self
                .verify_and_promote(a, part_path, &final_path, true)
                .await
                .map(|_| ParallelOutcome::Done);
        }

        let run_token = token.child_token();
        let next_idx = Arc::new(AtomicU32::new(0));
        let done_bytes = Arc::new(AtomicU64::new(done_initial));
        let extra_bytes = Arc::new(AtomicU64::new(0));
        let fallback = Arc::new(AtomicBool::new(false));
        let failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let completed = Arc::new(Mutex::new(completed));
        let journal_lock = Arc::new(tokio::sync::Mutex::new(()));

        // Periodic ledger updates while workers stream bytes.
        let stop_report = CancellationToken::new();
        let reporter = {
            let db = self.db.clone();
            let aid = a.id.clone();
            let done = done_bytes.clone();
            let extra = extra_bytes.clone();
            let stop = stop_report.clone();
            tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = stop.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(700)) => {
                            let progress = done
                                .load(Ordering::Relaxed)
                                .saturating_add(extra.load(Ordering::Relaxed))
                                .min(total);
                            if let Ok(Some(mut cur)) = db.get_artifact(&aid) {
                                if cur.downloaded_bytes != progress
                                    || cur.status != STATUS_DOWNLOADING
                                {
                                    cur.downloaded_bytes = progress;
                                    cur.status = STATUS_DOWNLOADING.into();
                                    cur.updated_at = now_secs();
                                    let _ = db.save_artifact(&cur);
                                }
                            }
                        }
                    }
                }
            })
        };

        let mut handles = Vec::with_capacity(connections);
        for _ in 0..connections {
            let http = self.http.clone();
            let hf_token = self.hf_token.clone();
            let url = a.url.clone();
            let filename = a.filename.clone();
            let part_path = part_path.to_path_buf();
            let state_path = state_path.clone();
            let run_token = run_token.clone();
            let next_idx = next_idx.clone();
            let done_bytes = done_bytes.clone();
            let extra_bytes = extra_bytes.clone();
            let fallback = fallback.clone();
            let failure = failure.clone();
            let completed = completed.clone();
            let journal_lock = journal_lock.clone();
            handles.push(tokio::spawn(async move {
                let mut file = match tokio::fs::OpenOptions::new()
                    .write(true)
                    .open(&part_path)
                    .await
                {
                    Ok(f) => f,
                    Err(e) => {
                        *failure.lock() = Some(format!("opening partial file: {e}"));
                        run_token.cancel();
                        return;
                    }
                };
                loop {
                    if run_token.is_cancelled() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunk_count {
                        break;
                    }
                    if completed.lock().contains(&idx) {
                        continue;
                    }
                    let start = idx as u64 * chunk;
                    let end = (start + chunk).min(total) - 1; // inclusive
                    let want = end - start + 1;
                    let mut attempt = 0u32;
                    'chunk: loop {
                        attempt += 1;
                        let mut req = http
                            .get(&url)
                            .header(header::RANGE, format!("bytes={start}-{end}"));
                        if let Some(t) = &hf_token {
                            req = req.bearer_auth(t);
                        }
                        let resp = tokio::select! {
                            _ = run_token.cancelled() => break 'chunk,
                            r = req.send() => r,
                        };
                        let resp = match resp {
                            Ok(r) => r,
                            Err(e) => {
                                if attempt < 4 && !run_token.is_cancelled() {
                                    tokio::time::sleep(Duration::from_millis(400 * attempt as u64))
                                        .await;
                                    continue 'chunk;
                                }
                                if !run_token.is_cancelled() {
                                    *failure.lock() =
                                        Some(format!("chunk {idx} of {filename}: {e}"));
                                    run_token.cancel();
                                }
                                break 'chunk;
                            }
                        };
                        let status = resp.status();
                        if status == StatusCode::PARTIAL_CONTENT {
                            // good
                        } else if status.is_success() {
                            // Server ignored Range: fall back to single stream.
                            fallback.store(true, Ordering::Relaxed);
                            run_token.cancel();
                            break 'chunk;
                        } else if status == StatusCode::UNAUTHORIZED
                            || status == StatusCode::FORBIDDEN
                        {
                            *failure.lock() = Some(format!(
                                "download unauthorized (HTTP {}). Set HF_TOKEN if this repository is gated.",
                                status.as_u16()
                            ));
                            run_token.cancel();
                            break 'chunk;
                        } else if status == StatusCode::RANGE_NOT_SATISFIABLE {
                            *failure.lock() = Some(format!(
                                "server rejected range for chunk {idx} of {filename}"
                            ));
                            run_token.cancel();
                            break 'chunk;
                        } else if attempt < 4
                            && (status.is_server_error()
                                || status == StatusCode::TOO_MANY_REQUESTS)
                        {
                            tokio::time::sleep(Duration::from_millis(500 * attempt as u64)).await;
                            continue 'chunk;
                        } else {
                            *failure.lock() = Some(format!(
                                "download failed with HTTP {} for {filename}",
                                status.as_u16()
                            ));
                            run_token.cancel();
                            break 'chunk;
                        }

                        if let Err(e) = file.seek(std::io::SeekFrom::Start(start)).await {
                            *failure.lock() = Some(format!("seeking partial file: {e}"));
                            run_token.cancel();
                            break 'chunk;
                        }
                        let mut stream = resp.bytes_stream();
                        let mut got = 0u64;
                        let mut local_extra = 0u64;
                        let mut stream_err: Option<String> = None;
                        loop {
                            let next = tokio::select! {
                                _ = run_token.cancelled() => {
                                    extra_bytes.fetch_sub(local_extra, Ordering::Relaxed);
                                    break 'chunk;
                                }
                                n = stream.next() => n,
                            };
                            match next {
                                Some(Ok(bytes)) => {
                                    if let Err(e) = file.write_all(&bytes).await {
                                        extra_bytes.fetch_sub(local_extra, Ordering::Relaxed);
                                        *failure.lock() =
                                            Some(format!("writing partial file: {e}"));
                                        run_token.cancel();
                                        break 'chunk;
                                    }
                                    let len = bytes.len() as u64;
                                    got += len;
                                    local_extra += len;
                                    extra_bytes.fetch_add(len, Ordering::Relaxed);
                                    if got > want {
                                        extra_bytes.fetch_sub(local_extra, Ordering::Relaxed);
                                        *failure.lock() = Some(format!(
                                            "server sent more data than requested for chunk {idx} of {filename}"
                                        ));
                                        run_token.cancel();
                                        break 'chunk;
                                    }
                                }
                                Some(Err(e)) => {
                                    stream_err = Some(e.to_string());
                                    break;
                                }
                                None => break,
                            }
                        }
                        extra_bytes.fetch_sub(local_extra, Ordering::Relaxed);
                        if let Some(e) = stream_err {
                            if attempt < 4 && !run_token.is_cancelled() {
                                tokio::time::sleep(Duration::from_millis(400 * attempt as u64))
                                    .await;
                                continue 'chunk;
                            }
                            if !run_token.is_cancelled() {
                                *failure.lock() = Some(format!("chunk {idx} of {filename}: {e}"));
                                run_token.cancel();
                            }
                            break 'chunk;
                        }
                        if run_token.is_cancelled() {
                            break 'chunk;
                        }
                        if got == want {
                            if let Err(e) = file.flush().await {
                                *failure.lock() = Some(format!("flushing partial file: {e}"));
                                run_token.cancel();
                                break 'chunk;
                            }
                            // Mark the chunk complete and journal it for resume.
                            if completed.lock().insert(idx) {
                                let _journal = journal_lock.lock().await;
                                let mut snapshot: Vec<u32> =
                                    completed.lock().iter().copied().collect();
                                snapshot.sort_unstable();
                                write_journal(&state_path, chunk, total, &snapshot).await;
                            }
                            done_bytes.fetch_add(want, Ordering::Relaxed);
                            break 'chunk;
                        }
                        // Short read: retry this chunk from its start.
                        if attempt < 4 && !run_token.is_cancelled() {
                            tokio::time::sleep(Duration::from_millis(300 * attempt as u64)).await;
                            continue 'chunk;
                        }
                        if !run_token.is_cancelled() {
                            *failure.lock() = Some(format!(
                                "short read for chunk {idx} of {filename}: got {got} of {want} bytes"
                            ));
                            run_token.cancel();
                        }
                        break 'chunk;
                    }
                }
                let _ = file.flush().await;
            }));
        }

        for h in handles {
            let _ = h.await;
        }
        stop_report.cancel();
        let _ = reporter.await;

        // Persist the honest resume position (completed chunks only).
        let settled = done_bytes.load(Ordering::Relaxed).min(total);
        let _ = self.patch(a, |x| {
            x.downloaded_bytes = settled;
            x.status = STATUS_DOWNLOADING.into();
        });

        if fallback.load(Ordering::Relaxed) {
            let _ = tokio::fs::remove_file(&state_path).await;
            return Ok(ParallelOutcome::Fallback);
        }
        if token.is_cancelled() {
            return Err(DownloadError::Cancelled);
        }
        if let Some(err) = failure.lock().clone() {
            return Err(DownloadError::Other(anyhow!(err)));
        }
        if settled < total {
            return Err(DownloadError::Other(anyhow!(
                "download incomplete for {}: {settled} of {total} bytes",
                a.filename
            )));
        }
        if let Ok(f) = tokio::fs::OpenOptions::new().write(true).open(part_path).await {
            let _ = f.sync_data().await;
        }
        let _ = tokio::fs::remove_file(&state_path).await;
        self.patch(a, |x| {
            x.status = STATUS_VERIFYING.into();
            x.downloaded_bytes = total;
            x.error = None;
        })
        .map_err(DownloadError::Other)?;
        let final_path = self
            .config
            .safe_rel_path(&a.rel_path)
            .map_err(DownloadError::Other)?;
        self.verify_and_promote(a, part_path, &final_path, true)
            .await
            .map(|_| ParallelOutcome::Done)
    }

    async fn verify_and_promote(
        &self,
        a: &Artifact,
        part_path: &Path,
        final_path: &Path,
        from_part: bool,
    ) -> Result<(), DownloadError> {
        let source = if from_part { part_path } else { final_path };
        let len = tokio::fs::metadata(source)
            .await
            .map_err(|e| DownloadError::Other(e.into()))?
            .len();
        if let Some(exp) = a.expected_bytes {
            if len != exp {
                return Err(DownloadError::Other(anyhow!(
                    "size mismatch for {}: expected {exp}, got {len}",
                    a.filename
                )));
            }
        }
        if let Some(expected_hash) = a.sha256.as_deref().filter(|s| !s.is_empty()) {
            let mut file = tokio::fs::File::open(source)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1024 * 1024];
            loop {
                let n = file
                    .read(&mut buf)
                    .await
                    .map_err(|e| DownloadError::Other(e.into()))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            let actual = hex::encode(hasher.finalize());
            if !actual.eq_ignore_ascii_case(expected_hash) {
                drop(file);
                let _ = tokio::fs::remove_file(source).await;
                let art = a.clone();
                let _ = self.patch(&art, |x| {
                    x.status = STATUS_FAILED.into();
                    x.downloaded_bytes = 0;
                    x.error = Some(format!("SHA-256 mismatch; corrupted partial was removed (expected {expected_hash}, got {actual})"));
                });
                return Err(DownloadError::Other(anyhow!(
                    "SHA-256 mismatch for {}; corrupted partial removed",
                    a.filename
                )));
            }
        }
        if from_part {
            if final_path.exists() {
                let _ = tokio::fs::remove_file(final_path).await;
            }
            tokio::fs::rename(part_path, final_path)
                .await
                .map_err(|e| DownloadError::Other(e.into()))?;
        }
        let _ = tokio::fs::remove_file(part_state_path(part_path)).await;
        let now = now_secs();
        self.patch(a, |x| {
            x.status = STATUS_READY.into();
            x.downloaded_bytes = len;
            x.error = None;
            x.completed_at = Some(now);
        })
        .map_err(DownloadError::Other)?;
        Ok(())
    }
}

/// Files at least this large are fetched with parallel ranged connections.
const PARALLEL_MIN_BYTES: u64 = 16 * 1024 * 1024;
/// How many times a transient download failure is retried (resuming each time).
const MAX_DOWNLOAD_ATTEMPTS: u32 = 10;
/// Size of each independently-resumable range chunk.
const PARALLEL_CHUNK_BYTES: u64 = 32 * 1024 * 1024;
/// Default number of parallel connections for large downloads.
const PARALLEL_DEFAULT_CONNECTIONS: usize = 24;

fn download_connections() -> usize {
    std::env::var("MEOWAI_DOWNLOAD_CONNECTIONS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 32))
        .unwrap_or(PARALLEL_DEFAULT_CONNECTIONS)
}

/// Journal that records which ranged chunks of a `.part` file are complete.
fn part_state_path(part_path: &Path) -> PathBuf {
    let mut s = part_path.as_os_str().to_os_string();
    s.push(".json");
    PathBuf::from(s)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PartState {
    chunk_bytes: u64,
    total_bytes: u64,
    completed: Vec<u32>,
}

async fn write_journal(path: &Path, chunk: u64, total: u64, completed: &[u32]) {
    let snapshot = PartState {
        chunk_bytes: chunk,
        total_bytes: total,
        completed: completed.to_vec(),
    };
    if let Ok(json) = serde_json::to_vec(&snapshot) {
        let tmp = path.with_extension("json.tmp");
        if tokio::fs::write(&tmp, json).await.is_ok() {
            let _ = tokio::fs::rename(&tmp, path).await;
        }
    }
}

enum ParallelOutcome {
    Done,
    Fallback,
}

enum DownloadError {
    Cancelled,
    Other(anyhow::Error),
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::Cancelled => write!(f, "cancelled"),
            DownloadError::Other(e) => write!(f, "{e}"),
        }
    }
}

pub fn build_model_detail(
    repo_id: &str,
    body: &Value,
    hardware: &HardwareSnapshot,
    reserve_ram_mib: u64,
) -> HubModelDetail {
    let tags = value_strings(body.get("tags"));
    let mut files: Vec<HubFile> = Vec::new();
    let mut drafts: Vec<DraftHead> = Vec::new();
    let mut projectors: Vec<Projector> = Vec::new();
    let mut total_repo_bytes = 0u64;
    if let Some(siblings) = body.get("siblings").and_then(Value::as_array) {
        for s in siblings {
            let filename = s
                .get("rfilename")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if filename.is_empty() {
                continue;
            }
            let size = s.get("size").and_then(Value::as_u64).or_else(|| {
                s.get("lfs")
                    .and_then(|l| l.get("size"))
                    .and_then(Value::as_u64)
            });
            let sha256 = s
                .get("lfs")
                .and_then(|l| l.get("sha256"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(sz) = size {
                total_repo_bytes = total_repo_bytes.saturating_add(sz);
            }
            if let Some(proj) = projector_from(&filename, size, sha256.clone()) {
                projectors.push(proj);
                continue;
            }
            if let Some(head) = draft_head_from(&filename, size, sha256.clone()) {
                drafts.push(head);
                continue;
            }
            if !is_runnable_gguf(&filename) {
                continue;
            }
            let shard = parse_shard(&filename);
            files.push(HubFile {
                filename,
                size,
                sha256,
                shard_index: shard.as_ref().map(|s| s.index),
                shard_total: shard.as_ref().map(|s| s.total),
            });
        }
    }

    // Group shards by their canonical variant name.
    let mut groups: BTreeMap<String, Vec<HubFile>> = BTreeMap::new();
    for f in files {
        let key = variant_key_for(&f.filename);
        groups.entry(key).or_default().push(f);
    }

    let mut variants: Vec<HubVariant> = Vec::new();
    for (key, mut vfiles) in groups {
        vfiles.sort_by(|a, b| {
            a.shard_index
                .unwrap_or(0)
                .cmp(&b.shard_index.unwrap_or(0))
                .then_with(|| a.filename.cmp(&b.filename))
        });
        let total_bytes: u64 = vfiles.iter().filter_map(|f| f.size).sum();
        let quant = gguf::quant_from_filename(&vfiles[0].filename)
            .or_else(|| quant_from_variant_name(&key));
        let group_id = Hub::group_id_for(repo_id, &key);
        let likely_moe = looks_moe(repo_id, &key);
        let est = fit::estimate(FitInput {
            size_bytes: total_bytes.max(1),
            gguf: None,
            likely_moe,
            already_on_disk: false,
            hardware,
            reserve_ram_mib,
        });
        let label = key
            .replace(['_', '-'], " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        variants.push(HubVariant {
            key,
            label,
            quant,
            files: vfiles,
            total_bytes,
            group_id,
            fit: est,
        });
    }
    // Drop sub-folder duplicates of a root-level variant (e.g. recompute-*/gguf/...).
    let root_keys: std::collections::BTreeSet<String> = variants
        .iter()
        .filter(|v| !v.key.contains('/'))
        .map(|v| v.key.clone())
        .collect();
    variants.retain(|v| {
        if !v.key.contains('/') {
            return true;
        }
        let base = v.key.rsplit('/').next().unwrap_or(&v.key);
        !root_keys.contains(base)
    });
    variants.sort_by(|a, b| {
        a.total_bytes
            .cmp(&b.total_bytes)
            .then_with(|| a.key.cmp(&b.key))
    });

    let license = body
        .get("cardData")
        .and_then(|c| c.get("license"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            tags.iter()
                .find_map(|t| t.strip_prefix("license:").map(str::to_string))
        });

    let author = body
        .get("author")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| repo_id.split('/').next().map(str::to_string));

    let downloads = body.get("downloads").and_then(Value::as_u64).unwrap_or(0);
    let recommended_variant_key =
        choose_recommended_variant(&variants, downloads).map(|p| variants[p.index].key.clone());

    // Draft heads: MTP first (measured +27% decode on Stream models), then DFlash;
    // within a kind prefer the higher-quality quant that is still reasonably small.
    drafts.sort_by(|a, b| {
        let k = |kind: &str| if kind == "mtp" { 0u8 } else { 1u8 };
        k(&a.kind)
            .cmp(&k(&b.kind))
            .then_with(|| {
                draft_quant_rank(b.quant.as_deref()).cmp(&draft_quant_rank(a.quant.as_deref()))
            })
            .then_with(|| a.size.cmp(&b.size))
            .then_with(|| a.filename.cmp(&b.filename))
    });
    drafts.dedup_by(|a, b| a.filename == b.filename);

    HubModelDetail {
        author,
        downloads,
        likes: body.get("likes").and_then(Value::as_u64).unwrap_or(0),
        pipeline_tag: body
            .get("pipeline_tag")
            .and_then(Value::as_str)
            .map(str::to_string),
        last_modified: body
            .get("lastModified")
            .and_then(Value::as_str)
            .map(str::to_string),
        gated: body.get("gated").cloned().unwrap_or(Value::Bool(false)),
        uncensored: looks_uncensored(repo_id, &tags),
        license,
        total_repo_bytes,
        recommended_variant_key,
        variants,
        draft_heads: drafts,
        projectors: {
            let mut ps = projectors;
            ps.sort_by(|a, b| {
                projector_rank(a.quant.as_deref())
                    .cmp(&projector_rank(b.quant.as_deref()))
                    .then_with(|| a.size.unwrap_or(u64::MAX).cmp(&b.size.unwrap_or(u64::MAX)))
                    .then_with(|| a.filename.cmp(&b.filename))
            });
            ps.dedup_by(|a, b| a.filename == b.filename);
            ps
        },
        tags,
        repo_id: repo_id.to_string(),
    }
}

pub fn compute_group_fit(
    artifacts: &[Artifact],
    hardware: &HardwareSnapshot,
    reserve_ram_mib: u64,
) -> FitEstimate {
    let total_bytes: u64 = artifacts
        .iter()
        .map(|a| a.expected_bytes.unwrap_or(a.downloaded_bytes))
        .sum();
    let first = artifacts
        .iter()
        .min_by_key(|a| (a.group_order, a.filename.clone()));
    let name = first.map(|a| a.filename.as_str()).unwrap_or("");
    let variation = first.and_then(|a| a.variant.as_deref()).unwrap_or("");
    fit::estimate(FitInput {
        size_bytes: total_bytes.max(1),
        gguf: None,
        likely_moe: looks_moe(name, variation),
        already_on_disk: false,
        hardware,
        reserve_ram_mib,
    })
}

/// Fit using real GGUF metadata when the primary shard exists on disk.
pub fn compute_group_fit_precise(
    config: &Config,
    artifacts: &[Artifact],
    hardware: &HardwareSnapshot,
    reserve_ram_mib: u64,
) -> FitEstimate {
    let total_bytes: u64 = artifacts
        .iter()
        .map(|a| a.expected_bytes.unwrap_or(a.downloaded_bytes))
        .sum();
    let first = artifacts
        .iter()
        .min_by_key(|a| (a.group_order, a.filename.clone()));
    let name = first.map(|a| a.filename.as_str()).unwrap_or("");
    let variation = first.and_then(|a| a.variant.as_deref()).unwrap_or("");
    let path = first.and_then(|a| config.safe_rel_path(&a.rel_path).ok());
    let gguf_info = path
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| gguf::parse_file(p).ok());
    let already_on_disk = artifacts.iter().all(|a| a.status == STATUS_READY)
        && artifacts.iter().all(|a| {
            config
                .safe_rel_path(&a.rel_path)
                .map(|p| p.is_file())
                .unwrap_or(false)
        });
    fit::estimate(FitInput {
        size_bytes: total_bytes.max(1),
        gguf: gguf_info.as_ref(),
        likely_moe: looks_moe(name, variation),
        already_on_disk,
        hardware,
        reserve_ram_mib,
    })
}

fn is_runnable_gguf(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return false;
    }
    let parts: Vec<&str> = lower.split('/').collect();
    let base = parts.last().copied().unwrap_or(lower.as_str());
    // Companion artifacts that live in dedicated folders (speculative draft
    // heads / drafters, Engram / input tables, projectors, LoRA adapters) are
    // never standalone chat models.
    const AUX_DIRS: &[&str] = &[
        "dflash", "dflash2", "engram", "mtp", "draft", "drafts", "mmproj", "lora", "loras", "adapter", "adapters",
        "cvec",
    ];
    if parts[..parts.len().saturating_sub(1)]
        .iter()
        .any(|d| AUX_DIRS.contains(d))
    {
        return false;
    }
    // LoRA adapters, projectors, calibration datasets and dense-only probes are
    // shipped as .gguf too, but they are add-ons rather than models.
    const AUX_SUBSTR: &[&str] = &["lora", "adapter", "mmproj", "projector", "imatrix", "denseonly"];
    if AUX_SUBSTR.iter().any(|s| base.contains(s)) {
        return false;
    }
    // Speculative draft heads (mtp-*), swappable Engram tables (engram-*) and
    // control vectors (cvec-*) use the main model as a prefix.
    const AUX_PREFIX: &[&str] = &[
        "mtp-", "mtp_", "engram-", "engram_", "dflash-", "dflash_", "dflash2-", "dflash2_", "imatrix-",
        "imatrix_", "cvec-", "cvec_", "consolidated",
    ];
    !AUX_PREFIX.iter().any(|p| base.starts_with(p))
}

/// Recognize a speculative-decoding draft head (MTP / DFlash) among repo siblings.
fn draft_head_from(filename: &str, size: Option<u64>, sha256: Option<String>) -> Option<DraftHead> {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let parts: Vec<&str> = lower.split('/').collect();
    let base = parts.last().copied().unwrap_or("");
    if ["lora", "adapter", "mmproj", "projector", "imatrix", "denseonly"]
        .iter()
        .any(|s| base.contains(s))
    {
        return None;
    }
    let kind = if base.contains("dflash") {
        "dflash"
    } else if base.contains("mtp") {
        "mtp"
    } else {
        return None;
    };
    let quant = gguf::quant_from_filename(filename).or_else(|| {
        // quant_from_filename only knows the common K-quants; draft heads also
        // ship as plain Q4_K / Q5_K, so fall back to a substring scan.
        [
            "Q8_0", "Q6_K", "Q5_K_M", "Q5_K", "Q4_K_M", "Q4_K", "Q3_K_M", "Q3_K_S", "Q3_K", "Q2_K",
            "BF16", "F16", "F32",
        ]
        .iter()
        .find(|q| lower.contains(&q.to_ascii_lowercase()))
        .map(|q| q.to_string())
    });
    let qtxt = quant.clone().unwrap_or_else(|| "draft".into());
    let label = format!(
        "{} {qtxt} draft head",
        if kind == "dflash" { "DFlash" } else { "MTP" }
    );
    Some(DraftHead {
        filename: filename.to_string(),
        size,
        sha256,
        kind: kind.to_string(),
        label,
        quant,
    })
}

/// Multimodal projector (`mmproj` / `projector`) GGUF published for vision input.
fn projector_from(filename: &str, size: Option<u64>, sha256: Option<String>) -> Option<Projector> {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let base = filename.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
    if !(base.contains("mmproj") || base.contains("projector")) {
        return None;
    }
    let quant = ["Q8_0", "Q6_K", "Q5_K_M", "Q5_K", "Q4_K_M", "Q4_K", "BF16", "F16", "F32"]
        .iter()
        .find(|q| base.contains(&q.to_ascii_lowercase()))
        .map(|q| q.to_string());
    let qtxt = quant.clone().unwrap_or_else(|| "GGUF".into());
    Some(Projector {
        filename: filename.to_string(),
        size,
        sha256,
        label: format!("Vision projector {qtxt}"),
        quant,
    })
}

fn projector_rank(q: Option<&str>) -> u8 {
    match q.unwrap_or("") {
        "Q8_0" => 10,
        "BF16" | "F16" => 20,
        "F32" => 30,
        _ => 40,
    }
}

fn draft_quant_rank(q: Option<&str>) -> u8 {
    match q.unwrap_or("") {
        "Q8_0" => 60,
        "Q6_K" => 56,
        "Q5_K_M" => 52,
        "Q5_K" => 50,
        "Q4_K_M" => 46,
        "Q4_K" => 42,
        "BF16" | "F16" | "F32" => 30,
        "Q3_K_M" => 22,
        _ => 10,
    }
}

pub fn variant_key_for(filename: &str) -> String {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    if let Some(shard) = parse_shard(filename) {
        shard.prefix
    } else {
        base.strip_suffix(".gguf")
            .or_else(|| base.strip_suffix(".GGUF"))
            .unwrap_or(base)
            .to_string()
    }
}

fn quant_from_variant_name(key: &str) -> Option<String> {
    let tokens = key.split(['-', '_', '.']).collect::<Vec<_>>();
    let known = [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M",
        "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16", "F32",
    ];
    // Longest tokens with multi-part names are matched through filename
    // heuristics in gguf::quant_from_filename; fall back to a simple scan.
    let lower = key.to_ascii_uppercase();
    for k in known {
        let needle = k.replace('_', "-");
        if lower.contains(k) || lower.contains(&needle) {
            return Some(k.to_string());
        }
    }
    let _ = tokens;
    None
}

pub fn looks_uncensored(id: &str, tags: &[String]) -> bool {
    let hay = format!(
        "{} {}",
        id.to_ascii_lowercase(),
        tags.join(" ").to_ascii_lowercase()
    );
    [
        "uncensored",
        "abliterated",
        "heretic",
        "openuncensored",
        "unaligned",
    ]
    .iter()
    .any(|k| hay.contains(k))
}

pub fn looks_moe(a: &str, b: &str) -> bool {
    let hay = format!("{} {}", a, b).to_ascii_lowercase();
    [
        "moe",
        "a3b",
        "a2b",
        "a10b",
        "a22b",
        "a17b",
        "kimi",
        "deepseek",
        "35b-a",
        "30b-a",
        "qwen4-35b",
        "qwen3-30b",
    ]
    .iter()
    .any(|k| hay.contains(k))
}

fn value_strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

pub fn validate_repo_id(repo_id: &str) -> Result<()> {
    let repo_id = repo_id.trim();
    if repo_id.is_empty() || repo_id.len() > 200 {
        return Err(anyhow!("invalid repository id"));
    }
    if repo_id.starts_with('/') || repo_id.ends_with('/') || repo_id.contains("//") {
        return Err(anyhow!("invalid repository id"));
    }
    for seg in repo_id.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(anyhow!("invalid repository id"));
        }
        if !seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(anyhow!("invalid character in repository id"));
        }
    }
    Ok(())
}

pub fn validate_filename(filename: &str) -> Result<()> {
    if filename.is_empty() || filename.starts_with('/') || filename.contains('\\') {
        return Err(anyhow!("invalid model filename"));
    }
    for seg in filename.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(anyhow!("invalid model filename"));
        }
    }
    Ok(())
}

/// Best-effort file path helper used by tests and the UI preview.
pub fn preview_final_path(config: &Config, repo_id: &str, filename: &str) -> Result<PathBuf> {
    validate_repo_id(repo_id)?;
    validate_filename(filename)?;
    config.safe_rel_path(&format!("models/{repo_id}/{filename}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn groups_shards_and_ignores_projectors() {
        let body = json!({
            "downloads": 10,
            "likes": 2,
            "tags": ["gguf", "uncensored", "license:apache-2.0"],
            "siblings": [
                {"rfilename": "model-Q4_K_M-00001-of-00002.gguf", "size": 100, "lfs": {"sha256": "aa"}},
                {"rfilename": "model-Q4_K_M-00002-of-00002.gguf", "size": 200},
                {"rfilename": "mmproj-F16.gguf", "size": 50},
                {"rfilename": "model-Repair-LoRA.gguf", "size": 5},
                {"rfilename": "recompute/Qwen-LoRA.gguf", "size": 7},
                {"rfilename": "README.md", "size": 5}
            ]
        });
        let hw = HardwareSnapshot {
            os: "test".into(),
            arch: "arm64".into(),
            cpu_name: "Test".into(),
            physical_cores: 4,
            logical_cores: 8,
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 10 * 1024 * 1024 * 1024,
            unified_memory: true,
            gpus: vec![],
            disk_total_bytes: 1000 * 1024 * 1024 * 1024,
            disk_free_bytes: 500 * 1024 * 1024 * 1024,
            home_disk_free_bytes: 500 * 1024 * 1024 * 1024,
            memory_pressure_level: Some(1),
            swap_used_bytes: 0,
            swap_total_bytes: 0,
            captured_at: 0,
        };
        let detail = build_model_detail("meow/test-uncensored-GGUF", &body, &hw, 2048);
        assert!(detail.uncensored);
        assert_eq!(detail.license.as_deref(), Some("apache-2.0"));
        assert_eq!(detail.variants.len(), 1);
        assert_eq!(detail.variants[0].files.len(), 2);
        assert_eq!(detail.variants[0].total_bytes, 300);
        assert_eq!(detail.variants[0].files[0].sha256.as_deref(), Some("aa"));
    }

    #[test]
    fn filters_auxiliary_gguf_companions() {
        // Real companion artifacts seen in Qwen4 uncensored repos: draft heads
        // (mtp-*, dflash2/), swappable Engram tables (engram/), control vectors,
        // dense-only probes, calibration datasets and LoRA adapters.
        for aux in [
            "mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
            "mtp-Qwen4-35B-A3B-UNCENSORED.Q8_0.gguf",
            "dflash2/Qwen4-35B-A3B-dflash2-Q8_0.gguf",
            "dflash/drafter-f16.gguf",
            "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf",
            "mtp/draft.gguf",
            "Qwen4-35B-A3B-Heretic-V2-DenseOnly.gguf",
            "imatrix-Qwen4-35B-A3B-Heretic.gguf",
            "cvec/qwen4-steer.gguf",
            "consolidated-Qwen4-35B-A3B.gguf",
            "Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf",
            "mmproj-BF16.gguf",
            "lora/adapter.gguf",
        ] {
            assert!(!is_runnable_gguf(aux), "{aux} must be filtered out");
        }
        for real in [
            "Qwen4-35B-A3B-IQ2_XXS.gguf",
            "Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf",
            "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf",
            "BF16/DeepSeek-V4.1-Flash-1214-BF16-00001-of-00009.gguf",
        ] {
            assert!(is_runnable_gguf(real), "{real} must stay selectable");
        }
    }

    #[test]
    fn rejects_traversal() {
        assert!(validate_repo_id("../evil").is_err());
        assert!(validate_filename("../evil.gguf").is_err());
        assert!(validate_repo_id("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF").is_ok());
    }
}
