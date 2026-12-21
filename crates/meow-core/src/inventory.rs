//! Accountable storage: reconcile the SQLite artifact ledger with what is actually on
//! disk inside the single MeowAI home, register untracked local GGUF files, remove
//! managed model groups cleanly, and report health for `doctor` / `repair`.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::Path,
    process::Command,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    config::{resolve_llama_server, Config},
    db::{
        now_secs, Artifact, Db, STATUS_DOWNLOADING, STATUS_FAILED, STATUS_INTERRUPTED,
        STATUS_MISSING, STATUS_PENDING, STATUS_READY, STATUS_VERIFYING,
    },
    fit::fmt_bytes,
    hardware,
    gguf::{parse_shard, quant_from_filename, shard_group_key},
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InventoryStats {
    pub total_artifacts: usize,
    pub ready: usize,
    pub downloading: usize,
    pub interrupted: usize,
    pub failed: usize,
    pub missing: usize,
    pub pending: usize,
    pub model_count: usize,
    pub model_bytes: u64,
    pub partial_bytes: u64,
    pub runtime_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReconcileSummary {
    pub ready: usize,
    pub interrupted: usize,
    pub missing: usize,
    pub registered_local: usize,
    pub incomplete_groups: usize,
    pub orphan_partials: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OrphanFile {
    pub rel_path: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IncompleteGroup {
    pub group_id: String,
    pub name: String,
    pub present_shards: usize,
    pub expected_shards: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Check {
    /// "pass" | "warn" | "fail"
    pub status: String,
    pub name: String,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DoctorReport {
    pub ok: bool,
    pub generated_at: i64,
    pub home: String,
    pub checks: Vec<Check>,
    pub stats: InventoryStats,
    pub reconcile: ReconcileSummary,
    pub orphan_partials: Vec<OrphanFile>,
    pub incomplete_groups: Vec<IncompleteGroup>,
    pub llama_server: Option<String>,
    pub llama_version: Option<String>,
    pub disk_free_bytes: u64,
}

pub fn stable_id(prefix: &str, seed: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(seed.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("{prefix}{}", &digest[..16])
}

pub fn stats_of(artifacts: &[Artifact], config: &Config) -> InventoryStats {
    let mut stats = InventoryStats {
        total_artifacts: artifacts.len(),
        ..Default::default()
    };
    for a in artifacts {
        match a.status.as_str() {
            STATUS_READY => stats.ready += 1,
            STATUS_DOWNLOADING | STATUS_VERIFYING => stats.downloading += 1,
            STATUS_INTERRUPTED => stats.interrupted += 1,
            STATUS_FAILED => stats.failed += 1,
            STATUS_MISSING => stats.missing += 1,
            STATUS_PENDING => stats.pending += 1,
            _ => {}
        }
        let part = config.downloads_dir().join(format!("{}.part", a.id));
        if let Ok(meta) = fs::metadata(&part) {
            // Parallel downloads pre-size `.part` to the full length, so count
            // only the bytes the ledger says were actually downloaded.
            let accounted = a.downloaded_bytes.min(meta.len());
            stats.partial_bytes = stats.partial_bytes.saturating_add(accounted);
        }
        if a.kind == "model" {
            stats.model_count += 1;
        }
        if a.kind == "model" || a.kind == "draft" || a.kind == "projector" {
            if a.status == STATUS_READY {
                let path = config.home.join(&a.rel_path);
                let len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                stats.model_bytes = stats.model_bytes.saturating_add(len);
            }
        }
        if a.kind == "runtime" && a.status == STATUS_READY {
            let path = config.home.join(&a.rel_path);
            let len = dir_size(&path);
            stats.runtime_bytes = stats.runtime_bytes.saturating_add(len);
        }
    }
    stats
}

fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    let mut total: u64 = 0;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            total = total.saturating_add(dir_size(&entry.path()));
        }
    }
    total
}

fn matches_expected(len: u64, artifact: &Artifact) -> bool {
    artifact.expected_bytes.map(|e| e == len).unwrap_or(true)
}

/// Bytes of a `.part` file that are known to be downloaded. Parallel downloads
/// pre-size `.part` to the full length and journal completed chunks in a
/// `<part>.json` sidecar, so the file length alone would over-report progress.
pub fn part_progress_bytes(part_path: &Path, part_len: u64, expected: Option<u64>) -> u64 {
    let mut state = part_path.as_os_str().to_os_string();
    state.push(".json");
    if let Ok(raw) = fs::read_to_string(std::path::PathBuf::from(state)) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let chunk = v.get("chunkBytes").and_then(|x| x.as_u64()).unwrap_or(0);
            let total = v.get("totalBytes").and_then(|x| x.as_u64()).unwrap_or(0);
            if chunk > 0 && total > 0 && expected.map(|e| e == total).unwrap_or(true) {
                let mut done = 0u64;
                if let Some(arr) = v.get("completed").and_then(|x| x.as_array()) {
                    for item in arr {
                        if let Some(idx) = item.as_u64() {
                            let start = idx.saturating_mul(chunk);
                            if start < total {
                                done = done.saturating_add(chunk.min(total - start));
                            }
                        }
                    }
                }
                return done.min(part_len);
            }
        }
    }
    part_len
}

/// Reconcile DB records with files on disk. Safe to call at startup.
pub fn reconcile(config: &Config, db: &Db) -> Result<ReconcileSummary> {
    reconcile_with_active(config, db, &HashSet::new())
}

/// Reconcile DB records with files on disk, leaving artifacts whose download
/// group is currently active (being written by a hub worker) untouched.
pub fn reconcile_with_active(
    config: &Config,
    db: &Db,
    active_groups: &HashSet<String>,
) -> Result<ReconcileSummary> {
    config.ensure_dirs()?;
    let now = now_secs();
    let mut summary = ReconcileSummary::default();
    let artifacts = db.list_artifacts(None)?;

    for mut a in artifacts {
        let original = a.clone();
        // An in-flight download worker owns this record and its `.part` file.
        // Reconciling it here would wrongly mark it interrupted and overwrite
        // the live progress that the worker is reporting.
        if (a.kind == "model" || a.kind == "draft" || a.kind == "projector")
            && a.group_id
                .as_ref()
                .map(|g| active_groups.contains(g))
                .unwrap_or(false)
        {
            continue;
        }
        let final_path = config.home.join(&a.rel_path);
        let part_path = config.downloads_dir().join(format!("{}.part", a.id));
        let final_meta = fs::metadata(&final_path).ok();
        let final_len = final_meta.as_ref().filter(|m| m.is_file()).map(|m| m.len());
        let part_len = fs::metadata(&part_path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());

        if a.kind == "model" || a.kind == "draft" || a.kind == "projector" {
            match a.status.as_str() {
                STATUS_READY => {
                    if let Some(len) = final_len {
                        if !matches_expected(len, &a) {
                            a.status = STATUS_MISSING.to_string();
                            a.error = Some(format!(
                                "File size {} does not match expected {}",
                                fmt_bytes(len),
                                fmt_bytes(a.expected_bytes.unwrap_or(0))
                            ));
                            a.downloaded_bytes = len;
                        }
                    } else {
                        a.status = STATUS_MISSING.to_string();
                        a.error = Some(format!("Model file is missing at {}", a.rel_path));
                        a.downloaded_bytes = 0;
                    }
                }
                STATUS_MISSING => {
                    if let Some(len) = final_len {
                        if matches_expected(len, &a) {
                            a.status = STATUS_READY.to_string();
                            a.error = None;
                            a.downloaded_bytes = len;
                            a.completed_at = a.completed_at.or(Some(now));
                        }
                    } else if let Some(len) = part_len {
                        a.status = STATUS_INTERRUPTED.to_string();
                        a.error = Some("Partial download is resumable".to_string());
                        a.downloaded_bytes = part_progress_bytes(&part_path, len, a.expected_bytes);
                    }
                }
                STATUS_DOWNLOADING | STATUS_PENDING | STATUS_VERIFYING | STATUS_INTERRUPTED
                | STATUS_FAILED => {
                    if let Some(len) = final_len {
                        if matches_expected(len, &a) && part_len.is_none() {
                            // A crash after atomic rename but before the DB update.
                            a.status = STATUS_READY.to_string();
                            a.error = None;
                            a.downloaded_bytes = len;
                            a.completed_at = Some(now);
                        }
                    }
                    if a.status == STATUS_DOWNLOADING
                        || a.status == STATUS_PENDING
                        || a.status == STATUS_VERIFYING
                    {
                        a.status = STATUS_INTERRUPTED.to_string();
                        a.error = Some(
                            "Download was interrupted before completion; retry to resume".into(),
                        );
                    }
                    if let Some(len) = part_len {
                        let accounted = part_progress_bytes(&part_path, len, a.expected_bytes);
                        if matches_expected(len, &a) || a.expected_bytes.is_none() {
                            a.downloaded_bytes = accounted;
                        } else if len > a.expected_bytes.unwrap_or(u64::MAX) {
                            a.status = STATUS_FAILED.to_string();
                            a.error = Some("Partial file is larger than the expected size; retry will restart it".into());
                            a.downloaded_bytes = accounted;
                        } else {
                            a.downloaded_bytes = accounted;
                        }
                    }
                }
                _ => {}
            }
        } else if a.kind == "runtime" {
            match a.status.as_str() {
                STATUS_READY => {
                    if !final_path.exists() {
                        a.status = STATUS_MISSING.to_string();
                        a.error = Some(format!("Runtime folder is missing at {}", a.rel_path));
                    }
                }
                STATUS_DOWNLOADING | STATUS_PENDING | STATUS_VERIFYING => {
                    a.status = STATUS_INTERRUPTED.to_string();
                    a.error = Some("Runtime installation was interrupted; retry to resume".into());
                    if let Some(len) = part_len {
                        a.downloaded_bytes = len;
                    }
                }
                _ => {
                    if let Some(len) = part_len {
                        a.downloaded_bytes = len;
                    }
                }
            }
        }

        if serde_json::to_value(&a)? != serde_json::to_value(&original)? {
            a.updated_at = now;
            db.save_artifact(&a)?;
        }
    }

    // Register untracked local GGUF files anywhere under models/ (including
    // repo subfolders), so no model file on disk is ever invisible to the ledger.
    let before = db.list_artifacts(Some("model"))?;
    let mut tracked_artifacts = before.clone();
    tracked_artifacts.extend(db.list_artifacts(Some("draft"))?);
    tracked_artifacts.extend(db.list_artifacts(Some("projector"))?);
    let tracked: HashSet<String> = tracked_artifacts.iter().map(|a| a.rel_path.clone()).collect();
    let mut untracked: BTreeMap<String, Vec<(String, String, u64)>> = BTreeMap::new();
    collect_untracked_models(&config.models_dir(), "models", &tracked, &mut untracked, 0);
    let mut group_count_incomplete = 0usize;
    for (key, mut files) in untracked {
        files.sort_by_key(|(name, _, _)| parse_shard(name).map(|s| s.index).unwrap_or(1));
        let shard_total = parse_shard(&files[0].0).map(|s| s.total);
        let present = files.len() as u32;
        if let Some(total) = shard_total {
            if present < total {
                group_count_incomplete += 1;
            }
        }
        let group_id = stable_id("grp_", &format!("local::{key}"));
        for (order, (filename, rel_path, len)) in files.into_iter().enumerate() {
            let id = stable_id("art_", &format!("local::{rel_path}"));
            let shard = parse_shard(&filename);
            let display = local_display_name(&filename);
            let artifact = Artifact {
                id,
                kind: "model".into(),
                source: "local".into(),
                repo_id: Some("local".into()),
                filename: filename.clone(),
                name: display,
                rel_path,
                url: String::new(),
                expected_bytes: Some(len),
                downloaded_bytes: len,
                sha256: None,
                status: STATUS_READY.into(),
                error: None,
                group_id: Some(group_id.clone()),
                group_order: order as i32,
                shard_index: shard.as_ref().map(|s| s.index),
                shard_total: shard.as_ref().map(|s| s.total),
                variant: quant_from_filename(&filename),
                created_at: now,
                updated_at: now,
                completed_at: Some(now),
            };
            db.save_artifact(&artifact)?;
            summary.registered_local += 1;
        }
    }

    // Track the extracted llama.cpp runtime folder in the ledger too, so its
    // bytes are accounted for and `doctor` can report corruption honestly.
    let runtime_exe = config.llama_runtime_dir().join(if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    });
    if runtime_exe.is_file()
        && !db
            .list_artifacts(Some("runtime"))?
            .iter()
            .any(|a| a.rel_path == "bin/llama")
    {
        let artifact = Artifact {
            id: stable_id("art_", "runtime::llama.cpp::bin/llama"),
            kind: "runtime".into(),
            source: "runtime".into(),
            repo_id: Some("ggml-org/llama.cpp".into()),
            filename: runtime_exe
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "llama-server".into()),
            name: "llama.cpp runtime".into(),
            rel_path: "bin/llama".into(),
            url: String::new(),
            expected_bytes: None,
            downloaded_bytes: 0,
            sha256: None,
            status: STATUS_READY.into(),
            error: None,
            group_id: Some(stable_id("grp_", "runtime::llama.cpp")),
            group_order: 0,
            shard_index: None,
            shard_total: None,
            variant: None,
            created_at: now,
            updated_at: now,
            completed_at: Some(now),
        };
        db.save_artifact(&artifact)?;
    }

    // Refresh summary from persistable artifact states.
    let after = db.list_artifacts(None)?;
    for a in &after {
        match a.status.as_str() {
            STATUS_READY => summary.ready += 1,
            STATUS_INTERRUPTED => summary.interrupted += 1,
            STATUS_MISSING => summary.missing += 1,
            _ => {}
        }
    }
    summary.incomplete_groups = incomplete_groups(&after).len() + group_count_incomplete;
    summary.orphan_partials = orphan_partials(config, &after).len();
    Ok(summary)
}

fn local_display_name(filename: &str) -> String {
    match parse_shard(filename) {
        Some(s) => Path::new(&s.prefix)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&s.prefix)
            .to_string(),
        None => filename
            .strip_suffix(".gguf")
            .or_else(|| filename.strip_suffix(".GGUF"))
            .unwrap_or(filename)
            .to_string(),
    }
}

pub fn orphan_partials(config: &Config, artifacts: &[Artifact]) -> Vec<OrphanFile> {
    let known: HashSet<&str> = artifacts.iter().map(|a| a.id.as_str()).collect();
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(config.downloads_dir()) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let orphan_stem = name
                .strip_suffix(".part")
                .or_else(|| name.strip_suffix(".part.json"));
            if let Some(stem) = orphan_stem {
                if !known.contains(stem) {
                    if let Ok(meta) = fs::metadata(&path) {
                        if meta.is_file() {
                            out.push(OrphanFile {
                                rel_path: format!("downloads/{name}"),
                                bytes: meta.len(),
                            });
                        }
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    out
}

pub fn incomplete_groups(artifacts: &[Artifact]) -> Vec<IncompleteGroup> {
    let mut groups: HashMap<String, Vec<&Artifact>> = HashMap::new();
    for a in artifacts.iter().filter(|a| a.kind == "model") {
        if let Some(g) = &a.group_id {
            groups.entry(g.clone()).or_default().push(a);
        }
    }
    let mut out = Vec::new();
    for (group_id, items) in groups {
        let expected = items
            .iter()
            .filter_map(|a| a.shard_total)
            .max()
            .unwrap_or(1);
        let ready_present = items.iter().filter(|a| a.status == STATUS_READY).count() as u32;
        if expected > 1 && ready_present < expected {
            out.push(IncompleteGroup {
                group_id,
                name: items
                    .first()
                    .map(|a| a.name.clone())
                    .unwrap_or_else(|| "Model".into()),
                present_shards: ready_present as usize,
                expected_shards: expected,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Remove all artifacts in a model group and the bytes they own inside the MeowAI home.
pub fn remove_model_group(config: &Config, db: &Db, group_id: &str) -> Result<Vec<String>> {
    let artifacts = db.find_artifacts_by_group(group_id)?;
    if artifacts.is_empty() {
        anyhow::bail!("model not found");
    }
    let mut removed = Vec::new();
    for a in artifacts {
        if a.kind != "model" && a.kind != "draft" && a.kind != "projector" {
            anyhow::bail!("artifact '{}' is not a model", a.filename);
        }
        // Only files inside the MeowAI root may be removed; never follow outside paths.
        let final_path = config.safe_rel_path(&a.rel_path)?;
        if final_path.exists() {
            fs::remove_file(&final_path)
                .with_context(|| format!("removing {}", final_path.display()))?;
        }
        let part = config.downloads_dir().join(format!("{}.part", a.id));
        if part.exists() {
            let _ = fs::remove_file(&part);
        }
        let part_state = config.downloads_dir().join(format!("{}.part.json", a.id));
        if part_state.exists() {
            let _ = fs::remove_file(&part_state);
        }
        db.delete_artifact(&a.id)?;
        // Remove now-empty repo folders so deletions leave no dangling directories.
        let mut parent = final_path.parent().map(Path::to_path_buf);
        while let Some(dir) = parent {
            if dir == config.models_dir() || !dir.starts_with(config.models_dir()) {
                break;
            }
            if fs::remove_dir(&dir).is_err() {
                break;
            }
            parent = dir.parent().map(Path::to_path_buf);
        }
        removed.push(a.filename);
    }
    let _ = db.list_artifacts(Some("model"))?;
    Ok(removed)
}

/// Remove draft-head artifacts (kind "draft") attached to a model group, keeping the model itself.
pub fn remove_draft_heads(config: &Config, db: &Db, group_id: &str) -> Result<Vec<String>> {
    let artifacts = db.find_artifacts_by_group(group_id)?;
    let mut removed = Vec::new();
    for a in artifacts.into_iter().filter(|a| a.kind == "draft") {
        let final_path = config.safe_rel_path(&a.rel_path)?;
        if final_path.exists() {
            fs::remove_file(&final_path)
                .with_context(|| format!("removing {}", final_path.display()))?;
        }
        let part = config.downloads_dir().join(format!("{}.part", a.id));
        if part.exists() {
            let _ = fs::remove_file(&part);
        }
        let part_state = config.downloads_dir().join(format!("{}.part.json", a.id));
        if part_state.exists() {
            let _ = fs::remove_file(&part_state);
        }
        db.delete_artifact(&a.id)?;
        let mut parent = final_path.parent().map(Path::to_path_buf);
        while let Some(dir) = parent {
            if dir == config.models_dir() || !dir.starts_with(config.models_dir()) {
                break;
            }
            if fs::remove_dir(&dir).is_err() {
                break;
            }
            parent = dir.parent().map(Path::to_path_buf);
        }
        removed.push(a.filename);
    }
    Ok(removed)
}

/// Remove multimodal projector artifacts (kind "projector") from a model group, keeping the model.
pub fn remove_projectors(config: &Config, db: &Db, group_id: &str) -> Result<Vec<String>> {
    let artifacts = db.find_artifacts_by_group(group_id)?;
    let mut removed = Vec::new();
    for a in artifacts.into_iter().filter(|a| a.kind == "projector") {
        let final_path = config.safe_rel_path(&a.rel_path)?;
        if final_path.exists() {
            fs::remove_file(&final_path)
                .with_context(|| format!("removing {}", final_path.display()))?;
        }
        let part = config.downloads_dir().join(format!("{}.part", a.id));
        if part.exists() {
            let _ = fs::remove_file(&part);
        }
        let part_state = config.downloads_dir().join(format!("{}.part.json", a.id));
        if part_state.exists() {
            let _ = fs::remove_file(&part_state);
        }
        db.delete_artifact(&a.id)?;
        let mut parent = final_path.parent().map(Path::to_path_buf);
        while let Some(dir) = parent {
            if dir == config.models_dir() || !dir.starts_with(config.models_dir()) {
                break;
            }
            if fs::remove_dir(&dir).is_err() {
                break;
            }
            parent = dir.parent().map(Path::to_path_buf);
        }
        removed.push(a.filename);
    }
    Ok(removed)
}

/// Walk `models/` recursively collecting `.gguf` files missing from `tracked`.
fn collect_untracked_models(
    dir: &Path,
    rel_prefix: &str,
    tracked: &HashSet<String>,
    out: &mut BTreeMap<String, Vec<(String, String, u64)>>,
    depth: u8,
) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            collect_untracked_models(
                &path,
                &format!("{rel_prefix}/{name}"),
                tracked,
                out,
                depth + 1,
            );
            continue;
        }
        let lname = name.to_ascii_lowercase();
        if !meta.is_file()
            || !lname.ends_with(".gguf")
            || lname.contains("mmproj")
            || lname.contains("projector")
        {
            continue;
        }
        let rel = format!("{rel_prefix}/{name}");
        if tracked.contains(&rel)
            || Path::new(&rel)
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            continue;
        }
        let key = shard_group_key(name);
        out.entry(key)
            .or_default()
            .push((name.to_string(), rel, meta.len()));
    }
}

pub fn llama_version(path: &Path) -> Option<String> {
    let out = Command::new(path).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().to_string())
}

pub fn doctor(config: &Config, db: &Db) -> Result<DoctorReport> {
    doctor_with_active(config, db, &HashSet::new())
}

/// Health report that does not disturb downloads that are actively running.
pub fn doctor_with_active(
    config: &Config,
    db: &Db,
    active_groups: &HashSet<String>,
) -> Result<DoctorReport> {
    config.ensure_dirs()?;
    let reconcile_summary = reconcile_with_active(config, db, active_groups)?;
    let artifacts = db.list_artifacts(None)?;
    let stats = stats_of(&artifacts, config);
    let orphans = orphan_partials(config, &artifacts);
    let incomplete = incomplete_groups(&artifacts);
    let mut checks = Vec::new();

    let dirs_ok = [
        config.db_dir(),
        config.models_dir(),
        config.downloads_dir(),
        config.bin_dir(),
        config.logs_dir(),
    ]
    .iter()
    .all(|d| d.is_dir());
    checks.push(Check {
        status: if dirs_ok { "pass" } else { "fail" }.into(),
        name: "Single root folder".into(),
        detail: if dirs_ok {
            format!(
                "All managed directories exist under {}",
                config.home.display()
            )
        } else {
            "One or more managed directories are missing; run repair".into()
        },
    });

    let db_ok = db.list_artifacts(None).is_ok();
    checks.push(Check {
        status: if db_ok { "pass" } else { "fail" }.into(),
        name: "Artifact ledger".into(),
        detail: if db_ok {
            format!(
                "{} artifacts tracked in db/meowai.db",
                stats.total_artifacts
            )
        } else {
            "Artifact database could not be read".into()
        },
    });

    let llama = resolve_llama_server(config);
    let version = llama.as_deref().and_then(llama_version);
    checks.push(Check {
        status: if llama.is_some() { "pass" } else { "warn" }.into(),
        name: "Inference runtime".into(),
        detail: match (&llama, &version) {
            (Some(p), Some(v)) => format!("{} ({})", p.display(), v),
            (Some(p), None) => format!("{} found, but --version failed", p.display()),
            (None, _) => "llama-server not installed yet. Run ./meowai bootstrap to download the runtime into your MeowAI home.".into(),
        },
    });

    let artifact_status = if stats.missing > 0 {
        "fail"
    } else if stats.interrupted > 0 || stats.failed > 0 || !incomplete.is_empty() {
        "warn"
    } else {
        "pass"
    };
    let ready_models = artifacts
        .iter()
        .filter(|a| a.kind == "model" && a.status == STATUS_READY)
        .count();
    let runtime_ready = artifacts
        .iter()
        .any(|a| a.kind == "runtime" && a.status == STATUS_READY);
    checks.push(Check {
        status: artifact_status.into(),
        name: "Downloads & models".into(),
        detail: format!(
            "{} model file{} ready ({}), inference runtime {} · {} downloading, {} interrupted, {} failed, {} missing, {} partial",
            ready_models,
            if ready_models == 1 { "" } else { "s" },
            fmt_bytes(stats.model_bytes),
            if runtime_ready { "ready" } else { "not installed" },
            stats.downloading,
            stats.interrupted,
            stats.failed,
            stats.missing,
            fmt_bytes(stats.partial_bytes)
        ),
    });

    checks.push(Check {
        status: if orphans.is_empty() { "pass" } else { "warn" }.into(),
        name: "Orphan partial downloads".into(),
        detail: if orphans.is_empty() {
            "No unaccounted partial files".into()
        } else {
            format!(
                "{} partial file(s) are not linked to an artifact; see orphanPartials",
                orphans.len()
            )
        },
    });

    checks.push(Check {
        status: if incomplete.is_empty() {
            "pass"
        } else {
            "warn"
        }
        .into(),
        name: "Split model completeness".into(),
        detail: if incomplete.is_empty() {
            "All split model groups have every shard".into()
        } else {
            format!("{} split model group(s) are incomplete", incomplete.len())
        },
    });

    // Memory pressure answers "will it run nicely right now?". A full RAM cache is
    // fine; pressure warnings and swap thrash are what make the machine feel slow.
    let hw = hardware::capture(&config.home);
    let mem_facts = format!(
        "{} RAM free of {} · swap {} / {}",
        fmt_bytes(hw.available_ram_bytes),
        fmt_bytes(hw.total_ram_bytes),
        fmt_bytes(hw.swap_used_bytes),
        fmt_bytes(hw.swap_total_bytes)
    );
    let (mp_status, mp_detail) = match hw.memory_pressure_level {
        Some(4) => (
            "fail",
            format!("CRITICAL memory pressure · {mem_facts}. Unload a model or close apps."),
        ),
        Some(2) => (
            "warn",
            format!("WARNING memory pressure · {mem_facts}. Unload a model or close apps to relieve it."),
        ),
        Some(1) => ("pass", format!("Memory pressure is normal · {mem_facts}")),
        Some(other) => ("pass", format!("Memory pressure level {other} · {mem_facts}")),
        None => ("pass", mem_facts),
    };
    checks.push(Check {
        status: mp_status.into(),
        name: "Memory pressure".into(),
        detail: mp_detail,
    });

    let free = fs2_free_space(&config.home);
    checks.push(Check {
        status: if free > 2 * 1024 * 1024 * 1024 {
            "pass"
        } else {
            "warn"
        }
        .into(),
        name: "Free disk space".into(),
        detail: format!("{} available", fmt_bytes(free)),
    });

    Ok(DoctorReport {
        ok: !checks.iter().any(|c| c.status == "fail"),
        generated_at: now_secs(),
        home: config.home.display().to_string(),
        checks,
        stats,
        reconcile: reconcile_summary,
        orphan_partials: orphans,
        incomplete_groups: incomplete,
        llama_server: llama.map(|p| p.display().to_string()),
        llama_version: version,
        disk_free_bytes: free,
    })
}

fn fs2_free_space(_path: &Path) -> u64 {
    // Read from the most recent hardware-independent source available without
    // duplicating disk detection logic: statvfs on Unix, GetDiskFreeSpace via sysinfo.
    let sys = sysinfo::Disks::new_with_refreshed_list();
    sys.list().first().map(|d| d.available_space()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_ids_are_deterministic() {
        let a = stable_id("art_", "hub::repo::file.gguf");
        let b = stable_id("art_", "hub::repo::file.gguf");
        assert_eq!(a, b);
        assert_eq!(a.len(), 4 + 16);
    }

    #[test]
    fn reconcile_leaves_active_downloads_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::with_home(tmp.path().join("home"));
        cfg.ensure_dirs().unwrap();
        let db = Db::open(&cfg.db_path()).unwrap();
        let now = now_secs();
        std::fs::write(cfg.downloads_dir().join("art_active.part"), vec![1u8; 4096]).unwrap();
        let art = Artifact {
            id: "art_active".into(),
            kind: "model".into(),
            source: "hub".into(),
            repo_id: Some("org/repo".into()),
            filename: "model.gguf".into(),
            name: "Active model".into(),
            rel_path: "models/org/repo/model.gguf".into(),
            url: "https://example.invalid/model.gguf".into(),
            expected_bytes: Some(8192),
            downloaded_bytes: 4096,
            sha256: None,
            status: STATUS_DOWNLOADING.into(),
            error: None,
            group_id: Some("mdl_active".into()),
            group_order: 0,
            shard_index: None,
            shard_total: None,
            variant: None,
            created_at: now,
            updated_at: now,
            completed_at: None,
        };
        db.save_artifact(&art).unwrap();

        // While the group is active the reconciler must not touch the record.
        let mut active = HashSet::new();
        active.insert("mdl_active".to_string());
        reconcile_with_active(&cfg, &db, &active).unwrap();
        let after = db.get_artifact("art_active").unwrap().unwrap();
        assert_eq!(after.status, STATUS_DOWNLOADING);
        assert_eq!(after.downloaded_bytes, 4096);

        // Once the worker is gone, the same record is reported as interrupted.
        reconcile_with_active(&cfg, &db, &HashSet::new()).unwrap();
        let after = db.get_artifact("art_active").unwrap().unwrap();
        assert_eq!(after.status, STATUS_INTERRUPTED);
        assert_eq!(after.downloaded_bytes, 4096);
    }

    #[test]
    fn part_progress_reads_parallel_journal() {
        let tmp = tempfile::tempdir().unwrap();
        let part = tmp.path().join("art_x.part");
        let total = 32 * 3 + 100; // 3 chunks of 32 bytes + tail
        std::fs::write(&part, vec![0u8; total as usize]).unwrap();
        // No journal: the raw length is the best we know.
        assert_eq!(part_progress_bytes(&part, total, Some(total)), total);
        // Journal: only completed chunks count.
        std::fs::write(
            tmp.path().join("art_x.part.json"),
            format!(r#"{{"chunkBytes":32,"totalBytes":{total},"completed":[0,2]}}"#),
        )
        .unwrap();
        assert_eq!(part_progress_bytes(&part, total, Some(total)), 64);
    }
}
