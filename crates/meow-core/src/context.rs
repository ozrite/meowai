//! Disk-backed conversation context store — the archive side of the Context
//! Streaming Engine.
//!
//! Conversations can grow to ~1M tokens (several MB of JSON), far past what a
//! browser localStorage cache can hold. Every chat session is therefore saved
//! as its own ledger-scoped file under `MEOWAI_HOME/context/sessions/`, with a
//! tiny sidecar `.meta.json` so the chat list never has to parse large bodies.
//! The daemon owns this directory; nothing outside `MEOWAI_HOME` is touched.

use std::{fs, path::PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{config::Config, db::now_secs};

pub const MAX_ID_LEN: usize = 80;
/// Hard cap for one session body (a 1M-token conversation is roughly 4–8 MB).
pub const MAX_SESSION_BYTES: usize = 48 * 1024 * 1024;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionMeta {
    pub id: String,
    pub title: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: usize,
    pub bytes: u64,
}

pub fn sessions_dir(config: &Config) -> PathBuf {
    config.home.join("context").join("sessions")
}

/// Directory holding client-built Graph Memory snapshots (`context/graph/<chat>.json`).
pub fn graph_dir(config: &Config) -> PathBuf {
    config.home.join("context").join("graph")
}

/// Hard cap for one Graph Memory snapshot file.
pub const MAX_GRAPH_BYTES: usize = 64 * 1024 * 1024;

pub fn valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID_LEN
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn session_path(config: &Config, id: &str) -> Result<PathBuf> {
    if !valid_session_id(id) {
        bail!("invalid session id (use up to 80 letters, digits, '-' or '_')");
    }
    Ok(sessions_dir(config).join(format!("{id}.json")))
}

fn meta_path(config: &Config, id: &str) -> Result<PathBuf> {
    if !valid_session_id(id) {
        bail!("invalid session id");
    }
    Ok(sessions_dir(config).join(format!("{id}.meta.json")))
}

fn meta_from_session(id: &str, body: &Value, bytes: u64) -> SessionMeta {
    let str_field = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let int_field = |k: &str, fallback: i64| body.get(k).and_then(Value::as_i64).unwrap_or(fallback);
    let now = now_secs();
    let title = {
        let t = str_field("title").trim().to_string();
        if t.is_empty() { "New chat".to_string() } else { t.chars().take(120).collect() }
    };
    SessionMeta {
        id: id.to_string(),
        title,
        created_at: int_field("createdAt", now),
        updated_at: int_field("updatedAt", now),
        messages: body.get("messages").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0),
        bytes,
    }
}

fn write_atomic(path: &PathBuf, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
    fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("moving into {}", path.display()))?;
    Ok(())
}

/// Save (create or replace) one session. Returns its sidecar metadata.
pub fn put_session(config: &Config, id: &str, body: &Value, raw_bytes: &[u8]) -> Result<SessionMeta> {
    let path = session_path(config, id)?;
    if raw_bytes.len() > MAX_SESSION_BYTES {
        bail!("session is too large ({} MB; limit {} MB)", raw_bytes.len() / (1024 * 1024), MAX_SESSION_BYTES / (1024 * 1024));
    }
    if !body.is_object() {
        bail!("session body must be a JSON object");
    }
    let mut stored = body.clone();
    // The path id is authoritative.
    if let Some(obj) = stored.as_object_mut() {
        obj.insert("id".to_string(), Value::String(id.to_string()));
        if !obj.get("messages").map(Value::is_array).unwrap_or(false) {
            obj.insert("messages".to_string(), Value::Array(Vec::new()));
        }
    }
    let bytes = serde_json::to_vec(&stored)?;
    write_atomic(&path, &bytes)?;
    let meta = meta_from_session(id, &stored, bytes.len() as u64);
    let meta_bytes = serde_json::to_vec(&meta)?;
    write_atomic(&meta_path(config, id)?, &meta_bytes)?;
    Ok(meta)
}

/// Fetch one full session. `Ok(None)` when it does not exist.
pub fn get_session(config: &Config, id: &str) -> Result<Option<Value>> {
    let path = session_path(config, id)?;
    match fs::read(&path) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow!("reading {}: {e}", path.display())),
    }
}

/// List session metadata, newest first. Falls back to scanning the session
/// body if a `.meta.json` sidecar is missing (e.g. copied files / crashes).
pub fn list_sessions(config: &Config) -> Result<Vec<SessionMeta>> {
    let dir = sessions_dir(config);
    let mut out = Vec::new();
    let entries = match fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(anyhow!("listing {}: {e}", dir.display())),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        if name.ends_with(".meta.json") {
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(meta) = serde_json::from_slice::<SessionMeta>(&bytes) {
                    let body_path = dir.join(format!("{}.json", meta.id));
                    if body_path.is_file() && valid_session_id(&meta.id) {
                        out.push(meta);
                    } else {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
    }
    // Heal missing sidecars from session bodies.
    let listed: std::collections::BTreeSet<String> = out.iter().map(|m| m.id.clone()).collect();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
            if name.ends_with(".meta.json") || !name.ends_with(".json") {
                continue;
            }
            let id = name.trim_end_matches(".json");
            if !valid_session_id(id) || listed.contains(id) {
                continue;
            }
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(body) = serde_json::from_slice::<Value>(&bytes) {
                    let meta = meta_from_session(id, &body, bytes.len() as u64);
                    if let Ok(mb) = serde_json::to_vec(&meta) {
                        let _ = write_atomic(&dir.join(format!("{id}.meta.json")), &mb);
                    }
                    out.push(meta);
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
    Ok(out)
}

pub fn delete_session(config: &Config, id: &str) -> Result<bool> {
    let path = session_path(config, id)?;
    let meta = meta_path(config, id)?;
    let existed = path.exists();
    match fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(anyhow!("removing {}: {e}", path.display())),
    }
    let _ = fs::remove_file(&meta);
    delete_graph(config, id);
    Ok(existed)
}

fn graph_path(config: &Config, id: &str) -> Result<PathBuf> {
    if !valid_session_id(id) {
        bail!("invalid session id (use up to 80 letters, digits, '-' or '_')");
    }
    Ok(graph_dir(config).join(format!("{id}.json")))
}

/// Atomically persist a Graph Memory snapshot for one chat. Valid JSON is
/// required; the file is written 0600 on Unix and capped separately from
/// session bodies so an oversized graph can never hurt the session store.
pub fn put_graph(config: &Config, id: &str, raw: &[u8]) -> Result<PathBuf> {
    if raw.len() > MAX_GRAPH_BYTES {
        bail!(
            "graph snapshot is too large ({} MB; limit {} MB)",
            raw.len() / (1024 * 1024),
            MAX_GRAPH_BYTES / (1024 * 1024)
        );
    }
    serde_json::from_slice::<Value>(raw).map_err(|e| anyhow!("invalid graph JSON: {e}"))?;
    let path = graph_path(config, id)?;
    let dir = graph_dir(config);
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let tmp = dir.join(format!(".{id}.json.tmp"));
    fs::write(&tmp, raw).with_context(|| format!("writing {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, &path).with_context(|| format!("moving {}", path.display()))?;
    Ok(path)
}

/// Best-effort removal of a chat's graph snapshot.
pub fn delete_graph(config: &Config, id: &str) {
    if let Ok(path) = graph_path(config, id) {
        let _ = fs::remove_file(path);
    }
}

/// Bytes currently used by all stored conversation files.
pub fn disk_usage(config: &Config) -> (usize, u64) {
    let mut count = 0usize;
    let mut bytes = 0u64;
    if let Ok(entries) = fs::read_dir(sessions_dir(config)) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.ends_with(".json") {
                    if let Ok(md) = entry.metadata() {
                        count += 1;
                        bytes = bytes.saturating_add(md.len());
                    }
                }
            }
        }
    }
    (count, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> (tempfile::TempDir, Config) {
        let dir = tempfile::tempdir().unwrap();
        let c = Config::with_home(dir.path().join("home"));
        c.ensure_dirs().unwrap();
        (dir, c)
    }

    #[test]
    fn ids_are_strictly_validated() {
        assert!(valid_session_id("chat-1734_ab"));
        assert!(!valid_session_id(""));
        assert!(!valid_session_id("../escape"));
        assert!(!valid_session_id("a/b"));
        assert!(!valid_session_id("spaces here"));
        assert!(!valid_session_id(&"x".repeat(81)));
    }

    #[test]
    fn put_get_list_delete_roundtrip() {
        let (_d, c) = cfg();
        let body = json!({"id":"chat_1","title":"Long chat","createdAt":100,"updatedAt":200,"messages":[{"role":"user","content":"hi"}]});
        let raw = serde_json::to_vec(&body).unwrap();
        let meta = put_session(&c, "chat_1", &body, &raw).unwrap();
        assert_eq!(meta.messages, 1);
        assert_eq!(meta.title, "Long chat");
        let got = get_session(&c, "chat_1").unwrap().unwrap();
        assert_eq!(got["id"], "chat_1");
        assert!(get_session(&c, "chat_missing").unwrap().is_none());
        let listed = list_sessions(&c).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "chat_1");
        assert!(delete_session(&c, "chat_1").unwrap());
        assert!(!delete_session(&c, "chat_1").unwrap());
        assert!(list_sessions(&c).unwrap().is_empty());
    }

    #[test]
    fn put_rejects_traversal_and_bad_bodies() {
        let (_d, c) = cfg();
        let body = json!({"messages":[]});
        let raw = serde_json::to_vec(&body).unwrap();
        assert!(put_session(&c, "../evil", &body, &raw).is_err());
        assert!(put_session(&c, "chat_2", &json!("not-an-object"), b"\"not-an-object\"").is_err());
        // Path id wins and a missing messages array is repaired.
        put_session(&c, "chat_2", &json!({"id":"other","title":"T"}), b"{}").unwrap();
        let got = get_session(&c, "chat_2").unwrap().unwrap();
        assert_eq!(got["id"], "chat_2");
        assert!(got["messages"].is_array());
    }

    #[test]
    fn missing_sidecar_is_rebuilt_from_body() {
        let (_d, c) = cfg();
        let body = json!({"id":"chat_3","title":"Recovered","createdAt":5,"updatedAt":7,"messages":[]});
        put_session(&c, "chat_3", &body, &serde_json::to_vec(&body).unwrap()).unwrap();
        fs::remove_file(meta_path(&c, "chat_3").unwrap()).unwrap();
        let listed = list_sessions(&c).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].title, "Recovered");
        assert!(meta_path(&c, "chat_3").unwrap().is_file());
    }
}
