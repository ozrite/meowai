//! Durable state for MeowAI. One SQLite database lives inside the single MeowAI root
//! (`db/meowai.db`) and tracks API keys, every artifact/download, and extensions.

use std::{
    fs,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const STATUS_PENDING: &str = "pending";
pub const STATUS_DOWNLOADING: &str = "downloading";
pub const STATUS_VERIFYING: &str = "verifying";
pub const STATUS_READY: &str = "ready";
pub const STATUS_INTERRUPTED: &str = "interrupted";
pub const STATUS_FAILED: &str = "failed";
pub const STATUS_MISSING: &str = "missing";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artifact {
    pub id: String,
    /// model | runtime | cache
    pub kind: String,
    /// hub | local | runtime
    pub source: String,
    pub repo_id: Option<String>,
    pub filename: String,
    pub name: String,
    /// Path relative to the MeowAI home. All app-owned files live inside the root.
    pub rel_path: String,
    pub url: String,
    pub expected_bytes: Option<u64>,
    pub downloaded_bytes: u64,
    pub sha256: Option<String>,
    pub status: String,
    pub error: Option<String>,
    pub group_id: Option<String>,
    pub group_order: i32,
    pub shard_index: Option<u32>,
    pub shard_total: Option<u32>,
    pub variant: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub completed_at: Option<i64>,
}

impl Artifact {
    pub fn part_rel_path(&self) -> String {
        format!("downloads/{}.part", self.id)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeyRecord {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub salt: String,
    pub hash: String,
    pub scopes: Vec<String>,
    pub created_at: i64,
    pub last_used_at: Option<i64>,
    pub revoked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Extension {
    pub id: String,
    /// feature | mcp | skill | tool
    pub kind: String,
    pub name: String,
    pub description: String,
    pub config: Value,
    pub enabled: bool,
    pub source: String,
    pub version: Option<String>,
    pub installed_at: i64,
    pub updated_at: i64,
}

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init()?;
        Ok(db)
    }

    fn init(&self) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                prefix TEXT NOT NULL UNIQUE,
                salt TEXT NOT NULL,
                hash TEXT NOT NULL,
                scopes TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                last_used_at INTEGER,
                revoked INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                repo_id TEXT,
                filename TEXT NOT NULL,
                name TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                url TEXT NOT NULL,
                expected_bytes INTEGER,
                downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT,
                status TEXT NOT NULL,
                error TEXT,
                group_id TEXT,
                group_order INTEGER NOT NULL DEFAULT 0,
                shard_index INTEGER,
                shard_total INTEGER,
                variant TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                completed_at INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_artifacts_group ON artifacts(group_id);
            CREATE INDEX IF NOT EXISTS idx_artifacts_status ON artifacts(status);
            CREATE TABLE IF NOT EXISTS extensions (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                config_json TEXT NOT NULL DEFAULT '{}',
                enabled INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT 'local',
                version TEXT,
                installed_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            "#,
        )?;
        Ok(())
    }

    // ---- API keys ---------------------------------------------------------

    pub fn insert_key(&self, key: &KeyRecord) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO api_keys (id, name, prefix, salt, hash, scopes, created_at, last_used_at, revoked)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                key.id,
                key.name,
                key.prefix,
                key.salt,
                key.hash,
                key.scopes.join(","),
                key.created_at,
                key.last_used_at,
                key.revoked as i64,
            ],
        )?;
        Ok(())
    }

    pub fn list_keys(&self) -> Result<Vec<KeyRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, name, prefix, salt, hash, scopes, created_at, last_used_at, revoked
             FROM api_keys ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([], key_from_row)?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn find_key_by_prefix(&self, prefix: &str) -> Result<Option<KeyRecord>> {
        let conn = self.conn.lock();
        let rec = conn
            .query_row(
                "SELECT id, name, prefix, salt, hash, scopes, created_at, last_used_at, revoked
                 FROM api_keys WHERE prefix = ?1",
                params![prefix],
                key_from_row,
            )
            .optional()?;
        Ok(rec)
    }

    pub fn touch_key(&self, id: &str, when: i64) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE api_keys SET last_used_at = ?1 WHERE id = ?2",
            params![when, id],
        )?;
        Ok(())
    }

    pub fn revoke_key(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock();
        let n = conn.execute(
            "UPDATE api_keys SET revoked = 1 WHERE id = ?1 AND revoked = 0",
            params![id],
        )?;
        Ok(n > 0)
    }

    // ---- Artifacts --------------------------------------------------------

    pub fn save_artifact(&self, a: &Artifact) -> Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO artifacts (
                id, kind, source, repo_id, filename, name, rel_path, url, expected_bytes,
                downloaded_bytes, sha256, status, error, group_id, group_order, shard_index,
                shard_total, variant, created_at, updated_at, completed_at
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)
             ON CONFLICT(id) DO UPDATE SET
                kind=excluded.kind, source=excluded.source, repo_id=excluded.repo_id,
                filename=excluded.filename, name=excluded.name, rel_path=excluded.rel_path,
                url=excluded.url, expected_bytes=excluded.expected_bytes,
                downloaded_bytes=excluded.downloaded_bytes, sha256=excluded.sha256,
                status=excluded.status, error=excluded.error, group_id=excluded.group_id,
                group_order=excluded.group_order, shard_index=excluded.shard_index,
                shard_total=excluded.shard_total, variant=excluded.variant,
                updated_at=excluded.updated_at, completed_at=excluded.completed_at",
            params![
                a.id,
                a.kind,
                a.source,
                a.repo_id,
                a.filename,
                a.name,
                a.rel_path,
                a.url,
                a.expected_bytes,
                a.downloaded_bytes,
                a.sha256,
                a.status,
                a.error,
                a.group_id,
                a.group_order,
                a.shard_index,
                a.shard_total,
                a.variant,
                a.created_at,
                a.updated_at,
                a.completed_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_artifact(&self, id: &str) -> Result<Option<Artifact>> {
        let conn = self.conn.lock();
        let rec = conn
            .query_row(
                "SELECT id, kind, source, repo_id, filename, name, rel_path, url, expected_bytes,
                        downloaded_bytes, sha256, status, error, group_id, group_order, shard_index,
                        shard_total, variant, created_at, updated_at, completed_at
                 FROM artifacts WHERE id = ?1",
                params![id],
                artifact_from_row,
            )
            .optional()?;
        Ok(rec)
    }

    pub fn list_artifacts(&self, kind: Option<&str>) -> Result<Vec<Artifact>> {
        let conn = self.conn.lock();
        let mut out = Vec::new();
        let sql = "SELECT id, kind, source, repo_id, filename, name, rel_path, url, expected_bytes,
                          downloaded_bytes, sha256, status, error, group_id, group_order, shard_index,
                          shard_total, variant, created_at, updated_at, completed_at
                   FROM artifacts ORDER BY created_at ASC";
        if let Some(kind) = kind {
            let mut stmt = conn.prepare(sql)?;
            // The kind filter is applied in Rust to keep a single row mapper.
            let rows = stmt.query_map([], artifact_from_row)?;
            for row in rows {
                let a = row?;
                if a.kind == kind {
                    out.push(a);
                }
            }
        } else {
            let mut stmt = conn.prepare(sql)?;
            let rows = stmt.query_map([], artifact_from_row)?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }

    pub fn find_artifacts_by_group(&self, group_id: &str) -> Result<Vec<Artifact>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, kind, source, repo_id, filename, name, rel_path, url, expected_bytes,
                    downloaded_bytes, sha256, status, error, group_id, group_order, shard_index,
                    shard_total, variant, created_at, updated_at, completed_at
             FROM artifacts WHERE group_id = ?1 ORDER BY group_order ASC, filename ASC",
        )?;
        let rows = stmt.query_map(params![group_id], artifact_from_row)?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn delete_artifact(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock();
        let n = conn.execute("DELETE FROM artifacts WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    pub fn artifact_by_source_file(
        &self,
        source: &str,
        repo_id: &str,
        filename: &str,
    ) -> Result<Option<Artifact>> {
        let conn = self.conn.lock();
        let rec = conn
            .query_row(
                "SELECT id, kind, source, repo_id, filename, name, rel_path, url, expected_bytes,
                        downloaded_bytes, sha256, status, error, group_id, group_order, shard_index,
                        shard_total, variant, created_at, updated_at, completed_at
                 FROM artifacts WHERE source = ?1 AND repo_id = ?2 AND filename = ?3",
                params![source, repo_id, filename],
                artifact_from_row,
            )
            .optional()?;
        Ok(rec)
    }

    // ---- Extensions -------------------------------------------------------

    pub fn list_extensions(&self) -> Result<Vec<Extension>> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, kind, name, description, config_json, enabled, source, version,
                    installed_at, updated_at
             FROM extensions ORDER BY kind ASC, name ASC",
        )?;
        let rows = stmt.query_map([], extension_from_row)?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn get_extension(&self, id: &str) -> Result<Option<Extension>> {
        let conn = self.conn.lock();
        let rec = conn
            .query_row(
                "SELECT id, kind, name, description, config_json, enabled, source, version,
                        installed_at, updated_at
                 FROM extensions WHERE id = ?1",
                params![id],
                extension_from_row,
            )
            .optional()?;
        Ok(rec)
    }

    pub fn save_extension(&self, e: &Extension) -> Result<()> {
        let conn = self.conn.lock();
        let config = serde_json::to_string(&e.config).unwrap_or_else(|_| "{}".into());
        conn.execute(
            "INSERT INTO extensions (id, kind, name, description, config_json, enabled, source,
                                     version, installed_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
                kind=excluded.kind, name=excluded.name, description=excluded.description,
                config_json=excluded.config_json, enabled=excluded.enabled, source=excluded.source,
                version=excluded.version, updated_at=excluded.updated_at",
            params![
                e.id,
                e.kind,
                e.name,
                e.description,
                config,
                e.enabled as i64,
                e.source,
                e.version,
                e.installed_at,
                e.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn set_extension_enabled(&self, id: &str, enabled: bool, now: i64) -> Result<bool> {
        let conn = self.conn.lock();
        let n = conn.execute(
            "UPDATE extensions SET enabled = ?1, updated_at = ?2 WHERE id = ?3",
            params![enabled as i64, now, id],
        )?;
        Ok(n > 0)
    }

    pub fn delete_extension(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock();
        let n = conn.execute("DELETE FROM extensions WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }
}

fn artifact_from_row(row: &Row<'_>) -> rusqlite::Result<Artifact> {
    Ok(Artifact {
        id: row.get(0)?,
        kind: row.get(1)?,
        source: row.get(2)?,
        repo_id: row.get(3)?,
        filename: row.get(4)?,
        name: row.get(5)?,
        rel_path: row.get(6)?,
        url: row.get(7)?,
        expected_bytes: row.get(8)?,
        downloaded_bytes: row.get(9)?,
        sha256: row.get(10)?,
        status: row.get(11)?,
        error: row.get(12)?,
        group_id: row.get(13)?,
        group_order: row.get(14)?,
        shard_index: row.get(15)?,
        shard_total: row.get(16)?,
        variant: row.get(17)?,
        created_at: row.get(18)?,
        updated_at: row.get(19)?,
        completed_at: row.get(20)?,
    })
}

fn key_from_row(row: &Row<'_>) -> rusqlite::Result<KeyRecord> {
    let scopes: String = row.get(5)?;
    Ok(KeyRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        prefix: row.get(2)?,
        salt: row.get(3)?,
        hash: row.get(4)?,
        scopes: scopes
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        created_at: row.get(6)?,
        last_used_at: row.get(7)?,
        revoked: row.get::<_, i64>(8)? != 0,
    })
}

fn extension_from_row(row: &Row<'_>) -> rusqlite::Result<Extension> {
    let config_json: String = row.get(4)?;
    Ok(Extension {
        id: row.get(0)?,
        kind: row.get(1)?,
        name: row.get(2)?,
        description: row.get(3)?,
        config: serde_json::from_str(&config_json).unwrap_or(Value::Null),
        enabled: row.get::<_, i64>(5)? != 0,
        source: row.get(6)?,
        version: row.get(7)?,
        installed_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
