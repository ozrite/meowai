//! Scoped API keys. Only Argon2id hashes+per-key salts are stored in SQLite.
//! The single local desktop key is written to `run/local-api-key` (0600 on Unix).

use std::{fs, io::Write, path::Path};

use anyhow::{anyhow, Context, Result};
use argon2::{
    password_hash::{rand_core::OsRng, PasswordHash, PasswordHasher, PasswordVerifier, SaltString},
    Algorithm, Argon2, Params, Version,
};
use rand::RngCore;
use serde::{Deserialize, Serialize};

use crate::{
    config::Config,
    db::{now_secs, Db, KeyRecord},
};

pub const ALL_SCOPES: &[&str] = &[
    "chat",
    "models:read",
    "models:download",
    "extensions",
    "admin",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicKey {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub scopes: Vec<String>,
    pub created_at: i64,
    pub last_used_at: Option<i64>,
    pub revoked: bool,
}

impl From<KeyRecord> for PublicKey {
    fn from(k: KeyRecord) -> Self {
        Self {
            id: k.id,
            name: k.name,
            prefix: k.prefix,
            scopes: k.scopes,
            created_at: k.created_at,
            last_used_at: k.last_used_at,
            revoked: k.revoked,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AuthInfo {
    pub key_id: String,
    pub name: String,
    pub scopes: Vec<String>,
}

impl AuthInfo {
    pub fn allows(&self, scope: &str) -> bool {
        self.scopes
            .iter()
            .any(|s| s == "*" || s == "admin" || s == scope)
    }
}

pub struct KeyManager {
    db: std::sync::Arc<Db>,
    config: Config,
}

impl KeyManager {
    pub fn new(config: Config, db: std::sync::Arc<Db>) -> Self {
        Self { db, config }
    }

    fn argon() -> Argon2<'static> {
        // Explicit modest parameters keep verification fast enough for an
        // interactive localhost gateway while remaining memory-hard.
        Argon2::new(
            Algorithm::Argon2id,
            Version::V0x13,
            Params::new(19 * 1024, 2, 1, None).expect("valid argon2 params"),
        )
    }

    fn make_record(name: &str, scopes: Vec<String>) -> (KeyRecord, String) {
        let mut secret = [0u8; 24];
        OsRng.fill_bytes(&mut secret);
        let secret_hex = hex::encode(secret);
        let prefix = format!("mk_{}", &secret_hex[..8]);
        let token = format!("{prefix}_{secret_hex}");
        let mut salt_bytes = [0u8; 16];
        OsRng.fill_bytes(&mut salt_bytes);
        let salt = SaltString::encode_b64(&salt_bytes).expect("salt encoding");
        let hash = Self::argon()
            .hash_password(token.as_bytes(), &salt)
            .expect("argon2 hashing")
            .to_string();
        let rec = KeyRecord {
            id: format!("key_{}", uuid::Uuid::new_v4().simple()),
            name: name.to_string(),
            prefix,
            salt: salt.to_string(),
            hash,
            scopes,
            created_at: now_secs(),
            last_used_at: None,
            revoked: false,
        };
        (rec, token)
    }

    pub fn create_key(&self, name: &str, scopes: &[String]) -> Result<(PublicKey, String)> {
        let name = name.trim();
        if name.is_empty() {
            return Err(anyhow!("key name is required"));
        }
        let mut clean: Vec<String> = Vec::new();
        for s in scopes {
            let s = s.trim();
            if s == "*" {
                clean.push("admin".into());
                continue;
            }
            if !ALL_SCOPES.contains(&s) {
                return Err(anyhow!("unknown scope '{s}'"));
            }
            if !clean.iter().any(|x| x == s) {
                clean.push(s.to_string());
            }
        }
        if clean.is_empty() {
            return Err(anyhow!("select at least one scope"));
        }
        let (rec, token) = Self::make_record(name, clean);
        self.db.insert_key(&rec)?;
        Ok((rec.into(), token))
    }

    pub fn list_keys(&self) -> Result<Vec<PublicKey>> {
        Ok(self
            .db
            .list_keys()?
            .into_iter()
            .map(PublicKey::from)
            .collect())
    }

    pub fn revoke(&self, id: &str) -> Result<bool> {
        self.db.revoke_key(id)
    }

    /// True when `id` is the desktop session key the local UI relies on.
    /// Revoking it would lock the app out of its own daemon.
    pub fn is_desktop_session(&self, id: &str) -> bool {
        let path = self.config.local_key_path();
        if let Ok(existing) = fs::read_to_string(path) {
            if let Ok(Some(info)) = self.authenticate(existing.trim()) {
                return info.key_id == id;
            }
        }
        false
    }

    /// Verify a bearer token and return its identity.
    pub fn authenticate(&self, token: &str) -> Result<Option<AuthInfo>> {
        let token = token.trim();
        if token.len() < 12 || !token.starts_with("mk_") {
            return Ok(None);
        }
        let prefix = &token[..11];
        let Some(rec) = self.db.find_key_by_prefix(prefix)? else {
            return Ok(None);
        };
        if rec.revoked {
            return Ok(None);
        }
        let parsed = PasswordHash::new(&rec.hash).map_err(|e| anyhow!("bad key hash: {e}"))?;
        if Self::argon()
            .verify_password(token.as_bytes(), &parsed)
            .is_err()
        {
            return Ok(None);
        }
        let _ = self.db.touch_key(&rec.id, now_secs());
        Ok(Some(AuthInfo {
            key_id: rec.id,
            name: rec.name,
            scopes: rec.scopes,
        }))
    }

    /// Ensure a desktop session key exists and is readable only by the owner.
    pub fn ensure_local_key(&self) -> Result<String> {
        let path = self.config.local_key_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Ok(existing) = fs::read_to_string(&path) {
            let existing = existing.trim().to_string();
            if self.authenticate(&existing)?.is_some() {
                return Ok(existing);
            }
        }
        let (rec, token) = Self::make_record(
            "Desktop session",
            vec![
                "admin".into(),
                "chat".into(),
                "models:read".into(),
                "models:download".into(),
                "extensions".into(),
            ],
        );
        self.db.insert_key(&rec)?;
        write_private(&path, &token)?;
        Ok(token)
    }

    pub fn local_key(&self) -> Result<String> {
        if let Ok(existing) = fs::read_to_string(self.config.local_key_path()) {
            let existing = existing.trim().to_string();
            if self.authenticate(&existing)?.is_some() {
                return Ok(existing);
            }
        }
        self.ensure_local_key()
    }
}

pub fn write_private(path: &Path, content: &str) -> Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    file.write_all(content.as_bytes())?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}
