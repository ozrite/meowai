//! Minimal, dependency-free GGUF metadata reader used by the MeowAI Fit Engine.
//!
//! It reads only the header and metadata key/value section (never tensor weights),
//! supports GGUF v1–v3, and extracts architecture, context length, expert counts,
//! and approximate KV-cache bytes per token. It never executes model code.

use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use serde::{Deserialize, Serialize};

const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 1_000_000;
const MAX_WANTED_ARRAY: usize = 4096;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufInfo {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub context_length: Option<u32>,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub expert_shared_count: Option<u32>,
    pub split_count: Option<u32>,
    pub parameter_count: Option<u64>,
    /// Estimated KV-cache bytes per token at fp16 (K and V).
    pub kv_bytes_per_token: u64,
    /// `true` when the estimate came from real architecture metadata, not size heuristics.
    pub kv_estimated_from_shape: bool,
    pub is_moe: bool,
    pub quant: Option<String>,
}

#[derive(Clone, Debug)]
enum MetaValue {
    Number(f64),
    Unsigned(u64),
    Signed(i64),
    Bool,
    Text(String),
    Numbers(Vec<f64>),
}

impl MetaValue {
    fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::Unsigned(v) => Some(*v),
            MetaValue::Signed(v) if *v >= 0 => Some(*v as u64),
            MetaValue::Number(v) if *v >= 0.0 => Some(*v as u64),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Text(v) => Some(v),
            _ => None,
        }
    }
}

pub fn parse_file(path: &Path) -> io::Result<GgufInfo> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    parse_reader(&mut reader, len)
}

pub fn parse_reader<R: Read + Seek>(reader: &mut R, _total_len: u64) -> io::Result<GgufInfo> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a GGUF file",
        ));
    }
    let version = read_u32(reader)?;
    if !(1..=3).contains(&version) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported GGUF version {version}"),
        ));
    }
    let (tensor_count, kv_count) = if version == 1 {
        (read_u32(reader)? as u64, read_u32(reader)? as u64)
    } else {
        (read_u64(reader)?, read_u64(reader)?)
    };
    if kv_count > 1_000_000 || tensor_count > 10_000_000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "implausible GGUF header counts",
        ));
    }

    let mut meta: HashMap<String, MetaValue> = HashMap::new();
    for _ in 0..kv_count {
        let key = read_string(reader)?;
        let value_type = read_u32(reader)?;
        if is_wanted_key(&key) {
            let value = read_value(reader, value_type, 0)?;
            meta.insert(key, value);
        } else {
            skip_value(reader, value_type, 0)?;
        }
    }

    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let get = |suffix: &str| -> Option<&MetaValue> {
        if let Some(a) = &arch {
            if let Some(v) = meta.get(&format!("{a}.{suffix}")) {
                return Some(v);
            }
        }
        meta.iter()
            .find(|(k, _)| k.ends_with(&format!(".{suffix}")))
            .map(|(_, v)| v)
    };
    let get_u32 = |suffix: &str| -> Option<u32> {
        get(suffix)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
    };
    let block_count = get_u32("block_count");
    let embedding_length = get_u32("embedding_length");
    let head_count = get_u32("attention.head_count");
    let head_count_kv = match get("attention.head_count_kv") {
        Some(MetaValue::Numbers(list)) if !list.is_empty() => {
            let max = list.iter().cloned().fold(0.0_f64, f64::max);
            Some(max.ceil().max(1.0) as u32)
        }
        other => other
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
    };
    let key_length = get_u32("attention.key_length");
    let value_length = get_u32("attention.value_length");
    let context_length = get_u32("context_length");
    let expert_count = get_u32("expert_count").or_else(|| get_u32("expert_count_per_layer"));
    let expert_used_count = get_u32("expert_used_count");
    let expert_shared_count = get_u32("expert_shared_count");
    let split_count = get_u32("split.count");
    let file_type = meta
        .get("general.file_type")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok());
    let parameter_count = meta.get("general.parameter_count").and_then(|v| v.as_u64());

    let (kv_bytes_per_token, kv_estimated_from_shape) = estimate_kv_per_token(
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
    );

    let opt_name = meta
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    Ok(GgufInfo {
        architecture: arch,
        name: opt_name,
        file_type,
        context_length,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        expert_used_count,
        expert_shared_count,
        split_count,
        parameter_count,
        kv_bytes_per_token,
        kv_estimated_from_shape,
        is_moe: expert_count.unwrap_or(0) > 1,
        quant: None,
    })
}

/// Heuristic KV estimate when the file has not been downloaded and parsed.
pub fn heuristic_kv_per_token(size_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    match size_bytes {
        0..=1_000_000_000 => 32 * KIB,
        1_000_000_001..=4_000_000_000 => 96 * KIB,
        4_000_000_001..=10_000_000_000 => 128 * KIB,
        10_000_000_001..=30_000_000_000 => 256 * KIB,
        30_000_000_001..=80_000_000_000 => 512 * KIB,
        80_000_000_001..=200_000_000_000 => MIB,
        _ => 2 * MIB,
    }
}

fn estimate_kv_per_token(
    layers: Option<u32>,
    embedding: Option<u32>,
    heads: Option<u32>,
    kv_heads: Option<u32>,
    key_len: Option<u32>,
    value_len: Option<u32>,
) -> (u64, bool) {
    let (Some(layers), Some(emb)) = (layers, embedding) else {
        return (0, false);
    };
    if layers == 0 || emb == 0 {
        return (0, false);
    }
    let emb = emb as u64;
    let layers = layers as u64;
    let head_count = heads.unwrap_or(1).max(1) as u64;
    let derived_head_dim = (emb / head_count).max(8);
    let k = key_len.map(|v| v as u64).unwrap_or(derived_head_dim);
    let v = value_len.map(|v| v as u64).unwrap_or(k);
    let kv_heads = kv_heads.unwrap_or(heads.unwrap_or(1).max(1)) as u64;
    let bytes = layers
        .saturating_mul(kv_heads.max(1))
        .saturating_mul(k.saturating_add(v))
        .saturating_mul(2); // fp16
                            // Hybrid/recurrent layers can make the pure-attention formula too small. Keep a floor
                            // based on the residual stream so the fit estimate errs on the safe side.
    let floor = layers.saturating_mul(emb).saturating_mul(2);
    (bytes.max(floor), true)
}

fn is_wanted_key(key: &str) -> bool {
    matches!(
        key,
        "general.architecture"
            | "general.name"
            | "general.file_type"
            | "general.parameter_count"
            | "split.count"
            | "split.tensors.count"
    ) || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".context_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_count_per_layer")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".expert_shared_count")
        || key.ends_with(".rope.dimension_count")
}

fn read_value<R: Read + Seek>(r: &mut R, ty: u32, depth: u32) -> io::Result<MetaValue> {
    if depth > 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "metadata nesting too deep",
        ));
    }
    match ty {
        0 => Ok(MetaValue::Unsigned(read_u8(r)? as u64)),
        1 => Ok(MetaValue::Signed(read_u8(r)? as i8 as i64)),
        2 => Ok(MetaValue::Unsigned(read_u16(r)? as u64)),
        3 => Ok(MetaValue::Signed(read_u16(r)? as i16 as i64)),
        4 => Ok(MetaValue::Unsigned(read_u32(r)? as u64)),
        5 => Ok(MetaValue::Signed(read_u32(r)? as i32 as i64)),
        6 => Ok(MetaValue::Number(read_f32(r)? as f64)),
        7 => Ok(MetaValue::Bool),
        8 => Ok(MetaValue::Text(read_string(r)?)),
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_ARRAY_ITEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "implausible metadata array length",
                ));
            }
            let numeric = matches!(elem_ty, 0..=6 | 10..=12);
            if numeric && count <= MAX_WANTED_ARRAY as u64 {
                let mut nums = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    nums.push(read_numeric_as_f64(r, elem_ty)?);
                }
                Ok(MetaValue::Numbers(nums))
            } else {
                for _ in 0..count {
                    skip_value(r, elem_ty, depth + 1)?;
                }
                Ok(MetaValue::Numbers(Vec::new()))
            }
        }
        10 => Ok(MetaValue::Unsigned(read_u64(r)?)),
        11 => Ok(MetaValue::Signed(read_u64(r)? as i64)),
        12 => Ok(MetaValue::Number(read_f64(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF metadata type {other}"),
        )),
    }
}

fn read_numeric_as_f64<R: Read>(r: &mut R, ty: u32) -> io::Result<f64> {
    Ok(match ty {
        0 => read_u8(r)? as f64,
        1 => read_u8(r)? as i8 as f64,
        2 => read_u16(r)? as f64,
        3 => read_u16(r)? as i16 as f64,
        4 => read_u32(r)? as f64,
        5 => read_u32(r)? as i32 as f64,
        6 => read_f32(r)? as f64,
        10 => read_u64(r)? as f64,
        11 => read_u64(r)? as i64 as f64,
        12 => read_f64(r)?,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("non-numeric array element type {other}"),
            ))
        }
    })
}

fn skip_value<R: Read + Seek>(r: &mut R, ty: u32, depth: u32) -> io::Result<()> {
    if depth > 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "metadata nesting too deep",
        ));
    }
    match ty {
        0 | 1 | 7 => skip_bytes(r, 1),
        2 | 3 => skip_bytes(r, 2),
        4..=6 => skip_bytes(r, 4),
        8 => {
            let len = read_u64(r)?;
            skip_bytes(r, len)
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_ARRAY_ITEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "implausible metadata array length",
                ));
            }
            match elem_ty {
                0 | 1 | 7 => skip_bytes(r, count)?,
                2 | 3 => skip_bytes(r, count.saturating_mul(2))?,
                4..=6 => skip_bytes(r, count.saturating_mul(4))?,
                10..=12 => skip_bytes(r, count.saturating_mul(8))?,
                _ => {
                    for _ in 0..count {
                        skip_value(r, elem_ty, depth + 1)?;
                    }
                }
            }
            Ok(())
        }
        10..=12 => skip_bytes(r, 8),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF metadata type {other}"),
        )),
    }
}

fn skip_bytes<R: Read + Seek>(r: &mut R, len: u64) -> io::Result<()> {
    if len > 64 * 1024 {
        r.seek(SeekFrom::Current(len as i64))?;
    } else {
        let mut buf = [0u8; 4096];
        let mut left = len;
        while left > 0 {
            let chunk = left.min(buf.len() as u64) as usize;
            r.read_exact(&mut buf[..chunk])?;
            left -= chunk as u64;
        }
    }
    Ok(())
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "implausible GGUF string length",
        ));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    Ok(f32::from_bits(read_u32(r)?))
}
fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    Ok(f64::from_bits(read_u64(r)?))
}

/// Split-GGUF shard naming: `<prefix>-00001-of-00002.gguf`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardInfo {
    /// Filename up to (not including) `-00001-of-00002.gguf`.
    pub prefix: String,
    pub index: u32,
    pub total: u32,
}

/// Parse llama.cpp-style split shard suffixes. Returns `None` for single-file models.
pub fn parse_shard(filename: &str) -> Option<ShardInfo> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))?;
    let bytes = stem.as_bytes();
    if bytes.len() < 16 {
        return None;
    }
    // suffix: "-00001-of-00002" = 15 bytes
    let start = bytes.len().checked_sub(15)?;
    if bytes[start] != b'-' || &bytes[start + 6..start + 10] != b"-of-" {
        return None;
    }
    let index = std::str::from_utf8(&bytes[start + 1..start + 6])
        .ok()?
        .parse::<u32>()
        .ok()?;
    let total = std::str::from_utf8(&bytes[start + 10..start + 15])
        .ok()?
        .parse::<u32>()
        .ok()?;
    if total < 1 || index < 1 || index > total {
        return None;
    }
    Some(ShardInfo {
        prefix: stem[..start].to_string(),
        index,
        total,
    })
}

/// Group key for a file, sharded or not. Paths (including directories) are preserved.
pub fn shard_group_key(filename: &str) -> String {
    match parse_shard(filename) {
        Some(s) => format!("{}::of{}", s.prefix, s.total),
        None => filename.to_string(),
    }
}

/// Guess the quantization label from a GGUF filename.
pub fn quant_from_filename(filename: &str) -> Option<String> {
    let lower = filename.to_ascii_lowercase();
    let known = [
        "mxfp4",
        "ud-iq1_s",
        "ud-iq1_m",
        "ud-iq2_xxs",
        "ud-iq2_xs",
        "ud-iq2_m",
        "ud-iq3_xxs",
        "ud-iq3_xs",
        "ud-iq3_s",
        "ud-iq3_m",
        "ud-iq4_xs",
        "ud-iq4_nl",
        "ud-q2_k_xl",
        "ud-q3_k_xl",
        "ud-q4_k_xl",
        "ud-q5_k_xl",
        "ud-q6_k_xl",
        "ud-q8_k_xl",
        "iq1_s",
        "iq1_m",
        "iq2_xxs",
        "iq2_xs",
        "iq2_s",
        "iq2_m",
        "iq3_xxs",
        "iq3_xs",
        "iq3_s",
        "iq3_m",
        "iq4_xs",
        "iq4_nl",
        "q2_k_s",
        "q2_k",
        "q3_k_s",
        "q3_k_m",
        "q3_k_l",
        "q4_0",
        "q4_1",
        "q4_k_s",
        "q4_k_m",
        "q5_0",
        "q5_1",
        "q5_k_s",
        "q5_k_m",
        "q6_k",
        "q8_0",
        "bf16",
        "f16",
        "f32",
    ];
    for q in known {
        if lower.contains(q) {
            return Some(q.to_ascii_uppercase());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(buf: &mut Vec<u8>, key: &str, value: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, value);
    }

    fn kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&6u64.to_le_bytes());
        kv_str(&mut b, "general.architecture", "qwen3moe");
        kv_str(&mut b, "general.name", "Test MoE");
        kv_u32(&mut b, "qwen3moe.block_count", 48);
        kv_u32(&mut b, "qwen3moe.embedding_length", 2048);
        kv_u32(&mut b, "qwen3moe.attention.head_count", 32);
        kv_u32(&mut b, "qwen3moe.attention.head_count_kv", 4);
        kv_u32(&mut b, "qwen3moe.expert_count", 128);
        // Added after the header was written above: fix kv count to 7.
        b[16..24].copy_from_slice(&7u64.to_le_bytes());
        b
    }

    #[test]
    fn parses_metadata_without_tensors() {
        let data = fixture();
        let mut cur = Cursor::new(&data);
        let info = parse_reader(&mut cur, data.len() as u64).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(info.block_count, Some(48));
        assert_eq!(info.expert_count, Some(128));
        assert!(info.is_moe);
        assert!(info.kv_bytes_per_token > 0);
        assert!(info.kv_estimated_from_shape);
    }

    #[test]
    fn rejects_non_gguf() {
        let data = b"NOPE1234".to_vec();
        let mut cur = Cursor::new(&data);
        assert!(parse_reader(&mut cur, data.len() as u64).is_err());
    }

    #[test]
    fn parses_split_shards() {
        let s = parse_shard("UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00003-of-00009.gguf")
            .unwrap();
        assert_eq!(s.index, 3);
        assert_eq!(s.total, 9);
        assert_eq!(
            shard_group_key("UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00003-of-00009.gguf"),
            "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL::of9"
        );
        assert!(parse_shard("Qwen3.5-9B-Q4_K_M.gguf").is_none());
    }

    #[test]
    fn quant_guessing() {
        assert_eq!(
            quant_from_filename("Qwen3.5-9B-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            quant_from_filename("model-UD-IQ2_XXS-00001-of-00002.gguf").as_deref(),
            Some("UD-IQ2_XXS")
        );
    }
}
