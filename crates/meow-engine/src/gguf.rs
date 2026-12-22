//! Full GGUF v2/v3 parser used by the native Rust engine.
//!
//! Unlike `meow-core`'s metadata-only helper, this validates every tensor
//! descriptor and exposes the aligned data offset so tensors can be read
//! through a mapped or positioned view.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use crate::quant::GgmlType;

#[derive(Clone, Debug)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Self::U8(v) => *v as u64,
            Self::U16(v) => *v as u64,
            Self::U32(v) => *v as u64,
            Self::U64(v) => *v,
            Self::I8(v) if *v >= 0 => *v as u64,
            Self::I16(v) if *v >= 0 => *v as u64,
            Self::I32(v) if *v >= 0 => *v as u64,
            Self::I64(v) if *v >= 0 => *v as u64,
            _ => return None,
        })
    }

    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Self::U8(v) => *v as i64,
            Self::U16(v) => *v as i64,
            Self::U32(v) => *v as i64,
            Self::U64(v) => i64::try_from(*v).ok()?,
            Self::I8(v) => *v as i64,
            Self::I16(v) => *v as i64,
            Self::I32(v) => *v as i64,
            Self::I64(v) => *v,
            _ => return None,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => self.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<String>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?.to_string());
        }
        Some(out)
    }

    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(u32::try_from(v.as_u64()?).ok()?);
        }
        Some(out)
    }

    pub fn as_bool_array(&self) -> Option<Vec<bool>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_bool()?);
        }
        Some(out)
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_f32()?);
        }
        Some(out)
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimensions: dims[0] is the fastest-varying axis (row length).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset relative to the GGUF data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Row length in elements (input dimension for matrices).
    pub fn cols(&self) -> usize {
        self.dims
            .first()
            .and_then(|&v| usize::try_from(v).ok())
            .unwrap_or(usize::MAX)
    }

    /// Number of rows (output dimension for matrices; 1 for vectors).
    pub fn rows(&self) -> usize {
        if self.dims.len() <= 1 {
            1
        } else {
            usize::try_from(self.dims[1]).unwrap_or(usize::MAX)
        }
    }

    pub fn nbytes(&self) -> Result<usize> {
        let cols = self.cols();
        let rows = self
            .dims
            .iter()
            .skip(1)
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .context("tensor dimension product overflow")?
            .max(1);
        let rows = usize::try_from(rows).context("tensor row count exceeds address space")?;
        let row_b = self.ty.row_bytes(cols)?;
        row_b.checked_mul(rows).context("tensor byte size overflow")
    }
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub alignment: u64,
}

struct Cursor {
    r: BufReader<File>,
    pos: u64,
}

impl Cursor {
    fn new(file: File) -> Self {
        Self {
            r: BufReader::with_capacity(1 << 20, file),
            pos: 0,
        }
    }
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.r
            .read_exact(buf)
            .context("unexpected end of GGUF file")?;
        self.pos = self
            .pos
            .checked_add(buf.len() as u64)
            .context("GGUF cursor position overflow")?;
        Ok(())
    }
    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn read_u16(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }
    fn read_i16(&mut self) -> Result<i16> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }
    fn read_i32(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }
    fn read_i64(&mut self) -> Result<i64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }
    fn read_f32(&mut self) -> Result<f32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }
    fn read_f64(&mut self) -> Result<f64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }
    fn read_string(&mut self) -> Result<String> {
        let n = self.read_u64()? as usize;
        if n > 1 << 30 {
            bail!("GGUF string too large: {n} bytes");
        }
        let mut buf = vec![0u8; n];
        self.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    fn read_value(&mut self, ty: u32, depth: usize) -> Result<MetaValue> {
        if depth > 8 {
            bail!("GGUF metadata array nested too deeply");
        }
        Ok(match ty {
            0 => MetaValue::U8(self.read_u8()?),
            1 => MetaValue::I8(self.read_i8()?),
            2 => MetaValue::U16(self.read_u16()?),
            3 => MetaValue::I16(self.read_i16()?),
            4 => MetaValue::U32(self.read_u32()?),
            5 => MetaValue::I32(self.read_i32()?),
            6 => MetaValue::F32(self.read_f32()?),
            7 => MetaValue::Bool(self.read_u8()? != 0),
            8 => MetaValue::String(self.read_string()?),
            9 => {
                let elem_ty = self.read_u32()?;
                let count = self.read_u64()? as usize;
                // Guard against corrupted counts: each scalar needs at least 1 byte.
                if count > 1 << 30 {
                    bail!("GGUF array too large: {count} elements");
                }
                let mut arr = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    arr.push(self.read_value(elem_ty, depth + 1)?);
                }
                MetaValue::Array(arr)
            }
            10 => MetaValue::U64(self.read_u64()?),
            11 => MetaValue::I64(self.read_i64()?),
            12 => MetaValue::F64(self.read_f64()?),
            other => bail!("unsupported GGUF metadata type {other}"),
        })
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
        let file_len = file.metadata()?.len();
        let mut cur = Cursor::new(file);
        let mut magic = [0u8; 4];
        cur.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("not a GGUF file (bad magic)");
        }
        let version = cur.read_u32()?;
        if !(1..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }
        let tensor_count = usize::try_from(cur.read_u64()?).context("GGUF tensor count overflow")?;
        let kv_count = usize::try_from(cur.read_u64()?).context("GGUF metadata count overflow")?;

        let mut metadata = HashMap::with_capacity(kv_count.min(1 << 20));
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let ty = cur.read_u32()?;
            let value = cur.read_value(ty, 0)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20));
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims > 4 {
                bail!("tensor {name} has invalid n_dims {n_dims}");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ty_raw = cur.read_u32()?;
            let ty = GgmlType::from_u32(ty_raw)
                .with_context(|| format!("tensor {name} has unsupported type {ty_raw}"))?;
            let offset = cur.read_u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_u64)
            .unwrap_or(32)
            .max(1);
        let pos = cur.pos;
        if !alignment.is_power_of_two() || alignment > (1 << 20) {
            bail!("invalid GGUF alignment {alignment}");
        }
        let data_offset = pos
            .checked_add(alignment - 1)
            .map(|v| v / alignment * alignment)
            .context("GGUF data alignment overflow")?;
        if data_offset > file_len {
            bail!("GGUF data section starts beyond file size");
        }

        // Validate every tensor range once up front.
        for t in &tensors {
            let nb = t
                .nbytes()
                .with_context(|| format!("tensor {} size", t.name))?;
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(nb as u64))
                .ok_or_else(|| anyhow!("tensor {} overflow", t.name))?;
            if end > file_len {
                bail!("tensor {} exceeds file size ({end} > {file_len})", t.name);
            }
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            data_offset,
            alignment,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(MetaValue::as_str)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(MetaValue::as_u64)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta(key).and_then(MetaValue::as_f32)
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        self.meta(key).and_then(MetaValue::as_bool)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Lightweight view of the GGUF data section, mapped read-only on Unix.
pub struct WeightData {
    bytes: &'static [u8],
    owned: Option<Vec<u8>>,
    file: File,
    /// Separate descriptor used for streamed expert reads. On macOS it has
    /// F_NOCACHE set so expert misses do not pollute the unified page cache
    /// (the expert cache holds its own resident copies).
    direct_file: Option<File>,
    data_offset: u64,
}

impl WeightData {
    pub fn open(path: &Path, data_offset: u64) -> Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                bail!("empty model file");
            }
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                bail!(
                    "mmap failed for {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: mapping is read-only and lives for the lifetime of WeightData;
            // Drop unmaps it after all tensor reads/sub-slices are gone.
            let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            let direct_file = match File::open(path) {
                Ok(f) => {
                    #[cfg(target_os = "macos")]
                    {
                        use std::os::unix::io::AsRawFd;
                        // F_NOCACHE = 48 on macOS: bypass unified buffer cache.
                        let rc = unsafe { libc::fcntl(f.as_raw_fd(), 48, 1) };
                        if rc != 0 {
                            eprintln!(
                                "WeightData: F_NOCACHE failed ({}); using the normal positioned-read path",
                                std::io::Error::last_os_error()
                            );
                        }
                    }
                    Some(f)
                }
                Err(e) => {
                    eprintln!("WeightData: direct-I/O descriptor open failed ({e}); using the mapped file descriptor");
                    None
                }
            };
            Ok(Self {
                bytes,
                owned: None,
                file,
                direct_file,
                data_offset,
            })
        }
        #[cfg(not(unix))]
        {
            let file = File::open(path)?;
            let bytes = std::fs::read(path)?;
            Ok(Self {
                bytes: &[],
                owned: Some(bytes),
                file,
                direct_file: None,
                data_offset,
            })
        }
    }

    fn raw(&self) -> &[u8] {
        #[cfg(unix)]
        {
            self.bytes
        }
        #[cfg(not(unix))]
        {
            self.owned.as_deref().unwrap_or(&[])
        }
    }

    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let start = self
            .data_offset
            .checked_add(t.offset)
            .and_then(|v| usize::try_from(v).ok())
            .context("tensor byte offset overflow")?;
        let len = t.nbytes()?;
        let end = start.checked_add(len).context("tensor byte range overflow")?;
        let raw = self.raw();
        raw.get(start..end)
            .ok_or_else(|| anyhow!("tensor {} outside mapped file", t.name))
    }

    pub fn file_len(&self) -> usize {
        self.raw().len()
    }

    /// Read a tensor byte range through the file descriptor instead of
    /// touching the mmap. Used for streamed MoE experts so they do not
    /// compete with the mapped dense weights for resident file pages.
    pub fn read_range(&self, tensor_offset: u64, len: usize) -> Result<Vec<u8>> {
        let abs = self
            .data_offset
            .checked_add(tensor_offset)
            .context("read range offset overflow")?;
        let file_len = if cfg!(unix) {
            self.raw().len() as u64
        } else {
            self.owned.as_ref().map(|v| v.len() as u64).unwrap_or(0)
        };
        let end = abs
            .checked_add(len as u64)
            .context("read range length overflow")?;
        if end > file_len {
            bail!("read range {abs}+{len} beyond file length {file_len}");
        }
        let mut buf = vec![0u8; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let f = self.direct_file.as_ref().unwrap_or(&self.file);
            f.read_exact_at(&mut buf, abs)
                .with_context(|| format!("pread {len} bytes at {abs}"))?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(abs))?;
            f.read_exact(&mut buf)?;
        }
        Ok(buf)
    }
}

#[cfg(unix)]
impl Drop for WeightData {
    fn drop(&mut self) {
        if let Some(owned) = self.owned.take() {
            drop(owned);
            return;
        }
        if !self.bytes.is_empty() {
            unsafe {
                libc::munmap(self.bytes.as_ptr() as *mut libc::c_void, self.bytes.len());
            }
        }
    }
}

#[cfg(not(unix))]
impl Drop for WeightData {
    fn drop(&mut self) {}
}

// SAFETY: the mapping is read-only and immutable after construction.
unsafe impl Send for WeightData {}
unsafe impl Sync for WeightData {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_byte_size_rejects_overflow() {
        let tensor = TensorInfo {
            name: "overflow".to_string(),
            dims: vec![u64::MAX, 2],
            ty: GgmlType::F32,
            offset: 0,
        };
        assert!(tensor.nbytes().is_err());
        let tensor = TensorInfo {
            name: "too-wide".to_string(),
            dims: vec![u64::MAX, u64::MAX],
            ty: GgmlType::F32,
            offset: 0,
        };
        assert!(tensor.nbytes().is_err());
    }
}
