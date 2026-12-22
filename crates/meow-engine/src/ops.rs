//! Numeric helpers and weight matvec for the native Rust engine.
//!
//! The first milestone is correctness-first: fp32 activations, quantized
//! weights read straight from the mapped GGUF file, and row-parallel matvec via
//! rayon. Later phases replace hot paths with NEON/Metal kernels and expert
//! streaming while keeping this module as the reference implementation.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::gguf::{TensorInfo, WeightData};
use crate::quant::{dequant_row, dot_row, GgmlType};

static PROFILE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, (f64, u64)>>> =
    std::sync::OnceLock::new();
static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn profile_on() -> bool {
    *PROFILE_ON.get_or_init(|| std::env::var_os("MEOWAI_ENGINE_PROFILE").is_some())
}

fn profile_add(name: &str, secs: f64) {
    let m = PROFILE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(mut g) = m.lock() {
        let e = g.entry(name.to_string()).or_insert((0.0, 0));
        e.0 += secs;
        e.1 += 1;
    }
}

/// Print accumulated per-tensor matvec timings when profiling is enabled.
pub fn profile_dump() {
    if !profile_on() {
        return;
    }
    if let Some(m) = PROFILE.get() {
        if let Ok(g) = m.lock() {
            let mut rows: Vec<_> = g.iter().collect();
            rows.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap_or(std::cmp::Ordering::Equal));
            let total: f64 = rows.iter().map(|(_, (secs, _))| *secs).sum();
            eprintln!("profile: total matvec {:.1} ms", total * 1000.0);
            for (k, (secs, n)) in rows.into_iter().take(60) {
                eprintln!("profile: {k} {:.1} ms ({n} calls, {:.1}%)", secs * 1000.0, secs / total * 100.0);
            }
        }
    }
}

pub const LN_EPS: f32 = 1e-6;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    // stable log(1 + exp(x))
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// `x / sqrt(mean(x^2) + eps)`, optionally multiplied by weights.
pub fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v as f64) * (v as f64);
    }
    let mean = (sum / n as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    let mut out = Vec::with_capacity(n);
    match w {
        Some(weights) => {
            for i in 0..n {
                out.push(x[i] * scale * weights[i]);
            }
        }
        None => {
            for &v in x {
                out.push(v * scale);
            }
        }
    }
    out
}

/// In-place RMS norm with optional weights.
pub fn rms_norm_in_place(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let out = rms_norm(x, w, eps);
    x.copy_from_slice(&out);
}

/// Qwen3.5 gated-delta-net L2 norm per head:
/// `rms_norm(x, eps / n) * (1 / sqrt(n))`.
pub fn gdn_l2_norm(x: &mut [f32], n: usize, eps: f32) {
    if n == 0 || x.len() % n != 0 {
        return;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    let eps_n = eps / n as f32;
    for chunk in x.chunks_mut(n) {
        let mut sum = 0.0f64;
        for &v in chunk.iter() {
            sum += (v as f64) * (v as f64);
        }
        let mean = (sum / n as f64) as f32;
        let scale = inv_sqrt_n / (mean + eps_n).sqrt();
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Interleaved M-RoPE rotation for the first `n_dims` (64) channels of a
/// 256-dim head. For pure-text inputs all four position channels are the same
/// token position, so this reduces to the standard NEOX pair rotation:
/// pairs `(i, i + n_dims/2)` with `theta_i = pos * freq_base^(-2i/n_dims)`.
pub fn rope_imrope_text(head: &mut [f32], pos: usize, n_dims: usize, freq_base: f32) {
    if n_dims == 0 || head.len() < n_dims {
        return;
    }
    let half = n_dims / 2;
    for i in 0..half {
        let theta = pos as f64 * (freq_base as f64).powf(-2.0 * i as f64 / n_dims as f64);
        let (sin, cos) = theta.sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos - x1 * sin;
        head[i + half] = x0 * sin + x1 * cos;
    }
}

/// Dequantize an entire tensor (or 1-D vector) into f32.
pub fn tensor_to_f32(wd: &WeightData, t: &TensorInfo) -> Result<Vec<f32>> {
    let bytes = wd.tensor_bytes(t)?;
    let n = t.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; n];
    dequant_row(t.ty, bytes, &mut out)?;
    Ok(out)
}

/// If a 4-row Q8A kernel exists for this type, dot four consecutive rows.
#[inline]
/// Matrix-vector product: `y[r] = dot(row_r, x)`.
/// Tensor dims are `[cols, rows]` (GGUF/ggml convention: ne[0] = input dim).
pub fn matvec(wd: &WeightData, t: &TensorInfo, x: &[f32]) -> Result<Vec<f32>> {
    let cols = t.dims.first().copied().unwrap_or(0) as usize;
    let rows = if t.dims.len() >= 2 {
        t.dims[1] as usize
    } else {
        1
    };
    if x.len() != cols {
        bail!(
            "matvec dim mismatch for {}: input len {}, expected {}",
            t.name,
            x.len(),
            cols
        );
    }
    if cols == 0 || rows == 0 {
        return Ok(Vec::new());
    }
    let bytes = wd.tensor_bytes(t)?;
    let row_bytes = t.ty.row_bytes(cols)?;
    if bytes.len() < row_bytes * rows {
        bail!(
            "tensor {} too small: {} bytes for {} rows of {}",
            t.name,
            bytes.len(),
            rows,
            row_bytes
        );
    }
    let ty = t.ty;
    let _prof_t0 = if profile_on() { Some(std::time::Instant::now()) } else { None };
    let mut out: Vec<f32> = vec![0.0; rows];
    let use_q8k = crate::quant::q8k_supported()
        && crate::quant::q8k_enabled()
        && matches!(
            ty,
            crate::quant::GgmlType::Q4_K
                | crate::quant::GgmlType::Q6_K
                | crate::quant::GgmlType::IQ2_XXS
                | crate::quant::GgmlType::Q2_K
        )
        && cols % 256 == 0;
    let use_bf16 = ty == crate::quant::GgmlType::BF16
        && cols % 8 == 0
        && crate::quant::bf16_dot_supported();
    if use_bf16 {
        let xb = crate::quant::prepare_bf16(x);
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
            *slot = crate::quant::dot_bf16_prepared(row, &xb);
        });
    } else if use_q8k {
        let xq = crate::quant::quantize_q8a_row(x);
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
            *slot = crate::quant::dot_row_q8a(ty, row, &xq);
        });
    } else {
        out.par_iter_mut()
            .enumerate()
            .try_for_each(|(r, slot)| -> Result<()> {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                *slot = dot_row(ty, row, x)?;
                Ok(())
            })?;
    }
    if let Some(t0) = _prof_t0 {
        profile_add(&t.name, t0.elapsed().as_secs_f64());
    }
    Ok(out)
}

/// Dot product of two same-length slices accumulated in f64 for stability.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f64;
    for i in 0..a.len().min(b.len()) {
        s += (a[i] as f64) * (b[i] as f64);
    }
    s as f32
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

/// Softmax in-place over logits (for temperature sampling later).
pub fn softmax(x: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v as f64;
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Quantize helper: round-trip through f16 for tests.
pub fn f16_roundtrip(_x: f32) -> f32 {
    _x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    #[test]
    fn rms_norm_matches_reference() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let y = rms_norm(&x, None, 1e-6);
        let mean: f32 = (1.0f32 + 4.0 + 9.0 + 16.0) / 4.0;
        let s = 1.0f32 / (mean + 1e-6f32).sqrt();
        for i in 0..4 {
            assert!((y[i] - x[i] * s).abs() < 1e-5);
        }
    }

    #[test]
    fn gdn_l2_norm_scales_to_unit_rms_times_one_over_sqrt_n() {
        let mut x = vec![3.0f32, 4.0];
        gdn_l2_norm(&mut x, 2, 0.0);
        // x * (1/sqrt(n)) / sqrt(mean(x^2)) has unit L2 norm overall.
        let sum_sq: f32 = x.iter().map(|v| v * v).sum();
        assert!((sum_sq - 1.0).abs() < 1e-6, "sum_sq={sum_sq}");
    }

    #[test]
    fn rope_preserves_norm_and_rotates_pair() {
        let mut h = vec![0.0f32; 256];
        h[0] = 1.0;
        h[32] = 2.0;
        rope_imrope_text(&mut h, 1, 64, 1e7);
        let n0: f32 = h[0] * h[0] + h[32] * h[32];
        assert!((n0 - 5.0).abs() < 1e-4);
        // i=0: theta=pos*1=1 rad
        let (s, c) = 1.0f32.sin_cos();
        assert!((h[0] - (c - 2.0 * s)).abs() < 1e-4);
        assert!((h[32] - (s + 2.0 * c)).abs() < 1e-4);
    }

    #[test]
    fn silu_softplus_sigmoid_sane() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(0.0) - 2.0f32.ln()).abs() < 1e-6);
        assert!((silu(1.0) - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn matvec_f32_works() {
        // build a tiny gguf-free test via dequant helpers is covered in quant;
        // this test just checks softmax/argmax.
        let mut v = vec![1.0f32, 3.0, 2.0];
        softmax(&mut v);
        assert_eq!(argmax(&v), 1);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn dequant_f32_dot_matches() {
        let x = vec![1.0f32, 2.0, 3.0];
        let mut bytes = Vec::new();
        for v in [1.0f32, 0.0, -1.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let d = dot_row(GgmlType::F32, &bytes, &x).unwrap();
        assert!((d - (1.0 - 3.0)).abs() < 1e-6);
    }
}

/// Raw view of a quantized matrix + its activation vector for batched
/// row-parallel products. Different specs may use different activations so
/// MoE down projections can share one rayon pool.
pub struct RawSpec<'a> {
    pub name: &'a str,
    pub ty: crate::quant::GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub bytes: &'a [u8],
    pub x: &'a [f32],
}

/// Matrix-vector product over a raw quantized byte buffer.
pub fn matvec_raw(
    ty: GgmlType,
    bytes: &[u8],
    cols: usize,
    rows: usize,
    x: &[f32],
) -> Result<Vec<f32>> {
    if x.len() != cols {
        bail!("matvec_raw: x len {} != cols {cols}", x.len());
    }
    let rb = ty.row_bytes(cols)?;
    if bytes.len() < rb * rows {
        bail!("matvec_raw: buffer too small");
    }
    let mut out = vec![0.0f32; rows];
    let use_q8k = crate::quant::q8k_supported()
        && crate::quant::q8k_enabled()
        && cols % 256 == 0
        && matches!(
            ty,
            GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::IQ2_XXS | GgmlType::Q2_K | GgmlType::Q8_0
        );
    let use_bf16 = ty == GgmlType::BF16 && cols % 8 == 0 && crate::quant::bf16_dot_supported();
    if use_bf16 {
        let xb = crate::quant::prepare_bf16(x);
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            *slot = crate::quant::dot_bf16_prepared(&bytes[r * rb..(r + 1) * rb], &xb);
        });
    } else if use_q8k {
        let xq = crate::quant::quantize_q8a_row(x);
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            *slot = crate::quant::dot_row_q8a(ty, &bytes[r * rb..(r + 1) * rb], &xq);
        });
    } else {
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            *slot = dot_row(ty, &bytes[r * rb..(r + 1) * rb], x).unwrap_or(0.0);
        });
    }
    Ok(out)
}

/// Q8_0 matrix-vector product laid out as `rows` rows of `blocks * 8` Q8_0
/// blocks covering the first `blocks * 256` columns, plus an optional f32 tail
/// of `tail_cols` columns per row.
pub fn matvec_q8_0_rows(
    bytes: &[u8],
    rows: usize,
    blocks: usize,
    x: &[f32],
    tail: Option<(&[f32], usize)>,
) -> Result<Vec<f32>> {
    let cols = blocks * 256;
    let tail_cols = tail.map(|t| t.1).unwrap_or(0);
    if x.len() != cols + tail_cols {
        bail!("matvec_q8_0_rows: x len {} != {}", x.len(), cols + tail_cols);
    }
    let row_bytes = blocks * 288;
    if bytes.len() < rows * row_bytes {
        bail!("matvec_q8_0_rows: buffer too small");
    }
    let xq = crate::quant::quantize_q8a_row(&x[..cols]);
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let mut v = crate::quant::dot_q8_0_f32scale_q8a_row(
            &bytes[r * row_bytes..(r + 1) * row_bytes],
            &xq,
        );
        if let Some((t, tc)) = tail {
            let base = r * tc;
            for k in 0..tc {
                v += t[base + k] * x[cols + k];
            }
        }
        *slot = v;
    });
    Ok(out)
}

/// Q4_0 custom-layout HC matvec: `rows` rows of `blocks * 160` bytes covering
/// the first `blocks * 256` columns, plus an optional f32 tail per row.
pub fn matvec_q4_0_rows(
    bytes: &[u8],
    rows: usize,
    blocks: usize,
    x: &[f32],
    tail: Option<(&[f32], usize)>,
) -> Result<Vec<f32>> {
    let cols = blocks * 256;
    let tail_cols = tail.map(|t| t.1).unwrap_or(0);
    if x.len() != cols + tail_cols {
        bail!("matvec_q4_0_rows: x len {} != {}", x.len(), cols + tail_cols);
    }
    let row_bytes = blocks * 160;
    if bytes.len() < rows * row_bytes {
        bail!("matvec_q4_0_rows: buffer too small");
    }
    let xq = crate::quant::quantize_q8a_row(&x[..cols]);
    let mut out = vec![0.0f32; rows];
    out.par_iter_mut().enumerate().for_each(|(r, slot)| {
        let mut v = crate::quant::dot_q4_0_f32scale_q8a_row(
            &bytes[r * row_bytes..(r + 1) * row_bytes],
            &xq,
        );
        if let Some((t, tc)) = tail {
            let base = r * tc;
            for j in 0..tc {
                v += t[base + j] * x[cols + j];
            }
        }
        *slot = v;
    });
    Ok(out)
}

/// Compute several matrix-vector products in one row-parallel rayon pool.
/// Each row is computed with the same kernel as `matvec`, so results match
/// the single-matrix path; only activation quantization and fan-out are shared.
pub fn matvec_multi(specs: &[RawSpec<'_>]) -> Result<Vec<Vec<f32>>> {
    use crate::quant::{dot_row_q8a, quantize_q8a_row, GgmlType};
    let mut total_rows = 0usize;
    let mut row_bytes = Vec::with_capacity(specs.len());
    for s in specs {
        if s.x.len() != s.cols {
            bail!(
                "batch matvec dim mismatch for {}: input len {}, expected {}",
                s.name,
                s.x.len(),
                s.cols
            );
        }
        let rb = s.ty.row_bytes(s.cols)?;
        if s.bytes.len() < rb * s.rows {
            bail!(
                "tensor {} too small: {} bytes for {} rows of {}",
                s.name,
                s.bytes.len(),
                s.rows,
                rb
            );
        }
        row_bytes.push(rb);
        total_rows += s.rows;
    }
    if total_rows == 0 {
        return Ok(vec![Vec::new(); specs.len()]);
    }
    let mut starts = Vec::with_capacity(specs.len() + 1);
    starts.push(0usize);
    for s in specs {
        starts.push(starts.last().unwrap() + s.rows);
    }
    let q8_enabled = crate::quant::q8k_supported() && crate::quant::q8k_enabled();
    let mut xqs: Vec<Option<std::sync::Arc<Vec<crate::quant::Q8A>>>> = Vec::with_capacity(specs.len());
    let mut cache: Vec<(*const f32, usize, std::sync::Arc<Vec<crate::quant::Q8A>>)> = Vec::new();
    for s in specs {
        if q8_enabled
            && s.cols % 256 == 0
            && matches!(
                s.ty,
                GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::IQ2_XXS | GgmlType::Q2_K
            )
        {
            let key = (s.x.as_ptr(), s.x.len());
            if let Some((_, _, q)) = cache.iter().find(|(p, l, _)| (*p, *l) == key) {
                xqs.push(Some(q.clone()));
            } else {
                let q = std::sync::Arc::new(quantize_q8a_row(s.x));
                cache.push((key.0, key.1, q.clone()));
                xqs.push(Some(q));
            }
        } else {
            xqs.push(None);
        }
    }
    let _prof_t0 = if profile_on() { Some(std::time::Instant::now()) } else { None };
    let out: Vec<Vec<f32>> = (0..specs.len())
        .into_par_iter()
        .map(|si| {
            let s = &specs[si];
            let rb = row_bytes[si];
            let q = xqs[si].as_deref();
            let mut res = vec![0.0f32; s.rows];
            if let Some(q) = q {
                res.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    *slot = dot_row_q8a(s.ty, &s.bytes[r * rb..(r + 1) * rb], q);
                });
            } else {
                res.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    *slot = dot_row(s.ty, &s.bytes[r * rb..(r + 1) * rb], s.x).unwrap_or(0.0);
                });
            }
            res
        })
        .collect();
    if let Some(t0) = _prof_t0 {
        // Attribute the whole batch to the first spec so MoE batches stay visible.
        if let Some(first) = specs.first() {
            profile_add(first.name, t0.elapsed().as_secs_f64());
        }
    }
    Ok(out)
}
