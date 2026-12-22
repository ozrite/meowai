//! GGML quantized block formats used by MeowAI models.
//!
//! Supports Qwen3.5 (F32/F16/Q4_K/Q6_K) and Qwen4 (BF16/Q2_K/IQ2_XXS/IQ4_NL).

use anyhow::{bail, Result};
use crate::quant_tables::{IQ2XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q2_K = 10,
    Q4_K = 12,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ4_NL = 20,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            12 => Self::Q4_K,
            14 => Self::Q6_K,
            16 => Self::IQ2_XXS,
            20 => Self::IQ4_NL,
            30 => Self::BF16,
            other => bail!("unsupported ggml tensor type {other}"),
        })
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_K | Self::Q4_K | Self::Q6_K | Self::IQ2_XXS => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q4_K => 144,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ4_NL => 18,
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let be = self.block_elems();
        if cols % be != 0 {
            bail!(
                "row length {cols} is not a multiple of {} block size {be}",
                self.name()
            );
        }
        Ok((cols / be) * self.block_bytes())
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q4_K => "Q4_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ4_NL => "IQ4_NL",
            Self::BF16 => "BF16",
        }
    }
}

#[inline]
fn rd_bf16(b: &[u8], off: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[off], b[off + 1]]) as u32) << 16)
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_bits(rd_u32(b, off))
}

pub fn dequant_q2_k_block(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= 84 && out.len() >= 256);
    // block_q2_K layout: scales[16], qs[64], d, dmin (fields reordered
    // ahead of the two f16 scale words in ggml-common.h).
    let scales = &b[0..16];
    let qs = &b[16..80];
    let d = rd_f16(b, 80);
    let dmin = rd_f16(b, 82);
    let mut o = 0usize;
    let mut is = 0usize;
    let mut qoff = 0usize;
    for _ in 0..2 {
        let mut shift = 0u32;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0x0f) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out[o + l] = dl * ((qs[qoff + l] >> shift) & 3) as f32 - ml;
            }
            o += 16;
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0x0f) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out[o + l] = dl * ((qs[qoff + 16 + l] >> shift) & 3) as f32 - ml;
            }
            o += 16;
            shift += 2;
        }
        qoff += 32;
    }
}

pub fn dequant_iq2_xxs_block(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= 66 && out.len() >= 256);
    let d = rd_f16(b, 0);
    let mut o = 0usize;
    for ib32 in 0..8 {
        // qs is uint16_t[QK_K/8]: each 32-value group consumes 8 bytes.
        let base = 2 + 8 * ib32;
        let aux0 = rd_u32(b, base);
        let aux1 = rd_u32(b, base + 4);
        let aux8 = aux0.to_le_bytes();
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let v = db * grid[j] as f32;
                out[o + j] = if signs & (1 << j) != 0 { -v } else { v };
            }
            o += 8;
        }
    }
}

pub fn dequant_iq4_nl_block(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= 18 && out.len() >= 32);
    let d = rd_f16(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        out[j] = d * KVALUES_IQ4NL[(q & 0x0f) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
    }
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / 16_777_216.0); // 2^-24 subnormal
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13))
}

#[inline]
fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequant_q4_k_block(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= 144 && out.len() >= 256);
    let d = rd_f16(b, 0);
    let dmin = rd_f16(b, 2);
    let scales = &b[4..16];
    let qs = &b[16..144];
    let mut is = 0usize;
    let mut qoff = 0usize;
    let mut ooff = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * sc1 as f32;
        let dm1 = dmin * m1 as f32;
        let d2 = d * sc2 as f32;
        let dm2 = dmin * m2 as f32;
        for l in 0..32 {
            let q = qs[qoff + l];
            out[ooff + l] = d1 * (q & 0x0f) as f32 - dm1;
            out[ooff + 32 + l] = d2 * (q >> 4) as f32 - dm2;
        }
        qoff += 32;
        ooff += 64;
        is += 2;
    }
}

pub fn dequant_q6_k_block(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= 210 && out.len() >= 256);
    let ql = &b[0..128];
    let qh = &b[128..192];
    let scales = &b[192..208];
    let d = rd_f16(b, 208);
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    let mut base = 0usize;
    for _half in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let qh_l = qh[qh_off + l];
            let ql_l = ql[ql_off + l];
            let ql_l32 = ql[ql_off + l + 32];
            let q1 = ((ql_l & 0x0f) | ((qh_l & 0x03) << 4)) as i32 - 32;
            let q2 = ((ql_l32 & 0x0f) | (((qh_l >> 2) & 0x03) << 4)) as i32 - 32;
            let q3 = ((ql_l >> 4) | (((qh_l >> 4) & 0x03) << 4)) as i32 - 32;
            let q4 = ((ql_l32 >> 4) | (((qh_l >> 6) & 0x03) << 4)) as i32 - 32;
            let s = |k: usize| scales[sc_off + k] as i8 as f32;
            out[base + l] = d * s(is) * q1 as f32;
            out[base + l + 32] = d * s(is + 2) * q2 as f32;
            out[base + l + 64] = d * s(is + 4) * q3 as f32;
            out[base + l + 96] = d * s(is + 6) * q4 as f32;
        }
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
        base += 128;
    }
}

pub fn dequant_row(ty: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            if bytes.len() < n * 4 {
                bail!("F32 bytes too short");
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            if bytes.len() < n * 2 {
                bail!("F16 bytes too short");
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = rd_f16(bytes, i * 2);
            }
        }
        GgmlType::BF16 => {
            if bytes.len() < n * 2 {
                bail!("BF16 bytes too short");
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = rd_bf16(bytes, i * 2);
            }
        }
        GgmlType::Q2_K => {
            let nb = n / 256;
            if bytes.len() < nb * 84 {
                bail!("Q2_K bytes too short");
            }
            for b in 0..nb {
                dequant_q2_k_block(&bytes[b * 84..b * 84 + 84], &mut out[b * 256..b * 256 + 256]);
            }
        }
        GgmlType::IQ2_XXS => {
            let nb = n / 256;
            if bytes.len() < nb * 66 {
                bail!("IQ2_XXS bytes too short");
            }
            for b in 0..nb {
                dequant_iq2_xxs_block(&bytes[b * 66..b * 66 + 66], &mut out[b * 256..b * 256 + 256]);
            }
        }
        GgmlType::IQ4_NL => {
            let nb = n / 32;
            if bytes.len() < nb * 18 {
                bail!("IQ4_NL bytes too short");
            }
            for b in 0..nb {
                dequant_iq4_nl_block(&bytes[b * 18..b * 18 + 18], &mut out[b * 32..b * 32 + 32]);
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            if bytes.len() < nb * 18 {
                bail!("Q4_0 bytes too short");
            }
            for b in 0..nb {
                let bb = &bytes[b * 18..b * 18 + 18];
                let d = rd_f16(bb, 0);
                for l in 0..16 {
                    let q = bb[2 + l];
                    out[b * 32 + l] = ((q & 0x0f) as f32 - 8.0) * d;
                    out[b * 32 + l + 16] = ((q >> 4) as f32 - 8.0) * d;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            if bytes.len() < nb * 34 {
                bail!("Q8_0 bytes too short");
            }
            for b in 0..nb {
                let bb = &bytes[b * 34..b * 34 + 34];
                let d = rd_f16(bb, 0);
                for l in 0..32 {
                    out[b * 32 + l] = bb[2 + l] as i8 as f32 * d;
                }
            }
        }
        GgmlType::Q4_K => {
            let nb = n / 256;
            if bytes.len() < nb * 144 {
                bail!("Q4_K bytes too short");
            }
            for b in 0..nb {
                dequant_q4_k_block(
                    &bytes[b * 144..b * 144 + 144],
                    &mut out[b * 256..b * 256 + 256],
                );
            }
        }
        GgmlType::Q6_K => {
            let nb = n / 256;
            if bytes.len() < nb * 210 {
                bail!("Q6_K bytes too short");
            }
            for b in 0..nb {
                dequant_q6_k_block(
                    &bytes[b * 210..b * 210 + 210],
                    &mut out[b * 256..b * 256 + 256],
                );
            }
        }
    }
    Ok(())
}

/// Dot product of a quantized row with a float vector, without allocating.
pub fn dot_row(ty: GgmlType, bytes: &[u8], x: &[f32]) -> Result<f32> {
    let n = x.len();
    let needed = ty.row_bytes(n)?;
    if bytes.len() < needed {
        bail!(
            "{} row needs {needed} bytes for {n} values, got {}",
            ty.name(),
            bytes.len()
        );
    }
    if n == 0 {
        return Ok(0.0);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            match ty {
                GgmlType::Q4_K if n % 256 == 0 => {
                    // SAFETY: neon is available, n is a multiple of the 256-element block.
                    return Ok(unsafe { neon::dot_q4_k_row(bytes, x) });
                }
                GgmlType::Q6_K if n % 256 == 0 => {
                    return Ok(unsafe { neon::dot_q6_k_row(bytes, x) });
                }
                GgmlType::IQ2_XXS if n % 256 == 0 && q8k_enabled() && q8k_supported() => {
                    return Ok(unsafe { neon::dot_iq2_xxs_q8a_row(bytes, &quantize_q8a_row(x)) });
                }
                GgmlType::Q2_K if n % 256 == 0 && q8k_enabled() && q8k_supported() => {
                    return Ok(unsafe { neon::dot_q2_k_q8a_row(bytes, &quantize_q8a_row(x)) });
                }
                GgmlType::F32 => {
                    return Ok(unsafe { neon::dot_f32_row_neon(bytes, x) });
                }
                GgmlType::BF16 => {
                    return Ok(unsafe { neon::dot_bf16_row(bytes, x) });
                }
                _ => {}
            }
        }
    }
    match ty {
        GgmlType::F32 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                let w = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                acc += w * x[i];
            }
            Ok(acc)
        }
        GgmlType::F16 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                acc += rd_f16(bytes, i * 2) * x[i];
            }
            Ok(acc)
        }
        GgmlType::BF16 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                acc += rd_bf16(bytes, i * 2) * x[i];
            }
            Ok(acc)
        }
        GgmlType::Q4_0
        | GgmlType::Q8_0
        | GgmlType::Q2_K
        | GgmlType::Q4_K
        | GgmlType::Q6_K
        | GgmlType::IQ2_XXS
        | GgmlType::IQ4_NL => {
            let nb = n / ty.block_elems();
            let mut tmp = [0.0f32; 256];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let be = ty.block_elems();
                let bb = &bytes[b * ty.block_bytes()..(b + 1) * ty.block_bytes()];
                match ty {
                    GgmlType::Q4_K => dequant_q4_k_block(bb, &mut tmp[..256]),
                    GgmlType::Q6_K => dequant_q6_k_block(bb, &mut tmp[..256]),
                    GgmlType::Q2_K => dequant_q2_k_block(bb, &mut tmp[..256]),
                    GgmlType::IQ2_XXS => dequant_iq2_xxs_block(bb, &mut tmp[..256]),
                    GgmlType::IQ4_NL => dequant_iq4_nl_block(bb, &mut tmp[..32]),
                    _ => dequant_row(ty, bb, &mut tmp[..be])?,
                }
                let xs = &x[b * be..(b + 1) * be];
                for i in 0..be {
                    acc += tmp[i] * xs[i];
                }
            }
            Ok(acc)
        }
    }
}

/// A row of activations quantized to int8 in 32-value groups: `qs` holds
/// signed 8-bit values for the 256-element super-block, with one f32 scale
/// `d[g]` and one int16 sum `bsums[g]` per 32-value group. Smaller groups than
/// the 256-wide Q8_K scale keep quantization error low enough to preserve
/// greedy parity on near-ties while still using the ARM dot-product kernels.
#[derive(Clone)]
pub struct Q8A {
    pub d: [f32; 8],
    pub qs: [i8; 256],
    pub bsums: [i16; 8],
    /// Signed sums of each 16-value half-group (used by Q2_K).
    pub hsums16: [i16; 16],
}

/// Quantize a row of f32 activations into 256-value super-blocks of 32-value
/// int8 groups (`scale = max_abs / 127`, round to nearest, clamp ±127).
pub fn quantize_q8a_row(x: &[f32]) -> Vec<Q8A> {
    let nb = x.len() / 256;
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let mut blk = Q8A {
            d: [0.0; 8],
            qs: [0i8; 256],
            bsums: [0i16; 8],
            hsums16: [0i16; 16],
        };
        for g in 0..8 {
            let src = &x[b * 256 + g * 32..b * 256 + (g + 1) * 32];
            let mut amax = 0.0f32;
            for &v in src {
                amax = amax.max(v.abs());
            }
            if amax == 0.0 {
                continue;
            }
            let scale = amax / 127.0f32;
            let mut sum = 0i32;
            let mut sum_lo = 0i32;
            for (i, &v) in src.iter().enumerate() {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i32;
                blk.qs[g * 32 + i] = q as i8;
                sum += q;
                if i < 16 {
                    sum_lo += q;
                }
            }
            blk.d[g] = scale;
            blk.bsums[g] = sum as i16;
            blk.hsums16[g * 2] = sum_lo as i16;
            blk.hsums16[g * 2 + 1] = (sum - sum_lo) as i16;
        }
        out.push(blk);
    }
    out
}

/// Whether this build/CPU has the fused int8 activation path (AArch64 dotprod).
pub fn q8k_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Runtime toggle for the int8 activation kernels (default on when the CPU
/// supports dot-product; set `MEOWAI_ENGINE_NO_Q8K=1` for the float fallback).
pub fn q8k_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MEOWAI_ENGINE_NO_Q8K").is_none())
}

/// Custom HC-layout Q4_0 row dot (8 f32 scales + 128 packed nibble bytes / 256 cols).
pub fn dot_q4_0_f32scale_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
    let Some(needed) = xq.len().checked_mul(160) else {
        return f32::NAN;
    };
    if bytes.len() < needed {
        return f32::NAN;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if q8k_supported() {
            return unsafe { neon::dot_q4_0_f32scale_q8a_row(bytes, xq) };
        }
    }
    let mut total = 0.0f32;
    for (b, xb) in xq.iter().enumerate() {
        let base = b * 160;
        for g in 0..8 {
            let d = f32::from_le_bytes(bytes[base + 128 + g * 4..base + 128 + g * 4 + 4].try_into().unwrap());
            let mut dot = 0i32;
            for i in 0..16 {
                let byte = bytes[base + g * 16 + i];
                let lo = (byte & 0x0f) as i32 - 8;
                let hi = (byte >> 4) as i32 - 8;
                dot += lo * xb.qs[g * 32 + i] as i32 + hi * xb.qs[g * 32 + 16 + i] as i32;
            }
            total += dot as f32 * d * xb.d[g];
        }
    }
    total
}

/// Four-row custom Q4_0 HC dot.
pub fn dot_q4_0_f32scale_q8a_4rows(bytes: &[u8], stride: usize, xq: &[Q8A]) -> [f32; 4] {
    let valid = stride >= xq.len().saturating_mul(160)
        && stride.checked_mul(4).map(|n| bytes.len() >= n).unwrap_or(false);
    if !valid {
        return [f32::NAN; 4];
    }
    #[cfg(target_arch = "aarch64")]
    {
        if q8k_supported() {
            return unsafe { neon::dot_q4_0_f32scale_q8a_4rows(bytes, stride, xq) };
        }
    }
    [
        dot_q4_0_f32scale_q8a_row(&bytes[..stride], xq),
        dot_q4_0_f32scale_q8a_row(&bytes[stride..stride * 2], xq),
        dot_q4_0_f32scale_q8a_row(&bytes[stride * 2..stride * 3], xq),
        dot_q4_0_f32scale_q8a_row(&bytes[stride * 3..], xq),
    ]
}

/// Custom HC-layout Q8 row dot (8 f32 scales + 256 int8 per 256 cols).
pub fn dot_q8_0_f32scale_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
    let Some(needed) = xq.len().checked_mul(288) else {
        return f32::NAN;
    };
    if bytes.len() < needed {
        return f32::NAN;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::quant::q8k_supported() {
            return unsafe { neon::dot_q8_0_f32scale_q8a_row(bytes, xq) };
        }
    }
    // Portable fallback: dequantize custom blocks and dot.
    let mut total = 0.0f32;
    for (b, xb) in xq.iter().enumerate() {
        let base = b * 288;
        for g in 0..8 {
            let d = f32::from_le_bytes(bytes[base + g * 4..base + g * 4 + 4].try_into().unwrap());
            let q = &bytes[base + 32 + g * 32..base + 32 + (g + 1) * 32];
            let mut dot = 0i32;
            for i in 0..32 {
                dot += (q[i] as i8 as i32) * (xb.qs[g * 32 + i] as i32);
            }
            total += d * xb.d[g] * dot as f32;
        }
    }
    total
}





/// True when the CPU supports SMMLA int8 matrix multiply (Neon + I8MM).
pub fn i8mm_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use std::sync::OnceLock;
        static SUP: OnceLock<bool> = OnceLock::new();
        *SUP.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod")
                && std::arch::is_aarch64_feature_detected!("i8mm")
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

pub fn dot_q4_k_q8a_2rows_batch(
    row0: &[u8],
    row1: &[u8],
    xqs: &[&[Q8A]],
    nt: usize,
) -> [[f32; 4]; 2] {
    if !matches!(nt, 2 | 4) || xqs.len() < nt {
        return [[f32::NAN; 4]; 2];
    }
    let row_bytes = xqs[0].len().saturating_mul(GgmlType::Q4_K.block_bytes());
    if xqs[..nt].iter().any(|xq| xq.len() != xqs[0].len())
        || row0.len() < row_bytes
        || row1.len() < row_bytes
    {
        return [[f32::NAN; 4]; 2];
    }
    #[cfg(target_arch = "aarch64")]
    {
        if i8mm_supported() && (nt == 2 || nt == 4) {
            return unsafe { neon::dot_q4_k_q8a_2rows_batch(row0, row1, xqs, nt) };
        }
    }
    let mut out = [[0.0f32; 4]; 2];
    for (t, xq) in xqs.iter().enumerate().take(nt) {
        out[0][t] = dot_row_q8a(GgmlType::Q4_K, row0, xq);
        out[1][t] = dot_row_q8a(GgmlType::Q4_K, row1, xq);
    }
    out
}

/// Two-row custom Q4_0 HC batch dot; result [row][token].
pub fn dot_q4_0_f32scale_q8a_2rows_batch(
    row0: &[u8], row1: &[u8], xqs: &[&[Q8A]], nt: usize,
) -> [[f32; 4]; 2] {
    // Scalar reference until a Q4_0 SMMLA implementation passes parity.
    if !matches!(nt, 2 | 4) || xqs.len() < nt {
        return [[f32::NAN; 4]; 2];
    }
    let row_bytes = xqs[0].len().saturating_mul(160);
    if xqs[..nt].iter().any(|xq| xq.len() != xqs[0].len())
        || row0.len() < row_bytes
        || row1.len() < row_bytes
    {
        return [[f32::NAN; 4]; 2];
    }
    let mut out = [[0.0f32; 4]; 2];
    for (t, xq) in xqs.iter().take(nt).enumerate() {
        out[0][t] = dot_q4_0_f32scale_q8a_row(row0, xq);
        out[1][t] = dot_q4_0_f32scale_q8a_row(row1, xq);
    }
    out
}

/// True when the CPU supports native BF16 dot-product accumulation.
pub fn bf16_dot_supported() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use std::sync::OnceLock;
        static SUP: OnceLock<bool> = OnceLock::new();
        *SUP.get_or_init(|| {
            std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("bf16")
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Round activations to BF16 (round-to-nearest-even) once per matvec so every
/// row can use the single-instruction `bfdot` kernel.
pub fn prepare_bf16(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|&v| {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff).wrapping_add(lsb);
            (rounded >> 16) as u16
        })
        .collect()
}

/// BF16 row dot against pre-rounded BF16 activations (`bfdot` on FEAT_BF16).
pub fn dot_bf16_prepared(bytes: &[u8], xb: &[u16]) -> f32 {
    if xb.len().checked_mul(2).map(|n| bytes.len() < n).unwrap_or(true) {
        return f32::NAN;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if bf16_dot_supported() {
            return unsafe { neon::dot_bf16_bfdot_row(bytes, xb) };
        }
    }
    let x: Vec<f32> = xb.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
    dot_row(GgmlType::BF16, bytes, &x).unwrap_or(0.0)
}

/// Convert a BF16 tensor (rows × cols, cols % 32 == 0) into Q8_0 blocks:
/// one f16 scale + 32 int8 values per 32 weights. Used for the hyper-connection
/// projections, whose BF16 weight traffic dominated the dense path.
pub fn bf16_tensor_to_q8_0(bytes: &[u8], n: usize) -> Vec<u8> {
    let nb = n / 32;
    let mut out = vec![0u8; nb * 34];
    for blk in 0..nb {
        let src = &bytes[blk * 64..(blk + 1) * 64];
        let mut vals = [0.0f32; 32];
        let mut amax = 0.0f32;
        for i in 0..32 {
            let bits = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]) as u32;
            let v = f32::from_bits(bits << 16);
            vals[i] = v;
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0f32;
        let dst = &mut out[blk * 34..(blk + 1) * 34];
        let dh = if d == 0.0 { 0u16 } else { f32_to_f16(d) };
        dst[0..2].copy_from_slice(&dh.to_le_bytes());
        if d != 0.0 {
            let inv = 1.0f32 / d;
            for i in 0..32 {
                let q = (vals[i] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[2 + i] = q as u8;
            }
        }
    }
    out
}

/// Repack BF16 rows into Q8_0 blocks covering the first `blocks_per_row * 256`
/// columns of each row (row-major block order). Used for the 260-column HC
/// down projections where the sanity tail is handled by the caller.
pub fn bf16_rows_to_q8_0(bytes: &[u8], cols: usize, rows: usize, blocks_per_row: usize) -> Vec<u8> {
    // Layout per 256-column chunk: 8 f32 per-32 scales (32 B) followed by
    // 256 signed int8 weights. Total 288 B. Chosen for fast SIMD row dots on
    // hyper-connection projections (single hsum per 256 columns).
    let mut out = vec![0u8; rows * blocks_per_row * 288];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let mut vals = [0.0f32; 256];
            for i in 0..256 {
                let idx = r * cols + b * 256 + i;
                let bits = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]) as u32;
                vals[i] = f32::from_bits(bits << 16);
            }
            let base = (r * blocks_per_row + b) * 288;
            let (scales, qs) = out[base..base + 288].split_at_mut(32);
            for g in 0..8usize {
                let mut gmax = 0.0f32;
                for i in 0..32 {
                    gmax = gmax.max(vals[g * 32 + i].abs());
                }
                let gd = gmax / 127.0f32;
                scales[g * 4..(g + 1) * 4].copy_from_slice(&gd.to_le_bytes());
                if gd != 0.0 {
                    let inv = 1.0f32 / gd;
                    for i in 0..32 {
                        let q = (vals[g * 32 + i] * inv).round().clamp(-127.0, 127.0) as i8;
                        qs[g * 32 + i] = q as u8;
                    }
                }
            }
        }
    }
    out
}

/// Convert BF16 rows into the custom HC Q4_0 layout: per 256-column chunk,
/// 128 packed 4-bit bytes (stored as q+8, low nibble = first 16 values) then
/// 8 f32 per-32 scales. Total 160 B per chunk.
pub fn bf16_rows_to_q4_0_custom(bytes: &[u8], cols: usize, rows: usize, blocks_per_row: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks_per_row * 160];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let mut vals = [0.0f32; 256];
            for i in 0..256 {
                let idx = r * cols + b * 256 + i;
                let bits = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]) as u32;
                vals[i] = f32::from_bits(bits << 16);
            }
            let base = (r * blocks_per_row + b) * 160;
            let (qs, scales) = out[base..base + 160].split_at_mut(128);
            for g in 0..8usize {
                let mut gmax = 0.0f32;
                for i in 0..32 {
                    gmax = gmax.max(vals[g * 32 + i].abs());
                }
                let gd = gmax / 7.0f32;
                scales[g * 4..(g + 1) * 4].copy_from_slice(&gd.to_le_bytes());
                for i in 0..16 {
                    let q_lo = if gd != 0.0 {
                        (vals[g * 32 + i] / gd).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0
                    };
                    let q_hi = if gd != 0.0 {
                        (vals[g * 32 + 16 + i] / gd).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0
                    };
                    let n_lo = ((q_lo + 8) as u8) & 0x0f;
                    let n_hi = ((q_hi + 8) as u8) & 0x0f;
                    qs[g * 16 + i] = n_lo | (n_hi << 4);
                }
            }
        }
    }
    out
}

/// IEEE f16 encoding (round-to-nearest-even) for normal-range scales.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let mut e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = 14 - e;
        let half = 1u32 << (shift - 1);
        let round = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | round as u16;
    }
    let mut m = frac;
    let half = 0x1000u32;
    let round = m + half - 1 + ((m >> 13) & 1);
    if round >= 0x80_0000 {
        m = 0;
        e += 1;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
    } else {
        m = round & 0x7f_ffff;
    }
    sign | ((e as u16) << 10) | ((m >> 13) as u16)
}

/// Dot a Q4_K/Q6_K row against pre-quantized Q8A activations.
pub fn dot_row_q8a(ty: GgmlType, bytes: &[u8], xq: &[Q8A]) -> f32 {
    let Some(n) = xq.len().checked_mul(256) else {
        return f32::NAN;
    };
    if ty
        .row_bytes(n)
        .map(|needed| bytes.len() < needed)
        .unwrap_or(true)
    {
        return f32::NAN;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if q8k_supported() {
            let native = unsafe {
                match ty {
                    GgmlType::Q4_K => Some(neon::dot_q4_k_q8a_row(bytes, xq)),
                    GgmlType::Q6_K => Some(neon::dot_q6_k_q8a_row(bytes, xq)),
                    GgmlType::Q8_0 => Some(neon::dot_q8_0_q8a_row(bytes, xq)),
                    GgmlType::IQ2_XXS => Some(neon::dot_iq2_xxs_q8a_row(bytes, xq)),
                    GgmlType::Q2_K => Some(neon::dot_q2_k_q8a_row(bytes, xq)),
                    _ => None,
                }
            };
            if let Some(v) = native {
                return v;
            }
        }
    }
    // Portable fallback: dequantize Q8A back to f32 and use the ordinary
    // scalar/NEON row dot. Never return a valid-looking zero for unsupported
    // CPUs or tensor types.
    let mut x = vec![0.0f32; xq.len() * 256];
    for (b, xb) in xq.iter().enumerate() {
        for g in 0..8 {
            let base = b * 256 + g * 32;
            for i in 0..32 {
                x[base + i] = xb.qs[g * 32 + i] as f32 * xb.d[g];
            }
        }
    }
    dot_row(ty, bytes, &x).unwrap_or(f32::NAN)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{f16_to_f32, get_scale_min_k4, Q8A};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn hsum(v: float32x4_t) -> f32 {
        vaddvq_f32(v)
    }

    /// Dot of 16 values given as u8 lane nibbles (0..15) with 16 f32 inputs.
    #[inline(always)]
    unsafe fn dot_nibble_16(nib: uint8x16_t, xp: *const f32) -> float32x4_t {
        let lo16 = vmovl_u8(vget_low_u8(nib));
        let hi16 = vmovl_u8(vget_high_u8(nib));
        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
        let f1 = vcvtq_f32_u32(vmovl_high_u16(lo16));
        let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
        let f3 = vcvtq_f32_u32(vmovl_high_u16(hi16));
        let x0 = vld1q_f32(xp);
        let x1 = vld1q_f32(xp.add(4));
        let x2 = vld1q_f32(xp.add(8));
        let x3 = vld1q_f32(xp.add(12));
        let a0 = vmulq_f32(f0, x0);
        let a1 = vmulq_f32(f1, x1);
        let a2 = vmulq_f32(f2, x2);
        let a3 = vmulq_f32(f3, x3);
        vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))
    }

    #[inline(always)]
    unsafe fn dot_and_sum_32(q: *const u8, xp: *const f32, high: bool) -> (f32, f32) {
        let mut dotv = vdupq_n_f32(0.0);
        let mut sumv = vdupq_n_f32(0.0);
        let mask = vdupq_n_u8(0x0f);
        for h in 0..2 {
            let raw = vld1q_u8(q.add(h * 16));
            let nib = if high {
                vshrq_n_u8::<4>(raw)
            } else {
                vandq_u8(raw, mask)
            };
            let x = xp.add(h * 16);
            dotv = vaddq_f32(dotv, dot_nibble_16(nib, x));
            for k in 0..4 {
                sumv = vaddq_f32(sumv, vld1q_f32(x.add(k * 4)));
            }
        }
        (hsum(dotv), hsum(sumv))
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q4_k_row(bytes: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 144);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
            let scales = std::slice::from_raw_parts(blk.add(4), 12);
            let qs = blk.add(16);
            let xb = x.as_ptr().add(b * 256);
            let mut is = 0usize;
            for j in (0..256).step_by(64) {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let qp = qs.add(j / 2);
                let (d1, s1) = dot_and_sum_32(qp, xb.add(j), false);
                let (d2, s2) = dot_and_sum_32(qp, xb.add(j + 32), true);
                total += d * sc1 as f32 * d1 - dmin * m1 as f32 * s1;
                total += d * sc2 as f32 * d2 - dmin * m2 as f32 * s2;
                is += 2;
            }
        }
        total
    }

    /// Convert 16 unsigned 0..63 values to signed (-32..31) floats and dot
    /// with 16 f32 inputs in four f32x4 lanes.
    #[inline(always)]
    unsafe fn dot_q6_16(vals: uint8x16_t, xp: *const f32) -> float32x4_t {
        let signed_bytes = vreinterpretq_s8_u8(vsubq_u8(vals, vdupq_n_u8(32)));
        let lo16 = vmovl_s8(vget_low_s8(signed_bytes));
        let hi16 = vmovl_s8(vget_high_s8(signed_bytes));
        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        let f1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        let f3 = vcvtq_f32_s32(vmovl_high_s16(hi16));
        let a0 = vmulq_f32(f0, vld1q_f32(xp));
        let a1 = vmulq_f32(f1, vld1q_f32(xp.add(4)));
        let a2 = vmulq_f32(f2, vld1q_f32(xp.add(8)));
        let a3 = vmulq_f32(f3, vld1q_f32(xp.add(12)));
        vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q6_k_row(bytes: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 210);
            let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
            let ql = blk;
            let qh = blk.add(128);
            let sc = blk.add(192);
            let xb = x.as_ptr().add(b * 256);
            let m0f = vdupq_n_u8(0x0f);
            let m3 = vdupq_n_u8(0x03);
            for half in 0..2 {
                let qlb = ql.add(half * 64);
                let qhb = qh.add(half * 32);
                let scb = sc.add(half * 8);
                let xbase = xb.add(half * 128);
                for chunk in 0..2 {
                    let l = chunk * 16;
                    let qa = vld1q_u8(qlb.add(l));
                    let qb = vld1q_u8(qlb.add(l + 32));
                    let h = vld1q_u8(qhb.add(l));
                    let q1 = vorrq_u8(vandq_u8(qa, m0f), vshlq_n_u8::<4>(vandq_u8(h, m3)));
                    let q2 = vorrq_u8(
                        vandq_u8(qb, m0f),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(h), m3)),
                    );
                    let q3 = vorrq_u8(
                        vshrq_n_u8::<4>(qa),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(h), m3)),
                    );
                    let q4 = vorrq_u8(
                        vshrq_n_u8::<4>(qb),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(h), m3)),
                    );
                    let is = chunk; // l/16
                    let s = |k: usize| *scb.add(is + k) as i8 as f32;
                    let d1 = hsum(dot_q6_16(q1, xbase.add(l)));
                    let d2 = hsum(dot_q6_16(q2, xbase.add(l + 32)));
                    let d3 = hsum(dot_q6_16(q3, xbase.add(l + 64)));
                    let d4 = hsum(dot_q6_16(q4, xbase.add(l + 96)));
                    total += d * (s(0) * d1 + s(2) * d2 + s(4) * d3 + s(6) * d4);
                }
            }
        }
        total
    }


    #[inline(always)]
    unsafe fn dot_64_i8_pair(q: *const u8, xlo: *const i8, xhi: *const i8) -> (i32, i32) {
        let mask = vdupq_n_u8(0x0f);
        let mut lo = vdupq_n_s32(0);
        let mut hi = vdupq_n_s32(0);
        for h in 0..2 {
            let raw = vld1q_u8(q.add(h * 16));
            lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(raw, mask)), vld1q_s8(xlo.add(h * 16)));
            hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), vld1q_s8(xhi.add(h * 16)));
        }
        (vaddvq_s32(lo), vaddvq_s32(hi))
    }

    /// Fused Q4_K × Q8A (per-32 int8 groups) row dot using vdotq_s32.
    /// Villain-free vector accumulation: keep partial int32 lanes in NEON
    /// f32 vectors and only reduce horizontally once per row.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q4_k_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let nb = xq.len();
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 144);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
            let scales = std::slice::from_raw_parts(blk.add(4), 12);
            let qs = blk.add(16);
            let xb = &xq[b];
            let xp = xb.qs.as_ptr();
            let mut acc = 0.0f32;
            for g in 0..4usize {
                let (sc1, m1) = get_scale_min_k4(g * 2, scales);
                let (sc2, m2) = get_scale_min_k4(g * 2 + 1, scales);
                let qp = qs.add(g * 32);
                let (dot1, dot2) =
                    dot_64_i8_pair(qp, xp.add(g * 64), xp.add(g * 64 + 32));
                let x1 = xb.d[g * 2];
                let x2 = xb.d[g * 2 + 1];
                acc +=
                    (d * sc1 as f32 * dot1 as f32 - dmin * m1 as f32 * xb.bsums[g * 2] as f32) * x1;
                acc += (d * sc2 as f32 * dot2 as f32
                    - dmin * m2 as f32 * xb.bsums[g * 2 + 1] as f32)
                    * x2;
            }
            total += acc;
        }
        total
    }

    /// Fused Q6_K × Q8A (per-32 int8 groups) row dot using vdotq_s32 with
    /// deferred horizontal reductions.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q6_k_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let nb = xq.len();
        let mut total = 0.0f32;
        let m0f = vdupq_n_u8(0x0f);
        let m3 = vdupq_n_u8(0x03);
        let sub32 = vdupq_n_u8(32);
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 210);
            let y = &xq[b];
            let d = f16_to_f32(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
            let ql = blk;
            let qh = blk.add(128);
            let sc = blk.add(192);
            let xp = y.qs.as_ptr();
            let mut acc = 0.0f32;
            for half in 0..2usize {
                let qlb = ql.add(half * 64);
                let qhb = qh.add(half * 32);
                let scb = sc.add(half * 8);
                let xbase = half * 128;
                for chunk in 0..2usize {
                    let l = chunk * 16;
                    let qa = vld1q_u8(qlb.add(l));
                    let qb = vld1q_u8(qlb.add(l + 32));
                    let h = vld1q_u8(qhb.add(l));
                    let q1 = vreinterpretq_s8_u8(vsubq_u8(
                        vorrq_u8(vandq_u8(qa, m0f), vshlq_n_u8::<4>(vandq_u8(h, m3))),
                        sub32,
                    ));
                    let q2 = vreinterpretq_s8_u8(vsubq_u8(
                        vorrq_u8(
                            vandq_u8(qb, m0f),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(h), m3)),
                        ),
                        sub32,
                    ));
                    let q3 = vreinterpretq_s8_u8(vsubq_u8(
                        vorrq_u8(
                            vshrq_n_u8::<4>(qa),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(h), m3)),
                        ),
                        sub32,
                    ));
                    let q4 = vreinterpretq_s8_u8(vsubq_u8(
                        vorrq_u8(
                            vshrq_n_u8::<4>(qb),
                            vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<6>(h), m3)),
                        ),
                        sub32,
                    ));
                    let p1 = xbase + l;
                    let p2 = p1 + 32;
                    let p3 = p1 + 64;
                    let p4 = p1 + 96;
                    let d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xp.add(p1)))) as f32;
                    let d2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(xp.add(p2)))) as f32;
                    let d3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(xp.add(p3)))) as f32;
                    let d4 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(xp.add(p4)))) as f32;
                    let s = |k: usize| *scb.add(k) as i8 as f32;
                    let dx = |p: usize| y.d[p / 32];
                    acc += s(chunk) * d1 * dx(p1)
                        + s(chunk + 2) * d2 * dx(p2)
                        + s(chunk + 4) * d3 * dx(p3)
                        + s(chunk + 6) * d4 * dx(p4);
                }
            }
            total += d * acc;
        }
        total
    }
    /// Fused IQ2_XXS × Q8A (per-32 int8 groups) row dot using the ARM-style
    /// 2-group unrolled grid × sign byte kernel and vdotq_s32.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_iq2_xxs_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        use crate::quant_tables::{IQ2XXS_GRID, KEVEN_SIGNS_Q2XS};
        let nb = xq.len();
        let grids = IQ2XXS_GRID.as_ptr() as *const u8;
        let signs = KEVEN_SIGNS_Q2XS.as_ptr() as *const u8;
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 66);
            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
            let qs = blk.add(2);
            let xb = &xq[b];
            let xp = xb.qs.as_ptr();
            let mut acc = vdupq_n_f32(0.0);
            for pair in 0..4usize {
                let base = pair * 16;
                let aux: [u32; 4] = core::ptr::read_unaligned(qs.add(base) as *const [u32; 4]);
                let a0 = aux[0].to_le_bytes();
                let a2 = aux[2].to_le_bytes();
                let ldg = |idx: u8| vld1_s8(grids.add(idx as usize * 8) as *const i8);
                let lds = |idx: usize| vld1_s8(signs.add(idx * 8) as *const i8);
                let q8g0 = xp.add(pair * 64);
                let s0 = aux[1];
                let gv0 = vcombine_s8(ldg(a0[0]), ldg(a0[1]));
                let gv1 = vcombine_s8(ldg(a0[2]), ldg(a0[3]));
                let sv0 = vcombine_s8(lds(((s0 >> 0) & 127) as usize), lds(((s0 >> 7) & 127) as usize));
                let sv1 = vcombine_s8(lds(((s0 >> 14) & 127) as usize), lds(((s0 >> 21) & 127) as usize));
                let mut p0 = vdotq_s32(vdupq_n_s32(0), vmulq_s8(gv0, sv0), vld1q_s8(q8g0));
                p0 = vdotq_s32(p0, vmulq_s8(gv1, sv1), vld1q_s8(q8g0.add(16)));
                let w0 = (0.5 + ((s0 >> 28) as f32)) * xb.d[pair * 2];
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p0), vdupq_n_f32(w0));
                let s1 = aux[3];
                let gv2 = vcombine_s8(ldg(a2[0]), ldg(a2[1]));
                let gv3 = vcombine_s8(ldg(a2[2]), ldg(a2[3]));
                let sv2 = vcombine_s8(lds(((s1 >> 0) & 127) as usize), lds(((s1 >> 7) & 127) as usize));
                let sv3 = vcombine_s8(lds(((s1 >> 14) & 127) as usize), lds(((s1 >> 21) & 127) as usize));
                let q8g1 = q8g0.add(32);
                let mut p1 = vdotq_s32(vdupq_n_s32(0), vmulq_s8(gv2, sv2), vld1q_s8(q8g1));
                p1 = vdotq_s32(p1, vmulq_s8(gv3, sv3), vld1q_s8(q8g1.add(16)));
                let w1 = (0.5 + ((s1 >> 28) as f32)) * xb.d[pair * 2 + 1];
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p1), vdupq_n_f32(w1));
            }
            total += d * 0.25 * hsum(acc);
        }
        total
    }

    /// Fused Q2_K × Q8A (per-32 int8 groups) row dot using vdotq_s32.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q2_k_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let nb = xq.len();
        let mut total = 0.0f32;
        let mask3 = vdupq_n_u8(3);
        for b in 0..nb {
            let blk = bytes.as_ptr().add(b * 84);
            let scales = blk;
            let qs = blk.add(16);
            let d = f16_to_f32(u16::from_le_bytes([*blk.add(80), *blk.add(81)]));
            let dmin = f16_to_f32(u16::from_le_bytes([*blk.add(82), *blk.add(83)]));
            let xb = &xq[b];
            let xp = xb.qs.as_ptr();
            let mut acc = vdupq_n_f32(0.0);
            let mut corr = 0.0f32;
            for g in 0..8 {
                let half = g / 4;
                let shift = 2 * (g % 4);
                let qoff = half * 32;
                let sc0 = *scales.add(2 * g);
                let sc1 = *scales.add(2 * g + 1);
                let dl0 = d * (sc0 & 0x0f) as f32;
                let ml0 = dmin * (sc0 >> 4) as f32;
                let dl1 = d * (sc1 & 0x0f) as f32;
                let ml1 = dmin * (sc1 >> 4) as f32;
                let raw0 = vld1q_u8(qs.add(qoff));
                let raw1 = vld1q_u8(qs.add(qoff + 16));
                let q0v = match shift {
                    0 => vandq_u8(raw0, mask3),
                    2 => vandq_u8(vshrq_n_u8::<2>(raw0), mask3),
                    4 => vandq_u8(vshrq_n_u8::<4>(raw0), mask3),
                    _ => vandq_u8(vshrq_n_u8::<6>(raw0), mask3),
                };
                let q1v = match shift {
                    0 => vandq_u8(raw1, mask3),
                    2 => vandq_u8(vshrq_n_u8::<2>(raw1), mask3),
                    4 => vandq_u8(vshrq_n_u8::<4>(raw1), mask3),
                    _ => vandq_u8(vshrq_n_u8::<6>(raw1), mask3),
                };
                let q0s = vreinterpretq_s8_u8(q0v);
                let q1s = vreinterpretq_s8_u8(q1v);
                let p0 = vdotq_s32(vdupq_n_s32(0), q0s, vld1q_s8(xp.add(g * 32)));
                let p1 = vdotq_s32(vdupq_n_s32(0), q1s, vld1q_s8(xp.add(g * 32 + 16)));
                let xd = xb.d[g];
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p0), vdupq_n_f32(dl0 * xd));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p1), vdupq_n_f32(dl1 * xd));
                let sum0 = xb.hsums16[g * 2] as f32;
                let sum1 = xb.hsums16[g * 2 + 1] as f32;
                corr -= (ml0 * sum0 + ml1 * sum1) * xd;
            }
            total += hsum(acc) + corr;
        }
        total as f32
    }

    /// BF16 row dot with f32 activations via NEON widening.
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_bf16_row(bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let bp = bytes.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let b = vld1q_u16(bp.add(i));
            let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(b))));
            let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(b)));
            acc0 = vfmaq_f32(acc0, lo, vld1q_f32(xp.add(i)));
            acc1 = vfmaq_f32(acc1, hi, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mut total = hsum(vaddq_f32(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32;
            total += f32::from_bits(bits << 16) * x[i];
            i += 1;
        }
        total
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q8_0_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let bp = bytes.as_ptr();
        let mut total = 0.0f32;
        for (b, xb) in xq.iter().enumerate() {
            let xp = xb.qs.as_ptr();
            let base = bp.add(b * 272);
            for g in 0..8usize {
                let blk = base.add(g * 34);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qp = blk.add(2) as *const i8;
                let q0 = vld1q_s8(qp);
                let q1 = vld1q_s8(qp.add(16));
                let x0 = vld1q_s8(xp.add(g * 32));
                let x1 = vld1q_s8(xp.add(g * 32 + 16));
                let mut p = vdotq_s32(vdupq_n_s32(0), q0, x0);
                p = vdotq_s32(p, q1, x1);
                total += d * xb.d[g] * vaddvq_s32(p) as f32;
            }
        }
        total
    }

    /// Custom HC layout (8 f32 scales + 256 int8 per 256-col chunk).
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q8_0_f32scale_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let bp = bytes.as_ptr();
        let mut total = 0.0f32;
        for (b, xb) in xq.iter().enumerate() {
            let base = bp.add(b * 288);
            let qp = base.add(32) as *const i8;
            let xp = xb.qs.as_ptr();
            let mut acc = vdupq_n_f32(0.0);
            for g in 0..8usize {
                let mut p = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qp.add(g * 32)), vld1q_s8(xp.add(g * 32)));
                p = vdotq_s32(p, vld1q_s8(qp.add(g * 32 + 16)), vld1q_s8(xp.add(g * 32 + 16)));
                let s = vdupq_n_f32(super::rd_f32(bytes, b * 288 + g * 4) * xb.d[g]);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(p), s);
            }
            total += hsum(acc);
        }
        total
    }





    /// Custom HC Q4_0 (160 B / 256 cols) × Q8A row dot.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q4_0_f32scale_q8a_row(bytes: &[u8], xq: &[Q8A]) -> f32 {
        let bp = bytes.as_ptr();
        let mask = vdupq_n_u8(0x0f);
        let mut total = 0.0f32;
        for (b, xb) in xq.iter().enumerate() {
            let base = bp.add(b * 160);
            let qs = base;
            let xp = xb.qs.as_ptr();
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut corr = 0.0f32;
            let mut g = 0usize;
            while g < 8 {
                let g1 = g + 1;
                let raw0 = vld1q_u8(qs.add(g * 16));
                let raw1 = vld1q_u8(qs.add(g1 * 16));
                let p0 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw0, mask)), vld1q_s8(xp.add(g * 32))),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0)),
                    vld1q_s8(xp.add(g * 32 + 16)),
                );
                let p1 = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw1, mask)), vld1q_s8(xp.add(g1 * 32))),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1)),
                    vld1q_s8(xp.add(g1 * 32 + 16)),
                );
                let s0 = super::rd_f32(bytes, b * 160 + 128 + g * 4) * xb.d[g];
                let s1 = super::rd_f32(bytes, b * 160 + 128 + g1 * 4) * xb.d[g1];
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(p0), vdupq_n_f32(s0));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(p1), vdupq_n_f32(s1));
                corr += (8 * xb.bsums[g] as i32) as f32 * s0;
                corr += (8 * xb.bsums[g1] as i32) as f32 * s1;
                g += 2;
            }
            total += hsum(vaddq_f32(acc0, acc1)) - corr;
        }
        total
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q4_0_f32scale_q8a_4rows(
        bytes: &[u8],
        stride: usize,
        xq: &[Q8A],
    ) -> [f32; 4] {
        let b0 = bytes.as_ptr();
        let bases = [b0, b0.add(stride), b0.add(stride * 2), b0.add(stride * 3)];
        let mask = vdupq_n_u8(0x0f);
        let mut totals = [0.0f32; 4];
        let mut accv = [vdupq_n_f32(0.0); 4];
        let mut corr = [0.0f32; 4];
        for (b, xb) in xq.iter().enumerate() {
            let xp = xb.qs.as_ptr();
            let off = b * 160;
            for g in 0..8usize {
                let x0 = vld1q_s8(xp.add(g * 32));
                let x1 = vld1q_s8(xp.add(g * 32 + 16));
                let xd = xb.d[g];
                let bs = (8 * xb.bsums[g] as i32) as f32;
                for r in 0..4usize {
                    let base = bases[r].add(off);
                    let raw = vld1q_u8(base.add(g * 16));
                    let lo = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                    let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                    let mut p = vdotq_s32(vdupq_n_s32(0), lo, x0);
                    p = vdotq_s32(p, hi, x1);
                    let s = super::rd_f32(bytes, r * stride + off + 128 + g * 4) * xd;
                    accv[r] = vfmaq_f32(accv[r], vcvtq_f32_s32(p), vdupq_n_f32(s));
                    corr[r] += bs * s;
                }
            }
        }
        for r in 0..4usize {
            totals[r] = hsum(accv[r]) - corr[r];
        }
        totals
    }

    #[inline(always)]
    unsafe fn smmla_i8(acc: int32x4_t, a: uint8x16_t, b: uint8x16_t) -> int32x4_t {
        let mut acc = acc;
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
        acc
    }

    #[inline(always)]
    unsafe fn lanes4(a: f32, b: f32, c: f32, d: f32) -> float32x4_t {
        let arr = [a, b, c, d];
        vld1q_f32(arr.as_ptr())
    }

    #[inline(always)]
    unsafe fn load_u8_pair(p0: *const u8, p1: *const u8) -> uint8x16_t {
        vcombine_u8(vld1_u8(p0), vld1_u8(p1))
    }

    #[inline(always)]
    unsafe fn load_x_pair(p0: *const i8, p1: *const i8) -> uint8x16_t {
        vreinterpretq_u8_s8(vcombine_s8(vld1_s8(p0), vld1_s8(p1)))
    }

    /// Two weight rows × 2 or 4 token activations (Q8A) for Q4_K via SMMLA.
    /// `xqs` must have length 2 or 4; returns `[row_in_pair][token]`.
    #[target_feature(enable = "neon,dotprod,i8mm")]
    pub unsafe fn dot_q4_k_q8a_2rows_batch(
        row0: &[u8],
        row1: &[u8],
        xqs: &[&[Q8A]],
        nt: usize,
    ) -> [[f32; 4]; 2] {
        let np = nt / 2;
        let nb = xqs[0].len();
        let mut out = [[0.0f32; 4]; 2];
        let mask = vdupq_n_u8(0x0f);
        let mut total_v = [vdupq_n_f32(0.0); 2];
        for b in 0..nb {
            let b0 = row0.as_ptr().add(b * 144);
            let b1 = row1.as_ptr().add(b * 144);
            let d0 = f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)]));
            let dmin0 = f16_to_f32(u16::from_le_bytes([*b0.add(2), *b0.add(3)]));
            let d1 = f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)]));
            let dmin1 = f16_to_f32(u16::from_le_bytes([*b1.add(2), *b1.add(3)]));
            let sc0 = std::slice::from_raw_parts(b0.add(4), 12);
            let sc1 = std::slice::from_raw_parts(b1.add(4), 12);
            let qs0 = b0.add(16);
            let qs1 = b1.add(16);
            let mut acc_v = [vdupq_n_f32(0.0); 2];
            let dvec = lanes4(d0, d0, d1, d1);
            let dminvec = lanes4(dmin0, dmin0, dmin1, dmin1);
            for g in 0..4usize {
                let (s10, m10) = get_scale_min_k4(g * 2, sc0);
                let (s11, m11) = get_scale_min_k4(g * 2, sc1);
                let (s20, m20) = get_scale_min_k4(g * 2 + 1, sc0);
                let (s21, m21) = get_scale_min_k4(g * 2 + 1, sc1);
                let mut p_lo = [vdupq_n_s32(0); 2];
                let mut p_hi = [vdupq_n_s32(0); 2];
                let qg0 = qs0.add(g * 32);
                let qg1 = qs1.add(g * 32);
                for c in 0..4usize {
                    let comb = load_u8_pair(qg0.add(c * 8), qg1.add(c * 8));
                    let alo = vandq_u8(comb, mask);
                    let ahi = vshrq_n_u8::<4>(comb);
                    for p in 0..np {
                        let t0 = 2 * p;
                        let t1 = 2 * p + 1;
                        let off_lo = g * 64 + c * 8;
                        let x0 = xqs[t0][b].qs.as_ptr();
                        let x1 = xqs[t1][b].qs.as_ptr();
                        let blo = load_x_pair(x0.add(off_lo), x1.add(off_lo));
                        let bhi = load_x_pair(x0.add(off_lo + 32), x1.add(off_lo + 32));
                        p_lo[p] = smmla_i8(p_lo[p], alo, blo);
                        p_hi[p] = smmla_i8(p_hi[p], ahi, bhi);
                    }
                }
                let sc1v = lanes4(s10 as f32, s10 as f32, s11 as f32, s11 as f32);
                let m1v = lanes4(m10 as f32, m10 as f32, m11 as f32, m11 as f32);
                let sc2v = lanes4(s20 as f32, s20 as f32, s21 as f32, s21 as f32);
                let m2v = lanes4(m20 as f32, m20 as f32, m21 as f32, m21 as f32);
                let dsc1 = vmulq_f32(dvec, sc1v);
                let dm1 = vmulq_f32(dminvec, m1v);
                let dsc2 = vmulq_f32(dvec, sc2v);
                let dm2 = vmulq_f32(dminvec, m2v);
                for p in 0..np {
                    let t0 = 2 * p;
                    let t1 = 2 * p + 1;
                    let xd_lo_0 = xqs[t0][b].d[g * 2];
                    let xd_lo_1 = xqs[t1][b].d[g * 2];
                    let xd_hi_0 = xqs[t0][b].d[g * 2 + 1];
                    let xd_hi_1 = xqs[t1][b].d[g * 2 + 1];
                    let bs_lo = lanes4(
                        xqs[t0][b].bsums[g * 2] as f32,
                        xqs[t1][b].bsums[g * 2] as f32,
                        xqs[t0][b].bsums[g * 2] as f32,
                        xqs[t1][b].bsums[g * 2] as f32,
                    );
                    let bs_hi = lanes4(
                        xqs[t0][b].bsums[g * 2 + 1] as f32,
                        xqs[t1][b].bsums[g * 2 + 1] as f32,
                        xqs[t0][b].bsums[g * 2 + 1] as f32,
                        xqs[t1][b].bsums[g * 2 + 1] as f32,
                    );
                    let xlo = lanes4(xd_lo_0, xd_lo_1, xd_lo_0, xd_lo_1);
                    let xhi = lanes4(xd_hi_0, xd_hi_1, xd_hi_0, xd_hi_1);
                    let dot_lo = vcvtq_f32_s32(p_lo[p]);
                    let dot_hi = vcvtq_f32_s32(p_hi[p]);
                    let t1v = vmulq_f32(vsubq_f32(vmulq_f32(dsc1, dot_lo), vmulq_f32(dm1, bs_lo)), xlo);
                    let t2v = vmulq_f32(vsubq_f32(vmulq_f32(dsc2, dot_hi), vmulq_f32(dm2, bs_hi)), xhi);
                    acc_v[p] = vaddq_f32(acc_v[p], t1v);
                    acc_v[p] = vaddq_f32(acc_v[p], t2v);
                }
            }
            for p in 0..np {
                total_v[p] = vaddq_f32(total_v[p], acc_v[p]);
            }
        }
        for p in 0..np {
            let arr: [f32; 4] = core::mem::transmute(total_v[p]);
            out[0][2 * p] = arr[0];
            out[0][2 * p + 1] = arr[1];
            out[1][2 * p] = arr[2];
            out[1][2 * p + 1] = arr[3];
        }
        out
    }

    #[inline]
    unsafe fn bfdot_u16x8(a: uint16x8_t, b: uint16x8_t, acc: float32x4_t) -> float32x4_t {
        let mut acc = acc;
        core::arch::asm!(
            "bfdot {acc:v}.4s, {a:v}.8h, {b:v}.8h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
        acc
    }

    #[target_feature(enable = "neon,bf16")]
    pub unsafe fn dot_bf16_bfdot_row(bytes: &[u8], xb: &[u16]) -> f32 {
        let n = xb.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let acc3 = vdupq_n_f32(0.0);
        let bp = bytes.as_ptr() as *const u16;
        let xp = xb.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = bfdot_u16x8(vld1q_u16(bp.add(i)), vld1q_u16(xp.add(i)), acc0);
            acc1 = bfdot_u16x8(vld1q_u16(bp.add(i + 8)), vld1q_u16(xp.add(i + 8)), acc1);
            i += 16;
        }
        while i + 8 <= n {
            acc2 = bfdot_u16x8(vld1q_u16(bp.add(i)), vld1q_u16(xp.add(i)), acc2);
            i += 8;
        }
        let acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        let mut total = hsum(acc);
        while i < n {
            let w = super::rd_bf16(bytes, i * 2);
            let x = f32::from_bits((xb[i] as u32) << 16);
            total += w * x;
            i += 1;
        }
        total
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32_row_neon(bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let bp = bytes.as_ptr() as *const f32;
        let xp = x.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(bp.add(i)), vld1q_f32(xp.add(i)));
            a1 = vfmaq_f32(a1, vld1q_f32(bp.add(i + 4)), vld1q_f32(xp.add(i + 4)));
            a2 = vfmaq_f32(a2, vld1q_f32(bp.add(i + 8)), vld1q_f32(xp.add(i + 8)));
            a3 = vfmaq_f32(a3, vld1q_f32(bp.add(i + 12)), vld1q_f32(xp.add(i + 12)));
            i += 16;
        }
        let mut acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        while i + 4 <= n {
            acc = vfmaq_f32(acc, vld1q_f32(bp.add(i)), vld1q_f32(xp.add(i)));
            i += 4;
        }
        let mut total = hsum(acc);
        while i < n {
            total += super::rd_f32(bytes, i * 4) * *xp.add(i);
            i += 1;
        }
        total
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    // Real Q4_K block from a small random-weight quantization: checks block
    // layout, scale/min decoding and nibble ordering.
    #[test]
    fn f16_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
    }

    #[test]
    fn q4_k_dequant_uses_scales_and_mins() {
        // d=1.0, dmin=0.5, scales: sc0=1,m0=0 ; sc1=2,m1=1; all zeros qs => first half = -0.5, second = ...
        let mut b = [0u8; 144];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        b[4] = 1; // j0: sc=1 m=0
        b[5] = 2; // j1: sc=2 m=0
        b[8] = 1; // j0 min: m=1
        b[9] = 1; // j1 min: m=1
                  // Set first q byte nibbles: low=5, high=7
        b[16] = (7 << 4) | 5;
        let mut out = [0.0f32; 256];
        dequant_q4_k_block(&b, &mut out);
        assert!((out[0] - ((1.0 * 1.0 * 5.0) - (0.5 * 1.0))).abs() < 1e-6);
        assert!((out[32] - ((1.0 * 2.0 * 7.0) - (0.5 * 1.0))).abs() < 1e-6);
        assert!((out[1] - ((1.0 * 1.0 * 0.0) - 0.5)).abs() < 1e-6);
    }

    #[test]
    fn q6_k_dequant_uses_qh_bits() {
        let mut b = [0u8; 210];
        b[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d=1
        b[192] = 1; // scale[0]=1
        b[193] = 2; // scale[1]=2
        b[194] = 2; // scale[2]=2 (used by the q2 lane)
                    // l=0: qh = 0b11_10_01_00 => q1 nibble add 0, q2 add 1, q3 add 2, q4 add 3
        b[128] = 0b11_10_01_00;
        b[0] = 0x0a; // ql low nibble = 10 -> q1 = 10-32 = -22 (else zeros -> -32)
        let mut out = [0.0f32; 256];
        dequant_q6_k_block(&b, &mut out);
        assert_eq!(out[0], -22.0);
        // q2 = (0 | (1 << 4)) - 32 = -16, scale[2] = 2 -> -32
        assert_eq!(out[32], -32.0);
        assert_eq!(out[1], -32.0);
    }

    #[test]
    fn dot_matches_dequant_for_f32_and_f16() {
        let x = vec![1.0f32, 2.0, -3.0, 4.0];
        let mut bytes = Vec::new();
        for v in &x {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let d = dot_row(GgmlType::F32, &bytes, &[2.0, 1.0, 1.0, -1.0]).unwrap();
        assert!((d - (2.0 + 2.0 - 3.0 - 4.0)).abs() < 1e-6);
        let f16: Vec<u8> = [0x3c00u16, 0x4000, 0xc200, 0x4400]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let d2 = dot_row(GgmlType::F16, &f16, &[2.0, 1.0, 1.0, -1.0]).unwrap();
        assert!((d2 - (-3.0)).abs() < 1e-5);
    }

    #[test]
    fn q8a_quantization_roundtrip_and_dots() {
        // Constant vector: amax=1 -> scale=1/127, qs=127, per-32 sum=127*16.
        let x = vec![1.0f32; 256];
        let q = quantize_q8a_row(&x);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].qs[0], 127);
        for g in 0..8 {
            assert_eq!(q[0].d[g], 1.0 / 127.0);
            assert_eq!(q[0].bsums[g], 127 * 32);
        }
        // Check against the float path on a deterministic Q4_K-like block.
        let mut b = [0u8; 144];
        b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        b[4] = 1;
        b[5] = 2;
        b[8] = 1;
        b[9] = 1;
        for i in 16..144 {
            b[i] = ((i * 37) ^ (i * 11)) as u8;
        }
        let fdot = dot_row(GgmlType::Q4_K, &b, &x).unwrap();
        if q8k_supported() {
            let qdot = dot_row_q8a(GgmlType::Q4_K, &b, &q);
            assert!(
                (qdot - fdot).abs() <= fdot.abs() * 0.03 + 0.01,
                "qdot={qdot} fdot={fdot}"
            );
        }
    }

    #[test]
    fn public_dot_apis_reject_malformed_buffers() {
        assert!(dot_row(GgmlType::Q4_K, &[0u8; 143], &[0.0; 256]).is_err());
        assert!(dot_row(GgmlType::F32, &[0u8; 7], &[0.0; 2]).is_err());
        let xq = quantize_q8a_row(&[0.25; 256]);
        assert!(dot_row_q8a(GgmlType::Q4_K, &[0u8; 143], &xq).is_nan());
        assert!(dot_q4_0_f32scale_q8a_row(&[0u8; 159], &xq).is_nan());
        assert!(dot_q8_0_f32scale_q8a_row(&[0u8; 287], &xq).is_nan());
        assert!(dot_bf16_prepared(&[0u8; 2], &[0u16; 2]).is_nan());
        let bad = dot_q4_k_q8a_2rows_batch(&[0u8; 144], &[0u8; 144], &[&xq], 2);
        assert!(bad.iter().flatten().all(|v| v.is_nan()));
    }

    #[test]
    fn unaligned_f32_bf16_and_hc_inputs_match_aligned_reads() {
        let x: Vec<f32> = (0..17).map(|i| i as f32 * 0.25 - 2.0).collect();
        let mut f32_storage = vec![0u8; 1 + 17 * 4];
        for (i, v) in x.iter().enumerate() {
            f32_storage[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let expected: f32 = x.iter().map(|v| v * v).sum();
        let got = dot_row(GgmlType::F32, &f32_storage[1..], &x).unwrap();
        assert!((got - expected).abs() < 1e-4, "{got} != {expected}");

        let bf: Vec<f32> = x.iter().map(|v| *v * 0.5).collect();
        let mut bf_storage = vec![0u8; 1 + 17 * 2];
        for (i, v) in bf.iter().enumerate() {
            let bits = (v.to_bits() >> 16) as u16;
            bf_storage[1 + i * 2..1 + (i + 1) * 2].copy_from_slice(&bits.to_le_bytes());
        }
        let expected: f32 = bf.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_row(GgmlType::BF16, &bf_storage[1..], &x).unwrap();
        assert!((got - expected).abs() < 1e-4, "{got} != {expected}");
        let prepared = prepare_bf16(&x);
        let prepared_expected: f32 = bf
            .iter()
            .zip(&prepared)
            .map(|(a, b)| a * f32::from_bits((*b as u32) << 16))
            .sum();
        let got = dot_bf16_prepared(&bf_storage[1..], &prepared);
        assert!((got - prepared_expected).abs() < 1e-4);

        let xq = quantize_q8a_row(&[0.5; 256]);
        let mut hc_storage = vec![0u8; 161];
        let hc = &mut hc_storage[1..];
        hc[..128].fill(9);
        for g in 0..8 {
            hc[128 + g * 4..128 + (g + 1) * 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let unaligned = dot_q4_0_f32scale_q8a_row(hc, &xq);
        let aligned = dot_q4_0_f32scale_q8a_row(&hc.to_vec(), &xq);
        assert_eq!(unaligned.to_bits(), aligned.to_bits());
    }
}
