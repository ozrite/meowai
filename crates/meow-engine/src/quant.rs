//! GGML quantized block formats used by MeowAI models.
//!
//! The first Rust engine milestone supports the formats present in current
//! Qwen3.5 GGUFs: F32, F16, Q4_K, Q6_K (plus Q4_0/Q8_0 for tooling).

use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            14 => Self::Q6_K,
            other => bail!("unsupported ggml tensor type {other}"),
        })
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q6_K => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q6_K => 210,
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
            Self::Q4_K => "Q4_K",
            Self::Q6_K => "Q6_K",
        }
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
        GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K => {
            let nb = n / ty.block_elems();
            let mut tmp = [0.0f32; 256];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let be = ty.block_elems();
                let bb = &bytes[b * ty.block_bytes()..(b + 1) * ty.block_bytes()];
                match ty {
                    GgmlType::Q4_K => dequant_q4_k_block(bb, &mut tmp[..256]),
                    GgmlType::Q6_K => dequant_q6_k_block(bb, &mut tmp[..256]),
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
            for (i, &v) in src.iter().enumerate() {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i32;
                blk.qs[g * 32 + i] = q as i8;
                sum += q;
            }
            blk.d[g] = scale;
            blk.bsums[g] = sum as i16;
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

/// Dot a Q4_K/Q6_K row against pre-quantized Q8A activations.
pub fn dot_row_q8a(ty: GgmlType, bytes: &[u8], xq: &[Q8A]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if q8k_supported() {
            return unsafe {
                match ty {
                    GgmlType::Q4_K => neon::dot_q4_k_q8a_row(bytes, xq),
                    GgmlType::Q6_K => neon::dot_q6_k_q8a_row(bytes, xq),
                    _ => 0.0,
                }
            };
        }
    }
    let _ = (ty, bytes, xq);
    0.0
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
    unsafe fn dot_32_i8(q: *const u8, x: *const i8, high: bool) -> i32 {
        let mask = vdupq_n_u8(0x0f);
        let mut acc = vdupq_n_s32(0);
        for h in 0..2 {
            let raw = vld1q_u8(q.add(h * 16));
            let nib = if high {
                vshrq_n_u8::<4>(raw)
            } else {
                vandq_u8(raw, mask)
            };
            let xv = vld1q_s8(x.add(h * 16));
            acc = vdotq_s32(acc, vreinterpretq_s8_u8(nib), xv);
        }
        vaddvq_s32(acc)
    }

    /// Fused Q4_K × Q8A (per-32 int8 groups) row dot using vdotq_s32.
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
                let dot1 = dot_32_i8(qp, xp.add(g * 64), false);
                let dot2 = dot_32_i8(qp, xp.add(g * 64 + 32), true);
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

    /// Fused Q6_K × Q8A (per-32 int8 groups) row dot using vdotq_s32.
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
}
