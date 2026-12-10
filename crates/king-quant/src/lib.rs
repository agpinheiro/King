//! CPU reference dequantization, bit-identical to llama.cpp's `dequantize_row_*`
//! (ggml-quants.c). The GPU kernels are checked against this. `quantize` goes the other way
//! (used by king-convert).

mod iq;
mod iq_grids;
pub mod quantize;
pub use quantize::{f32_to_bf16, f32_to_f16, quantize_row};

use std::fmt;

/// ggml type ids (ggml.h) for the formats the model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
}

#[derive(Debug, PartialEq, Eq)]
pub enum QuantError {
    UnknownType(u32),
    /// `n` is not a multiple of the block size.
    BadElems { ty: GgmlType, n: usize },
    /// `src` byte length does not match `row_bytes(n)`.
    BadSrcLen { ty: GgmlType, want: usize, got: usize },
    /// Importance weights whose length is not the row length.
    BadWeights { want: usize, got: usize },
    /// The type can be read (dequantized) but this crate cannot write it.
    NoQuantizer(GgmlType),
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownType(id) => write!(f, "unsupported ggml type id {id}"),
            Self::BadElems { ty, n } => write!(f, "{ty:?}: {n} elements is not a multiple of block size {}", ty.block_size()),
            Self::BadSrcLen { ty, want, got } => write!(f, "{ty:?}: source has {got} bytes, expected {want}"),
            Self::BadWeights { want, got } => write!(f, "importance weights: {got} values for a row of {want}"),
            Self::NoQuantizer(ty) => write!(f, "{ty:?}: no quantizer (only dequantization)"),
        }
    }
}
impl std::error::Error for QuantError {}

const QK_K: usize = 256;
const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self, QuantError> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            29 => Self::IQ1M,
            30 => Self::BF16,
            _ => return Err(QuantError::UnknownType(id)),
        })
    }

    /// Elements per block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ4XS => QK_K,
            Self::IQ2XXS | Self::IQ2XS | Self::IQ2S | Self::IQ3XXS | Self::IQ3S | Self::IQ1S | Self::IQ1M => QK_K,
        }
    }

    /// Bytes per block.
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::IQ4NL => 18,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ3S => 110,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
        }
    }

    /// Bytes of a row of `n` elements (`n` must be a multiple of `block_size`).
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_size() * self.type_size()
    }

    /// ggml type name (as llama.cpp prints it).
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ2S => "IQ2_S",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ3S => "IQ3_S",
            Self::IQ1S => "IQ1_S",
            Self::IQ1M => "IQ1_M",
        }
    }
}

/// IEEE half -> f32, exact (same value as ggml's GGML_FP16_TO_FP32).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: man * 2^-24, exact in f32
            let v = man as f32 * (1.0 / 16777216.0);
            return if sign != 0 { -v } else { v };
        }
        (31, 0) => sign | 0x7f80_0000,
        (31, _) => sign | 0x7fc0_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

fn h(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// ggml `get_scale_min_k4`.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantize one row of `dst.len()` elements from `src` into f32.
pub fn dequant_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let n = dst.len();
    if n % ty.block_size() != 0 {
        return Err(QuantError::BadElems { ty, n });
    }
    let want = ty.row_bytes(n);
    if src.len() != want {
        return Err(QuantError::BadSrcLen { ty, want, got: src.len() });
    }
    let ts = ty.type_size();
    match ty {
        GgmlType::F32 => {
            for (y, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *y = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (y, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::BF16 => {
            for (y, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *y = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        GgmlType::Q8_0 => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            // Q4_1/Q5_1 carry a min after d; Q5_0/Q5_1 the 32 high bits before the nibbles
            let has_m = matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1);
            let five = matches!(ty, GgmlType::Q5_0 | GgmlType::Q5_1);
            let o = if has_m { 4 } else { 2 };
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(32)) {
                let d = h(b, 0);
                let m = if has_m { h(b, 2) } else { 0.0 };
                let (qh, qs) = if five { (u32::from_le_bytes(b[o..o + 4].try_into().unwrap()), &b[o + 4..]) } else { (0, &b[o..]) };
                for j in 0..16 {
                    let (mut x0, mut x1) = ((qs[j] & 0x0F) as i32, (qs[j] >> 4) as i32);
                    if five {
                        x0 |= (((qh >> j) << 4) & 0x10) as i32;
                        x1 |= ((qh >> (j + 12)) & 0x10) as i32;
                    }
                    if has_m {
                        y[j] = x0 as f32 * d + m;
                        y[j + 16] = x1 as f32 * d + m;
                    } else {
                        let off = if five { 16 } else { 8 };
                        y[j] = (x0 - off) as f32 * d;
                        y[j + 16] = (x1 - off) as f32 * d;
                    }
                }
            }
        }
        GgmlType::Q2K => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let scales = &b[0..16];
                let (d, min) = (h(b, 80), h(b, 82));
                let (mut is, mut k) = (0, 0);
                for n in 0..2 {
                    let q = &b[16 + 32 * n..48 + 32 * n];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let sc = scales[is];
                            is += 1;
                            let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                            for l in 0..16 {
                                y[k] = dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml;
                                k += 1;
                            }
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let hm = &b[0..32];
                let d_all = h(b, 108);
                let mut aux = [0u32; 4];
                for (i, a) in aux.iter_mut().take(3).enumerate() {
                    *a = u32::from_le_bytes(b[96 + 4 * i..100 + 4 * i].try_into().unwrap());
                }
                let (km1, km2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
                aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
                aux[0] = (aux[0] & km2) | ((tmp & km1) << 4);
                aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
                let mut scales = [0i8; 16];
                for (i, a) in aux.iter().enumerate() {
                    for (k, v) in a.to_le_bytes().into_iter().enumerate() {
                        scales[4 * i + k] = v as i8;
                    }
                }
                let (mut is, mut k, mut m) = (0, 0, 1u8);
                for n in 0..2 {
                    let q = &b[32 + 32 * n..64 + 32 * n];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d_all * (scales[is] as i32 - 32) as f32;
                            is += 1;
                            for l in 0..16 {
                                let i = l + 16 * half;
                                let v = ((q[i] >> shift) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                                y[k] = dl * v as f32;
                                k += 1;
                            }
                        }
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(32)) {
                let d = h(b, 0);
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4XS => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let d = h(b, 0);
                let scales_h = u16::from_le_bytes([b[2], b[3]]) as usize;
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                for ib in 0..QK_K / 32 {
                    let ls = ((scales_l[ib / 2] as usize >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls as i32 - 32) as f32;
                    for j in 0..16 {
                        y[ib * 32 + j] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xf) as usize] as f32;
                        y[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let (d, min) = (h(b, 0), h(b, 2));
                let scales = &b[4..16];
                let qs = &b[16..144];
                for g in 0..4 {
                    let (sc, m) = scale_min_k4(2 * g, scales);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min_k4(2 * g + 1, scales);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    for l in 0..32 {
                        let q = qs[32 * g + l];
                        y[64 * g + l] = d1 * (q & 0xF) as f32 - m1;
                        y[64 * g + 32 + l] = d2 * (q >> 4) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let (d, min) = (h(b, 0), h(b, 2));
                let scales = &b[4..16];
                let qh = &b[16..48];
                let ql = &b[48..176];
                for g in 0..4 {
                    let (u1, u2) = (1u8 << (2 * g), 2u8 << (2 * g));
                    let (sc, m) = scale_min_k4(2 * g, scales);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min_k4(2 * g + 1, scales);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    for l in 0..32 {
                        let q = ql[32 * g + l];
                        let lo = (q & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi = (q >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[64 * g + l] = d1 * lo as f32 - m1;
                        y[64 * g + 32 + l] = d2 * hi as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                let d = h(b, 208);
                for n in 0..2 {
                    let ql = &b[64 * n..];
                    let qh = &b[128 + 32 * n..];
                    let sc = &b[192 + 8 * n..];
                    let y = &mut y[128 * n..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        // C: d * sc * q  == (d * sc) * q, left to right in f32
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ1S | GgmlType::IQ1M => {
            for (b, y) in src.chunks_exact(ts).zip(dst.chunks_exact_mut(QK_K)) {
                iq::dequant_block(ty, b, y);
            }
        }
    }
    Ok(())
}

/// Reference for GEMV tests: dequantize the row, dot with `x`, accumulate in f64.
pub fn dot_row(ty: GgmlType, src: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    let mut w = vec![0f32; x.len()];
    dequant_row(ty, src, &mut w)?;
    Ok(w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
}
