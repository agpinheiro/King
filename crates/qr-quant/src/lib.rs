//! CPU reference dequantization, bit-identical to llama.cpp's `dequantize_row_*`
//! (ggml-quants.c). The GPU kernels are checked against this.

use std::fmt;

/// ggml type ids (ggml.h) for the formats the model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ4XS = 23,
    BF16 = 30,
}

#[derive(Debug, PartialEq, Eq)]
pub enum QuantError {
    UnknownType(u32),
    /// `n` is not a multiple of the block size.
    BadElems { ty: GgmlType, n: usize },
    /// `src` byte length does not match `row_bytes(n)`.
    BadSrcLen { ty: GgmlType, want: usize, got: usize },
}

impl fmt::Display for QuantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownType(id) => write!(f, "unsupported ggml type id {id}"),
            Self::BadElems { ty, n } => write!(f, "{ty:?}: {n} elements is not a multiple of block size {}", ty.block_size()),
            Self::BadSrcLen { ty, want, got } => write!(f, "{ty:?}: source has {got} bytes, expected {want}"),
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
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            _ => return Err(QuantError::UnknownType(id)),
        })
    }

    /// Elements per block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ4XS => QK_K,
        }
    }

    /// Bytes per block.
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => 34,
            Self::IQ4NL => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
        }
    }

    /// Bytes of a row of `n` elements (`n` must be a multiple of `block_size`).
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_size() * self.type_size()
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
    }
    Ok(())
}

/// Reference for GEMV tests: dequantize the row, dot with `x`, accumulate in f64.
pub fn dot_row(ty: GgmlType, src: &[u8], x: &[f32]) -> Result<f32, QuantError> {
    let mut w = vec![0f32; x.len()];
    dequant_row(ty, src, &mut w)?;
    Ok(w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
}
