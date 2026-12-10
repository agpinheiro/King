//! Dequantization of the IQ1/IQ2/IQ3 types (read-only: king-convert takes them as input), ported from
//! llama.cpp `ggml-quants.c` `dequantize_row_iq2_xxs` .. `dequantize_row_iq1_m`. Same operations in the same order,
//! so the f32 results are bit-identical (tests/quantize_gold.rs).

use crate::iq_grids::*;
use crate::{h, GgmlType, QK_K};

const IQ1S_DELTA: f32 = 0.125;

/// Byte `j` of a grid entry (the C code reads the u64/u32 entries as bytes, little-endian).
fn gb(v: u64, j: usize) -> u8 {
    (v >> (8 * j)) as u8
}

fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// One block of `ty` (`b`, `ty.type_size()` bytes) into `y` (256 values).
pub(crate) fn dequant_block(ty: GgmlType, b: &[u8], y: &mut [f32]) {
    debug_assert_eq!(y.len(), QK_K);
    let mut k = 0;
    match ty {
        GgmlType::IQ2XXS => {
            let d = h(b, 0);
            for ib32 in 0..QK_K / 32 {
                let (a0, a1) = (u32_at(b, 2 + 8 * ib32), u32_at(b, 6 + 8 * ib32));
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[(a0 >> (8 * l)) as u8 as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        y[k] = db * gb(grid, j) as f32 * sign(signs, j);
                        k += 1;
                    }
                }
            }
        }
        GgmlType::IQ2XS => {
            let d = h(b, 0);
            let scales = &b[66..74];
            for ib32 in 0..QK_K / 32 {
                let db = [d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16_at(b, 2 + 2 * (4 * ib32 + l));
                    let grid = IQ2XS_GRID[(q & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        y[k] = db[l / 2] * gb(grid, j) as f32 * sign(signs, j);
                        k += 1;
                    }
                }
            }
        }
        GgmlType::IQ2S => {
            let d = h(b, 0);
            let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for ib32 in 0..QK_K / 32 {
                let db = [d * (0.5 + (scales[ib32] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let dl = db[l / 2];
                    let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = IQ2S_GRID[idx];
                    for j in 0..8 {
                        y[k] = dl * gb(grid, j) as f32 * sign(signs[4 * ib32 + l], j);
                        k += 1;
                    }
                }
            }
        }
        GgmlType::IQ3XXS => {
            let d = h(b, 0);
            let qs = &b[2..66];
            for ib32 in 0..QK_K / 32 {
                let a = u32_at(b, 66 + 4 * ib32);
                let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize] as u64;
                    let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize] as u64;
                    for j in 0..4 {
                        y[k + j] = db * gb(g1, j) as f32 * sign(signs, j);
                        y[k + j + 4] = db * gb(g2, j) as f32 * sign(signs, j + 4);
                    }
                    k += 8;
                }
            }
        }
        GgmlType::IQ3S => {
            let d = h(b, 0);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for ib in 0..QK_K / 64 {
                // two groups of 32 per scale byte; qs advances 8 and signs 4 per group, qh 1
                for half in 0..2 {
                    let g = 2 * ib + half;
                    let s = if half == 0 { scales[ib] & 0xf } else { scales[ib] >> 4 };
                    let db = d * (1 + 2 * s as i32) as f32;
                    let (q, hb, sg) = (&qs[8 * g..8 * g + 8], qh[g] as usize, &signs[4 * g..4 * g + 4]);
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[q[2 * l] as usize | ((hb << (8 - 2 * l)) & 256)] as u64;
                        let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((hb << (7 - 2 * l)) & 256)] as u64;
                        for j in 0..4 {
                            y[k + j] = db * gb(g1, j) as f32 * sign(sg[l], j);
                            y[k + j + 4] = db * gb(g2, j) as f32 * sign(sg[l], j + 4);
                        }
                        k += 8;
                    }
                }
            }
        }
        GgmlType::IQ1S => {
            let d = h(b, 0);
            let qs = &b[2..34];
            for ib in 0..QK_K / 32 {
                let qh = u16_at(b, 34 + 2 * ib) as usize;
                let dl = d * (2 * ((qh >> 12) & 7) as i32 + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                for l in 0..4 {
                    let grid = IQ1S_GRID[qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8)];
                    for j in 0..8 {
                        y[k] = dl * (gb(grid, j) as i8 as f32 + delta);
                        k += 1;
                    }
                }
            }
        }
        GgmlType::IQ1M => {
            let (qs, qh) = (&b[0..32], &b[32..48]);
            let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
            let scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            let d = crate::f16_to_f32(scale);
            for ib in 0..QK_K / 32 {
                let s = sc[ib / 2] as i32;
                let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
                let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                let (q, h0, h1) = (&qs[4 * ib..4 * ib + 4], qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
                let idx = [q[0] as usize | ((h0 << 8) & 0x700), q[1] as usize | ((h0 << 4) & 0x700),
                           q[2] as usize | ((h1 << 8) & 0x700), q[3] as usize | ((h1 << 4) & 0x700)];
                let dlt = |m: usize| if m != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                let delta = [dlt(h0 & 0x08), dlt(h0 & 0x80), dlt(h1 & 0x08), dlt(h1 & 0x80)];
                for l in 0..4 {
                    let dl = if l < 2 { dl1 } else { dl2 };
                    let grid = IQ1S_GRID[idx[l]];
                    for j in 0..8 {
                        y[k] = dl * (gb(grid, j) as i8 as f32 + delta[l]);
                        k += 1;
                    }
                }
            }
        }
        _ => unreachable!("not an IQ1/IQ2/IQ3 type: {ty:?}"),
    }
}
