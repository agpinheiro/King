//! f32 -> ggml blocks, a literal port of llama.cpp's `ggml-quants.c` (MIT, see THIRD_PARTY.md):
//! `quantize_q8_0`, `quantize_q4_K`, `quantize_q5_K`, `quantize_q6_K`, `quantize_iq4_xs`,
//! `quantize_iq4_nl` and the f16/bf16 row conversions, as `ggml_quantize_chunk` calls them.
//! Same float operations in the same order (Rust never contracts to FMA), so the bytes are the
//! ones llama-quantize writes; `tools/quantgold` checks that against ggml itself.
//!
//! Like llama.cpp, the K types use the `_ref` path without importance weights and the `_impl`
//! path with them; Q8_0 and the float types ignore them.

use crate::{GgmlType, KVALUES_IQ4NL, QK_K, QuantError, f16_to_f32};

const GROUP_MAX_EPS: f32 = 1e-15;

fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12582912.0;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

/// ggml `ggml_compute_fp32_to_fp16` (round to nearest even).
pub fn f32_to_f16(f: f32) -> u16 {
    let scale_to_inf = f32::from_bits(0x7780_0000);
    let scale_to_zero = f32::from_bits(0x0880_0000);
    let mut base = (f.abs() * scale_to_inf) * scale_to_zero;
    let w = f.to_bits();
    let shl1_w = w.wrapping_add(w);
    let sign = w & 0x8000_0000;
    let mut bias = shl1_w & 0xFF00_0000;
    if bias < 0x7100_0000 {
        bias = 0x7100_0000;
    }
    base = f32::from_bits((bias >> 1) + 0x0780_0000) + base;
    let bits = base.to_bits();
    let exp_bits = (bits >> 13) & 0x0000_7C00;
    let mantissa_bits = bits & 0x0000_0FFF;
    let nonsign = exp_bits + mantissa_bits;
    ((sign >> 16) | if shl1_w > 0xFF00_0000 { 0x7E00 } else { nonsign }) as u16
}

/// ggml `ggml_compute_fp32_to_bf16` (round to nearest even, NaN made quiet).
pub fn f32_to_bf16(s: f32) -> u16 {
    let i = s.to_bits();
    if i & 0x7fff_ffff > 0x7f80_0000 {
        return ((i >> 16) | 64) as u16;
    }
    (i.wrapping_add(0x7fff + ((i >> 16) & 1)) >> 16) as u16
}

fn put_f16(b: &mut [u8], off: usize, v: f32) -> u16 {
    let h = f32_to_f16(v);
    b[off..off + 2].copy_from_slice(&h.to_le_bytes());
    h
}

/// C `MAX(a, b)` / `MIN(a, b)` on floats: `a > b ? a : b`, same NaN behaviour.
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn make_qx_quants(n: usize, nmax: i32, x: &[f32], l_out: &mut [i8], qw: Option<&[f32]>) -> f32 {
    // rmse_type 1, the only one Q6_K uses
    let mut max = 0f32;
    let mut amax = 0f32;
    for &xi in &x[..n] {
        let ax = xi.abs();
        if ax > amax {
            amax = ax;
            max = xi;
        }
    }
    if amax < GROUP_MAX_EPS {
        l_out[..n].fill(0);
        return 0.0;
    }
    let w_of = |i: usize| match qw {
        Some(q) => q[i],
        None => x[i] * x[i],
    };
    let mut iscale = -(nmax as f32) / max;
    let mut sumlx = 0f32;
    let mut suml2 = 0f32;
    for i in 0..n {
        let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l_out[i] = (l + nmax) as i8;
        let w = w_of(i);
        let lf = l as f32;
        sumlx += w * x[i] * lf;
        suml2 += w * lf * lf;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1f32 * is as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            let w = w_of(i);
            let lf = l as f32;
            sumlx += w * x[i] * lf;
            suml2 += w * lf * lf;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                let l = nearest_int(iscale * x[i]);
                l_out[i] = (nmax + l.clamp(-nmax, nmax - 1)) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// Returns (scale, the_min).
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l_out: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    let n = x.len();
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l_out[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0f32;
    for i in 0..n {
        let l = nearest_int(iscale * (x[i] - min));
        l_out[i] = l.clamp(0, nmax) as u8;
        let diff = scale * l_out[i] as f32 + min - x[i];
        best_error += weights[i] * (diff * diff);
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = l as u8;
            let w = weights[i];
            let lf = l as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0f32;
            for i in 0..n {
                let diff = this_scale * laux[i] as f32 + this_min - x[i];
                cur_error += weights[i] * (diff * diff);
            }
            if cur_error < best_error {
                l_out[..n].copy_from_slice(&laux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// Returns (scale, the_min). Always called with weights here.
#[allow(clippy::too_many_arguments)]
fn make_qkx3_quants(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l_out: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
) -> (f32, f32) {
    let n = x.len();
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l_out[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_mad = 0f32;
    for i in 0..n {
        let l = nearest_int(iscale * (x[i] - min));
        l_out[i] = l.clamp(0, nmax) as u8;
        let diff = scale * l_out[i] as f32 + min - x[i];
        best_mad += weights[i] * (diff * diff);
    }
    if nstep < 1 {
        return (scale, -min);
    }
    let fnmax = nmax as f32;
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + fnmax) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let v = iscale * (x[i] - min);
            let l = if v > 0.0 { nearest_int(if v < fnmax { v } else { fnmax }) } else { 0 };
            laux[i] = l as u8;
            let w = weights[i];
            let lf = l as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut mad = 0f32;
            for i in 0..n {
                let diff = this_scale * laux[i] as f32 + this_min - x[i];
                mad += weights[i] * (diff * diff);
            }
            if mad < best_mad {
                l_out[..n].copy_from_slice(&laux[..n]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

fn make_qp_quants(nmax: i32, x: &[f32], l_out: &mut [u8], quant_weights: &[f32]) -> f32 {
    let n = x.len();
    let mut max = 0f32;
    for &xi in x {
        max = fmax(max, xi);
    }
    if max < GROUP_MAX_EPS {
        l_out[..n].fill(0);
        return 0.0;
    }
    let fnmax = nmax as f32;
    let mut iscale = fnmax / max;
    for i in 0..n {
        l_out[i] = nearest_int(iscale * x[i]) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best_mse = 0f32;
    for i in 0..n {
        let diff = x[i] - scale * l_out[i] as f32;
        best_mse += quant_weights[i] * diff * diff;
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = (0.1f32 * is as f32 + fnmax) / max;
        let scale_is = 1.0 / iscale_is;
        let mut mse = 0f32;
        for i in 0..n {
            let l = nearest_int(iscale_is * x[i]).min(nmax);
            let diff = x[i] - scale_is * l as f32;
            mse += quant_weights[i] * diff * diff;
        }
        if mse < best_mse {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    let mut sumlx = 0f32;
    let mut suml2 = 0f32;
    for i in 0..n {
        let l = nearest_int(iscale * x[i]).min(nmax);
        l_out[i] = l as u8;
        let w = quant_weights[i];
        let lf = l as f32;
        sumlx += w * x[i] * lf;
        suml2 += w * lf * lf;
    }
    for _ in 0..5 {
        let mut n_changed = 0;
        for i in 0..n {
            let w = quant_weights[i];
            let li = l_out[i] as f32;
            let mut slx = sumlx - w * x[i] * li;
            let mut sl2 = suml2 - w * li * li;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(x[i] * sl2 / slx).min(nmax);
                if new_l != l_out[i] as i32 {
                    let nl = new_l as f32;
                    slx += w * x[i] * nl;
                    sl2 += w * nl * nl;
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l_out[i] = new_l as u8;
                        sumlx = slx;
                        suml2 = sl2;
                        n_changed += 1;
                    }
                }
            }
        }
        if n_changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// Packs 8 six-bit (scale, min) pairs as `block_q4_K`/`block_q5_K` do.
fn pack_scales(sc: &mut [u8], ls: [u8; 8], lm: [u8; 8]) {
    for j in 0..8 {
        if j < 4 {
            sc[j] = ls[j];
            sc[j + 4] = lm[j];
        } else {
            sc[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            sc[j - 4] |= (ls[j] >> 4) << 6;
            sc[j] |= (lm[j] >> 4) << 6;
        }
    }
}

/// Q4_K/Q5_K block: the scales from `make_qkx2_quants` (`_ref`) or `make_qkx3_quants` +
/// `make_qp_quants` (`_impl`, with importance weights), then the final requantization.
/// `nmax` is 15 (Q4_K) or 31 (Q5_K); returns the 256 levels.
fn kx_block(nmax: i32, x: &[f32], qw: Option<&[f32]>, head: &mut [u8]) -> [u8; QK_K] {
    let mut l = [0u8; QK_K];
    let mut laux = [0u8; 32];
    let mut weights = [0f32; 32];
    let mut mins = [0f32; 8];
    let mut scales = [0f32; 8];
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    let (d, dmin);
    match qw {
        None => {
            let (rmin, nstep) = if nmax == 15 { (-1.0f32, 20) } else { (-0.5f32, 15) };
            let mut max_scale = 0f32;
            let mut max_min = 0f32;
            for j in 0..8 {
                let xs = &x[32 * j..32 * j + 32];
                let mut sum_x2 = 0f32;
                for &v in xs {
                    sum_x2 += v * v;
                }
                let av_x = (sum_x2 / 32.0).sqrt();
                for (w, &v) in weights.iter_mut().zip(xs) {
                    *w = av_x + v.abs();
                }
                let (s, m) = make_qkx2_quants(nmax, xs, &weights, &mut l[32 * j..32 * j + 32], &mut laux, rmin, 0.1, nstep);
                scales[j] = s;
                mins[j] = m;
                if s > max_scale {
                    max_scale = s;
                }
                if m > max_min {
                    max_min = m;
                }
            }
            let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
            for j in 0..8 {
                ls[j] = (nearest_int(inv_scale * scales[j]) as u8).min(63);
                lm[j] = (nearest_int(inv_min * mins[j]) as u8).min(63);
            }
            d = max_scale / 63.0;
            dmin = max_min / 63.0;
        }
        Some(qw) => {
            let mut sw = [0f32; 8];
            let mut sum_x2 = 0f32;
            for &v in &x[..QK_K] {
                sum_x2 += v * v;
            }
            let sigma2 = 2.0 * sum_x2 / QK_K as f32;
            for j in 0..8 {
                let xs = &x[32 * j..32 * j + 32];
                for l in 0..32 {
                    weights[l] = qw[32 * j + l] * (sigma2 + xs[l] * xs[l]).sqrt();
                }
                let mut sumw = 0f32;
                for &w in &weights {
                    sumw += w;
                }
                sw[j] = sumw;
                let (s, m) = make_qkx3_quants(nmax, xs, &weights, &mut l[32 * j..32 * j + 32], &mut laux, -0.9, 0.05, 36);
                scales[j] = s;
                mins[j] = m;
            }
            d = make_qp_quants(63, &scales, &mut ls, &sw);
            dmin = make_qp_quants(63, &mins, &mut lm, &sw);
            if nmax == 31 {
                // quantize_row_q5_K_impl clamps, quantize_row_q4_K_impl does not
                for j in 0..8 {
                    ls[j] = ls[j].min(63);
                    lm[j] = lm[j].min(63);
                }
            }
        }
    }
    pack_scales(&mut head[4..16], ls, lm);
    let dh = put_f16(head, 0, d);
    let mh = put_f16(head, 2, dmin);
    for j in 0..8 {
        let (sc, m) = crate::scale_min_k4(j, &head[4..16]);
        let d = f16_to_f32(dh) * sc as f32;
        if d == 0.0 {
            continue;
        }
        let dm = f16_to_f32(mh) * m as f32;
        for ii in 0..32 {
            let q = nearest_int((x[32 * j + ii] + dm) / d);
            l[32 * j + ii] = q.clamp(0, nmax) as u8;
        }
    }
    l
}

fn q4_k_block(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let l = kx_block(15, x, qw, y);
    let q = &mut y[16..144];
    for (jj, j) in (0..QK_K).step_by(64).enumerate() {
        for i in 0..32 {
            q[32 * jj + i] = l[j + i] | (l[j + i + 32] << 4);
        }
    }
}

fn q5_k_block(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let l = kx_block(31, x, qw, y);
    let (qh, ql) = y[16..176].split_at_mut(32);
    qh.fill(0);
    let (mut m1, mut m2) = (1u8, 2u8);
    for (nn, n) in (0..QK_K).step_by(64).enumerate() {
        for j in 0..32 {
            let mut l1 = l[n + j];
            if l1 > 15 {
                l1 -= 16;
                qh[j] |= m1;
            }
            let mut l2 = l[n + j + 32];
            if l2 > 15 {
                l2 -= 16;
                qh[j] |= m2;
            }
            ql[32 * nn + j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
}

fn q6_k_block(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let mut l = [0i8; QK_K];
    let mut scales = [0f32; 16];
    let mut max_scale = 0f32;
    let mut max_abs_scale = 0f32;
    for ib in 0..16 {
        let s = make_qx_quants(16, 32, &x[16 * ib..], &mut l[16 * ib..], qw.map(|q| &q[16 * ib..]));
        scales[ib] = s;
        let abs_scale = s.abs();
        if abs_scale > max_abs_scale {
            max_abs_scale = abs_scale;
            max_scale = s;
        }
    }
    y[..210].fill(0);
    if max_abs_scale < GROUP_MAX_EPS {
        put_f16(y, 208, 0.0);
        return;
    }
    let iscale = -128.0f32 / max_scale;
    let dh = put_f16(y, 208, 1.0 / iscale);
    for ib in 0..16 {
        y[192 + ib] = nearest_int(iscale * scales[ib]).min(127) as i8 as u8;
    }
    for j in 0..16 {
        let d = f16_to_f32(dh) * (y[192 + j] as i8) as f32;
        if d == 0.0 {
            continue;
        }
        for ii in 0..16 {
            let q = nearest_int(x[16 * j + ii] / d).clamp(-32, 31);
            l[16 * j + ii] = (q + 32) as i8;
        }
    }
    let l = l.map(|v| v as u8);
    let (ql, rest) = y.split_at_mut(128);
    let qh = &mut rest[..64];
    for (h, j) in (0..QK_K).step_by(128).enumerate() {
        for i in 0..32 {
            let q1 = l[j + i] & 0xF;
            let q2 = l[j + i + 32] & 0xF;
            let q3 = l[j + i + 64] & 0xF;
            let q4 = l[j + i + 96] & 0xF;
            ql[64 * h + i] = q1 | (q3 << 4);
            ql[64 * h + i + 32] = q2 | (q4 << 4);
            qh[32 * h + i] = (l[j + i] >> 4) | ((l[j + i + 32] >> 4) << 2) | ((l[j + i + 64] >> 4) << 4) | ((l[j + i + 96] >> 4) << 6);
        }
    }
}

fn q8_0_block(x: &[f32], y: &mut [u8]) {
    let mut amax = 0f32;
    for &v in &x[..32] {
        amax = fmax(amax, v.abs());
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(y, 0, d);
    for j in 0..32 {
        y[2 + j] = (x[j] * id).round() as i8 as u8;
    }
}

fn best_index_iq4nl(mid: &[f32; 15], x: f32) -> usize {
    let mut l = 15;
    for &m in mid {
        l -= (x < m) as usize;
    }
    l
}

/// `quantize_row_iq4_nl_impl` with block_size 32 and ntry 7 (the only ones used): one IQ4_NL
/// block (super 32) or one IQ4_XS superblock (super 256). Fills `q4` and returns
/// (d, scales_h, scales_l).
fn iq4_nl_impl(sbs: usize, x: &[f32], q4: &mut [u8], qw: Option<&[f32]>) -> (u16, u16, [u8; 4]) {
    const NTRY: i32 = 7;
    let values = &KVALUES_IQ4NL;
    let mut sigma2 = 0f32;
    for &v in &x[..sbs] {
        sigma2 += v * v;
    }
    sigma2 *= 2.0 / sbs as f32;

    let mut mid = [0f32; 15];
    let mut fval = [0f32; 16];
    for k in 0..15 {
        mid[k] = 0.5 * (values[k] as i32 + values[k + 1] as i32) as f32;
    }
    for k in 0..16 {
        fval[k] = values[k] as f32;
    }
    let mut l = [0u8; QK_K];
    let mut scales = [0f32; 8];
    let mut weight = [0f32; 32];
    let mut max_scale = 0f32;
    let mut amax_scale = 0f32;
    let nblk = sbs / 32;
    for ib in 0..nblk {
        let xb = &x[32 * ib..32 * ib + 32];
        match qw {
            Some(q) => {
                for j in 0..32 {
                    weight[j] = q[32 * ib + j] * (sigma2 + xb[j] * xb[j]).sqrt();
                }
            }
            None => {
                for j in 0..32 {
                    weight[j] = xb[j] * xb[j];
                }
            }
        }
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            continue;
        }
        let mut d = -max / values[0] as f32;
        const NT: usize = 2 * NTRY as usize + 2;
        let mut idt = [0f32; NT];
        let mut sqx = [0f32; NT];
        let mut sq2 = [0f32; NT];
        idt[0] = 1.0 / d;
        for t in 1..NT {
            idt[t] = (t as i32 - 1 - NTRY + values[0] as i32) as f32 / max;
        }
        for j in 0..32 {
            l[32 * ib + j] = best_index_iq4nl(&mid, idt[0] * xb[j]) as u8;
        }
        for j in 0..32 {
            let w = weight[j];
            for t in 0..NT {
                let q = fval[best_index_iq4nl(&mid, idt[t] * xb[j])];
                sqx[t] += w * q * xb[j];
                sq2[t] += w * q * q;
            }
        }
        d = if sq2[0] > 0.0 { sqx[0] / sq2[0] } else { 0.0 };
        let mut best = d * sqx[0];
        for t in 1..NT {
            if sq2[t] > 0.0 && sqx[t] * sqx[t] > best * sq2[t] {
                d = sqx[t] / sq2[t];
                best = d * sqx[t];
            }
        }
        scales[ib] = d;
        let abs_d = d.abs();
        if abs_d > amax_scale {
            amax_scale = abs_d;
            max_scale = d;
        }
    }

    let dh;
    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];
    if nblk > 1 {
        let d = -max_scale / 32.0;
        dh = f32_to_f16(d);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for ib in 0..nblk {
            let mut li = nearest_int(id * scales[ib]).clamp(-32, 31);
            let dl = d * li as f32;
            let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..32 {
                l[32 * ib + j] = best_index_iq4nl(&mid, idl * x[32 * ib + j]) as u8;
            }
            li += 32;
            let l_l = (li & 0xf) as u8;
            let l_h = (li >> 4) as u16;
            if ib % 2 == 0 {
                scales_l[ib / 2] = l_l;
            } else {
                scales_l[ib / 2] |= l_l << 4;
            }
            scales_h |= l_h << (2 * (ib % 8));
        }
    } else {
        dh = f32_to_f16(scales[0]);
        let id = if scales[0] != 0.0 { 1.0 / scales[0] } else { 0.0 };
        for j in 0..sbs {
            l[j] = best_index_iq4nl(&mid, id * x[j]) as u8;
        }
    }
    for i in 0..sbs / 32 {
        for j in 0..16 {
            q4[16 * i + j] = l[32 * i + j] | (l[32 * i + 16 + j] << 4);
        }
    }
    (dh, scales_h, scales_l)
}

/// Quantizes one row `x` into `dst` (`ty.row_bytes(x.len())` bytes). `qw` are the row's
/// importance weights (`x.len()` values, the imatrix slice), used as llama-quantize uses them.
pub fn quantize_row(ty: GgmlType, x: &[f32], dst: &mut [u8], qw: Option<&[f32]>) -> Result<(), QuantError> {
    let n = x.len();
    if n % ty.block_size() != 0 {
        return Err(QuantError::BadElems { ty, n });
    }
    let want = ty.row_bytes(n);
    if dst.len() != want {
        return Err(QuantError::BadSrcLen { ty, want, got: dst.len() });
    }
    if let Some(q) = qw {
        if q.len() != n {
            return Err(QuantError::BadWeights { want: n, got: q.len() });
        }
    }
    let bs = ty.block_size();
    let ts = ty.type_size();
    let blocks = x.chunks_exact(bs).zip(dst.chunks_exact_mut(ts)).enumerate();
    let w = |i: usize| qw.map(|q| &q[i * bs..(i + 1) * bs]);
    match ty {
        GgmlType::F32 => {
            for (v, c) in x.iter().zip(dst.chunks_exact_mut(4)) {
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::F16 => {
            for (v, c) in x.iter().zip(dst.chunks_exact_mut(2)) {
                c.copy_from_slice(&f32_to_f16(*v).to_le_bytes());
            }
        }
        GgmlType::BF16 => {
            for (v, c) in x.iter().zip(dst.chunks_exact_mut(2)) {
                c.copy_from_slice(&f32_to_bf16(*v).to_le_bytes());
            }
        }
        GgmlType::Q8_0 => blocks.for_each(|(_, (xb, yb))| q8_0_block(xb, yb)),
        GgmlType::Q4K => blocks.for_each(|(i, (xb, yb))| q4_k_block(xb, w(i), yb)),
        GgmlType::Q5K => blocks.for_each(|(i, (xb, yb))| q5_k_block(xb, w(i), yb)),
        GgmlType::Q6K => blocks.for_each(|(i, (xb, yb))| q6_k_block(xb, w(i), yb)),
        GgmlType::IQ4XS => blocks.for_each(|(i, (xb, yb))| {
            let (d, sh, sl) = iq4_nl_impl(QK_K, xb, &mut yb[8..136], w(i));
            yb[0..2].copy_from_slice(&d.to_le_bytes());
            yb[2..4].copy_from_slice(&sh.to_le_bytes());
            yb[4..8].copy_from_slice(&sl);
        }),
        GgmlType::IQ4NL => blocks.for_each(|(i, (xb, yb))| {
            let (d, _, _) = iq4_nl_impl(32, xb, &mut yb[2..18], w(i));
            yb[0..2].copy_from_slice(&d.to_le_bytes());
        }),
        _ => return Err(QuantError::NoQuantizer(ty)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_and_rounding() {
        for h in 0..=0xffffu16 {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "{h:#06x}");
        }
        // ties to even: 1 + 2^-11 is halfway between 1 and the next half
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(f32_to_f16(1e6), 0x7c00);
    }

    #[test]
    fn bf16_rounds_to_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f80_0001)), 0x7fc0);
    }

    #[test]
    fn nearest_int_rounds_half_to_even() {
        assert_eq!(nearest_int(2.5), 2);
        assert_eq!(nearest_int(3.5), 4);
        assert_eq!(nearest_int(-1.5), -2);
        assert_eq!(nearest_int(-0.4), 0);
    }
}
