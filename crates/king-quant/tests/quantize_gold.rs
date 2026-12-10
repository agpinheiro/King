//! Bit-exactness against ggml: `quantize_gold.txt` is the output of `tools/quantgold synth`
//! (ggml_quantize_chunk and the to_float traits of llama.cpp's ggml-base), hashed with FNV-1a.
//! The synthetic data generator below mirrors the one in quantgold.cpp. To find a mismatch, run
//! `quantgold synth DIR` and set KING_QUANTGOLD_DUMP=DIR: the test then names the first byte.
use king_quant::{GgmlType, dequant_row, quantize_row};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u01(&mut self) -> f32 {
        (self.next() >> 40) as f32 * (1.0 / 16777216.0)
    }
    fn sane_half(&mut self) -> u16 {
        let s = (self.next() & 1) as u16;
        let e = (5 + self.next() % 16) as u16;
        let m = (self.next() & 0x3ff) as u16;
        s << 15 | e << 10 | m
    }
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

const ROWS: usize = 4;
const N: usize = 1024;

fn gen_case(c: u64) -> Vec<f32> {
    let mut r = Rng(1000 + c);
    let mut x = Vec::with_capacity(ROWS * N);
    let mut k = 0f32;
    for i in 0..ROWS * N {
        let v = match c {
            0 => (r.u01() * 2.0 - 1.0) * 0.05,
            1 => {
                let (a, b, cc, d) = (r.u01(), r.u01(), r.u01(), r.u01());
                let mut v = (a + b + cc + d - 2.0) * 0.02;
                if r.next() % 100 == 0 {
                    v *= 30.0;
                }
                v
            }
            2 => r.u01() * 0.3,
            3 => {
                if r.next() % 10 != 0 {
                    0.0
                } else {
                    (r.u01() * 2.0 - 1.0) * 0.1
                }
            }
            4 => (r.u01() * 2.0 - 1.0) * [1e-20f32, 1e-14, 1e-8, 1.0][i / N],
            5 => {
                if i % 32 == 0 {
                    k = r.u01() * 2.0 - 1.0;
                }
                if i / N == 3 { 0.0 } else { k }
            }
            6 => (r.u01() * 2.0 - 1.0) * 1000.0,
            7 => -r.u01() * 0.5,
            _ => {
                let (a, b, cc, d) = (r.u01(), r.u01(), r.u01(), r.u01());
                (a + b + cc + d - 2.0) * 0.01 + 0.03
            }
        };
        x.push(v);
    }
    x
}

fn gen_imatrix() -> Vec<f32> {
    let mut r = Rng(7);
    (0..N)
        .map(|i| {
            let mut v = r.u01() * 2.0;
            if i % 17 == 0 {
                v = 0.0;
            }
            if i % 97 == 0 {
                v = 50.0;
            }
            v
        })
        .collect()
}

fn ty(name: &str) -> GgmlType {
    (0..64).filter_map(|id| GgmlType::from_id(id).ok()).find(|t| t.name() == name).unwrap_or_else(|| panic!("{name}"))
}

/// With KING_QUANTGOLD_DUMP set, the index of the first byte that differs from ggml's output.
fn first_diff(file: &str, got: &[u8]) -> String {
    let Ok(dir) = std::env::var("KING_QUANTGOLD_DUMP") else { return "set KING_QUANTGOLD_DUMP for details".into() };
    let want = std::fs::read(format!("{dir}/{file}")).unwrap();
    match got.iter().zip(&want).position(|(a, b)| a != b) {
        Some(i) => format!("first diff at byte {i}: got {:#04x} want {:#04x}", got[i], want[i]),
        None => format!("same prefix, lengths {} vs {}", got.len(), want.len()),
    }
}

#[test]
fn quantize_and_dequantize_match_ggml() {
    let gold = include_str!("quantize_gold.txt");
    let w = gen_imatrix();
    let mut bad = Vec::new();
    let mut n_checked = 0;
    for line in gold.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "Q" => {
                let (case, t, im) = (f[1].parse::<u64>().unwrap(), ty(f[2]), f[3] == "1");
                let want = u64::from_str_radix(f[4], 16).unwrap();
                let x = gen_case(case);
                let rb = t.row_bytes(N);
                let mut out = vec![0u8; rb * ROWS];
                for r in 0..ROWS {
                    quantize_row(t, &x[r * N..(r + 1) * N], &mut out[r * rb..(r + 1) * rb], im.then_some(&w[..])).unwrap();
                }
                if fnv(&out) != want {
                    bad.push(format!("{line}: {}", first_diff(&format!("{}_{}_{}.bin", f[1], f[2], f[3]), &out)));
                }
            }
            "D" => {
                let t = ty(f[1]);
                let want = u64::from_str_radix(f[2], 16).unwrap();
                let mut r = Rng(5000 + t as u64);
                let (blk, ts) = (t.block_size(), t.type_size());
                let nblocks = if blk == 1 { 4096 } else { 64 };
                let halfs: &[usize] = match t {
                    GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
                    GgmlType::Q2K => &[80, 82],
                    GgmlType::Q3K => &[108],
                    GgmlType::Q6K => &[208],
                    GgmlType::BF16 | GgmlType::IQ1M => &[],
                    _ => &[0],
                };
                let mut src = vec![0u8; nblocks * ts];
                for b in src.chunks_exact_mut(ts) {
                    if t == GgmlType::F16 {
                        b.copy_from_slice(&r.sane_half().to_le_bytes());
                        continue;
                    }
                    for v in b.iter_mut() {
                        *v = (r.next() & 0xff) as u8;
                    }
                    for &o in halfs {
                        b[o..o + 2].copy_from_slice(&r.sane_half().to_le_bytes());
                    }
                    if t == GgmlType::IQ1M {
                        // the f16 scale of IQ1_M is the top nibbles of the four u16 at 48
                        let h = r.sane_half();
                        for k in 0..4 {
                            let o = 48 + 2 * k;
                            let sc = u16::from_le_bytes([b[o], b[o + 1]]) & 0x0fff | ((h >> (4 * k)) & 0xf) << 12;
                            b[o..o + 2].copy_from_slice(&sc.to_le_bytes());
                        }
                    }
                }
                let mut y = vec![0f32; nblocks * blk];
                dequant_row(t, &src, &mut y).unwrap();
                let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
                if fnv(&bytes) != want {
                    bad.push(format!("{line}: {}", first_diff(&format!("deq_{}.bin", f[1]), &bytes)));
                }
            }
            _ => panic!("bad gold line {line}"),
        }
        n_checked += 1;
    }
    assert_eq!(n_checked, 9 * 8 * 2 + 21);
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}
