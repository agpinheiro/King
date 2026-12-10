use king_quant::{dequant_row, dot_row, GgmlType, QuantError};
use std::path::PathBuf;

fn load(name: &str) -> (Vec<u8>, Vec<f32>) {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let q = std::fs::read(d.join(format!("{name}.q"))).unwrap();
    let f = std::fs::read(d.join(format!("{name}.f32"))).unwrap();
    (q, f.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

// (fixture, type, row length n)
const CASES: [(&str, GgmlType, usize); 9] = [
    ("q5_k", GgmlType::Q5K, 2048),
    ("q8_0", GgmlType::Q8_0, 4096),
    ("q6_k", GgmlType::Q6K, 256),
    ("q4_k", GgmlType::Q4K, 512),
    ("iq4_xs", GgmlType::IQ4XS, 2048),
    ("iq4_nl", GgmlType::IQ4NL, 128),
    ("bf16", GgmlType::BF16, 2048),
    ("f16", GgmlType::F16, 4),
    ("f32", GgmlType::F32, 4),
];

#[test]
fn rows_match_gguf_py_bit_exact() {
    for (name, ty, n) in CASES {
        let (q, want) = load(name);
        let rb = ty.row_bytes(n);
        assert_eq!(q.len() % rb, 0, "{name}");
        for (r, src) in q.chunks_exact(rb).enumerate() {
            let mut got = vec![0f32; n];
            dequant_row(ty, src, &mut got).unwrap();
            for (i, (g, w)) in got.iter().zip(&want[r * n..(r + 1) * n]).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{name} row {r} elem {i}: {g} vs {w}");
            }
        }
    }
}

#[test]
fn dot_matches_dequant() {
    let (q, want) = load("q6_k");
    let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
    let exact: f64 = want[..256].iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
    assert_eq!(dot_row(GgmlType::Q6K, &q[..210], &x).unwrap(), exact as f32);
}

#[test]
fn length_validation() {
    let mut d = vec![0f32; 256];
    assert_eq!(
        dequant_row(GgmlType::Q4K, &[0; 143], &mut d),
        Err(QuantError::BadSrcLen { ty: GgmlType::Q4K, want: 144, got: 143 })
    );
    assert_eq!(dequant_row(GgmlType::Q8_0, &[0; 34], &mut d[..31]), Err(QuantError::BadElems { ty: GgmlType::Q8_0, n: 31 }));
    assert!(dequant_row(GgmlType::IQ4XS, &[0; 136], &mut d).is_ok());
    assert_eq!(GgmlType::from_id(23), Ok(GgmlType::IQ4XS));
    assert_eq!(GgmlType::from_id(2), Ok(GgmlType::Q4_0));
    assert_eq!(GgmlType::from_id(16), Ok(GgmlType::IQ2XXS));
    assert_eq!(GgmlType::from_id(24), Err(QuantError::UnknownType(24)));
}
