//! Leitor minimo de .npy (v1-v3, little-endian, C-order) para os dumps do tools/golden.
//! f32 e f16 viram f32; i32 vira f32 exato (ids de expert/top-k cabem em 2^24).

pub struct Array { pub shape: Vec<usize>, pub data: Vec<f32>, pub dtype: String }

pub fn read(path: &str) -> Result<Array, String> {
    parse(&std::fs::read(path).map_err(|e| e.to_string())?)
}

pub fn parse(b: &[u8]) -> Result<Array, String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" { return Err("nao e .npy".into()); }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 if b.len() >= 12 => (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12),
        v => return Err(format!("versao npy {v}")),
    };
    let header = std::str::from_utf8(b.get(start..start + hlen).ok_or("header truncado")?).map_err(|e| e.to_string())?;
    let field = |k: &str| header.split(&format!("'{k}':")).nth(1).map(str::trim).ok_or(format!("sem '{k}'"));
    let dtype = field("descr")?.split('\'').nth(1).ok_or("descr")?.to_string();
    if field("fortran_order")?.starts_with("True") { return Err("fortran_order".into()); }
    let sh = field("shape")?;
    let sh = &sh[sh.find('(').ok_or("shape")? + 1..sh.find(')').ok_or("shape")?];
    let shape: Vec<usize> = sh.split(',').map(str::trim).filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("shape '{s}'"))).collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let body = &b[start + hlen..];
    let esz = match dtype.as_str() { "<f4" | "<i4" => 4, "<f2" => 2, d => return Err(format!("dtype {d}")) };
    if body.len() != n * esz { return Err(format!("corpo {} bytes, esperado {}", body.len(), n * esz)); }
    let data = match dtype.as_str() {
        "<f4" => body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "<i4" => body.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        _ => {
            let mut v = vec![0f32; n];
            king_quant::dequant_row(king_quant::GgmlType::F16, body, &mut v).map_err(|e| e.to_string())?;
            v
        }
    };
    Ok(Array { shape, data, dtype })
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_v1_f32() {
        let h = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let mut h = h.to_string();
        while (10 + h.len() + 1) % 64 != 0 { h.push(' '); }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((h.len() as u16).to_le_bytes());
        b.extend(h.as_bytes());
        for i in 0..6 { b.extend((i as f32).to_le_bytes()); }
        let a = super::parse(&b).unwrap();
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.data, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(super::parse(&b[..b.len() - 1]).is_err());
    }
}
