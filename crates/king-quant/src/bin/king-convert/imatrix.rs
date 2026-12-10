//! Importance matrix files, read as llama-quantize reads them (common/imatrix-loader.cpp and
//! load_imatrix in tools/quantize/quantize.cpp): the GGUF of recent llama-imatrix
//! (`<name>.in_sum2` + `<name>.counts`, values = sums / count per matrix, 1 where count is 0)
//! and the legacy .dat (values = sums / ncall).

use std::collections::HashMap;
use std::path::Path;

/// tensor name -> weights (ne0 per expert, experts one after another).
pub type Imatrix = HashMap<String, Vec<f32>>;

pub struct Loaded {
    pub values: Imatrix,
    /// datasets and chunk count, for the report.
    pub datasets: Vec<String>,
    pub chunks: u64,
}

pub fn load(path: &Path) -> Result<Loaded, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let l = if bytes.starts_with(b"GGUF") { load_gguf(path)? } else { load_legacy(&bytes).map_err(|e| format!("{}: {e}", path.display()))? };
    for (name, v) in &l.values {
        if let Some(x) = v.iter().find(|x| !x.is_finite()) {
            return Err(format!("imatrix contains non-finite value {x} for {name}"));
        }
    }
    Ok(l)
}

fn load_gguf(path: &Path) -> Result<Loaded, String> {
    let g = king_gguf::Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let m = g.metadata();
    for k in ["imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size"] {
        if !m.contains_key(k) {
            return Err(format!("{}: missing imatrix metadata ({k})", path.display()));
        }
    }
    let datasets = m["imatrix.datasets"].as_arr().unwrap_or(&[]).iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let chunks = m["imatrix.chunk_count"].as_u64().unwrap_or(0);
    let f32s = |name: &str| -> Result<Option<Vec<f32>>, String> {
        let Some(info) = g.info(name) else { return Ok(None) };
        if info.ty != king_gguf::GgmlType::F32 {
            return Err(format!("{}: {name} must be F32, is {:?}", path.display(), info.ty));
        }
        let t = g.tensor(name).unwrap();
        Ok(Some(t.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
    };
    let mut values = HashMap::new();
    for t in g.tensors() {
        let Some(name) = t.name.strip_suffix(".in_sum2") else { continue };
        let sums = f32s(&t.name)?.unwrap();
        let counts = f32s(&format!("{name}.counts"))?.ok_or_else(|| format!("{}: mismatched sums and counts for {name}", path.display()))?;
        if let Some(act) = f32s(&format!("{name}.in_sum"))? {
            if act.len() != sums.len() {
                return Err(format!("{}: mismatched sums and counts for {name}", path.display()));
            }
        }
        if counts.is_empty() {
            eprintln!("imatrix: no counts for entry '{name}', skipping");
            continue;
        }
        if sums.is_empty() {
            continue;
        }
        values.insert(name.to_string(), from_sums(&sums, &counts));
    }
    for t in g.tensors() {
        if let Some(name) = t.name.strip_suffix(".counts") {
            if g.info(&format!("{name}.in_sum2")).is_none() {
                return Err(format!("{}: mismatched sums and counts for {name}", path.display()));
            }
        }
    }
    Ok(Loaded { values, datasets, chunks })
}

/// values[j*ne0 + i] = sums[j*ne0 + i] / count_j, 1 where count_j is 0 (counts rounded like lround).
fn from_sums(sums: &[f32], counts: &[f32]) -> Vec<f32> {
    let ne0 = sums.len() / counts.len();
    let mut v = vec![0f32; sums.len()];
    for (j, &c) in counts.iter().enumerate() {
        let count = c.round() as i64 as f32;
        for i in 0..ne0 {
            v[j * ne0 + i] = if count > 0.0 { sums[j * ne0 + i] / count } else { 1.0 };
        }
    }
    v
}

fn load_legacy(b: &[u8]) -> Result<Loaded, String> {
    let mut p = 0usize;
    let i32_at = |p: &mut usize| -> Result<i32, String> {
        let v = b.get(*p..*p + 4).ok_or("truncated legacy imatrix")?;
        *p += 4;
        Ok(i32::from_le_bytes(v.try_into().unwrap()))
    };
    let n_entries = i32_at(&mut p)?;
    if n_entries < 1 {
        return Err("no data in legacy imatrix".into());
    }
    let mut values = HashMap::new();
    for e in 0..n_entries {
        let len = i32_at(&mut p)?;
        let name = b.get(p..p + len.max(0) as usize).ok_or(format!("failed reading name for entry {}", e + 1))?;
        p += len as usize;
        // the C++ reader stops the name at the first NUL
        let name = String::from_utf8_lossy(name.split(|&c| c == 0).next().unwrap()).into_owned();
        let ncall = i32_at(&mut p)?;
        let nval = i32_at(&mut p)?;
        if nval < 1 {
            return Err(format!("failed reading number of values for entry {e}"));
        }
        let raw = b.get(p..p + 4 * nval as usize).ok_or(format!("failed reading data for entry {e}"))?;
        p += 4 * nval as usize;
        let sums = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
        let v = if ncall > 0 { sums.map(|s| s / ncall as f32).collect() } else { sums.collect() };
        values.insert(name, v);
    }
    // optional trailer: chunk count, dataset name
    let mut chunks = 0;
    let mut datasets = Vec::new();
    if let Ok(n) = i32_at(&mut p) {
        chunks = n.max(0) as u64;
        if let Ok(len) = i32_at(&mut p) {
            if len > 0 {
                if let Some(d) = b.get(p..p + len as usize) {
                    datasets.push(String::from_utf8_lossy(d).into_owned());
                }
            }
        }
    }
    Ok(Loaded { values, datasets, chunks })
}

/// The weights for a tensor of shape `shape` (ne0 first), as llama-quantize checks them: one
/// row of ne0 per expert (ne2*ne3 of them). None when the file has no entry; an error when the
/// size does not match, except for token_embd, which is then quantized without.
pub fn for_tensor<'a>(im: &'a Imatrix, name: &str, shape: &[u64]) -> Result<Option<&'a [f32]>, String> {
    let Some(v) = im.get(name) else { return Ok(None) };
    let want: u64 = shape[0] * shape.get(2).unwrap_or(&1) * shape.get(3).unwrap_or(&1);
    if v.len() as u64 == want {
        return Ok(Some(v));
    }
    if name.starts_with("token_embd.") {
        return Ok(None);
    }
    Err(format!("imatrix size {} is different from tensor size {want} for {name}", v.len()))
}

/// Weights of row `row` (over all experts) of a tensor with `ne0` x `ne1` rows per expert.
pub fn row_weights(w: &[f32], row: u64, ne0: u64, ne1: u64) -> &[f32] {
    let e = (row / ne1 * ne0) as usize;
    &w[e..e + ne0 as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use king_gguf::Value;
    use king_gguf::write::{TensorOut, header, kv, padding};

    #[test]
    fn legacy_divides_by_ncall() {
        let mut b = Vec::new();
        b.extend_from_slice(&2i32.to_le_bytes());
        for (name, ncall, vals) in [("a.weight", 4i32, vec![2f32, 6.0]), ("b.weight", 0, vec![3f32])] {
            b.extend_from_slice(&(name.len() as i32).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&ncall.to_le_bytes());
            b.extend_from_slice(&(vals.len() as i32).to_le_bytes());
            vals.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        }
        b.extend_from_slice(&7i32.to_le_bytes());
        b.extend_from_slice(&3i32.to_le_bytes());
        b.extend_from_slice(b"wik");
        let l = load_legacy(&b).unwrap();
        assert_eq!(l.values["a.weight"], vec![0.5, 1.5]);
        assert_eq!(l.values["b.weight"], vec![3.0]);
        assert_eq!((l.chunks, l.datasets.clone()), (7, vec!["wik".to_string()]));
        assert!(load_legacy(&b[..b.len() - 20]).is_err());
    }

    #[test]
    fn gguf_divides_per_matrix() {
        let kvs = vec![
            kv("imatrix.datasets", &Value::Arr(vec![Value::Str("d.txt".into())])).unwrap(),
            kv("imatrix.chunk_count", &Value::U32(3)).unwrap(),
            kv("imatrix.chunk_size", &Value::U32(512)).unwrap(),
        ];
        let ts = vec![
            TensorOut { name: "x.weight.in_sum2".into(), ty: king_gguf::GgmlType::F32, shape: vec![2, 2] },
            TensorOut { name: "x.weight.counts".into(), ty: king_gguf::GgmlType::F32, shape: vec![1, 2] },
        ];
        let h = header(&kvs, &ts, 32).unwrap();
        let mut f = h.bytes.clone();
        for (data, n) in [(vec![4f32, 8.0, 5.0, 5.0], h.nbytes[0]), (vec![2f32, 0.0], h.nbytes[1])] {
            data.iter().for_each(|v| f.extend_from_slice(&v.to_le_bytes()));
            f.resize(f.len() + padding(n, 32) as usize, 0);
        }
        let dir = std::env::temp_dir().join(format!("king-convert-im-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("im.gguf");
        std::fs::write(&p, &f).unwrap();
        let l = load(&p).unwrap();
        assert_eq!(l.values["x.weight"], vec![2.0, 4.0, 1.0, 1.0]);
        assert_eq!(l.chunks, 3);
        // a 3D tensor: one ne0 row per expert
        let w = for_tensor(&l.values, "x.weight", &[2, 5, 2]).unwrap().unwrap();
        assert_eq!(row_weights(w, 4, 2, 5), &[2.0, 4.0]);
        assert_eq!(row_weights(w, 5, 2, 5), &[1.0, 1.0]);
        assert!(for_tensor(&l.values, "x.weight", &[3, 5]).is_err());
        assert!(for_tensor(&l.values, "y.weight", &[4, 5]).unwrap().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }
}
