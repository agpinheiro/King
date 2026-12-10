//! GGUF v3 writer, laid out as llama.cpp writes it: header (metadata, tensor table) padded to
//! the alignment, then each tensor's bytes padded to the alignment. The caller builds the header
//! here and streams the tensor bytes itself, each followed by `padding(nbytes, alignment)` zeros.

use crate::{Error, GgmlType, Result, Value, tensor_nbytes};

/// A tensor of the output table.
#[derive(Debug, Clone)]
pub struct TensorOut {
    pub name: String,
    pub ty: GgmlType,
    /// ggml order: ne0 first.
    pub shape: Vec<u64>,
}

pub struct Header {
    pub bytes: Vec<u8>,
    /// Size in bytes of each tensor (table order).
    pub nbytes: Vec<u64>,
    /// Absolute offset of each tensor in the file.
    pub offsets: Vec<u64>,
    /// Length of the whole file once every tensor and its padding is written.
    pub file_len: u64,
}

pub fn padding(n: u64, alignment: u64) -> u64 {
    n.div_ceil(alignment) * alignment - n
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn type_id(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Arr(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &Value) -> Result<()> {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::Str(s) => put_str(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Arr(a) => {
            // the element type comes from the elements, so an empty array has none
            let et = type_id(a.first().ok_or_else(|| Error("cannot encode an empty array".into()))?);
            if a.iter().any(|e| type_id(e) != et) {
                return Err(Error("array elements of mixed types".into()));
            }
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for e in a {
                put_value(out, e)?;
            }
        }
    }
    Ok(())
}

/// One encoded metadata entry (key, type, value).
pub fn kv(key: &str, v: &Value) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    put_str(&mut out, key);
    out.extend_from_slice(&type_id(v).to_le_bytes());
    put_value(&mut out, v)?;
    Ok(out)
}

/// The header of a GGUF holding `kvs` (encoded entries, see [`kv`] and `Gguf::metadata_raw`)
/// and `tensors` in that order. `alignment` must match the `general.alignment` entry, if any.
pub fn header(kvs: &[Vec<u8>], tensors: &[TensorOut], alignment: u64) -> Result<Header> {
    if alignment == 0 {
        return Err(Error("alignment 0".into()));
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for e in kvs {
        b.extend_from_slice(e);
    }
    let mut rel = 0u64;
    let mut rels = Vec::with_capacity(tensors.len());
    let mut nbytes = Vec::with_capacity(tensors.len());
    for t in tensors {
        if !(1..=4).contains(&t.shape.len()) || t.shape.contains(&0) {
            return Err(Error(format!("tensor {}: bad shape {:?}", t.name, t.shape)));
        }
        let n = tensor_nbytes(t.ty, &t.shape)
            .map_err(|e| Error(format!("tensor {}: {e}", t.name)))?
            .ok_or_else(|| Error(format!("tensor {}: type {:?} has no known size", t.name, t.ty)))?;
        put_str(&mut b, &t.name);
        b.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for d in &t.shape {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.ty.id().to_le_bytes());
        b.extend_from_slice(&rel.to_le_bytes());
        rels.push(rel);
        nbytes.push(n);
        rel += n + padding(n, alignment);
    }
    b.resize(b.len() + padding(b.len() as u64, alignment) as usize, 0);
    let start = b.len() as u64;
    Ok(Header { offsets: rels.iter().map(|r| start + r).collect(), nbytes, file_len: start + rel, bytes: b })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gguf;

    #[test]
    fn written_file_reads_back() {
        let dir = std::env::temp_dir().join(format!("king-gguf-write-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let kvs = vec![
            kv("general.architecture", &Value::Str("qwen4exp".into())).unwrap(),
            kv("a.arr", &Value::Arr(vec![Value::I32(1), Value::I32(-2)])).unwrap(),
            kv("general.alignment", &Value::U32(64)).unwrap(),
        ];
        let ts = vec![
            TensorOut { name: "x".into(), ty: GgmlType::F32, shape: vec![3] },
            TensorOut { name: "q".into(), ty: GgmlType::Q8_0, shape: vec![32, 2] },
        ];
        let h = header(&kvs, &ts, 64).unwrap();
        assert_eq!(h.offsets[0] % 64, 0);
        assert_eq!(h.offsets[1], h.offsets[0] + 64);
        let mut f = h.bytes.clone();
        for (i, n) in h.nbytes.iter().enumerate() {
            f.extend((0..*n).map(|k| (k as u8).wrapping_add(i as u8)));
            f.resize(f.len() + padding(*n, 64) as usize, 0);
        }
        assert_eq!(f.len() as u64, h.file_len);
        let p = dir.join("w.gguf");
        std::fs::write(&p, &f).unwrap();
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.alignment(), 64);
        assert_eq!(g.metadata()["a.arr"], Value::Arr(vec![Value::I32(1), Value::I32(-2)]));
        let raw: Vec<_> = g.metadata_raw().map(|(_, b)| b.to_vec()).collect();
        assert_eq!(raw, kvs);
        let q = g.tensor("q").unwrap();
        assert_eq!(q.data.len(), 68);
        assert_eq!(q.data[1], 1 + 1);
        assert!(kv("e", &Value::Arr(vec![])).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
