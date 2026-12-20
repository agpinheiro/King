//! GGUF v3 reader: metadata, tensor table, mmap'd (possibly split) tensor data, qwen4exp / muse-glimmer / dflash hparams.
//! Every offset and length read from the file is checked against the file size.

macro_rules! err { ($($t:tt)*) => { Error(format!($($t)*)) } }

mod hparams;
pub use hparams::{DflashHparams, MuseHparams, Qwen4Hparams, MUSE_POST_NORM_EPS};
pub mod write;

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

const MAX_STR: u64 = 1 << 26;
const MAX_DEPTH: u32 = 4;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Any integer type holding a non-negative value.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4XS,
    IQ4NL,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ1S,
    IQ1M,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            30 => Self::BF16,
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
            23 => Self::IQ4XS,
            20 => Self::IQ4NL,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            22 => Self::IQ2S,
            18 => Self::IQ3XXS,
            21 => Self::IQ3S,
            19 => Self::IQ1S,
            29 => Self::IQ1M,
            n => Self::Unknown(n),
        }
    }
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::BF16 => 30,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::IQ4XS => 23,
            Self::IQ4NL => 20,
            Self::IQ2XXS => 16,
            Self::IQ2XS => 17,
            Self::IQ2S => 22,
            Self::IQ3XXS => 18,
            Self::IQ3S => 21,
            Self::IQ1S => 19,
            Self::IQ1M => 29,
            Self::Unknown(n) => n,
        }
    }
    /// (elements per block, bytes per block); None for types this crate has no size for.
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::IQ4NL => (32, 18),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::IQ4XS => (256, 136),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ2S => (256, 82),
            Self::IQ3XXS => (256, 98),
            Self::IQ3S => (256, 110),
            Self::IQ1S => (256, 50),
            Self::IQ1M => (256, 56),
            Self::Unknown(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub ty: GgmlType,
    /// ggml order: ne0 (contiguous) first.
    pub shape: Vec<u64>,
    /// Absolute byte offset in its shard file (same as gguf-py `data_offset`).
    pub offset: u64,
    /// None when the type is unknown to this crate.
    pub nbytes: Option<u64>,
    /// Index into the shard list (0 = first shard).
    pub shard: usize,
}

pub struct TensorRef<'a> {
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn remaining(&self) -> u64 {
        (self.b.len() - self.p) as u64
    }
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(err!("truncated: need {n} bytes at offset {}, file has {}", self.p, self.b.len()));
        }
        let s = &self.b[self.p..self.p + n as usize];
        self.p += n as usize;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N as u64)?.try_into().unwrap())
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.arr::<1>()?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.arr()?)) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.arr()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.arr()?)) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STR {
            return Err(err!("string length {n} exceeds cap"));
        }
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| err!("invalid utf-8 string"))
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => match self.u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return Err(err!("invalid bool byte {b}")),
            },
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= MAX_DEPTH {
                    return Err(err!("arrays nested deeper than {MAX_DEPTH}"));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // every element is at least one byte, so this bounds the allocation
                if n > self.remaining() {
                    return Err(err!("array length {n} exceeds remaining {} bytes", self.remaining()));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            t => return Err(err!("unknown metadata value type {t}")),
        })
    }
}

struct Parsed {
    meta: HashMap<String, Value>,
    /// (key, byte range of the whole encoded entry), in file order.
    kv_raw: Vec<(String, std::ops::Range<usize>)>,
    tensors: Vec<TensorInfo>,
    alignment: u64,
}

fn tensor_nbytes(ty: GgmlType, shape: &[u64]) -> Result<Option<u64>> {
    let Some((blck, tsize)) = ty.block() else { return Ok(None) };
    if shape[0] % blck != 0 {
        return Err(err!("ne0 {} not a multiple of block size {blck}", shape[0]));
    }
    let mut n = shape[0] / blck;
    for &d in &shape[1..] {
        n = n.checked_mul(d).ok_or_else(|| err!("tensor size overflow"))?;
    }
    n.checked_mul(tsize).map(Some).ok_or_else(|| err!("tensor size overflow"))
}

fn parse(b: &[u8], shard: usize) -> Result<Parsed> {
    let mut c = Cur { b, p: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(err!("bad magic"));
    }
    let ver = c.u32()?;
    if ver != 3 {
        return Err(err!("unsupported GGUF version {ver} (want 3)"));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    // minimal encoded sizes: kv = 8 (key len) + 4 (type) + 1; tensor = 8 + 4 + 8 + 4 + 8
    if n_kv > c.remaining() / 13 || n_tensors > c.remaining() / 32 {
        return Err(err!("header counts ({n_kv} kv, {n_tensors} tensors) exceed file size"));
    }
    let mut meta = HashMap::new();
    let mut kv_raw = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let start = c.p;
        let key = c.string()?;
        let ty = c.u32()?;
        let v = c.value(ty, 0).map_err(|e| err!("key {key}: {e}"))?;
        kv_raw.push((key.clone(), start..c.p));
        if meta.insert(key.clone(), v).is_some() {
            return Err(err!("duplicate metadata key {key}"));
        }
    }
    let alignment = match meta.get("general.alignment") {
        None => 32,
        Some(v) => v.as_u64().filter(|&a| a > 0).ok_or_else(|| err!("bad general.alignment"))?,
    };
    let mut raw = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()?;
        if !(1..=4).contains(&nd) {
            return Err(err!("tensor {name}: n_dims {nd} not in 1..=4"));
        }
        let mut shape = Vec::new();
        for _ in 0..nd {
            let d = c.u64()?;
            if d == 0 {
                return Err(err!("tensor {name}: zero dimension"));
            }
            shape.push(d);
        }
        let ty = GgmlType::from_id(c.u32()?);
        let rel = c.u64()?;
        if rel % alignment != 0 {
            return Err(err!("tensor {name}: offset {rel} not aligned to {alignment}"));
        }
        if !seen.insert(name.clone()) {
            return Err(err!("duplicate tensor {name}"));
        }
        raw.push((name, ty, shape, rel));
    }
    let data_start = (c.p as u64).div_ceil(alignment) * alignment;
    if data_start > b.len() as u64 {
        return Err(err!("data section starts at {data_start}, past end of file ({})", b.len()));
    }
    let mut tensors = Vec::with_capacity(raw.len());
    for (name, ty, shape, rel) in raw {
        let nbytes = tensor_nbytes(ty, &shape).map_err(|e| err!("tensor {name}: {e}"))?;
        let offset = data_start.checked_add(rel).ok_or_else(|| err!("tensor {name}: offset overflow"))?;
        let end = offset.checked_add(nbytes.unwrap_or(0)).ok_or_else(|| err!("tensor {name}: size overflow"))?;
        if end > b.len() as u64 {
            return Err(err!("tensor {name}: bytes {offset}..{end} past end of file ({})", b.len()));
        }
        tensors.push(TensorInfo { name, ty, shape, offset, nbytes, shard });
    }
    Ok(Parsed { meta, kv_raw, tensors, alignment })
}

/// `foo-00001-of-00002.gguf` -> Some((prefix "foo", total 2)); the shard number must be 1.
fn split_pattern(path: &Path) -> Option<(String, u32)> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (prefix, no) = head.rsplit_once('-')?;
    if no.len() != 5 || total.len() != 5 || no.parse::<u32>().ok()? != 1 {
        return None;
    }
    Some((prefix.to_string(), total.parse().ok()?))
}

pub struct Gguf {
    shards: Vec<memmap2::Mmap>,
    paths: Vec<PathBuf>,
    meta: HashMap<String, Value>,
    kv_raw: Vec<(String, std::ops::Range<usize>)>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    alignment: u64,
}

impl Gguf {
    /// Opens the first shard and any siblings (`split.count`), merging their tensor tables.
    pub fn open(first: impl AsRef<Path>) -> Result<Gguf> {
        let first = first.as_ref();
        let (m0, p0) = map(first)?;
        let count = match p0.meta.get("split.count") {
            None => 1,
            Some(v) => v.as_u64().filter(|&n| (1..=4096).contains(&n)).ok_or_else(|| err!("bad split.count"))? as u32,
        };
        if let Some(no) = p0.meta.get("split.no") {
            if no.as_u64() != Some(0) {
                return Err(err!("{}: split.no is {no:?}, open shard 1 (split.no 0)", first.display()));
            }
        }
        let mut paths: Vec<PathBuf> = vec![first.to_path_buf()];
        if count > 1 {
            let (prefix, total) = split_pattern(first)
                .ok_or_else(|| err!("split.count = {count} but filename is not <name>-00001-of-NNNNN.gguf"))?;
            if total != count {
                return Err(err!("filename says {total} shards, split.count says {count}"));
            }
            for i in 2..=count {
                paths.push(first.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")));
            }
        }
        let mut g = Gguf {
            shards: vec![m0],
            paths: paths.clone(),
            meta: p0.meta,
            kv_raw: p0.kv_raw,
            tensors: vec![],
            index: HashMap::new(),
            alignment: p0.alignment,
        };
        g.add_tensors(p0.tensors)?;
        for (i, p) in paths.iter().enumerate().skip(1) {
            let (m, pp) = map(p)?;
            if pp.meta.get("split.no").and_then(Value::as_u64) != Some(i as u64) {
                return Err(err!("{}: split.no does not match position {i}", p.display()));
            }
            if pp.meta.get("split.count").and_then(Value::as_u64) != Some(count as u64) {
                return Err(err!("{}: split.count mismatch", p.display()));
            }
            g.shards.push(m);
            let mut ts = pp.tensors;
            ts.iter_mut().for_each(|t| t.shard = i);
            g.add_tensors(ts)?;
        }
        if let Some(n) = g.meta.get("split.tensors.count").and_then(Value::as_u64) {
            if n != g.tensors.len() as u64 {
                return Err(err!("split.tensors.count = {n} but found {} tensors", g.tensors.len()));
            }
        }
        Ok(g)
    }

    fn add_tensors(&mut self, ts: Vec<TensorInfo>) -> Result<()> {
        for t in ts {
            if self.index.insert(t.name.clone(), self.tensors.len()).is_some() {
                return Err(err!("tensor {} appears in more than one shard", t.name));
            }
            self.tensors.push(t);
        }
        Ok(())
    }

    pub fn alignment(&self) -> u64 { self.alignment }
    pub fn n_shards(&self) -> usize { self.shards.len() }
    pub fn shard_path(&self, i: usize) -> &Path { &self.paths[i] }
    /// Every byte of shard `i` (header included).
    pub fn shard_bytes(&self, i: usize) -> &[u8] { &self.shards[i] }
    /// The first shard's metadata entries in file order, each as its exact encoded bytes
    /// (key, type, value), ready to be written to another GGUF.
    pub fn metadata_raw(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.kv_raw.iter().map(|(k, r)| (k.as_str(), &self.shards[0][r.clone()]))
    }
    /// Metadata of the first shard.
    pub fn metadata(&self) -> &HashMap<String, Value> { &self.meta }
    pub fn tensors(&self) -> &[TensorInfo] { &self.tensors }
    pub fn info(&self, name: &str) -> Option<&TensorInfo> { self.index.get(name).map(|&i| &self.tensors[i]) }

    /// None if the tensor is absent or its type has no known size (use `info` to tell them apart).
    pub fn tensor(&self, name: &str) -> Option<TensorRef<'_>> {
        let info = self.info(name)?;
        let n = info.nbytes?;
        // bounds were verified in `parse`
        let data = &self.shards[info.shard][info.offset as usize..(info.offset + n) as usize];
        Some(TensorRef { info, data })
    }

    pub fn hparams(&self) -> Result<Qwen4Hparams> {
        Qwen4Hparams::from_metadata(&self.meta)
    }

    pub fn muse_hparams(&self) -> Result<MuseHparams> {
        MuseHparams::from_metadata(&self.meta)
    }

    pub fn dflash_hparams(&self) -> Result<DflashHparams> {
        DflashHparams::from_metadata(&self.meta)
    }
}

fn map(path: &Path) -> Result<(memmap2::Mmap, Parsed)> {
    let f = File::open(path).map_err(|e| err!("{}: {e}", path.display()))?;
    // SAFETY: read-only map; the file must not be truncated by others while mapped.
    let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| err!("{}: mmap: {e}", path.display()))?;
    let p = parse(&m, 0).map_err(|e| err!("{}: {e}", path.display()))?;
    Ok((m, p))
}

#[cfg(test)]
mod tests;
