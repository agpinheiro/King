//! king-convert: rewrites any qwen4exp GGUF with exactly the tensor types the King Engine
//! runs (the layout of Qwen4-35B-A3B-UD-IQ4_XS, `king_types.txt`). A tensor already in its
//! target type is copied byte for byte; the others are dequantized and quantized again with
//! the llama.cpp quantizers (bit-exact port in king-quant), optionally with an imatrix.
//! Output: two shards like the reference, 1 = weights, 2 = the PLE table. See docs/convert.md.

mod imatrix;

use king_gguf::write::{self, TensorOut, kv};
use king_gguf::{GgmlType as G, Gguf, TensorInfo, Value};
use king_quant::GgmlType as Q;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const TABLE: &str = include_str!("king_types.txt");
const N_SHARDS: usize = 2;
/// llama.cpp LLAMA_FTYPE_MOSTLY_IQ4_XS, what the reference file says.
const FILE_TYPE: u32 = 30;

const USAGE: &str = "usage: king-convert INPUT.gguf OUTPUT [--imatrix FILE] [--threads N] [--dry-run] [--force] [--no-link]

  INPUT    a qwen4exp GGUF (the first shard, <name>-00001-of-0000N.gguf, if split)
  OUTPUT   <name>-00001-of-00002.gguf, or an existing directory (writes <input name>-KING-0000k-of-00002.gguf)
  --imatrix FILE  importance matrix (GGUF from llama-imatrix or legacy .dat), used as llama-quantize uses it
  --threads N     worker threads (default: all cores)
  --dry-run       show the plan and sizes, write nothing
  --force         overwrite existing output files
  --no-link       write every shard, even one identical to an input shard (default: hard link it)";

struct Target {
    ty: G,
    shape: Vec<u64>,
    shard: usize,
}

fn type_by_name(s: &str) -> Option<G> {
    Some(match s {
        "F32" => G::F32,
        "F16" => G::F16,
        "BF16" => G::BF16,
        "Q8_0" => G::Q8_0,
        "Q4_K" => G::Q4K,
        "Q5_K" => G::Q5K,
        "Q6_K" => G::Q6K,
        "IQ4_XS" => G::IQ4XS,
        "IQ4_NL" => G::IQ4NL,
        _ => return None,
    })
}

fn type_name(t: G) -> String {
    match Q::from_id(t.id()) {
        Ok(q) => q.name().to_string(),
        Err(_) => format!("ggml type {}", t.id()),
    }
}

/// The embedded King Engine table, in reference order.
fn table() -> Vec<(String, Target)> {
    TABLE
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            let ty = type_by_name(f[1]).unwrap_or_else(|| panic!("king_types.txt: type {}", f[1]));
            let shape = f[2].split(',').map(|d| d.parse().unwrap()).collect();
            let shard = f[3].parse::<usize>().unwrap() - 1;
            (f[0].to_string(), Target { ty, shape, shard })
        })
        .collect()
}

/// What happens to one input tensor.
struct Item<'a> {
    src: &'a TensorInfo,
    dst: G,
    shard: usize,
    /// imatrix weights (all experts), only when requantizing.
    weights: Option<&'a [f32]>,
}

impl Item<'_> {
    fn copy(&self) -> bool {
        self.src.ty == self.dst
    }
}

/// K and IQ4 quantizers use importance weights; Q8_0 and the float types ignore them.
fn uses_weights(t: G) -> bool {
    matches!(t, G::Q4K | G::Q5K | G::Q6K | G::IQ4XS | G::IQ4NL)
}

struct Args {
    input: PathBuf,
    output: PathBuf,
    imatrix: Option<PathBuf>,
    threads: usize,
    dry_run: bool,
    force: bool,
    link: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut pos = Vec::new();
    let mut a = Args {
        input: PathBuf::new(),
        output: PathBuf::new(),
        imatrix: None,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        dry_run: false,
        force: false,
        link: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--imatrix" => a.imatrix = Some(it.next().ok_or("--imatrix needs a file")?.into()),
            "--threads" => {
                a.threads = it.next().and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("--threads needs a positive number")?
            }
            "--dry-run" => a.dry_run = true,
            "--force" => a.force = true,
            "--no-link" => a.link = false,
            "-h" | "--help" => return Err(String::new()),
            o if o.starts_with("--") => return Err(format!("unknown option {o}")),
            _ => pos.push(PathBuf::from(s)),
        }
    }
    if pos.len() != 2 {
        return Err("need INPUT and OUTPUT".into());
    }
    a.output = pos.pop().unwrap();
    a.input = pos.pop().unwrap();
    Ok(a)
}

/// Output shard paths from OUTPUT (see USAGE).
fn output_paths(input: &Path, output: &Path) -> Result<Vec<PathBuf>, String> {
    let suffix = format!("-00001-of-{N_SHARDS:05}.gguf");
    let (dir, prefix) = if output.is_dir() {
        let name = input.file_name().and_then(|s| s.to_str()).ok_or("bad input file name")?;
        let stem = name.strip_suffix(".gguf").unwrap_or(name);
        // drop -0000k-of-0000n from a split input
        let stem = match stem.rsplit_once("-of-") {
            Some((head, _)) if head.len() > 6 && head.as_bytes()[head.len() - 6] == b'-' => &head[..head.len() - 6],
            _ => stem,
        };
        (output.to_path_buf(), format!("{stem}-KING"))
    } else {
        let name = output.file_name().and_then(|s| s.to_str()).ok_or("bad output file name")?;
        let prefix = name.strip_suffix(&suffix).ok_or_else(|| {
            format!("OUTPUT must be an existing directory or end in {suffix} (King finds shard 2 by that name)")
        })?;
        (output.parent().map(Path::to_path_buf).unwrap_or_default(), prefix.to_string())
    };
    Ok((1..=N_SHARDS).map(|k| dir.join(format!("{prefix}-{k:05}-of-{N_SHARDS:05}.gguf"))).collect())
}

/// Peak memory of this process: (private bytes, working set incl. mapped file pages).
#[cfg(windows)]
fn peak_mem() -> Option<(u64, u64)> {
    #[repr(C)]
    #[derive(Default)]
    struct Pmc {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_nonpaged: usize,
        quota_nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(p: *mut std::ffi::c_void, c: *mut Pmc, cb: u32) -> i32;
    }
    let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
    // SAFETY: plain Win32 calls on our own process with a correctly sized struct.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some((c.peak_pagefile as u64, c.peak_working_set as u64))
}

#[cfg(not(windows))]
fn peak_mem() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |k: &str| s.lines().find(|l| l.starts_with(k))?.split_whitespace().nth(1)?.parse::<u64>().ok();
    Some((kb("VmData:")? * 1024, kb("VmHWM:")? * 1024))
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

struct Progress {
    total: u64,
    done: u64,
    t0: Instant,
    last: Instant,
}

impl Progress {
    fn add(&mut self, n: u64, msg: Option<String>) {
        self.done += n;
        let now = Instant::now();
        if msg.is_some() || now.duration_since(self.last).as_secs_f64() > 2.0 {
            self.last = now;
            let pct = 100.0 * self.done as f64 / self.total.max(1) as f64;
            let el = now.duration_since(self.t0).as_secs_f64();
            println!("[{pct:5.1}% {el:6.1}s] {}", msg.unwrap_or_else(|| format!("{:.2} GiB done", gib(self.done))));
        }
    }
}

/// Dequantizes and requantizes one tensor into `w`, `threads` rows at a time.
fn requant(g: &Gguf, it: &Item, threads: usize, w: &mut impl Write) -> Result<(), String> {
    let name = &it.src.name;
    let sq = Q::from_id(it.src.ty.id()).map_err(|_| format!("tensor {name}: input type {} is not supported", type_name(it.src.ty)))?;
    let dq = Q::from_id(it.dst.id()).unwrap();
    let src = g.tensor(name).ok_or_else(|| format!("tensor {name}: no data"))?.data;
    let shape = &it.src.shape;
    let ne0 = shape[0] as usize;
    let ne1 = *shape.get(1).unwrap_or(&1);
    let nrows: usize = shape[1..].iter().product::<u64>() as usize;
    if ne0 % dq.block_size() != 0 {
        return Err(format!("tensor {name}: ne0 {ne0} is not a multiple of the {} block size {}", dq.name(), dq.block_size()));
    }
    let (rs_src, rs_dst) = (sq.row_bytes(ne0), dq.row_bytes(ne0));
    if src.len() != rs_src * nrows {
        return Err(format!("tensor {name}: {} bytes, expected {}", src.len(), rs_src * nrows));
    }
    let slab = ((64usize << 20) / rs_dst).max(threads).min(nrows);
    let mut buf = vec![0u8; slab * rs_dst];
    for r0 in (0..nrows).step_by(slab) {
        let nr = slab.min(nrows - r0);
        let out = &mut buf[..nr * rs_dst];
        let per = nr.div_ceil(threads);
        let res: Vec<Result<(), String>> = std::thread::scope(|s| {
            let hs: Vec<_> = out
                .chunks_mut(per * rs_dst)
                .enumerate()
                .map(|(ci, oc)| {
                    s.spawn(move || -> Result<(), String> {
                        let mut f = vec![0f32; ne0];
                        for (k, orow) in oc.chunks_mut(rs_dst).enumerate() {
                            let r = r0 + ci * per + k;
                            king_quant::dequant_row(sq, &src[r * rs_src..(r + 1) * rs_src], &mut f).map_err(|e| e.to_string())?;
                            let qw = it.weights.map(|w| imatrix::row_weights(w, r as u64, ne0 as u64, ne1));
                            king_quant::quantize_row(dq, &f, orow, qw).map_err(|e| e.to_string())?;
                        }
                        Ok(())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("worker panicked".into()))).collect()
        });
        for r in res {
            r.map_err(|e| format!("tensor {name}: {e}"))?;
        }
        w.write_all(out).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_shard(
    g: &Gguf,
    path: &Path,
    h: &write::Header,
    items: &[&Item],
    align: u64,
    threads: usize,
    prog: &mut Progress,
) -> Result<(), String> {
    let tmp = path.with_extension("gguf.part");
    let f = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let mut w = BufWriter::with_capacity(8 << 20, f);
    let werr = |e: std::io::Error| format!("{}: {e}", tmp.display());
    w.write_all(&h.bytes).map_err(werr)?;
    let zeros = vec![0u8; align as usize];
    let mut n_copy = 0;
    for (it, &n) in items.iter().zip(&h.nbytes) {
        let t = Instant::now();
        if it.copy() {
            let data = g.tensor(&it.src.name).ok_or_else(|| format!("tensor {}: no data", it.src.name))?.data;
            for c in data.chunks(64 << 20) {
                w.write_all(c).map_err(werr)?;
                prog.add(c.len() as u64, None);
            }
            n_copy += 1;
        } else {
            requant(g, it, threads, &mut w)?;
            let im = if it.weights.is_some() { " (imatrix)" } else { "" };
            let msg = format!(
                "{} {} -> {}{im} {:.2}s",
                it.src.name,
                type_name(it.src.ty),
                type_name(it.dst),
                t.elapsed().as_secs_f64()
            );
            prog.add(n, Some(msg));
        }
        w.write_all(&zeros[..write::padding(n, align) as usize]).map_err(werr)?;
    }
    let f = w.into_inner().map_err(|e| format!("{}: {e}", tmp.display()))?;
    let len = f.metadata().map_err(werr)?.len();
    if len != h.file_len {
        return Err(format!("{}: wrote {len} bytes, expected {}", tmp.display(), h.file_len));
    }
    f.sync_all().map_err(werr)?;
    drop(f);
    if path.exists() {
        std::fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| format!("{} -> {}: {e}", tmp.display(), path.display()))?;
    println!("{}: {n_copy} tensors copied, {} requantized", path.display(), items.len() - n_copy);
    Ok(())
}

/// Encoded metadata of an output shard: the input's (first shard) with the split keys and the
/// file type set, for shard 0; only the split keys (as llama-gguf-split writes them) otherwise.
fn shard_kvs(g: &Gguf, shard: usize, n_total: usize, note: Option<&str>) -> Result<Vec<Vec<u8>>, String> {
    let e = |r: king_gguf::Result<Vec<u8>>| r.map_err(|e| e.to_string());
    let split = |k: &str| -> Option<Value> {
        Some(match k {
            "split.no" => Value::U16(shard as u16),
            "split.count" => Value::U16(N_SHARDS as u16),
            "split.tensors.count" => Value::I32(n_total as i32),
            _ => return None,
        })
    };
    let mut out = Vec::new();
    if shard > 0 {
        for k in ["split.no", "split.count", "split.tensors.count"] {
            out.push(e(kv(k, &split(k).unwrap()))?);
        }
        if g.alignment() != 32 {
            out.push(e(kv("general.alignment", &Value::U32(g.alignment() as u32)))?);
        }
        return Ok(out);
    }
    let mut seen = std::collections::HashSet::new();
    for (k, raw) in g.metadata_raw() {
        seen.insert(k.to_string());
        if let Some(v) = split(k) {
            out.push(e(kv(k, &v))?);
        } else if k == "general.file_type" {
            out.push(e(kv(k, &Value::U32(FILE_TYPE)))?);
        } else {
            out.push(raw.to_vec());
        }
    }
    if !seen.contains("general.file_type") {
        out.push(e(kv("general.file_type", &Value::U32(FILE_TYPE)))?);
    }
    for k in ["split.no", "split.tensors.count", "split.count"] {
        if !seen.contains(k) {
            out.push(e(kv(k, &split(k).unwrap()))?);
        }
    }
    if let Some(n) = note {
        out.push(e(kv("king.convert", &Value::Str(n.to_string())))?);
    }
    Ok(out)
}

/// Same bytes as input shard `k` (header, offsets, length)? Then it can be linked.
fn same_as_input(g: &Gguf, k: usize, h: &write::Header, items: &[&Item]) -> bool {
    if k >= g.n_shards() || items.iter().any(|it| !it.copy() || it.src.shard != k) {
        return false;
    }
    let b = g.shard_bytes(k);
    b.len() as u64 == h.file_len
        && b.starts_with(&h.bytes)
        && items.iter().zip(&h.offsets).all(|(it, &o)| it.src.offset == o)
}

fn run(a: Args) -> Result<(), String> {
    let t0 = Instant::now();
    let g = Gguf::open(&a.input).map_err(|e| e.to_string())?;
    let arch = g.metadata().get("general.architecture").and_then(Value::as_str).unwrap_or("?");
    if arch != "qwen4exp" {
        return Err(format!("{}: architecture {arch}, King runs qwen4exp", a.input.display()));
    }
    let outs = output_paths(&a.input, &a.output)?;
    for p in &outs {
        if (0..g.n_shards()).any(|i| same_file(g.shard_path(i), p)) {
            return Err(format!("{} is an input file", p.display()));
        }
        if p.exists() && !a.force && !a.dry_run {
            return Err(format!("{} exists (use --force)", p.display()));
        }
    }

    let im = match &a.imatrix {
        Some(p) => {
            let l = imatrix::load(p)?;
            println!(
                "imatrix {}: {} entries, {} chunks, datasets {:?}",
                p.display(),
                l.values.len(),
                l.chunks,
                l.datasets
            );
            Some(l.values)
        }
        None => None,
    };

    // plan, in input order; the table decides type, shape and shard
    let table = table();
    let tix: HashMap<&str, &Target> = table.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut items = Vec::new();
    let mut missing_im = Vec::new();
    for src in g.tensors() {
        let t = tix.get(src.name.as_str()).ok_or_else(|| format!("tensor {} is not in the King Engine table", src.name))?;
        if src.shape != t.shape {
            return Err(format!("tensor {}: shape {:?}, the King Engine expects {:?}", src.name, src.shape, t.shape));
        }
        let mut it = Item { src, dst: t.ty, shard: t.shard, weights: None };
        if !it.copy() {
            if src.nbytes.is_none() || Q::from_id(src.ty.id()).is_err() {
                return Err(format!(
                    "tensor {}: input type {} is not supported (king-convert reads F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)",
                    src.name,
                    type_name(src.ty)
                ));
            }
            if let Some(im) = &im {
                it.weights = imatrix::for_tensor(im, &src.name, &src.shape)?;
                if it.weights.is_none() && uses_weights(t.ty) {
                    missing_im.push(src.name.clone());
                }
            }
        }
        items.push(it);
    }
    if let Some((n, _)) = table.iter().find(|(n, _)| g.info(n).is_none()) {
        return Err(format!("tensor {n} is missing from the input (not a complete Qwen4-35B-A3B?)"));
    }

    // summary
    let mut pairs: std::collections::BTreeMap<(String, String), usize> = Default::default();
    for it in items.iter().filter(|it| !it.copy()) {
        *pairs.entry((type_name(it.src.ty), type_name(it.dst))).or_default() += 1;
    }
    let n_req = items.iter().filter(|it| !it.copy()).count();
    println!("{}: {} tensors, {} copied as they are, {n_req} requantized", a.input.display(), items.len(), items.len() - n_req);
    for ((s, d), n) in &pairs {
        println!("  {n:4} x {s} -> {d}");
    }
    let weighted = items.iter().filter(|it| !it.copy() && uses_weights(it.dst)).count();
    if im.is_none() && weighted > 0 {
        println!(
            "warning: no --imatrix: {weighted} tensors go to K/IQ4 types without importance weights; IQ4_XS loses the most quality that way"
        );
        let m = g.metadata();
        if let Some(f) = m.get("quantize.imatrix.file").and_then(Value::as_str) {
            let repo = m.get("general.repo_url").and_then(Value::as_str).unwrap_or("");
            println!("  the input was quantized with imatrix '{f}' (repo {repo}); pass that file with --imatrix");
        }
    }
    if !missing_im.is_empty() {
        println!("warning: {} requantized tensors have no imatrix entry: {}", missing_im.len(), missing_im.join(", "));
    }

    let note = (n_req > 0).then(|| {
        let src_ft = g.metadata().get("general.file_type").and_then(Value::as_u64).map_or("?".into(), |v| v.to_string());
        let imn = a.imatrix.as_ref().and_then(|p| p.file_name()).map_or("none".into(), |s| s.to_string_lossy().into_owned());
        format!(
            "{} (general.file_type {src_ft}): {n_req} tensors requantized, imatrix {imn}",
            a.input.file_name().map(|s| s.to_string_lossy()).unwrap_or_default()
        )
    });

    let mut plans = Vec::new();
    for k in 0..N_SHARDS {
        let its: Vec<&Item> = items.iter().filter(|it| it.shard == k).collect();
        let ts: Vec<TensorOut> = its.iter().map(|it| TensorOut { name: it.src.name.clone(), ty: it.dst, shape: it.src.shape.clone() }).collect();
        let kvs = shard_kvs(&g, k, items.len(), note.as_deref())?;
        let h = write::header(&kvs, &ts, g.alignment()).map_err(|e| e.to_string())?;
        println!("  shard {}: {} tensors, {:.2} GiB -> {}", k + 1, its.len(), gib(h.file_len), outs[k].display());
        plans.push((its, h));
    }
    if a.dry_run {
        return Ok(());
    }
    if let Some(dir) = outs[0].parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }

    let total = plans.iter().map(|(_, h)| h.file_len).sum();
    let mut prog = Progress { total, done: 0, t0, last: Instant::now() };
    let mut written = 0u64;
    for (k, (its, h)) in plans.iter().enumerate() {
        if a.link && same_as_input(&g, k, h, its) {
            let (src, dst) = (g.shard_path(k), &outs[k]);
            if dst.exists() {
                std::fs::remove_file(dst).map_err(|e| format!("{}: {e}", dst.display()))?;
            }
            match std::fs::hard_link(src, dst) {
                Ok(()) => println!("{}: identical to {}, hard linked", dst.display(), src.display()),
                Err(e) => {
                    println!("{}: identical to {}, copying (hard link failed: {e})", dst.display(), src.display());
                    std::fs::copy(src, dst).map_err(|e| format!("{}: {e}", dst.display()))?;
                }
            }
            prog.add(h.file_len, None);
            continue;
        }
        write_shard(&g, &outs[k], h, its, g.alignment(), a.threads, &mut prog)?;
        written += h.file_len;
    }

    // the result must open and carry the King Engine types
    let out = Gguf::open(&outs[0]).map_err(|e| format!("output does not read back: {e}"))?;
    for (n, t) in &table {
        let i = out.info(n).ok_or_else(|| format!("output lacks {n}"))?;
        if i.ty != t.ty || i.shape != t.shape {
            return Err(format!("output {n}: {:?} {:?}", i.ty, i.shape));
        }
    }
    let el = t0.elapsed().as_secs_f64();
    print!("done in {el:.1}s, {:.2} GiB, {:.2} GiB written ({:.2} GiB/s)", gib(total), gib(written), gib(written) / el);
    match peak_mem() {
        Some((private, ws)) => println!(", peak RAM {:.2} GiB private, {:.2} GiB working set (includes mapped input pages)", gib(private), gib(ws)),
        None => println!(),
    }
    Ok(())
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("king-convert: {e}\n");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(a) {
        eprintln!("king-convert: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_the_reference_layout() {
        let t = table();
        assert_eq!(t.len(), 912);
        let by: HashMap<_, _> = t.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let ty = |n: &str| by[n].ty;
        assert_eq!(ty("blk.0.ffn_gate_exps.weight"), G::IQ4XS);
        assert_eq!(ty("blk.0.ffn_down_exps.weight"), G::Q4K);
        assert_eq!(ty("blk.40.ffn_down_exps.weight"), G::Q5K);
        assert_eq!(ty("output.weight"), G::Q6K);
        assert_eq!(ty("token_embd.weight"), G::Q5K);
        assert_eq!(by["per_layer_token_embd.weight"].shard, 1);
        assert_eq!(t.iter().filter(|(_, t)| t.shard == 1).count(), 1);
        assert_eq!(by["blk.0.ffn_down_exps.weight"].shape, vec![512, 2048, 256]);
    }

    #[test]
    fn output_names() {
        let dir = std::env::temp_dir();
        let p = output_paths(Path::new("E:/m/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"), &dir).unwrap();
        assert_eq!(p[0], dir.join("Qwen4-UD-Q4_K_M-KING-00001-of-00002.gguf"));
        assert_eq!(p[1], dir.join("Qwen4-UD-Q4_K_M-KING-00002-of-00002.gguf"));
        let p = output_paths(Path::new("x.gguf"), Path::new("o/k-00001-of-00002.gguf")).unwrap();
        assert_eq!(p[1], Path::new("o").join("k-00002-of-00002.gguf"));
        assert!(output_paths(Path::new("x.gguf"), Path::new("o/k.gguf")).is_err());
        let p = output_paths(Path::new("m.gguf"), &dir).unwrap();
        assert_eq!(p[0], dir.join("m-KING-00001-of-00002.gguf"));
    }
}
