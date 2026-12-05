//! F3: GEMV rapido (gemv_fast) contra o de referencia da F2 (gemv), por forma real do modelo.
//! `cargo run --release -p qr-model --example gemv_bench [filtro]`
//!
//! Metodo: pesos reais do GGUF replicados em N copias distintas (total >= ~128 MiB = >20x o L2 de 6 MiB), nunca a
//! mesma copia duas vezes seguidas. "unico" = um lancamento por matriz (>= 40 lancamentos entre um par de eventos,
//! custo de launch incluido); "lote" = as N copias num lancamento so (grid.y = N, so o kernel, sem fronteira por matriz).
//! GB/s = bytes de peso lidos / tempo. Teto medido: 884 GB/s (tools/bwtest).
use qr_cuda::{DevBuf, Device, Event, Stream};
use qr_gguf::Gguf;
use qr_model::gemv::{Gemv, ty_from_gguf};
use qr_model::gemv_fast::{self as ff, Fast};
use qr_model::{MODEL, upload};
use qr_quant::GgmlType;

const CEIL: f64 = 884.0;
const LAUNCHES: usize = 40;

fn used_mib() -> u32 {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(u32::MAX)
}

fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 }).collect()
}

/// Menor tempo (ms) de 9 repeticoes de `f` entre um par de eventos.
fn time(s: &Stream, mut f: impl FnMut()) -> f64 {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    f(); s.sync().unwrap(); // aquece
    let mut best = f64::MAX;
    for _ in 0..9 {
        s.record(&a).unwrap(); f(); s.record(&b).unwrap(); b.sync().unwrap();
        best = best.min(b.elapsed_ms(&a).unwrap() as f64);
    }
    best
}

struct Row { label: String, mib: f64, f2_one: f64, f2_batch: f64, fast_one: f64, fast_batch: f64, us_one: f64, us_batch: f64, ovh_us: f64 }

fn gbs(bytes: f64, ms: f64) -> f64 { bytes / (ms * 1e-3) / 1e9 }

/// Lote "so kernel": inclinacao entre dois tamanhos de lote (t2 - t1), que tira o custo fixo de launch/rampa/cauda.
/// Devolve (GB/s em regime, us por matriz em regime, custo fixo em us).
fn slope(bytes_per_mat: f64, n1: usize, t1: f64, n2: usize, t2: f64) -> (f64, f64, f64) {
    let per = (t2 - t1) / (n2 - n1) as f64; // ms por matriz
    (gbs(bytes_per_mat, per), per * 1e3, (t1 - per * n1 as f64) * 1e3)
}

/// Matriz densa: `bytes` = `rows` linhas de `cols` no layout do GGUF.
fn dense(g: &Gemv, f: &Fast, s: &Stream, label: &str, ty: GgmlType, bytes: &[u8], rows: usize, cols: usize) -> Row {
    let size = bytes.len();
    let n1 = (96usize << 20).div_ceil(size).clamp(2, 64);
    let n2 = (3 * n1).min((300usize << 20) / size).max(n1 + 2); // lote grande: ate ~300 MiB de pesos
    let n = n1; // copias distintas para os lancamentos unicos
    let x = rand_vec(cols, 5);
    let (dx, dy) = (upload(s, &x).unwrap(), DevBuf::new(n2 * rows * 4).unwrap());
    let ids: Vec<i32> = (0..n2 as i32).collect();
    let dids = upload(s, &ids).unwrap();
    let (f2_one, f2_batch);
    {
        let copies: Vec<DevBuf> = (0..n).map(|_| upload(s, bytes).unwrap()).collect();
        let all: Vec<u8> = bytes.iter().copied().cycle().take(size * n2).collect();
        let big = upload(s, &all).unwrap();
        drop(all);
        let mut i = 0;
        let t1 = time(s, || { for _ in 0..LAUNCHES { g.gemv(s, ty, &copies[i % n], dx.ptr, dy.ptr, rows, cols).unwrap(); i += 1; } });
        f2_one = gbs((size * LAUNCHES) as f64, t1);
        let ta = time(s, || g.gemv_experts(s, ty, &big, n2, dids.ptr, dx.ptr, false, dy.ptr, rows, cols, n1).unwrap());
        let tb = time(s, || g.gemv_experts(s, ty, &big, n2, dids.ptr, dx.ptr, false, dy.ptr, rows, cols, n2).unwrap());
        f2_batch = slope(size as f64, n1, ta, n2, tb).0;
    }
    let packed = ff::repack(ty, bytes, rows, cols).unwrap();
    let psize = packed.len();
    let all: Vec<u8> = packed.iter().copied().cycle().take(psize * n2).collect();
    let big = upload(s, &all).unwrap();
    drop(all);
    let mut i = 0;
    let t1 = time(s, || { for _ in 0..LAUNCHES { f.gemv(s, ty, big.ptr + (i % n * psize) as u64, dx.ptr, dy.ptr, rows, cols).unwrap(); i += 1; } });
    let ta = time(s, || f.batch(s, ty, big.ptr, 0, n1, dx.ptr, 0, dy.ptr, rows, cols).unwrap());
    let tb = time(s, || f.batch(s, ty, big.ptr, 0, n2, dx.ptr, 0, dy.ptr, rows, cols).unwrap());
    let (gb, us, ovh) = slope(size as f64, n1, ta, n2, tb); // bytes "uteis" = os do GGUF
    Row { label: label.into(), mib: size as f64 / 1048576.0, f2_one, f2_batch, fast_one: gbs((size * LAUNCHES) as f64, t1),
          fast_batch: gb, us_one: t1 * 1e3 / LAUNCHES as f64, us_batch: us, ovh_us: ovh }
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let used = used_mib();
    if used > 22000 { eprintln!("GPU em {used} MiB (> 22000): nao rodo"); return; }
    if used > 2000 { eprintln!("AVISO: GPU em {used} MiB (> 2000): numeros de banda podem estar perturbados"); }
    let gg = Gguf::open(MODEL).expect("gguf");
    let _dev = Device::new().unwrap();
    let (g, mut f, s) = (Gemv::new().unwrap(), Fast::new().unwrap(), Stream::new().unwrap());
    f.int8 = std::env::var("QR_INT8").map_or(true, |v| v != "0"); // QR_INT8=0: x em f32 (igual ao F2)
    let mut out: Vec<Row> = Vec::new();
    let want = |l: &str| filter.is_empty() || l.contains(&filter);

    for (label, name, max_rows) in [
        ("attn_qkv_gate Q5_K", "blk.0.attn_qkv_gate.weight", usize::MAX),
        ("ssm_out Q8_0", "blk.0.ssm_out.weight", usize::MAX),
        ("attn_q Q8_0", "blk.3.attn_q.weight", usize::MAX),
        ("output Q6_K (40k rows)", "output.weight", 40_000),
        ("hc_down_inject Q8_0", "blk.0.hc_attn_down_inject.weight", usize::MAX),
        ("hc_up Q6_K", "blk.0.hc_attn_up.weight", usize::MAX),
        ("router F32", "blk.0.ffn_gate_inp.weight", usize::MAX),
    ] {
        if !want(label) { continue; }
        let t = gg.tensor(name).unwrap_or_else(|| panic!("{name}"));
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let (cols, rows) = (t.info.shape[0] as usize, (t.info.shape[1] as usize).min(max_rows));
        let l = format!("{label} {rows}x{cols}");
        eprintln!("... {l}");
        out.push(dense(&g, &f, &s, &l, ty, &t.data[..rows * ty.row_bytes(cols)], rows, cols));
    }

    // experts: 128 dos 256 (136 MB gate+up, 76 MB down; o lote usa os 128 uma vez cada, sem releitura no L2); 8 escolhidos por lancamento, 40 conjuntos diferentes
    if want("experts") {
        let (gt, ut, dt) = (gg.tensor("blk.0.ffn_gate_exps.weight").unwrap(), gg.tensor("blk.0.ffn_up_exps.weight").unwrap(), gg.tensor("blk.0.ffn_down_exps.weight").unwrap());
        let (gty, dty) = (ty_from_gguf(gt.info.ty).unwrap(), ty_from_gguf(dt.info.ty).unwrap());
        let (cols, rows) = (gt.info.shape[0] as usize, gt.info.shape[1] as usize);
        let (dcols, drows) = (dt.info.shape[0] as usize, dt.info.shape[1] as usize);
        const NE: usize = 128; const K: usize = 8; const KB: usize = 128; const KB2: usize = 3 * KB;
        let (geb, deb) = (rows * gty.row_bytes(cols), drows * dty.row_bytes(dcols));
        let mut seed = 12345u32;
        let mut rnd = |m: usize| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed as usize % m) as i32 };
        let ids: Vec<i32> = (0..LAUNCHES * K).map(|_| rnd(NE)).collect();
        let idsb: Vec<i32> = (0..KB2 as i32).map(|i| (i * 53) % NE as i32).collect(); // permutacao (53 coprimo de 128)
        let (dids, didsb) = (upload(&s, &ids).unwrap(), upload(&s, &idsb).unwrap());
        let (x, h) = (rand_vec(cols, 3), rand_vec(dcols * KB2, 9));
        let (dx, dh) = (upload(&s, &x).unwrap(), upload(&s, &h).unwrap());
        let dy = DevBuf::new(KB2 * 2 * rows * 4 + KB2 * drows * 4).unwrap();

        // gate+up
        let (gs, us) = (&gt.data[..NE * geb], &ut.data[..NE * geb]);
        let (dg, du) = (upload(&s, gs).unwrap(), upload(&s, us).unwrap());
        let gu = ff::repack_gate_up(gty, gs, us, NE, rows, cols).unwrap();
        let dgu = upload(&s, &gu).unwrap();
        let bytes_one = (K * 2 * geb) as f64;
        let t_f2o = time(&s, || for i in 0..LAUNCHES {
            let p = dids.ptr + (i * K * 4) as u64;
            g.gemv_experts(&s, gty, &dg, NE, p, dx.ptr, false, dy.ptr, rows, cols, K).unwrap();
            g.gemv_experts(&s, gty, &du, NE, p, dx.ptr, false, dy.ptr, rows, cols, K).unwrap();
        });
        let f2b = |k: usize| time(&s, || {
            g.gemv_experts(&s, gty, &dg, NE, didsb.ptr, dx.ptr, false, dy.ptr, rows, cols, k).unwrap();
            g.gemv_experts(&s, gty, &du, NE, didsb.ptr, dx.ptr, false, dy.ptr, rows, cols, k).unwrap();
        });
        let fb = |k: usize| time(&s, || f.batch(&s, gty, dgu.ptr, didsb.ptr, k, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap());
        let t_fo = time(&s, || for i in 0..LAUNCHES { f.batch(&s, gty, dgu.ptr, dids.ptr + (i * K * 4) as u64, K, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap(); });
        let pm = (2 * geb) as f64; // bytes por especialista (gate+up)
        let (f2b, fbs) = (slope(pm, KB, f2b(KB), KB2, f2b(KB2)).0, slope(pm, KB, fb(KB), KB2, fb(KB2)));
        out.push(Row { label: format!("experts gate+up {gty:?} 2x{rows}x{cols}, k=8"), mib: bytes_one / 1048576.0,
            f2_one: gbs(bytes_one * LAUNCHES as f64, t_f2o), f2_batch: f2b,
            fast_one: gbs(bytes_one * LAUNCHES as f64, t_fo), fast_batch: fbs.0,
            us_one: t_fo * 1e3 / LAUNCHES as f64, us_batch: fbs.1 * K as f64, ovh_us: fbs.2 });
        drop((dg, du, dgu));

        // down
        let dsl = &dt.data[..NE * deb];
        let dd = upload(&s, dsl).unwrap();
        let dp = ff::repack_many(dty, dsl, NE, drows, dcols).unwrap();
        let ddp = upload(&s, &dp).unwrap();
        let bytes_one = (K * deb) as f64;
        let t_f2o = time(&s, || for i in 0..LAUNCHES {
            g.gemv_experts(&s, dty, &dd, NE, dids.ptr + (i * K * 4) as u64, dh.ptr, true, dy.ptr, drows, dcols, K).unwrap();
        });
        let f2b = |k: usize| time(&s, || g.gemv_experts(&s, dty, &dd, NE, didsb.ptr, dh.ptr, true, dy.ptr, drows, dcols, k).unwrap());
        let fb = |k: usize| time(&s, || f.batch(&s, dty, ddp.ptr, didsb.ptr, k, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap());
        let t_fo = time(&s, || for i in 0..LAUNCHES { f.batch(&s, dty, ddp.ptr, dids.ptr + (i * K * 4) as u64, K, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap(); });
        let pm = deb as f64;
        let (f2b, fbs) = (slope(pm, KB, f2b(KB), KB2, f2b(KB2)).0, slope(pm, KB, fb(KB), KB2, fb(KB2)));
        out.push(Row { label: format!("experts down {dty:?} {drows}x{dcols}, k=8"), mib: bytes_one / 1048576.0,
            f2_one: gbs(bytes_one * LAUNCHES as f64, t_f2o), f2_batch: f2b,
            fast_one: gbs(bytes_one * LAUNCHES as f64, t_fo), fast_batch: fbs.0,
            us_one: t_fo * 1e3 / LAUNCHES as f64, us_batch: fbs.1 * K as f64, ovh_us: fbs.2 });
    }

    println!("x {} | GPU em uso no inicio: {used} MiB. Teto {CEIL} GB/s. unico = 1 lancamento/matriz ({LAUNCHES} seguidos); lote = N copias num lancamento.", if f.int8 { "int8+dp4a" } else { "f32" });
    println!("{:<58} {:>7} | {:>8} {:>8} | {:>8} {:>6} {:>7} | {:>8} {:>6} {:>7} {:>7}", "forma", "MiB", "F2 unico", "F2 lote", "fast uni", "%884", "us/mat", "fast lot", "%884", "us/mat", "fix us");
    for r in out {
        println!("{:<58} {:>7.2} | {:>8.0} {:>8.0} | {:>8.0} {:>5.0}% {:>7.2} | {:>8.0} {:>5.0}% {:>7.2} {:>7.1}",
                 r.label, r.mib, r.f2_one, r.f2_batch, r.fast_one, 100.0 * r.fast_one / CEIL, r.us_one, r.fast_batch, 100.0 * r.fast_batch / CEIL, r.us_batch, r.ovh_us);
    }
}
