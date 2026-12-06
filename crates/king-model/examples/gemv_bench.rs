//! F3: GEMV rapido (gemv_fast) contra o de referencia da F2 (gemv), por forma real do modelo.
//! `cargo run --release -p king-model --example gemv_bench [filtro]`
//!
//! Metodo: pesos reais do GGUF replicados em N copias distintas somando >= 256 MiB; cada laco cronometrado percorre as
//! N copias uma vez (distancia de reuso >= 256 MiB, 40x o L2 de 6 MiB). "unico" = um lancamento por matriz, custo de
//! launch incluido; "lote" = as N copias num lancamento so, medido direto (inclui rampa/cauda). "decl" = inclinacao
//! entre lote N/3 e N (regime). Bytes contados = pesos do GGUF (sem padding) + x lido + y escrito. Cada numero e a
//! mediana de 3 rodadas (cada uma mediana de 9); "+-" e max-min das 3. Qualquer valor > 884 vira SUSPECT.
//! Entre formas espera a GPU ficar quieta (QR_NOWAIT=1 desliga).
use std::time::{Duration, Instant};
use king_cuda::{DevBuf, Device, Event, Stream};
use king_gguf::Gguf;
use king_model::gemv::{Gemv, ty_from_gguf};
use king_model::gemv_fast::{self as ff, Fast};
use king_model::upload;
use king_quant::GgmlType;

const CEIL: f64 = 884.0;
const MIN_LAUNCH: usize = 20;
const TARGET: usize = 256 << 20; // bytes de pesos distintos por laco cronometrado (>= 256 MiB, 40x o L2)

fn used_mib() -> u32 {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(u32::MAX)
}

fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 }).collect()
}

/// Mediana (ms) de 9 repeticoes de `f` entre um par de eventos.
fn time(s: &Stream, mut f: impl FnMut()) -> f64 {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    f(); s.sync().unwrap(); // aquece
    let mut v = Vec::new();
    for _ in 0..9 {
        s.record(&a).unwrap(); f(); s.record(&b).unwrap(); b.sync().unwrap();
        v.push(b.elapsed_ms(&a).unwrap() as f64);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[4]
}

fn util() -> u32 {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(100)
}

/// Espera memory.used < limite e utilizacao <= 5% (3 leituras seguidas). Devolve false se estourar 10 min.
fn wait_quiet(limit: u32) -> bool {
    if std::env::var("QR_NOWAIT").is_ok() { return true; }
    let t0 = Instant::now();
    let mut ok = 0;
    while ok < 3 {
        if used_mib() < limit && util() <= 5 { ok += 1 } else { ok = 0 }
        if t0.elapsed() > Duration::from_secs(600) { eprintln!("AVISO: GPU nao ficou quieta em 10 min"); return false; }
        std::thread::sleep(Duration::from_secs(1));
    }
    true
}

/// (mediana, max-min) de 3 rodadas.
fn m3(mut f: impl FnMut() -> f64) -> (f64, f64) {
    let mut v = [f(), f(), f()];
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[1], v[2] - v[0])
}

#[derive(Clone, Copy, Default)]
struct St { v: f64, sp: f64, ok: bool }
fn st(r: Option<(f64, f64)>) -> St { r.map_or(St::default(), |(v, sp)| St { v, sp, ok: true }) }

struct Row { label: String, mib: f64, f2_one: St, f2_batch: St, one: St, lot8: St, lotf: St, decl8: St, us_one: f64, quiet: bool }

fn gbs(bytes: f64, ms: f64) -> f64 { bytes / (ms * 1e-3) / 1e9 }

/// Regime: inclinacao entre dois tamanhos de lote.
fn slope_gbs(bytes_per_mat: f64, n1: usize, t1: f64, n2: usize, t2: f64) -> f64 { gbs(bytes_per_mat, (t2 - t1) / (n2 - n1) as f64) }

fn copies_for(size: usize) -> usize { TARGET.div_ceil(size).max(2) }

/// Matriz densa: `bytes` = `rows` linhas de `cols` no layout do GGUF.
fn dense(g: &Gemv, f: &mut Fast, s: &Stream, label: &str, ty: GgmlType, bytes: &[u8], rows: usize, cols: usize) -> Row {
    let quiet = wait_quiet(2600);
    let size = bytes.len();
    let eff = (size + 4 * cols + 4 * rows) as f64; // bytes que o kernel tem de mover por matriz
    let n = copies_for(size);
    let n1 = (n / 3).max(1);
    let launches = n.max(MIN_LAUNCH);
    let x = rand_vec(cols, 5);
    let (dx, dy) = (upload(s, &x).unwrap(), DevBuf::new(n * rows * 4).unwrap());
    let ids: Vec<i32> = (0..n as i32).collect();
    let dids = upload(s, &ids).unwrap();
    let (f2_one, f2_batch);
    {
        let copies: Vec<DevBuf> = (0..n).map(|_| upload(s, bytes).unwrap()).collect();
        let mut i = 0;
        f2_one = st(Some(m3(|| { let t = time(s, || { for _ in 0..launches { g.gemv(s, ty, &copies[i % n], dx.ptr, dy.ptr, rows, cols).unwrap(); i += 1; } }); gbs(eff * launches as f64, t) })));
        drop(copies);
        let all: Vec<u8> = bytes.iter().copied().cycle().take(size * n).collect();
        let big = upload(s, &all).unwrap();
        drop(all);
        f2_batch = st(Some(m3(|| { let t = time(s, || g.gemv_experts(s, ty, &big, n, dids.ptr, dx.ptr, false, dy.ptr, rows, cols, n).unwrap()); gbs(eff * n as f64, t) })));
    }
    let packed = ff::repack(ty, bytes, rows, cols).unwrap();
    let psize = packed.len();
    let all: Vec<u8> = packed.iter().copied().cycle().take(psize * n).collect();
    let big = upload(s, &all).unwrap();
    drop(all);
    let mut i = 0;
    let mut us_one = 0.0;
    let one = st(Some(m3(|| { let t = time(s, || { for _ in 0..launches { f.gemv(s, ty, big.ptr + (i % n * psize) as u64, dx.ptr, dy.ptr, rows, cols).unwrap(); i += 1; } });
        us_one = t * 1e3 / launches as f64; gbs(eff * launches as f64, t) })));
    let run = |f: &mut Fast, int8: bool| -> (St, St) {
        f.auto = false; f.int8 = int8;
        if f.batch(s, ty, big.ptr, 0, n, dx.ptr, 0, dy.ptr, rows, cols).is_err() { return (St::default(), St::default()); }
        let (mut d, mut dec) = (Vec::new(), Vec::new());
        let r = m3(|| {
            let ta = time(s, || f.batch(s, ty, big.ptr, 0, n1, dx.ptr, 0, dy.ptr, rows, cols).unwrap());
            let tb = time(s, || f.batch(s, ty, big.ptr, 0, n, dx.ptr, 0, dy.ptr, rows, cols).unwrap());
            dec.push(slope_gbs(eff, n1, ta, n, tb)); d.push(0.0); gbs(eff * n as f64, tb)
        });
        dec.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (st(Some(r)), st(Some((dec[1], dec[2] - dec[0]))))
    };
    let (lot8, decl8) = run(f, true);
    let (lotf, _) = if ty == GgmlType::F32 { (lot8, decl8) } else { run(f, false) };
    f.int8 = true; f.auto = true;
    Row { label: label.into(), mib: size as f64 / 1048576.0, f2_one, f2_batch, one, lot8, lotf, decl8, us_one, quiet }
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let used = used_mib();
    if used > 22000 { eprintln!("GPU em {used} MiB (> 22000): nao rodo"); return; }
    if used > 2000 { eprintln!("AVISO: GPU em {used} MiB (> 2000): numeros de banda podem estar perturbados"); }
    wait_quiet(2000);
    let model = std::env::var("KING_MODEL").expect("defina KING_MODEL (caminho do primeiro shard do GGUF)");
    let gg = Gguf::open(&model).expect("gguf");
    let _dev = Device::new().unwrap();
    let (g, mut f, s) = (Gemv::new().unwrap(), Fast::new().unwrap(), Stream::new().unwrap());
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
        out.push(dense(&g, &mut f, &s, &l, ty, &t.data[..rows * ty.row_bytes(cols)], rows, cols));
    }

    // experts: 8 por lancamento; janelas sequenciais de ids (sem reuso por >= NE/8 lancamentos); lote = permutacao de todos os NE
    if want("experts") {
        let (gt, ut) = (gg.tensor("blk.0.ffn_gate_exps.weight").unwrap(), gg.tensor("blk.0.ffn_up_exps.weight").unwrap());
        let dt0 = gg.tensor("blk.0.ffn_down_exps.weight").unwrap();
        let dt1 = gg.tensor("blk.1.ffn_down_exps.weight").unwrap_or_else(|| gg.tensor("blk.0.ffn_down_exps.weight").unwrap());
        let (gty, dty) = (ty_from_gguf(gt.info.ty).unwrap(), ty_from_gguf(dt0.info.ty).unwrap());
        let (cols, rows) = (gt.info.shape[0] as usize, gt.info.shape[1] as usize);
        let (dcols, drows) = (dt0.info.shape[0] as usize, dt0.info.shape[1] as usize);
        const K: usize = 8;
        let (geb, deb) = (rows * gty.row_bytes(cols), drows * dty.row_bytes(dcols));
        let ne_g = (gt.data.len() / geb).min(256);
        let ne_d = 2 * (dt0.data.len() / deb).min(256); // duas camadas de down = 2x os especialistas
        let mk = |ne: usize| -> (Vec<i32>, Vec<i32>) {
            let w: Vec<i32> = (0..2 * ne).map(|i| (i % ne) as i32).collect(); // janelas K consecutivas, volta apos ne/K lancamentos
            let mut c = 1; while ne % c == 0 || (c as u32 > 0 && gcd(c, ne) != 1) { c += 2; }
            (w, (0..ne).map(|i| ((i * c) % ne) as i32).collect())
        };
        fn gcd(a: usize, b: usize) -> usize { if b == 0 { a } else { gcd(b, a % b) } }

        // gate+up
        let quiet = wait_quiet(2600);
        let (gs, us) = (&gt.data[..ne_g * geb], &ut.data[..ne_g * geb]);
        let gu = ff::repack_gate_up(gty, gs, us, ne_g, rows, cols).unwrap();
        let dgu = upload(&s, &gu).unwrap();
        let (w, perm) = mk(ne_g);
        let (dw, dperm) = (upload(&s, &w).unwrap(), upload(&s, &perm).unwrap());
        let x = rand_vec(cols, 3);
        let dx = upload(&s, &x).unwrap();
        let dy = DevBuf::new(ne_g * 2 * rows * 4).unwrap();
        let eff = (2 * geb + 4 * cols + 8 * rows) as f64; // por especialista
        let launches = (ne_g / K).max(MIN_LAUNCH);
        let nb1 = ne_g / 3;
        let (f2_one, f2_batch);
        {
            let (dg, du) = (upload(&s, gs).unwrap(), upload(&s, us).unwrap());
            let mut i = 0;
            f2_one = st(Some(m3(|| { let t = time(&s, || for _ in 0..launches {
                let p = dw.ptr + ((i * K % ne_g) * 4) as u64; i += 1;
                g.gemv_experts(&s, gty, &dg, ne_g, p, dx.ptr, false, dy.ptr, rows, cols, K).unwrap();
                g.gemv_experts(&s, gty, &du, ne_g, p, dx.ptr, false, dy.ptr, rows, cols, K).unwrap();
            }); gbs(eff * (K * launches) as f64, t) })));
            f2_batch = st(Some(m3(|| { let t = time(&s, || {
                g.gemv_experts(&s, gty, &dg, ne_g, dperm.ptr, dx.ptr, false, dy.ptr, rows, cols, ne_g).unwrap();
                g.gemv_experts(&s, gty, &du, ne_g, dperm.ptr, dx.ptr, false, dy.ptr, rows, cols, ne_g).unwrap();
            }); gbs(eff * ne_g as f64, t) })));
        }
        let mut i = 0; let mut us_one = 0.0;
        let one = st(Some(m3(|| { let t = time(&s, || for _ in 0..launches {
            f.batch(&s, gty, dgu.ptr, dw.ptr + ((i * K % ne_g) * 4) as u64, K, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap(); i += 1;
        }); us_one = t * 1e3 / launches as f64; gbs(eff * (K * launches) as f64, t) })));
        let run = |f: &mut Fast, int8: bool| -> (St, St) {
            f.auto = false; f.int8 = int8;
            if f.batch(&s, gty, dgu.ptr, dperm.ptr, ne_g, dx.ptr, 0, dy.ptr, 2 * rows, cols).is_err() { return (St::default(), St::default()); }
            let mut dec = Vec::new();
            let r = m3(|| {
                let ta = time(&s, || f.batch(&s, gty, dgu.ptr, dperm.ptr, nb1, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap());
                let tb = time(&s, || f.batch(&s, gty, dgu.ptr, dperm.ptr, ne_g, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap());
                dec.push(slope_gbs(eff, nb1, ta, ne_g, tb)); gbs(eff * ne_g as f64, tb)
            });
            dec.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (st(Some(r)), st(Some((dec[1], dec[2] - dec[0]))))
        };
        let (lot8, decl8) = run(&mut f, true);
        let (lotf, _) = run(&mut f, false);
        f.int8 = true; f.auto = true;
        out.push(Row { label: format!("experts gate+up {gty:?} 2x{rows}x{cols}, k=8"), mib: (K * 2 * geb) as f64 / 1048576.0,
            f2_one, f2_batch, one, lot8, lotf, decl8, us_one, quiet });
        drop((dgu, dy));

        // down (2 camadas concatenadas para passar de 256 MiB)
        let quiet = wait_quiet(2600);
        let n0 = dt0.data.len() / deb; let n0 = n0.min(256);
        let mut dsl: Vec<u8> = dt0.data[..n0 * deb].to_vec();
        dsl.extend_from_slice(&dt1.data[..n0 * deb]);
        let dd = upload(&s, &dsl).unwrap();
        let dp = ff::repack_many(dty, &dsl, ne_d, drows, dcols).unwrap();
        let ddp = upload(&s, &dp).unwrap();
        let (w, perm) = mk(ne_d);
        let (dw, dperm) = (upload(&s, &w).unwrap(), upload(&s, &perm).unwrap());
        let h = rand_vec(dcols * ne_d, 9);
        let dh = upload(&s, &h).unwrap();
        let dy = DevBuf::new(ne_d * drows * 4).unwrap();
        let eff = (deb + 4 * dcols + 4 * drows) as f64;
        let launches = (ne_d / K).max(MIN_LAUNCH);
        let nb1 = ne_d / 3;
        let mut i = 0;
        let f2_one = st(Some(m3(|| { let t = time(&s, || for _ in 0..launches {
            g.gemv_experts(&s, dty, &dd, ne_d, dw.ptr + ((i * K % ne_d) * 4) as u64, dh.ptr, true, dy.ptr, drows, dcols, K).unwrap(); i += 1;
        }); gbs(eff * (K * launches) as f64, t) })));
        let f2_batch = st(Some(m3(|| { let t = time(&s, || g.gemv_experts(&s, dty, &dd, ne_d, dperm.ptr, dh.ptr, true, dy.ptr, drows, dcols, ne_d).unwrap());
            gbs(eff * ne_d as f64, t) })));
        let mut i = 0; let mut us_one = 0.0;
        let one = st(Some(m3(|| { let t = time(&s, || for _ in 0..launches {
            f.batch(&s, dty, ddp.ptr, dw.ptr + ((i * K % ne_d) * 4) as u64, K, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap(); i += 1;
        }); us_one = t * 1e3 / launches as f64; gbs(eff * (K * launches) as f64, t) })));
        let run = |f: &mut Fast, int8: bool| -> (St, St) {
            f.auto = false; f.int8 = int8;
            if f.batch(&s, dty, ddp.ptr, dperm.ptr, ne_d, dh.ptr, dcols, dy.ptr, drows, dcols).is_err() { return (St::default(), St::default()); }
            let mut dec = Vec::new();
            let r = m3(|| {
                let ta = time(&s, || f.batch(&s, dty, ddp.ptr, dperm.ptr, nb1, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap());
                let tb = time(&s, || f.batch(&s, dty, ddp.ptr, dperm.ptr, ne_d, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap());
                dec.push(slope_gbs(eff, nb1, ta, ne_d, tb)); gbs(eff * ne_d as f64, tb)
            });
            dec.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (st(Some(r)), st(Some((dec[1], dec[2] - dec[0]))))
        };
        let (lot8, decl8) = run(&mut f, true);
        let (lotf, _) = run(&mut f, false);
        f.int8 = true; f.auto = true;
        out.push(Row { label: format!("experts down {dty:?} {drows}x{dcols}, k=8"), mib: (K * deb) as f64 / 1048576.0,
            f2_one, f2_batch, one, lot8, lotf, decl8, us_one, quiet });
    }

    let cell = |c: St| if c.ok { format!("{:>5.0}{}", c.v, if c.v > CEIL { "!" } else { " " }) } else { "  n/a ".to_string() };
    let cellsp = |c: St| if c.ok { format!("{:>5.0}+-{:<3.0}{}", c.v, c.sp, if c.v > CEIL { "!" } else { " " }) } else { "    n/a    ".to_string() };
    println!("GPU no inicio: {used} MiB. Teto {CEIL} GB/s. GB/s = pesos GGUF + x + y por matriz; mediana de 3 rodadas (+- = max-min). '!' = SUSPECT (> {CEIL}).");
    println!("uni = 1 lancamento/matriz sobre >=256 MiB rotativos; lote = tudo num lancamento (direto); decl = inclinacao (regime); int8/f32 = modo de x.");
    println!("{:<46} {:>6} | {:>6} {:>6} | {:>6} {:>7} | {:>11} {:>5} | {:>11} | {:>6} | {}", "forma", "MiB", "F2 uni", "F2 lot", "fast u", "us/mat", "lote int8", "%884", "lote f32", "decl i8", "quieta");
    let mut suspect = false;
    for r in out {
        let bad = [r.f2_one, r.f2_batch, r.one, r.lot8, r.lotf, r.decl8].iter().any(|c| c.ok && c.v > CEIL);
        suspect |= bad;
        println!("{:<46} {:>6.2} | {} {} | {} {:>7.2} | {} {:>4.0}% | {} | {} | {}{}", r.label, r.mib, cell(r.f2_one), cell(r.f2_batch), cell(r.one), r.us_one,
                 cellsp(r.lot8), 100.0 * r.lot8.v / CEIL, cellsp(r.lotf), cell(r.decl8), if r.quiet { "sim" } else { "NAO" }, if bad { "  SUSPECT" } else { "" });
    }
    if suspect { println!("SUSPECT: ha valores acima do teto de {CEIL} GB/s; ver '!'."); }
}
