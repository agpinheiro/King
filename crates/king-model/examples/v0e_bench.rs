//! V0e (docs/fase-v/v0e-roteador-cabeca-ple.md): roteador, cabeca triada e PLE de m = 1, 2, 4, 8 colunas com pesos REAIS do GGUF.
//! `KING_MODEL=<gguf> v0e_bench <route|head|ple|all>`   (sob tools/gpulock.sh; cabeca = so as primeiras VE_ROWS linhas, <= 640 MiB)
//! Variaveis: VE_ROWS (linhas da cabeca, padrao 150000), VE_X (arquivo do QR_HEAD_DUMP: f32 [2048] + u32 por passo; x reais da
//! cabeca), VE_RPW (linhas por warp do roteador, so esse), VE_NBLK (blocos do PLE).
use king_cuda::{DevBuf, Device, Event, Graph, Stream};
use king_gguf::Gguf;
use king_model::gemv::ty_from_gguf;
use king_model::gemv_fast::{self as ff, Fast};
use king_model::v0e::V0e;
use king_model::{download, upload};
use king_quant::GgmlType;

const CEIL: f64 = 884.0;
const MS: [usize; 4] = [1, 2, 4, 8];

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}
/// ~gaussiano (soma de 3 uniformes, desvio ~1)
fn xvec(n: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..n).map(|_| (r() + r() + r()) * 1.0).collect() }

/// k < 100: `route` com k linhas por warp; k = 100 + nw: `route_s` (x na smem, nw warps por bloco)
#[allow(clippy::too_many_arguments)]
fn rt(v: &V0e, s: &Stream, m: usize, k: usize, w: u64, wg: u64, x: u64, sx: usize, lg: u64, ids: u64, wts: u64, sgate: u64, done: u64) -> king_cuda::Result<()> {
    if k >= 100 { v.route_s(s, m, k - 100, w, wg, x, sx, lg, ids, wts, sgate, done) } else { v.route(s, m, k, w, wg, x, sx, lg, ids, wts, sgate, done) }
}
fn time_graph(s: &Stream, g: &Graph) -> f64 {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_millis() < 300 { for _ in 0..8 { g.launch(s).unwrap(); } s.sync().unwrap(); }
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    let mut v = Vec::new();
    for _ in 0..21 { s.record(&a).unwrap(); for _ in 0..8 { g.launch(s).unwrap(); } s.record(&b).unwrap(); b.sync().unwrap(); v.push(b.elapsed_ms(&a).unwrap() as f64 / 8.0); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[10] * 1000.0 // us por grafo
}
fn capture(s: &Stream, f: impl FnOnce()) -> Graph { s.begin_capture().unwrap(); f(); s.end_capture().unwrap() }

fn raw<'a>(gg: &'a Gguf, name: &str) -> (&'a [u8], GgmlType, Vec<u64>) {
    let t = gg.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
    (t.data, ty_from_gguf(t.info.ty).unwrap(), t.info.shape.clone())
}
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

// ------------------------------------------------------------------------------------------------------------ route
fn route(gg: &Gguf, s: &Stream, v: &V0e) {
    println!("== roteador: 40 camadas com pesos distintos (F32 256x2048 + shared gate), grafo de 40 lancamentos, x ~ gaussiano");
    let nl = 40;
    let (mut ws, mut wgs) = (vec![], vec![]);
    for il in 0..nl {
        let (d, ty, sh) = raw(gg, &format!("blk.{il}.ffn_gate_inp.weight"));
        assert!(ty == GgmlType::F32 && sh == [2048, 256], "{ty:?} {sh:?}");
        ws.push(upload(s, &f32s(d)).unwrap());
        let (d, ty, sh) = raw(gg, &format!("blk.{il}.ffn_gate_inp_shexp.weight"));
        assert!(ty == GgmlType::F32 && sh[0] == 2048, "{ty:?} {sh:?}");
        wgs.push(upload(s, &f32s(d)).unwrap());
    }
    let bytes = (256 * 2048 + 2048) * 4;
    let x: Vec<f32> = (0..8).flat_map(|c| xvec(2048, 100 + c)).collect();
    let xb = upload(s, &x).unwrap();
    let (lg, ids, wts, sg, done) = (DevBuf::new(8 * 260 * 4).unwrap(), DevBuf::new(64 * 4).unwrap(), DevBuf::new(64 * 4).unwrap(), DevBuf::new(64 * 4).unwrap(), DevBuf::new(16).unwrap());
    s.memset(&done, 0).unwrap();
    let floor = bytes as f64 / (CEIL * 1e3);
    println!("piso por camada {floor:.2} us ({:.2} MiB); 40 camadas {:.3} ms", bytes as f64 / 1048576.0, floor * 40.0 / 1000.0);
    // numerica contra f64 (camadas 0, 13, 39)
    for il in [0usize, 13, 39] {
        let (d, _, _) = raw(gg, &format!("blk.{il}.ffn_gate_inp.weight"));
        let w = f32s(d);
        let (d, _, _) = raw(gg, &format!("blk.{il}.ffn_gate_inp_shexp.weight"));
        let wg = f32s(d);
        for m in MS {
            rt(v, s, m, 108, ws[il].ptr, wgs[il].ptr, xb.ptr, 2048, lg.ptr, ids.ptr, wts.ptr, sg.ptr, done.ptr).unwrap();
            s.sync().unwrap();
            let mut gi = vec![0i32; 64]; s.copy_dtoh(&mut gi, &ids).unwrap();
            let gw = download(s, &wts, 64).unwrap(); let gs = download(s, &sg, 64).unwrap();
            let (mut bad, mut dw, mut ds) = (0, 0f64, 0f64);
            for c in 0..m {
                let l: Vec<f64> = (0..256).map(|r| (0..2048).map(|i| w[r * 2048 + i] as f64 * x[c * 2048 + i] as f64).sum()).collect();
                let mut ix: Vec<usize> = (0..256).collect();
                ix.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
                let z: f64 = ix[..8].iter().map(|&i| (l[i] - l[ix[0]]).exp()).sum();
                for k in 0..8 {
                    if gi[c * 8 + k] as usize != ix[k] { bad += 1; }
                    dw = dw.max(((l[ix[k]] - l[ix[0]]).exp() / z - gw[c * 8 + k] as f64).abs());
                }
                let sgr: f64 = (0..2048).map(|i| wg[i] as f64 * x[c * 2048 + i] as f64).sum();
                ds = ds.max((sgr - gs[c] as f64).abs() / sgr.abs().max(1.0));
            }
            println!("  camada {il:2} m={m}: ids diferentes {bad} de {}, max|dw| {dw:.1e}, sgate erro rel {ds:.1e}", 8 * m);
        }
    }
    println!("{:>4} {:>6} {:>12} {:>14} {:>8}", "m", "rpw", "us/camada", "ms/40 camadas", "GB/s");
    let only = std::env::var("VE_RPW").ok().and_then(|v| v.parse::<usize>().ok());
    for m in MS {
        for rpw in [1usize, 108, 116] {
            if only.is_some_and(|o| o != rpw) { continue; }
            let g = capture(s, || { for il in 0..nl { rt(v, s, m, rpw, ws[il].ptr, wgs[il].ptr, xb.ptr, 2048, lg.ptr, ids.ptr, wts.ptr, sg.ptr, done.ptr).unwrap(); } });
            let us = time_graph(s, &g) / nl as f64;
            println!("{m:>4} {rpw:>6} {us:>12.2} {:>14.3} {:>8.0}", us * 40.0 / 1000.0, bytes as f64 / us / 1e3);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------ head
fn xs_head(n: usize) -> (Vec<f32>, bool) {
    if let Ok(p) = std::env::var("VE_X") {
        let b = std::fs::read(&p).unwrap();
        let st = 2048 * 4 + 4;
        let k = b.len() / st;
        let mut v = Vec::new();
        for i in 0..k.min(n) { v.extend(f32s(&b[i * st..i * st + 2048 * 4])); }
        println!("x reais: {} passos de {p}", k.min(n));
        return (v, true);
    }
    ((0..n).flat_map(|c| xvec(2048, 7 + c as u64)).collect(), false)
}
fn head(gg: &Gguf, s: &Stream, v: &V0e) {
    let rows: usize = std::env::var("VE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(150_000);
    let (d, ty, sh) = raw(gg, "output.weight");
    assert!(ty == GgmlType::Q6K && sh[0] == 2048);
    let rb = ty.row_bytes(2048);
    let packed = ff::repack(ty, &d[..rows * rb], rows, 2048).unwrap();
    let mw = upload(s, &packed).unwrap();
    let nt = rows / 4;
    let (m4, m1) = (DevBuf::new(nt * 4672).unwrap(), DevBuf::new(nt * 1024).unwrap());
    v.hs_build(s, mw.ptr, m4.ptr, m1.ptr, nt).unwrap();
    s.sync().unwrap();
    println!("== cabeca triada greedy: {rows} linhas de 248320, Q6_K {:.0} MiB + plano 4 bits {:.0} MiB", packed.len() as f64 / 1048576.0, (nt * 4672) as f64 / 1048576.0);
    let nsm = 82;
    let ns = 64usize;
    let (xall, real) = xs_head(ns);
    let ns = xall.len() / 2048;
    // referencia: o T = 1 do King (Fast::gemv Q6_K, x f32) sobre as linhas da fatia
    let fast = Fast::new().unwrap();
    let yb = DevBuf::new(rows * 4).unwrap();
    let xb = upload(s, &xall).unwrap();
    let mut refs: Vec<(usize, f32, f32)> = vec![];   // (argmax, logit, 2o maior)
    let mut reflog: Vec<Vec<f32>> = vec![];
    for c in 0..ns {
        fast.gemv(s, ty, mw.ptr, xb.ptr + (c * 8192) as u64, yb.ptr, rows, 2048).unwrap();
        let y = download(s, &yb, rows).unwrap();
        let mut best = 0; for (i, &a) in y.iter().enumerate() { if a > y[best] { best = i; } }
        let second = y.iter().enumerate().filter(|&(i, _)| i != best).map(|(_, &a)| a).fold(f32::NEG_INFINITY, f32::max);
        refs.push((best, y[best], second));
        if c < 4 { reflog.push(y); }
    }
    // variantes (VE_CFG): "d2r" = dois termos int8, uma passada, com refino de 5 bits (padrao); "d1r" = um termo; "d2p" = duas passadas de 4 colunas;
    // "d2n" = sem refino. m = 8 primeiro; as outras m so na variante padrao.
    let cfgs: Vec<String> = std::env::var("VE_CFG").map(|v| v.split(',').map(String::from).collect()).unwrap_or(vec!["d2r".into()]);
    println!("{:>5} {:>3} {:>9} {:>10} {:>9} {:>9} {:>7} {:>9}   {:>6} {:>8} {:>9} {:>9} {:>9}", "cfg", "m", "argmax ok", "logit =bits", "lista4 med", "final med", "final max", "estouro", "A us", "A+B us", "ate B3 us", "total us", "total max");
    for cfg in &cfgs {
        let mut hd = v.head(nt, nsm).unwrap();
        hd.two_term = cfg.starts_with("d2");
        hd.two_pass = cfg.contains('p');
        hd.refine = !cfg.contains('n');
        let ms: Vec<usize> = if cfgs.len() == 1 && cfg == "d2r" { vec![8, 4, 2, 1] } else { vec![8] };
        for m in ms {
            let (mut ok, mut tot, mut bits, mut s1, mut sf, mut mx) = (0, 0, 0, 0usize, 0usize, 0usize);
            let mut over = 0;
            let nbk = ns / m;
            let (mut tsum, mut tmax) = (0f64, 0f64);
            for bk in 0..nbk {
                let c0 = bk * m;
                hd.run(s, m, m4.ptr, m1.ptr, mw.ptr, xb.ptr + (c0 * 8192) as u64, 2048, 4).unwrap();
                s.sync().unwrap();
                let mut id = vec![0i32; 8]; s.copy_dtoh(&mut id, &hd.id).unwrap();
                let val = download(s, &hd.val, 8).unwrap();
                let mut n = vec![0i32; 16]; s.copy_dtoh(&mut n, &hd.n).unwrap();
                for c in 0..m {
                    tot += 1;
                    let r = refs[c0 + c];
                    if id[c] as usize == r.0 { ok += 1; }
                    if val[c].to_bits() == r.1.to_bits() { bits += 1; }
                    sf += n[c] as usize; s1 += n[8 + c] as usize; mx = mx.max(n[c] as usize); if n[8 + c] as usize >= 262144 { over += 1; }
                }
                // tempo da cadeia inteira neste bloco de colunas (a media sobre os blocos e a que vale: as listas variam muito com o passo)
                if bk < 8 || nbk <= 16 {
                    let g4 = capture(s, || { hd.run(s, m, m4.ptr, m1.ptr, mw.ptr, xb.ptr + (c0 * 8192) as u64, 2048, 4).unwrap(); });
                    let t = time_graph(s, &g4);
                    tsum += t; tmax = tmax.max(t);
                }
            }
            let nt_blocks = nbk.min(if nbk <= 16 { nbk } else { 8 }) as f64;
            let g1 = capture(s, || { hd.run(s, m, m4.ptr, m1.ptr, mw.ptr, xb.ptr, 2048, 1).unwrap(); });
            let g2 = capture(s, || { hd.run(s, m, m4.ptr, m1.ptr, mw.ptr, xb.ptr, 2048, 2).unwrap(); });
            let g3 = capture(s, || { hd.run(s, m, m4.ptr, m1.ptr, mw.ptr, xb.ptr, 2048, 3).unwrap(); });
            let (t1, t2, t3) = (time_graph(s, &g1), time_graph(s, &g2), time_graph(s, &g3));
            let f = 248320.0 / rows as f64;
            println!("{cfg:>5} {m:>3} {:>9} {:>10} {:>9.0} {:>9.0} {mx:>7} {over:>9}   {t1:>6.0} {t2:>8.0} {t3:>9.0} {:>9.0} {tmax:>9.0}",
                format!("{ok}/{tot}"), format!("{bits}/{tot}"), s1 as f64 / tot as f64, sf as f64 / tot as f64, tsum / nt_blocks);
            println!("        extrapolado a 248320 linhas (x{f:.3}): A {:.0} us, ate B3 {:.0} us, total medio {:.0} us = {:.3} ms; bytes do plano {:.0} GB/s na triagem",
                t1 * f, t3 * f, tsum / nt_blocks * f, tsum / nt_blocks * f / 1000.0, (nt * 4672) as f64 / t1 / 1e3);
        }
    }
    println!("piso do plano de 4 bits na cabeca inteira: {:.0} us; Q6_K inteiro {:.0} us ({})", 248320.0 / 4.0 * 4672.0 / (CEIL * 1e3), 248320.0 / 4.0 * 6720.0 / (CEIL * 1e3), if real { "x reais" } else { "x sintetico" });
    let _ = reflog;
}

// ------------------------------------------------------------------------------------------------------------ ple
fn ple(gg: &Gguf, s: &Stream, v: &V0e) {
    let (dk, tk, shk) = raw(gg, "blk.1.ple_key.weight");
    let (dv, tv, shv) = raw(gg, "blk.1.ple_value.weight");
    assert!(tk == GgmlType::BF16 && tv == GgmlType::BF16 && shk == [2048, 8192] && shv == [2048, 2048], "{shk:?} {shv:?}");
    let (wk, wv) = (upload(s, dk).unwrap(), upload(s, dv).unwrap());
    let bytes = dk.len() + dv.len();
    println!("== PLE (ple_key + ple_value da camada 1, BF16): {:.1} MiB, piso {:.1} us", bytes as f64 / 1048576.0, bytes as f64 / (CEIL * 1e3));
    let x: Vec<f32> = (0..8).flat_map(|c| xvec(2048, 200 + c)).collect();
    let xb = upload(s, &x).unwrap();
    let (key, val) = (DevBuf::new(8 * 8192 * 4).unwrap(), DevBuf::new(8 * 2048 * 4).unwrap());
    let bf = |d: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([d[2 * i], d[2 * i + 1]]) as u32) << 16);
    for m in MS {
        v.ple(s, m, 82, wk.ptr, wv.ptr, xb.ptr, 2048, key.ptr, val.ptr).unwrap();
        s.sync().unwrap();
        let (gk, gv) = (download(s, &key, 8 * 8192).unwrap(), download(s, &val, 8 * 2048).unwrap());
        let mut e = 0f64;
        for c in 0..m {
            for r in (0..8192).step_by(97).chain([8191]) {
                let rf: f64 = (0..2048).map(|i| bf(dk, r * 2048 + i) as f64 * x[c * 2048 + i] as f64).sum();
                e = e.max((rf - gk[c * 8192 + r] as f64).abs() / rf.abs().max(1.0));
            }
            for r in (0..2048).step_by(31).chain([2047]) {
                let rf: f64 = (0..2048).map(|i| bf(dv, r * 2048 + i) as f64 * x[c * 2048 + i] as f64).sum();
                e = e.max((rf - gv[c * 2048 + r] as f64).abs() / rf.abs().max(1.0));
            }
        }
        println!("  m={m}: erro relativo maximo contra f64 (linhas amostradas) {e:.1e}");
    }
    println!("{:>4} {:>6} {:>10} {:>8}", "m", "nblk", "us", "GB/s");
    let nbs: Vec<usize> = std::env::var("VE_NBLK").ok().and_then(|v| v.parse().ok()).map(|n| vec![n]).unwrap_or(vec![41, 82, 164]);
    for m in MS {
        for &nb in &nbs {
            // pesos mais x: o grafo repete o mesmo lancamento (40 MiB > L2: sai da DRAM)
            let g = capture(s, || { for _ in 0..20 { v.ple(s, m, nb, wk.ptr, wv.ptr, xb.ptr, 2048, key.ptr, val.ptr).unwrap(); } });
            let us = time_graph(s, &g) / 20.0;
            println!("{m:>4} {nb:>6} {us:>10.1} {:>8.0}", bytes as f64 / us / 1e3);
        }
    }
    // a injecao (ple_gate_t, ple_conv_t, ple_hist_t) que continua depois do GEMV: R [m][8192]
    let hp = gg.hparams().unwrap();
    let pg = king_model::ple::PleGpu::new(gg, &hp, 1, s).unwrap();
    let r = upload(s, &vec![0.1f32; 8 * 8192]).unwrap();
    let gs = DevBuf::new(8 * 8 * 4 + 64).unwrap();
    for m in MS {
        let g = capture(s, || { for _ in 0..20 { pg.inject_par(s, r.ptr, key.ptr, val.ptr, gs.ptr, m).unwrap(); } });
        println!("  injecao (gate + conv + hist, 3 lancamentos) m={m}: {:.1} us", time_graph(s, &g) / 20.0);
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let free = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok()).unwrap_or(0);
    if free < 3000 { eprintln!("GPU com {free} MiB livres (< 3000): nao rodo"); return; }
    let gg = Gguf::open(std::env::var("KING_MODEL").expect("KING_MODEL")).expect("gguf");
    let _dev = Device::new().unwrap();
    let (s, v) = (Stream::new().unwrap(), V0e::new().unwrap());
    if mode == "route" || mode == "all" { route(&gg, &s, &v); }
    if mode == "head" || mode == "all" { head(&gg, &s, &v); }
    if mode == "ple" || mode == "all" { ple(&gg, &s, &v); }
}
