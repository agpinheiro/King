//! V0b (docs/fase-v/v0b-densos.md): densos de m colunas (m = 1, 2, 4, 8) com pesos REAIS do GGUF.
//! `KING_MODEL=<gguf> v0b_bench <num|base|time|head>`   (sob tools/gpulock.sh; pesos <= ~500 MiB em camadas distintas)
//!   num  : erro contra f64 e contra o T = 1 do King (`Fast::gemv`), por tipo/forma real
//!   base : o `Fast::gemv_t` de hoje (uma matriz por lancamento) nos mesmos grupos
//!   time : o kernel novo (fusao horizontal) por grupo e por camada, com e sem a quantizacao de x como lancamento proprio
//!   head : a cabeca Q6_K cheia (so as primeiras linhas, 400 MiB) com o kernel novo
//! Variaveis: VB_SPLIT=1 (uma matriz por lancamento no kernel novo), VB_NBLK=n (blocos por passada; 0 = automatico).
use king_cuda::{DevBuf, Device, Event, Graph, Stream};
use king_gguf::Gguf;
use king_model::gemv::ty_from_gguf;
use king_model::gemv_fast::{self as ff, Fast};
use king_model::vdense::{Plan, Seg, Vdense};
use king_model::{download, upload};
use king_quant::GgmlType;
use std::collections::HashMap;

const CEIL: f64 = 884.0;
const MS: [usize; 5] = [1, 2, 3, 4, 8];

fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}
/// ~gaussiano (soma de 3 uniformes) com alguns outliers
fn xvec(n: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..n).map(|i| { let v = (r() + r() + r()) * 0.6; if i % 97 == 5 && std::env::var("VB_OUT").is_ok_and(|v| v != "0") { v * 8.0 } else { v } }).collect() }

struct W { ty: GgmlType, rows: usize, k: usize, buf: DevBuf, bytes: usize }
fn load(gg: &Gguf, s: &Stream, name: &str, max_rows: usize) -> W {
    let t = gg.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
    let ty = ty_from_gguf(t.info.ty).unwrap();
    let k = t.info.shape[0] as usize;
    let rows = (if t.info.shape.len() > 1 { t.info.shape[1] as usize } else { 1 }).min(max_rows);
    let raw = &t.data[..rows * ty.row_bytes(k)];
    let packed = if ty == GgmlType::BF16 {
        let mut v = raw.to_vec(); v.resize((rows * (k / 8)).div_ceil(32) * 32 * 16, 0); v
    } else { ff::repack(ty, raw, rows, k).unwrap_or_else(|e| panic!("{name}: {e}")) };
    let bytes = raw.len();
    W { ty, rows, k, buf: upload(s, &packed).unwrap(), bytes }
}
fn direct(ty: GgmlType) -> bool { matches!(ty, GgmlType::F32 | GgmlType::BF16) }

/// buffers de x por K: f32 [8][K], int8 [8][K], float2 [8][K/32]
struct Xb { f: DevBuf, q: DevBuf, d: DevBuf }
fn xbufs(s: &Stream, k: usize, seed: u64) -> Xb {
    let x: Vec<f32> = (0..8).flat_map(|c| xvec(k, seed + c as u64)).collect();
    Xb { f: upload(s, &x).unwrap(), q: DevBuf::new(8 * k).unwrap(), d: DevBuf::new(8 * k / 32 * 8).unwrap() }
}

fn dequant(ty: GgmlType, src: &[u8], rows: usize, k: usize) -> Vec<f32> {
    let rb = ty.row_bytes(k);
    let mut w = vec![0f32; rows * k];
    for r in 0..rows { king_quant::dequant_row(ty, &src[r * rb..(r + 1) * rb], &mut w[r * k..(r + 1) * k]).unwrap(); }
    w
}
/// (max|e| / max|ref|, mean|e| / mean|ref|)
fn err(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut mx, mut me, mut sr, mut mr) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) { let e = (*g as f64 - w).abs(); mx = mx.max(e); me += e; sr += w.abs(); mr = mr.max(w.abs()); }
    (mx / mr.max(1e-30), me / sr.max(1e-30))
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

// ------------------------------------------------------------------------------------------------------------ num
fn numerics(gg: &Gguf, s: &Stream, v: &Vdense) {
    println!("== numerics: pesos reais, x ~ gaussiano com outliers; erro = max|e|/max|ref| e media; `T=1` = Fast::gemv (auto) do King");
    println!("{:30} {:>3} {:>10} {:>10}   {:>10} {:>10}   {:>10} {:>12}", "matriz (linhas x K)", "m", "max", "media", "T1 max", "T1 media", "vs T=1", "vs m=1");
    let fast = Fast::new().unwrap();
    let mats: [(&str, &str, usize); 11] = [
        ("Q5_K attn_qkv_gate", "blk.0.attn_qkv_gate.weight", 1024), ("Q8_0 ssm_out", "blk.0.ssm_out.weight", 512), ("Q8_0 ssm_beta_alpha", "blk.0.ssm_beta_alpha.weight", 64),
        ("Q8_0 hc_attn_down_inject", "blk.0.hc_attn_down_inject.weight", 260), ("Q6_K hc_attn_up", "blk.0.hc_attn_up.weight", 1024), ("Q8_0 attn_q", "blk.3.attn_q.weight", 512),
        ("Q8_0 shexp_down", "blk.0.ffn_down_shexp.weight", 512), ("Q8_0 shexp_gate", "blk.0.ffn_gate_shexp.weight", 512), ("F32 router", "blk.0.ffn_gate_inp.weight", 256),
        ("BF16 indexer q_proj", "blk.3.indexer.q_proj.weight", 512), ("Q4_K ffn_down_exps[0]", "blk.0.ffn_down_exps.weight", 512)];
    for (label, name, mr) in mats {
        let w = load(gg, s, name, mr);
        let t = gg.tensor(name).unwrap();
        let raw = &t.data[..w.rows * w.ty.row_bytes(w.k)];
        let dq = if w.ty == GgmlType::BF16 { raw.chunks(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() } else { dequant(w.ty, raw, w.rows, w.k) };
        let xb = xbufs(s, w.k, 11);
        let xf: Vec<f32> = download(s, &xb.f, 8 * w.k).unwrap();
        let want: Vec<Vec<f64>> = (0..8).map(|c| (0..w.rows).map(|r| (0..w.k).map(|i| dq[r * w.k + i] as f64 * xf[c * w.k + i] as f64).sum()).collect()).collect();
        let dy = DevBuf::new(4 * 8 * w.rows * 4).unwrap();
        let t1 = DevBuf::new(w.rows * 4).unwrap();
        let (t1e, t1v) = if w.ty == GgmlType::BF16 { (None, vec![]) } else {
            fast.gemv(s, w.ty, w.buf.ptr, xb.f.ptr, t1.ptr, w.rows, w.k).unwrap();
            let r = download(s, &t1, w.rows).unwrap(); (Some(err(&r, &want[0])), r) };
        let mut m1: Vec<f32> = vec![];
        for m in MS {
            v.quant(s, xb.f.ptr, w.k, xb.q.ptr, w.k, xb.d.ptr, w.k, 8).unwrap();
            let seg = Seg { w: w.buf.ptr, ty: w.ty, rows: w.rows, k: w.k, x: if direct(w.ty) { xb.f.ptr } else { xb.q.ptr }, xds: xb.d.ptr, xs: w.k, y: dy.ptr, ys: w.rows };
            let plan = v.plan(&[seg], m, 0).unwrap();
            s.memset(&dy, 0xff).unwrap();
            v.run(s, &plan).unwrap();
            let raw = download(s, &dy, 4 * 8 * w.rows).unwrap();
            let mut got = vec![0f32; 8 * w.rows];
            for j in 0..plan.ks[0] { for i in 0..8 * w.rows { got[i] += raw[j * 8 * w.rows + i]; } }
            let (mut mx, mut me) = (0f64, 0f64);
            for c in 0..m { let e = err(&got[c * w.rows..(c + 1) * w.rows], &want[c]); mx = mx.max(e.0); me = me.max(e.1); }
            if m == 1 { m1 = got[..w.rows].to_vec(); }
            let vs_t1 = if m == 1 && !t1v.is_empty() { let e = err(&got[..w.rows], &t1v.iter().map(|&x| x as f64).collect::<Vec<_>>()); format!("{:.2e}", e.0) } else { String::new() };
            let vs_m1 = if m > 1 { let d = got[..w.rows].iter().zip(&m1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max); format!("{d:.1e}") } else { String::new() };
            let (a, b) = t1e.map_or((String::new(), String::new()), |e| (format!("{:.2e}", e.0), format!("{:.2e}", e.1)));
            println!("{:30} {m:>3} {mx:>10.2e} {me:>10.2e}   {a:>10} {b:>10}   {vs_t1:>10} {vs_m1:>12}", format!("{label} {}x{}", w.rows, w.k));
            if m == 1 { /* t1 so na primeira linha */ }
        }
    }
}

// --------------------------------------------------------------------------------------------------------- layers
type Names = &'static [&'static str];
struct Group { name: &'static str, k: usize, mats: Names }
const GDN: [Group; 8] = [
    Group { name: "hc_attn_down", k: 8192, mats: &["hc_attn_down_inject.weight"] }, Group { name: "hc_attn_up", k: 256, mats: &["hc_attn_up.weight"] },
    Group { name: "qkv_gate+beta_alpha", k: 2048, mats: &["attn_qkv_gate.weight", "ssm_beta_alpha.weight"] }, Group { name: "ssm_out", k: 4096, mats: &["ssm_out.weight"] },
    Group { name: "hc_ffn_down", k: 8192, mats: &["hc_ffn_down_inject.weight"] }, Group { name: "hc_ffn_up", k: 256, mats: &["hc_ffn_up.weight"] },
    Group { name: "router+shexp gate/up", k: 2048, mats: &["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight"] },
    Group { name: "shexp_down", k: 512, mats: &["ffn_down_shexp.weight"] }];
const ATT: [Group; 8] = [
    Group { name: "hc_attn_down", k: 8192, mats: &["hc_attn_down_inject.weight"] }, Group { name: "hc_attn_up", k: 256, mats: &["hc_attn_up.weight"] },
    Group { name: "q+k+v+indexer", k: 2048, mats: &["attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"] },
    Group { name: "attn_output", k: 4096, mats: &["attn_output.weight"] },
    Group { name: "hc_ffn_down", k: 8192, mats: &["hc_ffn_down_inject.weight"] }, Group { name: "hc_ffn_up", k: 256, mats: &["hc_ffn_up.weight"] },
    Group { name: "router+shexp gate/up", k: 2048, mats: &["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight"] },
    Group { name: "shexp_down", k: 512, mats: &["ffn_down_shexp.weight"] }];

struct Layer { w: HashMap<&'static str, W> }
fn load_layer(gg: &Gguf, s: &Stream, il: usize, groups: &[Group]) -> Layer {
    let mut w = HashMap::new();
    for g in groups { for &n in g.mats { w.entry(n).or_insert_with(|| load(gg, s, &format!("blk.{il}.{n}"), usize::MAX)); } }
    Layer { w }
}

struct Ws { x: HashMap<usize, Xb>, y: HashMap<&'static str, DevBuf> }
fn workspace(s: &Stream, layers: &[&Layer]) -> Ws {
    let mut x = HashMap::new();
    for k in [256, 512, 2048, 4096, 8192] { x.insert(k, xbufs(s, k, 3)); }
    let mut y = HashMap::new();
    for l in layers { for (n, w) in &l.w { y.entry(*n).or_insert_with(|| DevBuf::new(4 * 8 * w.rows * 4).unwrap()); } }
    Ws { x, y }
}
fn segs_of(l: &Layer, ws: &Ws, g: &Group, only: Option<usize>) -> Vec<Seg> {
    let xb = &ws.x[&g.k];
    g.mats.iter().enumerate().filter(|(i, _)| only.is_none_or(|o| o == *i)).map(|(_, n)| { let w = &l.w[n];
        assert_eq!(w.k, g.k, "{n}");
        Seg { w: w.buf.ptr, ty: w.ty, rows: w.rows, k: w.k, x: if direct(w.ty) { xb.f.ptr } else { xb.q.ptr }, xds: xb.d.ptr, xs: w.k, y: ws.y[n].ptr, ys: w.rows } }).collect()
}
fn bytes_of(l: &Layer, g: &Group) -> f64 { g.mats.iter().map(|n| l.w[n].bytes as f64).sum() }

// ----------------------------------------------------------------------------------------------------------- base
fn base(gg: &Gguf, s: &Stream) {
    let fast = Fast::new().unwrap();
    println!("== base: Fast::gemv_t de hoje (uma matriz por lancamento; x f32 quantizado dentro de cada bloco), grafo de 8 camadas GDN / 4 de atencao");
    run_layers(gg, s, |ls, ws, groups, m| {
        let mut out = vec![];
        for g in groups.iter() {
            let gr = capture(s, || { for l in ls.iter() { for n in g.mats { let w = &l.w[n]; if w.ty == GgmlType::BF16 { continue; }
                fast.gemv_t(s, w.ty, w.buf.ptr, ws.x[&g.k].f.ptr, g.k, ws.y[n].ptr, w.rows, w.k, m).unwrap(); } } });
            out.push(time_graph(s, &gr) / ls.len() as f64);
        }
        out
    }, true);
}

fn run_layers(gg: &Gguf, s: &Stream, mut f: impl FnMut(&[Layer], &Ws, &[Group; 8], usize) -> Vec<f64>, bf16_note: bool) {
    let gdn: Vec<Layer> = [0usize, 1, 2, 4, 5, 6, 8, 9].iter().map(|&il| load_layer(gg, s, il, &GDN)).collect();
    let att: Vec<Layer> = [3usize, 7, 11, 15].iter().map(|&il| load_layer(gg, s, il, &ATT)).collect();
    let all: Vec<&Layer> = gdn.iter().chain(att.iter()).collect();
    let ws = workspace(s, &all);
    let mib = |ls: &[Layer]| ls.iter().map(|l| l.w.values().map(|w| w.buf.bytes).sum::<usize>()).sum::<usize>() as f64 / 1048576.0;
    println!("pesos na GPU: {} camadas GDN {:.0} MiB + {} de atencao {:.0} MiB (repacked, uma copia)", gdn.len(), mib(&gdn), att.len(), mib(&att));
    if bf16_note { println!("(BF16 do indexer fora do baseline: Fast nao tem kernel BF16)"); }
    let mut tot = [[0f64; 5]; 2];
    for (ki, (name, ls, groups)) in [("GDN", &gdn, &GDN), ("ATN", &att, &ATT)].into_iter().enumerate() {
        println!("\n-- camada {name}: us por camada (media dos grupos nas {} camadas); GB/s = bytes dos pesos do GGUF / tempo", ls.len());
        print!("{:24} {:>7} {:>7}", "grupo", "MiB", "piso"); for m in MS { print!(" | m={m}: us   GB/s"); } println!();
        let res: Vec<Vec<f64>> = MS.iter().map(|&m| f(ls, &ws, groups, m)).collect();
        for (gi, g) in groups.iter().enumerate() {
            let b = bytes_of(&ls[0], g);
            print!("{:24} {:>7.2} {:>7.1}", g.name, b / 1048576.0, b / (CEIL * 1e3));
            for mi in 0..MS.len() { let us = res[mi][gi]; print!(" | {:>8.1} {:>6.0}", us, b / us / 1e3); }
            println!();
        }
        let b: f64 = groups.iter().map(|g| bytes_of(&ls[0], g)).sum();
        print!("{:24} {:>7.2} {:>7.1}", "TOTAL por camada", b / 1048576.0, b / (CEIL * 1e3));
        for mi in 0..MS.len() { let us: f64 = res[mi].iter().sum(); tot[ki][mi] = us; print!(" | {:>8.1} {:>6.0}", us, b / us / 1e3); }
        println!();
    }
    println!("\n-- 40 camadas (30 GDN + 10 atencao), so densos por camada (sem cabeca, PLE):");
    let (bg, ba) = (bytes_of_all(&gdn[0], &GDN), bytes_of_all(&att[0], &ATT));
    let floor = (30.0 * bg + 10.0 * ba) / (CEIL * 1e9) * 1e3;
    print!("piso {floor:.3} ms |");
    for mi in 0..MS.len() { let ms = (30.0 * tot[0][mi] + 10.0 * tot[1][mi]) / 1000.0; print!(" m={}: {:.3} ms ({:.0}% do piso -> {:.0} GB/s)  ", MS[mi], ms, floor / ms * 100.0, (30.0 * bg + 10.0 * ba) / (ms * 1e-3) / 1e9); }
    println!();
}
fn bytes_of_all(l: &Layer, gs: &[Group; 8]) -> f64 { gs.iter().map(|g| bytes_of(l, g)).sum() }

// ----------------------------------------------------------------------------------------------------------- time
fn nblk() -> usize { std::env::var("VB_NBLK").ok().and_then(|v| v.parse().ok()).unwrap_or(0) }
fn timeit(gg: &Gguf, s: &Stream, v: &Vdense, with_quant: bool) {
    let split = std::env::var("VB_SPLIT").is_ok_and(|v| v == "1");
    println!("== time: vdense (fusao horizontal{}) {}; grafo de 8 camadas GDN / 4 de atencao, pesos distintos", if split { " DESLIGADA: uma matriz por lancamento" } else { "" },
        if with_quant { "COM vd_quant como lancamento proprio por grupo" } else { "SEM a quantizacao de x (x ja quantizado: o que fica se a quantizacao fundir no produtor)" });
    let mut launches = [0usize; 2];
    let mut lay: Vec<(usize, bool, [f64; 2])> = vec![];
    run_layers(gg, s, |ls, ws, groups, m| {
        let mut out = vec![];
        let isg = groups[2].name.starts_with("qkv");
        let mut nl = 0;
        for g in groups.iter() {
            let plans: Vec<Vec<Plan>> = ls.iter().map(|l| {
                if split { (0..g.mats.len()).map(|i| v.plan(&segs_of(l, ws, g, Some(i)), m, nblk()).unwrap()).collect() }
                else { vec![v.plan(&segs_of(l, ws, g, None), m, nblk()).unwrap()] } }).collect();
            let xb = &ws.x[&g.k];
            let gr = capture(s, || { for ps in &plans {
                if with_quant { v.quant(s, xb.f.ptr, g.k, xb.q.ptr, g.k, xb.d.ptr, g.k, m).unwrap(); }
                for p in ps { v.run(s, p).unwrap(); } } });
            out.push(time_graph(s, &gr) / ls.len() as f64);
            nl += plans[0].iter().map(Vdense::launches).sum::<usize>() + usize::from(with_quant && g.mats.iter().any(|n| !direct(ls[0].w[n].ty)));
        }
        launches[usize::from(!isg)] = nl;
        if !split {
            let lp: Vec<Vec<Plan>> = ls.iter().map(|l| groups.iter().map(|g| v.plan(&segs_of(l, ws, g, None), m, nblk()).unwrap()).collect()).collect();
            let mut t = [0f64; 2];
            {
                let gr = capture(s, || { for ps in lp.iter() { for (gi, p) in ps.iter().enumerate() {
                    let xb = &ws.x[&groups[gi].k];
                    if with_quant { v.quant(s, xb.f.ptr, groups[gi].k, xb.q.ptr, groups[gi].k, xb.d.ptr, groups[gi].k, m).unwrap(); }
                    v.run(s, p).unwrap(); } } });
                t[0] = time_graph(s, &gr) / ls.len() as f64;
            }
            if !with_quant {
                let lq: Vec<_> = ls.iter().map(|l| { let ps: Vec<Plan> = groups.iter().map(|g| v.plan(&segs_of(l, ws, g, None), m, 82).unwrap()).collect();
                    v.layer(&ps.iter().collect::<Vec<_>>()).unwrap() }).collect();
                {   // conferencia: a camada 0 pelo kernel persistente == os mesmos grupos em lancamentos separados
                    let names: Vec<&str> = groups.iter().flat_map(|g| g.mats.iter().copied()).collect();
                    s.sync().unwrap();
                    for n in &names { s.memset(&ws.y[n], 0).unwrap(); }
                    for (gi, g) in groups.iter().enumerate() { let xb = &ws.x[&g.k]; v.quant(s, xb.f.ptr, g.k, xb.q.ptr, g.k, xb.d.ptr, g.k, m).unwrap(); v.run(s, &lp[0][gi]).unwrap(); }
                    s.sync().unwrap();
                    let refy: Vec<Vec<f32>> = names.iter().map(|n| download(s, &ws.y[n], 4 * 8 * ls[0].w[n].rows).unwrap()).collect();
                    for n in &names { s.memset(&ws.y[n], 0).unwrap(); }
                    v.run_layer(s, &lq[0]).unwrap();
                    s.sync().unwrap();
                    let mut dmax = 0f32; let mut nz = 0usize;
                    for (i, n) in names.iter().enumerate() { let got: Vec<f32> = download(s, &ws.y[n], 4 * 8 * ls[0].w[n].rows).unwrap();
                        for (a, b) in got.iter().zip(&refy[i]) { dmax = dmax.max((a - b).abs()); if *b != 0.0 { nz += 1; } } }
                    println!("conferencia m={m} {}: camada persistente vs grupos separados: diff max {dmax:.3e} em {nz} valores nao nulos", if isg { "GDN" } else { "ATN" });
                }
                let gr = capture(s, || { for l in lq.iter() { v.run_layer(s, l).unwrap(); } });
                t[1] = time_graph(s, &gr) / ls.len() as f64;
            }
            lay.push((m, isg, t));
        }
        out
    }, false);
    println!("lancamentos por camada (m=8): GDN {} / atencao {}", launches[0], launches[1]);
    if !lay.is_empty() {
        println!("\n-- camada inteira num grafo so (8 grupos em sequencia; um lancamento por grupo | kernel persistente por camada (barreira de grade, prefetch dos tiles do grupo seguinte; so sem quant)), us por camada e 40 camadas em ms");
        for m in MS {
            let g = |isg: bool, i: usize| lay.iter().find(|x| x.0 == m && x.1 == isg).unwrap().2[i];
            println!("m={m}: GDN {:.1} | {:.1} us ; ATN {:.1} | {:.1} us ; 40 camadas {:.3} | {:.3} ms", g(true, 0), g(true, 1), g(false, 0), g(false, 1),
                (30.0 * g(true, 0) + 10.0 * g(false, 0)) / 1000.0, (30.0 * g(true, 1) + 10.0 * g(false, 1)) / 1000.0);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------- head
fn head(gg: &Gguf, s: &Stream, v: &Vdense) {
    let rows = 100_000usize; // 100k x 2048 Q6_K = 168 MiB repacked (a cabeca inteira, 248.320 linhas, e ~417 MB)
    let w = load(gg, s, "output.weight", rows);
    let xb = xbufs(s, 2048, 3);
    let dy = DevBuf::new(8 * rows * 4).unwrap();
    println!("== cabeca Q6_K: {rows} linhas de {} (de 248320), {:.0} MiB", w.k, w.bytes as f64 / 1048576.0);
    for m in MS {
        let seg = Seg { w: w.buf.ptr, ty: w.ty, rows: w.rows, k: w.k, x: xb.q.ptr, xds: xb.d.ptr, xs: w.k, y: dy.ptr, ys: w.rows };
        let p = v.plan(&[seg], m, nblk()).unwrap();
        let g = capture(s, || { v.quant(s, xb.f.ptr, 2048, xb.q.ptr, 2048, xb.d.ptr, 2048, m).unwrap(); v.run(s, &p).unwrap(); });
        let us = time_graph(s, &g);
        println!("m={m}: {us:.1} us -> {:.0} GB/s ; piso {:.1} us ; cabeca inteira extrapolada {:.3} ms (piso {:.3} ms)", w.bytes as f64 / us / 1e3, w.bytes as f64 / (CEIL * 1e3),
            us * 248320.0 / rows as f64 / 1e3, 248320.0 * 2048.0 * 210.0 / 256.0 / (CEIL * 1e9) * 1e3);
    }
}

fn lat(s: &Stream, v: &Vdense) {
    let y = DevBuf::new(64).unwrap();
    for nb in [1usize, 82, 164, 328] {
        let g = capture(s, || { for _ in 0..100 { v.nop(s, y.ptr, nb).unwrap(); } });
        println!("vd_nop, {nb} blocos de 256: {:.2} us por lancamento num grafo de 100", time_graph(s, &g) / 100.0);
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "time".into());
    let used = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok()).unwrap_or(u32::MAX);
    if used > 4000 { eprintln!("GPU em {used} MiB (> 4000): nao rodo"); return; }
    let gg = Gguf::open(std::env::var("KING_MODEL").expect("KING_MODEL")).expect("gguf");
    let _dev = Device::new().unwrap();
    let (s, v) = (Stream::new().unwrap(), Vdense::new().unwrap());
    match mode.as_str() {
        "num" => numerics(&gg, &s, &v),
        "base" => base(&gg, &s),
        "time" => { if std::env::var("VB_NOQ").is_err() { timeit(&gg, &s, &v, true); } timeit(&gg, &s, &v, false); }
        "head" => head(&gg, &s, &v),
        "lat" => lat(&s, &v),
        _ => eprintln!("modo: num|base|time|head"),
    }
}
