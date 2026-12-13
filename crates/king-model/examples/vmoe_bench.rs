//! Fase V0a (docs/fase-v/v0a-moe.md): MoE da verificacao de m colunas com os pesos e o roteamento REAIS.
//! `vmoe_bench <union|numerics|time|all> --model GGUF --route PREFIXO [--gen P] [--layers a,b,..]`
//!   PREFIXO = o `QR_MOE_DUMP` de um `king` com QR_SLOW=1 (`PREFIXO.route`, e `PREFIXO.vec` com `QR_MOE_DUMP_LAYERS`).
//!   --gen P: primeira posicao gerada (antes dela e prompt; as janelas de colunas consecutivas comecam em P ou depois).
//!   union: tamanho real da uniao de T posicoes consecutivas (CPU, so o dump). numerics: erro contra o f64 dos pesos
//!   desquantizados e contra o MoE do T = 1 (dump). time: us por camada e GB/s sobre os bytes da uniao, m = 1, 2, 4, 8.
//! Pesos de camadas distintas (<= 640 MiB no total), so os experts que as 8 colunas da janela usam; ids viram slots do pool.
use king_cuda::{DevBuf, Device, Event, Graph, Stream};
use king_gguf::Gguf;
use king_model::gemv::ty_from_gguf;
use king_model::gemv_fast::{repack, repack_gate_up, repack_many};
use king_model::upload;
use king_model::vmoe::*;
use king_quant::GgmlType;
use std::collections::BTreeMap;

const CEIL: f64 = 884.0;

fn arg(name: &str) -> Option<String> { let a: Vec<String> = std::env::args().collect(); a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()) }

struct Layer { il: usize, experts: Vec<usize>, ids: Vec<i32>, wts: Vec<f32>, pos0: usize, gu: DevBuf, dn: DevBuf, shg: DevBuf, shd: DevBuf }

fn win(routes: &[Route], il: usize, pos0: usize) -> Option<Vec<&Route>> {
    let v: Vec<&Route> = (0..8).filter_map(|j| routes.iter().find(|r| r.layer as usize == il && r.pos as usize == pos0 + j)).collect();
    (v.len() == 8).then_some(v)
}

fn check_ty(g: &Gguf, il: usize) -> bool {
    let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).and_then(|t| ty_from_gguf(t.info.ty));
    t("ffn_gate_exps.weight") == Some(GgmlType::IQ4XS) && t("ffn_up_exps.weight") == Some(GgmlType::IQ4XS) && t("ffn_down_exps.weight") == Some(GgmlType::Q4K)
        && t("ffn_gate_shexp.weight") == Some(GgmlType::Q8_0) && t("ffn_up_shexp.weight") == Some(GgmlType::Q8_0) && t("ffn_down_shexp.weight") == Some(GgmlType::Q8_0)
}

/// pool de experts de uma janela de 8 colunas (so os usados) + shared; ids em slots do pool.
fn load_layer(g: &Gguf, s: &Stream, routes: &[Route], il: usize, pos0: usize) -> Result<Layer, String> {
    let w = win(routes, il, pos0).ok_or(format!("camada {il}: janela {pos0}..{} incompleta", pos0 + 8))?;
    let mut experts: Vec<usize> = w.iter().flat_map(|r| r.ids.iter().map(|&i| i as usize)).collect();
    experts.sort(); experts.dedup();
    let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).ok_or(format!("blk.{il}.{n}"));
    let (gt, ut, dt) = (t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?, t("ffn_down_exps.weight")?);
    let (gty, dty) = (ty_from_gguf(gt.info.ty).unwrap(), ty_from_gguf(dt.info.ty).unwrap());
    let (cols, rows) = (gt.info.shape[0] as usize, gt.info.shape[1] as usize);
    if (cols, rows) != (2048, 512) || gty != GgmlType::IQ4XS || dty != GgmlType::Q4K { return Err(format!("camada {il}: formato {gty:?}/{dty:?} {cols}x{rows}")); }
    let (eb, deb) = (rows * gty.row_bytes(cols), 2048 * dty.row_bytes(512));
    let take = |t: &[u8], eb: usize| experts.iter().flat_map(|&e| t[e * eb..(e + 1) * eb].to_vec()).collect::<Vec<u8>>();
    let gu = repack_gate_up(gty, &take(gt.data, eb), &take(ut.data, eb), experts.len(), rows, cols)?;
    let dn = repack_many(dty, &take(dt.data, deb), experts.len(), 2048, 512)?;
    assert_eq!((gu.len(), dn.len()), (experts.len() * GU_BYTES, experts.len() * DN_BYTES));
    let (sg, su, sd) = (t("ffn_gate_shexp.weight")?, t("ffn_up_shexp.weight")?, t("ffn_down_shexp.weight")?);
    let shg = repack(GgmlType::Q8_0, &[sg.data, su.data].concat(), 1024, 2048)?;
    let shd = repack(GgmlType::Q8_0, sd.data, 2048, 512)?;
    let slot = |e: i32| experts.iter().position(|&x| x == e as usize).unwrap() as i32;
    let ids = w.iter().flat_map(|r| r.ids.iter().map(|&e| slot(e))).collect();
    let wts = w.iter().flat_map(|r| r.wts.iter().copied()).collect();
    Ok(Layer { il, experts, ids, wts, pos0, gu: upload(s, &gu).map_err(|e| e.to_string())?, dn: upload(s, &dn).map_err(|e| e.to_string())?,
        shg: upload(s, &shg).map_err(|e| e.to_string())?, shd: upload(s, &shd).map_err(|e| e.to_string())? })
}

fn uni_of(l: &Layer, m: usize) -> usize { let mut v: Vec<i32> = l.ids[..m * 8].to_vec(); v.sort(); v.dedup(); v.len() }

// ----------------------------------------------------------------------------------------------------------------- union
fn union_stats(routes: &[Route], gen_from: usize) {
    println!("== union: tamanho real da uniao dos top-8 de T posicoes consecutivas (so posicoes geradas, pos >= {gen_from}); media sobre camadas e janelas");
    let mut by: BTreeMap<(u32, u32), [i32; 8]> = BTreeMap::new();
    for r in routes { by.insert((r.layer, r.pos), r.ids); }
    let layers: Vec<u32> = { let mut v: Vec<u32> = routes.iter().map(|r| r.layer).collect(); v.sort(); v.dedup(); v };
    let maxpos = routes.iter().map(|r| r.pos).max().unwrap_or(0) as usize;
    println!("{:>2} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}", "T", "media", "min", "max", "p10", "p90", "janelas");
    for t in 1..=8usize {
        let mut v: Vec<f64> = Vec::new();
        for &l in &layers { for p0 in gen_from..=maxpos.saturating_sub(t - 1) {
            let mut u: Vec<i32> = Vec::new();
            let mut ok = true;
            for j in 0..t { match by.get(&(l, (p0 + j) as u32)) { Some(ids) => u.extend_from_slice(ids), None => { ok = false; break } } }
            if ok { u.sort(); u.dedup(); v.push(u.len() as f64); }
        } }
        if v.is_empty() { continue; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        println!("{t:>2} {:>8.2} {:>8.0} {:>8.0} {:>8.0} {:>8.0} {n:>9}", v.iter().sum::<f64>() / n as f64, v[0], v[n - 1], v[n / 10], v[n * 9 / 10]);
    }
}

// --------------------------------------------------------------------------------------------------------------- numerics
fn dequant(ty: GgmlType, src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = ty.row_bytes(cols);
    let mut w = vec![0f32; rows * cols];
    for r in 0..rows { king_quant::dequant_row(ty, &src[r * rb..(r + 1) * rb], &mut w[r * cols..(r + 1) * cols]).unwrap(); }
    w
}
fn err(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut mx, mut me, mut sr, mut mr) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) { let e = (*g as f64 - w).abs(); mx = mx.max(e); me += e; sr += w.abs(); mr = mr.max(w.abs()); }
    (mx / mr.max(1e-30), me / sr.max(1e-30))
}
fn matvec(w: &[f32], x: &[f64], rows: usize, cols: usize) -> Vec<f64> { (0..rows).map(|r| w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect() }

fn numerics(g: &Gguf, v: &Vmoe, s: &Stream, routes: &[Route], vecs: &[Vecs], gen_from: usize) {
    println!("== numerics: MoE roteado (e shared) de m colunas CONSECUTIVAS reais; erro = max|e| / max|ref| (media: mean|e| / mean|ref|)");
    println!("   ref f64 = pesos desquantizados, x f32; T=1 = saida do MoE do caminho de decode (slow, x f32) no dump");
    println!("{:>5} {:>2} {:>5} {:>10} {:>10} {:>10} {:>10}   {:>10} {:>10}", "camada", "m", "uniao", "max/f64", "med/f64", "max/T=1", "med/T=1", "sh max/f64", "sh max/T=1");
    let mut layers: Vec<usize> = vecs.iter().map(|x| x.layer).collect(); layers.sort(); layers.dedup();
    for il in layers {
        let maxpos = vecs.iter().filter(|x| x.layer == il).map(|x| x.pos).max().unwrap();
        let pos0 = maxpos.saturating_sub(7).max(gen_from);
        let l = match load_layer(g, s, routes, il, pos0) { Ok(l) => l, Err(e) => { println!("{il:>5}: {e}"); continue } };
        let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).unwrap();
        let (gw, uw, dw) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
        let (geb, deb) = (512 * GgmlType::IQ4XS.row_bytes(2048), 2048 * GgmlType::Q4K.row_bytes(512));
        let deq: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = l.experts.iter().map(|&e| (
            dequant(GgmlType::IQ4XS, &gw.data[e * geb..(e + 1) * geb], 512, 2048), dequant(GgmlType::IQ4XS, &uw.data[e * geb..(e + 1) * geb], 512, 2048),
            dequant(GgmlType::Q4K, &dw.data[e * deb..(e + 1) * deb], 2048, 512))).collect();
        let (shgw, shuw, shdw) = (t("ffn_gate_shexp.weight"), t("ffn_up_shexp.weight"), t("ffn_down_shexp.weight"));
        let (sg, su, sd) = (dequant(GgmlType::Q8_0, shgw.data, 512, 2048), dequant(GgmlType::Q8_0, shuw.data, 512, 2048), dequant(GgmlType::Q8_0, shdw.data, 2048, 512));
        let xs: Vec<&Vecs> = (0..8).map(|j| vecs.iter().find(|x| x.layer == il && x.pos == pos0 + j).unwrap()).collect();
        let xh: Vec<f32> = xs.iter().flat_map(|x| x.x.iter().copied()).collect();
        let (dx, dids, dwts) = (upload(s, &xh).unwrap(), upload(s, &l.ids).unwrap(), upload(s, &l.wts).unwrap());
        let (ws, dh, dy, dp) = (DevBuf::new(WS_BYTES.max(8192)).unwrap(), DevBuf::new(H_BYTES).unwrap(), DevBuf::new(8 * 2048 * 4).unwrap(), DevBuf::new(PBUF_BYTES).unwrap());
        let (dshh, dshy) = (DevBuf::new(8 * 512 * 4).unwrap(), DevBuf::new(8 * 2048 * 4).unwrap());
        // referencia f64 por coluna (uma vez para as 8)
        let mut refm = vec![vec![0f64; 2048]; 8];
        let mut refs = vec![vec![0f64; 2048]; 8];
        for c in 0..8 {
            let x: Vec<f64> = xs[c].x.iter().map(|&v| v as f64).collect();
            for k in 0..8 {
                let e = l.ids[c * 8 + k] as usize;
                let (gg, uu) = (matvec(&deq[e].0, &x, 512, 2048), matvec(&deq[e].1, &x, 512, 2048));
                let hh: Vec<f64> = (0..512).map(|i| gg[i] / (1.0 + (-gg[i]).exp()) * uu[i] * l.wts[c * 8 + k] as f64).collect();
                let o = matvec(&deq[e].2, &hh, 2048, 512);
                for r in 0..2048 { refm[c][r] += o[r]; }
            }
            let (gg, uu) = (matvec(&sg, &x, 512, 2048), matvec(&su, &x, 512, 2048));
            let hh: Vec<f64> = (0..512).map(|i| gg[i] / (1.0 + (-gg[i]).exp()) * uu[i]).collect();
            refs[c] = matvec(&sd, &hh, 2048, 512);
        }
        for m in [1usize, 2, 4, 8] {
            for mode in [0, 1] {
                v.gu(s, l.gu.ptr, GU_BYTES as u64, dids.ptr, dwts.ptr, dx.ptr, m, ws.ptr, dh.ptr, if mode == 0 { dy.ptr } else { dp.ptr }, 0).unwrap();
                v.dn(s, l.dn.ptr, DN_BYTES as u64, ws.ptr, dh.ptr, m, if mode == 0 { dy.ptr } else { dp.ptr }, mode, 0).unwrap();
                if mode == 1 { v.red(s, dp.ptr, dy.ptr, m).unwrap(); }
                v.sh_gu(s, l.shg.ptr, dx.ptr, m, dshh.ptr).unwrap();
                v.sh_dn(s, l.shd.ptr, dshh.ptr, m, dshy.ptr).unwrap();
                let got = king_model::download(s, &dy, m * 2048).unwrap();
                let gsh = king_model::download(s, &dshy, m * 2048).unwrap();
                let (want_f, want_1): (Vec<f64>, Vec<f64>) = (refm[..m].concat(), (0..m).flat_map(|c| xs[c].moe.iter().map(|&x| x as f64).collect::<Vec<_>>()).collect());
                let (e64, e1) = (err(&got, &want_f), err(&got, &want_1));
                let (s64, s1) = (err(&gsh, &refs[..m].concat()), err(&gsh, &(0..m).flat_map(|c| xs[c].sh.iter().map(|&x| x as f64).collect::<Vec<_>>()).collect::<Vec<_>>()));
                println!("{il:>5} {m:>2} {:>5} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e}   {:>10.2e} {:>10.2e}   {}", uni_of(&l, m), e64.0, e64.1, e1.0, e1.1, s64.0, s1.0, if mode == 0 { "atomico" } else { "2 fases" });
            }
        }
        // o proprio T=1 (slow) contra o f64: o piso de erro do dump (x f32, pesos f32 contra f32 do GEMV)
        let t1: Vec<f64> = xs.iter().flat_map(|x| x.moe.iter().map(|&v| v as f64).collect::<Vec<_>>()).collect();
        let e = err(&xs.iter().flat_map(|x| x.moe.clone()).collect::<Vec<f32>>(), &refm.concat());
        let _ = t1;
        println!("{il:>5}  (T=1 do dump contra o f64: max {:.2e}, med {:.2e})", e.0, e.1);
    }
}

// ----------------------------------------------------------------------------------------------------------------- tempo
fn time_graph(s: &Stream, g: &Graph, n: usize) -> f64 {
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_millis() < 300 { for _ in 0..8 { g.launch(s).unwrap(); } s.sync().unwrap(); }
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    let mut v = Vec::new();
    for _ in 0..21 { s.record(&a).unwrap(); for _ in 0..8 { g.launch(s).unwrap(); } s.record(&b).unwrap(); b.sync().unwrap(); v.push(b.elapsed_ms(&a).unwrap() as f64 / 8.0); }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[10] * 1000.0 / n as f64
}
fn capture(s: &Stream, f: impl FnOnce()) -> Graph { s.begin_capture().unwrap(); f(); s.end_capture().unwrap() }

struct Bufs { ids: DevBuf, wts: DevBuf, x: DevBuf, ws: DevBuf, h: DevBuf, y: DevBuf, p: DevBuf, shh: DevBuf, shy: DevBuf }

fn timing(g: &Gguf, v: &Vmoe, s: &Stream, routes: &[Route], gen_from: usize, want: &[usize]) {
    println!("== time: {} camadas distintas, janelas reais de 8 posicoes consecutivas; m = primeiras m posicoes; us por camada (mediana de graph)", want.len());
    let maxpos = routes.iter().map(|r| r.pos).max().unwrap() as usize;
    let span = maxpos.saturating_sub(gen_from + 8).max(1);
    let mut layers = Vec::new();
    for (i, &il) in want.iter().enumerate() {
        if !check_ty(g, il) { println!("camada {il} pulada (formato)"); continue; }
        let pos0 = gen_from + (i * 17) % span;
        match load_layer(g, s, routes, il, pos0) { Ok(l) => layers.push(l), Err(e) => println!("{e}") }
    }
    let mib: usize = layers.iter().map(|l| l.gu.bytes + l.dn.bytes + l.shg.bytes + l.shd.bytes).sum::<usize>() >> 20;
    println!("pesos na VRAM: {mib} MiB em {} camadas (janelas: {})", layers.len(), layers.iter().map(|l| format!("L{}@{}", l.il, l.pos0)).collect::<Vec<_>>().join(" "));
    assert!(mib <= 640, "pesos {mib} MiB > 640");
    let n = layers.len();
    let bufs: Vec<Bufs> = layers.iter().map(|l| {
        let xs: Vec<f32> = (0..8 * 2048).map(|i| ((i as u32).wrapping_mul(2654435761) >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0).collect();
        Bufs { ids: upload(s, &l.ids).unwrap(), wts: upload(s, &l.wts).unwrap(), x: upload(s, &xs).unwrap(), ws: DevBuf::new(8192).unwrap(), h: DevBuf::new(H_BYTES).unwrap(),
            y: DevBuf::new(8 * 2048 * 4).unwrap(), p: DevBuf::new(PBUF_BYTES).unwrap(), shh: DevBuf::new(8 * 512 * 4).unwrap(), shy: DevBuf::new(8 * 2048 * 4).unwrap() }
    }).collect();
    println!("{:>2} {:>6} | {:>8} {:>8} {:>8} | {:>7} {:>7} | {:>7} {:>7} {:>7} {:>6} | {:>9} {:>8} | {:>7} {:>7}",
        "m", "uniao", "total", "atomico", "2fases", "gu", "dn", "piso", "GB/s", "x piso", "", "load-only", "x piso", "shared", "ms/40");
    for m in [1usize, 2, 4, 8] {
        let uni = layers.iter().map(|l| uni_of(l, m) as f64).sum::<f64>() / n as f64;
        let bytes = uni * (GU_BYTES + DN_BYTES) as f64;
        let floor = bytes / CEIL / 1e3;
        let run = |part: u8, mode: i32, diag: i32| -> f64 {
            let gr = capture(s, || for (l, b) in layers.iter().zip(&bufs) {
                let yb = if mode == 0 { b.y.ptr } else { b.p.ptr };
                if part & 1 != 0 { v.gu(s, l.gu.ptr, GU_BYTES as u64, b.ids.ptr, b.wts.ptr, b.x.ptr, m, b.ws.ptr, b.h.ptr, yb, diag).unwrap(); }
                if part & 2 != 0 { v.dn(s, l.dn.ptr, DN_BYTES as u64, b.ws.ptr, b.h.ptr, m, yb, mode, diag).unwrap(); }
                if part == 3 && mode == 1 { v.red(s, b.p.ptr, b.y.ptr, m).unwrap(); }
            });
            time_graph(s, &gr, n)
        };
        // dn sozinho precisa de um ws valido: roda o gu uma vez antes (fora do grafo)
        for (l, b) in layers.iter().zip(&bufs) { v.gu(s, l.gu.ptr, GU_BYTES as u64, b.ids.ptr, b.wts.ptr, b.x.ptr, m, b.ws.ptr, b.h.ptr, b.y.ptr, 0).unwrap(); }
        s.sync().unwrap();
        let (tot, t2f) = (run(3, 0, 0), run(3, 1, 0));
        let (gu_us, dn_us) = (run(1, 0, 0), run(2, 0, 0));
        let lo = run(3, 0, 1);
        let (lo_gu, lo_dn, d2, d3) = (run(1, 0, 1), run(2, 0, 1), run(3, 0, 2), run(3, 0, 3));
        println!("   m={m}: so cargas gu {lo_gu:.1} dn {lo_dn:.1} | sem LDS de x (diag 2) {d2:.1} | so decodifica (diag 3) {d3:.1} us (atomico total {tot:.1})");
        let sh = { let gr = capture(s, || for (l, b) in layers.iter().zip(&bufs) { v.sh_gu(s, l.shg.ptr, b.x.ptr, m, b.shh.ptr).unwrap(); v.sh_dn(s, l.shd.ptr, b.shh.ptr, m, b.shy.ptr).unwrap(); }); time_graph(s, &gr, n) };
        println!("{m:>2} {uni:>6.2} | {tot:>8.1} {tot:>8.1} {t2f:>8.1} | {gu_us:>7.1} {dn_us:>7.1} | {floor:>7.1} {:>7.0} {:>7.2} {:>6} | {lo:>9.1} {:>8.2} | {sh:>7.1} {:>7.2}",
            bytes / (tot * 1e-6) / 1e9, tot / floor, "", lo / floor, 40.0 * (tot + sh) / 1e3);
    }
    println!("(total = atomico; 2fases = down com parciais + reducao; gu/dn = kernels isolados; load-only = os mesmos kernels sem conta; piso = bytes da uniao a {CEIL} GB/s; ms/40 = 40 x (total + shared))");
}

fn main() {
    let arg0 = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let model = arg("--model").or_else(|| std::env::var("KING_MODEL").ok()).expect("--model GGUF");
    let pre = arg("--route").expect("--route PREFIXO");
    let gen_from: usize = arg("--gen").and_then(|x| x.parse().ok()).unwrap_or(0);
    let routes = read_route(&format!("{pre}.route")).unwrap();
    println!("{} registros de roteamento, {} posicoes", routes.len(), routes.iter().map(|r| r.pos).max().map_or(0, |m| m + 1));
    if arg0 == "union" || arg0 == "all" { union_stats(&routes, gen_from); }
    if arg0 == "union" { return; }
    let g = Gguf::open(&model).expect("gguf");
    let dev = Device::new().unwrap();
    let (free, _) = dev.mem_info().unwrap();
    assert!(free >> 20 > 640 + 1536 + 64, "VRAM livre {} MiB", free >> 20);
    println!("{} | VRAM livre {} MiB", dev.name().unwrap(), free >> 20);
    let (v, s) = (Vmoe::new(std::env::var("VO_BPS").ok().and_then(|x| x.parse().ok()).unwrap_or(2u32) * dev.attr(16).unwrap() as u32).unwrap(), Stream::new().unwrap());
    if arg0 == "numerics" || arg0 == "all" {
        let vecs = read_vecs(&format!("{pre}.vec")).unwrap();
        numerics(&g, &v, &s, &routes, &vecs, gen_from);
    }
    if arg0 == "time" || arg0 == "all" {
        let want: Vec<usize> = arg("--layers").map(|l| l.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 5, 10, 14, 19, 24, 29, 34]);
        timing(&g, &v, &s, &routes, gen_from, &want);
    }
}
