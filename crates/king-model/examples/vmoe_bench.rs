//! Fase V0a (docs/fase-v/v0a-moe.md): MoE da verificacao de m colunas com os pesos e o roteamento REAIS.
//! `vmoe_bench <union|numerics|time|all> --model GGUF --route PREFIXO [--gen P] [--layers a,b,..]`
//!   PREFIXO = o `QR_MOE_DUMP` de um `king` com QR_SLOW=1 (`PREFIXO.route`, e `PREFIXO.vec` com `QR_MOE_DUMP_LAYERS`).
//!   --gen P: primeira posicao gerada (antes dela e prompt; as janelas de colunas consecutivas comecam em P ou depois).
//!   types: formatos de gate/up/down por camada (sem GPU). q5: numerica do kernel fundido em camadas Q5_K com rota sintetica.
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

struct Layer { gq5: bool, dq5: bool, il: usize, experts: Vec<usize>, ids: Vec<i32>, wts: Vec<f32>, pos0: usize, gu: DevBuf, dn: DevBuf, shg: DevBuf, shd: DevBuf }

fn win(routes: &[Route], il: usize, pos0: usize) -> Option<Vec<&Route>> {
    let v: Vec<&Route> = (0..8).filter_map(|j| routes.iter().find(|r| r.layer as usize == il && r.pos as usize == pos0 + j)).collect();
    (v.len() == 8).then_some(v)
}

fn tys(g: &Gguf, il: usize) -> Option<(GgmlType, GgmlType, bool)> {
    let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).and_then(|t| ty_from_gguf(t.info.ty));
    let (gt, ut, dt) = (t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?, t("ffn_down_exps.weight")?);
    let sh = t("ffn_gate_shexp.weight") == Some(GgmlType::Q8_0) && t("ffn_up_shexp.weight") == Some(GgmlType::Q8_0) && t("ffn_down_shexp.weight") == Some(GgmlType::Q8_0);
    (gt == ut && matches!(gt, GgmlType::IQ4XS | GgmlType::Q5K) && matches!(dt, GgmlType::Q4K | GgmlType::Q5K)).then_some((gt, dt, sh))
}
/// camada com os formatos do caminho padrao (os kernels gu/dn separados so entendem esses)
fn check_ty(g: &Gguf, il: usize) -> bool { tys(g, il) == Some((GgmlType::IQ4XS, GgmlType::Q4K, true)) }

/// pool de experts de uma janela de 8 colunas (so os usados) + shared; ids em slots do pool.
fn load_layer(g: &Gguf, s: &Stream, routes: &[Route], il: usize, pos0: usize) -> Result<Layer, String> {
    let w = win(routes, il, pos0).ok_or(format!("camada {il}: janela {pos0}..{} incompleta", pos0 + 8))?;
    let mut experts: Vec<usize> = w.iter().flat_map(|r| r.ids.iter().map(|&i| i as usize)).collect();
    experts.sort(); experts.dedup();
    let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).ok_or(format!("blk.{il}.{n}"));
    let sil = if tys(g, il).is_some_and(|x| x.2) { il } else { 0 };   // shexp que nao e Q8_0 (bloco MTP): usa o da camada 0
    let ts = |n: &str| g.tensor(&format!("blk.{sil}.{n}")).ok_or(format!("blk.{sil}.{n}"));
    let (gt, ut, dt) = (t("ffn_gate_exps.weight")?, t("ffn_up_exps.weight")?, t("ffn_down_exps.weight")?);
    let (gty, dty) = (ty_from_gguf(gt.info.ty).unwrap(), ty_from_gguf(dt.info.ty).unwrap());
    let (cols, rows) = (gt.info.shape[0] as usize, gt.info.shape[1] as usize);
    if (cols, rows) != (2048, 512) || tys(g, il).is_none() { return Err(format!("camada {il}: formato {gty:?}/{dty:?} {cols}x{rows}")); }
    let (gq5, dq5) = (gty == GgmlType::Q5K, dty == GgmlType::Q5K);
    let (eb, deb) = (rows * gty.row_bytes(cols), 2048 * dty.row_bytes(512));
    let take = |t: &[u8], eb: usize| experts.iter().flat_map(|&e| t[e * eb..(e + 1) * eb].to_vec()).collect::<Vec<u8>>();
    let gu = repack_gate_up(gty, &take(gt.data, eb), &take(ut.data, eb), experts.len(), rows, cols)?;
    let dn = repack_many(dty, &take(dt.data, deb), experts.len(), 2048, 512)?;
    assert_eq!((gu.len(), dn.len()), (experts.len() * gu_bytes(gq5), experts.len() * dn_bytes(dq5)));
    let (sg, su, sd) = (ts("ffn_gate_shexp.weight")?, ts("ffn_up_shexp.weight")?, ts("ffn_down_shexp.weight")?);
    let shg = repack(GgmlType::Q8_0, &[sg.data, su.data].concat(), 1024, 2048)?;
    let shd = repack(GgmlType::Q8_0, sd.data, 2048, 512)?;
    let slot = |e: i32| experts.iter().position(|&x| x == e as usize).unwrap() as i32;
    let ids = w.iter().flat_map(|r| r.ids.iter().map(|&e| slot(e))).collect();
    let wts = w.iter().flat_map(|r| r.wts.iter().copied()).collect();
    Ok(Layer { gq5, dq5, il, experts, ids, wts, pos0, gu: upload(s, &gu).map_err(|e| e.to_string())?, dn: upload(s, &dn).map_err(|e| e.to_string())?,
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

/// int8 por bloco de 32 como o kernel (escala = amax/127, arredonda ao par), de volta em f64: a entrada exata que a conta inteira enxerga.
fn q8_round(v: &[f64]) -> Vec<f64> {
    v.chunks(32).flat_map(|b| {
        let a = b.iter().fold(0f32, |m, &x| m.max((x as f32).abs()));
        let (inv, sc) = (if a > 0.0 { 127f32 / a } else { 0.0 }, a * (1.0 / 127.0));
        b.iter().map(move |&x| ((x as f32 * inv).round_ties_even() * sc) as f64).collect::<Vec<_>>()
    }).collect()
}
fn silu(v: f64) -> f64 { v / (1.0 + (-v).exp()) }

/// Numerica do kernel fundido (e, nas camadas padrao com dump, dos kernels separados). Tres referencias por coluna, todas com os pesos
/// desquantizados em f64: `f64` (x e h em f32/f64), `q8` (x e h*peso passados por int8 como o kernel: o erro que sobra do kernel e
/// so a ordem das somas em f32) e, quando ha dump, o T=1 do King. `synth`: rota e x sinteticos (camadas sem dump, p. ex. Q5_K).
fn numerics(g: &Gguf, v: &Vmoe, s: &Stream, routes: &[Route], vecs: &[Vecs], gen_from: usize, layers: &[usize], synth: bool) {
    println!("== numerics: MoE roteado e shared de m colunas CONSECUTIVAS; erro = max|e| / max|ref| (media: mean|e| / mean|ref|)");
    println!("   f64 = pesos desquantizados, x f32; q8 = mesma conta com x e h*peso em int8 (o kernel sem o erro do int8); T=1 = decode do King (dump)");
    println!("{:>5} {:>6} {:>2} {:>5} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} {:>9}  {}",
        "camada", "formato", "m", "uniao", "ker/q8 mx", "med", "ker/f64 mx", "med", "q8/f64 mx", "med", "ker/T1 mx", "med", "sh k/q8", "sh k/f64", "sh q8/f64", "kernel");
    for &il in layers {
        let pos0 = if synth { 0 } else { vecs.iter().filter(|x| x.layer == il).map(|x| x.pos).max().map_or(0, |mp| mp.saturating_sub(7).max(gen_from)) };
        let l = match load_layer(g, s, routes, il, pos0) { Ok(l) => l, Err(e) => { println!("{il:>5}: {e}"); continue } };
        let t = |n: &str| g.tensor(&format!("blk.{il}.{n}")).unwrap();
        let (gw, uw, dw) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
        let (gty, dty) = (ty_from_gguf(gw.info.ty).unwrap(), ty_from_gguf(dw.info.ty).unwrap());
        let (geb, deb) = (512 * gty.row_bytes(2048), 2048 * dty.row_bytes(512));
        let deq: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = l.experts.iter().map(|&e| (
            dequant(gty, &gw.data[e * geb..(e + 1) * geb], 512, 2048), dequant(gty, &uw.data[e * geb..(e + 1) * geb], 512, 2048),
            dequant(dty, &dw.data[e * deb..(e + 1) * deb], 2048, 512))).collect();
        let sil = if tys(g, il).is_some_and(|x| x.2) { il } else { 0 };
        let ts = |n: &str| g.tensor(&format!("blk.{sil}.{n}")).unwrap();
        let (shgw, shuw, shdw) = (ts("ffn_gate_shexp.weight"), ts("ffn_up_shexp.weight"), ts("ffn_down_shexp.weight"));
        let (sg, su, sd) = (dequant(GgmlType::Q8_0, shgw.data, 512, 2048), dequant(GgmlType::Q8_0, shuw.data, 512, 2048), dequant(GgmlType::Q8_0, shdw.data, 2048, 512));
        let xcols: Vec<Vec<f32>> = if synth {
            (0..8).map(|c| (0..2048).map(|i| (((i * 8 + c) as u32).wrapping_mul(2654435761) >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0).collect()).collect()
        } else { (0..8).map(|j| vecs.iter().find(|x| x.layer == il && x.pos == pos0 + j).unwrap().x.clone()).collect() };
        let t1: Vec<Option<(&[f32], &[f32])>> = (0..8).map(|j| if synth { None } else { vecs.iter().find(|x| x.layer == il && x.pos == pos0 + j).map(|x| (&x.moe[..], &x.sh[..])) }).collect();
        let xh: Vec<f32> = xcols.concat();
        let (dx, dids, dwts) = (upload(s, &xh).unwrap(), upload(s, &l.ids).unwrap(), upload(s, &l.wts).unwrap());
        let (ws, dh, dy, dp) = (DevBuf::new(WS_BYTES.max(8192)).unwrap(), DevBuf::new(H_BYTES).unwrap(), DevBuf::new(8 * 2048 * 4).unwrap(), DevBuf::new(PBUF_BYTES).unwrap());
        let (dshh, dshy) = (DevBuf::new(8 * 512 * 4).unwrap(), DevBuf::new(8 * 2048 * 4).unwrap());
        let dsy = upload(s, &[0u32; 72]).unwrap();
        // referencias por coluna (uma vez para as 8): f64 e q8, do roteado e do shared
        let (mut rf, mut rq, mut sf, mut sq) = (vec![vec![0f64; 2048]; 8], vec![vec![0f64; 2048]; 8], vec![vec![]; 8], vec![vec![]; 8]);
        for c in 0..8 {
            let x: Vec<f64> = xcols[c].iter().map(|&v| v as f64).collect();
            let xq = q8_round(&x);
            for k in 0..8 {
                let e = l.ids[c * 8 + k] as usize;
                let wt = l.wts[c * 8 + k] as f64;
                for (xx, out, quant) in [(&x, &mut rf[c], false), (&xq, &mut rq[c], true)] {
                    let (gg, uu) = (matvec(&deq[e].0, xx, 512, 2048), matvec(&deq[e].1, xx, 512, 2048));
                    let mut hh: Vec<f64> = (0..512).map(|i| silu(gg[i]) * uu[i] * wt).collect();
                    if quant { hh = q8_round(&hh); }
                    let o = matvec(&deq[e].2, &hh, 2048, 512);
                    for r in 0..2048 { out[r] += o[r]; }
                }
            }
            for (xx, out, quant) in [(&x, &mut sf[c], false), (&xq, &mut sq[c], true)] {
                let (gg, uu) = (matvec(&sg, xx, 512, 2048), matvec(&su, xx, 512, 2048));
                let mut hh: Vec<f64> = (0..512).map(|i| silu(gg[i]) * uu[i]).collect();
                if quant { hh = q8_round(&hh); }
                *out = matvec(&sd, &hh, 2048, 512);
            }
        }
        let fmt = format!("{}/{}", if l.gq5 { "Q5K" } else { "IQ4" }, if l.dq5 { "Q5K" } else { "Q4K" });
        let fl = |c: usize| -> Vec<f64> { (0..c).flat_map(|j| t1[j].map(|(a, _)| a.iter().map(|&x| x as f64).collect::<Vec<_>>()).unwrap_or_default()).collect() };
        for m in [1usize, 2, 4, 8] {
            let (wf, wq) = (rf[..m].concat(), rq[..m].concat());
            let (swf, swq) = (sf[..m].concat(), sq[..m].concat());
            let mut runs: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
            // fundido
            v.moe(s, l.gq5, l.dq5, l.gu.ptr, gu_bytes(l.gq5) as u64, l.dn.ptr, dn_bytes(l.dq5) as u64, l.shg.ptr, l.shd.ptr, dids.ptr, dwts.ptr, dx.ptr, m, dh.ptr, dshh.ptr, dy.ptr, dshy.ptr, dsy.ptr, 0, 0).unwrap();
            runs.push(("fundido", king_model::download(s, &dy, m * 2048).unwrap(), king_model::download(s, &dshy, m * 2048).unwrap()));
            // fundido de novo (contadores se zeram sozinhos? o mesmo resultado)
            v.moe(s, l.gq5, l.dq5, l.gu.ptr, gu_bytes(l.gq5) as u64, l.dn.ptr, dn_bytes(l.dq5) as u64, l.shg.ptr, l.shd.ptr, dids.ptr, dwts.ptr, dx.ptr, m, dh.ptr, dshh.ptr, dy.ptr, dshy.ptr, dsy.ptr, 1 << 8, 0).unwrap();
            runs.push(("fund sg1", king_model::download(s, &dy, m * 2048).unwrap(), king_model::download(s, &dshy, m * 2048).unwrap()));
            if check_ty(g, il) {
                for mode in [0, 1] {
                    let yb = if mode == 0 { dy.ptr } else { dp.ptr };
                    v.gu(s, l.gu.ptr, GU_BYTES as u64, dids.ptr, dwts.ptr, dx.ptr, m, ws.ptr, dh.ptr, yb, 0).unwrap();
                    v.dn(s, l.dn.ptr, DN_BYTES as u64, ws.ptr, dh.ptr, m, yb, mode, 0).unwrap();
                    if mode == 1 { v.red(s, dp.ptr, dy.ptr, m).unwrap(); }
                    v.sh_gu(s, l.shg.ptr, dx.ptr, m, dshh.ptr).unwrap(); v.sh_dn(s, l.shd.ptr, dshh.ptr, m, dshy.ptr).unwrap();
                    runs.push((if mode == 0 { "separado" } else { "2 fases" }, king_model::download(s, &dy, m * 2048).unwrap(), king_model::download(s, &dshy, m * 2048).unwrap()));
                }
            }
                        for (name, got, gsh) in &runs {
                let (kq, kf, qf) = (err(got, &wq), err(got, &wf), err(&wq.iter().map(|&x| x as f32).collect::<Vec<_>>(), &wf));
                let k1 = if t1.iter().take(m).all(|x| x.is_some()) { let e = err(got, &fl(m)); format!("{:>9.2e} {:>9.2e}", e.0, e.1) } else { format!("{:>9} {:>9}", "-", "-") };
                let (skq, skf, sqf) = (err(gsh, &swq), err(gsh, &swf), err(&swq.iter().map(|&x| x as f32).collect::<Vec<_>>(), &swf));
                println!("{il:>5} {fmt:>6} {m:>2} {:>5} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} | {k1} | {:>9.2e} {:>9.2e} {:>9.2e}  {name}",
                    uni_of(&l, m), kq.0, kq.1, kf.0, kf.1, qf.0, qf.1, skq.0, skf.0, sqf.0);
            }
        }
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

struct Bufs { sy: DevBuf, ids: DevBuf, wts: DevBuf, x: DevBuf, ws: DevBuf, h: DevBuf, y: DevBuf, p: DevBuf, shh: DevBuf, shy: DevBuf }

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
        Bufs { sy: upload(s, &[0u32; 72]).unwrap(), ids: upload(s, &l.ids).unwrap(), wts: upload(s, &l.wts).unwrap(), x: upload(s, &xs).unwrap(), ws: DevBuf::new(8192).unwrap(), h: DevBuf::new(H_BYTES).unwrap(),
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
        let fused = |pf: i32, diag: i32| -> f64 {
            let gr = capture(s, || for (l, b) in layers.iter().zip(&bufs) {
                v.moe(s, l.gq5, l.dq5, l.gu.ptr, gu_bytes(l.gq5) as u64, l.dn.ptr, dn_bytes(l.dq5) as u64, l.shg.ptr, l.shd.ptr, b.ids.ptr, b.wts.ptr, b.x.ptr, m, b.h.ptr, b.shh.ptr, b.y.ptr, b.shy.ptr, b.sy.ptr, pf, diag).unwrap();
            });
            time_graph(s, &gr, n)
        };
        let fl = (GU_BYTES + DN_BYTES) as f64 * uni + (layers[0].shg.bytes + layers[0].shd.bytes) as f64;
        let ffloor = fl / CEIL / 1e3;
        let mut fv = Vec::new();
        // (pf, sg): sg 0 = fence por item, 1 = sinal por rodada (barreira de bloco), 2 = SEM dependencias (so tempo; resultado errado)
        for (pf, sg) in [(0, 0), (0, 1), (8, 1), (0, 2)] { fv.push((pf, sg, fused(pf | (sg << 8), 0).min(fused(pf | (sg << 8), 0)))); }
        let (flo, fdec) = (fused(1 << 8, 1), fused(1 << 8, 3));
        let fnq = fused(1 << 8, 4);
        let best = fv.iter().take(3).map(|x| x.2).fold(f64::MAX, f64::min);
        println!("   m={m}: FUNDIDO (roteado + shared, 1 lancamento) sg0 {:.1} | sg1 {:.1} | sg1+pf8 {:.1} | sem dependencias {:.1} | sg1: so cargas {flo:.1}, so decodifica {fdec:.1}, sem quant_h do down {fnq:.1} | piso {ffloor:.1} -> melhor {:.2}x piso, {:.0} GB/s, ms/40 {:.2} (separado: {:.2})",
            fv[0].2, fv[1].2, fv[2].2, fv[3].2, best / ffloor, fl / (best * 1e-6) / 1e9, 40.0 * best / 1e3, 40.0 * (tot + sh) / 1e3);
        println!("{m:>2} {uni:>6.2} | {tot:>8.1} {tot:>8.1} {t2f:>8.1} | {gu_us:>7.1} {dn_us:>7.1} | {floor:>7.1} {:>7.0} {:>7.2} {:>6} | {lo:>9.1} {:>8.2} | {sh:>7.1} {:>7.2}",
            bytes / (tot * 1e-6) / 1e9, tot / floor, "", lo / floor, 40.0 * (tot + sh) / 1e3);
    }
    println!("(total = atomico; 2fases = down com parciais + reducao; gu/dn = kernels isolados; load-only = os mesmos kernels sem conta; piso = bytes da uniao a {CEIL} GB/s; ms/40 = 40 x (total + shared))");
}

fn main() {
    let arg0 = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let model = arg("--model").or_else(|| std::env::var("KING_MODEL").ok()).expect("--model GGUF");
    let pre = arg("--route").unwrap_or_default();
    let gen_from: usize = arg("--gen").and_then(|x| x.parse().ok()).unwrap_or(0);
    let routes = if arg0 == "types" || arg0 == "q5" { Vec::new() } else { read_route(&format!("{pre}.route")).unwrap() };
    println!("{} registros de roteamento, {} posicoes", routes.len(), routes.iter().map(|r| r.pos).max().map_or(0, |m| m + 1));
    if arg0 == "union" || arg0 == "all" { union_stats(&routes, gen_from); }
    if arg0 == "types" || arg0 == "q5" { /* sem rota */ }
    if arg0 == "union" { return; }
    let g = Gguf::open(&model).expect("gguf");
    if arg0 == "types" {
        for il in 0..41 { match tys(&g, il) { Some((a, b, sh)) => println!("blk.{il}: gate/up {a:?} down {b:?} shexp_q8 {sh}"), None => println!("blk.{il}: sem experts / formato fora do pacote") } }
        return;
    }
    let dev = Device::new().unwrap();
    let (free, _) = dev.mem_info().unwrap();
    assert!(free >> 20 > 640 + 1536 + 64, "VRAM livre {} MiB", free >> 20);
    println!("{} | VRAM livre {} MiB", dev.name().unwrap(), free >> 20);
    let (v, s) = (Vmoe::new(std::env::var("VO_BPS").ok().and_then(|x| x.parse().ok()).unwrap_or(2u32) * dev.attr(16).unwrap() as u32).unwrap(), Stream::new().unwrap());
    if arg0 == "numerics" || arg0 == "all" {
        let vecs = read_vecs(&format!("{pre}.vec")).unwrap();
        let mut ls: Vec<usize> = vecs.iter().map(|x| x.layer).collect(); ls.sort(); ls.dedup();
        numerics(&g, &v, &s, &routes, &vecs, gen_from, &ls, false);
    }
    if arg0 == "q5" {
        // camadas Q5_K (gate/up e/ou down) com rota e x sinteticos: 8 colunas, 8 experts distintos cada, pesos decrescentes
        let ls: Vec<usize> = arg("--layers").map(|l| l.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| (0..41).filter(|&il| tys(&g, il).is_some_and(|t| t.0 == GgmlType::Q5K || t.1 == GgmlType::Q5K)).collect());
        println!("camadas com Q5_K: {ls:?}");
        for &il in &ls {
            let routes: Vec<Route> = (0..8u32).map(|c| { let mut ids = [0i32; 8]; let mut wts = [0f32; 8];
                for k in 0..8 { ids[k] = ((c * 37 + k as u32 * 29 + il as u32 * 11) % 256) as i32; wts[k] = (0.3 - 0.03 * k as f32) * (1.0 + 0.1 * c as f32); }
                Route { pos: c, layer: il as u32, ids, wts } }).collect();
            numerics(&g, &v, &s, &routes, &[], 0, &[il], true);
        }
    }
    if arg0 == "time" || arg0 == "all" {
        let want: Vec<usize> = arg("--layers").map(|l| l.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 5, 10, 14, 19, 24, 29, 34]);
        timing(&g, &v, &s, &routes, gen_from, &want);
    }
}
