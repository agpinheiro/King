//! V2opt (docs/fase-v/v2opt.md): passo de verificacao de m colunas de PONTA A PONTA, para medir a soma com as transicoes e nao
//! so as partes isoladas. Pesos reais de 3 camadas GDN + 1 de atencao (a razao do modelo: 40 = 10 x (3 + 1)), janelas reais
//! do roteador, cabeca Q6_K em 100 mil linhas (extrapolada). Fora do grafo (somados dos docs da V0c/V0e): recorrencia GDN,
//! atencao QSA, PLE.
//! `vstep_bench <time|num> [--model GGUF] [--route PREFIXO] [--gen P]`   (sob tools/gpulock.sh; ~530 MiB)
//!   VS_PATH=base|hc (so um caminho; padrao: os dois), VS_M=2,4,8
use king_cuda::{DevBuf, Device, Event, Graph, Stream};
use king_gguf::Gguf;
use king_model::gemv::ty_from_gguf;
use king_model::gemv_fast::{self as ff, repack, repack_gate_up, repack_many};
use king_model::v0e::V0e;
use king_model::vdense::{Hc, Plan, Seg, Vdense};
use king_model::vmoe::*;
use king_model::{download, upload};
use king_quant::GgmlType;
use std::collections::HashMap;

fn arg(name: &str) -> Option<String> { let a: Vec<String> = std::env::args().collect(); a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()) }
fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}
fn xvec(n: usize, seed: u64) -> Vec<f32> { let mut r = rng(seed); (0..n).map(|_| (r() + r() + r()) * 0.6).collect() }

struct W { ty: GgmlType, rows: usize, k: usize, buf: DevBuf, /// hc_up na ordem de linhas do FHc (so serve ao HC fundido)
    perm: bool }
fn load(gg: &Gguf, s: &Stream, name: &str, max_rows: usize) -> W {
    let t = gg.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
    let ty = ty_from_gguf(t.info.ty).unwrap();
    let k = t.info.shape[0] as usize;
    let rows = (if t.info.shape.len() > 1 { t.info.shape[1] as usize } else { 1 }).min(max_rows);
    let raw = &t.data[..rows * ty.row_bytes(k)];
    let packed = if ty == GgmlType::BF16 { let mut v = raw.to_vec(); v.resize((rows * (k / 8)).div_ceil(32) * 32 * 16, 0); v }
        else { ff::repack(ty, raw, rows, k).unwrap_or_else(|e| panic!("{name}: {e}")) };
    W { ty, rows, k, buf: upload(s, &packed).unwrap(), perm: false }
}
/// hc_up com as linhas na ordem do FHc do decode (`fast.rs::fhc_up`): a linha e * 4 + s guarda a original s * 2048 + e
fn load_up_perm(gg: &Gguf, s: &Stream, name: &str) -> W {
    let t = gg.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
    let rb = GgmlType::Q6K.row_bytes(256);
    let mut perm = vec![0u8; t.data.len()];
    for st in 0..4 { for e in 0..2048 { perm[(e * 4 + st) * rb..][..rb].copy_from_slice(&t.data[(st * 2048 + e) * rb..][..rb]); } }
    W { ty: GgmlType::Q6K, rows: 8192, k: 256, buf: upload(s, &ff::repack(GgmlType::Q6K, &perm, 8192, 256).unwrap()).unwrap(), perm: true }
}
fn raw(gg: &Gguf, s: &Stream, name: &str) -> DevBuf { upload(s, gg.tensor(name).unwrap_or_else(|| panic!("tensor {name}")).data).unwrap() }
fn direct(ty: GgmlType) -> bool { matches!(ty, GgmlType::F32 | GgmlType::BF16) }

const DENSE_G: [&str; 3] = ["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight"];
const DENSE_A: [&str; 6] = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight", "attn_output.weight"];
const HC: [&str; 4] = ["hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"];

/// pesos de uma camada: densos (repack), normas e roteador (F32 cru), pool de experts da janela real de 8 colunas
struct Layer { il: usize, w: HashMap<&'static str, W>, na: DevBuf, nf: DevBuf, rt: DevBuf, rtg: DevBuf, gu: DevBuf, dn: DevBuf, shg: DevBuf, shd: DevBuf, ids: DevBuf, wts: DevBuf, nexp: usize }
fn load_layer(gg: &Gguf, s: &Stream, routes: &[Route], il: usize, pos0: usize) -> Layer {
    let atn = il % 4 == 3;
    let mut w = HashMap::new();
    let names: Vec<&'static str> = HC.iter().chain(if atn { DENSE_A.iter() } else { DENSE_G.iter() }).copied().collect();
    // VS_UPPERM=1 (so com VS_PATH=hc): os hc_up na ordem de linhas do FHc, como o decode os tem na VRAM
    let up_perm = std::env::var("VS_UPPERM").is_ok_and(|v| v == "1");
    for n in names { let name = format!("blk.{il}.{n}"); w.insert(n, if up_perm && n.ends_with("_up.weight") { load_up_perm(gg, s, &name) } else { load(gg, s, &name, usize::MAX) }); }
    let win: Vec<&Route> = (0..8).map(|j| routes.iter().find(|r| r.layer as usize == il && r.pos as usize == pos0 + j).unwrap_or_else(|| panic!("rota: camada {il} pos {}", pos0 + j))).collect();
    let mut ex: Vec<usize> = win.iter().flat_map(|r| r.ids.iter().map(|&i| i as usize)).collect();
    ex.sort(); ex.dedup();
    let t = |n: &str| gg.tensor(&format!("blk.{il}.{n}")).unwrap_or_else(|| panic!("blk.{il}.{n}"));
    let (gt, ut, dt) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
    assert!(ty_from_gguf(gt.info.ty) == Some(GgmlType::IQ4XS) && ty_from_gguf(dt.info.ty) == Some(GgmlType::Q4K), "camada {il}: formato dos experts");
    let (eb, deb) = (512 * GgmlType::IQ4XS.row_bytes(2048), 2048 * GgmlType::Q4K.row_bytes(512));
    let take = |d: &[u8], eb: usize| ex.iter().flat_map(|&e| d[e * eb..(e + 1) * eb].to_vec()).collect::<Vec<u8>>();
    let gu = repack_gate_up(GgmlType::IQ4XS, &take(gt.data, eb), &take(ut.data, eb), ex.len(), 512, 2048).unwrap();
    let dn = repack_many(GgmlType::Q4K, &take(dt.data, deb), ex.len(), 2048, 512).unwrap();
    let shg = repack(GgmlType::Q8_0, &[t("ffn_gate_shexp.weight").data, t("ffn_up_shexp.weight").data].concat(), 1024, 2048).unwrap();
    let shd = repack(GgmlType::Q8_0, t("ffn_down_shexp.weight").data, 2048, 512).unwrap();
    let ids: Vec<i32> = win.iter().flat_map(|r| r.ids.iter().map(|&e| ex.iter().position(|&x| x == e as usize).unwrap() as i32)).collect();
    let wts: Vec<f32> = win.iter().flat_map(|r| r.wts.iter().copied()).collect();
    Layer { il, w, na: raw(gg, s, &format!("blk.{il}.hc_attn_norm.weight")), nf: raw(gg, s, &format!("blk.{il}.hc_ffn_norm.weight")),
        rt: raw(gg, s, &format!("blk.{il}.ffn_gate_inp.weight")), rtg: raw(gg, s, &format!("blk.{il}.ffn_gate_inp_shexp.weight")),
        gu: upload(s, &gu).unwrap(), dn: upload(s, &dn).unwrap(), shg: upload(s, &shg).unwrap(), shd: upload(s, &shd).unwrap(),
        ids: upload(s, &ids).unwrap(), wts: upload(s, &wts).unwrap(), nexp: ex.len() }
}
fn layer_bytes(l: &Layer) -> usize { l.w.values().map(|w| w.buf.bytes).sum::<usize>() + l.gu.bytes + l.dn.bytes + l.shg.bytes + l.shd.bytes + l.rt.bytes }

/// scratch de um passo (um so para todas as camadas, como no forward): tudo [8 colunas]
struct Ws { r0: DevBuf, r: DevBuf, xn: DevBuf, xq: DevBuf, xds: DevBuf, li: DevBuf, lo: DevBuf, loq: DevBuf, lods: DevBuf, gate: DevBuf, a: DevBuf, aq: DevBuf, ads: DevBuf,
    inj_a: DevBuf, inj_f: DevBuf, ymix: DevBuf, o: DevBuf, oq: DevBuf, ods: DevBuf, yout: DevBuf, lg: DevBuf, rids: DevBuf, rwts: DevBuf, sgate: DevBuf, done: DevBuf,
    h: DevBuf, shh: DevBuf, y: DevBuf, ysh: DevBuf, sy: DevBuf, logits: DevBuf, bar: DevBuf }
fn workspace(s: &Stream, head_rows: usize) -> Ws {
    let z = |b: usize| { let d = DevBuf::new(b).unwrap(); s.memset(&d, 0).unwrap(); d };
    Ws { r0: upload(s, &xvec(8 * 8192, 7)).unwrap(), r: z(8 * 8192 * 4), xn: z(8 * 8192 * 4), xq: z(8 * 8192), xds: z(8 * 256 * 8), li: z(8 * 8 * 260 * 4), lo: z(8 * 256 * 4), loq: z(8 * 256), lods: z(8 * 8 * 8),
        gate: z(8 * 8192 * 4), a: z(8 * 2048 * 4), aq: z(8 * 2048), ads: z(8 * 64 * 8), inj_a: z(8 * 4 * 4), inj_f: z(8 * 4 * 4), ymix: z(8 * 8 * 12352 * 4),
        o: upload(s, &xvec(8 * 4096, 9)).unwrap(), oq: z(8 * 4096), ods: z(8 * 128 * 8), yout: z(8 * 8 * 2048 * 4), lg: z(8 * 260 * 4), rids: z(8 * 8 * 4), rwts: z(8 * 8 * 4), sgate: z(8 * 4), done: z(16),
        h: z(H_BYTES), shh: z(8 * 512 * 4), y: z(8 * 2048 * 4), ysh: z(8 * 2048 * 4), sy: z(SYNC_BYTES + 20), logits: z(8 * head_rows * 4), bar: z(16) }
}

/// planos de uma camada para m colunas
struct Lp { hcd: [Plan; 2], hcu: [Plan; 2], mixin: Plan, out: Plan }
fn seg(w: &W, x: &DevBuf, xf: &DevBuf, xds: &DevBuf, y: u64) -> Seg {
    Seg { w: w.buf.ptr, ty: w.ty, rows: w.rows, k: w.k, x: if direct(w.ty) { xf.ptr } else { x.ptr }, xds: xds.ptr, xs: w.k, y, ys: w.rows }
}
fn plans(v: &Vdense, l: &Layer, ws: &Ws, m: usize) -> Lp {
    let hcd = |n: &str| v.plan(&[seg(&l.w[n], &ws.xq, &ws.xn, &ws.xds, ws.li.ptr)], m, 0).unwrap();
    let hcu = |n: &str| { let p = v.plan(&[seg(&l.w[n], &ws.loq, &ws.lo, &ws.lods, ws.gate.ptr)], m, 0).unwrap(); assert_eq!(p.ks[0], 1); p };
    let atn = l.il % 4 == 3;
    let names: &[&'static str] = if atn { &DENSE_A[..5] } else { &DENSE_G[..2] };
    let mut off = 0u64;
    let segs: Vec<Seg> = names.iter().map(|n| { let w = &l.w[n]; let sg = seg(w, &ws.aq, &ws.a, &ws.ads, ws.ymix.ptr + off); off += (8 * 8 * w.rows * 4) as u64; sg }).collect();
    assert!(off as usize <= ws.ymix.bytes);
    let wo = &l.w[if atn { "attn_output.weight" } else { "ssm_out.weight" }];
    Lp { hcd: [hcd(HC[0]), hcd(HC[2])], hcu: [hcu(HC[1]), hcu(HC[3])], mixin: v.plan(&segs, m, 0).unwrap(), out: v.plan(&[seg(wo, &ws.oq, &ws.o, &ws.ods, ws.yout.ptr)], m, 0).unwrap() }
}

struct Ctx<'a> { s: &'a Stream, v: &'a Vdense, e: &'a V0e, mo: &'a Vmoe, ws: &'a Ws, /// HC_MIX fundido (`Vdense::hc`) em vez dos lancamentos separados
    fused: bool }
const P_HC: u32 = 1; const P_DENSE: u32 = 2; const P_MOE: u32 = 4; const P_ALL: u32 = 7;

/// HC_MIX como lancamentos separados (o caminho "como esta": colas + vd_quant + um plano por GEMV)
#[allow(clippy::too_many_arguments)]
fn hc_base(c: &Ctx, m: usize, rin: u64, comb: Option<(u64, usize, u64, u64, u64)>, g: &DevBuf, pd: &Plan, pu: &Plan, a: u64, quant_a: bool, inj: u64) {
    let (s, v, ws) = (c.s, c.v, c.ws);
    let (y, ny, y2, sg, ij) = comb.unwrap_or((0, 0, 0, 0, 0));
    v.glue_norm(s, m, rin, ws.r.ptr, y, ny, 2048, y2, sg, ij, g.ptr, ws.xn.ptr).unwrap();
    v.quant(s, ws.xn.ptr, 8192, ws.xq.ptr, 8192, ws.xds.ptr, 8192, m).unwrap();
    v.run(s, pd).unwrap();
    v.glue_silu(s, m, ws.li.ptr, pd.ks[0], 260, ws.lo.ptr, inj).unwrap();
    v.quant(s, ws.lo.ptr, 256, ws.loq.ptr, 256, ws.lods.ptr, 256, m).unwrap();
    v.run(s, pu).unwrap();
    v.glue_mix(s, m, ws.xn.ptr, ws.gate.ptr, a).unwrap();
    if quant_a { v.quant(s, a, 2048, ws.aq.ptr, 2048, ws.ads.ptr, 2048, m).unwrap(); }
}

/// HC_MIX num lancamento so (`Vdense::hc`); mesmos buffers do caminho separado
#[allow(clippy::too_many_arguments)]
fn hc_fused(c: &Ctx, m: usize, rin: u64, comb: Option<(u64, usize, u64, u64, u64)>, g: &DevBuf, dw: &W, uw: &W, a: u64, inj: u64) {
    let ws = c.ws;
    let (y, ny, y2, sg, ij) = comb.unwrap_or((0, 0, 0, 0, 0));
    c.v.hc(c.s, m, &Hc { rin, rout: ws.r.ptr, y, y2, sg, inj_prev: ij, g: g.ptr, xn: ws.xn.ptr, xq: ws.xq.ptr, xds: ws.xds.ptr, li: ws.li.ptr, dw: dw.buf.ptr, uw: uw.buf.ptr,
        a, aq: ws.aq.ptr, ads: ws.ads.ptr, inj, ny: ny as i32, ys: 2048, up_perm: uw.perm as u64 }, ws.bar.ptr).unwrap();
}

/// uma camada no grafo. `first`: R vem de r0 sem combine. `parts`: mascara P_*. O combine do MoE desta camada fica no HC da proxima.
fn layer(c: &Ctx, l: &Layer, p: &Lp, m: usize, first: bool, parts: u32) {
    let (s, v, ws) = (c.s, c.v, c.ws);
    if parts & P_HC != 0 {
        let comb = (!first).then_some((ws.y.ptr, 1, ws.ysh.ptr, ws.sgate.ptr, ws.inj_f.ptr));
        let rin = if first { ws.r0.ptr } else { ws.r.ptr };
        if c.fused { hc_fused(c, m, rin, comb, &l.na, &l.w[HC[0]], &l.w[HC[1]], ws.a.ptr, ws.inj_a.ptr); }
        else { hc_base(c, m, rin, comb, &l.na, &p.hcd[0], &p.hcu[0], ws.a.ptr, true, ws.inj_a.ptr); }
    }
    if parts & P_DENSE != 0 {
        v.run(s, &p.mixin).unwrap();
        // (recorrencia GDN / atencao: fora deste banco; `o` e fixo)
        v.quant(s, ws.o.ptr, 4096, ws.oq.ptr, 4096, ws.ods.ptr, 4096, m).unwrap();
        v.run(s, &p.out).unwrap();
    }
    if parts & P_HC != 0 {
        let comb = Some((ws.yout.ptr, p.out.ks[0], 0, 0, ws.inj_a.ptr));
        if c.fused { hc_fused(c, m, ws.r.ptr, comb, &l.nf, &l.w[HC[2]], &l.w[HC[3]], ws.a.ptr, ws.inj_f.ptr); }
        else { hc_base(c, m, ws.r.ptr, comb, &l.nf, &p.hcd[1], &p.hcu[1], ws.a.ptr, false, ws.inj_f.ptr); }
    }
    if parts & P_MOE != 0 {
        // o roteador roda (custo real), mas o MoE usa os ids da janela gravada (o pool so tem esses experts)
        c.e.route_s(s, m, 8, l.rt.ptr, l.rtg.ptr, ws.a.ptr, 2048, ws.lg.ptr, ws.rids.ptr, ws.rwts.ptr, ws.sgate.ptr, ws.done.ptr).unwrap();
        c.mo.moe(s, false, false, l.gu.ptr, GU_BYTES as u64, l.dn.ptr, DN_BYTES as u64, l.shg.ptr, l.shd.ptr, l.ids.ptr, l.wts.ptr, ws.a.ptr, m, ws.h.ptr, ws.shh.ptr, ws.y.ptr, ws.ysh.ptr, ws.sy.ptr, 1 << 8, 0).unwrap();
    }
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

/// cabeca: HC da cabeca (Q8_0 down e up, sem inject) e o output.weight Q6_K (primeiras `rows` linhas)
struct Head { down: W, up: W, norm: DevBuf, out: W }
/// fora do grafo, ms por passo (docs/fase-v): recorrencia GDN com commit preguicoso (v0c), atencao QSA a 29k (v0c), PLE + injecao (v0e)
fn outside(m: usize) -> (f64, f64, f64) { match m { 2 => (0.38, 0.42, 0.058), 4 => (0.48, 0.48, 0.060), _ => (0.75, 0.67, 0.066) } }

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "time".into());
    let model = arg("--model").or_else(|| std::env::var("KING_MODEL").ok()).expect("--model GGUF");
    let pre = arg("--route").unwrap_or_else(|| "E:/DEV/King-wt/ke-v0a/logs/v0a/new".into());
    let gen_from: usize = arg("--gen").and_then(|x| x.parse().ok()).unwrap_or(50);
    let ms: Vec<usize> = std::env::var("VS_M").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![2, 4, 8]);
    let routes = read_route(&format!("{pre}.route")).unwrap();
    let gg = Gguf::open(&model).expect("gguf");
    let dev = Device::new().unwrap();
    let (free, _) = dev.mem_info().unwrap();
    assert!(free >> 20 > 640 + 1536 + 64, "VRAM livre {} MiB", free >> 20);
    let s = Stream::new().unwrap();
    let (v, e, mo) = (Vdense::new().unwrap(), V0e::new().unwrap(), Vmoe::new(2 * dev.attr(16).unwrap() as u32).unwrap());
    let head_rows = 100_000usize;
    let layers: Vec<Layer> = [2usize, 5, 9, 7].iter().enumerate().map(|(i, &il)| load_layer(&gg, &s, &routes, il, gen_from + 17 * i)).collect();
    let head = Head { down: load(&gg, &s, "output_hc_down.weight", usize::MAX), up: load(&gg, &s, "output_hc_up.weight", usize::MAX), norm: raw(&gg, &s, "output_hc_norm.weight"),
        out: load(&gg, &s, "output.weight", head_rows) };
    let ws = workspace(&s, head_rows);
    let mib = (layers.iter().map(layer_bytes).sum::<usize>() + head.out.buf.bytes + head.down.buf.bytes + head.up.buf.bytes) >> 20;
    println!("{} | pesos {mib} MiB: camadas {:?} (experts na uniao de 8: {:?}) + cabeca {head_rows} linhas | VRAM livre {} MiB", dev.name().unwrap(),
        layers.iter().map(|l| l.il).collect::<Vec<_>>(), layers.iter().map(|l| l.nexp).collect::<Vec<_>>(), free >> 20);
    assert!(mib <= 640, "pesos {mib} MiB > 640");
    if mode == "num" { numerics(&gg, &Ctx { s: &s, v: &v, e: &e, mo: &mo, ws: &ws, fused: false }, &layers); return; }
    let paths: Vec<bool> = match std::env::var("VS_PATH").as_deref() { Ok("base") => vec![false], Ok("hc") => vec![true], _ => vec![false, true] };
    println!("== time: grafo de 3 camadas GDN + 1 de atencao (x10 = tronco), aquecimento 300 ms + mediana de 21 lotes de 8; us por grafo");
    println!("{:>2} | {:>9} {:>9} {:>9} {:>9} {:>9} | {:>8} {:>8} | {:>7} {:>7} {:>7} | {:>8}", "m", "tronco/10", "so HC", "so densos", "so MoE", "transicao", "HC cab.", "cab. Q6", "GDN", "atencao", "PLE", "V(m) ms");
    for fused in paths { let c = Ctx { s: &s, v: &v, e: &e, mo: &mo, ws: &ws, fused };
    println!("-- caminho: {}", if fused { "HC_MIX fundido (Vdense::hc)" } else { "base (colas + vd_quant + um lancamento por GEMV)" });
    for &m in &ms {
        let lp: Vec<Lp> = layers.iter().map(|l| plans(&v, l, &ws, m)).collect();
        let trunk = |parts: u32| -> f64 {
            let g = capture(&s, || {
                for (i, (l, p)) in layers.iter().zip(&lp).enumerate() { layer(&c, l, p, m, i == 0, parts); }
                // o combine do MoE da ultima camada (no passo real e o HC da proxima camada ou o da cabeca)
                if parts & P_HC != 0 { v.glue_norm(&s, m, ws.r.ptr, ws.r.ptr, ws.y.ptr, 1, 2048, ws.ysh.ptr, ws.sgate.ptr, ws.inj_f.ptr, layers[0].na.ptr, ws.xn.ptr).unwrap(); }
            });
            time_graph(&s, &g)
        };
        if let Some(p) = std::env::var("VS_PARTS").ok().and_then(|x| x.parse::<u32>().ok()) { println!("m={m} partes {p}: {:.1} us", trunk(p)); continue; }
        let (t_all, t_hc, t_de, t_mo) = (trunk(P_ALL), trunk(P_HC), trunk(P_DENSE), trunk(P_MOE));
        // cabeca: HC (norma + down + silu + up + mistura) e a Q6_K cheia nas primeiras linhas
        let (pd, pu) = (v.plan(&[seg(&head.down, &ws.xq, &ws.xn, &ws.xds, ws.li.ptr)], m, 0).unwrap(), v.plan(&[seg(&head.up, &ws.loq, &ws.lo, &ws.lods, ws.gate.ptr)], m, 0).unwrap());
        assert_eq!(pu.ks[0], 1);
        let t_hhc = time_graph(&s, &capture(&s, || {
            v.glue_norm(&s, m, ws.r.ptr, ws.r.ptr, 0, 0, 2048, 0, 0, 0, head.norm.ptr, ws.xn.ptr).unwrap();
            v.quant(&s, ws.xn.ptr, 8192, ws.xq.ptr, 8192, ws.xds.ptr, 8192, m).unwrap();
            v.run(&s, &pd).unwrap();
            v.glue_silu(&s, m, ws.li.ptr, pd.ks[0], 256, ws.lo.ptr, 0).unwrap();
            v.quant(&s, ws.lo.ptr, 256, ws.loq.ptr, 256, ws.lods.ptr, 256, m).unwrap();
            v.run(&s, &pu).unwrap();
            v.glue_mix(&s, m, ws.xn.ptr, ws.gate.ptr, ws.a.ptr).unwrap();
            v.quant(&s, ws.a.ptr, 2048, ws.aq.ptr, 2048, ws.ads.ptr, 2048, m).unwrap();
        }));
        let ph = v.plan(&[seg(&head.out, &ws.aq, &ws.a, &ws.ads, ws.logits.ptr)], m, 0).unwrap();
        let t_head = time_graph(&s, &capture(&s, || v.run(&s, &ph).unwrap())) * 248320.0 / head_rows as f64;
        let (gdn, att, ple) = outside(m);
        let vm = (10.0 * t_all + t_hhc + t_head) / 1000.0 + gdn + att + ple;
        println!("{m:>2} | {t_all:>9.1} {t_hc:>9.1} {t_de:>9.1} {t_mo:>9.1} {:>9.1} | {t_hhc:>8.1} {t_head:>8.1} | {gdn:>7.2} {att:>7.2} {ple:>7.3} | {vm:>8.3}", t_all - t_hc - t_de - t_mo);
        println!("   m={m} em ms por passo: HC {:.3} + densos {:.3} + roteador/MoE {:.3} + transicoes {:.3} = tronco {:.3}; cabeca {:.3}; fora do grafo {:.3}",
            t_hc / 100.0, t_de / 100.0, t_mo / 100.0, (t_all - t_hc - t_de - t_mo) / 100.0, t_all / 100.0, (t_hhc + t_head) / 1000.0, gdn + att + ple);
    } }
}

// ------------------------------------------------------------------------------------------------------------ num
fn dequant(gg: &Gguf, name: &str) -> (Vec<f32>, usize, usize) {
    let t = gg.tensor(name).unwrap();
    let ty = ty_from_gguf(t.info.ty).unwrap();
    let (k, rows) = (t.info.shape[0] as usize, t.info.shape[1] as usize);
    let rb = ty.row_bytes(k);
    let mut w = vec![0f32; rows * k];
    for r in 0..rows { king_quant::dequant_row(ty, &t.data[r * rb..(r + 1) * rb], &mut w[r * k..(r + 1) * k]).unwrap(); }
    (w, rows, k)
}
fn f32s(gg: &Gguf, name: &str) -> Vec<f32> { gg.tensor(name).unwrap().data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
/// (max|e| / max|ref|, media|e| / media|ref|)
fn err(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut mx, mut me, mut sr, mut mr) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) { let e = (*g as f64 - w).abs(); mx = mx.max(e); me += e; sr += w.abs(); mr = mr.max(w.abs()); }
    (mx / mr.max(1e-30), me / sr.max(1e-30))
}
/// HC_MIX de referencia em f64 (x em f32, sem int8) da camada `il`, lado atencao: (a [m][2048], inj [m][4])
fn hc_ref(gg: &Gguf, il: usize, r: &[f32], m: usize) -> (Vec<f64>, Vec<f64>) {
    let g = f32s(gg, &format!("blk.{il}.hc_attn_norm.weight"));
    let (wd, _, _) = dequant(gg, &format!("blk.{il}.hc_attn_down_inject.weight"));
    let (wu, _, _) = dequant(gg, &format!("blk.{il}.hc_attn_up.weight"));
    let (mut a, mut inj) = (vec![0f64; m * 2048], vec![0f64; m * 4]);
    for c in 0..m {
        let mut xn = vec![0f64; 8192];
        for st in 0..4 {
            let x = &r[(c * 4 + st) * 2048..(c * 4 + st + 1) * 2048];
            let sc = 1.0 / (x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / 2048.0 + 1e-6).sqrt();
            for e in 0..2048 { xn[st * 2048 + e] = x[e] as f64 * sc * g[st * 2048 + e] as f64; }
        }
        let li: Vec<f64> = (0..260).map(|i| 0.25 * (0..8192).map(|k| wd[i * 8192 + k] as f64 * xn[k]).sum::<f64>()).collect();
        let lo: Vec<f64> = li[..256].iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        inj[c * 4..c * 4 + 4].copy_from_slice(&li[256..]);
        for e in 0..2048 {
            a[c * 2048 + e] = 0.25 * (0..4).map(|st| { let gt: f64 = (0..256).map(|k| wu[(st * 2048 + e) * 256 + k] as f64 * lo[k]).sum(); xn[st * 2048 + e] / (1.0 + (-gt).exp()) }).sum::<f64>();
        }
    }
    (a, inj)
}
fn numerics(gg: &Gguf, c: &Ctx, layers: &[Layer]) {
    let (s, v, ws) = (c.s, c.v, c.ws);
    let r0: Vec<f32> = download(s, &ws.r0, 8 * 8192).unwrap();
    println!("== num: HC_MIX (lado atencao, camada {}) contra f64 com x em f32; erro = max|e|/max|ref| e media|e|/media|ref|", layers[0].il);
    for m in [2usize, 4, 8] {
        let (ra, ri) = hc_ref(gg, layers[0].il, &r0, m);
        let p = plans(v, &layers[0], ws, m);
        hc_base(c, m, ws.r0.ptr, None, &layers[0].na, &p.hcd[0], &p.hcu[0], ws.a.ptr, true, ws.inj_a.ptr);
        let (a, inj) = (download(s, &ws.a, m * 2048).unwrap(), download(s, &ws.inj_a, m * 4).unwrap());
        let (ea, ei) = (err(&a, &ra), err(&inj, &ri));
        println!("m={m} lancamentos separados: a {:.2e} / {:.2e}  inj {:.2e} / {:.2e}", ea.0, ea.1, ei.0, ei.1);
        let aqb: Vec<f32> = download(s, &ws.aq, m * 2048 / 4).unwrap();   // bits do int8 (comparacao exata)
        hc_fused(c, m, ws.r0.ptr, None, &layers[0].na, &layers[0].w[HC[0]], &layers[0].w[HC[1]], ws.a.ptr, ws.inj_a.ptr);
        let (a2, inj2) = (download(s, &ws.a, m * 2048).unwrap(), download(s, &ws.inj_a, m * 4).unwrap());
        let aq2: Vec<f32> = download(s, &ws.aq, m * 2048 / 4).unwrap();
        let (ea, ei) = (err(&a2, &ra), err(&inj2, &ri));
        let d = |x: &[f32], y: &[f32]| err(x, &y.iter().map(|&v| v as f64).collect::<Vec<_>>());
        println!("m={m} fundido:               a {:.2e} / {:.2e}  inj {:.2e} / {:.2e} | fundido vs separados: a {:.2e} / {:.2e}  inj {:.2e}  palavras de aq diferentes {} de {}",
            ea.0, ea.1, ei.0, ei.1, d(&a2, &a).0, d(&a2, &a).1, d(&inj2, &inj).0, aq2.iter().zip(&aqb).filter(|(x, y)| x.to_bits() != y.to_bits()).count(), aq2.len());
        // hc_up na ordem de linhas do FHc (`up_perm`): a conta por linha e a mesma. O fundido nao repete bit a bit entre duas rodadas
        // (a ordem dos atomicAdd do down muda o arredondamento de `li`), entao a medida e contra uma segunda rodada na ordem plana.
        hc_fused(c, m, ws.r0.ptr, None, &layers[0].na, &layers[0].w[HC[0]], &layers[0].w[HC[1]], ws.a.ptr, ws.inj_a.ptr);
        let (a4, inj4, aq4): (Vec<f32>, Vec<f32>, Vec<f32>) = (download(s, &ws.a, m * 2048).unwrap(), download(s, &ws.inj_a, m * 4).unwrap(), download(s, &ws.aq, m * 2048 / 4).unwrap());
        let ads2: Vec<f32> = download(s, &ws.ads, m * 64 * 2).unwrap();
        let upp = load_up_perm(gg, s, &format!("blk.{}.{}", layers[0].il, HC[1]));
        hc_fused(c, m, ws.r0.ptr, None, &layers[0].na, &layers[0].w[HC[0]], &upp, ws.a.ptr, ws.inj_a.ptr);
        let (a3, inj3, aq3, ads3): (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) = (download(s, &ws.a, m * 2048).unwrap(), download(s, &ws.inj_a, m * 4).unwrap(), download(s, &ws.aq, m * 2048 / 4).unwrap(), download(s, &ws.ads, m * 64 * 2).unwrap());
        let nb = |x: &[f32], y: &[f32]| x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        println!("m={m} fundido, up_perm vs ordem plana: a {:.2e} inj {:.2e}, palavras diferentes a {} inj {} aq {} ads {} | plana vs plana de novo: a {:.2e} inj {:.2e}, palavras a {} inj {} aq {}",
            d(&a3, &a2).0, d(&inj3, &inj2).0, nb(&a3, &a2), nb(&inj3, &inj2), nb(&aq3, &aq2), nb(&ads3, &ads2), d(&a4, &a2).0, d(&inj4, &inj2).0, nb(&a4, &a2), nb(&inj4, &inj2), nb(&aq4, &aq2));
    }
    // cadeia de 4 camadas (com combine, densos e MoE no meio): R final do caminho fundido contra o separado
    for m in [2usize, 8] {
        let lp: Vec<Lp> = layers.iter().map(|l| plans(v, l, ws, m)).collect();
        let mut rs = vec![];
        for fused in [false, true] {
            let c2 = Ctx { s, v, e: c.e, mo: c.mo, ws, fused };
            for (i, (l, p)) in layers.iter().zip(&lp).enumerate() { layer(&c2, l, p, m, i == 0, P_ALL); }
            v.glue_norm(s, m, ws.r.ptr, ws.r.ptr, ws.y.ptr, 1, 2048, ws.ysh.ptr, ws.sgate.ptr, ws.inj_f.ptr, layers[0].na.ptr, ws.xn.ptr).unwrap();
            rs.push(download(s, &ws.r, m * 8192).unwrap());
        }
        let e = err(&rs[1], &rs[0].iter().map(|&v| v as f64).collect::<Vec<_>>());
        println!("cadeia de 4 camadas m={m}: R final fundido vs separado {:.2e} / {:.2e} (max|R| {:.2})", e.0, e.1, rs[0].iter().fold(0f32, |a, &b| a.max(b.abs())));
    }
}
