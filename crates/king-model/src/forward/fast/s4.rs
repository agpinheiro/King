//! Caminho `QR_MK=1`: o token do modelo real pelo motor desacoplado S4 (`kernels/s4.cu`; anel em smem, 4 carregadores +
//! mestre + 11 consumidores por SM). Os pesos sao os MESMOS buffers repacked do caminho com graph (`FastW`), lidos por
//! ponteiro: nenhuma copia a mais na VRAM, e os dois caminhos dividem estado GDN, KV, PLE e `tokens`.
//! Um token = embedding (kernel existente) + lancamento A (camadas antes da PLE, R materializado no fim) + PLE (kernels
//! existentes) + lancamento B (resto das camadas + cabeca) + argmax. A atencao e densa (o indexer QSA so entra acima de
//! 2048 tokens), entao este caminho vale para ctx <= 2048. MTP/spec continuam no caminho com graph.
use super::*;
use king_cuda::Module;

const NSM: usize = 82;
const NLAY: usize = N_LAYER;
const SPL: usize = 13;
const NLV: usize = 9;
const NGL: usize = NLAY * NLV + 3;
const NQ: usize = NLAY * SPL + 3;
const XAREA: usize = 20480;
const HDRB: usize = 4096;
const RING: usize = 65536;
const SMEM: usize = HDRB + XAREA + RING;
const ACH: usize = 32;
const APW: usize = 264;
const WS_AP: usize = 20496;
const WS_LEN: usize = WS_AP + 16 * ACH * APW + 64;
/// Limite da atencao densa deste caminho.
pub(in crate::forward) const S4_MAX_POS: usize = 2048;

#[repr(C)] #[derive(Clone, Copy, Default)]
struct Seg { groups: u32, eb: u32, rows: u32, yoff: u32, xoff: u32, cols: u32, gb: u32, u: u16, xw: u16, ty: u8, i8: u8, kind: u8, lg_u: u8, lgtpm: u8, pool: u8, lvl: u8, ylog: u8 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Lv { xb: u16, s0: u8, ns: u8 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct LayerP { seg: [u64; SPL], g: [u64; 2], conv_w: u64, dt: u64, ssm_a: u64, ssm_norm: u64, conv_st: u64, qn: u64, kn: u64, kc: u64, vc: u64 }
#[repr(C)]
struct Hdr { tmpl: [[Seg; SPL]; 3], lv: [[Lv; NLV]; 3], rtab: [u16; NQ + 1], lp: u64, y: u64, ximg: u64, ws: u64, r: u64, logits: u64, eps: f32, max_ctx: u32 }
#[repr(C)]
struct Cfg { hdr: u64, ctr: u64, err: u64, prof: u64, lv0: i32, lv1: i32, comb0: i32, fin: i32, pos: u32 }

pub(super) struct S4 { _m: Module, f: Function, hdr: DevBuf, _lp: DevBuf, _y: DevBuf, _ximg: DevBuf, _ws: DevBuf, ctr: DevBuf, err: DevBuf,
                      /// QR_MK_PROF=1: carimbos do mestre do SM 0 (6 por nivel) e a soma por (tipo, nivel, trecho) em ciclos
                      prof: Option<DevBuf>, acc: std::cell::RefCell<(Vec<f64>, u64)> }

/// Segmento de um tipo de camada: matriz (`m`), `nmat` matrizes roteadas (pool), `nx` vetores de x, nivel.
struct Def<'a> { m: Option<&'a FMat>, state: bool, nmat: usize, nx: usize, lvl: u8, ylog: bool }

fn ty_id(t: GgmlType) -> Res<u8> {
    Ok(match t { GgmlType::F32 => 0, GgmlType::Q8_0 => 8, GgmlType::Q4K => 12, GgmlType::Q5K => 13, GgmlType::Q6K => 14, GgmlType::IQ4XS => 23, _ => return Err(format!("{t:?}: sem kernel no S4")) })
}
/// (uel, nch, tl, pad) do formato repacked (gemv_fast.cuh `F<TY>`).
fn fi(ty: u8) -> (usize, usize, usize, usize) { match ty { 0 => (4, 1, 0, 0), 8 => (64, 4, 4, 4), 12 => (256, 9, 0, 4), 13 => (256, 11, 0, 4), 14 => (256, 13, 2, 4), _ => (256, 8, 8, 4) } }
fn tile_bytes(ty: u8) -> usize { let (_, nch, tl, _) = fi(ty); 32 * (nch * 16 + tl) }
fn xwords(ty: u8, i8: bool, cols: usize) -> usize {
    let (uel, _, _, pad) = fi(ty);
    let (u, nsb) = (cols / uel, (uel / 32).max(1));
    if i8 { ((u * (uel + 16) + 3) / 4 + u * (2 * nsb + 1) + 3) / 4 * 4 } else { (u * (uel + pad) + cols / 32 + 3) / 4 * 4 }
}
fn lg2(v: usize) -> u8 { let mut l = 0; while (1usize << l) < v { l += 1; } l }

impl<'g> Model<'g> {
    fn s4_defs<'a>(fw: &'a FastW, il: usize) -> Vec<Def<'a>> {
        let d = |m: &'a FMat, lvl: u8| Def { m: Some(m), state: false, nmat: 1, nx: 1, lvl, ylog: false };
        let none = |lvl: u8| Def { m: None, state: false, nmat: 1, nx: 1, lvl, ylog: false };
        if il == NLAY {
            return vec![d(&fw.head_hc.down, 0), d(&fw.head_hc.up, 1), Def { ylog: true, ..d(&fw.head_out, 2) }];
        }
        let lw = &fw.layers[il];
        let mut v = vec![d(&lw.hc[0].down, 0), d(&lw.hc[0].up, 1)];
        match &lw.mixer {
            FMixer::Gdn { qkvz, ba, out, .. } => { v.push(d(qkvz, 2)); v.push(d(ba, 2)); v.push(Def { state: true, ..none(3) }); v.push(d(out, 4)); }
            FMixer::Attn { qkv, o, .. } => { v.push(d(qkv, 2)); v.push(none(2)); v.push(none(3)); v.push(d(o, 4)); }
        }
        v.extend([d(&lw.hc[1].down, 5), d(&lw.hc[1].up, 6), d(&lw.router, 7), d(&lw.sh_gu, 7),
                  Def { nmat: N_USED, ..d(&lw.exp_gu, 7) }, d(&lw.sh_down, 8), Def { nmat: N_USED, nx: N_USED, ..d(&lw.exp_down, 8) }]);
        v
    }

    /// Monta os moldes de segmento por tipo de camada (GDN, atencao, cabeca), a tabela de ponteiros por camada e a
    /// rotacao de balanceamento entre SMs. Confere que todas as camadas do mesmo tipo tem as mesmas formas.
    pub(super) fn s4_build(&self, fw: &FastW) -> Res<S4> {
        let all_i8 = std::env::var("QR_MK_I8").is_ok_and(|v| v == "1");
        let type_of = |il: usize| if il == NLAY { 2 } else if self.hp.recurrent_layers[il] { 0 } else { 1 };
        for il in 0..NLAY { if type_of(il) != usize::from(il % 4 == 3) { return Err(format!("camada {il}: o S4 espera atencao so em il % 4 == 3")); } }
        let fused = [fw.layers[0].hc[0].fused, fw.layers[0].hc[0].fused, fw.head_hc.fused];
        if fw.layers.iter().any(|l| l.hc[0].fused != fused[0] || l.hc[1].fused != fused[0]) { return Err("S4: hc_up permutado em umas camadas e nao em outras".into()); }
        let first = [0usize, 3, NLAY];
        let sig = |d: &Def| d.m.map(|m| (m.ty, m.rows, m.cols, m.buf.bytes));
        for il in 0..NLAY {
            let (a, b) = (Self::s4_defs(fw, il), Self::s4_defs(fw, first[type_of(il)]));
            if a.iter().zip(&b).any(|(x, y)| sig(x) != sig(y)) { return Err(format!("camada {il}: formas diferentes das da camada {}", first[type_of(il)])); }
        }
        // y: uma area so, offsets por indice de segmento (maior entre GDN e atencao); a cabeca reusa os dois primeiros
        let defs: Vec<Vec<Def>> = first.iter().map(|&il| Self::s4_defs(fw, il)).collect();
        let yrows = |d: &Def| if d.state { 4096 } else { d.m.map_or(0, |m| m.rows * d.nmat) };
        let mut yoff = [0u32; SPL + 1];
        for j in 0..SPL { yoff[j + 1] = yoff[j] + (yrows(&defs[0][j]).max(yrows(&defs[1][j])) as u32).div_ceil(4) * 4; }
        // SAFETY: Hdr e POD (inteiros); zero e um valor valido.
        let mut h: Hdr = unsafe { std::mem::zeroed() };
        let mut gbs = [[0f64; SPL]; 3];
        for t in 0..3 {
            let mut xo = [0usize; NLV];
            for (j, d) in defs[t].iter().enumerate() {
                let s = &mut h.tmpl[t][j];
                s.lvl = d.lvl; s.yoff = yoff[j]; s.ylog = d.ylog as u8 | if (j == 1 || j == 7) && fused[t] { 2 } else { 0 };
                let v = &mut h.lv[t][d.lvl as usize];
                if v.ns == 0 { v.s0 = j as u8; }
                v.ns += 1;
                if d.state { s.kind = 1; s.groups = 512; s.gb = 4096; s.rows = 4096; xo[d.lvl as usize] += 4160 * 4; gbs[t][j] = 8192.0; continue; }
                let Some(m) = d.m else { continue };
                let ty = ty_id(m.ty)?;
                let (uel, ..) = fi(ty);
                let (u, tpm) = (m.cols / uel, m.rows * (m.cols / uel) / 32);
                if m.rows * u % 32 != 0 || !u.is_power_of_two() || !(u >= 32 || 32 % u == 0) { return Err(format!("S4: segmento {j} {}x{} nao fecha em tiles", m.rows, m.cols)); }
                let tpj = if u >= 32 { u / 32 } else { 1 };
                let i8 = ty != 0 && (all_i8 || !((ty == 8 || ty == 14) && d.nx <= 1 && xwords(ty, false, m.cols) * 4 + 8192 <= 24576));
                let xw = xwords(ty, i8, m.cols);
                let eb = if d.nmat > 1 { ff::packed_len(m.ty, m.rows, m.cols) } else { 0 };
                if d.nmat > 1 && (eb * N_EXPERT != m.buf.bytes || !tpm.is_power_of_two()) { return Err(format!("S4: pool do segmento {j} com {} bytes", m.buf.bytes)); }
                if d.nmat == 1 && tpm * tile_bytes(ty) != m.buf.bytes { return Err(format!("S4: segmento {j} com {} bytes, esperava {}", m.buf.bytes, tpm * tile_bytes(ty))); }
                *s = Seg { groups: (d.nmat * tpm / tpj) as u32, eb: eb as u32, rows: m.rows as u32, cols: m.cols as u32, gb: (tpj * tile_bytes(ty)) as u32,
                           u: u as u16, xw: if d.nx > 1 { xw as u16 } else { 0 }, ty, i8: i8 as u8, lg_u: lg2(u), lgtpm: lg2(tpm), pool: (d.nmat > 1) as u8,
                           xoff: xo[d.lvl as usize] as u32, ..*s };
                xo[d.lvl as usize] += d.nx * xw * 4;
                gbs[t][j] = s.gb as f64;
            }
            for l in 0..NLV {
                if xo[l] > XAREA { return Err(format!("S4: x do nivel {l} (tipo {t}) com {} bytes nao cabe", xo[l])); }
                h.lv[t][l].xb = xo[l].div_ceil(512) as u16;
            }
        }
        // rotacao por segmento: a que deixa os bytes acumulados por SM mais parelhos
        let mut pb = [0f64; NSM];
        for l in 0..=NLAY {
            let t = type_of(l);
            for j in 0..defs[t].len() {
                let (g, gb) = (h.tmpl[t][j].groups as usize, gbs[t][j]);
                let cnt = |sm: usize, r: usize| ((sm + 1) * g + r) / NSM - (sm * g + r) / NSM;
                let (mut best, mut bestv) = (0, f64::MAX);
                for r in 0..NSM {
                    let (mut mx, mut mn) = (0f64, f64::MAX);
                    for sm in 0..NSM { let v = pb[sm] + cnt(sm, r) as f64 * gb; mx = mx.max(v); mn = mn.min(v); }
                    if mx - mn < bestv { bestv = mx - mn; best = r; }
                }
                h.rtab[l * SPL + j] = best as u16;
                for sm in 0..NSM { pb[sm] += cnt(sm, best) as f64 * gb; }
            }
        }
        // ponteiros por camada
        let mut lp = vec![LayerP::default(); NLAY + 1];
        let mut eps = 1e-6f32;
        for (il, p) in lp.iter_mut().enumerate() {
            for (j, d) in Self::s4_defs(fw, il).iter().enumerate() { if let Some(m) = d.m { p.seg[j] = m.buf.ptr; } }
            if il == NLAY { p.g[0] = fw.head_hc.norm.ptr; continue; }
            let lw = &fw.layers[il];
            p.g = [lw.hc[0].norm.ptr, lw.hc[1].norm.ptr];
            match &lw.mixer {
                FMixer::Gdn { w, .. } => {
                    let st = self.gdn[il].as_ref().ok_or(format!("camada {il}: sem estado GDN"))?;
                    p.seg[4] = st.s.ptr; p.conv_st = st.conv.ptr;
                    p.conv_w = w.conv_w.ptr; p.dt = w.dt_bias.ptr; p.ssm_a = w.ssm_a.ptr; p.ssm_norm = w.norm.ptr; eps = w.eps;
                }
                FMixer::Attn { qn, kn, .. } => {
                    let kv = self.kv[il].as_ref().ok_or(format!("camada {il}: sem KV"))?;
                    p.qn = qn.ptr; p.kn = kn.ptr; p.kc = kv.k.ptr; p.vc = kv.v.ptr;
                }
            }
        }
        let max_ctx = self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx);
        let s = &self.s;
        let d_lp = upload(s, &lp).map_err(e)?;
        let (d_y, d_ximg, d_ws) = (f32buf(yoff[SPL] as usize)?, DevBuf::new(XAREA + 8192).map_err(e)?, f32buf(WS_LEN)?);
        let (ctr, err, d_hdr) = (DevBuf::new(256).map_err(e)?, DevBuf::new(16).map_err(e)?, DevBuf::new(HDRB).map_err(e)?);
        for b in [&d_y, &d_ximg, &d_ws, &ctr, &err, &d_hdr] { s.memset(b, 0).map_err(e)?; }
        h.lp = d_lp.ptr; h.y = d_y.ptr; h.ximg = d_ximg.ptr; h.ws = d_ws.ptr; h.r = self.b.r.ptr; h.logits = self.b.logits.ptr;
        h.eps = eps; h.max_ctx = max_ctx as u32;
        if std::mem::size_of::<Hdr>() > HDRB - 320 { return Err("S4: Hdr maior que o espaco em smem".into()); }
        // SAFETY: Hdr e repr(C) sem ponteiros Rust; lido como bytes.
        let hb = unsafe { std::slice::from_raw_parts((&h as *const Hdr).cast::<u8>(), std::mem::size_of::<Hdr>()) };
        s.copy_htod(&d_hdr, hb).map_err(e)?;
        let m = Module::load(king_cuda::cubin::S4).map_err(e)?;
        let f = m.function("s4_run").map_err(e)?;
        f.set_max_dynamic_smem(SMEM as u32).map_err(e)?;
        s.sync().map_err(e)?;
        let prof = if std::env::var("QR_MK_PROF").is_ok_and(|v| v == "1") { Some(DevBuf::new(NGL * 48).map_err(e)?) } else { None };
        Ok(S4 { _m: m, f, hdr: d_hdr, _lp: d_lp, _y: d_y, _ximg: d_ximg, _ws: d_ws, ctr, err, prof, acc: std::cell::RefCell::new((vec![0f64; 3 * NLV * 5], 0)) })
    }

    /// Niveis das camadas `[l0, l1)` (`l1 == NLAY + 1` inclui a cabeca) num lancamento cooperativo de 82 blocos.
    fn s4_launch(&self, k: &S4, l0: usize, l1: usize, fin: bool, pos: usize) -> Res<()> {
        let lv = |l: usize| if l > NLAY { NGL } else { l * NLV } as i32;
        self.s.memset(&k.ctr, 0).map_err(e)?;
        let mut c = Cfg { hdr: k.hdr.ptr, ctr: k.ctr.ptr, err: k.err.ptr, prof: k.prof.as_ref().map_or(0, |p| p.ptr), lv0: lv(l0), lv1: lv(l1), comb0: 0, fin: fin as i32, pos: pos as u32 };
        // SAFETY: s4_run(Cfg) recebe a struct por valor; `Cfg` e repr(C) e espelha a de s4.cu.
        unsafe { self.s.launch_cooperative(k.f, Launch { grid: (NSM as u32, 1, 1), block: (512, 1, 1), smem: SMEM as u32 }, &mut [arg!(c)]).map_err(e) }
    }

    /// Um passo pelo motor S4. Com `hook`, um lancamento por camada (R materializado depois de cada uma).
    pub(super) fn decode_s4(&mut self, tok: u32, mut hook: Option<Hook>) -> Res<u32> {
        let t0 = Instant::now();
        let pos = self.tokens.len();
        let cap = S4_MAX_POS.min(self.kv.iter().flatten().next().map_or(usize::MAX, |k| k.max_ctx));
        if pos >= cap { return Err(format!("posicao {pos}: o caminho S4 (QR_MK=1) usa atencao densa ate {cap} celulas")); }
        let fw = self.fast.as_ref().unwrap();
        if fw.pending() { return Err("QR_MK=1 com um graph pendente do caminho rapido".into()); }
        if fw.s4.get().is_none() { let k = self.s4_build(fw)?; let _ = fw.s4.set(k); }
        let k = fw.s4.get().unwrap();
        let emb = self.ple_embd(tok)?;
        self.tokens.push(tok);
        let (s, b) = (&self.s, &self.b);
        s.copy_htod(&b.tok, &[tok as i32]).map_err(e)?;
        s.copy_htod(&b.pos, &[pos as u32]).map_err(e)?;
        let (mut t, mut tp, mut v, mut r) = (fw.tbl.ptr, b.tok.ptr, fw.vocab as i32, b.r.ptr);
        // SAFETY: embed_q5k(const uchar*, const int*, int, float*); grid 8 x 256 = 2048 elementos.
        unsafe { s.launch(self.embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(t), arg!(tp), arg!(v), arg!(r)]).map_err(e)?; }
        let t1 = Instant::now();
        match hook.as_mut() {
            None => {
                self.s4_launch(k, 0, self.ple_il, true, pos)?;
                s.copy_htod(&self.ple.emb, &emb).map_err(e)?;
                self.ple.step_dev(s, &b.r)?;
                self.s4_launch(k, self.ple_il, NLAY + 1, false, pos)?;
            }
            Some(hk) => {
                for il in 0..NLAY {
                    if il == self.ple_il { s.copy_htod(&self.ple.emb, &emb).map_err(e)?; self.ple.step_dev(s, &b.r)?; }
                    self.s4_launch(k, il, il + 1, true, pos)?;
                    hk(il, s, &b.r)?;
                }
                self.s4_launch(k, NLAY, NLAY + 1, false, pos)?;
            }
        }
        s.copy_dtod_raw(self.hn.ptr, b.r.ptr, R_LEN * 4).map_err(e)?; // h_nextn (R depois da camada 39; a cabeca nao mexe em R)
        let (mut x, mut n, mut pv, mut pi, mut cnt, mut o, mut pp) = (b.logits.ptr, (b.logits.bytes / 4) as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, b.tok.ptr, b.pos.ptr);
        // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*).
        unsafe { s.launch(self.argmax_mb, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(pv), arg!(pi), arg!(cnt), arg!(o), arg!(pp)]).map_err(e)?; }
        let (mut id, mut er) = ([0i32], [0i32]);
        let t2 = Instant::now();
        s.copy_dtoh(&mut id, &b.tok).map_err(e)?;
        s.copy_dtoh(&mut er, &k.err).map_err(e)?;
        s.sync().map_err(e)?;
        if er[0] != 0 { s.memset(&k.err, 0).map_err(e)?; return Err(format!("S4: kernel abortou com o codigo {} na posicao {pos}", er[0])); }
        let t3 = Instant::now();
        if let (Some(p), None) = (&k.prof, &hook) {
            // trechos por nivel, do lancamento B (niveis da camada ple_il em diante): itens do nivel anterior, barreira,
            // cola, copia do x, roteador (espera + top-k)
            let mut st = vec![0i64; NGL * 6];
            s.copy_dtoh(&mut st, p).map_err(e)?;
            s.sync().map_err(e)?;
            let mut a = k.acc.borrow_mut();
            for gl in self.ple_il * NLV + 1..NGL {
                let (l, lvl) = if gl >= NLAY * NLV { (NLAY, gl - NLAY * NLV) } else { (gl / NLV, gl % NLV) };
                let t = if l == NLAY { 2 } else { usize::from(l % 4 == 3) };
                let (c, pv) = (&st[gl * 6..gl * 6 + 6], &st[(gl - 1) * 6..gl * 6]);
                let prev_end = if gl % NLV == 8 && l < NLAY + 1 && (gl - 1) % NLV == 7 && gl - 1 < NLAY * NLV { pv[5] } else { pv[3] };
                let d = [c[0] - prev_end, c[1] - c[0], c[2] - c[1], c[3] - c[2], if lvl == 7 && l < NLAY { c[5] - c[3] } else { 0 }];
                for (i, v) in d.iter().enumerate() { a.0[(t * NLV + lvl) * 5 + i] += *v as f64; }
            }
            a.1 += 1;
        }
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
        self.timing.set(tm);
        Ok(id[0] as u32)
    }
}

impl Drop for S4 {
    fn drop(&mut self) {
        let a = self.acc.borrow();
        if self.prof.is_none() || a.1 == 0 { return; }
        // ciclos do clock64 por token, somados sobre as camadas do tipo (30 GDN, 10 atencao menos as antes da PLE, cabeca)
        let tot: f64 = a.0.iter().sum();
        eprintln!("perfil S4 (mestre do SM 0, {} tokens): % do lancamento B por (tipo, nivel): itens-do-nivel-anterior barreira cola copia roteador", a.1);
        for t in 0..3 { for l in 0..NLV {
            let r = &a.0[(t * NLV + l) * 5..(t * NLV + l) * 5 + 5];
            if r.iter().sum::<f64>() == 0.0 { continue; }
            eprintln!("  tipo {t} nivel {l}: {}", r.iter().map(|v| format!("{:6.2}", v / tot * 100.0)).collect::<Vec<_>>().join(" "));
        } }
        let mut col = [0f64; 5];
        for (i, v) in a.0.iter().enumerate() { col[i % 5] += v; }
        eprintln!("  total: {}", col.iter().map(|v| format!("{:6.2}", v / tot * 100.0)).collect::<Vec<_>>().join(" "));
    }
}
