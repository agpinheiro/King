//! F6b: verificacao em lote de T = 1 + n tokens (greedy) e o laco de decodificacao especulativa com o rascunho MTP.
//!
//! Os GEMV densos leem cada peso uma vez para as T colunas (`Fast::gemv_t`, `hc_up_t`: bit a bit iguais ao de uma coluna);
//! os experts rodam 8*T matrizes num lancamento (cada token tem os seus). Tudo que e por token (norm, roteador, GDN,
//! atencao, PLE, argmax) e o MESMO kernel do passo de um token, lancado T vezes em fatias dos buffers, na ordem dos
//! tokens: por isso o resultado e identico ao greedy normal. O estado recorrente (GDN conv+S, historico da PLE) ganha
//! um retrato depois de cada token menos o ultimo, para desfazer os tokens rejeitados.
use super::*;
use qr_cuda::{Graph, PinnedBuf};
use std::mem::ManuallyDrop;
use std::time::Instant;

pub(super) const MAXT: usize = 4;
const OFF_TOKS: usize = MAXT * 2048 * 4;
const OFF_POS: usize = OFF_TOKS + 16;
const OFF_OUT: usize = OFF_POS + 16;
const STAGE: usize = OFF_OUT + 16;

pub(super) struct Spec {
    r: DevBuf, xn: DevBuf, li: DevBuf, lo: DevBuf, gate: DevBuf, inj: DevBuf, a: DevBuf, y: DevBuf, qkvz: DevBuf, ba: DevBuf, gy: DevBuf, qkv: DevBuf,
    pregate: DevBuf, gated: DevBuf, logits_r: DevBuf, ids: DevBuf, wts: DevBuf, gu: DevBuf, sw: DevBuf, ed: DevBuf, sgu: DevBuf,
    ssw: DevBuf, sh: DevBuf, sgate: DevBuf, moe: DevBuf, ffn: DevBuf, c: DevBuf, logits: DevBuf,
    toks: DevBuf, pos: DevBuf, out: DevBuf,
    /// R depois da camada 39 de cada token da verificacao (o `h_nextn` verdadeiro, para o MTP).
    hnv: DevBuf,
    stage: PinnedBuf,
    /// Por camada GDN: (conv, S) depois de cada token menos o ultimo; PLE: historico da conv.
    gsnap: Vec<Option<(DevBuf, DevBuf)>>, psnap: DevBuf,
    graphs: RefCell<Vec<Option<Graph>>>,
    /// T da ultima verificacao (para `commit`).
    t_last: Cell<usize>,
    /// Diagnostico: R de cada coluna depois de cada camada (so no caminho direto).
    pub(super) dbg: RefCell<Option<Vec<Vec<f32>>>>,
}

fn vw(b: &DevBuf, i: usize, n: usize) -> ManuallyDrop<DevBuf> { ManuallyDrop::new(DevBuf { ptr: b.ptr + (i * n * 4) as u64, bytes: n * 4 }) }

/// Contadores do laco especulativo.
#[derive(Default, Debug, Clone)]
pub struct SpecStats {
    pub steps: usize, pub tokens: usize,
    /// `tried[k]`: vezes que o rascunho k+1 foi conferido; `hit[k]`: acertou (dado que os anteriores acertaram).
    pub tried: Vec<usize>, pub hit: Vec<usize>,
    pub verify_s: f64, pub mtp_s: f64, pub total_s: f64,
}

impl<'g> Model<'g> {
    /// Aloca os buffers de lote e os retratos de estado (~0,2 GiB). Precisa de `enable_mtp` antes so para o laco `spec_generate`.
    pub fn enable_spec(&mut self) -> Res<()> {
        if self.fast.is_none() { return Err("especulacao so no caminho rapido".into()); }
        let m = MAXT;
        let sp = Spec {
            r: f32buf(m * R_LEN)?, xn: f32buf(m * R_LEN)?, li: f32buf(m * 260)?, lo: f32buf(m * 256)?, gate: f32buf(m * R_LEN)?, inj: f32buf(m * 4)?, a: f32buf(m * N_EMBD)?, y: f32buf(m * N_EMBD)?,
            qkvz: f32buf(m * 12288)?, ba: f32buf(m * 64)?, gy: f32buf(m * 4096)?, qkv: f32buf(m * 9216)?, pregate: f32buf(m * 4096)?, gated: f32buf(m * 4096)?,
            logits_r: f32buf(m * N_EXPERT)?, ids: f32buf(m * N_USED)?, wts: f32buf(m * N_USED)?, gu: f32buf(m * N_USED * 2 * N_FF)?,
            sw: f32buf(m * N_USED * N_FF)?, ed: f32buf(m * N_USED * N_EMBD)?, sgu: f32buf(m * 2 * N_FF)?, ssw: f32buf(m * N_FF)?, sh: f32buf(m * N_EMBD)?,
            sgate: f32buf(m)?, moe: f32buf(m * N_EMBD)?, ffn: f32buf(m * N_EMBD)?, c: f32buf(m * N_EMBD)?, logits: f32buf(m * 248320)?,
            toks: f32buf(m)?, pos: f32buf(m)?, out: f32buf(m)?, hnv: f32buf(m * R_LEN)?,
            stage: PinnedBuf::new(STAGE).map_err(e)?,
            gsnap: (0..N_LAYER).map(|il| if self.gdn[il].is_some() { Ok(Some((f32buf((m - 1) * CONV_STATE_LEN)?, f32buf((m - 1) * S_LEN)?))) } else { Ok(None) }).collect::<Res<_>>()?,
            psnap: f32buf((m - 1) * 9 * R_LEN)?,
            graphs: RefCell::new((0..=m).map(|_| None).collect()), t_last: Cell::new(0), dbg: RefCell::new(None),
        };
        self.fast.as_mut().unwrap().spec = Some(sp);
        self.s.sync().map_err(e)
    }

    /// Liga/desliga o diagnostico por camada; `take_dbg` devolve R[camada][coluna*R_LEN..].
    pub fn set_dbg(&self, on: bool) { *self.fast.as_ref().unwrap().spec.as_ref().unwrap().dbg.borrow_mut() = if on { Some(Vec::new()) } else { None }; }
    pub fn take_dbg(&self) -> Vec<Vec<f32>> { self.fast.as_ref().unwrap().spec.as_ref().unwrap().dbg.borrow_mut().take().unwrap_or_default() }

    pub fn dbg_logits(&self, t: usize) -> Res<Vec<f32>> { crate::download(&self.s, &self.fast.as_ref().unwrap().spec.as_ref().unwrap().logits, t * 248320).map_err(e) }

    /// `hnv[i]` (R_LEN f32 no dispositivo) da ultima verificacao.
    fn hnv_ptr(&self, i: usize) -> u64 { self.fast.as_ref().unwrap().spec.as_ref().unwrap().hnv.ptr + (i * R_LEN * 4) as u64 }

    /// HC_MIX em lote: (hc_norm por token se `!normed`) -> hc_down -> hc_up fundido; `a`/`out` recebe as T entradas do mixer.
    fn vmix(&self, fw: &FastW, sp: &Spec, hc: &FHc, t: usize, normed: bool, out: &DevBuf) -> Res<()> {
        let s = &self.s;
        if !normed { for i in 0..t { self.hcm.hc_norm_ptr(s, sp.r.ptr + (i * R_LEN * 4) as u64, hc.norm.ptr, sp.xn.ptr + (i * R_LEN * 4) as u64).map_err(e)?; } }
        fw.fast.gemv_t(s, hc.down.ty, hc.down.buf.ptr, sp.xn.ptr, R_LEN, sp.li.ptr, hc.down.rows, hc.down.cols, t).map_err(e)?;
        if hc.fused && hc.down.rows != 260 { return Err("hc fundido espera down com 260 linhas".into()); }
        if hc.fused { return fw.fast.hc_up_t(s, hc.up.buf.ptr, sp.li.ptr, sp.xn.ptr, out.ptr, sp.inj.ptr, t).map_err(e); }
        for i in 0..t { self.hcm.hc_split(s, &vw(&sp.li, i, hc.down.rows), &vw(&sp.lo, i, 256), &vw(&sp.inj, i, 4)).map_err(e)?; }
        self.gt(fw, &hc.up, sp.lo.ptr, 256, sp.gate.ptr, t)?;
        for i in 0..t { self.hcm.hc_pre(s, &vw(&sp.xn, i, R_LEN), &vw(&sp.gate, i, hc.up.rows), &vw(out, i, N_EMBD)).map_err(e)?; }
        Ok(())
    }

    fn gt(&self, fw: &FastW, m: &FMat, x: u64, x_stride: usize, y: u64, t: usize) -> Res<()> {
        fw.fast.gemv_t(&self.s, m.ty, m.buf.ptr, x, x_stride, y, m.rows, m.cols, t).map_err(e)
    }

    fn flayer_v(&self, fw: &FastW, sp: &Spec, il: usize, t: usize) -> Res<()> {
        let (s, b, lw) = (&self.s, &self.b, &fw.layers[il]);
        self.vmix(fw, sp, &lw.hc[0], t, il != 0 && il != self.ple_il, &sp.a)?;
        match &lw.mixer {
            FMixer::Gdn { qkvz, ba, out, w } => {
                self.gt(fw, qkvz, sp.a.ptr, N_EMBD, sp.qkvz.ptr, t)?;
                self.gt(fw, ba, sp.a.ptr, N_EMBD, sp.ba.ptr, t)?;
                let st = self.gdn[il].as_ref().unwrap();
                for i in 0..t {
                    gdn_decode(&self.gdn_k, s, w, st, &b.gscr, &vw(&sp.qkvz, i, 12288), &vw(&sp.ba, i, 64), &vw(&sp.gy, i, 4096)).map_err(e)?;
                    if i + 1 < t {
                        let (cs, ss) = sp.gsnap[il].as_ref().unwrap();
                        s.copy_dtod_raw(cs.ptr + (i * CONV_STATE_LEN * 4) as u64, st.conv.ptr, CONV_STATE_LEN * 4).map_err(e)?;
                        s.copy_dtod_raw(ss.ptr + (i * S_LEN * 4) as u64, st.s.ptr, S_LEN * 4).map_err(e)?;
                    }
                }
                self.gt(fw, out, sp.gy.ptr, 4096, sp.y.ptr, t)?;
            }
            FMixer::Attn { qkv, o, qn, kn } => {
                let kv = self.kv[il].as_ref().unwrap();
                self.gt(fw, qkv, sp.a.ptr, N_EMBD, sp.qkv.ptr, t)?;
                for i in 0..t {
                    let base = sp.qkv.ptr + (i * 9216 * 4) as u64;
                    let (q, k, v, pp) = (base, base + 8192 * 4, base + 8704 * 4, sp.pos.ptr + (i * 4) as u64);
                    self.attn.prep_ptrs(s, q, k, v, qn, kn, 0, pp, kv, &b.prep).map_err(e)?;
                    self.attn.decode_ptrs(s, b.prep.q_rope.ptr, q, kv, 1, pp, vw(&sp.pregate, i, 4096).ptr, vw(&sp.gated, i, 4096).ptr).map_err(e)?;
                }
                self.gt(fw, o, sp.gated.ptr, 4096, sp.y.ptr, t)?;
            }
        }
        for i in 0..t {
            self.hcm.hc_post_norm(s, &vw(&sp.y, i, N_EMBD), &vw(&sp.r, i, R_LEN), &vw(&sp.inj, i, 4), &lw.hc[1].norm, &vw(&sp.xn, i, R_LEN)).map_err(e)?;
        }
        self.vmix(fw, sp, &lw.hc[1], t, true, &sp.a)?;
        self.gt(fw, &lw.router, sp.a.ptr, N_EMBD, sp.logits_r.ptr, t)?;
        for i in 0..t { self.hcm.moe_route(s, &vw(&sp.logits_r, i, N_EXPERT), &vw(&sp.ids, i, N_USED), &vw(&sp.wts, i, N_USED)).map_err(e)?; }
        let (g, d) = (&lw.exp_gu, &lw.exp_down);
        fw.fast.batch_y(s, g.ty, g.buf.ptr, sp.ids.ptr, t * N_USED, sp.a.ptr, N_EMBD, N_USED, sp.gu.ptr, g.rows, g.cols).map_err(e)?;
        self.hcm.swiglu_gu(s, sp.gu.ptr, sp.sw.ptr, N_FF, t * N_USED).map_err(e)?;
        fw.fast.batch_y(s, d.ty, d.buf.ptr, sp.ids.ptr, t * N_USED, sp.sw.ptr, N_FF, 1, sp.ed.ptr, d.rows, d.cols).map_err(e)?;
        self.gt(fw, &lw.sh_gu, sp.a.ptr, N_EMBD, sp.sgu.ptr, t)?;
        self.hcm.swiglu_gu(s, sp.sgu.ptr, sp.ssw.ptr, N_FF, t).map_err(e)?;
        self.gt(fw, &lw.sh_down, sp.ssw.ptr, N_FF, sp.sh.ptr, t)?;
        for i in 0..t {
            self.hcm.dot(s, &lw.sh_gate_inp, &vw(&sp.a, i, N_EMBD), &vw(&sp.sgate, i, 1), N_EMBD).map_err(e)?;
            self.hcm.moe_out(s, &vw(&sp.ed, i, N_USED * N_EMBD), &vw(&sp.wts, i, N_USED), &vw(&sp.sh, i, N_EMBD), &vw(&sp.sgate, i, 1),
                             &vw(&sp.moe, i, N_EMBD), &vw(&sp.ffn, i, N_EMBD)).map_err(e)?;
        }
        let next = if il + 1 < N_LAYER { &fw.layers[il + 1].hc[0].norm } else { &fw.head_hc.norm };
        for i in 0..t {
            let (f, r, inj) = (vw(&sp.ffn, i, N_EMBD), vw(&sp.r, i, R_LEN), vw(&sp.inj, i, 4));
            if il + 1 != self.ple_il { self.hcm.hc_post_norm(s, &f, &r, &inj, next, &vw(&sp.xn, i, R_LEN)).map_err(e)?; }
            else { self.hcm.hc_post(s, &f, &r, &inj, &r).map_err(e)?; }
        }
        Ok(())
    }

    /// O forward inteiro de T tokens (entradas ja na area pinned).
    fn fenqueue_v(&self, fw: &FastW, sp: &Spec, t: usize) -> Res<()> {
        let s = &self.s;
        // SAFETY: area pinned com STAGE bytes; offsets alinhados a 4.
        unsafe {
            let p = sp.stage.as_ptr();
            s.copy_htod(&sp.toks, std::slice::from_raw_parts(p.add(OFF_TOKS).cast::<i32>(), t)).map_err(e)?;
            s.copy_htod(&sp.pos, std::slice::from_raw_parts(p.add(OFF_POS).cast::<u32>(), t)).map_err(e)?;
        }
        for i in 0..t {
            let (mut tb, mut tp, mut v, mut r) = (fw.tbl.ptr, sp.toks.ptr + (i * 4) as u64, fw.vocab as i32, sp.r.ptr + (i * R_LEN * 4) as u64);
            // SAFETY: embed_q5k(const uchar*, const int*, int, float*).
            unsafe { s.launch(self.embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(tb), arg!(tp), arg!(v), arg!(r)]).map_err(e)?; }
        }
        for il in 0..N_LAYER {
            if il == self.ple_il {
                for i in 0..t {
                    // SAFETY: idem; o `ple_embd` do token i esta em OFF_EMB + i*2048*4.
                    unsafe { s.copy_htod(&self.ple.emb, std::slice::from_raw_parts(sp.stage.as_ptr().add(i * 2048 * 4).cast::<f32>(), 2048)).map_err(e)?; }
                    self.ple.step_dev(s, &vw(&sp.r, i, R_LEN))?;
                    if i + 1 < t { s.copy_dtod_raw(sp.psnap.ptr + (i * 9 * R_LEN * 4) as u64, self.ple.hist.ptr, 9 * R_LEN * 4).map_err(e)?; }
                }
            }
            self.flayer_v(fw, sp, il, t)?;
            if sp.dbg.borrow().is_some() {
                s.sync().map_err(e)?;
                let r = crate::download(s, &sp.r, t * R_LEN).map_err(e)?;
                sp.dbg.borrow_mut().as_mut().unwrap().push(r);
            }
        }
        for i in 0..t { s.copy_dtod_raw(sp.hnv.ptr + (i * R_LEN * 4) as u64, sp.r.ptr + (i * R_LEN * 4) as u64, R_LEN * 4).map_err(e)?; }
        self.vmix(fw, sp, &fw.head_hc, t, true, &sp.c)?;
        self.gt(fw, &fw.head_out, sp.c.ptr, N_EMBD, sp.logits.ptr, t)?;
        let n = fw.head_out.rows;
        for i in 0..t {
            let (mut x, mut nn, mut pv, mut pi, mut cnt, mut o, mut pp) = (sp.logits.ptr + (i * n * 4) as u64, n as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, sp.out.ptr + (i * 4) as u64, 0u64);
            // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*); posp = null.
            unsafe { s.launch(self.argmax_mb, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(nn), arg!(pv), arg!(pi), arg!(cnt), arg!(o), arg!(pp)]).map_err(e)?; }
        }
        // SAFETY: idem; OFF_OUT alinhado.
        let ids = unsafe { std::slice::from_raw_parts_mut(sp.stage.as_ptr().add(OFF_OUT).cast::<i32>(), t) };
        s.copy_dtoh(ids, &sp.out).map_err(e)
    }

    /// Consome `toks` (T <= 4) nas posicoes `tokens.len()..` e devolve, para cada um, o argmax depois dele. `tokens` ganha os T;
    /// `commit` descarta os que o chamador nao aceitou.
    pub fn verify(&mut self, toks: &[u32]) -> Res<Vec<u32>> {
        let t = toks.len();
        if !(1..=MAXT).contains(&t) { return Err(format!("verify: T = {t}")); }
        let pos0 = self.tokens.len();
        let cap = crate::attn::MAX_CELLS.min(self.max_ctx);
        if pos0 + t > cap { return Err(format!("posicao {}: o cache/kernel de atencao cobre {cap} celulas", pos0 + t)); }
        let fw = self.fast.as_ref().ok_or("sem caminho rapido")?;
        if fw.pending() { return Err("verify com decode_chain pendente".into()); }
        let sp = fw.spec.as_ref().ok_or("enable_spec nao chamado")?;
        let p = sp.stage.as_ptr();
        for (i, &tk) in toks.iter().enumerate() {
            let emb = self.ple_embd(tk)?;
            self.tokens.push(tk);
            // SAFETY: area pinned com STAGE bytes; a verificacao anterior terminou (sync).
            unsafe {
                std::ptr::copy_nonoverlapping(emb.as_ptr(), p.add(i * 2048 * 4).cast::<f32>(), 2048);
                p.add(OFF_TOKS + 4 * i).cast::<i32>().write(tk as i32);
                p.add(OFF_POS + 4 * i).cast::<u32>().write((pos0 + i) as u32);
            }
        }
        sp.t_last.set(t);
        let s = &self.s;
        let dbg = sp.dbg.borrow().is_some();
        let have = !dbg && sp.graphs.borrow()[t].is_some();
        if have { sp.graphs.borrow()[t].as_ref().unwrap().launch(s).map_err(e)?; }
        else {
            self.fenqueue_v(fw, sp, t)?;
            s.sync().map_err(e)?;
            if fw.use_graph && !dbg {
                s.begin_capture().map_err(e)?;
                let r = self.fenqueue_v(fw, sp, t);
                let g = s.end_capture().map_err(e);
                r?;
                sp.graphs.borrow_mut()[t] = Some(g?);
            }
        }
        s.sync().map_err(e)?;
        // SAFETY: o DtoH terminou no sync.
        Ok((0..t).map(|i| unsafe { p.add(OFF_OUT + 4 * i).cast::<i32>().read() } as u32).collect())
    }

    /// Mantem os `keep` primeiros tokens da ultima verificacao (1..=T): devolve o estado recorrente (GDN, PLE) ao retrato
    /// depois do token `keep - 1` e descarta o resto de `tokens`. O KV e as celulas do MTP alem disso sao sobrescritos depois.
    pub fn commit(&mut self, keep: usize) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("sem caminho rapido")?;
        let sp = fw.spec.as_ref().ok_or("enable_spec nao chamado")?;
        let t = sp.t_last.get();
        if keep == 0 || keep > t { return Err(format!("commit({keep}) de {t}")); }
        if keep < t {
            let (s, j) = (&self.s, keep - 1);
            for il in 0..N_LAYER {
                if let (Some(st), Some((cs, ss))) = (&self.gdn[il], &sp.gsnap[il]) {
                    s.copy_dtod_raw(st.conv.ptr, cs.ptr + (j * CONV_STATE_LEN * 4) as u64, CONV_STATE_LEN * 4).map_err(e)?;
                    s.copy_dtod_raw(st.s.ptr, ss.ptr + (j * S_LEN * 4) as u64, S_LEN * 4).map_err(e)?;
                }
            }
            s.copy_dtod_raw(self.ple.hist.ptr, sp.psnap.ptr + (j * 9 * R_LEN * 4) as u64, 9 * R_LEN * 4).map_err(e)?;
            s.sync().map_err(e)?;
        }
        let n = self.tokens.len() - t + keep;
        self.tokens.truncate(n);
        sp.t_last.set(0);
        Ok(())
    }

    /// Greedy especulativo: `prompt` token a token (com as celulas do MTP), depois `n` tokens com rascunho de profundidade
    /// `depth` (1..=3). Devolve os tokens gerados (os mesmos do greedy normal) e as estatisticas.
    pub fn spec_generate(&mut self, prompt: &[u32], n: usize, depth: usize) -> Res<(Vec<u32>, SpecStats)> {
        if !(1..MAXT).contains(&depth) { return Err(format!("profundidade {depth}")); }
        let zero = vec![0f32; R_LEN];
        let mut pend = 0u32;
        for (q, &tk) in prompt.iter().enumerate() {
            if q == 0 { self.mtp_run(HSrc::Host(&zero), tk, 0, false)?; }
            pend = self.decode(tk)?;
            if q + 1 < prompt.len() { self.mtp_run(HSrc::Trunk, prompt[q + 1], q + 1, false)?; }
        }
        let mut st = SpecStats { tried: vec![0; depth], hit: vec![0; depth], ..Default::default() };
        let mut out: Vec<u32> = Vec::with_capacity(n + depth + 1);
        let mut hsrc: Option<u64> = None; // None: o h do ultimo decode do tronco (self.hn)
        let t0 = Instant::now();
        while out.len() < n {
            let p0 = self.tokens.len();
            let tm = Instant::now();
            let h = |s: Option<u64>| match s { None => HSrc::Trunk, Some(p) => HSrc::Dev(p) };
            let mut drafts = Vec::with_capacity(depth);
            drafts.push(self.mtp_step(h(hsrc), pend, p0)?);
            for k in 1..depth { let d = self.mtp_step(HSrc::Chain, drafts[k - 1], p0 + k)?; drafts.push(d); }
            st.mtp_s += tm.elapsed().as_secs_f64();
            let tv = Instant::now();
            let toks: Vec<u32> = std::iter::once(pend).chain(drafts.iter().copied()).collect();
            let got = self.verify(&toks)?;
            st.verify_s += tv.elapsed().as_secs_f64();
            let mut a = 0;
            while a < depth {
                st.tried[a] += 1;
                if drafts[a] != got[a] { break; }
                st.hit[a] += 1;
                a += 1;
            }
            self.commit(a + 1)?;
            out.push(pend);
            out.extend_from_slice(&drafts[..a]);
            st.steps += 1;
            st.tokens += a + 1;
            pend = got[a];
            // celulas do MTP das posicoes aceitas com o h verdadeiro (as do rascunho usaram o h encadeado)
            let tm = Instant::now();
            for j in 1..=a { self.mtp_run(HSrc::Dev(self.hnv_ptr(j - 1)), drafts[j - 1], p0 + j, false)?; }
            st.mtp_s += tm.elapsed().as_secs_f64();
            hsrc = Some(self.hnv_ptr(a));
        }
        out.truncate(n);
        st.total_s = t0.elapsed().as_secs_f64();
        Ok((out, st))
    }
}
