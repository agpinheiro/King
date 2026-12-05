//! Caminho `QR_MK=2`: o token do modelo real pelo motor S6 (`kernels/s6.cu`: intermediario local, um lancamento
//! cooperativo de 82 blocos por token; linhas -> conta pequena -> colunas no mesmo SM, reducoes por `red` em ponto fixo).
//! Pesos por LINHAS: os mesmos buffers repacked do caminho com graph (`FastW`), lidos por ponteiro, inclusive o down dos
//! experts (Q4_K), que o kernel le por colunas NO LUGAR. Pesos por COLUNAS: so os tensores Q8_0 (hc_down, ssm_out,
//! attn_output, down do shared expert) ganham uma copia empacotada por colunas, feita aqui a partir do GGUF (~560 MiB).
//! Estado GDN, KV, historico da PLE e `tokens` sao os do modelo: os caminhos podem ser trocados entre tokens.
//! A atencao e densa (como no caminho com graph; o indexer QSA nao esta implementado em nenhum dos dois) e vai ate o
//! `--ctx` do modelo; acima de `S6_MAX_POS` vai por flash-decoding por cabeca kv (s6.cu: `attn_gqa_part`). MTP/spec continuam no graph.
//! Env: QR_S6_X8R=1 / QR_S6_X8C=1 (x em int8 nas linhas / colunas Q8_0), QR_S6_PERT=1 (atrasos aleatorios antes de cada
//! arrive: teste de determinismo), QR_S6_PROF=1 (tempo por fase, impresso no fim;
//! QR_S6_PROF_FROM=N: so as posicoes >= N).
use super::*;
use king_cuda::Module;

const NSM: usize = 82;
const NWK: usize = 64;
const NLAY: usize = N_LAYER;
const TC8: usize = 1088;
const HCD: usize = 33 * TC8;
const LW: usize = 21728;
const NST: usize = 24;
const SMEM: usize = 95232;
/// Posicoes do softmax em registradores (s6.cu: MAXP); acima disso o kernel usa `attn_gqa_part` / `attn_gqa_comb`.
pub(in crate::forward) const S6_MAX_POS: usize = 2048;
const MIN_FREE: usize = 1536 << 20;

/// Espelha `struct LP` de s6.cu.
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Lp { hd: [u64; 2], hu: [u64; 2], hg: [u64; 2], mw: u64, mb: u64, mo: u64, st: u64, cst: u64, cw: u64, dt: u64, sa: u64, sn: u64,
            rt: u64, sgu: u64, sdn: u64, egu: u64, edn: u64, pad: [u64; 4] }
/// Espelha `struct Cfg` de s6.cu.
#[repr(C)]
struct Cfg { lp: u64, acc: u64, ctr0: u64, err: u64, r: u64, logits: u64, scr: u64, dbg: u64, tl: u64,
             emb: u64, pk: u64, pv: u64, pnk: u64, pnq: u64, pnc: u64, pcw: u64, phist: u64,
             pos: u32, max_ctx: u32, epoch: u32, nht: u32, flags: i32, ple_il: i32, eps: f32, peps: f32 }

pub(super) struct S6 { _m: Module, f: Function, fl: Function, lp: DevBuf, acc: DevBuf, ctr0: DevBuf, err: DevBuf, scr: DevBuf, dbg: DevBuf, tl: Option<DevBuf>, _cols: Vec<DevBuf>,
                      epoch: Cell<u32>, flags: i32, eps: f32, max_ctx: u32, nht: u32,
                      /// QR_S6_PROF=1: soma dos trechos (ns, media dos 64 SMs trabalhadores) por (tipo de camada, carimbo) e tokens
                      prof: RefCell<(Vec<f64>, u64)> }

/// Um tile por colunas: 32 lanes x [16 B | 16 B | f16 d], cada lane = um bloco Q8_0 (linha, bloco de 32 colunas) cru do
/// GGUF (`[f16 d][32 i8]`, `nb` blocos por linha). Lane `None` fica zerada.
fn col_tile(out: &mut [u8], src: &[u8], nb: usize, lane: impl Fn(usize) -> Option<(usize, usize)>) {
    for l in 0..32 {
        let Some((r, cb)) = lane(l) else { continue };
        let b = &src[(r * nb + cb) * 34..][..34];
        out[l * 16..][..16].copy_from_slice(&b[2..18]);
        out[512 + l * 16..][..16].copy_from_slice(&b[18..34]);
        out[1024 + l * 2..][..2].copy_from_slice(&b[..2]);
    }
}

impl<'g> Model<'g> {
    fn q8raw(&self, name: &str, cols: usize, rows: usize) -> Res<&'g [u8]> {
        let t = self.g.tensor(name).ok_or(format!("{name} ausente"))?;
        if t.info.ty != king_gguf::GgmlType::Q8_0 || t.info.shape != [cols as u64, rows as u64] { return Err(format!("S6: {name} {:?} {:?}, esperado Q8_0 [{cols}, {rows}]", t.info.ty, t.info.shape)); }
        Ok(t.data)
    }
    /// hc_down por colunas: por SM, 33 tiles; lane pc = t * 32 + lane -> linha pc / 4, stream pc % 4 (bloco s * 64 + sm).
    fn s6_hcd(&self, name: &str, rows: usize) -> Res<DevBuf> {
        let src = self.q8raw(name, R_LEN, rows)?;
        let mut v = vec![0u8; NWK * HCD];
        for eb in 0..NWK { for t in 0..33 {
            col_tile(&mut v[eb * HCD + t * TC8..][..TC8], src, 256, |l| { let pc = t * 32 + l; (pc >> 2 < rows).then_some((pc >> 2, (pc & 3) * 64 + eb)) });
        } }
        upload(&self.s, &v).map_err(e)
    }
    /// Saida do misturador ([4096 -> 2048]) por colunas: por SM, as 64 colunas a partir do bloco `cb0(sm)`; tile 2t + k =
    /// linhas [32t, 32t + 32) do bloco k.
    fn s6_ocols(&self, name: &str, cb0: impl Fn(usize) -> usize) -> Res<DevBuf> {
        let src = self.q8raw(name, 4096, N_EMBD)?;
        let mut v = vec![0u8; NWK * 128 * TC8];
        for eb in 0..NWK { for t in 0..64 { for k in 0..2 {
            col_tile(&mut v[(eb * 128 + 2 * t + k) * TC8..][..TC8], src, 128, |l| Some((32 * t + l, cb0(eb) + k)));
        } } }
        upload(&self.s, &v).map_err(e)
    }

    pub(super) fn s6_build(&self, fw: &FastW) -> Res<S6> {
        let ev = |n: &str| std::env::var(n).is_ok_and(|v| v == "1");
        let free0 = self.free_vram()?;
        let chk = |m: &FMat, ty: GgmlType, bytes: usize, what: &str| if m.ty == ty && m.buf.bytes == bytes { Ok(()) } else { Err(format!("S6: {what} {:?} com {} bytes, esperado {ty:?} com {bytes}", m.ty, m.buf.bytes)) };
        if fw.head_hc.fused { return Err("S6: output_hc_up permutado (esperado Q8_0 por linhas)".into()); }
        chk(&fw.head_hc.up, GgmlType::Q8_0, 1024 * 2176, "output_hc_up")?;
        chk(&fw.head_out, GgmlType::Q6K, fw.head_out.rows / 4 * 6720, "output.weight")?;
        let (mut lp, mut cols) = (vec![Lp::default(); NLAY + 1], Vec::new());
        let mut eps = 1e-6f32;
        for (il, p) in lp.iter_mut().enumerate() {
            if il == NLAY {
                let d = self.s6_hcd("output_hc_down.weight", 256)?;
                p.hd[0] = d.ptr; p.hu[0] = fw.head_hc.up.buf.ptr; p.hg[0] = fw.head_hc.norm.ptr; p.mw = fw.head_out.buf.ptr;
                cols.push(d);
                continue;
            }
            let lw = &fw.layers[il];
            for (i, side) in ["attn", "ffn"].iter().enumerate() {
                if !lw.hc[i].fused { return Err(format!("S6: camada {il}: hc_up nao permutado (QR_NOFUSE?)")); }
                chk(&lw.hc[i].up, GgmlType::Q6K, 256 * 6720, "hc_up")?;
                let d = self.s6_hcd(&format!("blk.{il}.hc_{side}_down_inject.weight"), 260)?;
                p.hd[i] = d.ptr; p.hu[i] = lw.hc[i].up.buf.ptr; p.hg[i] = lw.hc[i].norm.ptr;
                cols.push(d);
            }
            let o = match &lw.mixer {
                FMixer::Gdn { qkvz, ba, w, .. } => {
                    if il % 4 == 3 { return Err(format!("S6: camada {il} e GDN, esperada atencao")); }
                    chk(qkvz, GgmlType::Q5K, 3072 * 5632, "attn_qkv_gate")?; chk(ba, GgmlType::Q8_0, 64 * 2176, "ssm_beta_alpha")?;
                    let st = self.gdn[il].as_ref().ok_or(format!("camada {il}: sem estado GDN"))?;
                    p.mw = qkvz.buf.ptr; p.mb = ba.buf.ptr; p.st = st.s.ptr; p.cst = st.conv.ptr;
                    p.cw = w.conv_w.ptr; p.dt = w.dt_bias.ptr; p.sa = w.ssm_a.ptr; p.sn = w.norm.ptr; eps = w.eps;
                    // SM eb = 4g + c: colunas h * 128 + (c & 1) * 64 da cabeca v h = g + 16 (c >> 1)
                    self.s6_ocols(&format!("blk.{il}.ssm_out.weight"), |eb| ((eb >> 2) + 16 * ((eb & 3) >> 1)) * 4 + (eb & 1) * 2)?
                }
                FMixer::Attn { qkv, qn, kn, .. } => {
                    if il % 4 != 3 { return Err(format!("S6: camada {il} e atencao, esperada GDN")); }
                    chk(qkv, GgmlType::Q8_0, QKV_ROWS * 2176, "attn q;k;v")?;
                    let kv = self.kv[il].as_ref().ok_or(format!("camada {il}: sem KV"))?;
                    if kv.k.bytes != N_KV * kv.max_ctx * kv.ty.cell_bytes() { return Err("S6: KV com tamanho inesperado".into()); }
                    p.mw = qkv.buf.ptr; p.st = kv.k.ptr; p.cst = kv.v.ptr; p.cw = qn.ptr; p.dt = kn.ptr;
                    self.s6_ocols(&format!("blk.{il}.attn_output.weight"), |eb| eb * 2)?
                }
            };
            p.mo = o.ptr;
            cols.push(o);
            chk(&lw.router, GgmlType::F32, N_ROUTER * 8192, "router")?; chk(&lw.sh_gu, GgmlType::Q8_0, 1024 * 2176, "shared gate;up")?;
            chk(&lw.exp_gu, GgmlType::IQ4XS, N_EXPERT * 256 * 4352, "experts gate;up")?; chk(&lw.exp_down, GgmlType::Q4K, N_EXPERT * 128 * 4608, "experts down")?;
            let src = self.q8raw(&format!("blk.{il}.ffn_down_shexp.weight"), 512, N_EMBD)?;
            let mut v = vec![0u8; 16 * 64 * TC8];
            for j in 0..16 { for t in 0..64 { col_tile(&mut v[(j * 64 + t) * TC8..][..TC8], src, 16, |l| Some((32 * t + l, j))); } }
            let sd = upload(&self.s, &v).map_err(e)?;
            p.rt = lw.router.buf.ptr; p.sgu = lw.sh_gu.buf.ptr; p.sdn = sd.ptr; p.egu = lw.exp_gu.buf.ptr; p.edn = lw.exp_down.buf.ptr;
            cols.push(sd);
        }
        let s = &self.s;
        let d_lp = upload(s, &lp).map_err(e)?;
        let (acc, scr, dbg) = (DevBuf::new((NLAY + 1) * LW * 4).map_err(e)?, f32buf(1024 + 16 * S6_MAX_POS + 2 * 32 * 8 * 260)?, f32buf(NLAY * R_LEN)?);
        let (ctr0, err) = (DevBuf::new(64).map_err(e)?, DevBuf::new(16).map_err(e)?);
        let tl = if ev("QR_S6_PROF") { Some(DevBuf::new(NSM * (NLAY + 1) * NST * 4).map_err(e)?) } else { None };
        for b in [&acc, &scr, &dbg, &ctr0, &err] { s.memset(b, 0).map_err(e)?; }
        let m = Module::load(king_cuda::cubin::S6).map_err(e)?;
        let kv0 = self.kv.iter().flatten().next().ok_or("S6: sem KV")?;
        let q4 = kv0.ty == KvType::Q4_0;   // s6_run*_q4: KV q4_0 (kvq4.cuh); F_ROT = 8 liga a rotacao de Hadamard
        let (f, fl) = if q4 { (m.function("s6_run_q4").map_err(e)?, m.function("s6_run_long_q4").map_err(e)?) }
                      else { (m.function("s6_run").map_err(e)?, m.function("s6_run_long").map_err(e)?) };
        for g in [&f, &fl] { g.set_max_dynamic_smem(SMEM as u32).map_err(e)?; }
        s.sync().map_err(e)?;
        let free = self.free_vram()?;
        let flags = ev("QR_S6_X8R") as i32 | (ev("QR_S6_X8C") as i32) << 1 | (ev("QR_S6_PERT") as i32) << 2 | ((q4 && kv0.rot) as i32) << 3;
        eprintln!("S6 (QR_MK=2): copias por colunas {} MiB; VRAM livre {} MiB; KV {:?}; flags {flags} (1 = linhas Q8_0 em int8, 2 = colunas, 4 = atrasos, 8 = rotacao)",
                  cols.iter().map(|b| b.bytes).sum::<usize>() >> 20, free >> 20, kv0.ty);
        if free < MIN_FREE { return Err(format!("S6: sobram {} MiB de VRAM (tinha {} antes das copias por colunas); o minimo e 1536", free >> 20, free0 >> 20)); }
        Ok(S6 { _m: m, f, fl, lp: d_lp, acc, ctr0, err, scr, dbg, tl, _cols: cols, epoch: Cell::new(0), flags, eps,
                max_ctx: self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx) as u32, nht: (fw.head_out.rows / 4) as u32,
                prof: RefCell::new((vec![0f64; 3 * NST], 0)) })
    }

    /// Um passo pelo motor S6: embedding (kernel existente), UM lancamento (40 camadas + PLE + cabeca), argmax.
    /// Com `hook`, o mesmo lancamento grava R depois de cada camada numa area de depuracao.
    pub(super) fn decode_s6(&mut self, tok: u32, mut hook: Option<Hook>) -> Res<u32> {
        let t0 = Instant::now();
        let pos = self.tokens.len();
        let cap = self.kv.iter().flatten().next().map_or(usize::MAX, |k| k.max_ctx);
        if pos >= cap { return Err(format!("posicao {pos}: o KV tem {cap} celulas (--ctx)")); }
        let fw = self.fast.as_ref().unwrap();
        if fw.pending() { return Err("QR_MK=2 com um graph pendente do caminho rapido".into()); }
        if fw.s6.get().is_none() { let k = self.s6_build(fw)?; let _ = fw.s6.set(k); }
        let k = fw.s6.get().unwrap();
        let emb = self.ple_embd(tok)?;
        self.tokens.push(tok);
        let (s, b, p) = (&self.s, &self.b, &self.ple);
        s.copy_htod(&b.tok, &[tok as i32]).map_err(e)?;
        s.copy_htod(&b.pos, &[pos as u32]).map_err(e)?;
        s.copy_htod(&p.emb, &emb).map_err(e)?;
        let (mut t, mut tp, mut v, mut r) = (fw.tbl.ptr, b.tok.ptr, fw.vocab as i32, b.r.ptr);
        // SAFETY: embed_q5k(const uchar*, const int*, int, float*); grid 8 x 256 = 2048 elementos.
        unsafe { s.launch(self.embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(t), arg!(tp), arg!(v), arg!(r)]).map_err(e)?; }
        let t1 = Instant::now();
        k.epoch.set(k.epoch.get() + 1);
        let mut c = Cfg { lp: k.lp.ptr, acc: k.acc.ptr, ctr0: k.ctr0.ptr, err: k.err.ptr, r: b.r.ptr, logits: b.logits.ptr, scr: k.scr.ptr,
                          dbg: if hook.is_some() { k.dbg.ptr } else { 0 }, tl: k.tl.as_ref().map_or(0, |p| p.ptr),
                          emb: p.emb.ptr, pk: p.key_w.ptr, pv: p.val_w.ptr, pnk: p.nk.ptr, pnq: p.nq.ptr, pnc: p.nc.ptr, pcw: p.conv_w.ptr, phist: p.hist.ptr,
                          pos: pos as u32, max_ctx: k.max_ctx, epoch: k.epoch.get(), nht: k.nht, flags: k.flags, ple_il: self.ple_il as i32, eps: k.eps, peps: p.eps };
        // SAFETY: s6_run(Cfg) recebe a struct por valor; `Cfg` e repr(C) e espelha a de s6.cu.
        unsafe { s.launch_cooperative(if pos >= S6_MAX_POS { k.fl } else { k.f }, Launch { grid: (NSM as u32, 1, 1), block: (512, 1, 1), smem: SMEM as u32 }, &mut [arg!(c)]).map_err(e)?; }
        if let Some(hk) = hook.as_mut() {
            // R depois de cada camada: da area de depuracao para b.r (a ultima copia e o R que o kernel ja deixou la)
            for il in 0..NLAY {
                s.copy_dtod_raw(b.r.ptr, k.dbg.ptr + (il * R_LEN * 4) as u64, R_LEN * 4).map_err(e)?;
                hk(il, s, &b.r)?;
            }
        }
        s.copy_dtod_raw(self.hn.ptr, b.r.ptr, R_LEN * 4).map_err(e)?; // h_nextn (R depois da camada 39)
        let (mut x, mut n, mut pv, mut pi, mut cnt, mut o, mut pp) = (b.logits.ptr, (b.logits.bytes / 4) as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, b.tok.ptr, b.pos.ptr);
        // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*).
        unsafe { s.launch(self.argmax_mb, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(pv), arg!(pi), arg!(cnt), arg!(o), arg!(pp)]).map_err(e)?; }
        let (mut id, mut er) = ([0i32], [0i32]);
        let t2 = Instant::now();
        s.copy_dtoh(&mut id, &b.tok).map_err(e)?;
        s.copy_dtoh(&mut er, &k.err).map_err(e)?;
        s.sync().map_err(e)?;
        if er[0] != 0 {
            // a grade pode ter parado no meio: contador de epoca e erro voltam a zero
            for bf in [&k.err, &k.ctr0] { s.memset(bf, 0).map_err(e)?; }
            k.epoch.set(0);
            return Err(format!("S6: kernel abortou (espera sem resposta na camada {}) na posicao {pos}", er[0] - 1));
        }
        let t3 = Instant::now();
        let from = std::env::var("QR_S6_PROF_FROM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);   // so posicoes >= from
        if let Some(tl) = k.tl.as_ref().filter(|_| pos >= from) {
            let mut st = vec![0u32; NSM * (NLAY + 1) * NST];
            s.copy_dtoh(&mut st, tl).map_err(e)?;
            s.sync().map_err(e)?;
            let mut a = k.prof.borrow_mut();
            for sm in 0..NWK {
                let at = |l: usize, i: usize| st[(sm * (NLAY + 1) + l) * NST + i];
                let mut prev = at(0, 0);
                for l in 0..=NLAY {
                    let ty = if l == NLAY { 2 } else { usize::from(l % 4 == 3) };
                    for &i in if l == NLAY { &SEQ[..8] } else { &SEQ[..] } {
                        let v = at(l, i);
                        a.0[ty * NST + i] += v.wrapping_sub(prev) as i32 as f64 / NWK as f64;
                        prev = v;
                    }
                }
            }
            a.1 += 1;
        }
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
        self.timing.set(tm);
        Ok(id[0] as u32)
    }
}

/// Ordem dos carimbos de uma camada (s6.cu: ST) e o trecho que termina em cada um.
const SEQ: [usize; 24] = [0, 1, 2, 23, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22];
const NAMES: [&str; 24] = [
    "espera do MoE anterior (E6)", "combine + hc_down por colunas", "espera E1", "hc_up por linhas + a", "espera E2", "difusao de x + imagens",
    "misturador: linhas q/k (GDN) | q + k/v novos (atencao) | cabeca: output.weight", "misturador: linhas v/z (GDN) | gate (atencao)", "espera do grupo (q/k)",
    "GDN: conv + regra delta no estado | atencao: scores", "GDN: ssm_out por colunas | atencao: softmax + V", "GDN: espera rms + red | atencao: attn_output por colunas",
    "espera E4", "combine + hc_down por colunas (ffn)", "espera E1 (ffn)", "li/lo + hc_up por linhas + a (ffn)", "espera E2 (ffn)", "difusao de x + imagens (ffn)",
    "router por linhas", "shared expert: linhas gate/up", "espera E5 + top-k", "experts: linhas gate/up + h", "experts: down por colunas no lugar",
    "li/lo/inject (attn)",
];

impl Drop for S6 {
    fn drop(&mut self) {
        let a = self.prof.borrow();
        if self.tl.is_none() || a.1 == 0 { return; }
        let n = a.1 as f64;
        let tot: f64 = a.0.iter().sum::<f64>() / n / 1e3;
        eprintln!("perfil S6 ({} tokens, media dos 64 SMs trabalhadores): {tot:.0} us por token dentro do lancamento; us por token e % por trecho", a.1);
        eprintln!("  {:>9} {:>9} {:>8} {:>6}  trecho", "30 GDN", "10 atenc.", "cabeca", "%");
        for &i in &SEQ {
            let v: Vec<f64> = (0..3).map(|t| a.0[t * NST + i] / n / 1e3).collect();
            eprintln!("  {:9.1} {:9.1} {:8.1} {:6.2}  {}", v[0], v[1], v[2], v.iter().sum::<f64>() / tot * 100.0, NAMES[i]);
        }
        let v: Vec<f64> = (0..3).map(|t| a.0[t * NST..(t + 1) * NST].iter().sum::<f64>() / n / 1e3).collect();
        eprintln!("  {:9.1} {:9.1} {:8.1} 100.00  total", v[0], v[1], v[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// `col_tile` poe o bloco (linha, bloco de colunas) certo em cada lane: 16 B, 16 B e a escala, e deixa a lane vazia zerada.
    #[test]
    fn col_tile_layout() {
        let (rows, nb) = (40usize, 3usize);
        let src: Vec<u8> = (0..rows * nb * 34).map(|i| (i * 7 + i / 34) as u8).collect();
        let mut t = vec![0xffu8; TC8];
        t.fill(0);
        col_tile(&mut t, &src, nb, |l| (l != 5).then_some((l + 8, l % 3)));
        for l in 0..32 {
            let b = &src[((l + 8) * nb + l % 3) * 34..][..34];
            if l == 5 { assert!(t[l * 16..][..16].iter().chain(&t[512 + l * 16..][..16]).chain(&t[1024 + l * 2..][..2]).all(|&x| x == 0)); continue; }
            assert_eq!(&t[l * 16..][..16], &b[2..18]);
            assert_eq!(&t[512 + l * 16..][..16], &b[18..34]);
            assert_eq!(&t[1024 + l * 2..][..2], &b[..2]);
        }
    }
}
