//! Cabeca com triagem no King Engine (`kernels/head4.cuh`). `QR_HEAD=screen` (padrao) ou `full` (a cabeca Q6_K inteira
//! em todo passo, como antes).
//!
//! Na carga do S6 o `output.weight` (Q6_K re-arrumado, 417 MB) ganha dois planos derivados dele mesmo: os 4 bits altos de
//! cada codigo com as escalas do bloco (290 MB) e o 5o bit (62 MB). Por passo o kernel tria todas as linhas, prova quais
//! nao podem estar no top-k' (cota rigorosa do erro de cada linha) e reavalia so as outras no Q6_K, com os mesmos bits da
//! cabeca cheia. O resto do vetor de logits fica -inf, e o argmax / sampler da GPU rodam sobre ele sem mudar nada:
//!  - greedy (k' = 1): o argmax esta entre as reavaliadas, com o mesmo empate (menor indice): o mesmo id.
//!  - sampling com top-k (k' = top_k + 1, so com penalidade 1): as top_k + 1 maiores estao entre as reavaliadas, entao o
//!    corte do top-k acontece nos dois (nc > top_k), as top_k chaves ordenadas e as somas sao as mesmas: o mesmo id com a
//!    mesma semente. Sem top-k (so top-p / min-p) o softmax precisa do vocabulario inteiro: cabeca cheia.
//! Quem quer os logits de verdade depois de um passo com triagem (`Model::logits`, `logits_into`, `sample_logits`) chama
//! `head_fresh`, que roda a cabeca cheia (`s6_head`) sobre a entrada que ficou no acumulador.
use super::*;
use crate::sampler::GpuSample;

/// Bytes por tile de 4 linhas (head4.cuh): plano de 4 bits + sc + d; plano do 5o bit.
const TS4: usize = 9 * 512 + 64;
const TB1: usize = 1024;
/// head4.cuh: HS_CAP (linhas reavaliadas por passo; acima disso, ou lista vazia, a cabeca cheia) e HS_G (maximos por warp)
const HS_CAP: usize = 65536;
const HS_G: usize = 8192;
const F_SCR: i32 = 32;
const F_SCR5: i32 = 64;
/// Maior top_k do sampling que passa pela triagem (o k'-esimo sai dos maximos dos nsm x 16 warps).
const HS_KMAX: usize = 256;
/// head4.cuh: smem dinamica do s6_hscr = x64 (8 x 260 f32) + S, Bd e lista local (nr f32 / i32 cada) + xs, xl, hist (516 x 4 B)
fn hs_smem(nr: usize) -> usize { 8 * 260 * 4 + 4 * (3 * nr + 516) }
/// head4.cuh: smem do s6_hscr_v{nc} = x das nc colunas (nc x 2080 f32) + xs, xl (nc x 256) + hist, shv, nl, Ls (268) + lista local (nr)
fn hsv_smem(nc: usize, nr: usize) -> usize { 4 * (nc * 2080 + nc * 256 + 268 + nr) }
/// head4.cuh: scratch hv da cabeca de NC colunas: G1, G2 (8 x HS_GV f32), listas (8 x HS_CAP i32), S e B (8 x linhas float2)
const HS_GV: usize = 2048;
fn hv_len(nht: usize) -> usize { 16 * HS_GV + NCMAX * HS_CAP + NCMAX * 4 * nht * 2 }

pub(super) struct HeadScr {
    _m4: DevBuf, _m1: DevBuf, _scr: DevBuf,
    /// s6_hscr (greedy: passo A de 4 bits + refino), s6_hscr5 (sampling: passo A de 5 bits), s6_head (a cabeca cheia)
    fs: Function, fs5: Function, fh: Function, smem: u32,
    /// verificacao: s6_hscr_v{nc} (as nc colunas num lancamento, QR_VHEAD != 0; greedy) e s6_hscr5_v{nc} (sampling com
    /// top-k: passo A de 5 bits, k' = top_k + 1), smem de cada um e o scratch hv
    fv: [Option<(Function, u32)>; NCMAX + 1], fv5: [Option<Function>; NCMAX + 1], hv: Option<DevBuf>,
    /// passos com triagem, soma e maximo das linhas reavaliadas, passos que cairam na cabeca cheia
    stats: Cell<[u64; 4]>,
}

/// Planos e scratch, se a triagem vale nesta GPU (`QR_HEAD` != full e as linhas de um SM cabem na smem do s6_hscr);
/// os ponteiros vao para os campos livres do LP da cabeca (mb, st, cst).
pub(super) fn alloc(nht: usize, ly: Layout, p: &mut Lp) -> Res<Option<[DevBuf; 3]>> {
    if std::env::var("QR_HEAD").is_ok_and(|v| v == "full") { return Ok(None); }
    let nr = 4 * nht.div_ceil(ly.nsm);
    if hs_smem(nr) > SMEM {
        eprintln!("cabeca com triagem: {nr} linhas por SM nao cabem na smem; cabeca cheia");
        return Ok(None);
    }
    let b = [DevBuf::new(nht * TS4).map_err(e)?, DevBuf::new(nht * TB1).map_err(e)?, DevBuf::new((2 * HS_G + HS_CAP) * 4).map_err(e)?];
    (p.mb, p.st, p.cst) = (b[0].ptr, b[1].ptr, b[2].ptr);
    Ok(Some(b))
}

/// Monta os planos a partir do Q6_K que ja esta no dispositivo (`q6` = o ponteiro do LP; pode ser memoria do host mapeada).
pub(super) fn build(s: &Stream, m: &Module, q6: u64, nht: usize, ly: Layout, b: [DevBuf; 3]) -> Res<HeadScr> {
    let f = m.function("hs_build").map_err(e)?;
    let (mut q, mut m4, mut m1, mut n) = (q6, b[0].ptr, b[1].ptr, nht as i32);
    // SAFETY: hs_build(const u8*, u8*, u8*, int); uma thread por unidade (nht x 32).
    unsafe { s.launch(f, Launch { grid: ((nht * 32).div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(q), arg!(m4), arg!(m1), arg!(n)]).map_err(e)?; }
    let [m4, m1, scr] = b;
    let smem = hs_smem(4 * nht.div_ceil(ly.nsm)) as u32;
    let (fs, fs5) = (m.function("s6_hscr").map_err(e)?, m.function("s6_hscr5").map_err(e)?);
    for f in [&fs, &fs5] { f.set_max_dynamic_smem(smem).map_err(e)?; }
    Ok(HeadScr { _m4: m4, _m1: m1, _scr: scr, fs, fs5, fh: m.function("s6_head").map_err(e)?, smem, fv: Default::default(), fv5: Default::default(), hv: None, stats: Cell::new([0; 4]) })
}

impl HeadScr {
    /// Os planos de 4 e 5 bits da triagem (a mesma disposicao do `hs_build` da V0e).
    pub(in crate::forward::fast) fn planes(&self) -> (u64, u64) { (self._m4.ptr, self._m1.ptr) }
    /// k' deste passo (0 = cabeca cheia): 1 no argmax; top_k + 1 no sampling com top-k e sem penalidade.
    pub(super) fn kprime(gs: Option<&GpuSample>) -> usize {
        match gs {
            None => 1,
            Some(g) if g.penalty != 1.0 && !g.pen_ids.is_empty() => 0,
            Some(g) if g.temperature <= 0.0 => 1,
            Some(g) if (1..=HS_KMAX).contains(&g.top_k) => g.top_k + 1,
            _ => 0,
        }
    }
    /// Flags do lancamento: F_SCR tira a cabeca do s6_run; k' > 1 le os dois planos no passo A (sem refino).
    pub(super) fn flags(kp: usize) -> i32 { if kp == 0 { 0 } else { F_SCR | if kp > 1 { F_SCR5 } else { 0 } | (kp as i32) << 16 } }
    /// A cabeca com triagem, enfileirada logo depois do s6_run com a mesma `Cfg` (flags de `flags(kp)`, kp > 0).
    pub(super) fn launch(&self, s: &Stream, ly: Layout, kp: usize, c: &mut Cfg) -> Res<()> {
        // SAFETY: s6_hscr*(Cfg), a struct por valor; grade nsm x NT cooperativa (tres barreiras de grade), smem de hs_smem.
        unsafe { s.launch_cooperative(if kp > 1 { self.fs5 } else { self.fs }, Launch { grid: (ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: self.smem }, &mut [arg!(*c)]).map_err(e) }
    }
    /// Liga a cabeca de NC colunas (`launch_v`): funcoes e o scratch hv (~18 MiB).
    pub(super) fn ver(&mut self, m: &Module, nht: usize, ly: Layout) -> Res<()> {
        if std::env::var("QR_VHEAD").is_ok_and(|v| v == "0") { return Ok(()); }
        let nr = 4 * nht.div_ceil(ly.nsm);
        for n in NCS {
            let sm = hsv_smem(n, nr);
            if sm > ver_smem(NCMAX) as usize { return Ok(()); }
            let (f, f5) = (m.function(&format!("s6_hscr_v{n}")).map_err(e)?, m.function(&format!("s6_hscr5_v{n}")).map_err(e)?);
            for f in [&f, &f5] { f.set_max_dynamic_smem(sm as u32).map_err(e)?; }
            self.fv[n] = Some((f, sm as u32));
            self.fv5[n] = Some(f5);
        }
        self.hv = Some(DevBuf::new(hv_len(nht) * 4).map_err(e)?);
        Ok(())
    }
    /// A cabeca das `n` colunas da verificacao num lancamento, com o k' do passo T = 1 (`kprime`: 1 no greedy, top_k + 1 no
    /// sampling; > 0) e as flags de `flags(kp)` em `c` (false: sem s6_hscr{,5}_v{n}; o chamador lanca uma por coluna).
    /// `c` = a Cfg do s6_run{n} (acumuladores e logits da coluna 0); `vocab` = passo dos logits entre colunas.
    pub(super) fn launch_v(&self, s: &Stream, ly: Layout, n: usize, vocab: usize, kp: usize, c: &Cfg) -> Res<bool> {
        let (Some((f, sm)), Some(hv)) = (self.fv.get(n).and_then(|f| f.as_ref()), self.hv.as_ref()) else { return Ok(false) };
        let f = if kp > 1 { match self.fv5.get(n).and_then(|f| f.as_ref()) { Some(f5) => f5, None => return Ok(false) } } else { f };
        let mut c = Cfg { scr: hv.ptr, zs: vocab as i32, ..*c };
        // SAFETY: s6_hscr_v{n}(Cfg), a struct por valor; grade nsm x NT cooperativa (tres barreiras), smem de hsv_smem.
        unsafe { s.launch_cooperative(*f, Launch { grid: (ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: *sm }, &mut [arg!(c)]).map_err(e)?; }
        Ok(true)
    }
    /// A cabeca cheia (s6_head) sobre o acumulador `c.acc`, logits em `c.logits` (a coluna da verificacao com k' = 0).
    pub(super) fn launch_full(&self, s: &Stream, ly: Layout, c: &Cfg) -> Res<()> {
        let mut c = Cfg { ..*c };
        // SAFETY: s6_head(Cfg), a struct por valor; grade nsm x NT como a cabeca do s6_run.
        unsafe { s.launch(self.fh, Launch { grid: (ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e) }
    }
    /// Depois do passo: `nc` linhas reavaliadas, `full` = caiu na cabeca cheia (err[1], err[2] do kernel).
    pub(super) fn note(&self, nc: i32, full: i32) {
        let mut a = self.stats.get();
        a[0] += 1; a[1] += nc.max(0) as u64; a[2] = a[2].max(nc.max(0) as u64); a[3] += (full != 0) as u64;
        self.stats.set(a);
    }
    /// (passos com triagem, soma e maximo das linhas reavaliadas, passos com a cabeca cheia)
    pub(super) fn stats(&self) -> [u64; 4] { self.stats.get() }
}

impl Drop for HeadScr {
    fn drop(&mut self) {
        let [n, sum, max, full] = self.stats.get();
        if n > 0 { eprintln!("cabeca com triagem: {n} passos, {:.1} linhas Q6_K reavaliadas por passo (max {max}), {full} com a cabeca cheia", sum as f64 / n as f64); }
    }
}

impl Model<'_> {
    /// output.weight re-arrumado: em VRAM (padrao) ou, com `QR_HEAD_Q6=host`, em memoria do host fixada e mapeada (-398 MiB
    /// de VRAM). So vale com o King Engine e a triagem: o passo le do Q6_K so as linhas reavaliadas; a cabeca cheia (fora da
    /// triagem, `head_fresh`, o prefill, o graph) le os 417 MB pelo PCIe.
    pub(in crate::forward::fast) fn head_q6(&self, mk: u8) -> Res<(std::mem::ManuallyDrop<FMat>, Option<PinnedBuf>)> {
        let vram = || Ok((std::mem::ManuallyDrop::new(self.fmat(&["output.weight"])?), None));
        if !std::env::var("QR_HEAD_Q6").is_ok_and(|v| v == "host") { return vram(); }
        if mk != 2 || std::env::var("QR_HEAD").is_ok_and(|v| v == "full") {
            eprintln!("QR_HEAD_Q6=host so com o King Engine e a triagem (QR_HEAD=screen); output.weight fica em VRAM");
            return vram();
        }
        let t = self.g.tensor("output.weight").ok_or("output.weight ausente")?;
        let ty = ty_from_gguf(t.info.ty).ok_or("output.weight: tipo sem GEMV")?;
        let (cols, rows) = (t.info.shape[0] as usize, t.info.shape[1] as usize);
        let packed = ff::repack(ty, t.data, rows, cols).map_err(|m| format!("output.weight: {m}"))?;
        let mut h = PinnedBuf::new(packed.len()).map_err(e)?;
        h.as_mut_slice().copy_from_slice(&packed);
        eprintln!("output.weight Q6_K no host ({} MiB fixados, lidos pelo PCIe)", h.bytes >> 20);
        Ok((std::mem::ManuallyDrop::new(FMat { buf: DevBuf { ptr: h.dev_ptr, bytes: h.bytes }, ty, rows, cols }), Some(h)))
    }

    /// Os logits do ultimo passo inteiros: se ele foi com triagem (so as linhas reavaliadas tem valor), roda a cabeca cheia
    /// agora, sobre a entrada que ficou no acumulador (o mesmo resultado bit a bit do passo sem triagem).
    pub(crate) fn head_fresh(&self) -> Res<()> {
        if !self.head_stale.get() { return Ok(()); }
        let fw = self.fast.as_ref().ok_or("cabeca: sem caminho rapido")?;
        let k = fw.s6.get().ok_or("cabeca: sem King Engine")?;
        let h = k.hs.as_ref().ok_or("cabeca: sem triagem")?;
        let mut c = Cfg { lp: k.lp.ptr, acc: k.acc.ptr + (k.hcol.get() * CW * 4) as u64, ctr0: 0, err: k.err.ptr, r: 0, logits: self.b.logits.ptr, scr: 0, dbg: 0, tl: 0,
                          emb: 0, pk: 0, pv: 0, pnk: 0, pnq: 0, pnc: 0, pcw: 0, phist: 0,
                          pos: 0, max_ctx: 0, epoch: 0, nht: k.nht, flags: 0, ple_il: 0, eps: 0.0, peps: 0.0, nsm: k.ly.nsm as i32,
                          pseq: 0, prow: 0, pflag: 0, sx: 0, zs: 0, pend: 0 };
        // SAFETY: s6_head(Cfg), a struct por valor; grade nsm x NT como a cabeca do s6_run.
        unsafe { self.s.launch(h.fh, Launch { grid: (k.ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e)?; }
        self.head_stale.set(false);
        Ok(())
    }

    /// Estatistica da triagem desde a carga (`HeadScr::stats`); None sem triagem.
    pub fn head_stats(&self) -> Option<[u64; 4]> { self.fast.as_ref()?.s6.get()?.hs.as_ref().map(|h| h.stats()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::Mode;

    /// Um modelo residente por vez: dois testes carregando em paralelo (as threads do `cargo test`) esgotam a VRAM.
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Com o modelo (`KING_MODEL`): a cada passo, os logits que a triagem deixa finitos sao os mesmos bits da cabeca cheia
    /// (`head_fresh`), o id do greedy e o argmax da cabeca cheia (empate: menor indice) e, no sampling com top-k, as top_k + 1
    /// maiores estao todas entre as reavaliadas e o sorteio sobre a cabeca cheia (mesmo uniforme) da o mesmo id.
    #[test]
    fn screen_matches_full_head() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = crate::test_model() else { return };
        if std::env::var("QR_HEAD").is_ok_and(|v| v == "full") { eprintln!("SKIP: QR_HEAD=full"); return; }
        let g = king_gguf::Gguf::open(&path).unwrap();
        let mut m = Model::new(&g, Mode::Resident, 4096).unwrap();
        // o prompt do `king --bench` (17 tokens)
        let w = [7734u32, 264, 2716, 3255, 883, 264, 324, 55965, 51624, 852, 13325, 264, 1876, 303, 264, 16002, 13];
        let (mut next, _) = m.prefill(&w, None, &mut |_, _| Ok(())).unwrap();
        let n = m.b.logits.bytes / 4;
        let order = |l: &[f32]| { let mut ix: Vec<usize> = (0..l.len()).collect(); ix.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b))); ix };
        let (mut nfin, mut steps) = (0usize, 0usize);
        for step in 0..96u64 {
            let samp = step % 2 == 1;
            let gs = GpuSample { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, penalty: 1.0, pen_ids: &[], u: (step as f64 * 0.618).fract() };
            let id = if samp { m.decode_sample(next, &gs).unwrap().expect("candidatos demais") } else { m.decode(next).unwrap() };
            assert!(m.head_stale.get(), "passo {step}: sem triagem");
            let scr = crate::download(&m.s, &m.b.logits, n).unwrap();
            let full = m.logits().unwrap();
            let fin: Vec<usize> = (0..n).filter(|&i| scr[i].is_finite()).collect();
            for &i in &fin { assert_eq!(scr[i].to_bits(), full[i].to_bits(), "passo {step}: linha {i}"); }
            let ix = order(&full);
            let kp = if samp { 41 } else { 1 };
            for &i in &ix[..kp] { assert!(scr[i].is_finite(), "passo {step}: linha {i} do top-{kp} fora da triagem"); }
            if samp { assert_eq!(m.sample_logits(&gs).unwrap(), Some(id), "passo {step}: sorteio sobre a cabeca cheia"); }
            else { assert_eq!(id as usize, ix[0], "passo {step}: argmax"); }
            nfin += fin.len(); steps += 1;
            next = id;
        }
        let [ns, sum, max, full] = m.head_stats().unwrap();
        eprintln!("{steps} passos: {:.1} linhas finitas por passo; triagem {ns} passos, {:.1} reavaliadas (max {max}), {full} com a cabeca cheia",
                  nfin as f64 / steps as f64, sum as f64 / ns as f64);
        assert_eq!(full, 0);
    }

    /// Com o modelo (`KING_MODEL`, KV f16): a verificacao amostrada (`verify` com um `GpuSample` por coluna) da, coluna a
    /// coluna, o mesmo id que o passo T = 1 amostrado (`decode_sample`) com o mesmo uniforme e a mesma penalidade, em blocos
    /// de 2 a 8 colunas com os proprios tokens do T = 1 como rascunho. T 1,5 sem top-p / min-p espalha a massa pelos 40 do
    /// top-k: com a triagem greedy nas colunas (QR_VSAMP_K1=1, o comportamento antigo) o sorteio diverge ja nos primeiros.
    /// Com penalidade, a cabeca cheia em cada coluna (k' = 0). Bit a bit so nas larguras que ficam no S6; as que o QR_VPATH
    /// (padrao 1) manda para o caminho novo, com uma taxa de divergencia (QR_VPATH=0: todas no S6, todas bit a bit).
    #[test]
    fn verify_sampled_matches_t1() {
        let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let Some(path) = crate::test_model() else { return };
        if std::env::var("QR_HEAD").is_ok_and(|v| v == "full") { eprintln!("SKIP: QR_HEAD=full"); return; }
        if std::env::var("QR_KV").is_ok_and(|v| v != "f16") { eprintln!("SKIP: a verificacao curta so com KV f16"); return; }
        let g = king_gguf::Gguf::open(&path).unwrap();
        let mut m = Model::new(&g, Mode::Resident, 4096).unwrap();
        if let Err(e) = m.verify_supported() { eprintln!("SKIP: {e}"); return; }
        let w = [7734u32, 264, 2716, 3255, 883, 264, 324, 55965, 51624, 852, 13325, 264, 1876, 303, 264, 16002, 13];
        let pids = |h: &[u32], pen: f32| -> Vec<u32> {
            if pen == 1.0 { return vec![]; }
            let mut s = h[h.len().saturating_sub(64)..].to_vec(); s.sort_unstable(); s.dedup(); s
        };
        const N: usize = 64;
        for (t, tk, tp, mp, pen) in [(0.8f32, 40usize, 0.95f32, 0.05f32, 1.0f32), (1.5, 40, 1.0, 0.0, 1.0), (1.5, 20, 1.0, 0.0, 1.3)] {
            let gs = |ids: &[u32], u: f64| -> (Vec<u32>, f64) { (ids.to_vec(), u) };
            fn mk_(x: &(Vec<u32>, f64), p: (f32, usize, f32, f32, f32)) -> GpuSample<'_> {
                GpuSample { temperature: p.0, top_k: p.1, top_p: p.2, min_p: p.3, penalty: p.4, pen_ids: &x.0, u: x.1 }
            }
            let pp = (t, tk, tp, mp, pen);
            let us: Vec<f64> = { let mut r = crate::sampler::Rng::new(7 + tk as u64); (0..=N).map(|_| r.f64()).collect() };
            // T = 1: base[0] dos logits do prompt, base[i + 1] do passo que consome base[i] (uniforme us[i + 1])
            m.reset().unwrap();
            m.prefill(&w, None, &mut |_, _| Ok(())).unwrap();
            let mut hist = w.to_vec();
            let mut base = vec![m.sample_logits(&mk_(&gs(&pids(&hist, pen), us[0]), pp)).unwrap().unwrap()];
            for i in 0..N {
                hist.push(base[i]);
                base.push(m.decode_sample(base[i], &mk_(&gs(&pids(&hist, pen), us[i + 1]), pp)).unwrap().unwrap());
            }
            // verificacao: o bloco base[i .. i + n], coluna j com o uniforme us[i + j + 1] e a penalidade sobre w + base[..= i + j].
            // Duas passadas: as larguras que ficam no S6, coluna a coluna; as que o QR_VPATH manda para o caminho novo (verify.rs,
            // nao bit a bit: no top-20 os logits ficam a ~0,7 dos do T = 1 na mediana, ate ~5, e o estado que ele grava ja nao e
            // o do T = 1) so com uma taxa de divergencia, retomando o bloco depois da primeira divergente. Medido: 2-3 % das
            // colunas em T 0,8, ~7 % em T 1,5 e 21-26 % em T 1,5 com penalidade 1,3 (a distribuicao achatada; o S6 da 63/63 nela).
            let ws: Vec<usize> = [4usize, 2, 8, 3, 6].into_iter().filter(|&n| !m.vpath(m.verify_exact(), n)).collect();
            let wv: Vec<usize> = [4usize, 2, 8, 3, 6].into_iter().filter(|&n| m.vpath(m.verify_exact(), n)).collect();
            for (vp, ws) in [(false, ws), (true, wv)] {
                if ws.is_empty() { continue; }
                m.reset().unwrap();
                m.prefill(&w, None, &mut |_, _| Ok(())).unwrap();
                let mut hist = w.to_vec();
                assert_eq!(m.sample_logits(&mk_(&gs(&pids(&hist, pen), us[0]), pp)).unwrap(), Some(base[0]));
                let (mut i, mut k, mut cols, mut miss) = (0usize, 0usize, 0usize, 0usize);
                while i < N {
                    let n = ws[k % ws.len()].min(N - i);
                    k += 1;
                    if n < 2 { break; }
                    if !vp { assert!(!m.vpath(m.verify_exact(), n), "{n} colunas: a politica do QR_VPATH mudou com o contexto"); }
                    hist.truncate(w.len() + i);
                    let g: Vec<(Vec<u32>, f64)> = (0..n).map(|j| { hist.push(base[i + j]); gs(&pids(&hist, pen), us[i + j + 1]) }).collect();
                    let g: Vec<GpuSample> = g.iter().map(|x| mk_(x, pp)).collect();
                    let (ids, a) = m.verify(&base[i..i + n], Some(&g)).unwrap();
                    let mut first = None;
                    for j in 0..n {
                        if vp { if ids[j] != base[i + j + 1] as i32 { miss += 1; first = first.or(Some(j)); } continue; }
                        assert_eq!(ids[j], base[i + j + 1] as i32, "T {t} top_k {tk} pen {pen}: coluna {j} do bloco em {i} (token {})", i + j + 1);
                    }
                    assert_eq!(a, first.unwrap_or(n - 1), "T {t}: aceitacao");
                    m.spec_commit(a).unwrap();
                    cols += n; i += a + 1;
                }
                if vp {
                    eprintln!("T {t} top_k {tk} top_p {tp} min_p {mp} penalidade {pen}: caminho novo ({ws:?} colunas) {miss} de {cols} diferentes do T = 1");
                    assert!(miss * 5 <= cols * if pen != 1.0 { 2 } else { 1 }, "T {t} top_k {tk} pen {pen}: caminho novo com {miss} de {cols} colunas diferentes do T = 1");
                } else {
                    eprintln!("T {t} top_k {tk} top_p {tp} min_p {mp} penalidade {pen}: S6 ({ws:?} colunas) {cols} colunas iguais ao T = 1");
                }
            }
        }
    }
}
