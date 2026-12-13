//! King Engine (padrao; `QR_MK=0` volta ao graph): o token do modelo real pelo motor S6 (`kernels/s6.cu`: intermediario local, um lancamento
//! cooperativo de `nsm` blocos por token, um por SM (`Layout`); linhas -> conta pequena -> colunas no mesmo SM, reducoes por `red` em ponto fixo).
//! Pesos por LINHAS: os mesmos buffers repacked do caminho com graph (`FastW`), lidos por ponteiro, inclusive o down dos
//! experts (Q4_K), que o kernel le por colunas NO LUGAR. Pesos por COLUNAS: so os tensores Q8_0 (hc_down, ssm_out,
//! attn_output, down do shared expert) ganham uma copia empacotada por colunas, feita aqui a partir do GGUF (~560 MiB).
//! Estado GDN, KV, historico da PLE e `tokens` sao os do modelo: os caminhos podem ser trocados entre tokens.
//! A atencao vai ate o `--ctx` do modelo; acima de `S6_MAX_POS` vai por flash-decoding por cabeca kv (s6.cu: `attn_gqa_part`)
//! sobre as celulas que o indexer QSA escolhe (top 512 pools de 4 + cauda; abaixo de 2048 isso e a atencao densa). O
//! indexer so existe aqui (o graph segue denso); `QR_QSA=0` desliga (densa em qualquer contexto).
//! Env: QR_S6_X8R=0 desliga o x em int8 nas linhas Q8_0 (ligado por padrao), QR_S6_X8C=1 (x em int8 nas colunas Q8_0), QR_S6_PERT=1 (atrasos aleatorios antes de cada
//! arrive: teste de determinismo), QR_S6_PROF=1 (tempo por fase, impresso no fim;
//! QR_S6_PROF_FROM=N: so as posicoes >= N), QR_S6_NSM=n (usa so n SMs, NSM_MIN <= n <= os do dispositivo: teste do layout
//! de placas menores; abaixo de NSM_MIN o decode vai pelo graph).
use super::*;
use king_cuda::{Module, PinnedBuf};

mod head;
use head::HeadScr;

/// Donos (s6.cu: NWK). Fixo: a fatia de cada dono vem do modelo (residuo 2048 = 64 x 32, 16 cabecas x 4, 8 experts x 8).
const NWK: usize = 64;
/// Menor numero de SMs do layout (s6.cu: NSM_MIN): um aux para o shared expert e o router adiantado (ceil(257 / nsm)
/// linhas de 8 KiB) dentro da regiao do hc_down na smem.
pub(super) const NSM_MIN: usize = 65;
/// Blocos de 32 dims do shared expert (s6.cu: NSH).
const NSH: usize = 16;
const N_RT: usize = 257;
const NLAY: usize = N_LAYER;
const TC8: usize = 1088;
const HCD: usize = 33 * TC8;
pub(super) const LW: usize = 21728;
/// s6.cu: OA (o `a` da mistura em cada camada; na 40 e a entrada da cabeca, que sobrevive ate o proximo token)
pub(super) const OA: usize = 13120;
const NST: usize = 24;
const SMEM: usize = 95232;
const NT: usize = 512;
/// Posicoes do softmax em registradores (s6.cu: MAXP); acima disso o kernel usa `attn_gqa_part` / `attn_gqa_comb`.
pub(in crate::forward) const S6_MAX_POS: usize = 2048;
/// s6.cu: SCR_IX (saida das 640 linhas do indexer; depois as chaves dos pools)
const SCR_IX: usize = 1024 + 16 * S6_MAX_POS + 2 * 32 * 8 * 260;
const IXR: usize = 640;
/// s6.cu: SCR_HG (histograma das chaves, 2048 u32 por camada de atencao); as chaves vem depois (SCR_SC)
const IXH: usize = NLAY / 4 * 2048;
/// Verificacao de NC colunas (docs/mtp-plan.md, fase 1): os NC com `s6_run{NC}` em s6.cu e o maior deles.
pub(in crate::forward) const NCS: [usize; 5] = [2, 3, 4, 6, 8];
pub(in crate::forward) const NCMAX: usize = 8;
/// Acumuladores de uma coluna (s6.cu: CW, regiao com contadores)
pub(super) const CW: usize = (NLAY + 1) * LW;
/// smem dinamica do `s6_run{nc}`: SMEM + o R e as escalas das colunas j >= 1 (136 f32 cada)
fn ver_smem(nc: usize) -> u32 { (SMEM + (nc - 1) * 544) as u32 }

/// Buffers da verificacao: R das NC colunas (embedding), linhas da PLE, scratch das colunas j >= 1 (`Cfg::sx`), logits e
/// argmax por coluna.
struct VerBufs { rn: DevBuf, embn: DevBuf, sx: DevBuf, lg: DevBuf, tk: DevBuf, rows: DevBuf, pv: DevBuf, pi: DevBuf, cnt: DevBuf, out: DevBuf,
                /// Pendentes do s6_runN para o s6_commit (s6.cu: PD_LEN), os tokens das colunas e o resultado do s6_accept
                pend: DevBuf, dtk: DevBuf, na: DevBuf, vocab: usize,
                /// anel do QSA das 10 camadas de atencao antes do bloco (s6_ring)
                rsv: DevBuf }
/// s6.cu: PD_LEN (floats dos pendentes da verificacao)
const PD_LEN: usize = NLAY * NCMAX * (8192 + 64) + NCMAX * 8192;
impl VerBufs {
    /// `scr_len`: floats do scr do S6; no caminho longo cada coluna j >= 1 tem um scr inteiro em sx + (j - 1) scr_len
    fn new(s: &Stream, vocab: usize, scr_len: usize) -> Res<Self> {
        let n = NCMAX;
        let v = Self { rn: f32buf(n * R_LEN)?, embn: f32buf(n * N_EMBD)?, sx: f32buf((n - 1) * (1024 + 16 * S6_MAX_POS).max(scr_len))?, lg: f32buf(n * vocab)?,
                       tk: DevBuf::new(n * 4).map_err(e)?, rows: DevBuf::new(n * EROW).map_err(e)?, pv: f32buf(n * ARGMAX_G as usize)?,
                       pi: DevBuf::new(n * ARGMAX_G as usize * 4).map_err(e)?, cnt: DevBuf::new(n * 4).map_err(e)?, out: DevBuf::new(n * 4).map_err(e)?,
                       pend: f32buf(PD_LEN)?, dtk: DevBuf::new(n * 4).map_err(e)?, na: DevBuf::new(8).map_err(e)?, vocab,
                       rsv: f32buf(NLAY / 4 * 512)? };
        s.memset(&v.cnt, 0).map_err(e)?;   // argmax_mb_t: o contador volta a zero sozinho
        Ok(v)
    }
    pub(super) fn bytes(&self) -> usize { [&self.rn, &self.embn, &self.sx, &self.lg, &self.tk, &self.rows, &self.pv, &self.pi, &self.cnt, &self.out, &self.pend, &self.dtk, &self.na, &self.rsv].iter().map(|b| b.bytes).sum() }
}



/// Espelha `struct LP` de s6.cu.
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Lp { hd: [u64; 2], hu: [u64; 2], hg: [u64; 2], mw: u64, mb: u64, mo: u64, st: u64, cst: u64, cw: u64, dt: u64, sa: u64, sn: u64,
            rt: u64, sgu: u64, sdn: u64, egu: u64, edn: u64, pad: [u64; 4] }
/// Espelha `struct Cfg` de s6.cu (192 B dos dois lados).
#[repr(C)]
struct Cfg { lp: u64, acc: u64, ctr0: u64, err: u64, r: u64, logits: u64, scr: u64, dbg: u64, tl: u64,
             emb: u64, pk: u64, pv: u64, pnk: u64, pnq: u64, pnc: u64, pcw: u64, phist: u64,
             pos: u32, max_ctx: u32, epoch: u32, nht: u32, flags: i32, ple_il: i32, eps: f32, peps: f32, nsm: i32,
             pseq: u32, prow: u64, pflag: u64,
             /// Verificacao de NC colunas (`s6_runN`): scratch das colunas j >= 1 (k/v novos e scores); zs sem uso
             sx: u64, zs: i32,
             /// Pendentes da verificacao (`s6_commit`)
             pend: u64 }
impl Cfg {
    /// So `lp` (s6_ring / s6_idx: o resto que eles leem, acc e pos, o chamador preenche).
    fn idx(lp: u64) -> Self {
        Cfg { lp, acc: 0, ctr0: 0, err: 0, r: 0, logits: 0, scr: 0, dbg: 0, tl: 0, emb: 0, pk: 0, pv: 0, pnk: 0, pnq: 0, pnc: 0, pcw: 0, phist: 0, pos: 0,
              max_ctx: 0, epoch: 0, nht: 0, flags: 0, ple_il: 0, eps: 0.0, peps: 0.0, nsm: 0, pseq: 0, prow: 0, pflag: 0, sx: 0, zs: 0, pend: 0 }
    }
}
const _: () = assert!(std::mem::size_of::<Cfg>() == 216);

/// Reparticao do King Engine para `nsm` SMs (s6.cu, comentario do topo). Os donos (`NWK`) sao fixos; o que muda com `nsm`
/// e o que os auxiliares fazem e as divisoes por todos os SMs (router e cabeca). As funcoes espelham as contas do kernel
/// e o teste `layout_partitions` confere todas para cada `nsm` de NSM_MIN a 512.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Layout { pub(super) nsm: usize }
impl Layout {
    pub(super) fn new(nsm: usize) -> Option<Self> { (nsm >= NSM_MIN).then_some(Self { nsm }) }
    /// Auxiliares com o shared expert: min(16, nsm - 64).
    fn nsh(&self) -> usize { (self.nsm - NWK).min(NSH) }
    /// Linhas do router do SM (s6.cu: r0 / nr).
    fn router(&self, sm: usize) -> std::ops::Range<usize> { sm * N_RT / self.nsm..(sm + 1) * N_RT / self.nsm }
    /// Tiles do output.weight do SM (s6.cu: t0 / nt_).
    fn head(&self, sm: usize, nht: usize) -> std::ops::Range<usize> { sm * nht / self.nsm..(sm + 1) * nht / self.nsm }
    /// Blocos de 32 dims do shared expert do SM (vazio fora dos aux j < nsh).
    fn shared(&self, sm: usize) -> impl Iterator<Item = usize> {
        let (nsh, j) = (self.nsh(), sm.wrapping_sub(NWK));
        (if sm >= NWK && j < nsh { j..NSH } else { 0..0 }).step_by(nsh.max(1))
    }
    /// Confere a reparticao: router, cabeca (`nht` tiles) e shared expert cobertos uma vez cada, em ordem; o router
    /// adiantado cabe em HCD; nenhum SM sem trabalho; os x do shared cabem nos NSH slots da smem.
    fn check(&self, nht: usize) -> Result<(), String> {
        let n = self.nsm;
        let cover = |what: &str, total: usize, r: &dyn Fn(usize) -> std::ops::Range<usize>| -> Result<(), String> {
            let mut next = 0;
            for sm in 0..n { let r = r(sm); if r.start != next || r.end < r.start { return Err(format!("nsm {n}: {what} do SM {sm} {r:?}, esperado a partir de {next}")); } next = r.end; }
            if next != total { return Err(format!("nsm {n}: {what} cobre {next} de {total}")); }
            Ok(())
        };
        cover("router", N_RT, &|sm| self.router(sm))?;
        cover("cabeca", nht, &|sm| self.head(sm, nht))?;
        let mut seen = [0usize; NSH];
        for sm in 0..n {
            let b: Vec<usize> = self.shared(sm).collect();
            for &x in &b { seen[x] += 1; }
            if self.router(sm).len() * 8192 > HCD { return Err(format!("nsm {n}: router do SM {sm} com {} linhas nao cabe em HCD", self.router(sm).len())); }
            if b.len() > NSH { return Err(format!("nsm {n}: SM {sm} com {} blocos do shared", b.len())); }
            if sm >= NWK && b.is_empty() && self.router(sm).is_empty() && self.head(sm, nht).is_empty() { return Err(format!("nsm {n}: SM {sm} sem trabalho")); }
        }
        if seen.iter().any(|&c| c != 1) { return Err(format!("nsm {n}: blocos do shared {seen:?}")); }
        Ok(())
    }
}

/// O lancamento cooperativo precisa de `nsm` blocos de NT threads e SMEM bytes residentes ao mesmo tempo, um por SM. A
/// conta da API de ocupacao com os atributos do dispositivo: `__launch_bounds__(512, 1)` limita a 128 registradores por
/// thread (64 Ki por bloco); a smem dinamica mais a reservada por bloco tem de caber no SM e no teto opt-in por bloco.
/// (`cuOccupancyMaxActiveBlocksPerMultiprocessor` precisaria do handle da funcao, que o king-cuda nao expoe.)
pub(super) fn coresident(coop: i32, thr_sm: i32, regs_sm: i32, smem_sm: i32, smem_optin: i32, smem_rsv: i32) -> Result<(), String> {
    let need = (SMEM as i32) + smem_rsv;
    if coop == 0 { return Err("sem lancamento cooperativo".into()); }
    if thr_sm < NT as i32 { return Err(format!("{thr_sm} threads por SM < {NT}")); }
    if regs_sm < (NT * 128) as i32 { return Err(format!("{regs_sm} registradores por SM < {}", NT * 128)); }
    if smem_optin < SMEM as i32 || smem_sm < need { return Err(format!("smem: o bloco precisa de {need} B, o SM tem {smem_sm} (opt-in por bloco {smem_optin})")); }
    Ok(())
}
/// Numero de SMs do King Engine nesta GPU (`QR_S6_NSM` reduz, para testar o layout de placas menores) ou o motivo
/// para usar o graph. Erro so para um `QR_S6_NSM` invalido.
pub(super) fn pick_layout(dev: &king_cuda::Device) -> Res<Result<Layout, String>> {
    let a = |k: i32| dev.attr(k).map_err(e);
    let nd = a(king_cuda::ATTR_SM_COUNT)? as usize;
    let nsm = match std::env::var("QR_S6_NSM") {
        Ok(v) => match v.parse::<usize>() { Ok(n) if n >= 1 && n <= nd => n, _ => return Err(format!("QR_S6_NSM={v}: use 1..={nd} (SMs do dispositivo)")) },
        Err(_) => nd,
    };
    // 95 COOPERATIVE_LAUNCH, 39 MAX_THREADS_PER_MULTIPROCESSOR, 82 MAX_REGISTERS_PER_MULTIPROCESSOR,
    // 81 MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, 97 MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 111 RESERVED_SHARED_MEMORY_PER_BLOCK
    if let Err(why) = coresident(a(95)?, a(39)?, a(82)?, a(81)?, a(97)?, a(111)?) { return Ok(Err(why)); }
    Ok(Layout::new(nsm).ok_or(format!("{nsm} SMs{}, o layout precisa de {NSM_MIN}", if nsm < nd { " (QR_S6_NSM)" } else { "" })))
}

pub(super) struct S6 { _m: Module, f: Function, fl: Function, fi: Function, fpool: Function, pub(super) qsa: bool,
                      /// Por camada: (linhas BF16, normas, anel + pooled) do indexer QSA (para o prefill em lote).
                      pub(super) ix: Vec<Option<[u64; 3]>>, lp: DevBuf, acc: DevBuf, ctr0: DevBuf, err: DevBuf, scr: DevBuf, dbg: DevBuf, tl: Option<DevBuf>, _cols: Vec<DevBuf>,
                      /// Copias por colunas (so o decode e a verificacao leem), o espelho delas em RAM pinned (feito no primeiro
                      /// `lend`) e se o prefill as pegou emprestadas (`restore` antes do proximo uso)
                      cb: DevBuf, mirror: RefCell<Option<PinnedBuf>>, lent: Cell<bool>,
                      /// Cabeca com triagem (`s6/head.rs`); None = `QR_HEAD=full` ou sem espaco na smem
                      hs: Option<HeadScr>,
                      epoch: Cell<u32>, flags: i32, eps: f32, max_ctx: u32, nht: u32, ly: Layout,
                      /// Verificacao de NC colunas: `s6_run{NC}` por NC (2, 3, 4, 6, 8; `s6_run_q4_{NC}` com KV q4_0) e os buffers dela
                      fv: [Option<Function>; NCMAX + 1], fvl: [Option<Function>; NCMAX + 1], scr_len: usize, vb: Option<VerBufs>, facc: Function, fcom: Function, fring: Function,
                      /// Verificacao sem commit: (posicao da coluna 0, colunas, rascunhos aceitos pelo s6_accept)
                      pend: Cell<Option<(usize, usize, usize)>>,
                      /// Coluna cujos acumuladores tem a entrada da cabeca do ultimo token consumido (0 depois do passo T = 1)
                      hcol: Cell<usize>,
                      /// QR_S6_PROF=1: soma dos trechos (ns) por (grupo, tipo de camada, carimbo) e tokens; grupo 0 = media dos 64
                      /// donos, 1 = media dos aux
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

impl S6 {
    /// Endereco do `g_rdel` do s6.cu (ver `Attn::rdel_ptr`).
    pub(super) fn rdel_ptr(&self) -> Res<u64> { Ok(self._m.global("g_rdel").map_err(e)?.0) }
    /// Empresta as copias por colunas (base, bytes) ao workspace do prefill; ficam invalidas ate `restore`. Na primeira vez
    /// guarda o espelho delas em RAM pinned.
    pub(super) fn lend(&self, s: &Stream) -> Res<(u64, usize)> {
        self.mirror(s)?;
        self.lent.set(true);
        Ok((self.cb.ptr, self.cb.bytes))
    }
    /// Monta o espelho das copias em RAM pinned, se ainda nao existe (~1 s: fixar 560 MiB custa caro).
    pub(super) fn mirror(&self, s: &Stream) -> Res<()> {
        if self.mirror.borrow().is_some() { return Ok(()); }
        assert!(!self.lent.get());
        let mut h = PinnedBuf::new(self.cb.bytes).map_err(e)?;
        s.copy_dtoh(h.as_mut_slice(), &self.cb).map_err(e)?;
        s.sync().map_err(e)?;
        *self.mirror.borrow_mut() = Some(h);
        Ok(())
    }
    pub(super) fn lend_bytes(&self) -> usize { self.cb.bytes }
    /// Devolve as copias (do espelho, no stream: o proximo lancamento ja as ve) se o prefill as pegou.
    fn restore(&self, s: &Stream) -> Res<()> {
        if self.lent.replace(false) { s.copy_htod(&self.cb, self.mirror.borrow().as_ref().unwrap().as_slice()).map_err(e)?; }
        Ok(())
    }
}

impl<'g> Model<'g> {
    fn q8raw(&self, name: &str, cols: usize, rows: usize) -> Res<&'g [u8]> {
        let t = self.g.tensor(name).ok_or(format!("{name} ausente"))?;
        if t.info.ty != king_gguf::GgmlType::Q8_0 || t.info.shape != [cols as u64, rows as u64] { return Err(format!("S6: {name} {:?} {:?}, esperado Q8_0 [{cols}, {rows}]", t.info.ty, t.info.shape)); }
        Ok(t.data)
    }
    /// hc_down por colunas: por SM, 33 tiles; lane pc = t * 32 + lane -> linha pc / 4, stream pc % 4 (bloco s * 64 + sm).
    fn s6_hcd(&self, name: &str, rows: usize) -> Res<Vec<u8>> {
        let src = self.q8raw(name, R_LEN, rows)?;
        let mut v = vec![0u8; NWK * HCD];
        for eb in 0..NWK { for t in 0..33 {
            col_tile(&mut v[eb * HCD + t * TC8..][..TC8], src, 256, |l| { let pc = t * 32 + l; (pc >> 2 < rows).then_some((pc >> 2, (pc & 3) * 64 + eb)) });
        } }
        Ok(v)
    }
    /// Saida do misturador ([4096 -> 2048]) por colunas: por SM, as 64 colunas a partir do bloco `cb0(sm)`; tile 2t + k =
    /// linhas [32t, 32t + 32) do bloco k.
    fn s6_ocols(&self, name: &str, cb0: impl Fn(usize) -> usize) -> Res<Vec<u8>> {
        let src = self.q8raw(name, 4096, N_EMBD)?;
        let mut v = vec![0u8; NWK * 128 * TC8];
        for eb in 0..NWK { for t in 0..64 { for k in 0..2 {
            col_tile(&mut v[(eb * 128 + 2 * t + k) * TC8..][..TC8], src, 128, |l| Some((32 * t + l, cb0(eb) + k)));
        } } }
        Ok(v)
    }

    /// Indexer QSA da camada `il`: 640 linhas BF16 [2048] (q_proj 512 ; k_proj 128), normas f32 (q 128 ; k 128) e o estado
    /// (anel f32 [4][128] + pooled f16 [ceil(ctx / 4)][128]), zerado.
    fn s6_qsa_bufs(&self, il: usize, ctx: usize) -> Res<(DevBuf, DevBuf, DevBuf)> {
        let t = |n: &str, ty: king_gguf::GgmlType, shape: &[u64]| -> Res<&'g [u8]> {
            let name = format!("blk.{il}.indexer.{n}.weight");
            let t = self.g.tensor(&name).ok_or(format!("{name} ausente"))?;
            if t.info.ty != ty || t.info.shape != shape { return Err(format!("QSA: {name} {:?} {:?}, esperado {ty:?} {shape:?}", t.info.ty, t.info.shape)); }
            Ok(t.data)
        };
        let w = [t("q_proj", king_gguf::GgmlType::BF16, &[2048, 512])?, t("k_proj", king_gguf::GgmlType::BF16, &[2048, 128])?].concat();
        let nw = [t("q_norm", king_gguf::GgmlType::F32, &[128])?, t("k_norm", king_gguf::GgmlType::F32, &[128])?].concat();
        let st = DevBuf::new(2048 + ctx.div_ceil(4) * 256).map_err(e)?;
        self.s.memset(&st, 0).map_err(e)?;
        Ok((upload(&self.s, &w).map_err(e)?, upload(&self.s, &nw).map_err(e)?, st))
    }

    pub(super) fn s6_build(&self, fw: &FastW) -> Res<S6> {
        let ly = fw.ke.ok_or("S6: King Engine indisponivel nesta GPU")?;
        ly.check(fw.head_out.rows / 4)?;
        let ev = |n: &str| std::env::var(n).is_ok_and(|v| v == "1");
        let free0 = self.free_vram()?;
        // copias, buffers do QSA e scratch vivem tanto quanto o modelo (`Model::with_path`)
        let _arena = king_cuda::Arena::open();
        let chk = |m: &FMat, ty: GgmlType, bytes: usize, what: &str| if m.ty == ty && m.buf.bytes == bytes { Ok(()) } else { Err(format!("S6: {what} {:?} com {} bytes, esperado {ty:?} com {bytes}", m.ty, m.buf.bytes)) };
        if fw.head_hc.fused { return Err("S6: output_hc_up permutado (esperado Q8_0 por linhas)".into()); }
        chk(&fw.head_hc.up, GgmlType::Q8_0, 1024 * 2176, "output_hc_up")?;
        chk(&fw.head_out, GgmlType::Q6K, fw.head_out.rows / 4 * 6720, "output.weight")?;
        let (mut lp, mut cols) = (vec![Lp::default(); NLAY + 1], Vec::new());
        // copias por colunas num bloco so (o prefill o pega emprestado, `S6::lend`): hc_down x 81, saida do misturador
        // x 40, down do shared expert x 40
        let cb = DevBuf::new((2 * NLAY + 1) * NWK * HCD + NLAY * (NWK * 128 + 16 * 64) * TC8).map_err(e)?;
        let mut off = 0usize;
        let mut put = |v: Vec<u8>| -> Res<u64> {
            if off + v.len() > cb.bytes { return Err("S6: copias por colunas maiores que o bloco".into()); }
            let p = cb.ptr + off as u64;
            self.s.copy_htod_raw(p, &v).map_err(e)?;
            self.s.sync().map_err(e)?;
            off += v.len();
            Ok(p)
        };
        let mut ix = vec![None; NLAY];
        let mut eps = 1e-6f32;
        let mut hsb = None;
        let kv_ctx = self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx);
        // QSA: so faz diferenca acima de S6_MAX_POS posicoes (abaixo, top 512 pools = todas as celulas)
        let qsa = std::env::var("QR_QSA").map_or(true, |v| v != "0") && kv_ctx > S6_MAX_POS;
        for (il, p) in lp.iter_mut().enumerate() {
            if il == NLAY {
                p.hd[0] = put(self.s6_hcd("output_hc_down.weight", 256)?)?;
                p.hu[0] = fw.head_hc.up.buf.ptr; p.hg[0] = fw.head_hc.norm.ptr; p.mw = fw.head_out.buf.ptr;
                hsb = head::alloc(fw.head_out.rows / 4, ly, p)?;
                continue;
            }
            let lw = &fw.layers[il];
            for (i, side) in ["attn", "ffn"].iter().enumerate() {
                if !lw.hc[i].fused { return Err(format!("S6: camada {il}: hc_up nao permutado (QR_NOFUSE?)")); }
                chk(&lw.hc[i].up, GgmlType::Q6K, 256 * 6720, "hc_up")?;
                p.hd[i] = put(self.s6_hcd(&format!("blk.{il}.hc_{side}_down_inject.weight"), 260)?)?;
                p.hu[i] = lw.hc[i].up.buf.ptr; p.hg[i] = lw.hc[i].norm.ptr;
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
                    if qsa {   // indexer (s6.cu: LP.pad): linhas BF16 q_proj ; k_proj, normas, anel + pooled
                        let (w, nw, st) = self.s6_qsa_bufs(il, kv.max_ctx)?;
                        p.pad[0] = w.ptr; p.pad[1] = nw.ptr; p.pad[2] = st.ptr;
                        ix[il] = Some([w.ptr, nw.ptr, st.ptr]);
                        cols.extend([w, nw, st]);
                    }
                    self.s6_ocols(&format!("blk.{il}.attn_output.weight"), |eb| eb * 2)?
                }
            };
            p.mo = put(o)?;
            chk(&lw.router, GgmlType::F32, N_ROUTER * 8192, "router")?; chk(&lw.sh_gu, GgmlType::Q8_0, 1024 * 2176, "shared gate;up")?;
            chk(&lw.exp_gu, GgmlType::IQ4XS, N_EXPERT * 256 * 4352, "experts gate;up")?; chk(&lw.exp_down, GgmlType::Q4K, N_EXPERT * 128 * 4608, "experts down")?;
            let src = self.q8raw(&format!("blk.{il}.ffn_down_shexp.weight"), 512, N_EMBD)?;
            let mut v = vec![0u8; 16 * 64 * TC8];
            for j in 0..16 { for t in 0..64 { col_tile(&mut v[(j * 64 + t) * TC8..][..TC8], src, 16, |l| Some((32 * t + l, j))); } }
            p.sdn = put(v)?;
            p.rt = lw.router.buf.ptr; p.sgu = lw.sh_gu.buf.ptr; p.egu = lw.exp_gu.buf.ptr; p.edn = lw.exp_down.buf.ptr;
        }
        if off != cb.bytes { return Err(format!("S6: copias por colunas com {off} bytes, esperado {}", cb.bytes)); }
        self.vram_mark("S6: copias por colunas e QSA");
        let s = &self.s;
        let d_lp = upload(s, &lp).map_err(e)?;
        let kv0 = self.kv.iter().flatten().next().ok_or("S6: sem KV")?;
        let q4 = kv0.ty == KvType::Q4_0;   // s6_run*_q4: KV q4_0 (kvq4.cuh); F_ROT = 8 liga a rotacao de Hadamard
        // verificacao de NC colunas: uma regiao de acumuladores por coluna; caminhos curto e longo, KV f16 e q4_0
        let ver = std::env::var("QR_S6_VER").map_or(true, |v| v != "0");
        let scr_len = SCR_IX + if qsa { IXR + IXH + kv_ctx / 4 + 64 } else { 0 };
        let (acc, scr, dbg) = (DevBuf::new(if ver { NCMAX } else { 1 } * (NLAY + 1) * LW * 4).map_err(e)?, f32buf(scr_len)?, f32buf(NLAY * R_LEN)?);
        // err: [0] = erro do kernel, [1], [2] = triagem da cabeca (head4.cuh), [3] = sequencia do ple_embd que o bloco 0 deixou em `emb` (linhas PLE pela area pinned)
        let (ctr0, err) = (DevBuf::new(64).map_err(e)?, DevBuf::new(32).map_err(e)?);
        let tl = if ev("QR_S6_PROF") { Some(DevBuf::new(ly.nsm * (NLAY + 1) * NST * 4).map_err(e)?) } else { None };
        for b in [&acc, &scr, &dbg, &ctr0, &err] { s.memset(b, 0).map_err(e)?; }
        let m = Module::load(king_cuda::cubin::S6).map_err(e)?;
        s.copy_htod_raw(m.global("g_rdel").map_err(e)?.0, &[crate::forward::rdel(&self.imgs)]).map_err(e)?;
        let (f, fl) = if q4 { (m.function("s6_run_q4").map_err(e)?, m.function("s6_run_long_q4").map_err(e)?) }
                      else { (m.function("s6_run").map_err(e)?, m.function("s6_run_long").map_err(e)?) };
        for g in [&f, &fl] { g.set_max_dynamic_smem(SMEM as u32).map_err(e)?; }
        let (mut fv, mut fvl): ([Option<Function>; NCMAX + 1], [Option<Function>; NCMAX + 1]) = Default::default();
        let vb = if ver {
            for n in NCS {
                let g = m.function(&if q4 { format!("s6_run_q4_{n}") } else { format!("s6_run{n}") }).map_err(e)?;
                g.set_max_dynamic_smem(ver_smem(n)).map_err(e)?; fv[n] = Some(g);
                let g = m.function(&if q4 { format!("s6_run_long_q4_{n}") } else { format!("s6_run_long{n}") }).map_err(e)?;
                g.set_max_dynamic_smem(ver_smem(n)).map_err(e)?; fvl[n] = Some(g);
            }
            Some(VerBufs::new(s, self.b.logits.bytes / 4, scr_len)?)
        } else { None };
        let (fi, fpool) = (m.function("s6_idx").map_err(e)?, m.function("s6_idx_pool").map_err(e)?);
        let (facc, fcom, fring) = (m.function("s6_accept").map_err(e)?, m.function("s6_commit").map_err(e)?, m.function("s6_ring").map_err(e)?);
        let hs = match hsb {
            Some(b) => { let mut h = head::build(s, &m, lp[NLAY].mw, fw.head_out.rows / 4, ly, b)?; if ver { h.ver(&m, fw.head_out.rows / 4, ly)?; } Some(h) }
            None => None,
        };
        s.sync().map_err(e)?;
        self.vram_mark("S6: modulo e scratch");
        let free = self.free_vram()?;
        let x8r = std::env::var("QR_S6_X8R").map_or(true, |v| v != "0");
        let flags = x8r as i32 | (ev("QR_S6_X8C") as i32) << 1 | (ev("QR_S6_PERT") as i32) << 2 | ((q4 && kv0.rot) as i32) << 3 | (qsa as i32) << 4
            | (std::env::var("QR_VERIFY_EXACT").is_ok_and(|v| v == "1") as i32) << 7 | (crate::gdn::gdn16() as i32) << 8;
        eprintln!("King Engine (S6): {} SMs ({NWK} donos + {} aux, {} com o shared expert); copias por colunas {} MiB; VRAM livre {} MiB; KV {:?}; flags {flags} (1 = linhas Q8_0 em int8, 2 = colunas, 4 = atrasos, 8 = rotacao, 16 = QSA, 128 = verificacao bit a bit, 256 = estado GDN em f16); cabeca {}; verificacao {}",
                  ly.nsm, ly.nsm - NWK, ly.nsh(), (cb.bytes + cols.iter().map(|b| b.bytes).sum::<usize>()) >> 20, free >> 20, kv0.ty,
                  if hs.is_some() { "com triagem (planos de 4 + 1 bits, 337 MiB)" } else { "cheia" },
                  vb.as_ref().map_or("desligada (QR_S6_VER=0)".to_string(), |v| format!("de ate {NCMAX} colunas ({} MiB)", (v.bytes() + (NCMAX - 1) * CW * 4) >> 20)));
        if free < crate::min_free() { return Err(format!("S6: sobram {} MiB de VRAM (tinha {} antes das copias por colunas); o minimo e {} (KING_MIN_FREE_MIB)", free >> 20, free0 >> 20, crate::min_free() >> 20)); }
        Ok(S6 { _m: m, f, fl, fi, fpool, qsa, ix, lp: d_lp, acc, ctr0, err, scr, dbg, tl, _cols: cols, cb, mirror: RefCell::new(None), lent: Cell::new(false), hs, epoch: Cell::new(0), flags, eps,
                max_ctx: self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx) as u32, nht: (fw.head_out.rows / 4) as u32, ly, fv, fvl, scr_len, vb, facc, fcom, fring, pend: Cell::new(None), hcol: Cell::new(0),
                prof: RefCell::new((vec![0f64; 6 * NST + ly.nsm], 0)) })
    }

    /// Um passo pelo motor S6: embedding (kernel existente), UM lancamento (40 camadas + PLE + cabeca), argmax.
    /// Com `hook`, o mesmo lancamento grava R depois de cada camada numa area de depuracao. Com `gs`, o argmax vira o
    /// sampling na GPU (`samp.rs`), no mesmo stream e com o mesmo sync; `u32::MAX` = candidatos demais (o host sorteia).
    pub(super) fn decode_s6(&mut self, tok: u32, mut hook: Option<Hook>, gs: Option<&crate::sampler::GpuSample>) -> Res<u32> {
        self.spec_settle()?;
        let t0 = Instant::now();
        let pos = self.tokens.len();
        let cap = self.kv.iter().flatten().next().map_or(usize::MAX, |k| k.max_ctx);
        if pos >= cap { return Err(format!("posicao {pos}: o KV tem {cap} celulas (--ctx)")); }
        let fw = self.fast.as_ref().unwrap();
        if fw.pending() { return Err("King Engine com um graph pendente do caminho rapido".into()); }
        if fw.s6.get().is_none() { let k = self.s6_build(fw)?; let _ = fw.s6.set(k); }
        let k = fw.s6.get().unwrap();
        k.restore(&self.s)?;
        // PLE: o host so calcula o hash aqui; com a tabela quente (`PleTable::warm`) as 16 linhas cruas saem do mmap depois
        // do lancamento, enquanto a camada 0 roda, e o kernel as espera na camada da PLE. Fria, a copia vem antes (uma falta
        // de pagina de disco passa do que a camada 0 leva, e o kernel nao pode esperar o disco: TIMEOUT_CYC, TDR).
        // QR_PLE_PRE=1: o ple_embd inteiro montado no host antes do lancamento, como era.
        let (pre, rows) = (fw.ple_pre.get(), self.ple_rows(tok));
        let late = !pre && self.table.hot();
        let emb = if pre { self.table.gather(&rows)? } else { self.table.check(&rows)?; vec![] };
        self.tokens.push(tok);
        let (s, b, p) = (&self.s, &self.b, &self.ple);
        let st = fw.stage.as_ptr();
        // SAFETY: area pinned com STAGE_BYTES, offsets alinhados a 4; o passo anterior sincronizou, nada pendente usa a area.
        let (tin, pin, idp, erp) = unsafe { (std::slice::from_raw_parts_mut(st.add(OFF_TIN).cast::<i32>(), 1), std::slice::from_raw_parts_mut(st.add(OFF_POS).cast::<u32>(), 1),
            std::slice::from_raw_parts_mut(st.add(OFF_TOK).cast::<i32>(), 1), std::slice::from_raw_parts_mut(st.add(OFF_ERR).cast::<i32>(), 3)) };
        (tin[0], pin[0]) = (tok as i32, pos as u32);
        // copias de/para a area pinned: assincronas de verdade (as de memoria paginavel custavam ~10-20 us cada no WDDM)
        s.copy_htod(&b.tok, tin).map_err(e)?;
        s.copy_htod(&b.pos, pin).map_err(e)?;
        if pre { s.copy_htod(&p.emb, &emb).map_err(e)?; }
        let (t, tp, v) = fw.embed_src(s, self.te.raw().map_or(&[][..], |r| r.0), tok, b.tok.ptr)?;
        let (mut t, mut tp, mut v, mut r) = (t, tp, v, b.r.ptr);
        // SAFETY: embed_q5k(const uchar*, const int*, int, float*); grid 8 x 256 = 2048 elementos.
        unsafe { s.launch(self.embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(t), arg!(tp), arg!(v), arg!(r)]).map_err(e)?; }
        let sq = fw.pseq.get().wrapping_add(1);
        // as linhas na area pinned e a sequencia publicada (store release): o kernel so le as linhas depois de ver `sq`
        let rows_out = || {
            // SAFETY: area pinned com STAGE_BYTES; o passo anterior sincronizou, nenhum kernel le as linhas antes de `sq`.
            self.table.copy_raw(&rows, unsafe { std::slice::from_raw_parts_mut(st.add(OFF_PROWS), PROWS_BYTES) });
            fw.pseq.set(sq);
            // SAFETY: OFF_PSEQ alinhado a 4, dentro da area; do lado do host so este thread escreve nela.
            unsafe { std::sync::atomic::AtomicU32::from_ptr(st.add(OFF_PSEQ).cast()) }.store(sq, std::sync::atomic::Ordering::Release);
        };
        if !pre && !late { rows_out(); }
        let t1 = Instant::now();
        k.epoch.set(k.epoch.get() + 1);
        // cabeca: k' > 0 = triagem + Q6_K exato das linhas que podem estar no top-k' (head.rs); 0 = a cabeca cheia
        let kp = if k.hs.is_some() { HeadScr::kprime(gs) } else { 0 };
        k.hcol.set(0);
        let mut c = Cfg { lp: k.lp.ptr, acc: k.acc.ptr, ctr0: k.ctr0.ptr, err: k.err.ptr, r: b.r.ptr, logits: b.logits.ptr, scr: k.scr.ptr,
                          dbg: if hook.is_some() { k.dbg.ptr } else { 0 }, tl: k.tl.as_ref().map_or(0, |p| p.ptr),
                          emb: p.emb.ptr, pk: p.key_w.ptr, pv: p.val_w.ptr, pnk: p.nk.ptr, pnq: p.nq.ptr, pnc: p.nc.ptr, pcw: p.conv_w.ptr, phist: p.hist.ptr,
                          pos: pos as u32, max_ctx: k.max_ctx, epoch: k.epoch.get(), nht: k.nht, flags: k.flags | HeadScr::flags(kp), ple_il: self.ple_il as i32, eps: k.eps, peps: p.eps,
                          nsm: k.ly.nsm as i32, pseq: sq, prow: if pre { 0 } else { fw.stage.dev_ptr + OFF_PROWS as u64 }, pflag: fw.stage.dev_ptr + OFF_PSEQ as u64, sx: 0, zs: 0, pend: 0 };
        // SAFETY: s6_run(Cfg) recebe a struct por valor; `Cfg` e repr(C) e espelha a de s6.cu.
        unsafe { s.launch_cooperative(if pos >= S6_MAX_POS { k.fl } else { k.f }, Launch { grid: (k.ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: SMEM as u32 }, &mut [arg!(c)]).map_err(e)?; }
        if let Some(h) = self.hook.as_ref() { h.acc(s, k.acc.ptr, CW, 1, pos)?; }   // gancho do DFlash2 (fast/hook.rs)
        if let Some(h) = k.hs.as_ref().filter(|_| kp > 0) { h.launch(s, k.ly, kp, &mut c)?; }
        if late {
            s.query().map_err(e)?;   // o kernel comeca agora (WDDM), nao no sync
            let tp = Instant::now();
            rows_out();
            let dt = tp.elapsed().as_secs_f64();
            // 1 ms = leitura de disco: o sistema devolveu paginas da tabela; as proximas copias voltam para antes do lancamento
            if dt > 1e-3 { self.table.cooled(); }
            let mut tm = self.timing.get(); tm.ple += dt; self.timing.set(tm);
        }
        if k.qsa && pos < S6_MAX_POS {
            // QSA abaixo de S6_MAX_POS: o s6_run fica como era; o k_raw (e o pool que fecha) das 10 camadas vem depois dele.
            // SAFETY: s6_idx(Cfg) / s6_idx_pool(Cfg), a mesma struct por valor.
            unsafe { s.launch(k.fi, Launch { grid: (160, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e)?; }
            if pos & 3 == 3 { unsafe { s.launch(k.fpool, Launch { grid: (10, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e)?; } }
        }
        if let Some(hk) = hook.as_mut() {
            // R depois de cada camada: da area de depuracao para b.r (a ultima copia e o R que o kernel ja deixou la)
            for il in 0..NLAY {
                s.copy_dtod_raw(b.r.ptr, k.dbg.ptr + (il * R_LEN * 4) as u64, R_LEN * 4).map_err(e)?;
                hk(il, s, &b.r)?;
            }
        }
        if let Some(gs) = gs { self.enqueue_sample(gs, b.pos.ptr)?; } else {
            let (mut x, mut n, mut pv, mut pi, mut cnt, mut o, mut pp) = (b.logits.ptr, (b.logits.bytes / 4) as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, b.tok.ptr, b.pos.ptr);
            // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*).
            unsafe { s.launch(self.argmax_mb, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(pv), arg!(pi), arg!(cnt), arg!(o), arg!(pp)]).map_err(e)?; }
        }
        let t2 = Instant::now();
        s.copy_dtoh(idp, &b.tok).map_err(e)?;
        s.copy_dtoh(erp, &k.err).map_err(e)?;
        s.sync().map_err(e)?;
        let (id, er) = ([idp[0]], [erp[0], erp[1], erp[2]]);
        if er[0] != 0 {
            // a grade pode ter parado no meio: contador de epoca e erro voltam a zero
            for bf in [&k.err, &k.ctr0] { s.memset(bf, 0).map_err(e)?; }
            k.epoch.set(0);
            if er[0] < 0 { return Err(format!("S6: grade de {} blocos recusada pelo kernel (layout)", k.ly.nsm)); }
            return Err(format!("S6: kernel abortou (espera sem resposta na camada {}) na posicao {pos}", er[0] - 1));
        }
        if let Some(h) = k.hs.as_ref().filter(|_| kp > 0) { h.note(er[1], er[2]); }
        self.head_stale.set(kp > 0);
        let t3 = Instant::now();
        if k.qsa && pos >= S6_MAX_POS && let Ok(f) = std::env::var("QR_QSA_DUMP") {
            // depuracao: scores do indexer da ultima camada (il 39) deste token, f32 [pos + 1) / 4 (sobrescrito a cada token)
            let nv = (pos + 1) / 4;
            let mut v = vec![0u32; k.scr.bytes / 4];
            s.copy_dtoh(&mut v, &k.scr).map_err(e)?;
            s.sync().map_err(e)?;
            std::fs::write(f, v[SCR_IX + IXR + IXH..][..nv].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|x| x.to_string())?;
        }
        if let Ok(f) = std::env::var("QR_HEAD_DUMP") {
            // depuracao (estudo da cabeca): por passo, a entrada da cabeca (2048 f32, `a` da camada 40 em OA) e o id escolhido
            let mut x = vec![0f32; N_EMBD];
            s.copy_dtoh_raw(&mut x, k.acc.ptr + ((NLAY * LW + OA) * 4) as u64).map_err(e)?;
            s.sync().map_err(e)?;
            let mut b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.extend(id[0].to_le_bytes());
            use std::io::Write;
            std::fs::OpenOptions::new().create(true).append(true).open(&f).and_then(|mut o| o.write_all(&b)).map_err(|x| format!("{f}: {x}"))?;
        }
        // QR_S6_PROF_VER=1: o perfil so dos lancamentos de verificacao (s6_run{n}); QR_S6_PROF_FROM=N: so posicoes >= N
        let from = std::env::var("QR_S6_PROF_FROM").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        if pos >= from && !std::env::var("QR_S6_PROF_VER").is_ok_and(|v| v == "1") { k.prof_take(s)?; }
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
        self.timing.set(tm);
        Ok(id[0] as u32)
    }

    /// Confere na carga se esta configuracao sabe verificar T colunas (King Engine, x int8 nas linhas Q8_0, x f32 nas
    /// colunas Q8_0, NSH aux no shared expert, cabeca com triagem, algum `s6_run{,_long}{T}`), para o chamador desligar a
    /// especulacao em vez de falhar no primeiro `verify`. Os mesmos testes do `verify`, sem posicao.
    pub fn verify_supported(&mut self) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("sem caminho rapido")?;
        if fw.mk_level() != 2 { return Err("so com o King Engine".into()); }
        if fw.s6.get().is_none() { let k = self.s6_build(fw)?; let _ = fw.s6.set(k); }
        let k = fw.s6.get().unwrap();
        if k.flags & 3 != 1 { return Err("precisa de QR_S6_X8R ligado e QR_S6_X8C desligado".into()); }
        if k.ly.nsh() < NSH { return Err(format!("precisa de {NSH} aux no shared expert (82 SMs na 3090; QR_S6_NSM reduz)")); }
        if k.hs.is_none() { return Err("precisa da cabeca com triagem (QR_HEAD=screen)".into()); }
        if k.vb.is_none() || !k.fv.iter().chain(k.fvl.iter()).any(|f| f.is_some()) { return Err("sem kernels de verificacao".into()); }
        Ok(())
    }

    /// Verificacao de `toks.len()` colunas (NCS) num lancamento: a coluna j consome `toks[j]` na posicao `tokens.len() + j`
    /// e escolhe o id dela: o argmax dos logits (o id que o passo T = 1 daria ali) ou, com `samp`, o sorteio da GPU com
    /// `samp[j]` (o uniforme e a penalidade daquele token). Devolve (ids, a): `toks[1..]` sao rascunhos e `a` quantos
    /// deles o `s6_accept` aceitou (o rascunho j + 1 e aceito se o id da coluna j for ele, em sequencia).
    /// O estado fica PENDENTE: com a coluna 0 aplicada e as outras guardadas. `spec_commit(c)` (c <= a) aplica as c
    /// seguintes; qualquer outro passo antes disso faz `spec_commit(a)`. Id -1: o sorteio da coluna caiu para o host.
    /// Caminho curto (posicao final <= S6_MAX_POS) ou longo (pos >= S6_MAX_POS), KV f16 ou q4_0, cabeca com triagem, x int8
    /// nas linhas Q8_0.
    pub fn verify(&mut self, toks: &[u32], samp: Option<&[crate::sampler::GpuSample]>) -> Res<(Vec<i32>, usize)> {
        self.spec_settle()?;
        let t0 = Instant::now();
        let (n, pos) = (toks.len(), self.tokens.len());
        let fw = self.fast.as_ref().ok_or("verificacao: sem caminho rapido")?;
        if fw.mk_level() != 2 { return Err("verificacao: so com o King Engine".into()); }
        if fw.pending() { return Err("King Engine com um graph pendente do caminho rapido".into()); }
        if fw.s6.get().is_none() { let k = self.s6_build(fw)?; let _ = fw.s6.set(k); }
        let k = fw.s6.get().unwrap();
        k.restore(&self.s)?;
        // caminho longo (pos >= S6_MAX_POS: attn_gqa + QSA por coluna) ou curto (pos + n <= S6_MAX_POS); nunca cruzando
        // QR_VPATH=1: a verificacao fora do S6, uma sequencia de kernels de varias colunas (verify.rs); sem kernel `s6_run{n}`
        let vp = self.vpath(k.flags & 128 != 0, n);
        self.vpath_mark(vp);
        let long = pos >= S6_MAX_POS;
        if !vp && !long && pos + n > S6_MAX_POS { return Err(format!("verificacao de {pos} a {}: cruza S6_MAX_POS {S6_MAX_POS} (passo T = 1 ate la)", pos + n)); }
        if pos + n > k.max_ctx as usize { return Err(format!("verificacao ate a posicao {} passa do contexto {}", pos + n, k.max_ctx)); }
        let f = if vp { None } else { Some(if long { &k.fvl } else { &k.fv }.get(n).and_then(|f| f.as_ref())
            .ok_or(format!("verificacao de {n} colunas: s6_run{}{n} indisponivel (NC em {NCS:?})", if long { "_long" } else { "" }))?) };
        let v = k.vb.as_ref().unwrap();
        if k.flags & 3 != 1 || k.ly.nsh() < NSH { return Err(format!("verificacao: precisa de QR_S6_X8R ligado, QR_S6_X8C desligado e {NSH} aux no shared expert")); }
        let h = k.hs.as_ref().ok_or("verificacao: precisa da cabeca com triagem (QR_HEAD=screen)")?;
        // a cabeca das colunas com o k' que o passo T = 1 usaria (`kprime`): no sampling a triagem greedy (k' = 1) deixaria
        // fora candidatos do top-k e o sorteio da coluna sairia de outra distribuicao. 0 = a cabeca cheia em cada coluna.
        // QR_VSAMP_K1=1: a triagem greedy em toda coluna (o comportamento antigo, so para reproduzir a divergencia).
        let kp = match samp {
            _ if std::env::var("QR_VSAMP_K1").is_ok_and(|v| v == "1") => 1,
            None => 1,
            Some(gs) => {
                let k: Vec<usize> = gs.iter().map(|g| HeadScr::kprime(Some(g))).collect();
                if k.contains(&0) { 0 } else { k.into_iter().max().unwrap_or(1) }
            }
        };
        let mut emb = Vec::with_capacity(n * N_EMBD);
        // o hash da PLE le os 2 tokens anteriores (ple_rows: tokens.len()): cada coluna entra no historico antes da seguinte
        for &t in toks { emb.extend(self.ple_embd(t)?); self.tokens.push(t); }
        let s = &self.s;
        s.copy_htod(&v.embn, &emb).map_err(e)?;
        let (tb, ti, voc): (u64, Vec<i32>, usize) = match &fw.tbl {
            Some(tb) => (tb.ptr, toks.iter().map(|&x| x as i32).collect(), fw.vocab),
            None => {
                let raw = self.te.raw().map_or(&[][..], |r| r.0);
                let mut rows = Vec::with_capacity(n * EROW);
                for &x in toks { let x = if (x as usize) < fw.vocab { x as usize } else { 0 }; rows.extend_from_slice(&raw[x * EROW..(x + 1) * EROW]); }
                s.copy_htod(&v.rows, &rows).map_err(e)?;
                (v.rows.ptr, (0..n as i32).collect(), n)
            }
        };
        s.copy_htod(&v.tk, &ti).map_err(e)?;
        let (mut tb, mut tkp, mut voc, mut r) = (tb, v.tk.ptr, voc as i32, v.rn.ptr);
        // SAFETY: embed_q5k_t(const uchar*, const int*, int, float*): coluna = gridDim.y, R_LEN por coluna.
        unsafe { s.launch(self.embed_t, Launch { grid: (8, n as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(tb), arg!(tkp), arg!(voc), arg!(r)]).map_err(e)?; }
        let t1 = Instant::now();
        if !vp { k.epoch.set(k.epoch.get() + 1); }   // o contador ctr0 so anda com o s6_run (a verificacao fora do S6 nao o lanca)
        let (s, p) = (&self.s, &self.ple);
        let mut c = Cfg { lp: k.lp.ptr, acc: k.acc.ptr, ctr0: k.ctr0.ptr, err: k.err.ptr, r: v.rn.ptr, logits: v.lg.ptr, scr: k.scr.ptr, dbg: 0, tl: k.tl.as_ref().map_or(0, |p| p.ptr),
                          emb: v.embn.ptr, pk: p.key_w.ptr, pv: p.val_w.ptr, pnk: p.nk.ptr, pnq: p.nq.ptr, pnc: p.nc.ptr, pcw: p.conv_w.ptr, phist: p.hist.ptr,
                          pos: pos as u32, max_ctx: k.max_ctx, epoch: k.epoch.get(), nht: k.nht, flags: k.flags | HeadScr::flags(kp.max(1)), ple_il: self.ple_il as i32, eps: k.eps, peps: p.eps,
                          nsm: k.ly.nsm as i32, pseq: fw.pseq.get(), prow: 0, pflag: fw.stage.dev_ptr + OFF_PSEQ as u64, sx: v.sx.ptr, zs: if long { k.scr_len as i32 } else { 0 }, pend: v.pend.ptr };
        if k.qsa {
            // o anel do QSA antes do bloco: as colunas rejeitadas escrevem por cima dele (s6_ring; o commit devolve)
            let (mut cc, mut sv, mut lo, mut hi, mut md) = (Cfg::idx(k.lp.ptr), v.rsv.ptr, 0i32, 0i32, 0i32);
            // SAFETY: s6_ring(Cfg, float*, int, int, int): 10 blocos (camadas de atencao) de 128.
            unsafe { s.launch(k.fring, Launch { grid: (NLAY as u32 / 4, 1, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(cc), arg!(sv), arg!(lo), arg!(hi), arg!(md)]).map_err(e)?; }
        }
        if vp {
            self.verify_seq(toks, pos, &emb, v.rn.ptr, k.acc.ptr, v.pend.ptr, k.qsa)?;
        } else {
        let f = f.unwrap();
        // SAFETY: s6_run{n}(Cfg) recebe a struct por valor; smem dinamica de ver_smem(n), ajustada no s6_build.
        unsafe { s.launch_cooperative(*f, Launch { grid: (k.ly.nsm as u32, 1, 1), block: (NT as u32, 1, 1), smem: ver_smem(n) }, &mut [arg!(c)]).map_err(e)?; }
        }
        let (acc0, lg0) = (c.acc, c.logits);
        // a cabeca das n colunas num lancamento (o plano de 4 bits lido uma vez); sem ele, uma por coluna
        // V0e: a cabeca triada greedy das n colunas (so no caminho novo e no greedy); id -1 = sem candidata: a cabeca cheia refaz
        let v0h = vp && samp.is_none() && fw.vk.get().is_some() && !std::env::var("QR_V_HEAD").is_ok_and(|x| x == "0");
        if v0h {
            let (m4, m1) = h.planes();
            fw.vk.get().unwrap().vhead_run(s, k.nht as usize, k.ly.nsm, m4, m1, fw.head_out.buf.ptr, n, v.out.ptr)?;
        }
        let hv = if v0h { true } else { kp > 0 && h.launch_v(s, k.ly, n, v.vocab, kp, &c)? };
        for j in 0..n {
            // cabeca e indexer QSA da coluna j: a mesma Cfg com os acumuladores (e os logits) da coluna, na posicao pos + j
            (c.acc, c.logits, c.pos) = (acc0 + (j * CW * 4) as u64, lg0 + (j * v.vocab * 4) as u64, (pos + j) as u32);
            if v0h {} else if kp == 0 { h.launch_full(s, k.ly, &c)?; } else if !hv { h.launch(s, k.ly, kp, &mut c)?; }
            if k.qsa && !long && !vp {   // como no passo T = 1: no caminho longo o indexer roda dentro do s6_run_long (qsa_layer)
                // SAFETY: s6_idx(Cfg) / s6_idx_pool(Cfg), a mesma struct por valor.
                unsafe { s.launch(k.fi, Launch { grid: (160, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e)?; }
                if (pos + j) & 3 == 3 { unsafe { s.launch(k.fpool, Launch { grid: (10, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(c)]).map_err(e)?; } }
            }
        }
        k.hcol.set(n - 1);   // `head_fresh` / `logits`: a cabeca da ultima coluna (ate o commit)
        if let Some(gs) = samp {
            if gs.len() != n { return Err(format!("verificacao: {} sorteios para {n} colunas", gs.len())); }
            if fw.samp.get().is_none() { let q = crate::sampler::GpuSampler::new(s)?; let _ = fw.samp.set(q); }
            let q = fw.samp.get().unwrap();
            for (j, g) in gs.iter().enumerate() { q.enqueue_ptr(s, lg0 + (j * v.vocab * 4) as u64, v.vocab, v.out.ptr + 4 * j as u64, 0, g)?; }
        } else if !v0h {
            let (mut x, mut nv, mut pv, mut pi, mut cnt, mut o) = (v.lg.ptr, v.vocab as i32, v.pv.ptr, v.pi.ptr, v.cnt.ptr, v.out.ptr);
            // SAFETY: argmax_mb_t(const float*, int, float*, int*, unsigned*, int*), coluna = gridDim.y.
            unsafe { s.launch(self.argmax_mb_t, Launch { grid: (ARGMAX_G, n as u32, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(nv), arg!(pv), arg!(pi), arg!(cnt), arg!(o)]).map_err(e)?; }
        }
        // aceitacao na GPU: o maior prefixo dos rascunhos igual aos ids das colunas anteriores
        let ti: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        s.copy_htod(&v.dtk, &ti).map_err(e)?;
        {
            let (mut o, mut d, mut nn, mut na) = (v.out.ptr, v.dtk.ptr, n as i32, v.na.ptr);
            // SAFETY: s6_accept(const int*, const int*, int, int*): um thread.
            unsafe { s.launch(k.facc, Launch { grid: (1, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(o), arg!(d), arg!(nn), arg!(na)]).map_err(e)?; }
        }
        let t2 = Instant::now();
        let (mut ids, mut er, mut na) = (vec![0i32; n], [0i32; 3], [0i32; 2]);
        s.copy_dtoh(&mut ids, &v.out).map_err(e)?;
        s.copy_dtoh(&mut na, &v.na).map_err(e)?;
        s.copy_dtoh(&mut er, &k.err).map_err(e)?;
        s.sync().map_err(e)?;
        if er[0] != 0 {
            for bf in [&k.err, &k.ctr0] { s.memset(bf, 0).map_err(e)?; }
            k.epoch.set(0);
            if er[0] < 0 { return Err(format!("S6: grade de {} blocos recusada pelo kernel (layout)", k.ly.nsm)); }
            return Err(format!("S6: kernel de {n} colunas abortou (espera sem resposta na camada {}) na posicao {pos}", er[0] - 1));
        }
        if v0h && ids.iter().any(|&x| x < 0) {
            // raro: a triagem da V0e nao achou candidata; a cabeca cheia de cada coluna e o argmax e a aceitacao de novo
            for j in 0..n {
                (c.acc, c.logits, c.pos) = (acc0 + (j * CW * 4) as u64, lg0 + (j * v.vocab * 4) as u64, (pos + j) as u32);
                h.launch_full(s, k.ly, &c)?;
            }
            let (mut x, mut nv, mut pv, mut pi, mut cnt, mut o) = (v.lg.ptr, v.vocab as i32, v.pv.ptr, v.pi.ptr, v.cnt.ptr, v.out.ptr);
            // SAFETY: argmax_mb_t(const float*, int, float*, int*, unsigned*, int*), coluna = gridDim.y.
            unsafe { s.launch(self.argmax_mb_t, Launch { grid: (ARGMAX_G, n as u32, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(nv), arg!(pv), arg!(pi), arg!(cnt), arg!(o)]).map_err(e)?; }
            let (mut o, mut d, mut nn, mut na2) = (v.out.ptr, v.dtk.ptr, n as i32, v.na.ptr);
            // SAFETY: s6_accept(const int*, const int*, int, int*): um thread.
            unsafe { s.launch(k.facc, Launch { grid: (1, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(o), arg!(d), arg!(nn), arg!(na2)]).map_err(e)?; }
            s.copy_dtoh(&mut ids, &v.out).map_err(e)?;
            s.copy_dtoh(&mut na, &v.na).map_err(e)?;
            s.sync().map_err(e)?;
            eprintln!("cabeca V0e sem candidata na posicao {pos}: cabeca cheia");
        }
        h.note(er[1], er[2]);
        self.head_stale.set(true);
        if std::env::var("QR_S6_PROF_VER").is_ok_and(|v| v == "1") { k.prof_take(s)?; }
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += t2.elapsed().as_secs_f64(); tm.tokens += n as u64;
        self.timing.set(tm);
        let a = na[0] as usize;
        k.pend.set(Some((pos, n, a)));
        Ok((ids, a))
    }

    /// Fecha a verificacao pendente com `c` rascunhos aceitos (c <= a; menos que a quando o chamador para no meio do
    /// bloco: stop, orcamento, limite): o estado e `tokens` ficam como se so a coluna 0 e os c rascunhos tivessem passado
    /// pelo passo T = 1. `head_fresh` / `logits_into` passam a ser os da coluna c.
    pub fn spec_commit(&mut self, c: usize) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("commit: sem caminho rapido")?;
        let Some(k) = fw.s6.get() else { return Ok(()) };
        let Some((pos, n, a)) = k.pend.take() else { return Ok(()) };
        if c > a { return Err(format!("commit de {c} rascunhos com {a} aceitos")); }
        let v = k.vb.as_ref().unwrap();
        if c > 0 {
            let p = &self.ple;
            let mut cf = Cfg { lp: k.lp.ptr, acc: 0, ctr0: 0, err: 0, r: 0, logits: 0, scr: 0, dbg: 0, tl: 0, emb: 0, pk: 0, pv: 0, pnk: 0, pnq: 0, pnc: 0, pcw: 0,
                               // so a flag 256 (S do GDN em f16): sem ela o s6_commit le e grava S como f32 e passa do fim do buffer
                               phist: p.hist.ptr, pos: 0, max_ctx: 0, epoch: 0, nht: 0, flags: k.flags & 256, ple_il: 0, eps: 0.0, peps: 0.0, nsm: 0, pseq: 0, prow: 0, pflag: 0,
                               sx: 0, zs: 0, pend: v.pend.ptr };
            for (ph, nb) in [(0i32, 30 * 32u32), (1, 30 * 32 + 32)] {
                let (mut cc, mut ph) = (c as i32, ph);
                // SAFETY: s6_commit(Cfg, int, int): 30 x 32 blocos (S do GDN) e depois 30 x 32 + 32 (conv e historico da PLE).
                unsafe { self.s.launch(k.fcom, Launch { grid: (nb, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(cf), arg!(cc), arg!(ph)]).map_err(e)?; }
            }
        }
        if k.qsa && c + 1 < n {
            // anel do QSA: as posicoes pos + c - 3 ..= pos + c. As de antes do bloco voltam da copia (s6_ring), as das colunas
            // aceitas sao regravadas pelo s6_idx sobre os acumuladores de cada coluna (vivos ate o proximo lancamento)
            let mut cf = Cfg::idx(k.lp.ptr);
            if c < 3 {
                let (mut sv, mut lo, mut hi, mut md) = (v.rsv.ptr, (pos + c) as i32 - 3, pos as i32, 1i32);
                // SAFETY: s6_ring(Cfg, float*, int, int, int): 10 blocos de 128.
                unsafe { self.s.launch(k.fring, Launch { grid: (NLAY as u32 / 4, 1, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(cf), arg!(sv), arg!(lo), arg!(hi), arg!(md)]).map_err(e)?; }
            }
            for i in c.saturating_sub(3)..=c {
                (cf.acc, cf.pos) = (k.acc.ptr + (i * CW * 4) as u64, (pos + i) as u32);
                // SAFETY: s6_idx(Cfg): 160 blocos de 256, le lp, acc (o `a` de cada camada de atencao) e pos.
                unsafe { self.s.launch(k.fi, Launch { grid: (160, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(cf)]).map_err(e)?; }
            }
        }
        debug_assert!(self.tokens.len() == pos + n);
        self.tokens.truncate(pos + 1 + c);
        k.hcol.set(c);
        self.head_stale.set(true);
        Ok(())
    }

    /// Uma verificacao de `t` colunas cabe aqui: King Engine com a variante NC do caminho (curto: pos + t <= S6_MAX_POS;
    /// longo: pos >= S6_MAX_POS; KV f16 ou q4_0) e dentro do contexto. Falso = o chamador faz o passo normal.
    pub fn spec_fits(&self, t: usize) -> bool {
        let Some(fw) = self.fast.as_ref() else { return false };
        if self.vpath_fits(t) { return true; }   // QR_VPATH=1: qualquer largura 2..=8, atravessando S6_MAX_POS
        let pos = self.tokens.len();
        if fw.mk_level() != 2 || (pos < S6_MAX_POS && pos + t > S6_MAX_POS) { return false; }
        let Some(k) = fw.s6.get() else { return pos + t <= S6_MAX_POS };
        pos + t <= k.max_ctx as usize && k.vb.is_some() && if pos >= S6_MAX_POS { &k.fvl } else { &k.fv }.get(t).is_some_and(|f| f.is_some())
    }

    /// Ha uma verificacao sem commit (o estado ainda nao e o de `tokens`).
    pub fn spec_pending(&self) -> bool { self.fast.as_ref().and_then(|f| f.s6.get()).is_some_and(|k| k.pend.get().is_some()) }
    /// Descarta a verificacao pendente (o estado vai ser zerado ou restaurado inteiro).
    pub(crate) fn spec_drop(&self) { if let Some(k) = self.fast.as_ref().and_then(|f| f.s6.get()) { k.pend.set(None); } }

    /// Verificacao pendente: commit com o que o `s6_accept` aceitou.
    pub(crate) fn spec_settle(&mut self) -> Res<()> {
        let a = self.fast.as_ref().and_then(|f| f.s6.get()).and_then(|k| k.pend.get()).map(|p| p.2);
        match a { Some(a) => self.spec_commit(a), None => Ok(()) }
    }
}

impl Model<'_> {
    /// Depuracao: a entrada da cabeca (f32 [2048], o `a` da camada 40) da coluna `j` do ultimo lancamento do King Engine
    /// (`j` = 0 depois do passo T = 1; 0 .. n depois de `verify` de n colunas).
    pub fn head_in(&self, j: usize) -> Res<Vec<f32>> {
        let k = self.fast.as_ref().and_then(|f| f.s6.get()).ok_or("head_in: sem King Engine")?;
        if j > 0 && k.vb.is_none() || j >= NCMAX { return Err(format!("head_in: coluna {j}")); }
        let mut x = vec![0f32; N_EMBD];
        self.s.copy_dtoh_raw(&mut x, k.acc.ptr + ((j * CW + NLAY * LW + OA) * 4) as u64).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok(x)
    }

    /// Depuracao (`king --vcheck`): os logits inteiros (cabeca cheia, Q6_K exato) da coluna `j` do ultimo lancamento,
    /// sobre a entrada da cabeca que ficou no acumulador dela. Nao mexe no estado nem no commit pendente.
    pub fn logits_col(&self, j: usize) -> Res<Vec<f32>> {
        let k = self.fast.as_ref().and_then(|f| f.s6.get()).ok_or("logits_col: sem King Engine")?;
        if j > 0 && k.vb.is_none() || j >= NCMAX { return Err(format!("logits_col: coluna {j}")); }
        let h = k.hcol.replace(j);
        self.head_stale.set(true);
        let r = self.logits();
        k.hcol.set(h);
        self.head_stale.set(true);
        r
    }

    /// Verificacao bit a bit (QR_VERIFY_EXACT=1): as colunas com as contas do passo T = 1; sem ela, o caminho rapido.
    pub fn verify_exact(&self) -> bool { self.fast.as_ref().and_then(|f| f.s6.get()).is_some_and(|k| k.flags & 128 != 0) }

    /// Depuracao (`king --vcheck` com QR_VDUMP=1): a regiao de acumuladores inteira da coluna `j`, (NLAY + 1) x LW u32.
    pub fn acc_col(&self, j: usize) -> Res<Vec<u32>> {
        let k = self.fast.as_ref().and_then(|f| f.s6.get()).ok_or("acc_col: sem King Engine")?;
        if j > 0 && k.vb.is_none() || j >= NCMAX { return Err(format!("acc_col: coluna {j}")); }
        let mut x = vec![0u32; CW];
        self.s.copy_dtoh_raw(&mut x, k.acc.ptr + (j * CW * 4) as u64).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok(x)
    }

    /// Depuracao: a primeira regiao (camada, nome) em que duas copias de `acc_col` diferem, com quantas palavras.
    pub fn acc_first_diff(a: &[u32], b: &[u32]) -> Option<String> {
        const R: [(&str, usize, usize); 7] =
            [("P", 0, 4176), ("Y", 4176, 8272), ("Z", 8272, 12368), ("PL", 13040, 13120), ("A0", 13120, 15168), ("A1", 15168, 17216), ("LG", 21440, 21728)];
        for l in 0..=NLAY {
            let mut out = vec![];
            for &(nm, i0, i1) in &R {
                let (x, y) = (&a[l * LW + i0..l * LW + i1], &b[l * LW + i0..l * LW + i1]);
                let d = x.iter().zip(y).filter(|(p, q)| p != q).count();
                if d > 0 {
                    let k = x.iter().zip(y).position(|(p, q)| p != q).unwrap();
                    out.push(format!("{nm} {d}/{} em +{k} ({:#x} x {:#x})", i1 - i0, x[k], y[k]));
                }
            }
            if !out.is_empty() { return Some(format!("camada {l}: {}", out.join("; "))); }
        }
        None
    }
}

impl S6 {
    /// QR_S6_PROF: soma os carimbos do ultimo lancamento (k.tl) no perfil.
    fn prof_take(&self, s: &Stream) -> Res<()> {
        let k = self;
        if let Some(tl) = k.tl.as_ref() {
            let mut st = vec![0u32; k.ly.nsm * (NLAY + 1) * NST];
            s.copy_dtoh(&mut st, tl).map_err(e)?;
            s.sync().map_err(e)?;
            let mut a = k.prof.borrow_mut();
            for sm in 0..k.ly.nsm {
                let at = |l: usize, i: usize| st[(sm * (NLAY + 1) + l) * NST + i];
                let (gr, cnt) = if sm < NWK { (0, NWK) } else { (3, k.ly.nsm - NWK) };   // donos | aux
                let mut prev = at(0, 0);
                for l in 0..=NLAY {
                    let ty = if l == NLAY { 2 } else { usize::from(l % 4 == 3) };
                    for &i in if l == NLAY { &SEQ[..8] } else { &SEQ[..] } {
                        let v = at(l, i);
                        if v == 0 { continue; }   // carimbo que este SM nao grava (aux: top-k e gate/up dos experts)
                        a.0[(gr + ty) * NST + i] += v.wrapping_sub(prev) as i32 as f64 / cnt as f64;
                        prev = v;
                    }
                }
            }
            // atraso de cada SM no fim do MoE (carimbo 22) contra o primeiro dono, somado nas 40 camadas
            for l in 0..NLAY {
                let t22 = |sm: usize| st[(sm * (NLAY + 1) + l) * NST + 22];
                let first = (0..NWK).map(|sm| t22(sm)).min_by_key(|&v| v.wrapping_sub(t22(0)) as i32).unwrap();
                for sm in 0..k.ly.nsm { a.0[6 * NST + sm] += t22(sm).wrapping_sub(first) as i32 as f64; }
            }
            a.1 += 1;
        }
        Ok(())
    }
    /// Acumuladores das colunas (o gancho do DFlash2 le a mistura 0 deles, fast/hook.rs).
    pub(super) fn acc_ptr(&self) -> u64 { self.acc.ptr }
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
        let tot: f64 = a.0[..3 * NST].iter().sum::<f64>() / n / 1e3;
        eprintln!("perfil S6 ({} tokens, media dos 64 donos; aux = media dos auxiliares, as 40 camadas + cabeca): {tot:.0} us por token dentro do lancamento; us por token e % por trecho", a.1);
        eprintln!("  {:>9} {:>9} {:>8} {:>6} {:>8}  trecho", "30 GDN", "10 atenc.", "cabeca", "%", "aux");
        for &i in &SEQ {
            let v: Vec<f64> = (0..6).map(|t| a.0[t * NST + i] / n / 1e3).collect();
            eprintln!("  {:9.1} {:9.1} {:8.1} {:6.2} {:8.1}  {}", v[0], v[1], v[2], v[..3].iter().sum::<f64>() / tot * 100.0, v[3..].iter().sum::<f64>(), NAMES[i]);
        }
        let v: Vec<f64> = (0..6).map(|t| a.0[t * NST..(t + 1) * NST].iter().sum::<f64>() / n / 1e3).collect();
        eprintln!("  {:9.1} {:9.1} {:8.1} 100.00 {:8.1}  total", v[0], v[1], v[2], v[3..].iter().sum::<f64>());
        // atraso no fim do MoE (us por token, soma das 40 camadas) contra o primeiro dono: por SM e por posicao p no expert
        let late: Vec<f64> = a.0[6 * NST..].iter().map(|x| x / n / 1e3).collect();
        let mut o: Vec<(usize, f64)> = late[..NWK].iter().copied().enumerate().collect();
        o.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
        let byp: Vec<String> = (0..8).map(|p| format!("{:.0}", (0..8).map(|e| late[e * 8 + p]).sum::<f64>() / 8.0)).collect();
        eprintln!("atraso no fim do MoE (us/token): donos media {:.0}, max {:.0} (SM {}), por p [{}]; aux {:?}", late[..NWK].iter().sum::<f64>() / NWK as f64, o[0].1, o[0].0,
                  byp.join(" "), late[NWK..].iter().map(|x| *x as i64).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use king_cuda::{Device, Stream};

    fn h2f(h: u16) -> f32 {
        let (sg, ex, mn) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
        let v = if ex == 0 { mn * 2f32.powi(-24) } else { (1.0 + mn / 1024.0) * 2f32.powi(ex - 15) };
        if sg == 1 { -v } else { v }
    }
    fn rnd(x: f32) -> f32 { h2f(crate::forward::f32_to_f16(x)) }
    /// rms_norm * w + IMROPE (pares (p, p + 32), p < 32) de 128, em f64
    fn norm_rope(x: &[f32], w: &[f32], p0: usize) -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / 128.0 + 1e-6).sqrt();
        let mut v: Vec<f64> = x.iter().zip(w).map(|(&a, &b)| a as f64 * r * b as f64).collect();
        for p in 0..32 {
            let th = (p0 as f32 * 1e7f32.powf(-(p as f32) / 32.0)) as f64;   // theta em f32, como o kernel e o rope.cu
            let (a, b) = (v[p], v[p + 32]);
            v[p] = a * th.cos() - b * th.sin(); v[p + 32] = a * th.sin() + b * th.cos();
        }
        v
    }

    /// s6_qsa_test (o mesmo codigo do s6_run_long: ix_norm_rope, ix_pool, ix_scores, ix_select) contra uma referencia na
    /// CPU: q normado/rodado, pool novo, scores (f64, tolerancia) e a lista de celulas (exata, sobre as chaves da GPU:
    /// top 512 por chave, empate -> menor indice, depois a cauda), com empates e zeros de proposito.
    #[test]
    fn qsa_indexer_matches_cpu() {
        let _dev = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let m = Module::load(king_cuda::cubin::S6).unwrap();
        let f = m.function("s6_qsa_test").unwrap();
        let mut seed = 12345u64;
        let mut r = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0 };
        for &n in &[2051usize, 3000, 8192, 8195, 20003, 20000] {
            let nv = n / 4;
            let ix: Vec<f32> = (0..IXR).map(|_| r() * 3.0).collect();
            let nw: Vec<f32> = (0..256).map(|_| 0.5 + r().abs()).collect();
            let ring: Vec<f32> = (0..512).map(|_| rnd(r() * 2.0)).collect();
            let mut pk: Vec<u16> = (0..nv.max(1) * 128).map(|_| crate::forward::f32_to_f16(r())).collect();
            for j in [10, 20, 30] { let src = pk[5 * 128..6 * 128].to_vec(); pk[j * 128..(j + 1) * 128].copy_from_slice(&src); }   // empates
            for j in 100..400.min(nv) { pk[j * 128..(j + 1) * 128].fill(0); }                                                         // score 0
            let (dix, dnw, dring, dpk) = (upload(&s, &ix).unwrap(), upload(&s, &nw).unwrap(), upload(&s, &ring).unwrap(), upload(&s, &pk).unwrap());
            let (dsc, dout, dcnt, dq, dhg) = (DevBuf::new(nv * 4 + 4).unwrap(), DevBuf::new(32 * 72 * 4).unwrap(), DevBuf::new(32 * 4).unwrap(), DevBuf::new(512 * 4).unwrap(), DevBuf::new(2048 * 4).unwrap());
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut nn, mut a5, mut a6, mut a7, mut a8) = (dix.ptr, dnw.ptr, dring.ptr, dpk.ptr, dsc.ptr, n as i32, dout.ptr, dcnt.ptr, dq.ptr, dhg.ptr);
            // SAFETY: s6_qsa_test(const float*, const float*, float*, __half*, u32*, int, int*, int*, float*, u32*).
            unsafe { s.launch(f, Launch { grid: (1, 1, 1), block: (512, 1, 1), smem: 0 }, &mut [arg!(a0), arg!(a1), arg!(a2), arg!(a3), arg!(a4), arg!(nn), arg!(a5), arg!(a6), arg!(a7), arg!(a8)]).unwrap(); }
            let (mut sc, mut out, mut cnt, mut q, mut pk2) = (vec![0u32; nv], vec![0i32; 32 * 72], vec![0i32; 32], vec![0f32; 512], vec![0u16; pk.len()]);
            s.copy_dtoh(&mut sc, &dsc).unwrap(); s.copy_dtoh(&mut out, &dout).unwrap(); s.copy_dtoh(&mut cnt, &dcnt).unwrap();
            s.copy_dtoh(&mut q, &dq).unwrap(); s.copy_dtoh(&mut pk2, &dpk).unwrap(); s.sync().unwrap();
            let pos = n - 1;
            // q
            let qr: Vec<f64> = (0..4).flat_map(|h| norm_rope(&ix[h * 128..][..128], &nw[..128], pos)).collect();
            let eq = qr.iter().zip(&q).map(|(a, &b)| (a - b as f64).abs()).fold(0f64, f64::max);
            assert!(eq < 1e-3 + n as f64 * 1.5e-7, "n {n}: q max err {eq}");   // theta ~ pos rad em f32: 1 ulp do angulo ja e ~1e-4
            // pool novo
            if pos % 4 == 3 {
                let rows: Vec<&[f32]> = (0..3).map(|m| &ring[((pos - 3 + m) & 3) * 128..][..128]).collect();
                let kr: Vec<f32> = ix[512..640].iter().map(|&v| rnd(v)).collect();
                let mean: Vec<f32> = (0..128).map(|d| (((rows[0][d] + rows[1][d]) + rows[2][d]) + kr[d]) * 0.25).collect();
                let want = norm_rope(&mean, &nw[128..], pos - 3);
                let got = &pk2[(nv - 1) * 128..][..128];
                let ep = want.iter().zip(got).map(|(a, &b)| (a - h2f(b) as f64).abs()).fold(0f64, f64::max);
                assert!(ep < 3e-3 + n as f64 * 1.5e-7, "n {n}: pool novo max err {ep}");
            }
            // scores (contra o pk que a GPU usou)
            let mut emax = 0f64;
            for j in 0..nv {
                let k = &pk2[j * 128..][..128];
                let sc_ref: f64 = (0..4).map(|h| (0..128).map(|d| q[h * 128 + d] as f64 * h2f(k[d]) as f64).sum::<f64>().max(0.0)).sum::<f64>() / 128f64.sqrt();
                emax = emax.max((sc_ref - f32::from_bits(sc[j]) as f64).abs() / (1.0 + sc_ref.abs()));
            }
            assert!(emax < 1e-4, "n {n}: score max err rel {emax}");
            // selecao exata sobre as chaves
            let mut idx: Vec<usize> = (0..nv).collect();
            idx.sort_by(|&a, &b| sc[b].cmp(&sc[a]).then(a.cmp(&b)));
            let mut top: Vec<usize> = idx[..nv.min(512)].to_vec();
            top.sort();
            let mut want: Vec<i32> = top.iter().flat_map(|&j| (0..4).map(move |m| (4 * j + m) as i32)).collect();
            want.extend((4 * nv..n).map(|c| c as i32));
            let got: Vec<i32> = (0..32).flat_map(|w| out[w * 72..][..cnt[w] as usize].to_vec()).collect();
            assert_eq!(got.len(), want.len(), "n {n}: tamanho da lista");
            assert!(got == want, "n {n}: lista de celulas difere");
            let ties = sc.iter().filter(|&&k| k == sc[idx[511.min(nv - 1)]]).count();
            eprintln!("n {n}: nv {nv}, {} celulas, q err {eq:.1e}, score err {emax:.1e}, chaves iguais ao limiar {ties}", got.len());
        }
    }

    /// Layout para todo nsm de NSM_MIN a 512 (so CPU): `Layout::check` (router, cabeca e shared cobertos uma vez, router
    /// adiantado dentro de HCD, nenhum SM parado) com o nht do modelo e outros; o zeramento do inicio do token cobre a
    /// regiao uma vez; as fatias dos donos (fixas) cobrem o modelo; 82 da o layout de antes; abaixo de NSM_MIN, nada.
    #[test]
    fn layout_partitions() {
        for nsm in 0..NSM_MIN { assert!(Layout::new(nsm).is_none(), "nsm {nsm}"); }
        for nsm in NSM_MIN..=512 {
            let ly = Layout::new(nsm).unwrap();
            for nht in [248320 / 4, 62081, 4096, 513] { ly.check(nht).unwrap(); }
            assert_eq!(ly.nsh(), (nsm - 64).min(16));
            // zeramento: i = sm * NT + tid, passo nsm * NT, ate (NLAY + 1) * LZ
            let lz = (NLAY + 1) * 13120;
            let mut z = vec![0u8; lz];
            for sm in 0..nsm { for tid in 0..NT { let mut i = sm * NT + tid; while i < lz { z[i] += 1; i += nsm * NT; } } }
            assert!(z.iter().all(|&c| c == 1), "nsm {nsm}: zeramento");
            // tamanhos que crescem com nsm: perfil (nsm x camadas x carimbos) e a grade
            assert_eq!(ly.nsm * (NLAY + 1) * NST * 4, nsm * 41 * 24 * 4);
        }
        // 82 (3090): o layout de antes, 16 aux com um bloco do shared cada (64..79), 80 e 81 so router e cabeca
        let l82 = Layout::new(82).unwrap();
        for sm in 0..82 {
            assert_eq!(l82.router(sm), sm * 257 / 82..(sm + 1) * 257 / 82);
            let b: Vec<usize> = l82.shared(sm).collect();
            assert_eq!(b, if (64..80).contains(&sm) { vec![sm - 64] } else { vec![] }, "sm {sm}");
        }
        // 65: um aux com os 16 blocos; 68 (3080): 4 aux com 4 blocos cada; 170 (5090): 16 com o shared, 90 so router/cabeca
        assert_eq!(Layout::new(65).unwrap().shared(64).count(), 16);
        assert!((64..68).all(|sm| Layout::new(68).unwrap().shared(sm).count() == 4));
        let l170 = Layout::new(170).unwrap();
        assert_eq!((0..170).filter(|&sm| l170.shared(sm).count() > 0).count(), 16);
        // donos (nao dependem de nsm): residuo 64 x 32, experts 8 x 8 x 64 dims, atencao 16 cabecas x 4 x 64 dims,
        // flash-decoding 2 cabecas kv x 32 SMs, indexer 64 x 10 linhas
        let mut r = [0u8; 2048]; let mut ex = [[0u8; 512]; 8]; let mut at = [[0u8; 256]; 16]; let mut fd = [[0u8; 32]; 2]; let mut ix = [0u8; IXR];
        for eb in 0..NWK {
            for i in 0..32 { r[eb * 32 + i] += 1; }
            for d in 0..64 { ex[eb >> 3][(eb & 7) * 64 + d] += 1; at[eb >> 2][(eb & 3) * 64 + d] += 1; }
            let g = eb >> 2; fd[g >> 3][4 * (g & 7) + (eb & 3)] += 1;
            for k in 0..IXR / NWK { ix[eb * (IXR / NWK) + k] += 1; }
        }
        assert!(r.iter().chain(ex.iter().flatten()).chain(at.iter().flatten()).chain(fd.iter().flatten()).chain(ix.iter()).all(|&c| c == 1));
    }

    /// Co-residencia: a 3090 (sm_86) e a 5090 (sm_120) cabem (1 bloco de 512 threads e 95232 B por SM); sem cooperativo,
    /// sem smem opt-in suficiente ou sem registradores, nao.
    #[test]
    fn coresident_limits() {
        // atributos da 3090 / 4090 / 5090: 1536 threads, 64 Ki registradores, 100 KiB de smem por SM, 99 KiB opt-in, 1 KiB reservado
        assert!(coresident(1, 1536, 65536, 102400, 101376, 1024).is_ok());
        assert!(coresident(0, 1536, 65536, 102400, 101376, 1024).is_err());
        assert!(coresident(1, 1536, 65536, 96256, 101376, 1024).is_ok());   // justo: SMEM + reservada
        assert!(coresident(1, 1536, 65536, 65536, 65536, 1024).is_err());   // 64 KiB de smem (sm_75)
        assert!(coresident(1, 1536, 65536, 96255, 101376, 1024).is_err());  // smem por SM 1 B abaixo de SMEM + reservada
        assert!(coresident(1, 1536, 32768, 102400, 101376, 1024).is_err());
        assert!(coresident(1, 256, 65536, 102400, 101376, 1024).is_err());
    }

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

    /// As 16 linhas cruas pela area pinned com dequant na GPU, copiadas antes do lancamento (tabela fria) e com o kernel
    /// rodando (quente), contra o `ple_embd` do host antes do lancamento (`QR_PLE_PRE=1`): mesmos ids e logits bit a bit,
    /// abaixo e acima de S6_MAX_POS (s6_run e s6_run_long). O `warm` da carga pode ligar `hot` no meio da passada fria; o
    /// resultado tem de ser o mesmo de qualquer jeito.
    /// `KING_MODEL=... cargo test --release -p king-model ple_overlap -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn ple_overlap_matches_host() {
        let Some(model) = crate::test_model() else { return };
        let g = king_gguf::Gguf::open(&model).unwrap();
        let n = S6_MAX_POS + 40;
        let mut m = crate::forward::Model::with_path(&g, crate::forward::Mode::Resident, n + 8, true).unwrap();
        if m.mk_level() != 2 { eprintln!("SKIP: sem King Engine nesta GPU"); return; }
        let toks: Vec<u32> = (0..n as u32).map(|i| 100 + i.wrapping_mul(7919) % 150_000).collect();
        let check = |p: usize| p < 24 || p + 24 >= n;
        let mut run = |pre: bool, hot: bool| {
            m.reset().unwrap();
            m.fast.as_ref().unwrap().ple_pre.set(pre);
            m.table.set_hot(hot);
            let mut out = (vec![], vec![]);
            for (p, &t) in toks.iter().enumerate() {
                out.0.push(m.decode(t).unwrap());
                if check(p) { out.1.push(m.logits().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()); }
            }
            out
        };
        let a = run(true, false);
        for (nm, b) in [("antes do lancamento", run(false, false)), ("com o kernel rodando", run(false, true))] {
            assert_eq!(a.0, b.0, "{nm}: ids");
            for (i, (x, y)) in a.1.iter().zip(&b.1).enumerate() { assert!(x == y, "{nm}: logits diferentes na amostra {i}"); }
            eprintln!("linhas {nm}: {n} posicoes, ids iguais; logits iguais bit a bit em {} posicoes", a.1.len());
        }
    }
}
