//! Verificacao de T = 2..8 colunas fora do S6 (Fase V, frente V1; docs/fase-v/v1-esqueleto.md). `QR_VPATH=1` (o padrao) faz
//! `Model::verify` (s6.rs) trocar o `s6_run{T}` por uma sequencia de kernels de varias colunas, camada a camada, e o S6
//! continua sendo o passo T = 1 sobre o mesmo estado.
//!
//! Kernels PROVISORIOS: os do prefill (`Model::pf_layer`: MMQ, `gdn_decode_t`, `pf_fa` / `attn.decode_t`, HC, MoE agrupado)
//! chamados com T colunas. As frentes V0a/b/c os trocam, etapa por etapa, pelos de grade cheia; o encanamento em volta (estado
//! compartilhado, contrato do commit, cabeca) e o que esta aqui e nao muda. O criterio de fidelidade e o relaxado (D1): o
//! argmax pode trocar num quase-empate (`QR_VEPS`); `QR_VERIFY_EXACT=1` fica no S6, bit a bit.
//!
//! Contrato com o resto (o mesmo do `s6_run{T}`, para `spec_commit`, `head_in`, `logits_col`, a cabeca triada e o sorteio da
//! GPU serem os de sempre): depois daqui
//! - KV das T posicoes gravado (posicional: o que for rejeitado e regravado pelo proximo passo);
//! - GDN: S e conv DEPOIS DA COLUNA 0; as entradas das colunas 1 .. T - 1 em `pend` (conv cru, beta e decaimento por camada, nrm
//!   da PLE) e o `s6_commit` as aplica (a <= T - 1) com as contas do T = 1;
//! - historico da PLE: depois da coluna 0 (`PleGpu::inject_par_h`); o resto em `pend`;
//! - anel e pools do QSA: gravados pelo `pf_index` para as T colunas; o `s6_ring` (antes) e o commit os devolvem como no S6, e a
//!   entrada do misturador de cada coluna fica em `acc` (`v1_stash_a`) para o `s6_idx` do commit;
//! - `acc`, coluna j, regiao NLAY: a entrada da cabeca (`v1_head_in`), de onde a cabeca triada (`launch_v`) le;
//! - gancho do DFlash2: o `pf_layer` ja grava o anel dele para as T colunas; `hook_cols` nao faz nada depois deste caminho.
//! Sem CUDA graph por largura nesta etapa: os kernels do prefill recebem a posicao e os tamanhos como argumento (um graph
//! congelaria `pos`). Os kernels da V2 leem a posicao de um descritor no dispositivo e entram no graph (docs/fase-v/v1-esqueleto.md).
use super::*;
use super::prefill::Ws;
use super::s6::{LW, OA, NCMAX};
use crate::gdn::{GdnKernels, GdnState, GdnWeights, gdn_decode_t};
use king_cuda::{DevBuf, Module};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// Seleciona o caminho novo? Padrao 1 (a politica abaixo); `QR_VPATH=0` deixa toda verificacao no S6, `2` forca o novo.
fn vpath_env() -> u8 {
    static F: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *F.get_or_init(|| match std::env::var("QR_VPATH").as_deref() { Ok("0") => 0, Ok("2") => 2, _ => 1 })
}

/// Politica de `QR_VPATH=1`: o caminho novo tem custo fixo alto, so ganha do S6 em larguras grandes (medido q4_0, ms:
/// curto T=6 13.2 contra 13.3, T=8 13.9 contra 15.7; a 29k T>=3 ganha, T=2 empata). T=5 e 7 o S6 nao tem.
/// `QR_VPATH=2` forca o caminho novo em toda largura.
fn vpath_policy(n: usize, ctx: usize) -> bool {
    match vpath_env() { 0 => false, 2 => true, _ => n >= 5 || (n == 4 && ctx >= 8192) || (n == 3 && ctx >= 16384) }
}

/// smem dinamica do attn_part: 4 grupos x 3 estagios x (K e V de 16 celulas, 144 B por linha) + a lista de pools da fatia
const ATTN_SMEM_V: usize = 4 * 3 * 2 * 16 * 144 + 4 * 80 * 4;

pub(super) struct VerK {
    /// cabeca triada da V0e (greedy), criada no primeiro uso
    vhead: RefCell<Option<crate::v0e::VHead>>,
    _m: Module, v0e: crate::v0e::V0e, /// scratch do roteador: lg [8][260], sgate [8], contador `done`
    /// V0b: projecao do indexer (BF16 [640][2048]) das camadas de atencao, um plano por (largura, camada)
    pub(super) ix_part: DevBuf, pub(super) vd: crate::vdense::Vdense, pub(super) ixp: RefCell<HashMap<(usize, usize), crate::vdense::Plan>>,
    /// entrada da PLE das colunas (do host), copiada para o `bb` do workspace so na camada da PLE (as outras o usam)
    ple_stage: DevBuf, rt_lg: DevBuf, rt_sg: DevBuf, rt_done: DevBuf, gdn_pend: Function,
    /// MoE fundido da V0a (`QR_V_MOE=0` volta ao MMQ do prefill): scratch h, shh, y, ysh e os contadores
    moe: crate::vmoe::Vmoe, mo_h: DevBuf, mo_shh: DevBuf, mo_y: DevBuf, mo_ysh: DevBuf, mo_sy: DevBuf, comb: Function, ple_pend: Function, stash: Function, head_in: Function,
    /// Workspace de NCMAX colunas (o do prefill) e o estado GDN de rascunho das colunas 1 .. T - 1.
    ws: Ws, scr: GdnState,
    /// Dentro de `verify_seq` (o `pf_layer` so ve estas pontas nesse caso) e o ultimo `verify` foi por aqui (`hook_cols`).
    on: Cell<bool>, last: Cell<bool>,
    /// `acc` do S6 e o `pend` dele durante o `verify_seq`.
    acc: Cell<u64>, pend: Cell<u64>,
    /// CUDA graph por largura (2 ..= 8): as camadas, a cabeca e a cola `v1_head_in`; posicao e tamanhos no dispositivo.
    graphs: RefCell<HashMap<usize, king_cuda::Graph>>,
    /// V0b nos densos do misturador (`QR_V_DENSE=0` volta ao MMQ): x quantizado (int8 + float2), parciais de K-split e a soma deles
    dq: DevBuf, dqds: DevBuf, dpart: DevBuf, ksum: Function, dnp: RefCell<HashMap<(usize, usize, usize), DPlan>>,
    /// V0c: atencao q4_0 das colunas (`QR_V_ATTN=0` volta ao pf_fa): q f16, lista de pools, parciais das fatias
    /// HC_MIX fundido (`Vdense::hc`, `QR_V_HC=0` volta ao hc_post_norm + pmix): scratch, injects das duas HC da camada, barreira
    hc_xn: DevBuf, hc_xq: DevBuf, hc_xds: DevBuf, hc_li: DevBuf, pub(super) inj_a: DevBuf, pub(super) inj_f: DevBuf, hc_bar: DevBuf, hc_ok: Cell<bool>,
    _va: Module, a_part: Function, a_comb: Function, a_q16: Function, a_sel: Function, a_q: DevBuf, a_sel_b: DevBuf, a_part_b: DevBuf,
}

/// Plano V0b de um grupo de matrizes com o mesmo x: quantizacao de `k` colunas e, por segmento com K-split, (y, linhas, fatias, parciais).
pub(super) struct DPlan { p: crate::vdense::Plan, k: usize, post: Vec<(u64, usize, usize, u64)>, /** onde ficam os planos da 1a matriz e quantos */ res: (u64, usize) }

impl VerK {
    /// A cabeca triada greedy da V0e para as `n` colunas (a saida do HC final em `ws.c`): ids em `out` (int [n]), no lugar de
    /// `s6_hscr_v` + argmax. `m4`/`m1` = planos do S6, `q6` = output.weight repacked. `QR_V_HEAD=0` volta ao S6.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn vhead_run(&self, s: &king_cuda::Stream, nt: usize, nsm: usize, m4: u64, m1: u64, q6: u64, n: usize, out: u64) -> Res<()> {
        if self.vhead.borrow().is_none() { *self.vhead.borrow_mut() = Some(self.v0e.head(nt, nsm).map_err(e)?); }
        let h = self.vhead.borrow();
        let h = h.as_ref().unwrap();
        h.run(s, n, m4, m1, q6, self.ws.head_in(), N_EMBD, 4).map_err(e)?;
        s.copy_dtod_raw(out, h.id_dev().ptr, n * 4).map_err(e)
    }

    fn new(s: &Stream, qsa_ctx: Option<usize>) -> Res<Self> {
        let m = Module::load(king_cuda::cubin::VERIFY).map_err(e)?;
        let f = |n: &str| m.function(n).map_err(e);
        let ksum = f("v2_ksum")?;
        let hc_bar = DevBuf::new(64).map_err(e)?;
        s.memset(&hc_bar, 0).map_err(e)?;
        let va = Module::load(king_cuda::cubin::VATTN).map_err(e)?;
        let (a_part, a_comb, a_q16, a_sel) = (va.function("attn_part").map_err(e)?, va.function("attn_comb16").map_err(e)?, va.function("v2a_q16").map_err(e)?, va.function("v2a_sel").map_err(e)?);
        a_part.set_max_dynamic_smem(ATTN_SMEM_V as u32).map_err(e)?;
        let rt_done = DevBuf::new(64).map_err(e)?;
        s.memset(&rt_done, 0).map_err(e)?;
        let mo_sy = DevBuf::new(crate::vmoe::SYNC_BYTES.next_multiple_of(16)).map_err(e)?;
        s.memset(&mo_sy, 0).map_err(e)?;
        let nsm = king_cuda::Device::new().map_err(e)?.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as u32;
        Ok(Self { vhead: RefCell::new(None), ix_part: DevBuf::new(4 * 8 * 640 * 4).map_err(e)?, vd: crate::vdense::Vdense::new().map_err(e)?, ixp: Default::default(), ple_stage: DevBuf::new(NCMAX * N_EMBD * 4).map_err(e)?, moe: crate::vmoe::Vmoe::new(2 * nsm).map_err(e)?, mo_h: DevBuf::new(crate::vmoe::H_BYTES).map_err(e)?, mo_shh: DevBuf::new(8 * 512 * 4).map_err(e)?,
                  mo_y: DevBuf::new(8 * 2048 * 4).map_err(e)?, mo_ysh: DevBuf::new(8 * 2048 * 4).map_err(e)?, mo_sy, comb: m.function("v2_moe_comb").map_err(e)?,
                  v0e: crate::v0e::V0e::new().map_err(e)?, rt_lg: DevBuf::new(8 * 260 * 4).map_err(e)?, rt_sg: DevBuf::new(64).map_err(e)?, rt_done,
                  gdn_pend: f("v1_gdn_pend")?, ple_pend: f("v1_ple_pend")?, stash: f("v1_stash_a")?, head_in: f("v1_head_in")?, _m: m,
                  ws: Ws::open(NCMAX, qsa_ctx)?, scr: GdnState::new(s).map_err(e)?,
                  on: Cell::new(false), last: Cell::new(false), acc: Cell::new(0), pend: Cell::new(0), graphs: Default::default(),
                  dq: DevBuf::new(8 * 4096).map_err(e)?, dqds: DevBuf::new(8 * 128 * 8).map_err(e)?, dpart: DevBuf::new(8 << 20).map_err(e)?, ksum, dnp: Default::default(),
                  hc_xn: DevBuf::new(8 * 8192 * 4).map_err(e)?, hc_xq: DevBuf::new(8 * 8192).map_err(e)?, hc_xds: DevBuf::new(8 * 256 * 8).map_err(e)?, hc_li: DevBuf::new(8 * 8 * 260 * 4).map_err(e)?,
                  inj_a: DevBuf::new(8 * 4 * 4).map_err(e)?, inj_f: DevBuf::new(8 * 4 * 4).map_err(e)?, hc_bar: hc_bar, hc_ok: Cell::new(false),
                  _va: va, a_part, a_comb, a_q16, a_sel, a_q: DevBuf::new(8 * 4096 * 2).map_err(e)?, a_sel_b: DevBuf::new(8 * 516 * 4).map_err(e)?, a_part_b: DevBuf::new(8 * 2 * 16 * 8 * 264 * 4).map_err(e)? })
    }
    pub(super) fn on(&self) -> bool { self.on.get() }

    /// Roteador das `t` colunas de `x` (f32 [t][2048], `rt` = ffn_gate_inp F32 [257][2048] repacked, a ultima linha e o gate do
    /// shared): `ids` i32 [t][8], `wts` f32 [t][8] e o logit do gate em `sgate()` (f32 [t], stride 1). V0e `route_s`.
    pub(super) fn route(&self, s: &Stream, t: usize, rt: u64, x: u64, ids: u64, wts: u64) -> Res<()> {
        self.v0e.route_s(s, t, 8, rt, rt + (256 * N_EMBD * 4) as u64, x, N_EMBD, self.rt_lg.ptr, ids, wts, self.rt_sg.ptr, self.rt_done.ptr).map_err(e)
    }
    /// MoE roteado + compartilhado das `t` colunas de `x` (f32 [t][2048]) da camada `lw`: `ffn` f32 [t][2048] = soma ponderada dos 8
    /// experts + sigmoide(sgate) * shared. Um kernel persistente da V0a e a cola `v2_moe_comb`.
    pub(super) fn moe(&self, s: &Stream, g: &FMat, d: &FMat, sh_gu: &FMat, sh_down: &FMat, ids: u64, wts: u64, x: u64, t: usize, ffn: u64, comb: bool) -> Res<()> {
        let (gq5, dq5) = (g.ty == GgmlType::Q5K, d.ty == GgmlType::Q5K);
        let (gst, dst) = (crate::vmoe::gu_bytes(gq5), crate::vmoe::dn_bytes(dq5));
        debug_assert!(gst == crate::gemv_fast::packed_len(g.ty, g.rows, g.cols) && dst == crate::gemv_fast::packed_len(d.ty, d.rows, d.cols));
        self.moe.moe(s, gq5, dq5, g.buf.ptr, gst as u64, d.buf.ptr, dst as u64, sh_gu.buf.ptr, sh_down.buf.ptr, ids, wts, x, t,
                     self.mo_h.ptr, self.mo_shh.ptr, self.mo_y.ptr, self.mo_ysh.ptr, self.mo_sy.ptr, 0, 0).map_err(e)?;
        if !comb { return Ok(()); }
        let (mut y, mut ys, mut sg, mut f) = (self.mo_y.ptr, self.mo_ysh.ptr, self.rt_sg.ptr, ffn);
        // SAFETY: v2_moe_comb(const float*, const float*, const float*, float*): grade (8, t) x 256.
        unsafe { s.launch(self.comb, Launch { grid: (8, t as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(y), arg!(ys), arg!(sg), arg!(f)]).map_err(e) }
    }
    pub(super) fn sgate(&self) -> u64 { self.rt_sg.ptr }

    /// Atencao das `t` colunas (V0c): `q` = q_rope f32 [t][4096] (ja rotacionada), `qkv` = [t][9216] (gate), KV q4_0 com rotacao, `cl`/`ncl` do
    /// pf_ix_select; a saida (ja com o gate e a rotacao do V desfeita) em `out` f32 [t][4096].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn(&self, s: &Stream, q: u64, qkv: u64, kc: u64, vc: u64, max_ctx: u32, posp: u64, cl: u64, ncl: u64, out: u64, t: usize) -> Res<()> {
        let (mut q, mut q16, mut sel, mut cl, mut ncl, mut posp) = (q, self.a_q.ptr, self.a_sel_b.ptr, cl, ncl, posp);
        // SAFETY: v2a_q16(const float*, half*) grade t x 256; v2a_sel(const int*, const int*, const unsigned*, int*) grade t x 256.
        unsafe {
            s.launch(self.a_q16, Launch { grid: (t as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(q), arg!(q16)]).map_err(e)?;
            s.launch(self.a_sel, Launch { grid: (t as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(cl), arg!(ncl), arg!(posp), arg!(sel)]).map_err(e)?;
        }
        let (mut kc, mut vc, mut mc, mut sl, mut part) = (kc, vc, max_ctx, 16i32, self.a_part_b.ptr);
        // SAFETY: attn_part(const half*, const uchar*, const uchar*, const int*, const unsigned*, unsigned, int S, float*): grade (16, 2, t) x 256, smem ATTN_SMEM_V.
        unsafe { s.launch(self.a_part, Launch { grid: (16, 2, t as u32), block: (256, 1, 1), smem: ATTN_SMEM_V as u32 }, &mut [arg!(q16), arg!(kc), arg!(vc), arg!(sel), arg!(posp), arg!(mc), arg!(sl), arg!(part)]).map_err(e)?; }
        let (mut qkv, mut out) = (qkv, out);
        // SAFETY: attn_comb16(const float*, const float*, float*): grade (16, t) x 256.
        unsafe { s.launch(self.a_comb, Launch { grid: (16, t as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(part), arg!(qkv), arg!(out)]).map_err(e) }
    }

    /// Prepara (fora da captura) o grupo `grp` da camada `il` para `t` colunas: matrizes `ms` (mesmo x, K = `k`) com saida em `ys` (f32 [t][rows]).
    /// Falso se algum tipo/K nao serve para a V0b.
    pub(super) fn dprep(&self, grp: usize, il: usize, t: usize, ms: &[(&FMat, u64)], k: usize) -> Res<bool> {
        use crate::vdense::Seg;
        if self.dnp.borrow().contains_key(&(t, il, grp)) { return Ok(true); }
        if !ms.iter().all(|(m, _)| m.cols == k && matches!(m.ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)) { return Ok(false); }
        let seg = |m: &FMat, y: u64| Seg { w: m.buf.ptr, ty: m.ty, rows: m.rows, k, x: self.dq.ptr, xds: self.dqds.ptr, xs: k, y, ys: m.rows };
        let mut segs: Vec<Seg> = ms.iter().map(|&(m, y)| seg(m, y)).collect();
        let ks = self.vd.plan(&segs, t, 0).map_err(e)?.ks;
        let (mut post, mut off) = (Vec::new(), 0u64);
        for (i, &(m, y)) in ms.iter().enumerate() {
            if ks[i] > 1 {
                let part = self.dpart.ptr + off;
                off += (ks[i] * 8 * m.rows * 4) as u64;
                if off > self.dpart.bytes as u64 { return Err("dense: parciais do K-split nao cabem".into()); }
                segs[i].y = part;
                post.push((y, m.rows, ks[i], part));
            }
        }
        let p = self.vd.plan(&segs, t, 0).map_err(e)?;
        let res = if ks[0] > 1 { (segs[0].y, ks[0]) } else { (ms[0].1, 1) };
        self.dnp.borrow_mut().insert((t, il, grp), DPlan { p, k, post, res });
        Ok(true)
    }

    /// Roda o grupo preparado por `dprep` sobre `x` (f32 [t][xs]); falso se nao ha plano (cai no MMQ).
    pub(super) fn dense(&self, s: &Stream, grp: usize, il: usize, t: usize, x: u64, xs: usize, quantized: bool, planes: bool) -> Res<bool> {
        let dnp = self.dnp.borrow();
        let Some(d) = dnp.get(&(t, il, grp)) else { return Ok(false) };
        if !quantized { self.vd.quant(s, x, xs, self.dq.ptr, d.k, self.dqds.ptr, d.k, t).map_err(e)?; }
        self.vd.run(s, &d.p).map_err(e)?;
        if !planes { for &(y, rows, ks, part) in &d.post {
            let (mut p, mut yy, mut r, mut k, mut m) = (part, y, rows as i32, ks as i32, t as i32);
            // SAFETY: v2_ksum(const float*, float*, int rows, int ks, int m): grade ceil(rows m / 256) x 256.
            unsafe { s.launch(self.ksum, Launch { grid: ((rows * t).div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(p), arg!(yy), arg!(r), arg!(k), arg!(m)]).map_err(e)?; }
        } }
        Ok(true)
    }
    /// Onde o grupo `grp` deixou a saida da 1a matriz: (ponteiro, planos `[8][rows]`; 1 = ja somada).
    pub(super) fn dres(&self, grp: usize, il: usize, t: usize) -> Option<(u64, usize)> { self.dnp.borrow().get(&(t, il, grp)).map(|d| d.res) }

    pub(super) fn hc_on(&self) -> bool { self.hc_ok.get() }
    pub(super) fn set_hc(&self, on: bool) { self.hc_ok.set(on) }
    /// HC_MIX inteiro (V0b fundido) das `t` colunas: combine da sub-camada anterior `comb` = (y, planos, y2, sgate, inject anterior) (ou nenhum),
    /// norma, down/up, mistura. `r` fica no lugar; `a` f32 e o `a` quantizado (em dq/dqds, no layout do `dense`) saem; o inject novo em `inj`.
    pub(super) fn hc(&self, s: &Stream, t: usize, r: u64, comb: Option<(u64, usize, u64, u64, u64)>, hc: &FHc, a: u64, inj: u64) -> Res<()> {
        let (y, ny, y2, sg, ij) = comb.unwrap_or((0, 0, 0, 0, 0));
        self.vd.hc(s, t, &crate::vdense::Hc { rin: r, rout: r, y, y2, sg, inj_prev: ij, g: hc.norm.ptr, xn: self.hc_xn.ptr, xq: self.hc_xq.ptr, xds: self.hc_xds.ptr, li: self.hc_li.ptr,
            dw: hc.down.buf.ptr, uw: hc.up.buf.ptr, a, aq: self.dq.ptr, ads: self.dqds.ptr, inj, ny: ny as i32, ys: 2048, up_perm: hc.fused as u64 }, self.hc_bar.ptr).map_err(e)
    }
    pub(super) fn mo_parts(&self) -> (u64, u64) { (self.mo_y.ptr, self.mo_ysh.ptr) }

    /// Camada de atencao `il`: a entrada do misturador de cada coluna (`a` f32 [t][2048]) para o acumulador da coluna.
    pub(super) fn stash_a(&self, s: &Stream, il: usize, a: u64, t: usize) -> Res<()> {
        let (mut dst, mut a) = (self.acc.get() + ((il * LW + OA) * 4) as u64, a);
        // SAFETY: v1_stash_a(float*, const float*): grade t x 256; acc tem NCMAX regioes de CW palavras.
        unsafe { s.launch(self.stash, Launch { grid: (t as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(dst), arg!(a)]).map_err(e) }
    }

    /// GDN da camada `il` (as ponteiras de `gdn_decode_t`): a coluna 0 no estado do modelo; as outras `t - 1` num estado de
    /// rascunho (copia do estado depois da coluna 0), que da as saidas delas; as entradas delas vao para `pend` e o
    /// `s6_commit` refaz o estado real com as aceitas. Estado e saidas como o `gdn_decode_t` de T colunas, a menos de nada: sao
    /// as mesmas contas, so em duas chamadas.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(&self, k: &GdnKernels, s: &Stream, il: usize, w: &GdnWeights, st: &GdnState, c: u64, o: u64, qkvz: u64, ba: u64, y: u64, t: usize) -> Res<()> {
        gdn_decode_t(k, s, w, st, c, o, qkvz, ba, y, 1).map_err(e)?;
        if t < 2 { return Ok(()); }
        s.copy_dtod_raw(self.scr.conv.ptr, st.conv.ptr, st.conv.bytes).map_err(e)?;
        s.copy_dtod_raw(self.scr.s.ptr, st.s.ptr, st.s.bytes).map_err(e)?;
        gdn_decode_t(k, s, w, &self.scr, c + 8192 * 4, o + 4096 * 4, qkvz + 12288 * 4, ba + 64 * 4, y + 4096 * 4, t - 1).map_err(e)?;
        let (mut q, mut b, mut p, mut l) = (qkvz, ba, self.pend.get(), il as i32);
        // SAFETY: v1_gdn_pend(const float*, const float*, float*, int): grade (32, t - 1) x 256; ba ja passou pelo gdn_prep_t.
        unsafe { s.launch(self.gdn_pend, Launch { grid: (32, t as u32 - 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(q), arg!(b), arg!(p), arg!(l)]).map_err(e) }
    }
}

impl Model<'_> {
    /// `QR_VPATH=1` e a verificacao de `n` colunas cabe no caminho novo (nao e a bit a bit, sem imagens no estado).
    pub(super) fn vpath(&self, exact: bool, n: usize) -> bool { !exact && self.imgs.is_empty() && (2..=NCMAX).contains(&n) && vpath_policy(n, self.tokens.len()) }

    /// `QR_VPATH=1` esta ligado e a configuracao deixa (o que o `spec_fits` precisa saber antes de qualquer `verify`).
    pub(super) fn vpath_fits(&self, t: usize) -> bool {
        let Some(fw) = self.fast.as_ref() else { return false };
        let exact = self.verify_exact();
        self.vpath(exact, t) && fw.mk_level() == 2 && self.tokens.len() + t <= self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx)
    }

    /// Registra por onde foi o `verify` que comeca (so o `verify_seq` poe a marca; um `verify` do S6 a tira).
    pub(super) fn vpath_mark(&self, vp: bool) { if !vp && let Some(v) = self.fast.as_ref().and_then(|f| f.vk.get()) { v.last.set(false); } }

    /// O ultimo `verify` foi pelo caminho novo (o gancho do DFlash2 ja foi gravado pelo `pf_layer`).
    pub(super) fn vpath_last(&self) -> bool { self.fast.as_ref().and_then(|f| f.vk.get()).is_some_and(|v| v.last.get()) }

    /// As `n` colunas `toks` nas posicoes `pos ..` (as de `self.tokens`, ja com elas): R das colunas em `rn` (embedding), entrada
    /// da PLE `emb` [n][2048] (do host, com o historico de cada coluna), `acc` / `pend` do S6. Deixa o estado como descrito no
    /// topo do arquivo; os logits e a escolha ficam com a cabeca e o `s6_accept` do chamador.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_seq(&self, toks: &[u32], pos: usize, emb: &[f32], rn: u64, acc: u64, pend: u64, qsa: bool) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("verify_seq: sem caminho rapido")?;
        let (s, n) = (&self.s, toks.len());
        if fw.pf.get().is_none() {
            let k = prefill::PfK::new(self.dev.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as usize)?;
            let _ = fw.pf.set(k);
            self.vram_mark("modulos do prefill");
        }
        if fw.vk.get().is_none() {
            let max_ctx = self.kv.iter().flatten().next().ok_or("sem KV")?.max_ctx;
            let k = VerK::new(s, qsa.then_some(max_ctx))?;
            let _ = fw.vk.set(k);
            self.vram_mark("workspace da verificacao fora do S6");
        }
        let vk = fw.vk.get().unwrap();
        let w = &vk.ws;
        vk.acc.set(acc);
        vk.pend.set(pend);
        vk.on.set(true);
        vk.last.set(true);
        let r = (|| -> Res<()> {
            s.copy_dtod_raw(w.r(), rn, n * R_LEN * 4).map_err(e)?;
            s.copy_htod(w.pos(), &(pos..pos + n).map(|p| p as u32).collect::<Vec<_>>()).map_err(e)?;
            s.copy_htod(&vk.ple_stage, emb).map_err(e)?;
            w.prof_start();
            if qsa { self.pf_prep_ix(fw, w, n)?; }
            self.pf_prep_dense(fw, w, n)?;
            let body = || -> Res<()> {
                for il in 0..N_LAYER {
                    if il == self.ple_il {
                        // PLE: key/value como GEMM (o peso sai da DRAM uma vez), a injecao em paralelo nas colunas; o historico
                        // so avanca a coluna 0 (`nh` = 1) e o nrm das outras vai para `pend`
                        s.copy_dtod_raw(w.ple_in().ptr, vk.ple_stage.ptr, n * N_EMBD * 4).map_err(e)?;
                        let (key, value, g) = w.ple_scr();
                        let (pl, ch) = (&self.ple, 4 * N_EMBD);
                        if std::env::var("QR_V_PLE").map_or(true, |x| x != "0") {
                            vk.v0e.ple(s, n, 82, pl.key_w.ptr, pl.val_w.ptr, w.ple_in().ptr, N_EMBD, key, value).map_err(e)?;   // V0e: um lancamento, o peso lido uma vez
                        } else {
                            self.sgemm(true, pl.key_w.ptr, N_EMBD, ch, w.ple_in().ptr, N_EMBD, n, N_EMBD, key, ch)?;
                            self.sgemm(true, pl.val_w.ptr, N_EMBD, N_EMBD, w.ple_in().ptr, N_EMBD, n, N_EMBD, value, N_EMBD)?;
                        }
                        pl.inject_par_h(s, w.r(), key, value, g, n, 1)?;
                        let (mut v, mut gg, mut nc, mut pp) = (value, g, pl.nc.ptr, pend);
                        // SAFETY: v1_ple_pend(const float*, const float*, const float*, float*): grade (32, n - 1) x 256.
                        unsafe { s.launch(vk.ple_pend, Launch { grid: (32, n as u32 - 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(v), arg!(gg), arg!(nc), arg!(pp)]).map_err(e)?; }
                        self.tick(w, 8)?;
                    }
                    self.pf_layer(fw, w, il, n, pos, qsa, 0)?;
                }
                self.pf_head(fw, w, n)?;
                self.tick(w, 9)?;
                let (mut a, mut c) = (acc, w.head_in());
                // SAFETY: v1_head_in(u32*, const float*): grade n x 256; acc tem NCMAX regioes de CW palavras.
                unsafe { s.launch(vk.head_in, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(c)]).map_err(e) }
            };
            // um graph por largura: a posicao vem de `w.pos` e as colunas de `pend`/`acc` ficam nos mesmos enderecos; so com QSA
            // (sem ele a atencao densa usa `pos` do host). `QR_V_GRAPH=0` lanca os kernels direto no stream.
            if qsa && w.prof_off() && std::env::var("QR_V_GRAPH").map_or(true, |x| x != "0") {
                if !vk.graphs.borrow().contains_key(&n) {
                    s.begin_capture().map_err(e)?;
                    let r = body();
                    let g = s.end_capture();
                    r?;
                    vk.graphs.borrow_mut().insert(n, g.map_err(e)?);
                }
                vk.graphs.borrow()[&n].launch(s).map_err(e)
            } else { body() }
        })();
        vk.on.set(false);
        r
    }

    /// QR_PF_PROF=1: o tempo por etapa (s) das verificacoes fora do S6 desde a ultima chamada (a soma de cada categoria
    /// do `pf_layer`, com sync entre elas, entao o total passa do tempo sem o perfil).
    pub fn vpath_prof(&self) -> Vec<(&'static str, f64)> {
        self.fast.as_ref().and_then(|f| f.vk.get()).and_then(|v| v.ws.prof_take()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    /// Os numeros que `verify.cu` copia de `s6.cu` (enum de layout, PD_NC) e as constantes de `s6.rs` batem.
    #[test]
    fn glue_constants_match_s6() {
        let k = format!("{}/../king-cuda/kernels", env!("CARGO_MANIFEST_DIR"));
        let (s6, v) = (std::fs::read_to_string(format!("{k}/s6.cu")).unwrap(), std::fs::read_to_string(format!("{k}/verify.cu")).unwrap());
        let num = |src: &str, name: &str| -> usize {
            let at = src.find(&format!("{name} = ")).unwrap_or_else(|| panic!("{name}"));
            src[at + name.len() + 3..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
        };
        for n in ["OA", "LZ", "LW"] { assert_eq!(num(&s6, n), num(&v, n), "{n}"); }
        assert_eq!(num(&s6, "OA"), super::OA);
        assert_eq!(num(&s6, "LW"), super::LW);
        assert_eq!(num(&s6, "PD_NC"), num(&v, "PD_NC"));
        assert_eq!(num(&v, "PD_NC"), super::NCMAX);
        for l in ["#define PD_CONV(L, j)", "#define PD_BD(L, j)", "#define PD_PLE(j)"] {
            let line = |src: &str| src.lines().find(|x| x.starts_with(l)).unwrap().to_string();
            assert_eq!(line(&s6), line(&v));
        }
    }
}
