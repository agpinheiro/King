//! Prefill em lote: o prompt entra em blocos de T tokens (QR_PREFILL_T, padrao 1024, teto 4096; o king-server sobe para 4096 ou 2048 se a VRAM deixa) em vez de um `decode` por token.
//!
//! Por bloco, camada a camada, o forward de um token (`flayer` do fast.rs) com T colunas:
//! - densos, HC, shared e experts em MMQ (`crate::mmq`, tensor cores int8 portados do llama.cpp; experts em tiles de ate J
//!   pares por expert); `QR_MMQ=0` volta ao `Fast::gemv_t` / `group4`. Roteador F32 em `pf_sgemm_nt`;
//! - GDN: em chunks de 64 tokens (`gdn_chunk_t`, forma WY/UT em tensor cores, portada do QEngine) a partir de 64 tokens no
//!   bloco; abaixo disso `gdn_decode_t` (a recorrencia de T tokens dentro do kernel, bit a bit com o decode);
//! - atencao: `prep_t` grava K/V das T posicoes, depois `pf_fa` (prefill.cu): flash-attention causal com mma f16, um warp por
//!   par de tokens (`QR_PF_FA=0`: `pf_attn`, escalar, um bloco por (cabeca kv, token));
//! - QSA (King Engine com o indexer ligado): k_raw, pools que fecham, anel e, acima de 2048, top-512 pools + cauda por token,
//!   com a mesma conta do s6.cu. O estado do indexer fica como o decode token a token deixaria.
//! A entrada de cada bloco (PLE do host, posicoes, linhas do token_embd) vai de memoria pinned, e a do bloco seguinte e
//! montada enquanto a GPU roda o atual (`QR_PF_AHEAD=0`: so depois do sync).
//! Depois do prefill o decode continua por qualquer caminho: estados GDN, KV, historico da PLE e indexer sao os mesmos.
use super::*;
use crate::gdn::{gdn_chunk_t, gdn_decode_t};
use crate::mmq::Mmq;
use std::time::Instant;

const IXR: usize = 640;
/// Posicoes do rope de um bloco com imagens: [T + 4][4] u32 (t, y, x, 0), a entrada 4 e a coluna 0 (as 3 antes, os membros
/// de um pool do indexer que fecha no bloco).
#[allow(non_snake_case)]
const fn RP_BYTES(t: usize) -> usize { (t + 4) * 16 }
const CLMAX: usize = 4 * 512 + 4;
/// Tokens por grupo de score/selecao do indexer (o buffer de chaves e [TS][ctx / 4]).
const TS: usize = 32;
const ATTN_SMEM: usize = (2 * 32 * 257 + 8 * 256) * 4;
/// pf_fa (prefill.cu): warps por bloco (pares de tokens) e smem dinamica por warp (FA_WARPS, FA_WSMEM).
const FA_WARPS: usize = 1;
const FA_SMEM: usize = FA_WARPS * 2 * 16 * 264 * 2;
/// Atencao do prefill com tensor cores (`pf_fa`)? `QR_PF_FA=0` volta ao `pf_attn` escalar.
/// PLE (key/value) e projecao do indexer como GEMM f32 (`pf_sgemm_bf16`)? `QR_PF_GEMM=0` volta aos matvec por token.
/// Scores do indexer QSA com uma lane por pool (`pf_ix_score_t`, bit a bit igual)? `QR_PF_IXS=0` volta ao `pf_ix_score`.
fn ixs_on() -> bool { std::env::var("QR_PF_IXS").map_or(true, |v| v != "0") }
/// q4_0 do KV dequantizado em half2 no `pf_fa` (bit a bit igual)? `QR_PF_Q4H=0` volta a conta em f32 (bit 8 do kvm).
fn q4h_on() -> bool { std::env::var("QR_PF_Q4H").map_or(true, |v| v != "0") }
fn gemm_on() -> bool { std::env::var("QR_PF_GEMM").map_or(true, |v| v != "0") }
fn fa_on() -> bool { std::env::var("QR_PF_FA").map_or(true, |v| v != "0") }
/// `pf_fa` com um token so (listas do QSA, par misto, token impar) na conta transposta (`fa_one`, 32 mma por tile)?
/// `QR_PF_FA1=0` volta ao `fa_pair` com as 8 linhas repetidas (bit 4 do kvm).
fn fa1_on() -> bool { std::env::var("QR_PF_FA1").map_or(true, |v| v != "0") }
/// GDN em chunks de 64 tokens (`gdn_chunk_t`, WY/UT em tensor cores) a partir de quantos tokens no bloco; abaixo disso, a
/// recorrencia token a token (`gdn_decode_t`, bit a bit com o decode). `QR_PF_GDN=0` desliga, `QR_PF_GDN=n` muda o piso
/// (no minimo 64: o rascunho mora no xn).
fn gdn_chunk_min() -> usize { std::env::var("QR_PF_GDN").ok().and_then(|v| v.parse().ok()).map_or(64, |n: usize| if n == 0 { usize::MAX } else { n.max(64) }) }
/// hc_pre fundido no fim do matmul do hc_up (MMQ Q6_K)? `QR_PF_HCE=0` volta ao gate na memoria + `hc_pre_t`.
/// A projecao do indexer na verificacao fora do S6 pelo GEMV de m colunas da V0b (BF16 direto); `QR_V_IX=0` volta ao sgemm.
fn vdense_ix() -> bool { std::env::var("QR_V_IX").map_or(true, |v| v != "0") }
fn hce_on() -> bool { std::env::var("QR_PF_HCE").map_or(true, |v| v != "0") }
/// `a` quantizado uma vez por token e copiado para as colunas dos pares (o shared reaproveita a quantizacao)? `QR_PF_GQ=0`
/// volta ao `mmq_quant_d4` com gather, que relia o `a` f32 8 vezes (um por par).
fn gq_on() -> bool { std::env::var("QR_PF_GQ").map_or(true, |v| v != "0") }
/// Prompt minimo (tokens) para o prefill pegar as copias por colunas emprestadas (`Model::set_prefill_lend`).
const LEND_MIN: usize = 2048;
const NCAT: usize = 10;
const CATS: [&str; NCAT] = ["hc (mix/norm/post)", "densos (gemv_t)", "GDN recorrencia", "atencao", "indexer QSA", "roteador", "experts", "shared", "PLE", "cabeca/logits"];

pub(super) struct PfK { _m: Module, proj: Function, qk: Function, pool: Function, ring: Function, pool_d: Function, ring_d: Function, score: Function, score_t: Function, select: Function, attn: Function, fa: Function,
    vis_put: Function, group: Function, gather: Function, scatter: Function, sgemm: Function, sgemm_bf: Function, mq: Option<Mmq>,
    /// As duas entradas de bloco do host (`PfIn`), guardadas entre prefills: fixar a memoria custa caro.
    inb: Cell<Option<Box<[PfIn; 2]>>> }

/// Entrada de um bloco montada pelo host em memoria pinned, para a copia nao esperar o stream: PLE [T][2048] f32, posicoes
/// u32, indices i32, sem a tabela na GPU as linhas do token_embd [T][EROW] e, com imagens, as posicoes do rope (`rp`).
/// ~8,5 KiB por coluna.
struct PfIn { t: usize, emb: PinnedBuf, pos: PinnedBuf, tk: PinnedBuf, rows: PinnedBuf, rp: PinnedBuf }
impl PfIn {
    fn new(t: usize) -> Res<Self> {
        let b = |n: usize| PinnedBuf::new(n).map_err(e);
        Ok(Self { t, emb: b(t * 2048 * 4)?, pos: b(t * 4)?, tk: b(t * 4)?, rows: b(t * EROW)?, rp: b(RP_BYTES(t))? })
    }
}
/// A memoria pinned vista como `[T]` (alinhada a pagina; T de 4 bytes).
fn pin_as<T: Copy>(b: &mut PinnedBuf) -> &mut [T] {
    // SAFETY: cuMemHostAlloc devolve memoria alinhada a pagina, de `bytes` bytes, viva enquanto `b`.
    unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast(), b.bytes / std::mem::size_of::<T>()) }
}
/// Monta o bloco seguinte no host enquanto a GPU roda o atual? `QR_PF_AHEAD=0` monta depois do sync, com a GPU parada.
fn ahead_on() -> bool { std::env::var("QR_PF_AHEAD").map_or(true, |v| v != "0") }
impl PfK {
    pub(super) fn new(nsm: usize) -> Res<Self> {
        let m = Module::load(king_cuda::cubin::PREFILL).map_err(e)?;
        let f = |n: &str| m.function(n).map_err(e);
        let attn = f("pf_attn")?;
        attn.set_max_dynamic_smem(ATTN_SMEM as u32).map_err(e)?;
        let mq = if mmq_on() { Some(Mmq::new(nsm).map_err(e)?) } else { None };
        Ok(Self { mq, inb: Cell::new(None), vis_put: f("pf_vis_put")?, fa: f("pf_fa")?, sgemm: f("pf_sgemm_nt")?, sgemm_bf: f("pf_sgemm_bf16")?, group: f("pf_moe_group")?, gather: f("pf_moe_gather")?, scatter: f("pf_moe_scatter")?, proj: f("pf_ix_proj")?, qk: f("pf_ix_qk")?, pool: f("pf_ix_pool")?, ring: f("pf_ix_ring")?, pool_d: f("pf_ix_pool_d")?, ring_d: f("pf_ix_ring_d")?, score: f("pf_ix_score")?, score_t: f("pf_ix_score_t")?, select: f("pf_ix_select")?, attn, _m: m })
    }
}

/// MMQ (tensor cores int8, kernels/mmq.cu) nos matmuls do prefill? `QR_MMQ=0` volta ao `gemv_t`.
fn mmq_on() -> bool { std::env::var("QR_MMQ").map_or(true, |v| v != "0") }
/// Maior K dos matmuls densos do prefill (hc_down: 8192) e teto das parciais do split-K (floats).
const MMQ_KMAX: usize = R_LEN;
const MMQ_TMP: usize = 4 << 20;
/// Colunas por tile de expert no MMQ (largura J dos kernels IQ4_XS/Q4_K): ~2x a media de pares por expert, de 16 a 64.
/// O custo de um tile e quase todo a conversao do peso para int8 na smem, entao colunas vazias saem baratas e o que
/// conta e um tile por expert; J = 128 perde nos mma com 1024 colunas no bloco, mas com 2048 e 4096 (64 e 128 pares por expert) ganha ~2 %. `QR_MOE_G` = 16, 32, 64 ou 128 fixa.
fn moe_g(npair: usize) -> usize {
    let auto = match npair / N_EXPERT { 0..=8 => 16, 9..=16 => 32, 17..=47 => 64, _ => 128 };
    std::env::var("QR_MOE_G").ok().and_then(|v| v.parse().ok()).filter(|g| matches!(g, 16 | 32 | 64 | 128)).unwrap_or(auto)
}

/// Buffers de um bloco de T tokens (f32 salvo indicado). `big` [T][20480] e `bb` [T][8192] sao reaproveitados por fase:
/// big = qkvz | qkv ; (conv | q_normed+q_rope | gate do hc nao fundido), depois saida dos experts, e key/value da PLE;
/// bb = saida do delta | entrada do ssm_out (ou pregate | gated), depois gate;up dos experts, e o ple_embd.
/// GDN em chunks: o rascunho (`gdn::chunk_scratch`) mora em xn (T, A) e logits_r (b, gamma), livres entre o
/// hc_pre e o hc_post_norm (cabe com T >= 64: 8 KiB e 392 B por token de T arredondado para 64).
pub(super) struct Ws {
    t: usize,
    r: DevBuf, xn: DevBuf, li: DevBuf, lo: DevBuf, inj: DevBuf, a: DevBuf,
    /// Escala da norma [T][4] que o post_norm grava no lugar do xn quando o hc_up fundido refaz o xn do R (`hck`).
    hk: DevBuf, y: DevBuf, big: DevBuf, bb: DevBuf, ba: DevBuf, kn: DevBuf,
    logits_r: DevBuf, ids: DevBuf, wts: DevBuf, sgu: DevBuf, sh: DevBuf, moe: DevBuf, ffn: DevBuf, c: DevBuf, toks: DevBuf, pos: DevBuf,
    /// Linhas do `token_embd` do bloco, quando a tabela inteira nao esta na GPU (`FastW::tbl`).
    rows: DevBuf,
    lg: DevBuf, out: DevBuf,
    /// Posicoes do rope com imagens (`RP_BYTES`).
    rp: DevBuf,
    /// MMQ: ativacao quantizada (block_q8_1_mmq, K ate MMQ_KMAX) e parciais do split-K.
    mmq: Option<(DevBuf, DevBuf)>,
    /// Experts em MMQ (`Mmq::group`): gid e gcl [G], gcol [8T], ng [1], y do gate-up [2048 x 8T], Y gate;up [8T][1024],
    /// y do down [512 x 8T], com G = max_tiles(8T, 16) tiles no maximo.
    mgrp: Option<[DevBuf; 7]>,
    /// QSA: IX [T][640], qi [T][512], kr [T][128], chaves u32 [TS][scs], celulas i32 [T][CLMAX], ncl i32 [T].
    ix: Option<(DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, DevBuf, usize)>,
    /// Experts agrupados (QR_PF_GROUP != 0): gid [G], gcol [4G], ng [1], X [4G][2048] (entrada do gate-up e saida do down),
    /// Y [4G][1024] (gate;up), com G = 2T + 256 grupos no maximo.
    grp: Option<(DevBuf, DevBuf, DevBuf, DevBuf, DevBuf)>,
    prof: Option<RefCell<([f64; NCAT], Instant)>>,
}
impl Ws {
    /// Workspace de `t` colunas. Com `lent` (as copias por colunas do King Engine, `S6::lend`) a arena usa essa memoria antes
    /// de pedir regioes ao driver (`need`).
    fn new(t: usize, qsa_ctx: Option<usize>, lent: Option<(u64, usize)>) -> Res<Self> {
        // ~40 buffers que caem juntos: numa arena, a regiao inteira volta ao driver no drop
        let arena = king_cuda::Arena::open();
        if let Some((base, n)) = lent { arena.lend(base, n); }
        // do maior para o menor (os grandes no emprestimo, os pequenos dividem regioes), entregues na ordem de `sizes`
        let sz = Self::sizes(t, qsa_ctx);
        let mut bufs: Vec<Option<DevBuf>> = (0..sz.len()).map(|_| None).collect();
        for i in Self::order(&sz) { bufs[i] = Some(DevBuf::new(sz[i]).map_err(e)?); }
        let mut it = bufs.into_iter().map(Option::unwrap);
        let mut nb = move || it.next().expect("Ws::sizes");
        let (grp, mmq, moe) = Self::cfg();
        let ix = qsa_ctx.map(|ctx| (nb(), nb(), nb(), nb(), nb(), nb(), ctx.div_ceil(4)));
        let mmq = mmq.then(|| (nb(), nb()));
        let mgrp = moe.then(|| [nb(), nb(), nb(), nb(), nb(), nb(), nb()]);
        let grp = (grp && !moe).then(|| (nb(), nb(), nb(), nb(), nb()));
        let w = Self { mmq, mgrp, grp, t, r: nb(), xn: nb(), li: nb(), lo: nb(), inj: nb(), hk: nb(), a: nb(), y: nb(), big: nb(), bb: nb(), ba: nb(), kn: nb(),
            logits_r: nb(), ids: nb(), wts: nb(), sgu: nb(), sh: nb(), moe: nb(), ffn: nb(), c: nb(), toks: nb(), pos: nb(), rows: nb(), lg: nb(), out: nb(), rp: nb(), ix,
            prof: std::env::var("QR_PF_PROF").is_ok_and(|v| v == "1").then(|| RefCell::new(([0.0; NCAT], Instant::now()))) };
        debug_assert_eq!(w.bytes(), sz.iter().sum::<usize>());
        Ok(w)
    }
    /// (experts agrupados, MMQ, experts em MMQ): QR_PF_GROUP, QR_MMQ, QR_MMQ_MOE.
    fn cfg() -> (bool, bool, bool) {
        let grp = std::env::var("QR_PF_GROUP").map_or(true, |v| v != "0");
        let mmq = mmq_on();
        (grp, mmq, mmq && grp && std::env::var("QR_MMQ_MOE").map_or(true, |v| v != "0"))
    }
    /// Bytes de cada buffer de `new(t, qsa_ctx)`, na ordem dos campos: ix, mmq, mgrp | grp, depois r .. out.
    fn sizes(t: usize, qsa_ctx: Option<usize>) -> Vec<usize> {
        let (grp, mmq, moe) = Self::cfg();
        let mut v = vec![];
        if let Some(ctx) = qsa_ctx { v.extend([t * IXR, t * 512, t * 128, TS * ctx.div_ceil(4), t * CLMAX, t].map(|n| 4 * n)); }
        if mmq { v.extend([crate::mmq::y_bytes(MMQ_KMAX, t), 4 * MMQ_TMP]); }
        if moe {
            let np = t * N_USED;
            let mg = crate::mmq::max_tiles(np, 16);
            v.extend([4 * mg, 4 * mg, 4 * np, 4, crate::mmq::y_bytes(N_EMBD, np), 4 * np * 2 * N_FF, crate::mmq::y_bytes(N_FF, np)]);
        } else if grp {
            let g = 2 * t + N_EXPERT;
            v.extend([g, 4 * g, 1, 4 * g * N_EMBD, 4 * g * 2 * N_FF].map(|n| 4 * n));
        }
        v.extend([t * R_LEN, t * R_LEN, t * 260, t * 256, t * 4, t * 4, t * N_EMBD, t * N_EMBD, t * 20480, t * 8192, t * 64, t * 512,
                  t * N_ROUTER, t * N_USED, t * N_USED, t * 2 * N_FF, t * N_EMBD, t * N_EMBD, t * N_EMBD, t * N_EMBD, t, t].map(|n| 4 * n));
        v.extend([t * EROW, 4 * 4 * 248320, 4 * 4, RP_BYTES(t)]);
        v
    }
    /// Ordem de alocacao: do maior para o menor (estavel).
    fn order(sz: &[usize]) -> Vec<usize> {
        let mut o: Vec<usize> = (0..sz.len()).collect();
        o.sort_by_key(|&i| std::cmp::Reverse(sz[i]));
        o
    }
    /// Bytes que `new(t, qsa_ctx)` pede, sem alocar (o teste `ws_plan_matches` confere com `bytes`).
    fn plan(t: usize, qsa_ctx: Option<usize>) -> usize { Self::sizes(t, qsa_ctx).iter().sum() }
    /// VRAM que `new(t, qsa_ctx, lent)` pede ao driver (regioes da arena), com `lent` bytes emprestados.
    fn need(t: usize, qsa_ctx: Option<usize>, lent: usize) -> usize {
        let sz = Self::sizes(t, qsa_ctx);
        king_cuda::arena_need(&Self::order(&sz).into_iter().map(|i| sz[i]).collect::<Vec<_>>(), lent)
    }
    fn bytes(&self) -> usize {
        let mut n = [&self.r, &self.xn, &self.li, &self.lo, &self.inj, &self.hk, &self.a, &self.y, &self.big, &self.bb, &self.ba, &self.kn, &self.logits_r, &self.ids,
            &self.wts, &self.sgu, &self.sh, &self.moe, &self.ffn, &self.c, &self.toks, &self.pos, &self.rows, &self.lg, &self.out, &self.rp].iter().map(|b| b.bytes).sum::<usize>();
        if let Some((a, b, c, d, f, g, _)) = &self.ix { n += a.bytes + b.bytes + c.bytes + d.bytes + f.bytes + g.bytes; }
        if let Some((a, b, c, d, f)) = &self.grp { n += a.bytes + b.bytes + c.bytes + d.bytes + f.bytes; }
        if let Some((a, b)) = &self.mmq { n += a.bytes + b.bytes; }
        if let Some(m) = &self.mgrp { n += m.iter().map(|b| b.bytes).sum::<usize>(); }
        n
    }
    fn at(b: &DevBuf, floats: usize) -> u64 { b.ptr + (floats * 4) as u64 }
}

/// Estatisticas do ultimo prefill.
#[derive(Clone, Debug, Default)]
pub struct PrefillStats { pub tokens: usize, pub chunk: usize, pub secs: f64, pub ws_bytes: usize, pub prof: Vec<(&'static str, f64)>,
    /// Segundos do host montando os blocos (PLE, linhas do token_embd). Com `QR_PF_AHEAD` (padrao) so o primeiro bloco deixa
    /// a GPU esperando; os outros sao montados enquanto ela roda o anterior.
    pub host: f64 }

impl<'g> Model<'g> {
    /// Bytes do workspace de um prefill de `t` colunas (sem a sobra da arena, < 32 MiB). Depois do primeiro prefill, que
    /// monta o King Engine e define se o indexer QSA entra.
    pub fn prefill_ws_bytes(&self, t: usize) -> Option<usize> {
        let fw = self.fast.as_ref()?;
        let qsa = fw.s6.get().is_some_and(|k| k.qsa);
        let max_ctx = self.kv.iter().flatten().next()?.max_ctx;
        Some(Ws::plan(t.clamp(1, PREFILL_T_MAX), qsa.then_some(max_ctx)))
    }

    /// Blocos de prefill acima de `own` colunas (ate `prefill_t`) usam as copias por colunas do King Engine como workspace
    /// (`prefill_ws_lent`), em prompts de 2048 tokens ou mais; nos outros o bloco fica em `own`. 0 desliga.
    /// Com `own` > 0 e o King Engine montado, ja monta o espelho em RAM pinned das copias (~1 s, senao no primeiro prompt longo).
    pub fn set_prefill_lend(&self, own: usize) -> Res<()> {
        self.pf_lend.set(own);
        if own > 0 { if let Some(k) = self.fast.as_ref().and_then(|f| f.s6.get()) { k.mirror(&self.s)?; } }
        Ok(())
    }

    /// Bytes das copias por colunas do King Engine (o que `prefill_ws_lent` empresta); 0 sem ele montado.
    pub fn prefill_lend_bytes(&self) -> usize { self.fast.as_ref().and_then(|f| f.s6.get()).map_or(0, |k| k.lend_bytes()) }

    /// Empresta as copias por colunas do King Engine (base, bytes) a um uso curto fora do prefill (o encoder de imagens), que
    /// termina antes do proximo uso do modelo: o proximo decode as restaura do espelho (~25 ms; o espelho, na primeira vez,
    /// ~1 s e os mesmos bytes de RAM pinned). None sem o King Engine montado.
    pub fn lend_cols(&mut self) -> Res<Option<(u64, usize)>> {
        self.spec_settle()?;
        let Some(fw) = self.fast.as_ref() else { return Ok(None) };
        let Some(k) = fw.s6.get().filter(|_| fw.mk == 2) else { return Ok(None) };
        if fw.pending() { return Ok(None); }
        self.s.sync().map_err(e)?;
        Ok(Some(k.lend(&self.s)?))
    }

    /// VRAM que o workspace de `t` colunas pede ao driver com as copias por colunas do King Engine emprestadas (`S6::lend`,
    /// ~560 MiB que so o decode le, restauradas de um espelho em RAM pinned antes do proximo token). None sem o King
    /// Engine montado.
    pub fn prefill_ws_lent(&self, t: usize) -> Option<usize> {
        let fw = self.fast.as_ref()?;
        let k = fw.s6.get().filter(|_| fw.mk == 2)?;
        let max_ctx = self.kv.iter().flatten().next()?.max_ctx;
        Some(Ws::need(t.clamp(1, PREFILL_T_MAX), k.qsa.then_some(max_ctx), k.lend_bytes()))
    }

    /// Liga o prefill em lote? (caminho rapido e `QR_PREFILL` != 0)
    pub fn prefill_on(&self) -> bool { self.fast.is_some() && std::env::var("QR_PREFILL").map_or(true, |v| v != "0") }

    /// Consome `toks` nas posicoes `tokens.len()..` em blocos e devolve o argmax depois do ultimo (como o ultimo `decode`);
    /// `logits()` fica com os logits do ultimo. Para cada posicao absoluta p >= `from`, `sink(p, logits)` recebe os logits
    /// depois do token p (ordem crescente). Com `from = None`, `sink(n, &[])` no fim de cada bloco, com `n` tokens ja no
    /// estado (progresso); um erro do sink para ali, com o estado inteiro ate `n`.
    pub fn prefill(&mut self, toks: &[u32], from: Option<usize>, sink: &mut dyn FnMut(usize, &[f32]) -> Res<()>) -> Res<(u32, PrefillStats)> {
        self.prefill_img(toks, &[], from, sink)
    }

    /// Como `prefill`, com imagens: as celulas de cada `ImgCols` (de `toks` ou ja no estado, se a imagem continua um prefill
    /// interrompido) recebem as linhas `emb` do encoder no lugar do token_embd, e o rope de tudo passa a M-RoPE (`ImgSpan`).
    /// As imagens ficam no estado (`imgs`) ate o `reset` / `restore_state`; as que comecam depois do que entrou sao largadas.
    pub fn prefill_img(&mut self, toks: &[u32], imgs: &[ImgCols], from: Option<usize>, sink: &mut dyn FnMut(usize, &[f32]) -> Res<()>) -> Res<(u32, PrefillStats)> {
        self.prefill_with(toks, imgs, from, &mut |_, n, l| sink(n, l))
    }

    /// Como `prefill_img`, com o modelo no `sink`: no fim de cada bloco (`from = None`) o estado esta inteiro ate `n` e da
    /// para guardar um retrato dele (`save_state_to`).
    pub fn prefill_with(&mut self, toks: &[u32], imgs: &[ImgCols], from: Option<usize>, sink: &mut dyn FnMut(&Self, usize, &[f32]) -> Res<()>) -> Res<(u32, PrefillStats)> {
        if toks.is_empty() { return Err("prefill vazio".into()); }
        let end = self.tokens.len() + toks.len();
        for im in imgs {
            let sp = &im.span;
            if sp.nx == 0 || sp.ny == 0 || sp.cell0 + sp.nx * sp.ny > end { return Err(format!("imagem {}x{} na celula {} fora do prompt ({end})", sp.nx, sp.ny, sp.cell0)); }
            match self.imgs.iter().find(|o| o.cell0 + o.nx * o.ny > sp.cell0 && sp.cell0 + sp.nx * sp.ny > o.cell0) {
                Some(o) if o == sp => {}
                Some(_) => return Err(format!("imagem na celula {} sobrepoe outra", sp.cell0)),
                None if sp.cell0 + sp.nx * sp.ny <= self.tokens.len() => return Err(format!("imagem na celula {} ja inteira no estado sem estar nele", sp.cell0)),
                None => { self.imgs.push(*sp); self.imgs.sort_by_key(|o| o.cell0); }
            }
        }
        let r = self.prefill_in(toks, imgs, from, sink);
        let n = self.tokens.len();
        self.imgs.retain(|o| o.cell0 < n);
        self.rope_push()?;
        r
    }

    fn prefill_in(&mut self, toks: &[u32], imgs: &[ImgCols], from: Option<usize>, sink: &mut dyn FnMut(&Self, usize, &[f32]) -> Res<()>) -> Res<(u32, PrefillStats)> {
        self.spec_settle()?;
        let t0 = Instant::now();
        self.head_stale.set(false);   // os logits que ficam sao os do prefill (cabeca cheia)
        let fw = self.fast.as_ref().ok_or("prefill so no caminho rapido")?;
        if fw.pending() { return Err("prefill com decode_chain pendente".into()); }
        let kv0 = self.kv.iter().flatten().next().ok_or("sem KV")?;
        let max_ctx = kv0.max_ctx;
        if self.tokens.len() + toks.len() > max_ctx { return Err(format!("prefill: {} + {} tokens passa do KV ({max_ctx})", self.tokens.len(), toks.len())); }
        if fw.pf.get().is_none() { let k = PfK::new(self.dev.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as usize)?; let _ = fw.pf.set(k); self.vram_mark("modulos do prefill"); }
        // QSA: o mesmo S6 que o decode vai usar (montado agora, se ainda nao foi), para o indexer ficar em dia
        let qsa = if fw.mk == 2 {
            if fw.s6.get().is_none() { let k = self.s6_build(fw)?; let _ = fw.s6.set(k); }
            fw.s6.get().unwrap().qsa
        } else { false };
        // blocos acima de `pf_lend` colunas so com as copias por colunas emprestadas, e so em prompts longos (a volta delas
        // custa ~25 ms antes do proximo token)
        // (QR_PF_LEND=n no lugar do `set_prefill_lend`, lido a cada prefill)
        let own = std::env::var("QR_PF_LEND").ok().and_then(|v| v.parse().ok()).unwrap_or(self.pf_lend.get());
        let mut t = self.pf_t.get().min(toks.len());
        let k6 = fw.s6.get().filter(|_| fw.mk == 2);
        let lend = own > 0 && t > own && toks.len() >= LEND_MIN && k6.is_some();
        if own > 0 && t > own && !lend { t = own; }
        let lent = if lend { Some(k6.unwrap().lend(&self.s)?) } else { None };
        let w = Ws::new(t, qsa.then_some(max_ctx), lent)?;
        self.vram_mark(&format!("workspace do prefill (T = {})", w.t));
        let mut last = 0u32;
        let (n0, ahead) = (self.tokens.len(), ahead_on());
        // entradas do host: as do ultimo prefill, se cabem
        let cap = w.t.max(self.pf_t.get().min(PREFILL_T_MAX));
        let mut ins = match fw.pf.get().unwrap().inb.take() {
            Some(b) if b[0].t >= w.t => b,
            _ => Box::new([PfIn::new(cap)?, PfIn::new(cap)?]),
        };
        let th = Instant::now();
        self.pf_stage(toks, n0, 0, w.t.min(toks.len()), &mut ins[0])?;
        let mut host = th.elapsed().as_secs_f64();
        let (mut p, mut cur) = (0, 0);
        while p < toks.len() {
            let t = w.t.min(toks.len() - p);
            let (pos0, np) = (self.tokens.len(), p + t);
            debug_assert_eq!(pos0, n0 + p);
            self.tokens.extend_from_slice(&toks[p..np]);
            let fw = self.fast.as_ref().unwrap();
            let (s, inb) = (&self.s, &ins[cur]);
            s.copy_htod(&w.pos, &inb.pos.as_slice()[..t * 4]).map_err(e)?;
            s.copy_htod(&w.toks, &inb.tk.as_slice()[..t * 4]).map_err(e)?;
            // com imagens no estado, o rope de todas as colunas sai da tabela (M-RoPE; o texto depois de uma imagem anda menos)
            let rp = if self.imgs.is_empty() { 0 } else { s.copy_htod(&w.rp, &inb.rp.as_slice()[..RP_BYTES(t)]).map_err(e)?; w.rp.ptr + 64 };
            {
                // sem a tabela na GPU: as t linhas do bloco vao para `w.rows`, e o indice i le a linha i
                let (tb, v) = match &fw.tbl {
                    Some(tb) => (tb.ptr, fw.vocab),
                    None => { s.copy_htod(&w.rows, &inb.rows.as_slice()[..t * EROW]).map_err(e)?; (w.rows.ptr, t) }
                };
                let (mut tb, mut tkp, mut v, mut r) = (tb, w.toks.ptr, v as i32, w.r.ptr);
                // SAFETY: embed_q5k_t(const uchar*, const int*, int, float*): coluna = gridDim.y, R_LEN por coluna.
                unsafe { s.launch(self.embed_t, Launch { grid: (8, t as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(tb), arg!(tkp), arg!(v), arg!(r)]).map_err(e)?; }
            }
            // celulas de imagem: as linhas do encoder no lugar do token_embd
            for im in imgs {
                let (a, b) = (im.span.cell0.max(pos0), (im.span.cell0 + im.span.nx * im.span.ny).min(pos0 + t));
                if a >= b { continue; }
                let (mut r, mut x) = (Ws::at(&w.r, (a - pos0) * R_LEN), im.emb + ((a - im.span.cell0) * N_EMBD * 4) as u64);
                // SAFETY: pf_vis_put(float* R, const float* emb): coluna = blockIdx.x, R_LEN por coluna de R, N_EMBD por linha.
                unsafe { s.launch(fw.pf.get().unwrap().vis_put, Launch { grid: ((b - a) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(r), arg!(x)]).map_err(e)?; }
            }
            for il in 0..N_LAYER {
                if il == self.ple_il {
                    s.copy_htod(&w.bb, &inb.emb.as_slice()[..t * 2048 * 4]).map_err(e)?;
                    let (key, value) = (w.big.ptr, Ws::at(&w.big, w.t * 8192));
                    if gemm_on() {
                        // key/value da PLE (BF16) como GEMM em f32: o peso sai da DRAM uma vez por bloco, nao por token
                        let (pl, ch) = (&self.ple, 4 * N_EMBD);
                        self.sgemm(true, pl.key_w.ptr, N_EMBD, ch, w.bb.ptr, N_EMBD, t, N_EMBD, key, ch)?;
                        self.sgemm(true, pl.val_w.ptr, N_EMBD, N_EMBD, w.bb.ptr, N_EMBD, t, N_EMBD, value, N_EMBD)?;
                        pl.inject_par(s, w.r.ptr, key, value, Ws::at(&w.big, w.t * 18432), t)?;
                    } else { self.ple.step_t(s, w.r.ptr, w.bb.ptr, key, value, t)?; }
                    self.tick(&w, 8)?;
                }
                self.pf_layer(fw, &w, il, t, pos0, qsa, rp)?;
            }
            self.pmix(fw, &w, &fw.head_hc, t, true, w.c.ptr, self.hcq(fw, &w, &fw.head_hc.down) != 0)?;
            // o bloco seguinte e montado na outra entrada enquanto a GPU roda este (a outra ficou livre no sync do anterior)
            let tn = w.t.min(toks.len() - np);
            if ahead && tn > 0 {
                s.query().map_err(e)?;   // tira do lote do WDDM o que foi enfileirado: a GPU comeca ja
                let th = Instant::now();
                self.pf_stage(toks, n0, np, tn, &mut ins[cur ^ 1])?;
                host += th.elapsed().as_secs_f64();
            }
            // logits pedidos (em grupos de 4 colunas) e o do ultimo token
            let (rows, hc) = (fw.head_out.rows, &fw.head_out);
            if let Some(f) = from {
                let mut i = f.saturating_sub(pos0);
                while i < t {
                    let n = 4.min(t - i);
                    fw.fast.gemv_t(s, hc.ty, hc.buf.ptr, Ws::at(&w.c, i * N_EMBD), N_EMBD, w.lg.ptr, rows, hc.cols, n).map_err(e)?;
                    let v = crate::download(s, &w.lg, n * rows).map_err(e)?;
                    for j in 0..n { sink(self, pos0 + i + j, &v[j * rows..][..rows])?; }
                    i += n;
                }
                self.tick(&w, 9)?;
            }
            p = np;
            if p == toks.len() {
                fw.fast.gemv_t(s, hc.ty, hc.buf.ptr, Ws::at(&w.c, (t - 1) * N_EMBD), N_EMBD, self.b.logits.ptr, rows, hc.cols, 1).map_err(e)?;
                let (mut x, mut nn, mut pv, mut pi, mut cnt, mut o) = (self.b.logits.ptr, rows as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, w.out.ptr);
                // SAFETY: argmax_mb_t(const float*, int, float*, int*, unsigned*, int*), uma coluna.
                unsafe { s.launch(self.argmax_mb_t, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(nn), arg!(pv), arg!(pi), arg!(cnt), arg!(o)]).map_err(e)?; }
                let mut id = [0i32];
                s.copy_dtoh(&mut id, &w.out).map_err(e)?;
                s.sync().map_err(e)?;
                last = id[0] as u32;
                self.tick(&w, 9)?;
            } else { s.sync().map_err(e)?; }
            if !ahead && tn > 0 {
                let th = Instant::now();
                self.pf_stage(toks, n0, np, tn, &mut ins[cur ^ 1])?;
                host += th.elapsed().as_secs_f64();
            }
            cur ^= 1;
            if from.is_none() { sink(self, self.tokens.len(), &[])?; }
        }
        self.fast.as_ref().unwrap().pf.get().unwrap().inb.set(Some(ins));
        let st = PrefillStats { tokens: toks.len(), chunk: w.t, secs: t0.elapsed().as_secs_f64(), ws_bytes: w.bytes(), host,
                                prof: w.prof.as_ref().map_or(vec![], |p| CATS.iter().copied().zip(p.borrow().0.iter().copied()).collect()) };
        Ok((last, st))
    }

    /// Monta em `inb` a entrada dos tokens `toks[p..p + t]`, nas posicoes `n0 + p..`: PLE, posicoes, indices e linhas do
    /// token_embd. O historico da PLE (dois tokens antes) sai de `self.tokens[..n0]` e de `toks`, entao vale para um bloco
    /// que ainda nao entrou em `self.tokens`.
    fn pf_stage(&self, toks: &[u32], n0: usize, p: usize, t: usize, inb: &mut PfIn) -> Res<()> {
        let fw = self.fast.as_ref().unwrap();
        assert!(t <= inb.t && p + t <= toks.len() && n0 <= self.tokens.len());
        let (hist, table, hash) = (&self.tokens[..n0], &self.table, &self.hash);
        let at = move |g: usize| if g < n0 { hist[g] } else { toks[g - n0] };
        // ~8 us por token (hash, prefetch das 16 linhas, dequant): em ate 8 threads, de 64 tokens no minimo cada
        let per = t.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)).max(64);
        std::thread::scope(|sc| {
            let hs: Vec<_> = pin_as::<f32>(&mut inb.emb)[..t * 2048].chunks_mut(per * 2048).enumerate().map(|(c, ch)| sc.spawn(move || -> Res<()> {
                for (i, o) in ch.chunks_exact_mut(2048).enumerate() {
                    let j = c * per + i;
                    let g = n0 + p + j;
                    let prev: Vec<Option<u32>> = (1..3).map(|k| g.checked_sub(k).map(at)).collect();
                    o.copy_from_slice(&table.gather(&hash.rows(toks[p + j], &prev))?);
                }
                Ok(())
            })).collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| "pf_stage: thread da PLE".to_string())?)
        })?;
        for (j, x) in pin_as::<u32>(&mut inb.pos)[..t].iter_mut().enumerate() { *x = (n0 + p + j) as u32; }
        if !self.imgs.is_empty() {
            for (j, x) in pin_as::<[u32; 4]>(&mut inb.rp)[..t + 4].iter_mut().enumerate() {
                *x = match (n0 + p + j).checked_sub(4) { Some(c) => { let [a, b, d] = rope3(&self.imgs, c); [a, b, d, 0] } None => [0; 4] };
            }
        }
        let tk = pin_as::<i32>(&mut inb.tk);
        match &fw.tbl {
            Some(_) => for j in 0..t { tk[j] = toks[p + j] as i32; },
            None => {
                let raw = self.te.raw().map_or(&[][..], |r| r.0);
                let rows = &mut inb.rows.as_mut_slice()[..t * EROW];
                for (j, o) in rows.chunks_exact_mut(EROW).enumerate() {
                    let x = toks[p + j] as usize;
                    let x = if x < fw.vocab { x } else { 0 };
                    o.copy_from_slice(&raw[x * EROW..(x + 1) * EROW]);
                    tk[j] = j as i32;
                }
            }
        }
        Ok(())
    }

    /// QR_PF_PROF=1: sincroniza e soma o tempo desde o ultimo `tick` na categoria `cat`.
    pub(super) fn tick(&self, w: &Ws, cat: usize) -> Res<()> {
        if let Some(p) = &w.prof {
            self.s.sync().map_err(e)?;
            let mut p = p.borrow_mut();
            let now = Instant::now();
            p.0[cat] += (now - p.1).as_secs_f64();
            p.1 = now;
        }
        Ok(())
    }

    /// `y[n*ldy + m] = sum_k W[m][k] x[n*ldx + k]` (m < rows, n < t, k < cols) em f32: `pf_sgemm_nt` (W F32) ou `pf_sgemm_bf16`.
    pub(super) fn sgemm(&self, bf: bool, wp: u64, ldw: usize, rows: usize, x: u64, ldx: usize, t: usize, cols: usize, y: u64, ldy: usize) -> Res<()> {
        let k = self.fast.as_ref().unwrap().pf.get().unwrap();
        if cols % 16 != 0 || ldx % 4 != 0 || ldw % 4 != 0 { return Err("sgemm: cols % 16, ldx % 4 e ldw % 4".into()); }
        let l = Launch { grid: (rows.div_ceil(64) as u32, t.div_ceil(64) as u32, 1), block: (256, 1, 1), smem: 0 };
        let (mut wp, mut lw, mut m, mut x, mut lx, mut n, mut kk, mut yy, mut ly) = (wp, ldw as i32, rows as i32, x, ldx as i32, t as i32, cols as i32, y, ldy as i32);
        // SAFETY: pf_sgemm_nt(const float*, int M, const float*, int, int, int, float*, int) e
        // pf_sgemm_bf16(const ushort*, int ldw, int M, const float*, int, int, int, float*, int).
        unsafe {
            if bf { self.s.launch(k.sgemm_bf, l, &mut [arg!(wp), arg!(lw), arg!(m), arg!(x), arg!(lx), arg!(n), arg!(kk), arg!(yy), arg!(ly)]).map_err(e)?; }
            else { self.s.launch(k.sgemm, l, &mut [arg!(wp), arg!(m), arg!(x), arg!(lx), arg!(n), arg!(kk), arg!(yy), arg!(ly)]).map_err(e)?; }
        }
        Ok(())
    }

    fn pgt(&self, fw: &FastW, m: &FMat, x: u64, x_stride: usize, y: u64, t: usize) -> Res<()> {
        fw.fast.gemv_t(&self.s, m.ty, m.buf.ptr, x, x_stride, y, m.rows, m.cols, t).map_err(e)
    }

    /// Matmul de T colunas: MMQ (quantiza x e multiplica em tensor cores) quando o tipo tem kernel, senao `gemv_t`.
    /// `y[c*m.rows + r]`; `perm4` como no `Mmq::mm`.
    fn pmm(&self, fw: &FastW, w: &Ws, m: &FMat, x: u64, x_stride: usize, y: u64, t: usize, perm4: usize) -> Res<()> { self.pmm_q(fw, w, m, x, x_stride, y, t, perm4, false) }
    /// `pre`: o y do MMQ ja foi quantizado (pelo post_norm; ver `hcq`).
    #[allow(clippy::too_many_arguments)]
    fn pmm_q(&self, fw: &FastW, w: &Ws, m: &FMat, x: u64, x_stride: usize, y: u64, t: usize, perm4: usize, pre: bool) -> Res<()> {
        let mq = fw.pf.get().unwrap().mq.as_ref();
        match (mq, &w.mmq) {
            (Some(mq), Some((yq, tmp))) if crate::mmq::supported(m.ty) && m.cols % 256 == 0 && m.cols <= MMQ_KMAX => {
                if !pre { mq.quant(&self.s, m.ty, x, x_stride, m.cols, t, t, yq.ptr, None, 0).map_err(e)?; }
                mq.mm(&self.s, m.ty, m.buf.ptr, m.rows, m.cols, yq.ptr, t, y, m.rows, perm4, (tmp.ptr, MMQ_TMP)).map_err(e)
            }
            _ if perm4 != 0 => Err("pmm: perm4 sem MMQ".into()),
            _ => self.pgt(fw, m, x, x_stride, y, t),
        }
    }

    /// HC_MIX de T colunas (o `fhc_mix` do fast.rs com o hc_up fundido em grupos de 4).
    /// Buffer do MMQ onde o post_norm grava o xn ja quantizado para o hc_down `m` (bit a bit igual ao `mq.quant`), ou 0.
    /// `QR_PF_HCQ=0` desliga.
    fn hcq(&self, fw: &FastW, w: &Ws, m: &FMat) -> u64 {
        match (fw.pf.get().unwrap().mq.as_ref(), &w.mmq) {
            (Some(_), Some((yq, _))) if crate::mmq::supported(m.ty) && !crate::mmq::ds4(m.ty) && m.cols == R_LEN && m.cols <= MMQ_KMAX
                && std::env::var("QR_PF_HCQ").map_or(true, |v| v != "0") => yq.ptr,
            _ => 0,
        }
    }

    /// Buffer onde o post_norm grava so a escala da norma (sem o xn f32) para o HC_MIX `hc`, ou 0: o xn quantizado vai
    /// para o hc_down (`hcq`) e o unico outro leitor e o hc_up fundido, que o refaz do R. `QR_PF_HCK=0` desliga.
    fn hck(&self, fw: &FastW, w: &Ws, hc: &FHc) -> u64 {
        let mq = fw.pf.get().unwrap().mq.is_some() && w.mmq.is_some();
        if mq && hc.fused && self.hcq(fw, w, &hc.down) != 0 && crate::mmq::Mmq::hc_fused(hc.up.ty, hc.up.rows) && hce_on()
            && std::env::var("QR_PF_HCK").map_or(true, |v| v != "0") { w.hk.ptr } else { 0 }
    }

    /// `pre`: o xn ja veio quantizado do post_norm (`hcq`).
    #[allow(clippy::too_many_arguments)]
    fn pmix(&self, fw: &FastW, w: &Ws, hc: &FHc, t: usize, normed: bool, out: u64, pre: bool) -> Res<()> {
        let s = &self.s;
        if !normed { self.hcm.hc_norm_t(s, w.r.ptr, hc.norm.ptr, w.xn.ptr, t).map_err(e)?; }
        self.tick(w, 0)?;
        self.pmm_q(fw, w, &hc.down, w.xn.ptr, R_LEN, w.li.ptr, t, 0, normed && pre)?;
        if hc.fused && w.mmq.is_some() && fw.pf.get().is_some_and(|k| k.mq.is_some()) {
            // MMQ: hc_split, hc_up (Q6_K permutado) com o hc_pre no fim do matmul (sem o gate na memoria; `QR_PF_HCE=0`
            // grava o gate, desfazendo a permutacao, e roda o hc_pre separado)
            self.hcm.hc_split_t(s, w.li.ptr, hc.down.rows, w.lo.ptr, w.inj.ptr, t).map_err(e)?;
            let (mq, (yq, _)) = (fw.pf.get().unwrap().mq.as_ref().unwrap(), w.mmq.as_ref().unwrap());
            if crate::mmq::Mmq::hc_fused(hc.up.ty, hc.up.rows) && hce_on() {
                mq.quant(s, hc.up.ty, w.lo.ptr, 256, hc.up.cols, t, t, yq.ptr, None, 0).map_err(e)?;
                // normed && pre: o post_norm gravou o xn? (senao so a escala, e o xn sai do R)
                let hk = if normed && pre { self.hck(fw, w, hc) } else { 0 };
                let (xn, hk) = if hk != 0 { (w.r.ptr, (hk, hc.norm.ptr)) } else { (w.xn.ptr, (0, 0)) };
                mq.mm_hc(s, hc.up.ty, hc.up.buf.ptr, hc.up.rows, hc.up.cols, yq.ptr, t, xn, R_LEN, out, N_EMBD, hk).map_err(e)?;
            } else {
                let gate = Ws::at(&w.big, w.t * 12288);
                self.pmm(fw, w, &hc.up, w.lo.ptr, 256, gate, t, hc.up.rows / 4)?;
                self.hcm.hc_pre_t(s, w.xn.ptr, gate, hc.up.rows, out, t).map_err(e)?;
            }
        } else if hc.fused {
            if hc.down.rows != 260 { return Err("hc fundido espera down com 260 linhas".into()); }
            let mut c0 = 0;
            while c0 < t {
                let n = if t - c0 >= 8 && crate::gemv_fast::nt_max() >= 8 { 8 } else { (t - c0).min(4).min(crate::gemv_fast::nt_max()) };
                fw.fast.hc_up_t(s, hc.up.buf.ptr, Ws::at(&w.li, c0 * 260), Ws::at(&w.xn, c0 * R_LEN), out + (c0 * N_EMBD * 4) as u64, Ws::at(&w.inj, c0 * 4), n).map_err(e)?;
                c0 += n;
            }
        } else {
            let gate = Ws::at(&w.big, w.t * 12288);
            self.hcm.hc_split_t(s, w.li.ptr, hc.down.rows, w.lo.ptr, w.inj.ptr, t).map_err(e)?;
            self.pmm(fw, w, &hc.up, w.lo.ptr, 256, gate, t, 0)?;
            self.hcm.hc_pre_t(s, w.xn.ptr, gate, hc.up.rows, out, t).map_err(e)?;
        }
        self.tick(w, 0)
    }

    /// `rp`: posicoes do rope da coluna 0 (`RP_BYTES`, com imagens) ou 0.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_layer(&self, fw: &FastW, w: &Ws, il: usize, t: usize, pos0: usize, qsa: bool, rp: u64) -> Res<()> {
        let (s, lw, tt) = (&self.s, &fw.layers[il], w.t);
        // HC_MIX fundido da V0b (verificacao fora do S6): o combine do MoE da camada anterior (y, y2, sgate ainda nos scratch do Vmoe) entra aqui;
        // a camada 0 e a da PLE (R mexido entre o combine e a norma) seguem o pmix de sempre, e o combine delas fica por conta do pmix/hc_post_t.
        let vhc = fw.vk.get().filter(|v| v.on() && v.hc_on());
        let fuse0 = vhc.is_some() && il != 0 && il != self.ple_il;
        if let (Some(vk), true) = (vhc, fuse0) {
            let (my, msh) = vk.mo_parts();
            vk.hc(s, t, w.r.ptr, Some((my, 1, msh, vk.sgate(), vk.inj_f.ptr)), &lw.hc[0], w.a.ptr, vk.inj_a.ptr)?;
        } else { self.pmix(fw, w, &lw.hc[0], t, il != 0 && il != self.ple_il, w.a.ptr, self.hcq(fw, w, &lw.hc[0].down) != 0)?; }
        let inj0 = if fuse0 { vhc.unwrap().inj_a.ptr } else { w.inj.ptr };   // inject da HC do misturador
        let injf = vhc.map_or(w.inj.ptr, |v| v.inj_f.ptr);                  // inject da HC da FFN
        if let (Some(h), true) = (self.hook.as_ref(), il >= 20 && il <= 36 && il % 4 == 0) { if fw.vk.get().is_some_and(|v| v.on()) { h.rows_d(s, w.a.ptr, t, w.pos.ptr, (il - 20) / 4)?; } else { h.rows(s, w.a.ptr, t, pos0, (il - 20) / 4)?; } }   // gancho do DFlash2
        if il % 4 == 3 && let Some(vk) = fw.vk.get().filter(|v| v.on()) { vk.stash_a(s, il, w.a.ptr, t)?; }   // verificacao fora do S6 (verify.rs)
        let (bo, by) = (w.bb.ptr, Ws::at(&w.bb, tt * 4096));
        match &lw.mixer {
            FMixer::Gdn { qkvz, ba, out, w: gw } => {
                if !self.vdense(fw, 0, il, t, w.a.ptr, N_EMBD, fuse0, false)? {
                    self.pmm(fw, w, qkvz, w.a.ptr, N_EMBD, w.big.ptr, t, 0)?;
                    self.pmm(fw, w, ba, w.a.ptr, N_EMBD, w.ba.ptr, t, 0)?;
                }
                self.tick(w, 1)?;
                let st = self.gdn[il].as_ref().unwrap();
                if let Some(vk) = fw.vk.get().filter(|v| v.on()) {
                    // verificacao fora do S6: o estado fica depois da coluna 0 e as outras vao para `pend` (verify.rs)
                    vk.gdn(&self.gdn_k, s, il, gw, st, Ws::at(&w.big, tt * 12288), bo, w.big.ptr, w.ba.ptr, by, t)?;
                } else if t >= gdn_chunk_min() {
                    let (a, b) = crate::gdn::chunk_scratch(t);
                    assert!(a <= w.xn.bytes && b <= w.logits_r.bytes);
                    gdn_chunk_t(&self.gdn_k, s, gw, st, Ws::at(&w.big, tt * 12288), bo, w.big.ptr, w.ba.ptr, by, t, w.xn.ptr, w.logits_r.ptr).map_err(e)?;
                } else { gdn_decode_t(&self.gdn_k, s, gw, st, Ws::at(&w.big, tt * 12288), bo, w.big.ptr, w.ba.ptr, by, t).map_err(e)?; }
                self.tick(w, 2)?;
                if !self.vdense(fw, 1, il, t, by, 4096, false, vhc.is_some())? { self.pmm(fw, w, out, by, 4096, w.y.ptr, t, 0)?; }
                self.tick(w, 1)?;
            }
            FMixer::Attn { qkv, o, qn, kn } => {
                let kv = self.kv[il].as_ref().unwrap();
                if !self.vdense(fw, 0, il, t, w.a.ptr, N_EMBD, fuse0, false)? { self.pmm(fw, w, qkv, w.a.ptr, N_EMBD, w.big.ptr, t, 0)?; }
                self.tick(w, 1)?;
                let (qnb, qrb) = (Ws::at(&w.big, tt * 12288), Ws::at(&w.big, tt * 16384));
                self.attn.prep_t(s, w.big.ptr, qn, kn, w.pos.ptr, kv, qnb, qrb, w.kn.ptr, t, rp).map_err(e)?;
                self.tick(w, 3)?;
                let (cl, ncl) = if qsa { self.pf_index(fw, w, il, t, pos0, rp)? } else { (0, 0) };
                self.tick(w, 4)?;
                let k = fw.pf.get().unwrap();
                // Atencao densa ate attn::MAX_CELLS: o mesmo kernel do decode do graph (resultado bit a bit igual ao token a
                // token). Com QSA, acima disso ou QR_PF_ATTN=1: pf_attn (le cada tile de K/V uma vez para as 8 cabecas do
                // grupo; softmax online, entao difere do decode no arredondamento).
                let exact = !qsa && pos0 + t <= crate::attn::MAX_CELLS && !std::env::var("QR_PF_ATTN").is_ok_and(|v| v == "1");
                if exact {
                    self.attn.decode_t(s, qrb, w.big.ptr, kv, w.pos.ptr, bo, by, t).map_err(e)?;
                } else {
                    let (mut q, mut x, mut kc, mut vc, mut mc, mut pp, mut clp, mut nclp) = (qrb, w.big.ptr, kv.k.ptr, kv.v.ptr, kv.max_ctx as u32, w.pos.ptr, cl, ncl);
                    let (mut sc, mut kvm, mut pg, mut gt) = (1.0f32 / 16.0, kv.kvm() | if fa1_on() { 0 } else { 4 } | if q4h_on() { 0 } else { 8 }, bo, by);
                    if let (Some(vk), true) = (fw.vk.get().filter(|v| v.on() && std::env::var("QR_V_ATTN").map_or(true, |x| x != "0")), cl != 0 && (kv.kvm() & 3) == 3) {
                        vk.attn(s, qrb, w.big.ptr, kv.k.ptr, kv.v.ptr, kv.max_ctx as u32, w.pos.ptr, cl, ncl, by, t)?;
                    } else if fa_on() {
                        let mut tt = t as i32;
                        // SAFETY: pf_fa(as do pf_attn, int T); grid (N_KV, pares / FA_WARPS).
                        unsafe { s.launch(k.fa, Launch { grid: (N_KV as u32, t.div_ceil(2).div_ceil(FA_WARPS) as u32, 1), block: (32 * FA_WARPS as u32, 1, 1), smem: FA_SMEM as u32 },
                            &mut [arg!(q), arg!(x), arg!(kc), arg!(vc), arg!(mc), arg!(pp), arg!(clp), arg!(nclp), arg!(sc), arg!(kvm), arg!(pg), arg!(gt), arg!(tt)]).map_err(e)?; }
                    } else {
                        // SAFETY: pf_attn(const float*, const float*, const void*, const void*, unsigned, const unsigned*, const int*, const int*, float, int, float*, float*).
                        unsafe { s.launch(k.attn, Launch { grid: (N_KV as u32, t as u32, 1), block: (256, 1, 1), smem: ATTN_SMEM as u32 },
                            &mut [arg!(q), arg!(x), arg!(kc), arg!(vc), arg!(mc), arg!(pp), arg!(clp), arg!(nclp), arg!(sc), arg!(kvm), arg!(pg), arg!(gt)]).map_err(e)?; }
                    }
                }
                self.tick(w, 3)?;
                if !self.vdense(fw, 1, il, t, by, 4096, false, vhc.is_some())? { self.pmm(fw, w, o, by, 4096, w.y.ptr, t, 0)?; }
                self.tick(w, 1)?;
            }
        }
        if let Some(vk) = vhc {
            let (yp, ny) = vk.dres(1, il, t).ok_or("HC fundido: plano do misturador ausente")?;
            vk.hc(s, t, w.r.ptr, Some((yp, ny, 0, 0, inj0)), &lw.hc[1], w.a.ptr, injf)?;
        } else {
        let q1 = self.hcq(fw, w, &lw.hc[1].down);
        self.hcm.hc_post_norm_t(s, w.y.ptr, w.r.ptr, w.inj.ptr, lw.hc[1].norm.ptr, w.xn.ptr, q1, self.hck(fw, w, &lw.hc[1]), t).map_err(e)?;
        self.pmix(fw, w, &lw.hc[1], t, true, w.a.ptr, q1 != 0)?;
        }
        let rt = &lw.router;
        let vk = fw.vk.get().filter(|v| v.on() && std::env::var("QR_V_ROUTE").map_or(true, |x| x != "0"));
        if let Some(vk) = vk { vk.route(s, t, rt.buf.ptr, w.a.ptr, w.ids.ptr, w.wts.ptr)?; }
        else if rt.ty == GgmlType::F32 && rt.cols % 16 == 0 && std::env::var("QR_PF_SGEMM").map_or(true, |v| v != "0") {
            // roteador F32 (repacked = linha a linha) num GEMM f32 em tiles 64x64: o peso sai da DRAM uma vez por bloco
            self.sgemm(false, rt.buf.ptr, rt.cols, rt.rows, w.a.ptr, N_EMBD, t, rt.cols, w.logits_r.ptr, rt.rows)?;
        } else { self.pgt(fw, rt, w.a.ptr, N_EMBD, w.logits_r.ptr, t)?; }
        if vk.is_none() { self.hcm.moe_route_t(s, w.logits_r.ptr, w.ids.ptr, w.wts.ptr, t).map_err(e)?; }
        self.tick(w, 5)?;
        let (g, d) = (&lw.exp_gu, &lw.exp_down);
        let vmoe = vk.is_some() && std::env::var("QR_V_MOE").map_or(true, |x| x != "0") && matches!(g.ty, GgmlType::IQ4XS | GgmlType::Q5K) && matches!(d.ty, GgmlType::Q4K | GgmlType::Q5K)
            && lw.sh_gu.ty == GgmlType::Q8_0 && lw.sh_down.ty == GgmlType::Q8_0;
        let ed = w.big.ptr;
        // QR_V_MOECMP=1 (depuracao, sem grafo): roda o MoE fundido e o MMQ do prefill nas mesmas entradas e imprime a diferenca do ffn
        let cmp = vmoe && std::env::var("QR_V_MOECMP").is_ok_and(|v| v == "1");
        let mut fused = Vec::new();
        if cmp {
            vk.unwrap().moe(s, g, d, &lw.sh_gu, &lw.sh_down, w.ids.ptr, w.wts.ptr, w.a.ptr, t, w.sh.ptr, true)?;
            fused = crate::download(s, &w.sh, t * N_EMBD).map_err(e)?;
        }
        let vmoe = vmoe && !cmp;
        if vmoe {
            // V0a: roteados + compartilhado num kernel persistente (peso lido uma vez para as colunas); `w.sh` recebe a saida somada
            let defer = vhc.is_some() && il + 1 != self.ple_il && il + 1 < N_LAYER;   // o combine fica no HC fundido da proxima camada
            vk.unwrap().moe(s, g, d, &lw.sh_gu, &lw.sh_down, w.ids.ptr, w.wts.ptr, w.a.ptr, t, w.sh.ptr, !defer)?;
            self.tick(w, 6)?;
        } else {
        let (gu, ed) = (w.bb.ptr, w.big.ptr);
        let mmq_moe = std::env::var("QR_MMQ_MOE").map_or(true, |v| v != "0");
        // o `a` quantizado por token (D4, K 2048) vai para as colunas dos pares; o shared reaproveita essa quantizacao
        let gq = gq_on() && mmq_moe && w.mgrp.is_some() && w.mmq.is_some() && fw.pf.get().unwrap().mq.is_some() && crate::mmq::supported(g.ty)
            && !crate::mmq::ds4(g.ty) && g.cols == N_EMBD;
        let sh_pre = gq && crate::mmq::supported(lw.sh_gu.ty) && !crate::mmq::ds4(lw.sh_gu.ty) && lw.sh_gu.cols == N_EMBD;
        if let (Some([gid, gcl, gcol, ngb, yq, yg, yq2]), Some(mq), true) = (w.mgrp.as_ref(), fw.pf.get().unwrap().mq.as_ref(), mmq_moe) {
            // MMQ por expert, sem sincronizar com o host: pares ordenados por expert (colunas compactas) em tiles de ate gw
            // colunas de um mesmo expert; tiles alem de *ng saem logo
            let np = t * N_USED;
            let gw = moe_g(np);
            let moe = Some((gid.ptr, gcl.ptr, ngb.ptr, crate::mmq::max_tiles(np, gw)));
            mq.group(s, w.ids.ptr, np, gw, gid.ptr, gcl.ptr, gcol.ptr, ngb.ptr).map_err(e)?;
            if gq {
                let wyq = w.mmq.as_ref().unwrap().0.ptr;
                mq.quant(s, g.ty, w.a.ptr, N_EMBD, g.cols, t, t, wyq, None, 0).map_err(e)?;
                mq.gather_y(s, wyq, gcol.ptr, ngb.ptr, gw, g.cols, t, np, yq.ptr).map_err(e)?;
            } else { mq.quant(s, g.ty, w.a.ptr, N_EMBD, g.cols, np, np, yq.ptr, Some((gcol.ptr, 0, 0)), 0).map_err(e)?; }
            mq.launch(s, g.ty, gw, g.buf.ptr, crate::gemv_fast::packed_len(g.ty, g.rows, g.cols), g.rows, g.cols, yq.ptr, np, np, yg.ptr, g.rows,
                      moe, 0, 0, 1, 0).map_err(e)?;
            mq.quant(s, d.ty, yg.ptr, g.rows, d.cols, np, np, yq2.ptr, None, d.cols).map_err(e)?;
            mq.launch(s, d.ty, gw, d.buf.ptr, crate::gemv_fast::packed_len(d.ty, d.rows, d.cols), d.rows, d.cols, yq2.ptr, np, np, ed, d.rows,
                      moe, gcol.ptr, 0, 1, 0).map_err(e)?;
        } else if let Some((gid, gcol, ngb, xg, yg)) = w.grp.as_ref() {
            // pares agrupados por expert: o peso de cada expert sai da DRAM uma vez a cada 4 tokens que o escolheram
            let k = fw.pf.get().unwrap();
            let (mut ids, mut np, mut gi, mut gc, mut nb) = (w.ids.ptr, (t * N_USED) as i32, gid.ptr, gcol.ptr, ngb.ptr);
            // SAFETY: pf_moe_group(const int*, int, int*, int*, int*), 1 bloco de 1024.
            unsafe { s.launch(k.group, Launch { grid: (1, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(ids), arg!(np), arg!(gi), arg!(gc), arg!(nb)]).map_err(e)?; }
            let ng = crate::download(s, ngb, 1).map_err(e)?[0].to_bits() as usize;
            let (mut a, mut x) = (w.a.ptr, xg.ptr);
            // SAFETY: pf_moe_gather(const float*, const int*, float*), grid 4 ng.
            unsafe { s.launch(k.gather, Launch { grid: (4 * ng as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(gc), arg!(x)]).map_err(e)?; }
            fw.fast.group4(s, g.ty, g.buf.ptr, gid.ptr, ng, xg.ptr, N_EMBD, yg.ptr, g.rows, g.cols, false).map_err(e)?;
            fw.fast.group4(s, d.ty, d.buf.ptr, gid.ptr, ng, yg.ptr, 2 * N_FF, xg.ptr, d.rows, d.cols, true).map_err(e)?;
            let mut ed_ = ed;
            // SAFETY: pf_moe_scatter(const float*, const int*, float*), grid 4 ng.
            unsafe { s.launch(k.scatter, Launch { grid: (4 * ng as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(x), arg!(gc), arg!(ed_)]).map_err(e)?; }
        } else {
            fw.fast.batch_y(s, g.ty, g.buf.ptr, w.ids.ptr, t * N_USED, w.a.ptr, N_EMBD, N_USED, gu, g.rows, g.cols).map_err(e)?;
            fw.fast.batch_y_sw(s, d.ty, d.buf.ptr, w.ids.ptr, t * N_USED, gu, 2 * N_FF, 1, ed, d.rows, d.cols, true).map_err(e)?;
        }
        self.tick(w, 6)?;
        self.pmm_q(fw, w, &lw.sh_gu, w.a.ptr, N_EMBD, w.sgu.ptr, t, 0, sh_pre)?;
        let m = &lw.sh_down;
        match (fw.pf.get().unwrap().mq.as_ref(), &w.mmq) {
            (Some(mq), Some((yq, tmp))) if crate::mmq::supported(m.ty) && m.cols % 256 == 0 && std::env::var("QR_MMQ_SH").map_or(true, |v| v != "0") => {
                // swiglu fundido na quantizacao: [gate | up] de cada coluna -> silu(gate)*up
                mq.quant(s, m.ty, w.sgu.ptr, 2 * N_FF, m.cols, t, t, yq.ptr, None, N_FF).map_err(e)?;
                mq.mm(s, m.ty, m.buf.ptr, m.rows, m.cols, yq.ptr, t, w.sh.ptr, m.rows, 0, (tmp.ptr, MMQ_TMP)).map_err(e)?;
            }
            _ => fw.fast.gemv_t_sw(s, m.ty, m.buf.ptr, w.sgu.ptr, 2 * N_FF, w.sh.ptr, m.rows, m.cols, t, true).map_err(e)?,
        }
        self.tick(w, 7)?;
        }
        if cmp {
            let sg = vk.unwrap().sgate();
            self.hcm.moe_out_t(s, ed, w.wts.ptr, w.sh.ptr, sg, 1, w.moe.ptr, w.ffn.ptr, t).map_err(e)?;
            let refv = crate::download(s, &w.ffn, t * N_EMBD).map_err(e)?;
            let ids = crate::download(s, &w.ids, t * N_USED).map_err(e)?;
            for c in 0..t {
                let (f, r) = (&fused[c * N_EMBD..(c + 1) * N_EMBD], &refv[c * N_EMBD..(c + 1) * N_EMBD]);
                let (mut dd, mut rr, mut mx) = (0f64, 0f64, 0f32);
                for i in 0..N_EMBD { let x = f[i] - r[i]; dd += (x * x) as f64; rr += (r[i] * r[i]) as f64; mx = mx.max(x.abs()); }
                eprintln!("MOECMP il {il} col {c}: rel L2 {:.4} max {:.4} |ref| {:.3} ids {:?}", (dd / rr.max(1e-30)).sqrt(), mx, rr.sqrt(), &ids[c * N_USED..(c + 1) * N_USED].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
        let next = if il + 1 < N_LAYER { &fw.layers[il + 1].hc[0] } else { &fw.head_hc };
        let (sgate, ssg) = if let Some(vk) = vk { (vk.sgate(), 1) } else { (w.logits_r.ptr + (N_EXPERT * 4) as u64, N_ROUTER) };
        if vmoe {
            // `w.sh` ja e o ffn das colunas: o mesmo que `moe_post_norm_t` / `moe_out_t` + `hc_post_t`, a partir da soma pronta
            if vhc.is_some() && il + 1 != self.ple_il && il + 1 < N_LAYER { /* combine no HC fundido da proxima camada */ }
            else if il + 1 != self.ple_il {
                let q = self.hcq(fw, w, &next.down);
                self.hcm.hc_post_norm_t(s, w.sh.ptr, w.r.ptr, injf, next.norm.ptr, w.xn.ptr, q, self.hck(fw, w, next), t).map_err(e)?;
            } else { self.hcm.hc_post_t(s, w.sh.ptr, w.r.ptr, injf, w.r.ptr, t).map_err(e)?; }
        } else if il + 1 != self.ple_il {
            let q = self.hcq(fw, w, &next.down);
            self.hcm.moe_post_norm_t(s, ed, w.wts.ptr, w.sh.ptr, sgate, ssg, w.r.ptr, w.inj.ptr, next.norm.ptr, w.xn.ptr, q, self.hck(fw, w, next), t).map_err(e)?;
        }
        else {
            self.hcm.moe_out_t(s, ed, w.wts.ptr, w.sh.ptr, sgate, ssg, w.moe.ptr, w.ffn.ptr, t).map_err(e)?;
            self.hcm.hc_post_t(s, w.ffn.ptr, w.r.ptr, w.inj.ptr, w.r.ptr, t).map_err(e)?;
        }
        self.tick(w, 0)
    }

    /// Indexer QSA da camada `il` para as posicoes pos0..pos0+t: estado (anel, pools) e, se algum token passa de 2048,
    /// a lista de celulas por token. Devolve (cl, ncl) ou (0, 0) (todos densos).
    fn pf_index(&self, fw: &FastW, w: &Ws, il: usize, t: usize, pos0: usize, rp: u64) -> Res<(u64, u64)> {
        let (s, k) = (&self.s, fw.pf.get().unwrap());
        let [wp, nw, st] = fw.s6.get().unwrap().ix[il].ok_or("QSA sem indexer nesta camada")?;
        let (ix, qi, kr, sc, cl, ncl, scs) = w.ix.as_ref().unwrap();
        let graph = fw.vk.get().is_some_and(|v| v.on());   // verificacao fora do S6: so kernels com a posicao no dispositivo (CUDA graph)
        // SAFETY: assinaturas em prefill.cu (pf_ix_*); ponteiros de dispositivo vivos ate o fim do prefill.
        unsafe {
            if graph && vdense_ix() {
                let vk = fw.vk.get().unwrap();
                vk.vd.run(s, vk.ixp.borrow().get(&(t, il)).ok_or("indexer: plano da V0b nao preparado (pf_prep_ix)")?).map_err(e)?;
            }
            else if gemm_on() { self.sgemm(true, wp, N_EMBD, IXR, w.a.ptr, N_EMBD, t, N_EMBD, ix.ptr, IXR)?; }
            else {
                let (mut a0, mut a1, mut a2) = (wp, w.a.ptr, ix.ptr);
                s.launch(k.proj, Launch { grid: ((IXR / 16) as u32, t as u32, 1), block: (512, 1, 1), smem: 0 }, &mut [arg!(a0), arg!(a1), arg!(a2)]).map_err(e)?;
            }
            let (mut np, mut ps) = (1i32, 0i32);
            let mut b0 = ix.ptr;
            if graph && vdense_ix() {   // a V0b deixa `ks` planos de somas parciais em `ix_part`
                let vk = fw.vk.get().unwrap();
                (b0, np, ps) = (vk.ix_part.ptr, vk.ixp.borrow()[&(t, il)].ks[0] as i32, (8 * IXR) as i32);
            }
            let (mut b1, mut b2, mut b3, mut b4, mut b5) = (nw, w.pos.ptr, qi.ptr, kr.ptr, rp);
            s.launch(k.qk, Launch { grid: (t as u32, 1, 1), block: (160, 1, 1), smem: 0 }, &mut [arg!(b0), arg!(b1), arg!(b2), arg!(b3), arg!(b4), arg!(b5), arg!(np), arg!(ps)]).map_err(e)?;
            if graph {
                let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5) = (kr.ptr, nw, st, w.pos.ptr, t as i32, rp);
                s.launch(k.pool_d, Launch { grid: (t.div_ceil(4) as u32, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(c0), arg!(c1), arg!(c2), arg!(c3), arg!(c4), arg!(c5)]).map_err(e)?;
                let nr = 4.min(t);
                let (mut d0, mut d1, mut d2, mut d3) = (kr.ptr, st, w.pos.ptr, (t - nr) as i32);
                s.launch(k.ring_d, Launch { grid: (nr as u32, 1, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(d0), arg!(d1), arg!(d2), arg!(d3)]).map_err(e)?;
                // posicao e densa/esparsa so no dispositivo (ncl = -1: densa): a grade cobre o contexto inteiro e as colunas curtas saem logo
                let maxnv = self.kv[il].as_ref().ok_or("sem KV")?.max_ctx >> 2;
                let (mut e0, mut e1, mut e2, mut e3, mut e4) = (qi.ptr, st, w.pos.ptr, sc.ptr, *scs as i32);
                s.launch(k.score, Launch { grid: (maxnv.div_ceil(64) as u32, t as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(e0), arg!(e1), arg!(e2), arg!(e3), arg!(e4)]).map_err(e)?;
                let (mut f0, mut f1, mut f2, mut f3, mut f4) = (sc.ptr, *scs as i32, w.pos.ptr, cl.ptr, ncl.ptr);
                s.launch(k.select, Launch { grid: (t as u32, 1, 1), block: (512, 1, 1), smem: 0 }, &mut [arg!(f0), arg!(f1), arg!(f2), arg!(f3), arg!(f4)]).map_err(e)?;
                return Ok((cl.ptr, ncl.ptr));
            }
            let pf = pos0 + ((3 - (pos0 & 3)) & 3);
            if pf < pos0 + t {
                let np = (pos0 + t - 1 - pf) / 4 + 1;
                let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5) = (kr.ptr, nw, st, pos0 as i32, pf as i32, rp);
                s.launch(k.pool, Launch { grid: (np as u32, 1, 1), block: (32, 1, 1), smem: 0 }, &mut [arg!(c0), arg!(c1), arg!(c2), arg!(c3), arg!(c4), arg!(c5)]).map_err(e)?;
            }
            let nr = 4.min(t);
            let (mut d0, mut d1, mut d2, mut d3) = (kr.ptr, st, pos0 as i32, (t - nr) as i32);
            s.launch(k.ring, Launch { grid: (nr as u32, 1, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(d0), arg!(d1), arg!(d2), arg!(d3)]).map_err(e)?;
        }
        if (pos0 + t) >> 2 <= 512 { return Ok((0, 0)); }
        let mut g0 = 0;
        while g0 < t {
            let tg = TS.min(t - g0);
            let maxnv = (pos0 + g0 + tg) >> 2;
            // SAFETY: idem.
            unsafe {
                let (mut e0, mut e1, mut e2, mut e3, mut e4, mut e5) = (Ws::at(qi, g0 * 512), st, Ws::at(&w.pos, g0), sc.ptr, *scs as i32, tg as i32);
                if ixs_on() {
                    s.launch(k.score_t, Launch { grid: (maxnv.div_ceil(128) as u32, tg.div_ceil(8) as u32, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(e0), arg!(e1), arg!(e2), arg!(e3), arg!(e4), arg!(e5)]).map_err(e)?;
                } else {
                    s.launch(k.score, Launch { grid: (maxnv.div_ceil(64) as u32, tg as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(e0), arg!(e1), arg!(e2), arg!(e3), arg!(e4)]).map_err(e)?;
                }
                let (mut f0, mut f1, mut f2, mut f3, mut f4) = (sc.ptr, *scs as i32, Ws::at(&w.pos, g0), Ws::at(cl, g0 * CLMAX), Ws::at(ncl, g0));
                s.launch(k.select, Launch { grid: (tg as u32, 1, 1), block: (512, 1, 1), smem: 0 }, &mut [arg!(f0), arg!(f1), arg!(f2), arg!(f3), arg!(f4)]).map_err(e)?;
            }
            g0 += tg;
        }
        Ok((cl.ptr, ncl.ptr))
    }
}

fn vdense_mix() -> bool { std::env::var("QR_V_DENSE").map_or(true, |x| x != "0") }

impl Model<'_> {
    /// Densos do misturador pela V0b (so na verificacao fora do S6): falso se desligado ou sem plano (volta ao MMQ).
    fn vdense(&self, fw: &FastW, grp: usize, il: usize, t: usize, x: u64, xs: usize, quantized: bool, planes: bool) -> Res<bool> {
        match fw.vk.get().filter(|v| v.on() && vdense_mix()) { Some(vk) => vk.dense(&self.s, grp, il, t, x, xs, quantized, planes), None => Ok(false) }
    }
    /// Planos da V0b dos densos do misturador (grupo 0: qkvz + ba ou qkv sobre `a`; grupo 1: saida sobre o resultado do misturador) para `t` colunas.
    pub(super) fn pf_prep_dense(&self, fw: &FastW, w: &Ws, t: usize) -> Res<()> {
        let Some(vk) = fw.vk.get().filter(|_| vdense_mix()) else { return Ok(()) };
        let mut hc_ok = std::env::var("QR_V_HC").map_or(true, |x| x != "0") && std::env::var("QR_V_MOE").map_or(true, |x| x != "0") && std::env::var("QR_V_ROUTE").map_or(true, |x| x != "0")
            && !std::env::var("QR_V_MOECMP").is_ok_and(|v| v == "1");
        for (il, lw) in fw.layers.iter().enumerate() {
            hc_ok &= lw.hc.iter().all(|h| h.down.ty == GgmlType::Q8_0 && h.down.rows == 260 && h.down.cols == 8192 && h.up.ty == GgmlType::Q6K && h.up.rows == 8192 && h.up.cols == 256)
                && matches!(lw.exp_gu.ty, GgmlType::IQ4XS | GgmlType::Q5K) && matches!(lw.exp_down.ty, GgmlType::Q4K | GgmlType::Q5K) && lw.sh_gu.ty == GgmlType::Q8_0 && lw.sh_down.ty == GgmlType::Q8_0;
            match &lw.mixer {
                FMixer::Gdn { qkvz, ba, out, .. } => {
                    vk.dprep(0, il, t, &[(qkvz, w.big.ptr), (ba, w.ba.ptr)], N_EMBD)?;
                    vk.dprep(1, il, t, &[(out, w.y.ptr)], 4096)?;
                }
                FMixer::Attn { qkv, o, .. } => {
                    vk.dprep(0, il, t, &[(qkv, w.big.ptr)], N_EMBD)?;
                    vk.dprep(1, il, t, &[(o, w.y.ptr)], 4096)?;
                }
            }
            hc_ok &= vk.dres(0, il, t).is_some() && vk.dres(1, il, t).is_some_and(|r| r.1 <= 4);
        }
        vk.set_hc(hc_ok);
        Ok(())
    }
    /// Planos da V0b (projecao do indexer) das camadas de atencao para `t` colunas; criados fora da captura do graph (alocam e sincronizam).
    pub(super) fn pf_prep_ix(&self, fw: &FastW, w: &Ws, t: usize) -> Res<()> {
        let (Some(vk), Some(_), Some(k6)) = (fw.vk.get(), w.ix.as_ref(), fw.s6.get()) else { return Ok(()) };
        for il in (3..N_LAYER).step_by(4) {
            if vk.ixp.borrow().contains_key(&(t, il)) { continue; }
            let [wp, ..] = k6.ix[il].ok_or("QSA sem indexer nesta camada")?;
            let seg = crate::vdense::Seg { w: wp, ty: GgmlType::BF16, rows: IXR, k: N_EMBD, x: w.a.ptr, xds: 0, xs: N_EMBD, y: vk.ix_part.ptr, ys: IXR };
            let p = vk.vd.plan(&[seg], t, 0).map_err(e)?;
            vk.ixp.borrow_mut().insert((t, il), p);
        }
        Ok(())
    }
}

/// Interface para a verificacao fora do S6 (`verify.rs`): o workspace de poucas colunas e o que ela precisa dele.
impl Ws {
    pub(super) fn open(t: usize, qsa_ctx: Option<usize>) -> Res<Self> { Self::new(t, qsa_ctx, None) }
    /// R das colunas ([t][R_LEN]), posicoes (u32), PLE (entrada [t][2048], key/value/g em `big`), entrada da cabeca [t][2048].
    pub(super) fn r(&self) -> u64 { self.r.ptr }
    pub(super) fn pos(&self) -> &DevBuf { &self.pos }
    pub(super) fn ple_in(&self) -> &DevBuf { &self.bb }
    /// key [t][8192], value [t][2048] e o scratch `g` [t][4][2] da PLE, em `big`
    pub(super) fn ple_scr(&self) -> (u64, u64, u64) { (self.big.ptr, Self::at(&self.big, self.t * 8192), Self::at(&self.big, self.t * 18432)) }
    pub(super) fn head_in(&self) -> u64 { self.c.ptr }
    /// QR_PF_PROF=1: o relogio das categorias recomeca (depois de um sync) / as somas desde a ultima leitura, zeradas.
    pub(super) fn prof_off(&self) -> bool { self.prof.is_none() }
    pub(super) fn prof_start(&self) { if let Some(p) = &self.prof { p.borrow_mut().1 = Instant::now(); } }
    pub(super) fn prof_take(&self) -> Option<Vec<(&'static str, f64)>> {
        self.prof.as_ref().map(|p| { let mut p = p.borrow_mut(); let v = CATS.iter().copied().zip(p.0.iter().copied()).collect(); p.0 = [0.0; NCAT]; v })
    }
}

impl Model<'_> {
    /// A mistura da cabeca de `t` colunas: a entrada da cabeca em `w.c` (como no fim de cada bloco do prefill).
    pub(super) fn pf_head(&self, fw: &FastW, w: &Ws, t: usize) -> Res<()> {
        self.pmix(fw, w, &fw.head_hc, t, true, w.c.ptr, self.hcq(fw, w, &fw.head_hc.down) != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, upload};
    use king_cuda::Device;

    /// `Ws::plan` (o pre-voo do servidor) bate com o que `Ws::new` aloca.
    #[test]
    fn ws_plan_matches() {
        let _dev = Device::new().unwrap();
        for (t, ctx) in [(1, None), (37, Some(4096)), (256, Some(262144)), (1024, None)] {
            assert_eq!(Ws::plan(t, ctx), Ws::new(t, ctx, None).unwrap().bytes(), "t {t} ctx {ctx:?}");
        }
    }

    /// Com as copias emprestadas: os buffers que `need` poe no emprestimo caem dentro dele, e o resto da VRAM pedida e a de
    /// `need` (contada pelos buffers fora do emprestimo e pelas regioes que eles abrem).
    #[test]
    fn ws_lends() {
        let _dev = Device::new().unwrap();
        // de uma arena, como as copias do King Engine (o emprestimo fica dentro da regiao do dono)
        let lent = { let _ar = king_cuda::Arena::open(); DevBuf::new(560 << 20).unwrap() };
        for (t, ctx) in [(512, Some(256000)), (2048, Some(256000)), (2048, None)] {
            let w = Ws::new(t, ctx, Some((lent.ptr, lent.bytes))).unwrap();
            let mut all: Vec<&DevBuf> = vec![&w.r, &w.xn, &w.li, &w.lo, &w.inj, &w.hk, &w.a, &w.y, &w.big, &w.bb, &w.ba, &w.kn, &w.logits_r, &w.ids,
                &w.wts, &w.sgu, &w.sh, &w.moe, &w.ffn, &w.c, &w.toks, &w.pos, &w.rows, &w.lg, &w.out, &w.rp];
            if let Some((a, b, c, d, f, g, _)) = &w.ix { all.extend([a, b, c, d, f, g]); }
            if let Some((a, b)) = &w.mmq { all.extend([a, b]); }
            if let Some(m) = &w.mgrp { all.extend(m.iter()); }
            if let Some((a, b, c, d, f)) = &w.grp { all.extend([a, b, c, d, f]); }
            let inside = |b: &DevBuf| b.ptr >= lent.ptr && b.ptr + b.bytes as u64 <= lent.ptr + lent.bytes as u64;
            assert!(all.iter().all(|b| inside(b) || b.ptr + (b.bytes as u64) <= lent.ptr || b.ptr >= lent.ptr + lent.bytes as u64));
            let out: usize = all.iter().filter(|b| !inside(b)).map(|b| b.bytes).sum();
            let need = Ws::need(t, ctx, lent.bytes);
            eprintln!("t {t} ctx {ctx:?}: plan {} MiB, need {} MiB (sem emprestimo {}), fora {} MiB", Ws::plan(t, ctx) >> 20, need >> 20, Ws::need(t, ctx, 0) >> 20, out >> 20);
            assert!(out <= need && need < out + (32 << 20), "t {t} ctx {ctx:?}: fora {out}, need {need}");
        }
    }

    struct Rng(u32);
    impl Rng {
        fn u(&mut self) -> u32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 17; self.0 ^= self.0 << 5; self.0 }
        fn f(&mut self) -> f32 { (self.u() as f32 / u32::MAX as f32) * 2.0 - 1.0 }
    }

    /// `pf_fa` (mma f16) contra o `pf_attn` (escalar f32) sobre KV e q sinteticos: densa causal (pares e token impar no fim)
    /// e listas QSA misturadas, KV f16 e q4_0 (com e sem a rotacao de V). Sem modelo.
    #[test]
    fn pf_fa_matches_pf_attn() {
        let _d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let m = Module::load(king_cuda::cubin::PREFILL).unwrap();
        let (attn, fa) = (m.function("pf_attn").unwrap(), m.function("pf_fa").unwrap());
        attn.set_max_dynamic_smem(ATTN_SMEM as u32).unwrap();
        let mut r = Rng(0x1234_5678);
        let (t, pos0, max_ctx) = (37usize, 300usize, 400usize);
        let q: Vec<f32> = (0..t * 4096).map(|_| r.f() * 3.0).collect();
        let qkv: Vec<f32> = (0..t * 9216).map(|_| r.f() * 2.0).collect();
        let pos: Vec<u32> = (0..t).map(|i| (pos0 + i) as u32).collect();
        // listas: tokens de indice impar >= 9 leem uma lista crescente de celulas <= pos (tamanho variavel); os outros, densa
        let (mut cl, mut ncl) = (vec![0i32; t * CLMAX], vec![-1i32; t]);
        for i in (9..t).step_by(2) {
            let p = pos0 + i;
            let cells: Vec<i32> = (0..=p as i32).filter(|_| r.u() % 3 != 0).collect();
            ncl[i] = cells.len() as i32;
            cl[i * CLMAX..][..cells.len()].copy_from_slice(&cells);
        }
        let h16 = |x: f32| half_bits(x);
        let f16kv: Vec<u16> = (0..N_KV * max_ctx * 256).map(|_| h16(r.f())).collect();
        let mut q4kv = vec![0u8; N_KV * max_ctx * 144];
        for (i, b) in q4kv.iter_mut().enumerate() { if i < N_KV * max_ctx * 128 { *b = r.u() as u8; } }
        for i in 0..N_KV * max_ctx * 8 { let h = h16(0.05 + 0.1 * r.f().abs()).to_le_bytes(); q4kv[N_KV * max_ctx * 128 + 2 * i..][..2].copy_from_slice(&h); }
        let (dq, dqkv, dpos, dcl, dncl) = (upload(&s, &q).unwrap(), upload(&s, &qkv).unwrap(), upload(&s, &pos).unwrap(), upload(&s, &cl).unwrap(), upload(&s, &ncl).unwrap());
        for (kvm, lists) in [(0i32, false), (0, true), (1, true), (3, false), (3, true)] {
            let (kc, vc) = if kvm == 0 {
                (upload(&s, &f16kv).unwrap(), upload(&s, &f16kv.iter().rev().copied().collect::<Vec<_>>()).unwrap())
            } else { (upload(&s, &q4kv).unwrap(), upload(&s, &q4kv.iter().rev().copied().collect::<Vec<_>>()).unwrap()) };
            // V do q4: a ordem invertida embaralha nibbles e escalas; as escalas precisam continuar finitas
            if kvm != 0 { let mut v = q4kv.clone(); v[..N_KV * max_ctx * 128].reverse(); s.copy_htod(&vc, &v).unwrap(); }
            // pf_attn; pf_fa (token so no fa_one); pf_fa com o bit 4 (token so no fa_pair)
            let outs: Vec<Vec<f32>> = [None, Some(0), Some(4), Some(8)].iter().map(|&fa_bits| {
                let (pg, gt) = (DevBuf::new(t * 4096 * 4).unwrap(), DevBuf::new(t * 4096 * 4).unwrap());
                let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (dq.ptr, dqkv.ptr, kc.ptr, vc.ptr, max_ctx as u32, dpos.ptr);
                let (mut a6, mut a7, mut a8, mut a9, mut a10, mut a11, mut a12) =
                    (if lists { dcl.ptr } else { 0 }, if lists { dncl.ptr } else { 0 }, 1.0f32 / 16.0, kvm | fa_bits.unwrap_or(0), pg.ptr, gt.ptr, t as i32);
                unsafe {
                    if fa_bits.is_some() {
                        s.launch(fa, Launch { grid: (N_KV as u32, t.div_ceil(2).div_ceil(FA_WARPS) as u32, 1), block: (32 * FA_WARPS as u32, 1, 1), smem: FA_SMEM as u32 },
                            &mut [arg!(a0), arg!(a1), arg!(a2), arg!(a3), arg!(a4), arg!(a5), arg!(a6), arg!(a7), arg!(a8), arg!(a9), arg!(a10), arg!(a11), arg!(a12)]).unwrap();
                    } else {
                        s.launch(attn, Launch { grid: (N_KV as u32, t as u32, 1), block: (256, 1, 1), smem: ATTN_SMEM as u32 },
                            &mut [arg!(a0), arg!(a1), arg!(a2), arg!(a3), arg!(a4), arg!(a5), arg!(a6), arg!(a7), arg!(a8), arg!(a9), arg!(a10), arg!(a11)]).unwrap();
                    }
                }
                let mut v = download(&s, &pg, t * 4096).unwrap();
                v.extend(download(&s, &gt, t * 4096).unwrap());
                v
            }).collect();
            let scale = outs[0].iter().fold(0f32, |a, b| a.max(b.abs()));
            // dequantizacao half2 do q4_0 igual bit a bit a antiga (bit 8)
            assert!(outs[1].iter().zip(&outs[3]).all(|(a, b)| a.to_bits() == b.to_bits()), "pf_fa kvm {kvm}: q4 em half2 difere do f32");
            for (k, name) in [(1, "fa_one"), (2, "fa_pair")] {
                let (mx, cs) = compare(&outs[k], &outs[0]);
                eprintln!("pf_fa ({name}) kvm {kvm} listas {lists}: cos {cs:.7} max|d| {mx:.3e} (max {scale:.3})");
                assert!(cs > 0.99999 && mx < 1e-2 * scale, "pf_fa ({name}) kvm {kvm}: cos {cs} max {mx}");
            }
        }
    }

    /// `pf_ix_score_t` (uma lane por pool) bit a bit igual ao `pf_ix_score` (um warp por pool). Sem modelo.
    #[test]
    fn pf_ix_score_t_matches() {
        let _d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let m = Module::load(king_cuda::cubin::PREFILL).unwrap();
        let (a, b) = (m.function("pf_ix_score").unwrap(), m.function("pf_ix_score_t").unwrap());
        let mut r = Rng(0x9e37_79b9);
        let (tg, pos0, scs) = (21usize, 5000usize, 1600usize);
        let qi: Vec<f32> = (0..tg * 512).map(|_| r.f() * 2.0).collect();
        let pos: Vec<u32> = (0..tg).map(|i| (pos0 + i * 3) as u32).collect();
        // anel: 512 floats de estado, depois os pools em f16 [j][128]
        let npool = 1500usize;
        let mut ring = vec![0u32; 512 + npool * 64];
        for w in ring[512..].iter_mut() { *w = (half_bits(r.f()) as u32) | ((half_bits(r.f()) as u32) << 16); }
        let (dq, dpos, dring) = (upload(&s, &qi).unwrap(), upload(&s, &pos).unwrap(), upload(&s, &ring).unwrap());
        let maxnv = (pos0 + 3 * tg + 1) >> 2;
        let outs: Vec<Vec<u32>> = [0, 1].iter().map(|&v| {
            let sc = DevBuf::new(tg * scs * 4).unwrap();
            s.copy_htod(&sc, &vec![0u32; tg * scs]).unwrap();
            let (mut e0, mut e1, mut e2, mut e3, mut e4, mut e5) = (dq.ptr, dring.ptr, dpos.ptr, sc.ptr, scs as i32, tg as i32);
            unsafe {
                if v == 0 { s.launch(a, Launch { grid: (maxnv.div_ceil(64) as u32, tg as u32, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(e0), arg!(e1), arg!(e2), arg!(e3), arg!(e4)]).unwrap(); }
                else { s.launch(b, Launch { grid: (maxnv.div_ceil(128) as u32, tg.div_ceil(8) as u32, 1), block: (128, 1, 1), smem: 0 }, &mut [arg!(e0), arg!(e1), arg!(e2), arg!(e3), arg!(e4), arg!(e5)]).unwrap(); }
            }
            download(&s, &sc, tg * scs).unwrap().into_iter().map(|f| f.to_bits()).collect()
        }).collect();
        let diff = outs[0].iter().zip(&outs[1]).filter(|(x, y)| x != y).count();
        assert!(outs[0].iter().any(|&x| x != 0));
        assert_eq!(diff, 0, "{diff} chaves diferentes de {}", outs[0].len());
    }

    /// f32 -> bits de f16 (arredondamento ao mais proximo; so valores normais pequenos, como no teste).
    fn half_bits(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let a = x.abs();
        if a < 6.1e-5 { return sign; }
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let m = b & 0x7f_ffff;
        let mut h = ((e as u32) << 10) | (m >> 13);
        if (m >> 12) & 1 == 1 { h += 1; }
        sign | h as u16
    }
}
