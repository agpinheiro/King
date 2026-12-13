//! F4a: decode rapido sobre os kernels existentes. Pesos re-arrumados (`gemv_fast::repack*`), todos os GEMV pelo
//! `Fast`, experts por `Fast::batch` com os ids do roteador no dispositivo, e o token inteiro gravado uma vez num
//! CUDA graph. O que varia por token (linha do embedding, `ple_embd`, posicao) entra por uma area pinned: o graph
//! tem copias HtoD dela e uma copia DtoH do id escolhido, entao o host so escreve a area, lanca o graph e sincroniza.
use super::*;
use crate::gemv_fast::{self as ff, Fast};
use king_cuda::{Graph, PinnedBuf};
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::time::Instant;

pub(super) mod s6;
pub(super) mod prefill;
pub(super) mod samp;
pub(super) mod hook;
pub(super) mod verify;

/// Matriz repacked: `rows x cols` (ou `n` experts de `rows x cols` consecutivos).
struct FMat { buf: DevBuf, ty: GgmlType, rows: usize, cols: usize }
/// `fused`: `up` e o hc_up Q6_K permutado do kernel `hc_up` (fundido com hc_split e hc_pre).
/// `upv`: o mesmo hc_up sem a permutacao (V0b `Vdense::hc`, so com QR_VPATH=1 e `fused`).
struct FHc { norm: DevBuf, down: FMat, up: FMat, fused: bool, upv: Option<FMat> }
enum FMixer {
    Gdn { qkvz: FMat, ba: FMat, out: FMat, w: GdnWeights },
    /// `qkv` = attn_q ; attn_k ; attn_v empilhados (mesmo tipo e x): saida `[q|gate 8192][k 512][v 512]`.
    Attn { qkv: FMat, o: FMat, qn: DevBuf, kn: DevBuf },
}
struct FLayer {
    hc: [FHc; 2], mixer: FMixer, /// router (256 linhas) + gate do shared expert (linha 256): `logits_r[256]` e o logit do gate.
    router: FMat, sh_gu: FMat, sh_down: FMat,
    /// gate;up por expert (1024 linhas, saida `[gate 512 | up 512]`) e down.
    exp_gu: FMat, exp_down: FMat,
}

// Area pinned: [ple_embd: 2048 f32][token de entrada: i32][pos: u32][id escolhido: i32 (-1 = ainda nao chegou)]
const OFF_EMB: usize = 0;
const OFF_TIN: usize = 2048 * 4;
const OFF_POS: usize = OFF_TIN + 4;
const OFF_TOK: usize = OFF_POS + 4;
/// Flag que o kernel `wait_flag` do graph B espera (a GPU le pela memoria mapeada).
const OFF_FLAG: usize = OFF_TOK + 4;
/// King Engine (`decode_s6`): err[0..3] do kernel (copia DtoH: erro e a estatistica da cabeca), numero de sequencia das linhas PLE (o kernel espera ele na
/// camada da PLE) e as 16 linhas IQ4_NL cruas que o host copia do mmap enquanto a camada 0 roda (16 x 72 B, alinhadas a 16).
const OFF_ERR: usize = OFF_FLAG + 4;
const OFF_PSEQ: usize = OFF_ERR + 12;
const OFF_PROWS: usize = (OFF_PSEQ + 4).next_multiple_of(16);
const PROWS_BYTES: usize = 16 * 72;
/// A linha do `token_embd` do token (King Engine sem a tabela residente, `embed_src`): sobe dali para `erow` numa copia
/// assincrona de verdade (de memoria paginavel o WDDM cobrava ~15-20 us por copia).
const OFF_EROW: usize = (OFF_PROWS + PROWS_BYTES).next_multiple_of(16);
const STAGE_BYTES: usize = OFF_EROW + EROW;
/// Blocos do argmax multi-bloco.
const ARGMAX_G: u32 = 96;
const QKV_ROWS: usize = 8192 + 512 + 512;
/// Bytes de uma linha do `token_embd` Q5_K (2048 = 8 blocos de 176).
pub(super) const EROW: usize = 8 * 176;

pub(super) struct FastW {
    fast: Fast, layers: Vec<FLayer>, head_hc: FHc,
    /// output.weight (Q6_K). Com `QR_HEAD_Q6=host` o buffer e uma vista de `head_host` (memoria do host fixada e mapeada,
    /// lida pelo PCIe; s6/head.rs): `ManuallyDrop` para a vista nao ser devolvida como VRAM (`Drop for FastW`).
    head_out: std::mem::ManuallyDrop<FMat>, head_host: Option<PinnedBuf>,
    stage: PinnedBuf, use_graph: bool,
    /// `token_embd` (Q5_K, 350 MiB) residente: o graph le a linha de `b.tok` no dispositivo. So existe com o graph
    /// (`mk` = 0, subida no `set_mk`) ou com `QR_TBL=1`: no King Engine e no prefill o host ja sabe o token e sobe so a
    /// linha (`erow`, indice `zi` = 0) para o mesmo `embed_q5k`, bit a bit igual.
    tbl: Option<DevBuf>, vocab: usize, erow: DevBuf, zi: DevBuf,
    /// Parciais do argmax multi-bloco e o contador do ultimo bloco.
    pv: DevBuf, pi: DevBuf, cnt: DevBuf,
    /// Dois graphs por token: A = embedding + camadas antes da PLE (so depende do id no dispositivo), B = o resto.
    graphs: RefCell<Option<(Graph, Graph)>>,
    /// O A do proximo token ja foi lancado (o host nao sabia o id ainda); `last_id` = o id que ele usa.
    pending: Cell<bool>, last_id: Cell<u32>, seen: Cell<Option<Instant>>,
    /// King Engine: ultimo numero de sequencia das linhas PLE na area (so cresce; o kernel compara com igualdade).
    /// `ple_pre` (`QR_PLE_PRE=1`): o `ple_embd` volta a ser montado no host antes do lancamento (o caminho antigo, para A/B).
    pseq: Cell<u32>, ple_pre: Cell<bool>,
    /// `mk` = 2: o decode vai pelo King Engine (S6, `s6.rs`; padrao), montado no primeiro token sobre estes mesmos pesos;
    /// 0: pelo graph (`QR_MK=0`, ou GPU com menos de `s6::NSM_MIN` SMs). `ke` = o layout do King Engine nesta GPU.
    mk: u8, ke: Option<s6::Layout>, s6: std::cell::OnceCell<s6::S6>,
    /// Kernels do prefill em lote (`prefill.rs`), carregados no primeiro uso.
    pf: std::cell::OnceCell<prefill::PfK>,
    /// Verificacao fora do S6 (`QR_VPATH=1`, `verify.rs`): workspace e estado de rascunho, no primeiro uso.
    vk: std::cell::OnceCell<verify::VerK>,
    /// Kernels do sampling na GPU (`samp.rs`), carregados no primeiro uso.
    samp: std::cell::OnceCell<crate::sampler::GpuSampler>,
}
impl Drop for FastW {
    fn drop(&mut self) {
        // SAFETY: head_out nao e usado depois; com head_host ele e so uma vista (liberada com o PinnedBuf)
        if self.head_host.is_none() { unsafe { std::mem::ManuallyDrop::drop(&mut self.head_out) } }
    }
}
impl FastW {
    /// Endereco do `g_rdel` do King Engine, se montado.
    pub(super) fn s6_rdel(&self) -> Res<Option<u64>> { self.s6.get().map(|k| k.rdel_ptr()).transpose() }
    pub(super) fn pending(&self) -> bool { self.pending.get() }
    pub(super) fn mk_level(&self) -> u8 { self.mk }
    /// Liga o King Engine (se a GPU o roda) ou volta para o graph, que precisa da tabela `tbl` (`raw`) inteira.
    pub(super) fn set_mk(&mut self, on: bool, s: &Stream, raw: &[u8]) -> Res<()> {
        self.mk = if on && self.ke.is_some() { 2 } else { 0 };
        if self.mk == 0 && self.tbl.is_none() { self.tbl = Some(upload(s, raw).map_err(e)?); }
        Ok(())
    }
    /// Tabela e ponteiro do indice para o `embed_q5k` do token `tok` (que o host conhece): a tabela residente com
    /// `tokp`, ou a linha do token copiada para `erow` com o indice 0.
    pub(super) fn embed_src(&self, s: &Stream, raw: &[u8], tok: u32, tokp: u64) -> Res<(u64, u64, i32)> {
        if let Some(t) = &self.tbl { return Ok((t.ptr, tokp, self.vocab as i32)); }
        // fora do vocabulario o kernel le a linha 0; aqui tambem
        let t = if (tok as usize) < self.vocab { tok as usize } else { 0 };
        // SAFETY: area pinned com STAGE_BYTES; o passo anterior sincronizou, nenhuma copia pendente le esta parte.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.stage.as_ptr().add(OFF_EROW), EROW) };
        dst.copy_from_slice(&raw[t * EROW..(t + 1) * EROW]);
        s.copy_htod(&self.erow, dst).map_err(e)?;
        Ok((self.erow.ptr, self.zi.ptr, 1))
    }
    /// Libera o `wait_flag` do graph B: o `ple_embd` na area ja esta escrito.
    fn release(&self) {
        // SAFETY: area pinned com STAGE_BYTES; OFF_FLAG alinhado a 4.
        unsafe { self.stage.as_ptr().add(OFF_FLAG).cast::<u32>().write_volatile(1) }
    }
}

type Hook<'a> = &'a mut dyn FnMut(usize, &Stream, &DevBuf) -> Res<()>;

impl<'g> Model<'g> {
    // ------------------------------------------------------------ carga

    /// Uma matriz (ou varias empilhadas, mesmo tipo e `cols`) lida do GGUF, repacked e enviada.
    fn fmat(&self, names: &[&str]) -> Res<FMat> {
        let ts = names.iter().map(|n| self.g.tensor(n).ok_or(format!("{n} ausente"))).collect::<Res<Vec<_>>>()?;
        let ty = ty_from_gguf(ts[0].info.ty).ok_or(format!("{}: tipo sem GEMV", names[0]))?;
        let cols = ts[0].info.shape[0] as usize;
        let mut rows = 0;
        for (t, n) in ts.iter().zip(names) {
            if t.info.ty != ts[0].info.ty || t.info.shape.len() != 2 || t.info.shape[0] as usize != cols { return Err(format!("{n}: nao empilha com {}", names[0])); }
            rows += t.info.shape[1] as usize;
        }
        let src: Cow<[u8]> = if ts.len() == 1 { Cow::Borrowed(ts[0].data) } else { Cow::Owned(ts.iter().flat_map(|t| t.data.iter().copied()).collect()) };
        let packed = ff::repack(ty, &src, rows, cols).map_err(|m| format!("{}: {m}", names[0]))?;
        Ok(FMat { buf: upload(&self.s, &packed).map_err(e)?, ty, rows, cols })
    }

    /// ffn_gate_inp (F32 256x2048) com o ffn_gate_inp_shexp (F32 2048) como linha 256: um GEMV so para os dois.
    fn frouter(&self, il: usize) -> Res<FMat> {
        let t = |n: &str, len: usize| {
            let n = format!("blk.{il}.{n}.weight");
            let t = self.g.tensor(&n).ok_or(format!("{n} ausente"))?;
            if t.info.ty != king_gguf::GgmlType::F32 || t.data.len() != len * 4 { return Err(format!("{n}: esperado F32 x {len}")); }
            Ok(t.data)
        };
        let src = [t("ffn_gate_inp", N_EXPERT * N_EMBD)?, t("ffn_gate_inp_shexp", N_EMBD)?].concat();
        let packed = ff::repack(GgmlType::F32, &src, N_ROUTER, N_EMBD)?;
        Ok(FMat { buf: upload(&self.s, &packed).map_err(e)?, ty: GgmlType::F32, rows: N_ROUTER, cols: N_EMBD })
    }

    /// gate;up (por expert, empilhados) e down de todos os experts de uma camada.
    fn fexperts(&self, il: usize) -> Res<(FMat, FMat)> {
        let t = |n: &str| { let n = format!("blk.{il}.{n}.weight"); self.g.tensor(&n).ok_or(format!("{n} ausente")) };
        let (g, u, d) = (t("ffn_gate_exps")?, t("ffn_up_exps")?, t("ffn_down_exps")?);
        let (gty, dty) = (ty_from_gguf(g.info.ty).ok_or("gate_exps: tipo")?, ty_from_gguf(d.info.ty).ok_or("down_exps: tipo")?);
        if g.info.ty != u.info.ty || g.info.shape != u.info.shape { return Err(format!("blk.{il}: gate/up_exps diferentes")); }
        let (cols, rows, n) = (g.info.shape[0] as usize, g.info.shape[1] as usize, g.info.shape[2] as usize);
        if d.info.shape != [rows as u64, cols as u64, n as u64] { return Err(format!("blk.{il}: down_exps {:?}", d.info.shape)); }
        let gu = ff::repack_gate_up(gty, g.data, u.data, n, rows, cols)?;
        let dn = ff::repack_many(dty, d.data, n, cols, rows)?;
        Ok((FMat { buf: upload(&self.s, &gu).map_err(e)?, ty: gty, rows: 2 * rows, cols },
            FMat { buf: upload(&self.s, &dn).map_err(e)?, ty: dty, rows: cols, cols: rows }))
    }

    fn fhc(&self, il: usize, side: &str) -> Res<FHc> {
        let (norm, down) = (self.f32t(&format!("blk.{il}.hc_{side}_norm.weight"), R_LEN)?, self.fmat(&[&format!("blk.{il}.hc_{side}_down_inject.weight")])?);
        let (up, fused) = self.fhc_up(&format!("blk.{il}.hc_{side}_up.weight"))?;
        let upv = if fused && std::env::var("QR_VPATH").is_ok_and(|v| v == "1" || v == "2") { Some(self.fmat(&[&format!("blk.{il}.hc_{side}_up.weight")])?) } else { None };
        Ok(FHc { norm, down, up, fused, upv })
    }

    /// hc_up: Q6_K 8192x256 -> permuta as linhas (e*4+s <- s*2048+e) para o kernel fundido; senao, `fmat` normal.
    fn fhc_up(&self, name: &str) -> Res<(FMat, bool)> {
        let t = self.g.tensor(name).ok_or(format!("{name} ausente"))?;
        if std::env::var("QR_NOFUSE").is_ok_and(|v| v == "1") || t.info.ty != king_gguf::GgmlType::Q6K || t.info.shape != [256, 8192] { return Ok((self.fmat(&[name])?, false)); }
        let rb = GgmlType::Q6K.row_bytes(256);
        let mut perm = vec![0u8; t.data.len()];
        for s in 0..4 { for ee in 0..2048 { perm[(ee * 4 + s) * rb..][..rb].copy_from_slice(&t.data[(s * 2048 + ee) * rb..][..rb]); } }
        let packed = ff::repack(GgmlType::Q6K, &perm, 8192, 256).map_err(|m| format!("{name}: {m}"))?;
        Ok((FMat { buf: upload(&self.s, &packed).map_err(e)?, ty: GgmlType::Q6K, rows: 8192, cols: 256 }, true))
    }

    fn load_flayer(&self, il: usize) -> Res<FLayer> {
        let n = |t: &str| format!("blk.{il}.{t}.weight");
        let mixer = if self.hp.recurrent_layers[il] {
            FMixer::Gdn {
                qkvz: self.fmat(&[&n("attn_qkv_gate")])?, ba: self.fmat(&[&n("ssm_beta_alpha")])?,
                out: self.fmat(&[&n("ssm_out")])?, w: GdnWeights::load(&self.s, self.g, il)?,
            }
        } else {
            let qkv = self.fmat(&[&n("attn_q"), &n("attn_k"), &n("attn_v")])?;
            if qkv.rows != QKV_ROWS { return Err(format!("blk.{il}: q;k;v com {} linhas", qkv.rows)); }
            FMixer::Attn { qkv, o: self.fmat(&[&n("attn_output")])?, qn: self.f32t(&n("attn_q_norm"), HEAD_DIM)?, kn: self.f32t(&n("attn_k_norm"), HEAD_DIM)? }
        };
        let (exp_gu, exp_down) = self.fexperts(il)?;
        Ok(FLayer {
            hc: [self.fhc(il, "attn")?, self.fhc(il, "ffn")?], mixer, router: self.frouter(il)?,
            sh_gu: self.fmat(&[&n("ffn_gate_shexp"), &n("ffn_up_shexp")])?, sh_down: self.fmat(&[&n("ffn_down_shexp")])?,
            exp_gu, exp_down,
        })
    }

    pub(super) fn load_fast(&self) -> Res<FastW> {
        let layers = (0..N_LAYER).map(|il| self.load_flayer(il)).collect::<Res<Vec<_>>>()?;
        let (head_up, head_fused) = self.fhc_up("output_hc_up.weight")?;
        let head_hc = FHc { norm: self.f32t("output_hc_norm.weight", R_LEN)?, down: self.fmat(&["output_hc_down.weight"])?, up: head_up, fused: head_fused, upv: None };
        let (raw, vocab) = self.te.raw().ok_or("token_embd nao e Q5_K")?;
        let (cnt, zero) = (DevBuf::new(4).map_err(e)?, DevBuf::new(4).map_err(e)?);
        self.s.memset(&cnt, 0).map_err(e)?;
        self.s.memset(&zero, 0).map_err(e)?;
        // King Engine por padrao. Ele nao tem limite de contexto proprio (acima de 2048 vira flash-decoding, ate o KV);
        // o que o impede e a GPU: o lancamento cooperativo precisa de um bloco residente por SM, e o layout de NSM_MIN SMs.
        let mk = match std::env::var("QR_MK").as_deref() {
            Ok("0") => 0,
            Ok("1") => { eprintln!("QR_MK=1: o motor S4 foi removido; usando o King Engine"); 2 }
            Ok("2") | Err(_) => 2,
            Ok(v) => return Err(format!("QR_MK={v}: use 0 (CUDA graph) ou 2 (King Engine, o padrao)")),
        };
        let ke = s6::pick_layout(&self.dev)?;
        if mk == 2 && let Err(why) = &ke {
            eprintln!("King Engine indisponivel ({why}); decode pelo CUDA graph{}",
                      if self.max_ctx > crate::attn::MAX_CELLS { format!(" (que so cobre {} posicoes)", crate::attn::MAX_CELLS) } else { String::new() });
        }
        let ke = ke.ok();
        let mk = if ke.is_some() { mk } else { 0 };
        let (head_out, head_host) = self.head_q6(mk)?;
        if head_out.cols != N_EMBD || head_out.rows != self.b.logits.bytes / 4 { return Err(format!("output.weight {}x{}", head_out.rows, head_out.cols)); }
        Ok(FastW {
            fast: Fast::new().map_err(e)?, layers, head_hc, head_out, head_host, stage: PinnedBuf::new(STAGE_BYTES).map_err(e)?,
            use_graph: !std::env::var("QR_NO_GRAPH").is_ok_and(|v| v == "1"),
            // sem a tabela na GPU as linhas saem do mmap token a token: pede as paginas ja, como o upload fazia na carga
            // (senao, com o cache de paginas frio, cada token novo e uma falta de pagina em serie)
            tbl: if mk == 0 || std::env::var("QR_TBL").is_ok_and(|v| v == "1") { Some(upload(&self.s, raw).map_err(e)?) } else { crate::ple::prefetch(&[raw]); None },
            vocab, erow: DevBuf::new(EROW).map_err(e)?, zi: zero, pv: DevBuf::new(ARGMAX_G as usize * 4).map_err(e)?,
            pi: DevBuf::new(ARGMAX_G as usize * 4).map_err(e)?, cnt,
            graphs: RefCell::new(None), pending: Cell::new(false), last_id: Cell::new(0), seen: Cell::new(None),
            pseq: Cell::new(0), ple_pre: Cell::new(std::env::var("QR_PLE_PRE").is_ok_and(|v| v == "1")),
            mk, ke, s6: std::cell::OnceCell::new(), pf: std::cell::OnceCell::new(), vk: std::cell::OnceCell::new(), samp: std::cell::OnceCell::new(),
        })
    }

    // ------------------------------------------------------------ forward (so enfileira; nada le o dispositivo)

    fn fmm(&self, fw: &FastW, m: &FMat, x: u64, y: u64) -> Res<()> {
        fw.fast.gemv(&self.s, m.ty, m.buf.ptr, x, y, m.rows, m.cols).map_err(e)
    }

    /// `normed`: o `hc_post` anterior ja deixou `xn = hc_norm(R)` (hc_post_norm).
    fn fhc_mix(&self, fw: &FastW, hc: &FHc, head: bool, normed: bool) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        if !normed { self.hcm.hc_norm(s, &b.r, &hc.norm, &b.xn).map_err(e)?; }
        self.fmm(fw, &hc.down, b.xn.ptr, b.li.ptr)?;
        let out = if head { &b.c } else { &b.a };
        if hc.fused { return fw.fast.hc_up(s, hc.up.buf.ptr, b.li.ptr, b.xn.ptr, out.ptr, b.inj.ptr).map_err(e); }
        self.hcm.hc_split(s, &b.li, &b.lo, &b.inj).map_err(e)?;
        self.fmm(fw, &hc.up, b.lo.ptr, b.gate.ptr)?;
        self.hcm.hc_pre(s, &b.xn, &b.gate, out).map_err(e)
    }

    fn flayer(&self, fw: &FastW, il: usize) -> Res<()> {
        let (s, b, lw) = (&self.s, &self.b, &fw.layers[il]);
        self.fhc_mix(fw, &lw.hc[0], false, il != 0 && il != self.ple_il)?;
        match &lw.mixer {
            FMixer::Gdn { qkvz, ba, out, w } => {
                self.fmm(fw, qkvz, b.a.ptr, b.qkvz.ptr)?;
                self.fmm(fw, ba, b.a.ptr, b.ba.ptr)?;
                gdn_decode(&self.gdn_k, s, w, self.gdn[il].as_ref().unwrap(), &b.gscr, &b.qkvz, &b.ba, &b.gy).map_err(e)?;
                self.fmm(fw, out, b.gy.ptr, b.y.ptr)?;
            }
            FMixer::Attn { qkv, o, qn, kn } => {
                let kv = self.kv[il].as_ref().unwrap();
                self.fmm(fw, qkv, b.a.ptr, b.qkv.ptr)?;
                let (q, k, v) = (b.qkv.ptr, b.qkv.ptr + 8192 * 4, b.qkv.ptr + 8704 * 4);
                self.attn.prep_ptrs(s, q, k, v, qn, kn, 0, b.pos.ptr, kv, &b.prep).map_err(e)?;
                self.attn.decode_ptrs(s, b.prep.q_rope.ptr, q, kv, 1, b.pos.ptr, b.pregate.ptr, b.gated.ptr).map_err(e)?;
                self.fmm(fw, o, b.gated.ptr, b.y.ptr)?;
            }
        }
        self.hcm.hc_post_norm(s, &b.y, &b.r, &b.inj, &lw.hc[1].norm, &b.xn).map_err(e)?;

        self.fhc_mix(fw, &lw.hc[1], false, true)?;
        self.fmm(fw, &lw.router, b.a.ptr, b.logits_r.ptr)?;
        self.hcm.moe_route(s, &b.logits_r, &b.ids, &b.wts).map_err(e)?;
        let (g, d) = (&lw.exp_gu, &lw.exp_down);
        fw.fast.batch(s, g.ty, g.buf.ptr, b.ids.ptr, N_USED, b.a.ptr, 0, b.gu.ptr, g.rows, g.cols).map_err(e)?;
        // o down le o gate-up cru e monta silu(gate)*up no staging de x
        fw.fast.batch_y_sw(s, d.ty, d.buf.ptr, b.ids.ptr, N_USED, b.gu.ptr, 2 * N_FF, 1, b.ed.ptr, d.rows, d.cols, true).map_err(e)?;
        self.fmm(fw, &lw.sh_gu, b.a.ptr, b.sgu.ptr)?;
        fw.fast.batch_y_sw(s, lw.sh_down.ty, lw.sh_down.buf.ptr, 0, 1, b.sgu.ptr, 0, 1, b.sh.ptr, lw.sh_down.rows, lw.sh_down.cols, true).map_err(e)?;
        // o proximo HC_MIX (camada seguinte ou cabeca) so ganha o norm fundido se nada mexe em R no meio (a PLE mexe)
        let next = if il + 1 < N_LAYER { &fw.layers[il + 1].hc[0].norm } else { &fw.head_hc.norm };
        let sgate = b.logits_r.ptr + (N_EXPERT * 4) as u64;
        if il + 1 != self.ple_il { self.hcm.moe_post_norm(s, &b.ed, &b.wts, &b.sh, sgate, &b.r, &b.inj, next, &b.xn).map_err(e) }
        else {
            self.hcm.moe_out_p(s, &b.ed, &b.wts, &b.sh, sgate, &b.moe, &b.ffn).map_err(e)?;
            self.hcm.hc_post(s, &b.ffn, &b.r, &b.inj, &b.r).map_err(e)
        }
    }

    /// HC final -> output.weight -> argmax (multi-bloco; tambem soma 1 em `pos`) -> id na area pinned.
    fn fhead(&self, fw: &FastW) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        self.fhc_mix(fw, &fw.head_hc, true, self.ple_il != N_LAYER)?;
        self.fmm(fw, &fw.head_out, b.c.ptr, b.logits.ptr)?;
        let (mut x, mut n, mut pv, mut pi, mut cnt, mut o, mut pp) = (b.logits.ptr, (b.logits.bytes / 4) as i32, fw.pv.ptr, fw.pi.ptr, fw.cnt.ptr, b.tok.ptr, b.pos.ptr);
        // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*).
        unsafe { s.launch(self.argmax_mb, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(n), arg!(pv), arg!(pi), arg!(cnt), arg!(o), arg!(pp)]).map_err(e)?; }
        // SAFETY: area pinned com STAGE_BYTES; OFF_TOK alinhado a 4.
        let id = unsafe { std::slice::from_raw_parts_mut(fw.stage.as_ptr().add(OFF_TOK).cast::<i32>(), 1) };
        s.copy_dtoh(id, &b.tok).map_err(e)
    }

    /// Parte A do token: embedding (da linha `b.tok`, no dispositivo) nas 4 streams e as camadas antes da PLE.
    fn fenqueue_a(&self, fw: &FastW, hook: &mut Option<Hook>) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        // o graph so roda com `mk` = 0, e ai a tabela existe (`load_fast`/`set_mk`)
        let (mut t, mut tp, mut v, mut r) = (fw.tbl.as_ref().ok_or("graph sem token_embd na GPU")?.ptr, b.tok.ptr, fw.vocab as i32, b.r.ptr);
        // SAFETY: embed_q5k(const uchar*, const int*, int, float*); grid 8 x 256 = 2048 elementos.
        unsafe { s.launch(self.embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(t), arg!(tp), arg!(v), arg!(r)]).map_err(e)?; }
        for il in 0..self.ple_il {
            self.flayer(fw, il)?;
            if let Some(h) = hook.as_mut() { h(il, s, &b.r)?; }
        }
        Ok(())
    }

    /// Parte B: `ple_embd` (da area pinned, ja calculado pelo host), PLE, camadas restantes e cabeca.
    fn fenqueue_b(&self, fw: &FastW, hook: &mut Option<Hook>) -> Res<()> {
        let (s, b) = (&self.s, &self.b);
        let mut fp = fw.stage.dev_ptr + OFF_FLAG as u64;
        // SAFETY: wait_flag(volatile unsigned*) sobre a flag da area pinned mapeada.
        unsafe { s.launch(self.wait_flag, Launch { grid: (1, 1, 1), block: (1, 1, 1), smem: 0 }, &mut [arg!(fp)]).map_err(e)?; }
        // SAFETY: area pinned com STAGE_BYTES; offsets alinhados a 4.
        unsafe { s.copy_htod(&self.ple.emb, std::slice::from_raw_parts(fw.stage.as_ptr().add(OFF_EMB).cast::<f32>(), 2048)).map_err(e)?; }
        self.ple.step_dev(s, &b.r)?;
        for il in self.ple_il..N_LAYER {
            self.flayer(fw, il)?;
            if let Some(h) = hook.as_mut() { h(il, s, &b.r)?; }
        }
        self.fhead(fw)
    }

    /// Um passo no caminho rapido. Com graph (sem `hook`, depois do 1o token, que roda direto e captura A e B): o host
    /// escreve o `ple_embd` na area e lanca B; com `more` ainda lanca o A do proximo token (so depende do id no
    /// dispositivo) antes de esperar o id, e o proximo `decode_fast` encontra A em andamento (`pending`).
    pub(super) fn decode_fast(&mut self, tok: u32, mut hook: Option<Hook>, more: bool) -> Res<u32> {
        if self.fast.as_ref().unwrap().mk == 2 { return self.decode_s6(tok, hook, None); }
        self.head_stale.set(false);
        let t0 = Instant::now();
        let pos = self.tokens.len();
        let cap = crate::attn::MAX_CELLS.min(self.kv.iter().flatten().next().map_or(usize::MAX, |k| k.max_ctx));
        if pos >= cap { return Err(format!("posicao {pos}: o cache/kernel de atencao cobre {cap} celulas")); }
        let fw = self.fast.as_ref().unwrap();
        let pend = fw.pending.get();
        if pend && fw.last_id.get() != tok { return Err(format!("decode_chain: o token {tok} nao e o id {} que o A lancado usa", fw.last_id.get())); }
        let emb = self.ple_embd(tok)?;
        self.tokens.push(tok);
        let p = fw.stage.as_ptr();
        // SAFETY: area pinned com STAGE_BYTES; a anterior ja foi lida (o id chegou) e nenhuma copia pendente a le.
        unsafe {
            std::ptr::copy_nonoverlapping(emb.as_ptr(), p.add(OFF_EMB).cast::<f32>(), 2048);
            p.add(OFF_TOK).cast::<i32>().write_volatile(-1);
            if !pend {
                p.add(OFF_TIN).cast::<i32>().write(tok as i32);
                p.add(OFF_POS).cast::<u32>().write(pos as u32);
            }
        }
        let t1 = Instant::now();
        let s = &self.s;
        let ready = fw.graphs.borrow().is_some();
        let id;
        if ready && hook.is_none() {
            let gr = fw.graphs.borrow();
            let (ga, gb) = gr.as_ref().unwrap();
            if !pend { self.upload_in(fw)?; ga.launch(s).map_err(e)?; gb.launch(s).map_err(e)?; }
            fw.release(); // B (ja lancado) pode seguir: o ple_embd esta na area
            let t2 = Instant::now();
            if let Some(sn) = fw.seen.take() { let mut tm = self.timing.get(); tm.crit += (t2 - sn).as_secs_f64(); tm.crit_n += 1; self.timing.set(tm); }
            if more {
                // o proximo token inteiro (A e B) vai para o stream agora; seu B fica parado no wait_flag ate o proximo decode
                ga.launch(s).map_err(e)?; gb.launch(s).map_err(e)?;
                fw.pending.set(true);
                // SAFETY: OFF_TOK alinhado; o DtoH do graph B escreve ali.
                let idp = unsafe { p.add(OFF_TOK).cast::<i32>() };
                let w = Instant::now();
                id = loop {
                    let v = unsafe { idp.read_volatile() };
                    if v != -1 { break v; }
                    if w.elapsed().as_secs() >= 10 { return Err("timeout esperando o id do graph".into()); }
                    std::hint::spin_loop();
                };
                fw.seen.set(Some(Instant::now()));
                fw.last_id.set(id as u32);
            } else {
                fw.pending.set(false);
                s.sync().map_err(e)?;
                // SAFETY: idem; o DtoH terminou no sync.
                id = unsafe { p.add(OFF_TOK).cast::<i32>().read() };
            }
            let t3 = Instant::now();
            let mut tm = self.timing.get();
            tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
            self.timing.set(tm);
            return Ok(id as u32);
        }
        // Direto (1o token, hook ou QR_NO_GRAPH): A e B em sequencia, sync, e capturar se for o caso.
        self.upload_in(fw)?;
        fw.release();
        self.fenqueue_a(fw, &mut hook)?;
        self.fenqueue_b(fw, &mut hook)?;
        let t2 = Instant::now();
        s.sync().map_err(e)?;
        if hook.is_none() && fw.use_graph {
            s.begin_capture().map_err(e)?;
            let ra = self.fenqueue_a(fw, &mut hook);
            let ga = s.end_capture().map_err(e);
            ra?;
            s.begin_capture().map_err(e)?;
            let rb = self.fenqueue_b(fw, &mut hook);
            let gb = s.end_capture().map_err(e);
            rb?;
            *fw.graphs.borrow_mut() = Some((ga?, gb?));
        }
        let t3 = Instant::now();
        let mut tm = self.timing.get();
        tm.prep += (t1 - t0).as_secs_f64(); tm.launch += (t2 - t1).as_secs_f64(); tm.wait += (t3 - t2).as_secs_f64(); tm.tokens += 1;
        self.timing.set(tm);
        // SAFETY: idem; o DtoH terminou no sync.
        Ok(unsafe { p.add(OFF_TOK).cast::<i32>().read() } as u32)
    }

    /// Aneis f32 [4][128] do indexer QSA (inicio do estado de cada camada de atencao), se o S6 ja foi montado com QSA.
    pub(super) fn qsa_rings(&self) -> Vec<(u64, usize)> {
        self.fast.as_ref().and_then(|f| f.s6.get()).map_or(vec![], |k| k.ix.iter().flatten().map(|x| (x[2], 2048)).collect())
    }

    /// Token de entrada e posicao da area pinned para o dispositivo (fora do graph: so quando o host os conhece primeiro).
    fn upload_in(&self, fw: &FastW) -> Res<()> {
        // SAFETY: area pinned com STAGE_BYTES; offsets alinhados a 4.
        unsafe {
            let p = fw.stage.as_ptr();
            self.s.copy_htod(&self.b.tok, std::slice::from_raw_parts(p.add(OFF_TIN).cast::<i32>(), 1)).map_err(e)?;
            self.s.copy_htod(&self.b.pos, std::slice::from_raw_parts(p.add(OFF_POS).cast::<u32>(), 1)).map_err(e)?;
        }
        Ok(())
    }
}

/// Bytes que um token precisa ler/escrever na GPU, por grupo (do GGUF e dos estados, nao de uma tabela):
/// pesos realmente lidos (8 de 256 experts; indexer, `token_embd` e a tabela PLE nao entram), estado GDN lido e
/// escrito, historico da conv do PLE, e o KV (f16 ou q4_0, `QR_KV`) das camadas de atencao ate a posicao `pos` (inclusive).
pub fn token_bytes(g: &Gguf, pos: usize) -> Res<Vec<(&'static str, u64)>> {
    let hp = g.hparams().map_err(e)?;
    let mut acc: Vec<(&'static str, u64)> = ["GDN denso (qkv_gate, ssm_out, beta_alpha, conv)", "experts roteados (8 de 256)", "output", "hyper-connections",
        "atencao q/k/v/o", "shared expert", "roteador (F32)", "PLE (key/value/conv/norms)", "pequenos (norms, ssm_a, dt)", "estado GDN (r+w)", "KV (lido)"]
        .iter().map(|&n| (n, 0)).collect();
    for t in g.tensors() {
        let nb = t.nbytes.unwrap_or(0);
        let (blk, rest) = match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((i, rest)) => (i.parse::<usize>().ok(), rest),
            None => (None, t.name.as_str()),
        };
        if blk.is_some_and(|i| i >= N_LAYER) { continue; } // camada de MTP
        let (grp, bytes) = match rest {
            r if r.ends_with("_exps.weight") => (1, nb * N_USED as u64 / N_EXPERT as u64),
            "attn_qkv_gate.weight" | "ssm_out.weight" | "ssm_beta_alpha.weight" | "ssm_conv1d.weight" => (0, nb),
            "output.weight" => (2, nb),
            r if r.starts_with("hc_") || r.starts_with("output_hc") => (3, nb),
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => (4, nb),
            r if r.contains("shexp") => (5, nb),
            "ffn_gate_inp.weight" => (6, nb),
            r if r.starts_with("ple_") => (7, nb),
            "ssm_a" | "ssm_dt.bias" | "ssm_norm.weight" | "attn_q_norm.weight" | "attn_k_norm.weight" => (8, nb),
            _ => continue, // indexer (nao roda abaixo de ~2k), token_embd e per_layer_token_embd (CPU), nextn
        };
        acc[grp].1 += bytes;
    }
    let n_gdn = hp.recurrent_layers[..N_LAYER].iter().filter(|&&r| r).count() as u64;
    acc[7].1 += 2 * 9 * (R_LEN as u64) * 4; // historico da conv do PLE: lido e escrito
    acc[9].1 = n_gdn * 2 * ((S_LEN * crate::gdn::s_elem() + CONV_STATE_LEN * 4) as u64);
    acc[10].1 = (N_LAYER as u64 - n_gdn) * (pos as u64 + 1) * KvType::from_env()?.token_bytes() as u64;
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use king_cuda::{cubin, Device, Module};

    fn rng(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }

    /// `embed_q5k` sai bit a bit igual ao `dequant_row` da CPU (3 tokens de uma tabela sintetica) e `argmax_mb` acha o
    /// mesmo indice que a CPU, inclusive com empates (menor indice) e em chamadas repetidas (o contador volta a zero).
    #[test]
    fn embed_and_argmax_match_cpu() {
        let _dev = Device::new().unwrap();
        let (m, s) = (Module::load(cubin::FORWARD).unwrap(), Stream::new().unwrap());
        let (embed, amax) = (m.function("embed_q5k").unwrap(), m.function("argmax_mb").unwrap());
        let mut st = 0x9e3779b97f4a7c15u64;
        let vocab = 3usize;
        let mut tbl = vec![0u8; vocab * 8 * 176];
        for b in tbl.chunks_exact_mut(176) {
            for x in b.iter_mut() { *x = rng(&mut st) as u8; }
            b[0..2].copy_from_slice(&f32_to_f16(0.01 + (rng(&mut st) % 100) as f32 * 1e-4).to_le_bytes());
            b[2..4].copy_from_slice(&f32_to_f16(0.02 + (rng(&mut st) % 100) as f32 * 1e-4).to_le_bytes());
        }
        let (dt, dr, dtok) = (upload(&s, &tbl).unwrap(), DevBuf::new(R_LEN * 4).unwrap(), DevBuf::new(4).unwrap());
        for tok in [2i32, 0, 1] {
            s.copy_htod(&dtok, &[tok]).unwrap();
            let (mut t, mut tp, mut v, mut r) = (dt.ptr, dtok.ptr, vocab as i32, dr.ptr);
            unsafe { s.launch(embed, Launch { grid: (8, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(t), arg!(tp), arg!(v), arg!(r)]).unwrap(); }
            let got = crate::download(&s, &dr, R_LEN).unwrap();
            let mut want = vec![0f32; N_EMBD];
            king_quant::dequant_row(king_quant::GgmlType::Q5K, &tbl[tok as usize * 8 * 176..(tok as usize + 1) * 8 * 176], &mut want).unwrap();
            for sidx in 0..4 { assert!(got[sidx * N_EMBD..(sidx + 1) * N_EMBD].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tok {tok} stream {sidx}"); }
        }
        let n = 248320usize;
        let (dx, pv, pi, cnt, out, pos) = (DevBuf::new(n * 4).unwrap(), DevBuf::new(ARGMAX_G as usize * 4).unwrap(), DevBuf::new(ARGMAX_G as usize * 4).unwrap(), DevBuf::new(4).unwrap(), DevBuf::new(4).unwrap(), DevBuf::new(4).unwrap());
        s.memset(&cnt, 0).unwrap();
        s.copy_htod(&pos, &[7u32]).unwrap();
        for round in 0..4u32 {
            let mut x: Vec<f32> = (0..n).map(|_| (rng(&mut st) % 1000) as f32).collect(); // muitos empates
            if round == 3 { x[n - 1] = 5000.0; }
            s.copy_htod(&dx, &x).unwrap();
            let (mut a, mut nn, mut b, mut c, mut d, mut o, mut p) = (dx.ptr, n as i32, pv.ptr, pi.ptr, cnt.ptr, out.ptr, pos.ptr);
            unsafe { s.launch(amax, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(a), arg!(nn), arg!(b), arg!(c), arg!(d), arg!(o), arg!(p)]).unwrap(); }
            let mut id = [0i32];
            s.copy_dtoh(&mut id, &out).unwrap();
            let mx = x.iter().cloned().fold(f32::MIN, f32::max);
            assert_eq!(id[0] as usize, x.iter().position(|&v| v == mx).unwrap(), "round {round}");
        }
        let mut p = [0u32];
        s.copy_dtoh(&mut p, &pos).unwrap();
        assert_eq!(p[0], 11);
    }
}
