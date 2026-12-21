//! Muse Glimmer 1.5 (`muse-glimmer`, denso): decode de 1 token num CUDA graph (F2) e prefill em chunks (F3, `prefill`:
//! os pesos pelo `mmq`, a atencao pelo `muse_fa`). Arquitetura e plano em `docs/muse-glimmer.md`; kernels em
//! `kernels/muse.cu`; os GEMV sao os do `gemv_fast` (linhas de 26 e 78 unidades vao pelo `_seg`).
//!
//! Por camada: attn_norm -> [q|k|v] (um GEMV, os tres tem o mesmo tipo) e o gate (outro tipo) -> norma de q e k por
//! cabeca, RoPE NORM so nas camadas SWA, K/V f16 no cache -> atencao (anel de `sliding_window` celulas nas SWA) ->
//! x sigmoid(gate) -> attn_output -> post_attention_norm + residuo, ffn_norm -> [gate|up] (um GEMV) -> down com o
//! swiglu fundido -> post_ffw_norm + residuo e a norma da camada seguinte. Cabeca: output_norm -> output ->
//! logit_scale e softcap -> argmax.
use crate::gemv::ty_from_gguf;
use crate::gemv_fast::{self as ff, Fast};
use crate::mmq::{self, Mmq};
use crate::{download, min_free, upload};
use king_cuda::{arg, cubin, DevBuf, Device, Function, Graph, Launch, Module, Stream};
use king_gguf::{Gguf, MuseHparams, MUSE_POST_NORM_EPS};
use king_quant::GgmlType;
use std::ffi::c_void;

/// Formas que os kernels de `muse.cu` fixam (conferidas contra os hparams na carga).
const NE: usize = 6656;
const HD: usize = 128;
const NH: usize = 32;
const NKV: usize = 2;
const QKV: usize = (NH + 2 * NKV) * HD;
/// Celulas por bloco da atencao (`ACH` em muse.cu).
const ACH: usize = 64;
/// Tokens por bloco do `muse_fa` (`FB_W`).
const FB_W: usize = 4;
/// O down do FFN (x de n_ff = 19968 = 78 unidades) vai em KS fatias de K, cada uma uma matriz NE x n_ff/KS: com o x
/// inteiro o bloco do GEMV usava ~63 KB de smem, 1 bloco por SM, e lia a ~200 GB/s; as parciais somam no `muse_post`.
const KS: usize = 3;

type Res<T> = Result<T, String>;
fn e(x: king_cuda::Error) -> String { x.to_string() }

/// Primeiro shard do Muse Glimmer para testes, de `KING_MUSE_MODEL`. `None` (com o motivo) se nao ha: o teste pula.
pub fn test_model() -> Option<String> {
    match std::env::var("KING_MUSE_MODEL") {
        Ok(p) if std::path::Path::new(&p).exists() => Some(p),
        Ok(p) => { eprintln!("SKIP: KING_MUSE_MODEL={p} nao existe"); None }
        Err(_) => { eprintln!("SKIP: KING_MUSE_MODEL nao definido"); None }
    }
}

/// Matriz repacked `rows x cols` no dispositivo.
pub(crate) struct Mat { pub(crate) buf: DevBuf, pub(crate) ty: GgmlType, pub(crate) rows: usize }

struct Layer {
    attn_norm: DevBuf, qkv: Mat, gate: Mat, qn: DevBuf, kn: DevBuf, o: Mat, post_attn: DevBuf,
    /// `gu`: linhas [gate_0 | up_0 | gate_1 | up_1 | ...] por fatia de n_ff/KS (o `_sw` de cada fatia le o seu par);
    /// `down`: KS matrizes NE x n_ff/KS consecutivas.
    ffn_norm: DevBuf, gu: Mat, down: Mat, post_ffw: DevBuf,
    /// SWA: RoPE e anel de `cells` = janela; global: sem RoPE, `cells` = contexto.
    swa: bool, cells: usize, kc: DevBuf, vc: DevBuf,
}

struct K { embed: Function, norm: Function, post: Function, qkv: Function, attn: Function, attn_out: Function, softcap: Function, argmax: Function,
           fa: Function, fa_merge: Function, kv_put: Function, feat: Function, argmax_rows: Function }

/// Ativacoes de um token. `pre` = saida da atencao antes do gate (so para comparar com o golden).
pub struct Acts {
    pub x: DevBuf, pub xn: DevBuf, pub qkv: DevBuf, pub gate: DevBuf, pub q: DevBuf, pub pre: DevBuf, pub gated: DevBuf,
    pub a: DevBuf, pub gu: DevBuf, pub f: DevBuf, pub logits: DevBuf,
    /// imagens int8 de x para os `gemv_xq` (`Fast::quant_x`): xn, saida da atencao, swiglu de cada fatia do down
    xa: DevBuf, xo: DevBuf, xd: DevBuf,
    wm: DevBuf, wl: DevBuf, wacc: DevBuf, tok: DevBuf, pos: DevBuf, amax: DevBuf,
}

pub struct Muse {
    pub hp: MuseHparams,
    pub ctx: usize,
    pub vocab: usize,
    pub s: Stream,
    fast: Fast,
    _m: Module, _fm: Module,
    k: K,
    layers: Vec<Layer>,
    /// token_embd (IQ4_XS) e output (Q4_K): o drafter DFlash2 (`muse_df`) usa os do alvo.
    pub(crate) embd: DevBuf, out_norm: DevBuf, pub(crate) output: Mat,
    pub act: Acts,
    graph: Option<Graph>,
    mmq: Mmq,
    nsm: usize,
    /// `muse_fa` com as chaves divididas entre blocos em chunks de ate FA_SPLIT_T tokens (o verify). Desligar so compara.
    pub fa_split: bool,
    /// Ativacoes do prefill (alocadas no primeiro `prefill`) e o tamanho do chunk.
    pub pf: Option<Pf>,
    pub chunk: usize,
    /// Camadas cuja saida vai para `Pf::feats` (as features do drafter; `set_hook`).
    hook: Vec<usize>,
    /// Verificacao sem o K/V gravado: (p0, T) do ultimo `verify`, ate o `commit`.
    pending: Option<(usize, usize)>,
    /// Logits [VMAX][vocab] e argmax por linha do `verify`.
    vlog: Option<(DevBuf, DevBuf)>,
    /// Graphs do `verify`, um por (T, fa_split); valem enquanto o `pf` for o mesmo.
    vgraph: Vec<(usize, bool, Graph)>,
    /// {kc, vc, cells} por camada: o `commit` grava todas numa launch do `muse_kv_put`.
    kvtab: DevBuf,
}

/// Logits que o `prefill_chunk` calcula.
#[derive(Clone, Copy, PartialEq)]
enum Head { None, Last, All }

/// Retrato dos aneis (K/V das camadas SWA ou do drafter) de quando o cache tinha `n` posicoes.
pub struct Ring { buf: DevBuf, pub n: usize }
impl Ring {
    pub(crate) fn new(bytes: usize) -> king_cuda::Result<Self> { Ok(Self { buf: DevBuf::new(bytes)?, n: 0 }) }
    pub(crate) fn ptr(&self) -> u64 { self.buf.ptr }
    pub fn bytes(&self) -> usize { self.buf.bytes }
}

/// Um estado com `have` posicoes no cache pode voltar para `n` <= `have` (truncar) sem retrato? Pode se o anel de `win`
/// celulas ainda guarda as posicoes n-win..n: nenhuma posicao em n..have caiu na celula de uma delas.
pub fn rewind_ok(have: usize, n: usize, win: usize) -> bool { n <= have && have <= win.max(n + 1) }

/// Linhas maximas de um `verify` (ancora + 15 do bloco do DFlash2).
pub const VMAX: usize = 16;

/// Ativacoes de um chunk de ate `n` tokens, linhas por token. `y0`/`y1`: x quantizado do mmq (dois para o caso de o
/// qkv e o gate pedirem layouts diferentes); `tmp`: parciais do split-K; `kf`/`vf`: K e V f16 do chunk por camada
/// [camada][NKV][T][128] (a gravacao no cache pode esperar o `commit`); `feats`: as saidas das camadas do `hook`,
/// f32 [T][hook.len()][NE].
pub struct Pf {
    n: usize,
    tok: DevBuf, pub x: DevBuf, pub xn: DevBuf, pub qkv: DevBuf, pub gate: DevBuf, pub q: DevBuf, pub pre: DevBuf, pub att: DevBuf,
    pub a: DevBuf, pub gu: DevBuf, pub f: DevBuf, kf: DevBuf, vf: DevBuf, y0: DevBuf, y1: DevBuf, tmp: DevBuf,
    pub feats: Option<DevBuf>,
    /// parciais do `muse_fa` com as chaves divididas (ate FA_SPLIT_T tokens): o [FA_ZMAX][T][NH][128], (m, l) [FA_ZMAX][T][NH]
    fa_o: DevBuf, fa_ml: DevBuf,
    /// p0 do `verify` no dispositivo (o graph dele le dali).
    p0: DevBuf,
}
/// Ate quantos tokens o `muse_fa` divide as chaves entre blocos, e em quantas fatias no maximo.
const FA_SPLIT_T: usize = VMAX;
const FA_ZMAX: usize = 32;
/// Floats do buffer de split-K do prefill, por token.
const PF_TMP: usize = 2 * PF_PARTS * NE;
/// Fatias de K do mmq do prefill no maximo: cada uma e um array a mais para o `muse_post`/`muse_qkv` ler (medido em pp2048: 8 fatias
/// 1415 t/s, 4: 1465, 2: 1478, 1: 1477).
const PF_PARTS: usize = 2;

/// Forma do tensor sem os 1 do fim (o GGUF do Muse grava 4 dimensoes).
fn dims(shape: &[u64]) -> Vec<usize> {
    let mut d: Vec<usize> = shape.iter().map(|&v| v as usize).collect();
    while d.len() > 1 && d[d.len() - 1] == 1 { d.pop(); }
    d
}

/// Bytes que a carga vai pedir (pesos repacked, KV, ativacoes), para o pre-voo de VRAM.
fn need_bytes(g: &Gguf, hp: &MuseHparams, ctx: usize) -> Res<usize> {
    let mut w = 0usize;
    for t in g.tensors() {
        let nb = t.nbytes.ok_or(format!("{}: tipo sem tamanho", t.name))? as usize;
        // IQ3_S: 110 -> 112 B por bloco no repack
        w += if t.ty == king_gguf::GgmlType::IQ3S { nb / 110 * 112 } else { nb };
    }
    let kv: usize = hp.swa_layers.iter().map(|&s| if s { hp.sliding_window as usize } else { ctx }).sum::<usize>() * NKV * HD * 2 * 2;
    Ok(w + kv + (64 << 20))
}

impl Muse {
    /// Carrega o modelo (pesos re-arrumados na GPU) com KV para `ctx` posicoes. Confere hparams, formas e tipos de todos
    /// os tensores usados e a VRAM livre (folga `min_free`) antes de alocar.
    pub fn load(g: &Gguf, dev: &Device, ctx: usize) -> Res<Self> {
        let hp = g.muse_hparams().map_err(|x| x.to_string())?;
        let want = [(hp.n_embd as usize, NE, "n_embd"), (hp.n_head as usize, NH, "n_head"), (hp.n_head_kv as usize, NKV, "n_head_kv"),
                    (hp.key_length as usize, HD, "key_length"), (hp.value_length as usize, HD, "value_length")];
        for (got, w, n) in want { if got != w { return Err(format!("muse: {n} = {got}, os kernels sao para {w}")); } }
        let (nl, nf, win) = (hp.block_count as usize, hp.n_ff as usize, hp.sliding_window as usize);
        if nf % (KS * 256) != 0 { return Err(format!("muse: n_ff {nf} nao divide em {KS} fatias de blocos de 256")); }
        let fc = nf / KS;
        if ctx == 0 || ctx > hp.context_length as usize { return Err(format!("muse: ctx {ctx} fora de 1..={}", hp.context_length)); }
        let need = need_bytes(g, &hp, ctx)?;
        let (free, _) = dev.mem_info().map_err(e)?;
        if need + min_free() > free {
            return Err(format!("muse: precisa de {} MiB de VRAM e ha {} MiB livres (folga {} MiB)", need >> 20, free >> 20, min_free() >> 20));
        }
        let s = Stream::new().map_err(e)?;
        let t = |n: &str| g.tensor(n).ok_or(format!("{n} ausente"));
        let vecf = |n: &str, len: usize| -> Res<DevBuf> {
            let x = t(n)?;
            if x.info.ty != king_gguf::GgmlType::F32 || dims(&x.info.shape) != [len] { return Err(format!("{n}: esperado F32 [{len}], veio {:?} {:?}", x.info.ty, x.info.shape)); }
            upload(&s, x.data).map_err(e)
        };
        // matrizes empilhadas (mesmo tipo, mesmo x): linhas de cada uma em ordem
        let mat = |names: &[String], cols: usize, rows: &[usize]| -> Res<Mat> {
            let ts = names.iter().map(|n| t(n)).collect::<Res<Vec<_>>>()?;
            let ty = ty_from_gguf(ts[0].info.ty).filter(|&q| ff::supported(q)).ok_or(format!("{}: tipo {:?} sem GEMV", names[0], ts[0].info.ty))?;
            for ((x, n), &r) in ts.iter().zip(names).zip(rows) {
                if x.info.ty != ts[0].info.ty { return Err(format!("{n}: tipo {:?} difere de {}", x.info.ty, names[0])); }
                if dims(&x.info.shape) != [cols, r] { return Err(format!("{n}: forma {:?}, esperado [{cols}, {r}]", x.info.shape)); }
            }
            let total: usize = rows.iter().sum();
            let src: Vec<u8> = ts.iter().flat_map(|x| x.data.iter().copied()).collect();
            let packed = ff::repack_muse(ty, &src, total, cols).map_err(|m| format!("{}: {m}", names[0]))?;
            Ok(Mat { buf: upload(&s, &packed).map_err(e)?, ty, rows: total })
        };
        // gate e up [NE -> nf], linhas reordenadas por fatia: [gate_j | up_j] para j em 0..KS
        let mat_gu = |gn: &str, un: &str| -> Res<Mat> {
            let (gt, ut) = (t(gn)?, t(un)?);
            if gt.info.ty != ut.info.ty { return Err(format!("{un}: tipo {:?} difere de {gn}", ut.info.ty)); }
            for (x, n) in [(&gt, gn), (&ut, un)] { if dims(&x.info.shape) != [NE, nf] { return Err(format!("{n}: forma {:?}, esperado [{NE}, {nf}]", x.info.shape)); } }
            let ty = ty_from_gguf(gt.info.ty).filter(|&q| ff::supported(q)).ok_or(format!("{gn}: tipo {:?} sem GEMV", gt.info.ty))?;
            let rb = ty.row_bytes(NE);
            let mut src = Vec::with_capacity(2 * nf * rb);
            for j in 0..KS { for d in [gt.data, ut.data] { src.extend_from_slice(&d[j * fc * rb..(j + 1) * fc * rb]); } }
            let packed = ff::repack_muse(ty, &src, 2 * nf, NE).map_err(|m| format!("{gn}: {m}"))?;
            Ok(Mat { buf: upload(&s, &packed).map_err(e)?, ty, rows: 2 * nf })
        };
        // down [nf -> NE] em KS matrizes NE x fc (colunas [j*fc, (j+1)*fc) de cada linha), repacked e concatenadas
        let mat_down = |n: &str| -> Res<Mat> {
            let x = t(n)?;
            if dims(&x.info.shape) != [nf, NE] { return Err(format!("{n}: forma {:?}, esperado [{nf}, {NE}]", x.info.shape)); }
            let ty = ty_from_gguf(x.info.ty).filter(|&q| ff::supported(q)).ok_or(format!("{n}: tipo {:?} sem GEMV", x.info.ty))?;
            let (rb, cb) = (ty.row_bytes(nf), ty.row_bytes(fc));
            let mut packed = Vec::with_capacity(KS * ff::packed_len(ty, NE, fc));
            for j in 0..KS {
                let src: Vec<u8> = (0..NE).flat_map(|r| x.data[r * rb + j * cb..r * rb + (j + 1) * cb].iter().copied()).collect();
                packed.extend(ff::repack_muse(ty, &src, NE, fc).map_err(|m| format!("{n}: {m}"))?);
            }
            Ok(Mat { buf: upload(&s, &packed).map_err(e)?, ty, rows: NE })
        };
        let mut layers = Vec::with_capacity(nl);
        for il in 0..nl {
            let n = |x: &str| format!("blk.{il}.{x}.weight");
            let swa = hp.swa_layers[il];
            let cells = if swa { win } else { ctx };
            let kvb = NKV * cells * HD * 2;
            let (kc, vc) = (DevBuf::new(kvb).map_err(e)?, DevBuf::new(kvb).map_err(e)?);
            s.memset(&kc, 0).map_err(e)?;
            s.memset(&vc, 0).map_err(e)?;
            layers.push(Layer {
                attn_norm: vecf(&n("attn_norm"), NE)?,
                qkv: mat(&[n("attn_q"), n("attn_k"), n("attn_v")], NE, &[NH * HD, NKV * HD, NKV * HD])?,
                gate: mat(&[n("attn_gate")], NE, &[NH * HD])?,
                qn: vecf(&n("attn_q_norm"), HD)?, kn: vecf(&n("attn_k_norm"), HD)?,
                o: mat(&[n("attn_output")], NH * HD, &[NE])?,
                post_attn: vecf(&n("post_attention_norm"), NE)?,
                ffn_norm: vecf(&n("ffn_norm"), NE)?,
                gu: mat_gu(&n("ffn_gate"), &n("ffn_up"))?,
                down: mat_down(&n("ffn_down"))?,
                post_ffw: vecf(&n("post_ffw_norm"), NE)?,
                swa, cells, kc, vc,
            });
        }
        let et = t("token_embd.weight")?;
        let vocab = dims(&et.info.shape).get(1).copied().unwrap_or(0);
        if et.info.ty != king_gguf::GgmlType::IQ4XS || dims(&et.info.shape) != [NE, vocab] {
            return Err(format!("token_embd.weight: esperado IQ4_XS [{NE}, vocab], veio {:?} {:?}", et.info.ty, et.info.shape));
        }
        let embd = upload(&s, et.data).map_err(e)?;
        let out_norm = vecf("output_norm.weight", NE)?;
        let output = mat(&["output.weight".to_string()], NE, &[vocab])?;
        let m = Module::load(cubin::MUSE).map_err(e)?;
        let fm = Module::load(cubin::FORWARD).map_err(e)?;
        let f = |n: &str| m.function(n).map_err(e);
        let k = K { embed: f("muse_embed")?, norm: f("muse_norm")?, post: f("muse_post")?, qkv: f("muse_qkv")?, attn: f("muse_attn")?,
                    attn_out: f("muse_attn_out")?, softcap: f("muse_softcap")?, argmax: fm.function("argmax_f32").map_err(e)?,
                    fa: f("muse_fa")?, fa_merge: f("muse_fa_merge")?, kv_put: f("muse_kv_put")?, feat: f("muse_feat")?, argmax_rows: f("muse_argmax_rows")? };
        let nsp = ctx.max(win).div_ceil(ACH);
        let b = |n: usize| DevBuf::new(n * 4).map_err(e);
        let act = Acts {
            x: b(NE)?, xn: b(NE)?, qkv: b(QKV)?, gate: b(NH * HD)?, q: b(NH * HD)?, pre: b(NH * HD)?, gated: b(NH * HD)?,
            a: b(NE)?, gu: b(2 * nf)?, f: b(KS * NE)?, logits: b(vocab)?,
            xa: b(ff::xq_words(NE))?, xo: b(ff::xq_words(NH * HD))?, xd: b(KS * ff::xq_words(nf / KS))?,
            wm: b(NKV * nsp * NH / NKV)?, wl: b(NKV * nsp * NH / NKV)?, wacc: b(NKV * nsp * NH / NKV * HD)?,
            tok: b(1)?, pos: b(1)?, amax: b(1)?,
        };
        s.sync().map_err(e)?;
        let nsm = dev.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as usize;
        let mut mmq = Mmq::new(nsm).map_err(e)?;
        mmq.lay16 = ff::l16_on();
        let tab: Vec<u64> = layers.iter().flat_map(|l| [l.kc.ptr, l.vc.ptr, l.cells as u64]).collect();
        let kvtab = DevBuf::new(tab.len() * 8).map_err(e)?;
        s.copy_htod(&kvtab, &tab).map_err(e)?;
        s.sync().map_err(e)?;
        let chunk = std::env::var("QR_MUSE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512usize).clamp(1, win);
        Ok(Self { hp, ctx, vocab, s, fast: Fast::new().map_err(e)?, _m: m, _fm: fm, k, layers, embd, out_norm, output, act, graph: None,
                  mmq, nsm, fa_split: true, pf: None, chunk, hook: vec![], pending: None, vlog: None, vgraph: vec![], kvtab })
    }

    /// Prefill de `toks` nas posicoes `p0..`, em chunks de ate `self.chunk` tokens (o mmq nos pesos, `muse_fa` na atencao).
    /// No fim o cache tem as posicoes todas, `act.logits` os logits do ultimo token; devolve o argmax deles.
    /// `tap(il, self)` depois de cada camada de cada chunk (sincroniza; as ativacoes do chunk estao em `self.pf`).
    pub fn prefill(&mut self, toks: &[u32], p0: usize, mut tap: Option<&mut dyn FnMut(usize, &Muse) -> Res<()>>) -> Res<u32> {
        if toks.is_empty() { return Err("muse: prefill sem tokens".into()); }
        if p0 + toks.len() > self.ctx { return Err(format!("muse: prefill ate a posicao {} passa do contexto {}", p0 + toks.len(), self.ctx)); }
        if let Some(&t) = toks.iter().find(|&&t| t as usize >= self.vocab) { return Err(format!("muse: token {t} fora do vocabulario {}", self.vocab)); }
        self.check_pending()?;
        self.ensure_pf(self.chunk.min(toks.len()))?;
        for (i, ch) in toks.chunks(self.chunk).enumerate() {
            let last = i * self.chunk + ch.len() == toks.len();
            self.prefill_chunk(ch, p0 + i * self.chunk, if last { Head::Last } else { Head::None }, false, false, &mut tap)?;
        }
        self.read_amax()
    }

    /// Liga a captura das features do drafter: a entrada das camadas `target_layers` (a saida da camada anterior), em
    /// `Pf::feats` a cada `prefill` / `verify`, f32 [T][len][NE]. Vazio desliga.
    pub fn set_hook(&mut self, target_layers: &[usize]) -> Res<()> {
        if let Some(&l) = target_layers.iter().find(|&&l| l == 0 || l > self.layers.len()) {
            return Err(format!("muse: camada de gancho {l} fora de 1..={}", self.layers.len()));
        }
        self.hook = target_layers.iter().map(|&l| l - 1).collect();
        self.pf = None;
        self.vgraph.clear();
        Ok(())
    }

    /// Ponteiro das features do ultimo chunk (`set_hook`), f32 [T][n_hook][NE].
    pub fn feats(&self) -> Option<u64> { self.pf.as_ref().and_then(|p| p.feats.as_ref()).map(|b| b.ptr) }

    fn ensure_pf(&mut self, n: usize) -> Res<()> {
        if self.pf.as_ref().is_some_and(|p| p.n >= n) { return Ok(()); }
        self.pf = None;
        self.vgraph.clear();
        let (nf, nl) = (self.hp.n_ff as usize, self.layers.len());
        let b = |k: usize| DevBuf::new(k * 4).map_err(e);
        // o y das KS fatias do down, uma atras da outra (no mm_few, ate FEW_MAX_COLS linhas, o layout e outro)
        let yb = mmq::y_bytes(nf, n).max(KS * mmq::few_y_bytes(nf / KS, n.min(mmq::FEW_MAX_COLS)));
        let feats = if self.hook.is_empty() { None } else { Some(b(n * self.hook.len() * NE)?) };
        self.pf = Some(Pf {
            n, tok: b(n)?, x: b(n * NE)?, xn: b(n * NE)?, qkv: b(n * QKV)?, gate: b(n * NH * HD)?, q: b(n * NH * HD)?, pre: b(n * NH * HD)?,
            att: b(n * NH * HD)?, a: b(n * NE)?, gu: b(n * 2 * nf)?, f: b(KS * n * NE)?,
            kf: b(nl * NKV * n * HD / 2)?, vf: b(nl * NKV * n * HD / 2)?,
            y0: DevBuf::new(yb).map_err(e)?, y1: DevBuf::new(yb).map_err(e)?, tmp: b(n * PF_TMP)?, feats,
            fa_o: b(FA_ZMAX * FA_SPLIT_T * NH * HD)?, fa_ml: b(FA_ZMAX * FA_SPLIT_T * NH * 2)?, p0: b(1)?,
        });
        Ok(())
    }

    fn check_pending(&self) -> Res<()> {
        match self.pending {
            Some((p0, t)) => Err(format!("muse: verificacao em {p0} (+{t}) sem commit")),
            None => Ok(()),
        }
    }

    /// Verificacao de um bloco do especulativo: `toks` (ate [`VMAX`]) nas posicoes p0.. contra o cache das posicoes
    /// < p0, sem gravar o K/V do bloco (no anel da SWA as linhas rejeitadas apagariam celulas que ainda valem). Devolve
    /// o argmax de cada linha; os logits (com logit_scale e softcap) ficam em [`Muse::verify_logits`]. Antes de outra
    /// chamada que mexa no cache, `commit(n)` grava as n primeiras linhas (as aceitas).
    pub fn verify(&mut self, toks: &[u32], p0: usize) -> Res<Vec<u32>> {
        self.check_pending()?;
        let t = toks.len();
        if t == 0 || t > VMAX { return Err(format!("muse: verify de {t} linhas (1..={VMAX})")); }
        if p0 + t > self.ctx { return Err(format!("muse: verify ate a posicao {} passa do contexto {}", p0 + t, self.ctx)); }
        if let Some(&x) = toks.iter().find(|&&x| x as usize >= self.vocab) { return Err(format!("muse: token {x} fora do vocabulario {}", self.vocab)); }
        self.ensure_pf(t)?;
        if self.vlog.is_none() {
            self.vlog = Some((DevBuf::new(VMAX * self.vocab * 4).map_err(e)?, DevBuf::new(VMAX * 4).map_err(e)?));
        }
        // num CUDA graph por T (QR_MUSE_VGRAPH=0 desliga): ~870 launches, ~1,9 ms de folga entre eles na rodada eager
        if std::env::var("QR_MUSE_VGRAPH").map_or(true, |v| v != "0") {
            let pf = self.pf.as_ref().unwrap();
            let ids: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
            self.s.copy_htod(&pf.tok, &ids).map_err(e)?;
            self.s.copy_htod(&pf.p0, &[p0 as u32]).map_err(e)?;
            if !self.vgraph.iter().any(|g| g.0 == t && g.1 == self.fa_split) {
                self.s.sync().map_err(e)?;
                self.s.begin_capture().map_err(e)?;
                let r = self.prefill_chunk(toks, p0, Head::All, true, true, &mut None);
                let g = self.s.end_capture().map_err(e)?;
                r?;
                self.vgraph.push((t, self.fa_split, g));
            }
            self.vgraph.iter().find(|g| g.0 == t && g.1 == self.fa_split).unwrap().2.launch(&self.s).map_err(e)?;
        } else {
            self.prefill_chunk(toks, p0, Head::All, true, false, &mut None)?;
        }
        self.pending = Some((p0, t));
        let mut ids = vec![0i32; t];
        self.s.copy_dtoh_raw(&mut ids, self.vlog.as_ref().unwrap().1.ptr).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok(ids.into_iter().map(|x| x as u32).collect())
    }

    /// Logits do ultimo `verify`, [T][vocab] no dispositivo.
    pub fn verify_logits(&self) -> Option<u64> { self.vlog.as_ref().map(|v| v.0.ptr) }

    /// Grava no cache o K/V das `n` primeiras linhas do ultimo `verify` (0 = descarta todas).
    pub fn commit(&mut self, n: usize) -> Res<()> {
        let (p0, t) = self.pending.take().ok_or("muse: commit sem verify")?;
        if n > t { return Err(format!("muse: commit de {n} linhas, o verify teve {t}")); }
        if n > 0 { self.kv_put_all(p0, t, n)?; }
        Ok(())
    }

    /// K/V das `n` primeiras das `t` linhas do chunk (scratch por camada) no cache, posicoes p0..p0+n; as camadas numa launch.
    fn kv_put_all(&self, p0: usize, t: usize, n: usize) -> Res<()> {
        let pf = self.pf.as_ref().unwrap();
        let (mut kf, mut vf, mut t_, mut p0_, mut nul, mut cells, mut tab) = (pf.kf.ptr, pf.vf.ptr, t as i32, p0 as u32, 0u64, 0u32, self.kvtab.ptr);
        let cfg = Launch { grid: (n as u32, NKV as u32, self.layers.len() as u32), block: (32, 1, 1), smem: 0 };
        // SAFETY: muse_kv_put(kf, vf, T, p0, kc, vc, cells, tab) de muse.cu; tab = {kc, vc, cells} de cada camada.
        unsafe { self.s.launch(self.k.kv_put, cfg, &mut [arg!(kf), arg!(vf), arg!(t_), arg!(p0_), arg!(nul), arg!(nul), arg!(cells), arg!(tab)]) }.map_err(e)
    }

    /// Um chunk de T tokens nas posicoes p0..p0+T; `head`: logits de nenhuma linha, da ultima (em `act.logits`, argmax em
    /// `act.amax`) ou de todas (em `vlog`); `defer`: o K/V do chunk fica no scratch ate o `commit`. `graph` (o verify): os
    /// tokens e o p0 ja estao em `pf.tok` / `pf.p0` e os kernels leem o p0 de la; nada aqui depende do valor dele.
    fn prefill_chunk(&self, toks: &[u32], p0: usize, head: Head, defer: bool, graph: bool, tap: &mut Option<&mut dyn FnMut(usize, &Muse) -> Res<()>>) -> Res<()> {
        let pf = self.pf.as_ref().unwrap();
        let tn = toks.len();
        let nf = self.hp.n_ff as usize;
        let fc = nf / KS;
        let (eps, epp) = (self.hp.rms_eps, MUSE_POST_NORM_EPS);
        if !graph {
            let ids: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            self.s.copy_htod(&pf.tok, &ids).map_err(e)?;
        }
        let mut p0p = if graph { pf.p0.ptr } else { 0u64 };
        let (mut x, mut xn, mut nul, mut eps_, mut epp_) = (pf.x.ptr, pf.xn.ptr, 0u64, eps, epp);
        let (mut tbl, mut tok) = (self.embd.ptr, pf.tok.ptr);
        self.go(self.k.embed, (tn as u32, 1), 1024, &mut [arg!(tbl), arg!(tok), arg!(eps_), arg!(x)])?;
        let mut w0 = self.layers[0].attn_norm.ptr;
        self.go(self.k.norm, (tn as u32, 1), 1024, &mut [arg!(x), arg!(w0), arg!(eps_), arg!(xn), arg!(nul)])?;
        // split-K sem reduce: as parciais ([S][T][linhas], em tmp ou tmp2) vao somadas no kernel seguinte
        let (tmp, tmp2) = ((pf.tmp.ptr, tn * PF_TMP / 2), (pf.tmp.ptr + (tn * PF_TMP / 2 * 4) as u64, tn * PF_TMP / 2));
        // y = x quantizado (k valores por linha de ldx) para o layout de `ty`, em `y`
        // poucas linhas (verify, chunk curto): mm_few (`mul_mat_q_few`), sem split-K, com o y no layout dele
        let few_on = std::env::var("QR_MUSE_FEW").map_or(true, |v| v != "0");
        let few = |w: &Mat, cols: usize| few_on && self.mmq.few_ok(w.ty, w.rows, cols, tn);
        let quant = |w: &Mat, x: u64, ldx: usize, k: usize, sw: usize, y: u64| if few(w, k) {
            self.mmq.quant_few(&self.s, w.ty, x, ldx, k, tn, y, sw).map_err(e)
        } else {
            self.mmq.quant(&self.s, w.ty, x, ldx, k, tn, tn, y, None, sw).map_err(e)
        };
        // devolve (parciais, quantas): no mm_few a saida pronta em dst
        let mm = |w: &Mat, cols: usize, y: &DevBuf, dst: &DevBuf, tmp: (u64, usize)| if few(w, cols) {
            self.mmq.mm_few(&self.s, w.ty, w.buf.ptr, w.rows, cols, y.ptr, tn, dst.ptr, w.rows).map_err(e).map(|_| (dst.ptr, 1))
        } else {
            self.mmq.mm_parts(&self.s, w.ty, w.buf.ptr, w.rows, cols, y.ptr, tn, dst.ptr, w.rows, tmp, PF_PARTS).map_err(e)
        };
        let scale = 1.0 / (HD as f32).sqrt();
        for (il, l) in self.layers.iter().enumerate() {
            quant(&l.qkv, pf.xn.ptr, NE, NE, 0, pf.y0.ptr)?;
            let (mut qkv, np) = mm(&l.qkv, NE, &pf.y0, &pf.qkv, tmp)?;
            let same = mmq::ds4(l.gate.ty) == mmq::ds4(l.qkv.ty) && few(&l.gate, NE) == few(&l.qkv, NE);
            let yg = if same { &pf.y0 } else { quant(&l.gate, pf.xn.ptr, NE, NE, 0, pf.y1.ptr)?; &pf.y1 };
            let (mut gate, gn) = mm(&l.gate, NE, yg, &pf.gate, tmp2)?;
            let (mut qn, mut kn, mut p0_, mut rope, mut base) = (l.qn.ptr, l.kn.ptr, p0 as u32, l.swa as i32, self.hp.rope_freq_base_swa);
            let kvo = (il * NKV * tn * HD * 2) as u64;
            let (mut kf, mut vf, mut tcells, mut q, mut pst, mut np_) = (pf.kf.ptr + kvo, pf.vf.ptr + kvo, tn as u32, pf.q.ptr, (tn * QKV) as u32, np as i32);
            self.go(self.k.qkv, ((NH + 2 * NKV) as u32, tn as u32), HD as u32,
                    &mut [arg!(qkv), arg!(np_), arg!(pst), arg!(qn), arg!(kn), arg!(nul), arg!(p0_), arg!(p0p), arg!(rope), arg!(base), arg!(eps_), arg!(kf), arg!(vf), arg!(tcells), arg!(q)])?;
            let (mut t_, mut kc, mut vc, mut cells, mut p0i, mut sc) = (tn as i32, l.kc.ptr, l.vc.ptr, l.cells as u32, p0 as i32, scale);
            let (mut att, mut pre, mut gn_, mut gst) = (pf.att.ptr, if tap.is_some() { pf.pre.ptr } else { 0 }, gn as i32, (tn * NH * HD) as u32);
            // poucos tokens: as chaves em nz fatias (~2 blocos por SM, >= 2 tiles de 16 chaves cada; no graph sem o limite
            // pelas chaves, que dependem do p0: as fatias vazias saem com l = 0) e o merge
            let base = NKV * tn.div_ceil(FB_W);
            let keys = if graph { usize::MAX } else { (p0 + tn).min(l.cells + tn) };
            let nz = if tn <= FA_SPLIT_T && self.fa_split { (2 * self.nsm).div_ceil(base).min(keys / 32).clamp(1, FA_ZMAX) } else { 1 };
            let (mut nz_, mut po, mut pml) = (nz as i32, pf.fa_o.ptr, pf.fa_ml.ptr);
            let cfg = Launch { grid: (NKV as u32, tn.div_ceil(FB_W) as u32, nz as u32), block: ((FB_W * 32) as u32, 1, 1), smem: 0 };
            // SAFETY: muse_fa(q, kf, vf, T, kc, vc, cells, p0, p0p, scale, gate, gn, gst, out, pre, nsplit, po, pml) de muse.cu.
            unsafe { self.s.launch(self.k.fa, cfg, &mut [arg!(q), arg!(kf), arg!(vf), arg!(t_), arg!(kc), arg!(vc), arg!(cells), arg!(p0i), arg!(p0p), arg!(sc),
                                                       arg!(gate), arg!(gn_), arg!(gst), arg!(att), arg!(pre), arg!(nz_), arg!(po), arg!(pml)]) }.map_err(e)?;
            if nz > 1 {
                self.go(self.k.fa_merge, (tn as u32, NH as u32), HD as u32,
                        &mut [arg!(po), arg!(pml), arg!(nz_), arg!(t_), arg!(gate), arg!(gn_), arg!(gst), arg!(att), arg!(pre)])?;
            }
            if !defer { self.go(self.k.kv_put, (tn as u32, NKV as u32), 32, &mut [arg!(kf), arg!(vf), arg!(t_), arg!(p0_), arg!(kc), arg!(vc), arg!(cells), arg!(nul)])?; }
            quant(&l.o, pf.att.ptr, NH * HD, NH * HD, 0, pf.y0.ptr)?;
            let (mut av, na) = mm(&l.o, NH * HD, &pf.y0, &pf.a, tmp)?;
            let (mut na_, mut ast, mut wp, mut wn) = (na as i32, (tn * NE) as i32, l.post_attn.ptr, l.ffn_norm.ptr);
            self.go(self.k.post, (tn as u32, 1), 832, &mut [arg!(av), arg!(na_), arg!(ast), arg!(wp), arg!(epp_), arg!(x), arg!(wn), arg!(eps_), arg!(xn), arg!(nul)])?;
            quant(&l.gu, pf.xn.ptr, NE, NE, 0, pf.y0.ptr)?;
            if few(&l.gu, NE) {
                self.mmq.mm_few(&self.s, l.gu.ty, l.gu.buf.ptr, l.gu.rows, NE, pf.y0.ptr, tn, pf.gu.ptr, 2 * nf).map_err(e)?;
            } else {
                self.mmq.mm(&self.s, l.gu.ty, l.gu.buf.ptr, l.gu.rows, NE, pf.y0.ptr, tn, pf.gu.ptr, 2 * nf, 0, (0, 0)).map_err(e)?;
            }
            // down: as KS matrizes NE x fc do repack do decode numa launch (swiglu na quantizacao, os y um atras do outro);
            // as KS saidas em f[j] somam no post
            let mb = ff::packed_len(l.down.ty, NE, fc);
            if few_on && self.mmq.few_ok(l.down.ty, NE, fc, tn) {
                for j in 0..KS { quant(&l.down, pf.gu.ptr + (j * 2 * fc * 4) as u64, 2 * nf, fc, fc, pf.y0.ptr + (j * mmq::few_y_bytes(fc, tn)) as u64)?; }
                self.mmq.mm_few_batch(&self.s, l.down.ty, l.down.buf.ptr, mb, KS, NE, fc, pf.y0.ptr, tn, pf.f.ptr, NE).map_err(e)?;
            } else {
                for j in 0..KS { quant(&l.down, pf.gu.ptr + (j * 2 * fc * 4) as u64, 2 * nf, fc, fc, pf.y0.ptr + (j * fc / 128 * tn * 144) as u64)?; }
                self.mmq.mm_batch(&self.s, l.down.ty, l.down.buf.ptr, mb, KS, NE, fc, pf.y0.ptr, tn, pf.f.ptr, NE).map_err(e)?;
            }
            let next = self.layers.get(il + 1).map_or(self.out_norm.ptr, |n| n.attn_norm.ptr);
            let (mut fv, mut ks, mut ast, mut wp, mut wn) = (pf.f.ptr, KS as i32, (tn * NE) as i32, l.post_ffw.ptr, next);
            self.go(self.k.post, (tn as u32, 1), 832, &mut [arg!(fv), arg!(ks), arg!(ast), arg!(wp), arg!(epp_), arg!(x), arg!(wn), arg!(eps_), arg!(xn), arg!(nul)])?;
            if let Some(j) = self.hook.iter().position(|&h| h == il) {
                let (mut j_, mut nh, mut fe) = (j as i32, self.hook.len() as i32, pf.feats.as_ref().unwrap().ptr);
                self.go(self.k.feat, (tn as u32, 1), 256, &mut [arg!(x), arg!(j_), arg!(nh), arg!(fe)])?;
            }
            if let Some(t) = tap.as_mut() { t(il, self)?; }
        }
        match head {
            Head::None => return Ok(()),
            Head::All => {
                // todas as linhas: xn (ja com output_norm) -> mmq do output -> logit_scale/softcap -> argmax por linha
                let (lg, am) = self.vlog.as_ref().unwrap();
                quant(&self.output, pf.xn.ptr, NE, NE, 0, pf.y0.ptr)?;
                if few(&self.output, NE) {
                    self.mmq.mm_few(&self.s, self.output.ty, self.output.buf.ptr, self.output.rows, NE, pf.y0.ptr, tn, lg.ptr, self.vocab).map_err(e)?;
                } else {
                    self.mmq.mm(&self.s, self.output.ty, self.output.buf.ptr, self.output.rows, NE, pf.y0.ptr, tn, lg.ptr, self.vocab, 0, (0, 0)).map_err(e)?;
                }
                let n = tn * self.vocab;
                let (mut lgp, mut nv, mut ls, mut cap) = (lg.ptr, n as i32, self.hp.logit_scale, self.hp.final_logit_softcapping);
                self.go(self.k.softcap, (n.div_ceil(256) as u32, 1), 256, &mut [arg!(lgp), arg!(nv), arg!(ls), arg!(cap)])?;
                let (mut nv, mut amp) = (self.vocab as i32, am.ptr);
                return self.go(self.k.argmax_rows, (tn as u32, 1), 1024, &mut [arg!(lgp), arg!(nv), arg!(amp)]);
            }
            Head::Last => {}
        }
        // cabeca so no ultimo token: xn (ja com output_norm) -> imagem int8 -> GEMV como no decode
        let a = &self.act;
        self.fast.quant_x(&self.s, pf.xn.ptr + ((tn - 1) * NE * 4) as u64, NE, false, NE, 1, a.xa.ptr).map_err(e)?;
        self.gemv(&self.output, &a.xa, &a.logits, NE)?;
        let (mut lg, mut nv, mut ls, mut cap) = (a.logits.ptr, self.vocab as i32, self.hp.logit_scale, self.hp.final_logit_softcapping);
        self.go(self.k.softcap, (self.vocab.div_ceil(256) as u32, 1), 256, &mut [arg!(lg), arg!(nv), arg!(ls), arg!(cap)])?;
        let mut am = a.amax.ptr;
        self.go(self.k.argmax, (1, 1), 1024, &mut [arg!(lg), arg!(nv), arg!(am)])
    }

    fn go(&self, f: Function, grid: (u32, u32), block: u32, args: &mut [*mut c_void]) -> Res<()> {
        // SAFETY: cada chamada passa os argumentos na ordem e nos tipos da assinatura do kernel em muse.cu / forward.cu.
        unsafe { self.s.launch(f, Launch { grid: (grid.0, grid.1, 1), block: (block, 1, 1), smem: 0 }, args) }.map_err(e)
    }

    /// `y = w x` com x ja em imagem int8 (`xq`, de `quant`).
    fn gemv(&self, w: &Mat, xq: &DevBuf, y: &DevBuf, cols: usize) -> Res<()> {
        self.fast.gemv_muse_xq(&self.s, w.ty, w.buf.ptr, 1, xq.ptr, false, y.ptr, w.rows, cols).map_err(e)
    }


    /// Enfileira o token inteiro (token e posicao lidos de `act.tok` / `act.pos`). `tap(il, self)` depois de cada camada
    /// (so fora do graph: sincroniza para ler as ativacoes).
    fn enqueue(&self, mut tap: Option<&mut dyn FnMut(usize, &Muse) -> Res<()>>) -> Res<()> {
        let a = &self.act;
        let (eps, epp) = (self.hp.rms_eps, MUSE_POST_NORM_EPS);
        let (mut pos, mut x, mut xn, mut xa, mut xo) = (a.pos.ptr, a.x.ptr, a.xn.ptr, a.xa.ptr, a.xo.ptr);
        let (mut tbl, mut tok, mut eps_, mut epp_) = (self.embd.ptr, a.tok.ptr, eps, epp);
        self.go(self.k.embed, (1, 1), 1024, &mut [arg!(tbl), arg!(tok), arg!(eps_), arg!(x)])?;
        let mut w0 = self.layers[0].attn_norm.ptr;
        self.go(self.k.norm, (1, 1), 1024, &mut [arg!(x), arg!(w0), arg!(eps_), arg!(xn), arg!(xa)])?;
        let scale = 1.0 / (HD as f32).sqrt();
        for (il, l) in self.layers.iter().enumerate() {
            self.gemv(&l.qkv, &a.xa, &a.qkv, NE)?;
            self.gemv(&l.gate, &a.xa, &a.gate, NE)?;
            let (mut qkv, mut qn, mut kn, mut rope, mut base) = (a.qkv.ptr, l.qn.ptr, l.kn.ptr, l.swa as i32, self.hp.rope_freq_base_swa);
            let (mut kc, mut vc, mut cells, mut q) = (l.kc.ptr, l.vc.ptr, l.cells as u32, a.q.ptr);
            let (mut p0, mut nul, mut np, mut pst) = (0u32, 0u64, 1i32, 0u32);
            self.go(self.k.qkv, ((NH + 2 * NKV) as u32, 1), HD as u32,
                    &mut [arg!(qkv), arg!(np), arg!(pst), arg!(qn), arg!(kn), arg!(pos), arg!(p0), arg!(nul), arg!(rope), arg!(base), arg!(eps_), arg!(kc), arg!(vc), arg!(cells), arg!(q)])?;
            let nsp = l.cells.div_ceil(ACH);
            let (mut sc, mut wm, mut wl, mut wacc) = (scale, a.wm.ptr, a.wl.ptr, a.wacc.ptr);
            self.go(self.k.attn, (NKV as u32, nsp as u32), 256,
                    &mut [arg!(q), arg!(kc), arg!(vc), arg!(pos), arg!(cells), arg!(sc), arg!(wm), arg!(wl), arg!(wacc)])?;
            let (mut nsp_, mut gate, mut gated, mut pre) = (nsp as i32, a.gate.ptr, a.gated.ptr, a.pre.ptr);
            self.go(self.k.attn_out, (NH as u32, 1), HD as u32,
                    &mut [arg!(wm), arg!(wl), arg!(wacc), arg!(pos), arg!(cells), arg!(nsp_), arg!(gate), arg!(gated), arg!(pre), arg!(xo)])?;
            self.gemv(&l.o, &a.xo, &a.a, NH * HD)?;
            let (mut av, mut one, mut ast, mut wp, mut wn) = (a.a.ptr, 1i32, NE as i32, l.post_attn.ptr, l.ffn_norm.ptr);
            self.go(self.k.post, (1, 1), 832, &mut [arg!(av), arg!(one), arg!(ast), arg!(wp), arg!(epp_), arg!(x), arg!(wn), arg!(eps_), arg!(xn), arg!(xa)])?;
            self.gemv(&l.gu, &a.xa, &a.gu, NE)?;
            let fc = self.hp.n_ff as usize / KS;
            self.fast.quant_x(&self.s, a.gu.ptr, 2 * fc, true, fc, KS, a.xd.ptr).map_err(e)?;
            self.fast.gemv_muse_xq(&self.s, l.down.ty, l.down.buf.ptr, KS, a.xd.ptr, true, a.f.ptr, NE, fc).map_err(e)?;
            let next = self.layers.get(il + 1).map_or(self.out_norm.ptr, |n| n.attn_norm.ptr);
            let (mut fv, mut ks, mut ast, mut wp, mut wn) = (a.f.ptr, KS as i32, NE as i32, l.post_ffw.ptr, next);
            self.go(self.k.post, (1, 1), 832, &mut [arg!(fv), arg!(ks), arg!(ast), arg!(wp), arg!(epp_), arg!(x), arg!(wn), arg!(eps_), arg!(xn), arg!(xa)])?;
            if let Some(t) = tap.as_mut() { t(il, self)?; }
        }
        self.gemv(&self.output, &a.xa, &a.logits, NE)?;
        let (mut lg, mut n, mut ls, mut cap) = (a.logits.ptr, self.vocab as i32, self.hp.logit_scale, self.hp.final_logit_softcapping);
        self.go(self.k.softcap, (self.vocab.div_ceil(256) as u32, 1), 256, &mut [arg!(lg), arg!(n), arg!(ls), arg!(cap)])?;
        let mut am = a.amax.ptr;
        self.go(self.k.argmax, (1, 1), 1024, &mut [arg!(lg), arg!(n), arg!(am)])
    }

    fn set_input(&self, tok: u32, pos: usize) -> Res<()> {
        if pos >= self.ctx { return Err(format!("muse: posicao {pos} passa do contexto {}", self.ctx)); }
        if tok as usize >= self.vocab { return Err(format!("muse: token {tok} fora do vocabulario {}", self.vocab)); }
        self.s.copy_htod(&self.act.tok, &[tok as i32]).map_err(e)?;
        self.s.copy_htod(&self.act.pos, &[pos as u32]).map_err(e)
    }

    fn read_amax(&self) -> Res<u32> {
        let mut id = [0i32];
        self.s.copy_dtoh(&mut id, &self.act.amax).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok(id[0] as u32)
    }

    /// Um token na posicao `pos` sem graph, com `tap` por camada; devolve o argmax dos logits.
    pub fn step_eager(&self, tok: u32, pos: usize, tap: Option<&mut dyn FnMut(usize, &Muse) -> Res<()>>) -> Res<u32> {
        self.check_pending()?;
        self.set_input(tok, pos)?;
        self.enqueue(tap)?;
        self.read_amax()
    }

    /// Um token na posicao `pos` pelo CUDA graph (gravado na primeira chamada); devolve o argmax. Os logits ficam em
    /// `act.logits`.
    pub fn step(&mut self, tok: u32, pos: usize) -> Res<u32> {
        self.check_pending()?;
        if self.graph.is_none() {
            self.s.sync().map_err(e)?;
            self.s.begin_capture().map_err(e)?;
            let r = self.enqueue(None);
            let g = self.s.end_capture().map_err(e)?;
            r?;
            self.graph = Some(g);
        }
        self.set_input(tok, pos)?;
        self.graph.as_ref().unwrap().launch(&self.s).map_err(e)?;
        self.read_amax()
    }

    /// Bytes de um [`Ring`]: K e V das camadas SWA.
    pub fn ring_bytes(&self) -> usize { self.layers.iter().filter(|l| l.swa).map(|l| l.kc.bytes + l.vc.bytes).sum() }

    /// Copia os aneis das camadas SWA para `r` (alocado na primeira vez). O cache global e por posicao e nao precisa: com
    /// o retrato, o estado de `n` posicoes volta mesmo depois de o anel ter dado a volta. Enfileira, sem sincronizar.
    pub fn save_ring(&self, r: &mut Option<Ring>, n: usize) -> Res<()> {
        self.check_pending()?;
        if r.is_none() { *r = Some(Ring::new(self.ring_bytes()).map_err(e)?); }
        let r = r.as_mut().unwrap();
        let mut off = 0;
        for b in self.layers.iter().filter(|l| l.swa).flat_map(|l| [&l.kc, &l.vc]) {
            self.s.copy_dtod_raw(r.buf.ptr + off as u64, b.ptr, b.bytes).map_err(e)?;
            off += b.bytes;
        }
        r.n = n;
        Ok(())
    }

    /// Volta os aneis das camadas SWA para os de `r` (o cache fica com as posicoes 0..r.n).
    pub fn restore_ring(&self, r: &Ring) -> Res<()> {
        self.check_pending()?;
        let mut off = 0;
        for b in self.layers.iter().filter(|l| l.swa).flat_map(|l| [&l.kc, &l.vc]) {
            self.s.copy_dtod_raw(b.ptr, r.buf.ptr + off as u64, b.bytes).map_err(e)?;
            off += b.bytes;
        }
        Ok(())
    }

    /// Le `n` f32 de um buffer de ativacao (sincroniza).
    pub fn read(&self, b: &DevBuf, n: usize) -> Res<Vec<f32>> { download(&self.s, b, n).map_err(e) }
    /// Le `n` f32 de um ponteiro de dispositivo (sincroniza).
    pub fn read_raw(&self, p: u64, n: usize) -> Res<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.s.copy_dtoh_raw(&mut v, p).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, npy};

    #[test]
    fn rewind_only_inside_the_window() {
        // sem dar a volta no anel, qualquer prefixo vale
        assert!(rewind_ok(2048, 0, 2048) && rewind_ok(2000, 10, 2048));
        // deu a volta: so o proprio estado ou um token antes (a posicao n nao sobrescreveu nada que n precise)
        assert!(rewind_ok(5000, 5000, 2048) && rewind_ok(5000, 4999, 2048));
        assert!(!rewind_ok(5000, 4998, 2048) && !rewind_ok(2049, 0, 2048));
        assert!(!rewind_ok(10, 11, 2048));
    }

    fn golden(step: &str, name: &str) -> Option<npy::Array> {
        let p = format!("{}/{step}/{name}.npy", crate::golden_dir("muse64")?);
        std::path::Path::new(&p).exists().then(|| npy::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")))
    }

    /// `"key": [1, 2, 3]` do meta.json do tools/golden.
    fn id_list(meta: &str, key: &str) -> Vec<u32> {
        let i = meta.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("{key} ausente"));
        let r = &meta[i..];
        let (a, b) = (r.find('[').unwrap(), r.find(']').unwrap());
        r[a + 1..b].split(',').map(|v| v.trim().parse().unwrap()).collect()
    }

    #[test]
    fn dims_strips_trailing_ones() {
        assert_eq!(dims(&[6656, 202048, 1, 1]), vec![6656, 202048]);
        assert_eq!(dims(&[128, 1, 1, 1]), vec![128]);
        assert_eq!(dims(&[1]), vec![1]);
    }

    /// Prompt do `golden/muse64` token a token (eager) e o passo 0 comparado camada a camada com o llama.cpp; depois o
    /// mesmo pelo graph, que tem de dar os mesmos logits.
    #[test]
    fn matches_golden_muse64() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse64") else { eprintln!("SKIP: sem golden muse64"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let (ids, gid) = (id_list(&meta, "prompt_ids"), id_list(&meta, "generated_ids"));
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        let mut next = 0;
        for (p, &t) in ids.iter().enumerate() { next = m.step_eager(t, p, None).unwrap(); }
        assert_eq!(next, gid[0], "primeiro token gerado");
        let lg = m.read(&m.act.logits, m.vocab).unwrap();
        let (mx, cos) = compare(&lg, &golden("step_prompt", "result_output").unwrap().data);
        eprintln!("prompt result_output: max-abs {mx:.3e} cos {cos:.6}");
        // passo 0: camada a camada
        let mut worst = 1.0f64;
        let mut tap = |il: usize, m: &Muse| -> Res<()> {
            let a = &m.act;
            let chk: [(&str, &DevBuf, usize); 7] = [
                ("attn_gate_proj", &a.gate, NH * HD), ("Qcur_rope", &a.q, NH * HD), ("attn_out", &a.pre, NH * HD),
                ("attn_gated", &a.gated, NH * HD), ("attn_o_proj", &a.a, NE), ("ffn_out", &a.f, KS * NE), ("l_out", &a.x, NE)];
            for (name, b, n) in chk {
                let Some(want) = golden("step_0", &format!("{name}-{il}")) else { continue };
                let mut got = m.read(b, n)?;
                for k in 1..n / want.data.len() { for i in 0..want.data.len() { got[i] += got[k * want.data.len() + i]; } }
                got.truncate(want.data.len());
                let (mx, cos) = compare(&got, &want.data);
                worst = worst.min(cos);
                if il < 4 || il % 13 == 12 || cos < 0.999 { eprintln!("L{il:2} {name:15} max-abs {mx:.3e} cos {cos:.6}"); }
            }
            Ok(())
        };
        let t0 = m.step_eager(gid[0], ids.len(), Some(&mut tap)).unwrap();
        let lg = m.read(&m.act.logits, m.vocab).unwrap();
        let (mx, cos) = compare(&lg, &golden("step_0", "result_output").unwrap().data);
        eprintln!("step_0 result_output: max-abs {mx:.3e} cos {cos:.6}; pior cos das camadas {worst:.6}");
        assert_eq!(t0, gid[1]);
        assert!(cos > 0.999, "logits do passo 0: cos {cos}");
        // graph: mesmo passo de novo (a celula e reescrita igual) -> mesmos logits, bit a bit
        let t1 = m.step(gid[0], ids.len()).unwrap();
        let lg2 = m.read(&m.act.logits, m.vocab).unwrap();
        assert_eq!(t1, t0);
        assert!(lg == lg2, "graph e eager divergem");
        let t2 = m.step(gid[1], ids.len() + 1).unwrap();
        assert_eq!(t2, gid[2]);
    }

    /// Prefill do prompt do `golden/muse64` em chunks de 20 (3 chunks: o segundo e o terceiro leem o cache dos anteriores)
    /// contra o llama.cpp camada a camada em todos os tokens; logits do ultimo token; depois o decode segue do cache.
    #[test]
    fn prefill_matches_golden_muse64() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse64") else { eprintln!("SKIP: sem golden muse64"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let (ids, gid) = (id_list(&meta, "prompt_ids"), id_list(&meta, "generated_ids"));
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        let nl = m.layers.len();
        let (mut gated, mut lout) = (vec![Vec::new(); nl], vec![Vec::new(); nl]);
        let mut next = 0;
        for a in (0..ids.len()).step_by(20) {
            let b = (a + 20).min(ids.len());
            let mut tap = |il: usize, m: &Muse| -> Res<()> {
                let pf = m.pf.as_ref().unwrap();
                gated[il].extend(m.read(&pf.att, (b - a) * NH * HD)?);
                lout[il].extend(m.read(&pf.x, (b - a) * NE)?);
                Ok(())
            };
            next = m.prefill(&ids[a..b], a, Some(&mut tap)).unwrap();
        }
        let mut worst = 1.0f64;
        for il in 0..nl {
            for (name, got) in [("attn_gated", &gated[il]), ("l_out", &lout[il])] {
                let want = golden("step_prompt", &format!("{name}-{il}")).unwrap();
                let got = &got[got.len() - want.data.len()..];   // l_out da ultima camada: so o ultimo token
                let (mx, cos) = compare(got, &want.data);
                worst = worst.min(cos);
                if il < 4 || il % 13 == 12 || cos < 0.999 { eprintln!("L{il:2} {name:11} max-abs {mx:.3e} cos {cos:.6}"); }
            }
        }
        let lg = m.read(&m.act.logits, m.vocab).unwrap();
        let (mx, cos) = compare(&lg, &golden("step_prompt", "result_output").unwrap().data);
        eprintln!("prompt result_output: max-abs {mx:.3e} cos {cos:.6}; pior cos das camadas {worst:.6}");
        assert_eq!(next, gid[0], "primeiro token gerado");
        assert!(cos > 0.999 && worst > 0.99, "prefill: logits cos {cos}, pior camada {worst}");
        let t0 = m.step(gid[0], ids.len()).unwrap();
        let lg = m.read(&m.act.logits, m.vocab).unwrap();
        let (_, cos) = compare(&lg, &golden("step_0", "result_output").unwrap().data);
        eprintln!("step_0 depois do prefill: cos {cos:.6}");
        assert_eq!(t0, gid[1]);
        assert!(cos > 0.999, "passo 0 depois do prefill: cos {cos}");
    }

    /// Verificacao de um bloco de 16 contra o decode token a token: argmax e logits de cada linha, e o decode segue certo
    /// depois de um `commit` parcial. As features do gancho do prefill contra o l_out do llama.cpp.
    #[test]
    fn verify_matches_decode() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse64") else { eprintln!("SKIP: sem golden muse64"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let ids = id_list(&meta, "prompt_ids");
        let n = ids.len();
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        let hook = [2usize, 14, 26, 38, 50];
        m.set_hook(&hook).unwrap();
        let first = m.prefill(&ids, 0, None).unwrap();
        let fe = m.read_raw(m.feats().unwrap(), n * hook.len() * NE).unwrap();
        for (j, &l) in hook.iter().enumerate() {
            let want = golden("step_prompt", &format!("l_out-{}", l - 1)).unwrap();
            let got: Vec<f32> = (0..n).flat_map(|t| fe[(t * hook.len() + j) * NE..][..NE].to_vec()).collect();
            let (mx, cos) = compare(&got, &want.data);
            eprintln!("gancho camada {l}: max-abs {mx:.3e} cos {cos:.6}");
            assert!(cos > 0.999, "features da camada {l}: cos {cos}");
        }
        // decode: 16 tokens e os logits de cada passo
        let (mut d, mut dl) = (vec![], vec![]);
        let mut tok = first;
        for i in 0..VMAX {
            tok = m.step(tok, n + i).unwrap();
            d.push(tok);
            dl.push(m.read(&m.act.logits, m.vocab).unwrap());
        }
        // o mesmo bloco pela verificacao, num cache refeito pelo prefill
        m.prefill(&ids, 0, None).unwrap();
        let block: Vec<u32> = std::iter::once(first).chain(d[..VMAX - 1].iter().copied()).collect();
        let t0 = std::time::Instant::now();
        let r = m.verify(&block, n).unwrap();
        let tv = t0.elapsed().as_secs_f64() * 1e3;
        let vl = m.read_raw(m.verify_logits().unwrap(), VMAX * m.vocab).unwrap();
        let mut worst = 1.0f64;
        for i in 0..VMAX {
            let (_, cos) = compare(&vl[i * m.vocab..(i + 1) * m.vocab], &dl[i]);
            worst = worst.min(cos);
        }
        eprintln!("verify de {VMAX}: {tv:.1} ms; argmax {:?} vs decode {:?}; pior cos dos logits {worst:.6}", r, d);
        // argmax diferente so em empate: margem no decode entre os dois menor que 0,1
        for i in (0..VMAX).filter(|&i| r[i] != d[i]) {
            let (a, b) = (dl[i][d[i] as usize], dl[i][r[i] as usize]);
            let (va, vb) = (vl[i * m.vocab + d[i] as usize], vl[i * m.vocab + r[i] as usize]);
            eprintln!("linha {i}: decode {}={a:.4} {}={b:.4}; verify {va:.4} {vb:.4}", d[i], r[i]);
            assert!(a - b < 0.1, "linha {i}: argmax {} vs decode {} com margem {}", r[i], d[i], a - b);
        }
        assert!(worst > 0.999, "logits da verificacao: cos {worst}");
        assert!(m.step(1, n).is_err(), "decode com verify pendente");
        // aceita 5 (a ancora e 4 do bloco): o decode segue de n + 5 com d[4]
        m.commit(5).unwrap();
        let t5 = m.step(d[4], n + 5).unwrap();
        let (_, cos) = compare(&m.read(&m.act.logits, m.vocab).unwrap(), &dl[5]);
        eprintln!("decode depois do commit(5): {t5} vs {}, cos {cos:.6}", d[5]);
        assert_eq!(t5, d[5]);
        assert!(cos > 0.9999, "decode depois do commit: cos {cos}");
        // tempo de verificacao em regime (media de 5)
        let t0 = std::time::Instant::now();
        for _ in 0..5 { m.verify(&block, n + 6).unwrap(); m.commit(0).unwrap(); }
        eprintln!("verify de {VMAX} em regime: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3 / 5.0);
    }

    /// Verify depois da janela SWA (2300 tokens, o anel ja deu a volta; as chaves divididas em muitas fatias no `muse_fa`)
    /// contra o decode das mesmas posicoes.
    #[test]
    fn verify_matches_decode_long() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse64") else { eprintln!("SKIP: sem golden muse64"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let ids: Vec<u32> = id_list(&meta, "prompt_ids").into_iter().cycle().take(2300).collect();
        let n = ids.len();
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        let mut tok = m.prefill(&ids, 0, None).unwrap();
        let first = tok;
        let (mut d, mut dl) = (vec![], vec![]);
        for i in 0..VMAX {
            tok = m.step(tok, n + i).unwrap();
            d.push(tok);
            dl.push(m.read(&m.act.logits, m.vocab).unwrap());
        }
        m.prefill(&ids, 0, None).unwrap();
        let block: Vec<u32> = std::iter::once(first).chain(d[..VMAX - 1].iter().copied()).collect();
        let mut run = |split: bool| {
            m.fa_split = split;
            let r = m.verify(&block, n).unwrap();
            let vl = m.read_raw(m.verify_logits().unwrap(), VMAX * m.vocab).unwrap();
            m.commit(0).unwrap();
            (r, vl)
        };
        let (r1, v1) = run(false);
        let (r, vl) = run(true);
        let (mx, cos) = compare(&vl, &v1);
        eprintln!("verify com split vs sem: max-abs {mx:.3e} cos {cos:.7}; argmax {:?} vs {:?}", r, r1);
        // a saida da atencao com e sem split na mesma entrada: o bloco pelo prefill com tap, nas camadas 0 (SWA) e 3 (a
        // primeira global). O prefill grava o bloco no anel por cima de celulas que a outra passada le: cache refeito antes.
        let mut atts: Vec<Vec<Vec<f32>>> = vec![];
        for split in [false, true] {
            m.prefill(&ids, 0, None).unwrap();
            m.fa_split = split;
            let mut a = vec![];
            let mut tap = |il: usize, mm: &Muse| -> Res<()> {
                if il == 0 || il == 3 { a.push(mm.read(&mm.pf.as_ref().unwrap().att, VMAX * NH * HD)?); }
                Ok(())
            };
            m.prefill(&block, n, Some(&mut tap)).unwrap();
            atts.push(a);
        }
        for (j, il) in [0, 3].iter().enumerate() {
            let (mx, cos) = compare(&atts[1][j], &atts[0][j]);
            eprintln!("atencao da camada {il} com split vs sem: max-abs {mx:.3e} cos {cos:.8}");
            // a camada 0 tem a mesma entrada; a 3 ja herda o arredondamento das anteriores
            assert!(cos > if *il == 0 { 0.999999 } else { 0.9999 }, "split na camada {il}: cos {cos}");
        }
        // contra o decode: este texto repetido e sensivel (o prefill do F3 da 0,9983 aqui), limite mais largo
        for i in 0..VMAX {
            let (_, cos) = compare(&vl[i * m.vocab..(i + 1) * m.vocab], &dl[i]);
            let gap = dl[i][d[i] as usize] - dl[i][r[i] as usize];
            eprintln!("linha {i}: verify {} decode {} cos {cos:.6}", r[i], d[i]);
            assert!(cos > 0.995, "linha {i}: cos {cos}");
            assert!(r[i] == d[i] || gap < 0.5, "linha {i}: argmax {} vs decode {} com margem {gap}", r[i], d[i]);
        }
    }

    /// Prompt longo (`golden/muse-long`: o do muse64 repetido 47 vezes, 2586 tokens, passa da janela SWA de 2048) pelo
    /// prefill em chunks de 512 e token a token pelo decode, os dois contra o llama.cpp: x do ultimo token nas camadas
    /// gravadas e logits. Mede os dois.
    #[test]
    fn prefill_matches_golden_long() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse-long") else { eprintln!("SKIP: sem golden muse-long"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let (ids, gid) = (id_list(&meta, "prompt_ids"), id_list(&meta, "generated_ids"));
        let gl = |name: &str| -> Option<Vec<f32>> {
            let p = format!("{dir}/step_prompt/{name}.npy");
            std::path::Path::new(&p).exists().then(|| { let a = npy::read(&p).unwrap(); a.data[a.data.len() - NE.min(a.data.len())..].to_vec() })
        };
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        m.chunk = 512;
        let nl = m.layers.len();
        let t0 = std::time::Instant::now();
        let a = m.prefill(&ids, 0, None).unwrap();
        let tp = t0.elapsed().as_secs_f64();
        let la = m.read(&m.act.logits, m.vocab).unwrap();
        // de novo com tap: x do ultimo token depois de cada camada (o ultimo chunk e o que fica)
        let tl = ids.len() - (ids.len() - 1) / m.chunk * m.chunk;
        let mut xa = vec![Vec::new(); nl];
        let mut tap = |il: usize, m: &Muse| -> Res<()> { xa[il] = m.read(&m.pf.as_ref().unwrap().x, tl * NE)?.split_off((tl - 1) * NE); Ok(()) };
        m.prefill(&ids, 0, Some(&mut tap)).unwrap();
        let t1 = std::time::Instant::now();
        for (p, &t) in ids[..ids.len() - 1].iter().enumerate() { m.step(t, p).unwrap(); }
        let mut xb = vec![Vec::new(); nl];
        let mut tap = |il: usize, m: &Muse| -> Res<()> { xb[il] = m.read(&m.act.x, NE)?; Ok(()) };
        let b = m.step_eager(ids[ids.len() - 1], ids.len() - 1, Some(&mut tap)).unwrap();
        let td = t1.elapsed().as_secs_f64();
        let lb = m.read(&m.act.logits, m.vocab).unwrap();
        for il in 0..nl {
            let Some(want) = gl(&format!("l_out-{il}")) else { continue };
            let ((ma, ca), (mb, cb)) = (compare(&xa[il], &want), compare(&xb[il], &want));
            eprintln!("L{il:2} ({}) ultimo token: prefill max-abs {ma:.3e} cos {ca:.6} | decode max-abs {mb:.3e} cos {cb:.6}",
                      if m.layers[il].swa { "swa" } else { "global" });
        }
        let want = &npy::read(&format!("{dir}/step_prompt/result_output.npy")).unwrap().data;
        let ((ma, ca), (mb, cb)) = (compare(&la, want), compare(&lb, want));
        eprintln!("{} tokens: prefill {tp:.2} s ({:.0} t/s), decode {td:.2} s", ids.len(), ids.len() as f64 / tp);
        eprintln!("logits: prefill max-abs {ma:.3e} cos {ca:.6} (argmax {a}) | decode max-abs {mb:.3e} cos {cb:.6} (argmax {b}) | llama.cpp {}", gid[0]);
        assert_eq!(a, gid[0]);
        // 0,997: o cos dos logits de 2586 tokens balanca com a ordem das somas (fatias de K do mmq: 0,9996 com 8, 0,9978 com 2; o decode
        // fica em 0,9983); o argmax acima e as camadas iniciais (L15 cos 0,99995) seguram o resto.
        assert!(ca > 0.997, "prefill x llama.cpp: cos {ca}");
    }

    /// Greedy pelo graph contra o `golden/muse-greedy400` (llama.cpp, KV f16), com teacher forcing: cada passo recebe o
    /// token do llama.cpp e o nosso argmax tem de dar o proximo dele. A conta nao e a mesma do llama.cpp (x quantizado
    /// por bloco, ordem das somas: ~0,5 de max-abs nos logits), entao um empate apertado pode virar; exige >= 97% das 400
    /// posicoes iguais e toda diferenca com margem < 0,25 (logits ate ~20, softcap). Mede o decode (graph + id).
    #[test]
    fn greedy_matches_golden() {
        let Some(path) = test_model() else { return };
        let Some(dir) = crate::golden_dir("muse-greedy400") else { eprintln!("SKIP: sem golden muse-greedy400"); return };
        let js = std::fs::read_to_string(format!("{dir}/greedy.json")).unwrap();
        let (ids, want) = (id_list(&js, "prompt_ids"), id_list(&js, "generated_ids"));
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        let t0 = std::time::Instant::now();
        let mut next = 0;
        for (p, &t) in ids.iter().enumerate() { next = m.step(t, p).unwrap(); }
        let tp = t0.elapsed().as_secs_f64();
        let (mut same, mut worst, mut td) = (0, 0f32, 0f64);
        for i in 0..want.len() {
            if i > 0 {
                let t1 = std::time::Instant::now();
                next = m.step(want[i - 1], ids.len() + i - 1).unwrap();
                td += t1.elapsed().as_secs_f64();
            }
            if next == want[i] { same += 1; continue; }
            let lg = m.read(&m.act.logits, m.vocab).unwrap();
            let gap = lg[next as usize] - lg[want[i] as usize];
            eprintln!("posicao {i}: nosso {next} ({:.4}), llama.cpp {} ({:.4}), margem {gap:.4}", lg[next as usize], want[i], lg[want[i] as usize]);
            worst = worst.max(gap);
        }
        let n = want.len() - 1;
        eprintln!("prompt {} tokens em {:.2} s ({:.1} t/s, token a token); decode {n} tokens em {td:.2} s = {:.2} t/s",
                  ids.len(), tp, ids.len() as f64 / tp, n as f64 / td);
        eprintln!("argmax igual ao llama.cpp em {same} de {}; maior margem nas diferencas {worst:.4}", want.len());
        assert!(same * 100 >= want.len() * 97, "so {same} de {} iguais", want.len());
        assert!(worst < 0.25, "diferenca com margem {worst}: nao e empate");
    }
}
