//! Drafter DFlash2 do Muse Glimmer 1.5 (GGUF arch `dflash`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`), nativo: a mesma
//! familia do `dflash/` do Qwen4, com as dimensoes do Muse (5 camadas, 6656, 32/8 cabecas, conv de 2 taps, seletor rank
//! 256 top-16). Referencia: llama.cpp `src/models/dflash.cpp` (build_inject / build_layers / build_logits),
//! `dflash2.cpp` (conv e seletor) e `common/speculative.cpp` (o driver e a caminhada do lattice). Kernels em
//! `kernels/muse_df.cu`; os matmuls Q4_K pelo `Mmq` (o do prefill), os BF16 por `mdf_bf16`.
//!
//! - `inject`: features do alvo f32 [n][5][6656] (entradas das camadas 2, 14, 26, 38, 50) -> fc -> RMS norm -> por camada
//!   k_proj / v_proj -> norma e RoPE NEOX no k -> anel de 2048 celulas f16 (a janela SWA das 5 camadas).
//! - `propose`: bloco [ancora, MASK x k] nas posicoes pos..pos+k, embeddings do `token_embd` do alvo, 5 camadas nao
//!   causais (conv dinamica de 2 taps antes de q/k/v e depois da saida, nos dois sub-blocos), `output_norm`, logits pelo
//!   `output` do alvo (sem logit_scale nem softcap: o GGUF do drafter nao traz as chaves), top-16 por linha, seletor e a
//!   caminhada gulosa. Tudo no stream do alvo; uma sincronizacao no fim.
use crate::gemv::ty_from_gguf;
use crate::gemv_fast as ff;
use crate::mmq::{self, Mmq};
use crate::muse::{Mat, Muse, Ring};
use crate::{min_free, upload};
use king_cuda::{arg, cubin, DevBuf, Device, Function, Graph, Launch, Module, Stream};
use king_gguf::{DflashHparams, Gguf};
use king_quant::GgmlType;
use std::ffi::c_void;

const NE: usize = 6656;
const HD: usize = 128;
const NH: usize = 32;
const NKV: usize = 8;
const NL: usize = 5;
const NF: usize = 19968;
const QKV: usize = (NH + 2 * NKV) * HD;
const PROJ: usize = 1664;
const WIN: usize = 2048;
const CELLS: usize = WIN + 16;
const TK: usize = 16;
const SELR: usize = 256;
const NCH: usize = 32;
/// Linhas do bloco (ancora + 15 mascaras) no maximo.
pub const MAXT: usize = 16;
/// Posicoes por passada da injecao.
const CH: usize = 128;

type Res<T> = Result<T, String>;
fn e(x: king_cuda::Error) -> String { x.to_string() }

/// Primeiro caminho de `KING_MUSE_DRAFT` (o GGUF do drafter) para testes. `None` (com o motivo) se nao ha.
pub fn test_draft() -> Option<String> {
    match std::env::var("KING_MUSE_DRAFT") {
        Ok(p) if std::path::Path::new(&p).exists() => Some(p),
        Ok(p) => { eprintln!("SKIP: KING_MUSE_DRAFT={p} nao existe"); None }
        Err(_) => { eprintln!("SKIP: KING_MUSE_DRAFT nao definido"); None }
    }
}

fn dims(shape: &[u64]) -> Vec<usize> {
    let mut d: Vec<usize> = shape.iter().map(|&v| v as usize).collect();
    while d.len() > 1 && d[d.len() - 1] == 1 { d.pop(); }
    d
}

struct Layer {
    attn_norm: DevBuf, attn_proj: DevBuf, attn_base: DevBuf, qkv: Mat, qn: DevBuf, kn: DevBuf, o: Mat,
    ffn_norm: DevBuf, ffn_proj: DevBuf, ffn_base: DevBuf, gu: Mat, down: Mat,
    /// anel + bloco: K/V f16 [kv_head][CELLS][128]
    kc: DevBuf, vc: DevBuf,
}

/// Os kernels de `muse_df.cu`.
struct Kf { embed: Function, norm: Function, bf16: Function, bf16_sum: Function, conv: Function, qk: Function, inject: Function, attn: Function,
            topk1: Function, topk2: Function, sel: Function, walk: Function }
impl Kf {
    fn new(m: &Module) -> Res<Self> {
        let f = |n: &str| m.function(n).map_err(e);
        Ok(Self { embed: f("mdf_embed")?, norm: f("mdf_norm")?, bf16: f("mdf_bf16")?, bf16_sum: f("mdf_bf16_sum")?, conv: f("mdf_conv")?, qk: f("mdf_qk")?, inject: f("mdf_inject")?,
                  attn: f("mdf_attn")?, topk1: f("mdf_topk1")?, topk2: f("mdf_topk2")?, sel: f("mdf_selector")?, walk: f("mdf_walk")? })
    }
}

fn go(s: &Stream, f: Function, grid: (u32, u32), block: u32, smem: u32, args: &mut [*mut c_void]) -> Res<()> {
    // SAFETY: cada chamada passa os argumentos na ordem e nos tipos da assinatura do kernel em muse_df.cu.
    unsafe { s.launch(f, Launch { grid: (grid.0, grid.1, 1), block: (block, 1, 1), smem }, args) }.map_err(e)
}

/// `y[t][row] = w[row] . x[t]`, w BF16 [rows][k] (k multiplo de 512), x f32 [t][k], t <= 16. As fatias de 512 colunas
/// (`mdf_bf16`) vao para `part` (k / 512 * t * rows floats) e o `mdf_bf16_sum` soma.
#[allow(clippy::too_many_arguments)]
fn bf16_mm(s: &Stream, k: &Kf, w: u64, x: u64, out: u64, rows: usize, kk: usize, t: usize, part: u64) -> Res<()> {
    assert!(t <= MAXT && kk % 512 == 0);
    let nz = kk / 512;
    let (mut w, mut x, mut pp, mut r, mut kk_, mut t_) = (w, x, part, rows as i32, kk as i32, t as i32);
    go(s, k.bf16, (rows.div_ceil(32) as u32, nz as u32), 256, 0, &mut [arg!(w), arg!(x), arg!(pp), arg!(r), arg!(kk_), arg!(t_)])?;
    let (mut nz_, mut n, mut out) = (nz as i32, (t * rows) as i32, out);
    go(s, k.bf16_sum, ((t * rows).div_ceil(256) as u32, 1), 256, 0, &mut [arg!(pp), arg!(nz_), arg!(n), arg!(out)])
}

/// Candidatos e scores do ultimo `propose` (R = k linhas, posicoes 1..=k do bloco).
pub struct Lattice {
    /// token escolhido na caminhada gulosa, por linha
    pub ids: Vec<u32>,
    /// 1 / sum exp(s - smax) do escolhido: a probabilidade dele entre os 16 scores da linha do predecessor
    pub conf: Vec<f32>,
    /// [R][16] ids dos top-16 por linha, em ordem decrescente de logit
    pub cand: Vec<u32>,
    /// [R][16 predecessor][16 candidato]: score = successor . (predecessor * gate) + logit. Na linha 0 todos os
    /// predecessores sao a ancora (as 16 linhas sao iguais).
    pub scores: Vec<f32>,
}

/// Ativacoes do bloco (T <= 16 linhas, f32 por linha). Depois de cada camada ainda tem os valores dela (o `tap`).
pub struct Acts {
    pub x: DevBuf, pub xn: DevBuf, pub dyn_a: DevBuf, pub xc: DevBuf, pub qkv: DevBuf, pub q: DevBuf, pub att: DevBuf, pub ao: DevBuf,
    pub x2: DevBuf, pub xn2: DevBuf, pub dyn_f: DevBuf, pub xc2: DevBuf, pub gu: DevBuf, pub f: DevBuf, pub hn: DevBuf,
    pub logits: DevBuf, gate: DevBuf, tok: DevBuf,
    /// posicao do bloco (1 int) que o CUDA graph do propose le
    p0: DevBuf,
    /// imagem Q8 do x do mmq (a maior: a injecao de CH colunas de 33280) e as parciais do split-K
    y: DevBuf, tmp: DevBuf,
    pv: DevBuf, pi: DevBuf, cand: DevBuf, val: DevBuf, scores: DevBuf, ids: DevBuf, conf: DevBuf,
    /// ids | conf | cand | scores juntos para uma copia so
    outb: DevBuf,
    /// injecao: saida do fc, normalizada, k|v de todas as camadas, ponteiros por camada
    ef: DevBuf, en: DevBuf, kvo: DevBuf, tbl: DevBuf,
}
const OUT_IDS: usize = 0;
const OUT_CONF: usize = 16;
const OUT_CAND: usize = 32;
const OUT_SCORES: usize = OUT_CAND + MAXT * TK;
const OUT_WORDS: usize = OUT_SCORES + MAXT * TK * TK;

pub struct MuseDraft {
    pub hp: DflashHparams,
    mask: u32,
    vocab: usize,
    eps: f32,
    theta: f32,
    _m: Module,
    k: Kf,
    mmq: Mmq,
    layers: Vec<Layer>,
    fc: Mat, enc_norm: DevBuf, out_norm: DevBuf, kv_all: Mat,
    sel_hidden: DevBuf, sel_pred: DevBuf, sel_succ: DevBuf,
    pub act: Acts,
    /// posicoes injetadas: 0..n_pos
    n_pos: usize,
    last: Option<Lattice>,
    /// CUDA graphs do propose, um por k (`QR_MUSE_DGRAPH=0` desliga)
    graphs: Vec<(usize, Graph)>,
}

impl MuseDraft {
    /// Carrega o drafter (pesos Q4_K re-arrumados para o mmq, BF16 como estao) no stream do alvo. Confere hparams, tipo e
    /// forma de todo tensor e a VRAM livre antes de alocar.
    pub fn load(g: &Gguf, dev: &Device, target: &Muse) -> Res<Self> {
        let hp = g.dflash_hparams().map_err(|x| x.to_string())?;
        let want = [(hp.n_embd as usize, NE, "n_embd"), (hp.n_head as usize, NH, "n_head"), (hp.n_head_kv as usize, NKV, "n_head_kv"),
                    (hp.key_length as usize, HD, "key_length"), (hp.n_ff as usize, NF, "n_ff"), (hp.block_count as usize, NL, "block_count"),
                    (hp.conv_kernel_size as usize, 2, "conv_kernel_size"), (hp.conv_group_size as usize, 16, "conv_group_size"),
                    (hp.selector_rank as usize, SELR, "selector_rank"), (hp.selector_top_k as usize, TK, "selector_top_k"),
                    (hp.block_size as usize, MAXT, "block_size"), (hp.sliding_window as usize, WIN, "sliding_window"),
                    (hp.target_layers.len() * target.hp.n_embd as usize, NL * NE, "target_layers x n_embd do alvo")];
        for (got, w, n) in want { if got != w { return Err(format!("muse_df: {n} = {got}, os kernels sao para {w}")); } }
        if hp.causal || hp.swa_layers.iter().any(|&b| !b) { return Err("muse_df: so o drafter nao causal com janela em todas as camadas".into()); }
        let mask = g.metadata().get("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).ok_or("muse_df: tokenizer.ggml.mask_token_id ausente")? as u32;
        let vocab = target.vocab;
        if mask as usize >= vocab { return Err(format!("muse_df: token mascara {mask} fora do vocabulario {vocab}")); }
        if target.output.ty != GgmlType::Q4K || target.output.rows != vocab { return Err(format!("muse_df: output do alvo {:?} x {}, esperado Q4_K x {vocab}", target.output.ty, target.output.rows)); }
        let need: usize = g.tensors().iter().map(|t| t.nbytes.unwrap_or(0) as usize).sum::<usize>() + NL * 8 * CELLS * HD * 2 * 2 + (160 << 20);
        let (free, _) = dev.mem_info().map_err(e)?;
        if need + min_free() > free {
            return Err(format!("muse_df: precisa de {} MiB de VRAM e ha {} MiB livres (folga {} MiB)", need >> 20, free >> 20, min_free() >> 20));
        }
        let s = &target.s;
        let t = |n: &str| g.tensor(n).ok_or(format!("{n} ausente"));
        let vecf = |n: &str, shape: &[usize]| -> Res<DevBuf> {
            let x = t(n)?;
            if x.info.ty != king_gguf::GgmlType::F32 || dims(&x.info.shape) != shape { return Err(format!("{n}: esperado F32 {shape:?}, veio {:?} {:?}", x.info.ty, x.info.shape)); }
            upload(s, x.data).map_err(e)
        };
        // BF16 [rows][cols] como esta no GGUF (ne0 = cols)
        let bf16 = |n: &str, cols: usize, rows: usize| -> Res<DevBuf> {
            let x = t(n)?;
            if x.info.ty != king_gguf::GgmlType::BF16 || dims(&x.info.shape) != [cols, rows] { return Err(format!("{n}: esperado BF16 [{cols}, {rows}], veio {:?} {:?}", x.info.ty, x.info.shape)); }
            upload(s, x.data).map_err(e)
        };
        // Q4_K empilhadas (mesmo x): linhas de cada uma em ordem, repacked para o mmq
        let mat = |names: &[String], cols: usize, rows: &[usize]| -> Res<Mat> {
            let ts = names.iter().map(|n| t(n)).collect::<Res<Vec<_>>>()?;
            for ((x, n), &r) in ts.iter().zip(names).zip(rows) {
                if x.info.ty != king_gguf::GgmlType::Q4K { return Err(format!("{n}: esperado Q4_K, veio {:?}", x.info.ty)); }
                if dims(&x.info.shape) != [cols, r] { return Err(format!("{n}: forma {:?}, esperado [{cols}, {r}]", x.info.shape)); }
            }
            let ty = ty_from_gguf(ts[0].info.ty).filter(|&q| ff::supported(q) && mmq::supported(q)).ok_or(format!("{}: tipo sem mmq", names[0]))?;
            let src: Vec<u8> = ts.iter().flat_map(|x| x.data.iter().copied()).collect();
            let total: usize = rows.iter().sum();
            let packed = ff::repack_muse(ty, &src, total, cols).map_err(|m| format!("{}: {m}", names[0]))?;
            Ok(Mat { buf: upload(s, &packed).map_err(e)?, ty, rows: total })
        };
        let mut layers = Vec::with_capacity(NL);
        for il in 0..NL {
            let n = |x: &str| format!("blk.{il}.{x}");
            let kvb = NKV * CELLS * HD * 2;
            let (kc, vc) = (DevBuf::new(kvb).map_err(e)?, DevBuf::new(kvb).map_err(e)?);
            s.memset(&kc, 0).map_err(e)?;
            s.memset(&vc, 0).map_err(e)?;
            layers.push(Layer {
                attn_norm: vecf(&n("attn_norm.weight"), &[NE])?,
                attn_proj: bf16(&n("attn_conv_proj.weight"), NE, PROJ)?,
                attn_base: vecf(&n("attn_conv_base"), &[NE, 2, 2])?,
                qkv: mat(&[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")], NE, &[NH * HD, NKV * HD, NKV * HD])?,
                qn: vecf(&n("attn_q_norm.weight"), &[HD])?, kn: vecf(&n("attn_k_norm.weight"), &[HD])?,
                o: mat(&[n("attn_output.weight")], NH * HD, &[NE])?,
                ffn_norm: vecf(&n("ffn_norm.weight"), &[NE])?,
                ffn_proj: bf16(&n("ffn_conv_proj.weight"), NE, PROJ)?,
                ffn_base: vecf(&n("ffn_conv_base"), &[NE, 2, 2])?,
                gu: mat(&[n("ffn_gate.weight"), n("ffn_up.weight")], NE, &[NF, NF])?,
                down: mat(&[n("ffn_down.weight")], NF, &[NE])?,
                kc, vc,
            });
        }
        let kv_names: Vec<String> = (0..NL).flat_map(|il| [format!("blk.{il}.attn_k.weight"), format!("blk.{il}.attn_v.weight")]).collect();
        let kv_all = mat(&kv_names, NE, &[NKV * HD; 2 * NL])?;
        let fc = mat(&["fc.weight".to_string()], NL * NE, &[NE])?;
        let enc_norm = vecf("enc.output_norm.weight", &[NE])?;
        let out_norm = vecf("output_norm.weight", &[NE])?;
        let sel_hidden = bf16("selector_hidden.weight", NE, SELR)?;
        let sel_pred = bf16("selector_predecessor.weight", SELR, vocab)?;
        let sel_succ = bf16("selector_successor.weight", SELR, vocab)?;
        let m = Module::load(cubin::MUSE_DF).map_err(e)?;
        let k = Kf::new(&m)?;
        let b = |n: usize| DevBuf::new(n * 4).map_err(e);
        let mut ptrs: Vec<u64> = layers.iter().map(|l| l.kn.ptr).collect();
        ptrs.extend(layers.iter().map(|l| l.kc.ptr));
        ptrs.extend(layers.iter().map(|l| l.vc.ptr));
        let act = Acts {
            x: b(MAXT * NE)?, xn: b(MAXT * NE)?, dyn_a: b(MAXT * PROJ)?, xc: b(MAXT * NE)?, qkv: b(MAXT * QKV)?, q: b(MAXT * NH * HD)?,
            att: b(MAXT * NH * HD)?, ao: b(MAXT * NE)?, x2: b(MAXT * NE)?, xn2: b(MAXT * NE)?, dyn_f: b(MAXT * PROJ)?, xc2: b(MAXT * NE)?,
            gu: b(MAXT * 2 * NF)?, f: b(MAXT * NE)?, hn: b(MAXT * NE)?, logits: b((MAXT - 1) * vocab)?, gate: b(MAXT * SELR)?, tok: b(MAXT)?, p0: b(1)?,
            y: DevBuf::new(mmq::y_bytes(NL * NE, CH)).map_err(e)?, tmp: b(4 * CH * NE)?,
            pv: b((MAXT - 1) * NCH * TK)?, pi: b((MAXT - 1) * NCH * TK)?, cand: b(MAXT * TK)?, val: b(MAXT * TK)?, scores: b(MAXT * TK * TK)?,
            ids: b(MAXT)?, conf: b(MAXT)?, outb: b(OUT_WORDS)?,
            ef: b(CH * NE)?, en: b(CH * NE)?, kvo: b(CH * NL * 2 * NKV * HD)?, tbl: upload(s, &ptrs).map_err(e)?,
        };
        s.sync().map_err(e)?;
        let mut mmq = Mmq::new(dev.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as usize).map_err(e)?;
        mmq.lay16 = ff::l16_on();
        Ok(Self { eps: hp.rms_eps, theta: hp.rope_freq_base, hp, mask, vocab, _m: m, k, mmq, layers, fc, enc_norm, out_norm, kv_all,
                  sel_hidden, sel_pred, sel_succ, act, n_pos: 0, last: None, graphs: vec![] })
    }

    /// Posicoes injetadas (o contexto do proximo bloco e 0..n_pos).
    pub fn n_pos(&self) -> usize { self.n_pos }

    /// Esquece as posicoes >= `n` (as do alvo que a verificacao rejeitou). O anel nao guarda o que ja foi sobrescrito: so
    /// vale voltar para dentro da ultima janela de 2048.
    pub fn truncate(&mut self, n: usize) { self.n_pos = self.n_pos.min(n); }

    /// Copia o K/V das camadas (aneis de WIN celulas) para `r` com `n_pos()` posicoes; ver [`Muse::save_ring`].
    pub fn save_ring(&self, s: &Stream, r: &mut Option<Ring>) -> Res<()> {
        let bytes: usize = self.layers.iter().map(|l| l.kc.bytes + l.vc.bytes).sum();
        if r.is_none() { *r = Some(Ring::new(bytes).map_err(e)?); }
        let r = r.as_mut().unwrap();
        let mut off = 0;
        for b in self.layers.iter().flat_map(|l| [&l.kc, &l.vc]) {
            s.copy_dtod_raw(r.ptr() + off as u64, b.ptr, b.bytes).map_err(e)?;
            off += b.bytes;
        }
        r.n = self.n_pos;
        Ok(())
    }

    /// Volta o K/V das camadas para o de `r` (`n_pos()` = r.n).
    pub fn restore_ring(&mut self, s: &Stream, r: &Ring) -> Res<()> {
        let mut off = 0;
        for b in self.layers.iter().flat_map(|l| [&l.kc, &l.vc]) {
            s.copy_dtod_raw(b.ptr, r.ptr() + off as u64, b.bytes).map_err(e)?;
            off += b.bytes;
        }
        self.n_pos = r.n;
        Ok(())
    }

    /// `dst = w x`, x f32 [ncols][ldx] (k = `cols` valores; `sw` != 0: silu(x[i]) * x[i + sw]) quantizado em `act.y`. Poucas
    /// colunas (o bloco) pelo `mm_few`, a injecao (ate CH) pelo mmq.
    #[allow(clippy::too_many_arguments)]
    fn qmm(&self, s: &Stream, w: &Mat, x: u64, ldx: usize, cols: usize, ncols: usize, sw: usize, dst: u64) -> Res<()> {
        let y = self.act.y.ptr;
        if std::env::var("QR_MUSE_FEW").map_or(true, |v| v != "0") && self.mmq.few_ok(w.ty, w.rows, cols, ncols) {
            self.mmq.quant_few(s, w.ty, x, ldx, cols, ncols, y, sw).map_err(e)?;
            self.mmq.mm_few(s, w.ty, w.buf.ptr, w.rows, cols, y, ncols, dst, w.rows).map_err(e)
        } else {
            self.mmq.quant(s, w.ty, x, ldx, cols, ncols, ncols, y, None, sw).map_err(e)?;
            self.mmq.mm(s, w.ty, w.buf.ptr, w.rows, cols, y, ncols, dst, w.rows, 0, (self.act.tmp.ptr, self.act.tmp.bytes / 4)).map_err(e)
        }
    }

    /// Injeta as features do alvo das posicoes `pos0..pos0+n`: `feats` = f32 [n][5][6656] no dispositivo (as entradas das
    /// camadas 2, 14, 26, 38, 50 de cada token, nessa ordem). Enfileira no stream do alvo, sem sincronizar. `pos0` tem de ser
    /// <= `n_pos()` (reinjetar depois de um `truncate` sobrescreve).
    pub fn inject(&mut self, target: &Muse, feats: u64, n: usize, pos0: usize) -> Res<()> {
        if pos0 > self.n_pos { return Err(format!("muse_df: injecao em {pos0} deixa buraco (injetadas {})", self.n_pos)); }
        let (s, a) = (&target.s, &self.act);
        for off in (0..n).step_by(CH) {
            let m = CH.min(n - off);
            let x = feats + (off * NL * NE * 4) as u64;
            self.qmm(s, &self.fc, x, NL * NE, NL * NE, m, 0, a.ef.ptr)?;
            let (mut ef, mut w, mut eps, mut en) = (a.ef.ptr, self.enc_norm.ptr, self.eps, a.en.ptr);
            go(s, self.k.norm, (m as u32, 1), 1024, 0, &mut [arg!(ef), arg!(w), arg!(eps), arg!(en)])?;
            self.qmm(s, &self.kv_all, a.en.ptr, NE, NE, m, 0, a.kvo.ptr)?;
            let (mut kvo, mut tbl, mut p0, mut th) = (a.kvo.ptr, a.tbl.ptr, (pos0 + off) as i32, self.theta);
            go(s, self.k.inject, (m as u32, (NL * NKV) as u32), HD as u32, 0, &mut [arg!(kvo), arg!(tbl), arg!(eps), arg!(p0), arg!(th)])?;
        }
        self.n_pos = pos0 + n;
        Ok(())
    }

    /// Rascunha greedy de `k` (1..=15) tokens para a posicao `pos` (= `n_pos()`) a partir da ancora (o ultimo token aceito,
    /// ainda sem as features no cache). `tap(il, self)` depois de cada camada (sincroniza). Uma sincronizacao no fim.
    pub fn propose_tap(&mut self, target: &Muse, anchor: u32, pos: usize, k: usize, mut tap: Option<&mut dyn FnMut(usize, &MuseDraft) -> Res<()>>) -> Res<Vec<u32>> {
        if k == 0 || k >= MAXT { return Err(format!("muse_df: k = {k} fora de 1..={}", MAXT - 1)); }
        if pos != self.n_pos { return Err(format!("muse_df: bloco na posicao {pos} com {} injetadas", self.n_pos)); }
        if anchor as usize >= self.vocab { return Err(format!("muse_df: ancora {anchor} fora do vocabulario {}", self.vocab)); }
        let t = k + 1;
        let mut ids = vec![self.mask as i32; t];
        ids[0] = anchor as i32;
        let s = &target.s;
        s.copy_htod(&self.act.tok, &ids).map_err(e)?;
        // ~130 launches: num CUDA graph por k, com a posicao lida de act.p0
        if tap.is_none() && std::env::var("QR_MUSE_DGRAPH").map_or(true, |v| v != "0") {
            s.copy_htod(&self.act.p0, &[pos as i32]).map_err(e)?;
            if !self.graphs.iter().any(|g| g.0 == k) {
                s.sync().map_err(e)?;
                s.begin_capture().map_err(e)?;
                let r = self.enqueue(target, k, pos, self.act.p0.ptr, &mut None);
                let g = s.end_capture().map_err(e)?;
                r?;
                self.graphs.push((k, g));
            }
            self.graphs.iter().find(|g| g.0 == k).unwrap().1.launch(s).map_err(e)?;
        } else {
            self.enqueue(target, k, pos, 0, &mut tap)?;
        }
        let (a, r) = (&self.act, k);
        let mut w = vec![0u32; OUT_WORDS];
        s.copy_dtoh(&mut w, &a.outb).map_err(e)?;
        s.sync().map_err(e)?;
        self.last = Some(Lattice {
            ids: w[OUT_IDS..OUT_IDS + r].to_vec(),
            conf: w[OUT_CONF..OUT_CONF + r].iter().map(|&b| f32::from_bits(b)).collect(),
            cand: w[OUT_CAND..OUT_CAND + r * TK].to_vec(),
            scores: w[OUT_SCORES..OUT_SCORES + r * TK * TK].iter().map(|&b| f32::from_bits(b)).collect(),
        });
        Ok(self.last.as_ref().unwrap().ids.clone())
    }

    /// Enfileira o bloco do `propose` (embed .. saida em `act.outb`) para k rascunhos na posicao `pos`; `p0p` != 0: os
    /// kernels leem a posicao de la (o CUDA graph). Os tokens ja estao em `act.tok`.
    fn enqueue(&self, target: &Muse, k: usize, pos: usize, p0p: u64, tap: &mut Option<&mut dyn FnMut(usize, &MuseDraft) -> Res<()>>) -> Res<()> {
        let (s, a) = (&target.s, &self.act);
        let t = k + 1;
        let (mut tbl, mut tok, mut x) = (target.embd.ptr, a.tok.ptr, a.x.ptr);
        go(s, self.k.embed, (t as u32, 1), 256, 0, &mut [arg!(tbl), arg!(tok), arg!(x)])?;
        let (eps, th, p0, scale) = (self.eps, self.theta, pos as i32, 1.0 / (HD as f32).sqrt());
        let rows = (t as u32, 1);
        let mut eps_h = eps;
        for (il, l) in self.layers.iter().enumerate() {
            let (mut x, mut xn, mut w, mut eps_) = (a.x.ptr, a.xn.ptr, l.attn_norm.ptr, eps);
            go(s, self.k.norm, rows, 1024, 0, &mut [arg!(x), arg!(w), arg!(eps_), arg!(xn)])?;
            bf16_mm(s, &self.k, l.attn_proj.ptr, a.xn.ptr, a.dyn_a.ptr, PROJ, NE, t, a.tmp.ptr)?;
            let conv = |inp: u64, dynp: u64, base: u64, resid: u64, out: u64, side: i32| {
                let (mut inp, mut dynp, mut base, mut resid, mut out, mut side) = (inp, dynp, base, resid, out, side);
                go(s, self.k.conv, (t as u32, NE.div_ceil(256) as u32), 256, 0, &mut [arg!(inp), arg!(dynp), arg!(base), arg!(resid), arg!(out), arg!(side)])
            };
            conv(a.xn.ptr, a.dyn_a.ptr, l.attn_base.ptr, 0, a.xc.ptr, 0)?;
            self.qmm(s, &l.qkv, a.xc.ptr, NE, NE, t, 0, a.qkv.ptr)?;
            let (mut qkv, mut qn, mut kn, mut q, mut kc, mut vc) = (a.qkv.ptr, l.qn.ptr, l.kn.ptr, a.q.ptr, l.kc.ptr, l.vc.ptr);
            let (mut p0_, mut pp, mut th_) = (p0, p0p, th);
            go(s, self.k.qk, ((NH + 2 * NKV) as u32, t as u32), HD as u32, 0,
               &mut [arg!(qkv), arg!(qn), arg!(kn), arg!(eps_), arg!(p0_), arg!(pp), arg!(th_), arg!(q), arg!(kc), arg!(vc)])?;
            let (mut att, mut t_, mut sc) = (a.att.ptr, t as i32, scale);
            go(s, self.k.attn, (NKV as u32, t as u32), 256, 0, &mut [arg!(q), arg!(kc), arg!(vc), arg!(p0_), arg!(pp), arg!(t_), arg!(sc), arg!(att)])?;
            self.qmm(s, &l.o, a.att.ptr, NH * HD, NH * HD, t, 0, a.ao.ptr)?;
            conv(a.ao.ptr, a.dyn_a.ptr, l.attn_base.ptr, a.x.ptr, a.x2.ptr, 1)?;
            let (mut x2, mut xn2, mut wf) = (a.x2.ptr, a.xn2.ptr, l.ffn_norm.ptr);
            go(s, self.k.norm, rows, 1024, 0, &mut [arg!(x2), arg!(wf), arg!(eps_), arg!(xn2)])?;
            bf16_mm(s, &self.k, l.ffn_proj.ptr, a.xn2.ptr, a.dyn_f.ptr, PROJ, NE, t, a.tmp.ptr)?;
            conv(a.xn2.ptr, a.dyn_f.ptr, l.ffn_base.ptr, 0, a.xc2.ptr, 0)?;
            self.qmm(s, &l.gu, a.xc2.ptr, NE, NE, t, 0, a.gu.ptr)?;
            // down: swiglu na quantizacao (silu(gate) * up, as duas metades de cada coluna)
            self.qmm(s, &l.down, a.gu.ptr, 2 * NF, NF, t, NF, a.f.ptr)?;
            conv(a.f.ptr, a.dyn_f.ptr, l.ffn_base.ptr, a.x2.ptr, a.x.ptr, 1)?;
            if let Some(f) = tap.as_mut() { f(il, self)?; }
        }
        let r = k;
        let (mut x, mut w, mut hn) = (a.x.ptr, self.out_norm.ptr, a.hn.ptr);
        go(s, self.k.norm, rows, 1024, 0, &mut [arg!(x), arg!(w), arg!(eps_h), arg!(hn)])?;
        // logits das linhas 1..=k pelo output do alvo (Q4_K), sem escala nem softcap
        self.qmm(s, &target.output, a.hn.ptr + (NE * 4) as u64, NE, NE, r, 0, a.logits.ptr)?;
        let chunk = self.vocab.div_ceil(NCH);
        let (mut lg, mut v, mut pv, mut pi) = (a.logits.ptr, self.vocab as i32, a.pv.ptr, a.pi.ptr);
        go(s, self.k.topk1, (r as u32, NCH as u32), 256, (chunk * 4) as u32, &mut [arg!(lg), arg!(v), arg!(pv), arg!(pi)])?;
        let (mut cand, mut val) = (a.cand.ptr, a.val.ptr);
        go(s, self.k.topk2, (r as u32, 1), 256, 0, &mut [arg!(pv), arg!(pi), arg!(cand), arg!(val)])?;
        bf16_mm(s, &self.k, self.sel_hidden.ptr, a.hn.ptr + (NE * 4) as u64, a.gate.ptr, SELR, NE, r, a.tmp.ptr)?;
        let (mut gate, mut pred, mut succ, mut anc, mut sc_) = (a.gate.ptr, self.sel_pred.ptr, self.sel_succ.ptr, a.tok.ptr, a.scores.ptr);
        go(s, self.k.sel, (r as u32, 1), 256, 0, &mut [arg!(cand), arg!(val), arg!(gate), arg!(pred), arg!(succ), arg!(anc), arg!(sc_)])?;
        let (mut r_, mut idp, mut cf) = (r as i32, a.ids.ptr, a.conf.ptr);
        go(s, self.k.walk, (1, 1), 32, 0, &mut [arg!(cand), arg!(sc_), arg!(r_), arg!(idp), arg!(cf)])?;
        // um bloco so para a saida: ids | conf | cand | scores
        let base = a.outb.ptr;
        s.copy_dtod_raw(base + (OUT_IDS * 4) as u64, a.ids.ptr, r * 4).map_err(e)?;
        s.copy_dtod_raw(base + (OUT_CONF * 4) as u64, a.conf.ptr, r * 4).map_err(e)?;
        s.copy_dtod_raw(base + (OUT_CAND * 4) as u64, a.cand.ptr, r * TK * 4).map_err(e)?;
        s.copy_dtod_raw(base + (OUT_SCORES * 4) as u64, a.scores.ptr, r * TK * TK * 4).map_err(e)?;
        Ok(())
    }

    /// `propose_tap` sem tap.
    pub fn propose(&mut self, target: &Muse, anchor: u32, pos: usize, k: usize) -> Res<Vec<u32>> { self.propose_tap(target, anchor, pos, k, None) }

    /// Candidatos, scores e confianca do ultimo `propose` (para a politica de k).
    pub fn lattice(&self) -> Option<&Lattice> { self.last.as_ref() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, muse, npy};

    fn f16(b: u16) -> f32 {
        let (s, e5, m) = ((b >> 15) as i32, ((b >> 10) & 31) as i32, (b & 1023) as f32);
        let v = if e5 == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e5 - 15) };
        if s == 1 { -v } else { v }
    }

    /// K ou V de uma camada, celulas `cells`, como [n][8][128] f32.
    fn cache(s: &Stream, b: &DevBuf, cells: &[usize]) -> Vec<f32> {
        let mut raw = vec![0u16; NKV * CELLS * HD];
        s.copy_dtoh(&mut raw, b).unwrap();
        s.sync().unwrap();
        cells.iter().flat_map(|&c| (0..NKV).flat_map(move |h| (0..HD).map(move |d| (h, d, c)))).map(|(h, d, c)| f16(raw[(h * CELLS + c) * HD + d])).collect()
    }

    fn id_list(meta: &str, from: usize, key: &str) -> Vec<u32> { num_list(meta, from, key) }

    fn num_list<T: std::str::FromStr>(meta: &str, from: usize, key: &str) -> Vec<T> where T::Err: std::fmt::Debug {
        let r = &meta[from..];
        let i = r.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("{key} ausente"));
        let r = &r[i..];
        let (a, b) = (r.find('[').unwrap(), r.find(']').unwrap());
        r[a + 1..b].split(',').map(|v| v.trim().parse().unwrap()).collect()
    }

    /// Rodada 0 do `golden/muse-df` (llama.cpp, `--spec-type draft-dflash2`): injeta as features, confere o K/V injetado, roda o bloco
    /// de 15 comparando camada a camada, o lattice e os ids do rascunho; mede o `propose`.
    #[test]
    fn matches_golden_round0() {
        let (Some(path), Some(dpath)) = (muse::test_model(), test_draft()) else { return };
        let Some(dir) = crate::golden_dir("muse-df") else { eprintln!("SKIP: sem golden muse-df"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let r0 = meta.find("\"round\": 0").unwrap();
        let (draft, anchor) = (id_list(&meta, r0, "draft"), id_list(&meta, r0, "pred_idx").len());
        let _ = anchor;
        let id_last: u32 = { let i = meta[r0..].find("\"id_last\":").unwrap() + r0 + 10; meta[i..].trim_start().split(',').next().unwrap().trim().parse().unwrap() };
        let dev = Device::new().unwrap();
        let tg = Gguf::open(&path).unwrap();
        let target = Muse::load(&tg, &dev, 4096).unwrap();
        let dg = Gguf::open(&dpath).unwrap();
        let mut d = MuseDraft::load(&dg, &dev, &target).unwrap();
        let s = &target.s;
        let feats = npy::read(&format!("{dir}/round_0/feats.npy")).unwrap();
        let n = feats.shape[0];
        let fb = upload(s, &feats.data).unwrap();
        d.inject(&target, fb.ptr, n, 0).unwrap();
        for il in 0..NL {
            for (nm, b) in [("Kcur_injected", &d.layers[il].kc), ("Vcur_injected", &d.layers[il].vc)] {
                let want = npy::read(&format!("{dir}/round_0/inject/{nm}-{il}.npy")).unwrap().data;
                let got = cache(s, b, &(0..n).collect::<Vec<_>>());
                let (mx, cos) = compare(&got, &want);
                eprintln!("inject L{il} {nm:14} max-abs {mx:.3e} cos {cos:.6}");
                assert!(cos > 0.999, "{nm}-{il}: cos {cos}");
            }
        }
        let mut worst = 1.0f64;
        let t = draft.len() + 1;
        let mut tap = |il: usize, m: &MuseDraft| -> Res<()> {
            let a = &m.act;
            let chk: [(&str, &DevBuf, usize); 8] = [("noise_norm", &a.xn, NE), ("attn_conv_in", &a.xc, NE), ("Qcur", &a.q, NH * HD), ("kqv_out", &a.att, NH * HD),
                ("ffn_inp", &a.x2, NE), ("ffn_conv_in", &a.xc2, NE), ("ffn_out", &a.f, NE), ("l_out", &a.x, NE)];
            for (name, b, w) in chk {
                let want = npy::read(&format!("{dir}/round_0/block/{name}-{il}.npy")).unwrap().data;
                let got = download(&target.s, b, t * w).map_err(|x| x.to_string())?;
                let (mx, cos) = compare(&got, &want);
                worst = worst.min(cos);
                eprintln!("block L{il} {name:13} max-abs {mx:.3e} cos {cos:.6}");
            }
            let want = npy::read(&format!("{dir}/round_0/block/Kcur-{il}.npy")).unwrap().data;
            let got = cache(&target.s, &m.layers[il].kc, &(0..t).map(|j| WIN + j).collect::<Vec<_>>());
            let (_, cos) = compare(&got, &want);
            worst = worst.min(cos);
            eprintln!("block L{il} Kcur          cos {cos:.6}");
            Ok(())
        };
        let ids = d.propose_tap(&target, id_last, n, draft.len(), Some(&mut tap)).unwrap();
        eprintln!("pior cos das camadas {worst:.6}");
        let lat = d.lattice().unwrap();
        let want = npy::read(&format!("{dir}/round_0/block/dflash2_lattice.npy")).unwrap();
        let w = want.shape[1];
        let (mut worst_s, mut cand_ok) = (1.0f64, 0);
        for j in 0..draft.len() {
            let row = &want.data[(j + 1) * w..(j + 2) * w];
            let mut gc: Vec<u32> = row[..TK].iter().map(|&v| v as u32).collect();
            let mut oc = lat.cand[j * TK..(j + 1) * TK].to_vec();
            // o llama.cpp devolve os candidatos sem ordem: compara os conjuntos, e os scores pelo id do candidato
            let same = { let (mut a, mut b) = (gc.clone(), oc.clone()); a.sort(); b.sort(); a == b };
            cand_ok += same as usize;
            if !same { eprintln!("lattice linha {j}: cand ours {oc:?} ref {gc:?}"); }
            let prev_same = j == 0 || { let (mut a, mut b) = (row_cands(&want, j), lat.cand[(j - 1) * TK..j * TK].to_vec()); a.sort(); b.sort(); a == b };
            if same && prev_same {
                let pos: Vec<usize> = oc.iter().map(|c| gc.iter().position(|g| g == c).unwrap()).collect();
                let pp: Vec<usize> = if j == 0 { (0..TK).collect() } else {
                    let prev: Vec<u32> = row_cands(&want, j);
                    lat.cand[(j - 1) * TK..j * TK].iter().map(|c| prev.iter().position(|g| g == c).unwrap()).collect() };
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for p in 0..TK { for k in 0..TK {
                    a.push(lat.scores[j * 256 + p * TK + k]);
                    b.push(row[TK + (if j == 0 { 0 } else { pp[p] }) * TK + pos[k]]);
                } }
                let (_, cos) = compare(&a, &b);
                worst_s = worst_s.min(cos);
            }
            gc.clear(); oc.clear();
        }
        eprintln!("lattice: candidatos iguais em {cand_ok}/{}, pior cos dos scores {worst_s:.6}", draft.len());
        eprintln!("ids {ids:?}\nref {draft:?}");
        let same = ids.iter().zip(&draft).filter(|(a, b)| a == b).count();
        eprintln!("ids iguais ao golden: {same}/{}", draft.len());
        // diferente so em empate: p do escolhido pelo llama.cpp < 0,6 (dois candidatos quase iguais na linha)
        let p: Vec<f32> = num_list(&meta, r0, "p");
        let tie_only = ids.iter().zip(&draft).zip(&p).all(|((a, b), &p)| a == b || p < 0.6);
        // o CUDA graph (propose sem tap) da o mesmo lattice do caminho direto
        let (e_ids, e_cand, e_scores) = (lat.ids.clone(), lat.cand.clone(), lat.scores.clone());
        let g_ids = d.propose(&target, id_last, n, draft.len()).unwrap();
        let g = d.lattice().unwrap();
        let dmax = g.scores.iter().zip(&e_scores).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("graph contra direto: ids iguais {}, cand iguais {}, scores max-abs {dmax:.3e}", g_ids == e_ids, g.cand == e_cand);
        assert!(g_ids == e_ids && g.cand == e_cand && dmax < 1e-3, "graph do propose diferente do caminho direto");
        // custo
        let reps = 50;
        let mut nop = |_: usize, _: &MuseDraft| -> Res<()> { Ok(()) };
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..reps { d.propose(&target, id_last, n, draft.len()).unwrap(); }
            let tg = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..reps { d.propose_tap(&target, id_last, n, draft.len(), Some(&mut nop)).unwrap(); }
            eprintln!("propose(15): {tg:.3} ms no graph, {:.3} ms direto", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
        }
        assert!(worst > 0.99 && worst_s > 0.99 && tie_only, "pior camada {worst}, scores {worst_s}, ids {same}/{}", draft.len());
    }

    /// Candidatos da linha j do lattice do golden (posicao j do bloco).
    fn row_cands(want: &npy::Array, j: usize) -> Vec<u32> {
        let w = want.shape[1];
        want.data[j * w..j * w + TK].iter().map(|&v| v as u32).collect()
    }
}
