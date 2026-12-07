//! Drafter de bloco DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2) nativo no King: um componente isolado que o laco de
//! decodificacao especulativa chama. Arquitetura, citacoes e medidas em docs/dflash2-aceitacao.md ("Implementacao no
//! King"); referencia numerica em tools/dflash/dflash_ref.py; kernels em crates/king-cuda/kernels/dflash.cu.
//!
//! Contrato com o alvo:
//! - Anel do gancho, escrito pelo alvo: bf16 [2048 slots][5][2048], slot = posicao % 2048, a saida do HC_MIX de atencao
//!   das camadas 20, 24, 28, 32 e 36 ([`HOOK_LAYERS`]), em toda coluna verificada e, no prefill, nas ultimas
//!   min(2048, n) posicoes. O drafter so le as posicoes que `observe` diz aceitas.
//! - [`TargetSide`]: a linha do `token_embd` da ancora e a cabeca (top-16 + logits crus de ate 8 linhas).
//!
//! Uso: `observe(first_pos, n)` depois de cada verificacao (posicoes aceitas), `propose(anchor, pos, k)` para o proximo
//! rascunho, `truncate(n_pos)` no rollback do contexto. Tudo no stream do chamador; a unica sincronizacao e a leitura
//! dos k ids no fim do `propose`.
pub mod target;
pub mod weights;

pub use target::{LocalTarget, TargetSide};

use king_cuda::{arg, cubin, DevBuf, Event, Function, Graph, Launch, Module, PinnedBuf, Stream};
use std::ffi::c_void;
use weights::{quant_i8, repack_bf, Res, St};

pub const DM: usize = 2048;
const HD: usize = 128;
const FFN: usize = 6144;
const QKV: usize = 2560;
const NCO: usize = 512;
const RANK: usize = 256;
pub const TOPK: usize = 16;
/// Splits da atencao: 64 de 32 posicoes de contexto + 1 do bloco (NSPLIT + 1 no dflash.cu).
const NSPLIT: usize = 65;
const PSTR: usize = 132;
/// Linhas maximas do bloco (k + 1) e de uma ingestao.
pub const MAX_N: usize = 8;
/// k maximo (a cabeca temporaria vai ate 7 linhas; o bloco treinado tem 8 = ancora + 7).
pub const MAX_K: usize = 7;
/// Token MASK do drafter (config.json do DFlash2: mask_token_id).
pub const MASK_TOKEN: u32 = 248077;
/// Camadas do alvo cujo HC_MIX de atencao vai para o gancho (target_layer_ids 19, 23, 27, 31, 35 + 1).
pub const HOOK_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Slots do anel do gancho e do KV do drafter (= janela de atencao do drafter).
pub const RING: usize = 2048;
/// Elementos bf16 por slot do gancho (5 camadas x 2048).
pub const HOOK_ROW: usize = 5 * DM;
/// Bytes do anel do gancho.
pub const HOOK_BYTES: usize = RING * HOOK_ROW * 2;
const NSLOT: usize = 64;

pub(crate) fn ck(e: king_cuda::Error) -> String { e.to_string() }

/// (p1, margem) de um slot pelos 16 maiores logits crus em ordem decrescente (`Dflash::last_head`): p1 = 1 / sum_i
/// exp(u_i - u_0), o softmax sobre os 16 (com a lista curta, os 16 maiores dela), e a margem u_0 - u_1. E o que a politica
/// usa para escolher k por passo (`spec.rs`).
pub fn conf_of(u: &[f32; TOPK]) -> (f32, f32) {
    let s: f32 = u.iter().map(|&x| (x - u[0]).exp()).sum();
    (1.0 / s, u[0] - u[1])
}

/// Configuracao: caminho dos pesos, int8 ou bf16, seletor ligado.
#[derive(Clone, Debug)]
pub struct Config {
    /// `model.safetensors` do DFlash2 (ou o diretorio dele).
    pub path: String,
    /// Pesos int8 (padrao) ou bf16 (A/B).
    pub int8: bool,
    /// Seletor (reticulado com os codebooks, +242 MiB); sem ele, top-1 da cabeca por slot.
    pub selector: bool,
}

impl Config {
    /// `KING_DFLASH2=caminho` (sem ela: None), `KING_DFLASH2_W=int8|bf16`, `KING_DFLASH2_SEL=1|0`.
    pub fn from_env() -> Option<Config> {
        let path = std::env::var("KING_DFLASH2").ok().filter(|p| !p.is_empty())?;
        let int8 = std::env::var("KING_DFLASH2_W").map(|v| v != "bf16").unwrap_or(true);
        let selector = std::env::var("KING_DFLASH2_SEL").map(|v| v != "0").unwrap_or(true);
        Some(Config { path, int8, selector })
    }
    fn file(&self) -> String {
        if std::path::Path::new(&self.path).is_dir() { format!("{}/model.safetensors", self.path) } else { self.path.clone() }
    }
}

/// O anel do gancho (o alvo escreve; quem cria pode ser o alvo ou o teste). bf16 [RING][5][2048].
pub struct HookRing { pub buf: DevBuf }
impl HookRing {
    pub fn new() -> Res<Self> { Ok(Self { buf: DevBuf::new(HOOK_BYTES).map_err(ck)? }) }
    pub fn ptr(&self) -> u64 { self.buf.ptr }
    /// Escreve as linhas de posicoes consecutivas a partir de `pos` (`rows` bf16 [n][5 * 2048]), com a volta do anel.
    pub fn write(&self, s: &Stream, pos: usize, rows: &[u16]) -> Res<()> {
        assert!(rows.len() % HOOK_ROW == 0);
        for (i, r) in rows.chunks(HOOK_ROW).enumerate() {
            let slot = (pos + i) % RING;
            s.copy_htod_raw(self.buf.ptr + (slot * HOOK_ROW * 2) as u64, r).map_err(ck)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Argumentos dos kernels (mesmo layout das structs do dflash.cu)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DParams { p: i32, anchor: i32, nb: i32, use_sel: i32, temp: f32, seed: u32, pos0: i32, m: i32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemvArgs { w: u64, sc: u64, x: u64, nw: u64, co: u64, base: u64, base1: u64, y: u64, dp: u64, rows: i32, k: i32, ldx: i32, ldy: i32 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnArgs { qkv: u64, qn: u64, kn: u64, kr: u64, vr: u64, tag: u64, cs: u64, part: u64, dp: u64 }

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SelArgs { hp: u64, cand: u64, u: u64, pred: u64, succ: u64, s: u64, ids: u64, q: u64, cidx: u64, counter: u64, dp: u64 }

#[derive(Clone, Copy)]
enum Kind { Rms = 0, Conv = 1, Oc = 2, Gu = 3, Hook = 4, X = 5 }
const KINDS: [&str; 6] = ["rms", "conv", "oc", "gu", "hook", "x"];
/// Fatias de K por bloco de cada GEMV (o KS do GEMVT no dflash.cu); o bloco faz (8 / KS) * 4 linhas.
const GEMV_KS: [usize; 6] = [2, 2, 2, 1, 2, 2];

/// Matriz de pesos na GPU: re-arrumada, int8 (com escalas) ou bf16.
struct Mat { w: DevBuf, sc: Option<DevBuf>, rows: usize, k: usize }
impl Mat {
    fn new(s: &Stream, w: &[u16], rows: usize, k: usize, int8: bool) -> Res<Mat> {
        if int8 {
            let (q, sc) = quant_i8(w, rows, k);
            let (wb, sb) = (DevBuf::new(q.len()).map_err(ck)?, DevBuf::new(sc.len() * 4).map_err(ck)?);
            s.copy_htod(&wb, &q).map_err(ck)?;
            s.copy_htod(&sb, &sc).map_err(ck)?;
            s.sync().map_err(ck)?;
            Ok(Mat { w: wb, sc: Some(sb), rows, k })
        } else {
            let r = repack_bf(w, rows, k);
            let wb = DevBuf::new(r.len() * 2).map_err(ck)?;
            s.copy_htod(&wb, &r).map_err(ck)?;
            s.sync().map_err(ck)?;
            Ok(Mat { w: wb, sc: None, rows, k })
        }
    }
    fn bytes(&self) -> usize { self.w.bytes + self.sc.as_ref().map_or(0, |b| b.bytes) }
}

/// Vetores f32 de uma camada, num buffer: in_ln, post_ln, base da conv de atencao [2][2][2048], da MLP, q_norm.
const V_IN: usize = 0;
const V_POST: usize = 2048;
const V_AB: usize = 4096;
const V_MB: usize = 12288;
const V_QN: usize = 20480;
const V_LEN: usize = 20608;

struct Layer { kp_a: Mat, qkv: Mat, o: Mat, kp_m: Mat, gu: Mat, down: Mat, v: DevBuf }

/// Tempos acumulados por etapa (com `set_profile(true)`), em ms.
#[derive(Clone, Debug, Default)]
pub struct Prof {
    pub calls: u64,
    /// embedding da ancora + prep
    pub prep: f64,
    /// as 5 camadas
    pub body: f64,
    /// norma final + cabeca do alvo (top-16)
    pub head: f64,
    /// hidden_projection + seletor
    pub select: f64,
    /// propose inteiro (sem a leitura dos ids)
    pub total: f64,
    pub obs_calls: u64,
    /// ingestao (fc + hidden_norm + K/V), por chamada de observe
    pub observe: f64,
}

/// O drafter carregado.
pub struct Dflash {
    pub int8: bool,
    sel_loaded: bool,
    pub use_sel: bool,
    _m: Module,
    gemv: Vec<[Function; MAX_N]>,
    attn: [Function; MAX_N],
    f_prep: Function, f_kv: Function, f_comb: Function, f_norm: Function, f_sel: Function, f_trunc: Function,
    layers: Vec<Layer>,
    fc: Mat, kv: Mat, sel_h: Option<Mat>,
    hn: DevBuf, norm: DevBuf, knall: DevBuf,
    pred: Option<DevBuf>, succ: Option<DevBuf>,
    hook: u64,
    // anel de KV do drafter: K e V f16 [5][RING][2][128], tags i32 [RING]
    kr: DevBuf, vr: DevBuf, tag: DevBuf,
    // scratch
    h: DevBuf, co_a: DevBuf, co_m: DevBuf, qkv: DevBuf, part: DevBuf, o: DevBuf, mb: DevBuf, hs: DevBuf, hp: DevBuf,
    sm: DevBuf, counter: DevBuf, cs: DevBuf, ctx: DevBuf, kvraw: DevBuf, emb_a: DevBuf, emb_m: DevBuf, out: DevBuf,
    dp_dev: DevBuf, dp_host: PinnedBuf, slot: usize, pending: usize,
    // parametros do propose num endereco fixo (o grafo das camadas le daqui) e o grafo por nb
    dp_fix: DevBuf, graphs: Vec<Option<Graph>>, pub use_graph: bool,
    rb: PinnedBuf,
    seed: u32,
    last_k: usize, last_temp: f32,
    ev: [Event; 6], ev_o: [Event; 2], obs_open: bool,
    profile: bool, pub prof: Prof,
    cost: f32, obs_cost: f32,
    vram: [usize; 4],
    trace: Option<DevBuf>,
}

// palavras de `out` (i32/f32): ids [8], cidx [8], cand [8][16], q [8][16], U [8][16]
const O_IDS: usize = 0;
const O_CIDX: usize = 8;
const O_CAND: usize = 16;
const O_Q: usize = 144;
const O_U: usize = 272;
const O_LEN: usize = 400;

impl Dflash {
    /// Carrega os pesos (quantiza na carga se int8), aloca o anel de KV e o scratch, e calcula o embedding do MASK.
    /// `hook`: ponteiro de dispositivo do anel do gancho ([`HOOK_BYTES`]), escrito pelo alvo.
    pub fn load(cfg: &Config, s: &Stream, t: &mut dyn TargetSide, hook: u64) -> Res<Dflash> {
        let mut st = St::open(&cfg.file())?;
        let int8 = cfg.int8;
        let _arena = king_cuda::Arena::open();
        let m = Module::load(cubin::DFLASH).map_err(ck)?;
        let mut gemv: Vec<[Function; MAX_N]> = Vec::new();
        for ty in ["i8", "bf"] {
            for kd in KINDS {
                let mut fs = Vec::new();
                for n in 1..=MAX_N {
                    let f = m.function(&format!("dfl_gemv_{ty}_{kd}_n{n}")).map_err(ck)?;
                    f.set_max_dynamic_smem((n * DM * 4) as u32).map_err(ck)?;
                    fs.push(f);
                }
                gemv.push(fs.try_into().map_err(|_| "gemv")?);
            }
        }
        let mut attn = Vec::new();
        for n in 1..=MAX_N { attn.push(m.function(&format!("dfl_attn_n{n}")).map_err(ck)?); }
        let fnc = |n: &str| m.function(n).map_err(ck);
        let (f_prep, f_kv, f_comb, f_norm, f_sel, f_trunc) =
            (fnc("dfl_prep")?, fnc("dfl_kv_store")?, fnc("dfl_attn_comb")?, fnc("dfl_out_norm")?, fnc("dfl_select")?, fnc("dfl_trunc")?);

        let mut wbytes = 0usize;
        let mut layers = Vec::new();
        let mut kvw: Vec<u16> = Vec::with_capacity(5 * 512 * DM);
        let mut knall = Vec::with_capacity(5 * HD);
        for l in 0..5 {
            let p = format!("layers.{l}.");
            let mut b = |n: &str, sh: &[usize]| st.bf16(&format!("{p}{n}"), sh);
            let ap = b("attention_conv.kernel_projection.weight", &[NCO, DM])?;
            let mp = b("mlp_conv.kernel_projection.weight", &[NCO, DM])?;
            let q = b("self_attn.q_proj.weight", &[DM, DM])?;
            let k = b("self_attn.k_proj.weight", &[256, DM])?;
            let v = b("self_attn.v_proj.weight", &[256, DM])?;
            let o = b("self_attn.o_proj.weight", &[DM, DM])?;
            let gate = b("mlp.gate_proj.weight", &[FFN, DM])?;
            let up = b("mlp.up_proj.weight", &[FFN, DM])?;
            let down = b("mlp.down_proj.weight", &[DM, FFN])?;
            kvw.extend_from_slice(&k);
            kvw.extend_from_slice(&v);
            let qkv: Vec<u16> = [q, k, v].concat();
            let mut gu = vec![0u16; 2 * FFN * DM];
            for r in 0..FFN {
                gu[2 * r * DM..(2 * r + 1) * DM].copy_from_slice(&gate[r * DM..(r + 1) * DM]);
                gu[(2 * r + 1) * DM..(2 * r + 2) * DM].copy_from_slice(&up[r * DM..(r + 1) * DM]);
            }
            let mut f = |n: &str, sh: &[usize]| st.f32(&format!("{p}{n}"), sh);
            let mut vec = vec![0f32; V_LEN];
            vec[V_IN..V_IN + DM].copy_from_slice(&f("input_layernorm.weight", &[DM])?);
            vec[V_POST..V_POST + DM].copy_from_slice(&f("post_attention_layernorm.weight", &[DM])?);
            vec[V_AB..V_AB + 4 * DM].copy_from_slice(&f("attention_conv.base_kernel", &[2, 2, DM])?);
            vec[V_MB..V_MB + 4 * DM].copy_from_slice(&f("mlp_conv.base_kernel", &[2, 2, DM])?);
            vec[V_QN..V_QN + HD].copy_from_slice(&f("self_attn.q_norm.weight", &[HD])?);
            knall.extend_from_slice(&f("self_attn.k_norm.weight", &[HD])?);
            let vb = DevBuf::new(V_LEN * 4).map_err(ck)?;
            s.copy_htod(&vb, &vec).map_err(ck)?;
            let ly = Layer {
                kp_a: Mat::new(s, &ap, NCO, DM, int8)?,
                qkv: Mat::new(s, &qkv, QKV, DM, int8)?,
                o: Mat::new(s, &o, DM, DM, int8)?,
                kp_m: Mat::new(s, &mp, NCO, DM, int8)?,
                gu: Mat::new(s, &gu, 2 * FFN, DM, int8)?,
                down: Mat::new(s, &down, DM, FFN, int8)?,
                v: vb,
            };
            wbytes += ly.kp_a.bytes() + ly.qkv.bytes() + ly.o.bytes() + ly.kp_m.bytes() + ly.gu.bytes() + ly.down.bytes() + ly.v.bytes;
            layers.push(ly);
        }
        let fc = Mat::new(s, &st.bf16("fc.weight", &[DM, 5 * DM])?, DM, 5 * DM, int8)?;
        let kv = Mat::new(s, &kvw, 5 * 512, DM, int8)?;
        drop(kvw);
        let up32 = |v: &[f32]| -> Res<DevBuf> { let b = DevBuf::new(v.len() * 4).map_err(ck)?; s.copy_htod(&b, v).map_err(ck)?; Ok(b) };
        let hn = up32(&st.f32("hidden_norm.weight", &[DM])?)?;
        let norm = up32(&st.f32("norm.weight", &[DM])?)?;
        let knb = up32(&knall)?;
        wbytes += fc.bytes() + kv.bytes() + hn.bytes + norm.bytes + knb.bytes;
        let (sel_h, pred, succ, cbytes) = if cfg.selector {
            let sh = Mat::new(s, &st.bf16("candidate_selector.hidden_projection.weight", &[RANK, DM])?, RANK, DM, int8)?;
            wbytes += sh.bytes();
            let vshape = st.shape("candidate_selector.predecessor_codebook").ok_or("falta predecessor_codebook")?.to_vec();
            let up16 = |v: Vec<u16>| -> Res<DevBuf> { let b = DevBuf::new(v.len() * 2).map_err(ck)?; s.copy_htod(&b, &v).map_err(ck)?; s.sync().map_err(ck)?; Ok(b) };
            let p = up16(st.bf16("candidate_selector.predecessor_codebook", &vshape)?)?;
            let q = up16(st.bf16("candidate_selector.successor_codebook", &vshape)?)?;
            let cb = p.bytes + q.bytes;
            (Some(sh), Some(p), Some(q), cb)
        } else {
            (None, None, None, 0)
        };
        let ringb = 5 * RING * 256 * 2;
        let (kr, vr, tag) = (DevBuf::new(ringb).map_err(ck)?, DevBuf::new(ringb).map_err(ck)?, DevBuf::new(RING * 4).map_err(ck)?);
        s.memset(&tag, 0xff).map_err(ck)?;
        s.memset(&kr, 0).map_err(ck)?;
        s.memset(&vr, 0).map_err(ck)?;
        let f = |n: usize| DevBuf::new(n * 4).map_err(ck);
        let counter = f(1)?;
        s.memset(&counter, 0).map_err(ck)?;
        let mut d = Dflash {
            int8,
            sel_loaded: cfg.selector,
            use_sel: cfg.selector,
            gemv,
            attn: attn.try_into().map_err(|_| "attn")?,
            f_prep, f_kv, f_comb, f_norm, f_sel, f_trunc,
            layers, fc, kv, sel_h, hn, norm, knall: knb, pred, succ,
            hook,
            kr, vr, tag,
            h: f(MAX_N * DM)?, co_a: f(MAX_N * NCO)?, co_m: f(MAX_N * NCO)?, qkv: f(MAX_N * QKV)?,
            part: f(2 * NSPLIT * 64 * PSTR)?, o: f(MAX_N * DM)?, mb: f(MAX_N * FFN)?, hs: f(MAX_N * DM)?, hp: f(MAX_N * RANK)?,
            sm: f(MAX_N * 256)?, counter, cs: f(MAX_N * 128)?, ctx: f(MAX_N * DM)?, kvraw: f(MAX_N * QKV)?,
            emb_a: f(DM)?, emb_m: f(DM)?, out: f(O_LEN)?,
            dp_dev: DevBuf::new(NSLOT * 32).map_err(ck)?, dp_host: PinnedBuf::new(NSLOT * 32).map_err(ck)?, slot: 0, pending: 0,
            dp_fix: DevBuf::new(32).map_err(ck)?, graphs: (0..MAX_N).map(|_| None).collect(), use_graph: true,
            rb: PinnedBuf::new(O_LEN * 4).map_err(ck)?,
            seed: 0x5eed,
            last_k: 0, last_temp: 0.0,
            ev: [Event::new().map_err(ck)?, Event::new().map_err(ck)?, Event::new().map_err(ck)?, Event::new().map_err(ck)?, Event::new().map_err(ck)?, Event::new().map_err(ck)?],
            ev_o: [Event::new().map_err(ck)?, Event::new().map_err(ck)?], obs_open: false,
            profile: false, prof: Prof::default(),
            cost: 0.0, obs_cost: 0.0,
            vram: [0; 4],
            trace: None,
            _m: m,
        };
        let scratch = [&d.h, &d.co_a, &d.co_m, &d.qkv, &d.part, &d.o, &d.mb, &d.hs, &d.hp, &d.sm, &d.counter, &d.cs, &d.ctx, &d.kvraw, &d.emb_a, &d.emb_m, &d.out, &d.dp_dev, &d.dp_fix]
            .iter().map(|b| b.bytes).sum::<usize>();
        d.vram = [wbytes, cbytes, d.kr.bytes + d.vr.bytes + d.tag.bytes, scratch];
        t.embed_row(s, MASK_TOKEN, d.emb_m.ptr)?;
        s.sync().map_err(ck)?;
        Ok(d)
    }

    /// Bytes na GPU: [pesos, codebooks do seletor, anel de KV, scratch] (o anel do gancho e do alvo, fora daqui).
    pub fn vram(&self) -> [usize; 4] { self.vram }
    /// O drafter le o anel do gancho (o alvo tem que escrever o HC_MIX das camadas de [`HOOK_LAYERS`]).
    pub fn needs_hook(&self) -> bool { true }
    /// Liga/desliga o seletor (so liga se os codebooks foram carregados).
    pub fn set_selector(&mut self, on: bool) { self.use_sel = on && self.sel_loaded; }
    /// Liga a medicao por etapa (eventos entre as etapas; `prof` acumula).
    pub fn set_profile(&mut self, on: bool) { self.profile = on; }
    /// Custo do ultimo passo do drafter em ms: o ultimo `propose` + o ultimo `observe` (eventos de GPU).
    pub fn cost_ms(&self) -> f32 { self.cost + self.obs_cost }
    /// So o ultimo `propose`, em ms.
    pub fn propose_ms(&self) -> f32 { self.cost }

    /// Um slot do anel de parametros (fixado no host -> dispositivo). Sincroniza se o anel ia dar a volta sem que o
    /// stream tenha passado pelas copias anteriores.
    fn params(&mut self, s: &Stream, p: DParams) -> Res<u64> { self.params_to(s, p, None) }

    /// Como [`Dflash::params`], mas copia para `dst` (o slot fixo do propose) em vez do slot do anel no dispositivo; o
    /// slot do anel no host continua sendo o que protege a copia assincrona.
    fn params_to(&mut self, s: &Stream, p: DParams, dst: Option<u64>) -> Res<u64> {
        if self.pending + 1 >= NSLOT { s.sync().map_err(ck)?; self.pending = 0; }
        let i = self.slot;
        self.slot = (self.slot + 1) % NSLOT;
        self.pending += 1;
        unsafe { *(self.dp_host.as_ptr().add(i * 32) as *mut DParams) = p; }
        let src = unsafe { std::slice::from_raw_parts(self.dp_host.as_ptr().add(i * 32), 32) };
        let dst = dst.unwrap_or(self.dp_dev.ptr + (i * 32) as u64);
        s.copy_htod_raw(dst, src).map_err(ck)?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, s: &Stream, kind: Kind, m: &Mat, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, nw: u64, co: u64, base: u64, base1: u64, dp: u64) -> Res<()> {
        assert!((1..=MAX_N).contains(&n));
        let ks = GEMV_KS[kind as usize];
        let rpb = (8 / ks) * 4;
        debug_assert!(m.rows % rpb == 0);
        let mut a = GemvArgs {
            w: m.w.ptr, sc: m.sc.as_ref().map_or(0, |b| b.ptr), x, nw, co, base, base1, y, dp,
            rows: m.rows as i32, k: m.k as i32, ldx: ldx as i32, ldy: ldy as i32,
        };
        let f = self.gemv[if self.int8 { 0 } else { 6 } + kind as usize][n - 1];
        unsafe {
            s.launch(f, Launch { grid: ((m.rows / rpb) as u32, 1, 1), block: (256, 1, 1), smem: (n * DM * 4) as u32 }, &mut [arg!(a)]).map_err(ck)
        }
    }

    fn launch(&self, s: &Stream, f: Function, grid: (u32, u32), block: u32, args: &mut [*mut c_void]) -> Res<()> {
        unsafe { s.launch(f, Launch { grid: (grid.0, grid.1, 1), block: (block, 1, 1), smem: 0 }, args).map_err(ck) }
    }

    /// Ingestao das posicoes aceitas `first_pos .. first_pos + n` (o alvo ja escreveu o gancho delas): fc ->
    /// hidden_norm -> K (k_norm + RoPE) e V das 5 camadas no anel de KV. `n` qualquer (vai de 8 em 8).
    pub fn observe(&mut self, s: &Stream, first_pos: usize, n: usize) -> Res<()> {
        if n == 0 { return Ok(()); }
        let timed = !self.obs_open;
        if timed { s.record(&self.ev_o[0]).map_err(ck)?; }
        let mut p0 = first_pos;
        while p0 < first_pos + n {
            let m = (first_pos + n - p0).min(MAX_N);
            let dp = self.params(s, DParams { pos0: p0 as i32, m: m as i32, ..Default::default() })?;
            self.gemv(s, Kind::Hook, &self.fc, m, self.hook, 0, self.ctx.ptr, DM, 0, 0, 0, 0, dp)?;
            self.gemv(s, Kind::Rms, &self.kv, m, self.ctx.ptr, DM, self.kvraw.ptr, QKV, self.hn.ptr, 0, 0, 0, dp)?;
            let (mut kv, mut kn, mut kr, mut vr, mut tg, mut d) = (self.kvraw.ptr, self.knall.ptr, self.kr.ptr, self.vr.ptr, self.tag.ptr, dp);
            self.launch(s, self.f_kv, (m as u32, 5), 256, &mut [arg!(kv), arg!(kn), arg!(kr), arg!(vr), arg!(tg), arg!(d)])?;
            p0 += m;
        }
        if timed { s.record(&self.ev_o[1]).map_err(ck)?; self.obs_open = true; }
        Ok(())
    }

    /// Rollback: o contexto do drafter passa a ter so as posicoes < `n_pos`.
    pub fn truncate(&mut self, s: &Stream, n_pos: usize) -> Res<()> {
        let (mut t, mut n) = (self.tag.ptr, n_pos as i32);
        self.launch(s, self.f_trunc, ((RING / 256) as u32, 1), 256, &mut [arg!(t), arg!(n)])
    }

    /// Rascunho de `k` tokens depois da ancora `anchor` na posicao `pos` (o contexto ate `pos - 1` ja ingerido):
    /// os ids propostos para as posicoes pos + 1 .. pos + k. `temp` 0 = caminho greedy do seletor; > 0 = caminho
    /// amostrado de softmax(S / temp) (as distribuicoes q ficam em [`Dflash::last_dist`]).
    pub fn propose(&mut self, s: &Stream, t: &mut dyn TargetSide, anchor: u32, pos: usize, k: usize, temp: f32) -> Res<Vec<u32>> {
        assert!((1..=MAX_K).contains(&k), "k em 1..={MAX_K}");
        let nb = k + 1;
        self.seed = self.seed.wrapping_mul(0x9E3779B9).wrapping_add(0x7F4A7C15);
        let fix = self.dp_fix.ptr;
        let dp = self.params_to(s, DParams { p: pos as i32, anchor: anchor as i32, nb: nb as i32, use_sel: self.use_sel as i32, temp, seed: self.seed, ..Default::default() }, Some(fix))?;
        let prof = self.profile;
        s.record(&self.ev[0]).map_err(ck)?;
        t.embed_row(s, anchor, self.emb_a.ptr)?;
        {
            let (mut ea, mut em, mut h, mut cs, mut d) = (self.emb_a.ptr, self.emb_m.ptr, self.h.ptr, self.cs.ptr, dp);
            self.launch(s, self.f_prep, (nb as u32, 1), 256, &mut [arg!(ea), arg!(em), arg!(h), arg!(cs), arg!(d)])?;
        }
        if prof { s.record(&self.ev[1]).map_err(ck)?; }
        // as 5 camadas: 35 lancamentos; num grafo por nb (capturado na primeira vez) somem os ~2,5 us de intervalo entre
        // eles. Com o trace ligado (copias de h no meio), direto no stream.
        if self.trace.is_some() || !self.use_graph {
            self.body(s, nb, dp)?;
        } else {
            if self.graphs[nb - 1].is_none() {
                s.begin_capture().map_err(ck)?;
                let r = self.body(s, nb, dp);
                let g = s.end_capture().map_err(ck);
                r?;
                self.graphs[nb - 1] = Some(g?);
            }
            self.graphs[nb - 1].as_ref().unwrap().launch(s).map_err(ck)?;
        }
        if prof { s.record(&self.ev[2]).map_err(ck)?; }
        {
            let (mut h, mut w, mut hs) = (self.h.ptr, self.norm.ptr, self.hs.ptr);
            self.launch(s, self.f_norm, (k as u32, 1), 256, &mut [arg!(h), arg!(w), arg!(hs)])?;
        }
        let ob = self.out.ptr;
        t.head_top16(s, self.hs.ptr, k, ob + 4 * O_CAND as u64, ob + 4 * O_U as u64)?;
        if prof { s.record(&self.ev[3]).map_err(ck)?; }
        if self.use_sel {
            let sh = self.sel_h.as_ref().unwrap();
            self.gemv(s, Kind::X, sh, k, self.hs.ptr, DM, self.hp.ptr, RANK, 0, 0, 0, 0, dp)?;
        }
        let mut a = SelArgs {
            hp: self.hp.ptr, cand: ob + 4 * O_CAND as u64, u: ob + 4 * O_U as u64,
            pred: self.pred.as_ref().map_or(0, |b| b.ptr), succ: self.succ.as_ref().map_or(0, |b| b.ptr),
            s: self.sm.ptr, ids: ob + 4 * O_IDS as u64, q: ob + 4 * O_Q as u64, cidx: ob + 4 * O_CIDX as u64,
            counter: self.counter.ptr, dp,
        };
        self.launch(s, self.f_sel, (k as u32, 1), 256, &mut [arg!(a)])?;
        s.record(&self.ev[4]).map_err(ck)?;
        // tudo (1,6 KB): ids, candidatos, q e os logits crus da cabeca (`last_head`)
        let words = O_LEN;
        let rb = unsafe { std::slice::from_raw_parts_mut(self.rb.as_ptr() as *mut i32, words) };
        s.copy_dtoh_raw(rb, ob).map_err(ck)?;
        s.sync().map_err(ck)?;
        self.pending = 0;
        self.last_k = k;
        self.last_temp = temp;
        self.cost = self.ev[4].elapsed_ms(&self.ev[0]).map_err(ck)?;
        if self.obs_open {
            self.obs_cost = self.ev_o[1].elapsed_ms(&self.ev_o[0]).map_err(ck)?;
            self.obs_open = false;
            if prof { self.prof.obs_calls += 1; self.prof.observe += self.obs_cost as f64; }
        } else {
            self.obs_cost = 0.0;
        }
        if prof {
            let e = |a: usize, b: usize| self.ev[b].elapsed_ms(&self.ev[a]).map(|x| x as f64).map_err(ck);
            let (p, bo, h, se) = (e(0, 1)?, e(1, 2)?, e(2, 3)?, e(3, 4)?);
            let pr = &mut self.prof;
            pr.calls += 1; pr.prep += p; pr.body += bo; pr.head += h; pr.select += se; pr.total += self.cost as f64;
        }
        Ok(rb[O_IDS..O_IDS + k].iter().map(|&x| x as u32).collect())
    }

    /// As 5 camadas sobre o bloco em `h` (nb linhas), com os parametros em `dp`.
    fn body(&self, s: &Stream, nb: usize, dp: u64) -> Res<()> {
    let ringl = (RING * 256 * 2) as u64;
    for (l, ly) in self.layers.iter().enumerate() {
        let v = ly.v.ptr;
        let (vin, vpost, ab, mb) = (v + 4 * V_IN as u64, v + 4 * V_POST as u64, v + 4 * V_AB as u64, v + 4 * V_MB as u64);
        self.gemv(s, Kind::Rms, &ly.kp_a, nb, self.h.ptr, DM, self.co_a.ptr, NCO, vin, 0, 0, 0, dp)?;
        self.gemv(s, Kind::Conv, &ly.qkv, nb, self.h.ptr, DM, self.qkv.ptr, QKV, vin, self.co_a.ptr, ab, 0, dp)?;
        let mut a = AttnArgs {
            qkv: self.qkv.ptr, qn: v + 4 * V_QN as u64, kn: self.knall.ptr + (l * HD * 4) as u64,
            kr: self.kr.ptr + l as u64 * ringl, vr: self.vr.ptr + l as u64 * ringl, tag: self.tag.ptr,
            cs: self.cs.ptr, part: self.part.ptr, dp,
        };
        self.launch(s, self.attn[nb - 1], (NSPLIT as u32, 2), 256, &mut [arg!(a)])?;
        let (mut pp, mut o) = (self.part.ptr, self.o.ptr);
        self.launch(s, self.f_comb, (nb as u32, 16), 128, &mut [arg!(pp), arg!(o)])?;
        self.gemv(s, Kind::Oc, &ly.o, nb, self.o.ptr, DM, self.h.ptr, DM, 0, self.co_a.ptr, 0, ab + 4 * 2 * DM as u64, dp)?;
        self.gemv(s, Kind::Rms, &ly.kp_m, nb, self.h.ptr, DM, self.co_m.ptr, NCO, vpost, 0, 0, 0, dp)?;
        self.gemv(s, Kind::Gu, &ly.gu, nb, self.h.ptr, DM, self.mb.ptr, FFN, vpost, self.co_m.ptr, mb, 0, dp)?;
        self.gemv(s, Kind::Oc, &ly.down, nb, self.mb.ptr, FFN, self.h.ptr, DM, 0, self.co_m.ptr, 0, mb + 4 * 2 * DM as u64, dp)?;
        if let Some(tr) = &self.trace { s.copy_dtod_raw(tr.ptr + (l * MAX_N * DM * 4) as u64, self.h.ptr, nb * DM * 4).map_err(ck)?; }
    }
        Ok(())
    }

    /// Do ultimo `propose` com temp > 0: por slot, os 16 candidatos, a distribuicao q do caminho amostrado (na linha do
    /// predecessor escolhido) e o indice escolhido. Vazio se o ultimo foi greedy.
    pub fn last_dist(&self) -> Vec<([u32; TOPK], [f32; TOPK], usize)> {
        if self.last_temp <= 0.0 { return vec![]; }
        let rb = unsafe { std::slice::from_raw_parts(self.rb.as_ptr() as *const i32, O_U) };
        (0..self.last_k).map(|e| {
            let mut c = [0u32; TOPK];
            let mut q = [0f32; TOPK];
            for i in 0..TOPK {
                c[i] = rb[O_CAND + e * TOPK + i] as u32;
                q[i] = f32::from_bits(rb[O_Q + e * TOPK + i] as u32);
            }
            (c, q, rb[O_CIDX + e] as usize)
        }).collect()
    }

    /// Do ultimo `propose`: por slot, os 16 candidatos da cabeca e os logits crus deles, em ordem decrescente (com a
    /// cabeca da lista curta, os 16 maiores da lista). Para a confianca do rascunho: margem `l[0] - l[1]`, ou o softmax
    /// sobre os 16. Com o seletor desligado e temp 0 o id proposto no slot e `ids[0]`.
    pub fn last_head(&self) -> Vec<([u32; TOPK], [f32; TOPK])> {
        let rb = unsafe { std::slice::from_raw_parts(self.rb.as_ptr() as *const i32, O_LEN) };
        (0..self.last_k).map(|e| {
            let (mut c, mut l) = ([0u32; TOPK], [0f32; TOPK]);
            for i in 0..TOPK {
                c[i] = rb[O_CAND + e * TOPK + i] as u32;
                l[i] = f32::from_bits(rb[O_U + e * TOPK + i] as u32);
            }
            (c, l)
        }).collect()
    }

    /// Liga a copia do estado `h` depois de cada camada (para validar contra a referencia; custa 5 copias por propose).
    pub fn set_trace(&mut self, on: bool) -> Res<()> {
        self.trace = if on { Some(DevBuf::new(5 * MAX_N * DM * 4).map_err(ck)?) } else { None };
        Ok(())
    }

    /// Com `set_trace(true)`, depois de um `propose` (sincroniza): h depois de cada camada, [5][nb][2048].
    pub fn debug_trace(&self, s: &Stream, nb: usize) -> Res<Vec<f32>> {
        let tr = self.trace.as_ref().ok_or("trace desligado")?;
        let mut v = vec![0f32; 5 * nb * DM];
        for l in 0..5 { s.copy_dtoh_raw(&mut v[l * nb * DM..(l + 1) * nb * DM], tr.ptr + (l * MAX_N * DM * 4) as u64).map_err(ck)?; }
        s.sync().map_err(ck)?;
        Ok(v)
    }

    /// Leitura de depuracao (sincroniza): o estado `h` do bloco [nb][2048] e `hs` [k][2048].
    pub fn debug_state(&self, s: &Stream, nb: usize) -> Res<(Vec<f32>, Vec<f32>)> {
        let mut h = vec![0f32; nb * DM];
        let mut hs = vec![0f32; (nb - 1) * DM];
        s.copy_dtoh_raw(&mut h, self.h.ptr).map_err(ck)?;
        s.copy_dtoh_raw(&mut hs, self.hs.ptr).map_err(ck)?;
        s.sync().map_err(ck)?;
        Ok((h, hs))
    }

    /// Leitura de depuracao (sincroniza): K e V f16 (como u16) da camada `l` no slot da posicao `pos`, [2][128] cada.
    pub fn debug_kv(&self, s: &Stream, l: usize, pos: usize) -> Res<(Vec<u16>, Vec<u16>)> {
        let off = ((l * RING + pos % RING) * 256 * 2) as u64;
        let (mut k, mut v) = (vec![0u16; 256], vec![0u16; 256]);
        s.copy_dtoh_raw(&mut k, self.kr.ptr + off).map_err(ck)?;
        s.copy_dtoh_raw(&mut v, self.vr.ptr + off).map_err(ck)?;
        s.sync().map_err(ck)?;
        Ok((k, v))
    }
}
