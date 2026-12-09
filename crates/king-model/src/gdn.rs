//! Camada Gated DeltaNet, decode de 1 token, sem as matmuls: do qkvz/beta_alpha (saidas das projecoes)
//! ate a entrada de `ssm_out`. Formulas em docs/qwen4exp-forward.md 3.3.
use crate::upload;
use king_cuda::{DevBuf, Function, Launch, Module, Stream, arg, cubin};
use king_gguf::{GgmlType, Gguf};

pub const N_CH: usize = 8192; // qkv: q 2048 | k 2048 | v 4096
pub const N_HEADS: usize = 32;
pub const HEAD: usize = 128;
pub const CONV_STATE_LEN: usize = N_CH * 3;
pub const S_LEN: usize = N_HEADS * HEAD * HEAD;

/// `QR_GDN16=1`: o estado S fica em f16 na memoria (a conta segue em f32; carrega f16 -> f32, atualiza, grava f32 -> f16
/// arredondado ao mais proximo). Metade dos bytes do estado por token e do retrato. Padrao: f32.
pub fn gdn16() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("QR_GDN16").is_ok_and(|v| v == "1"))
}
/// Bytes por elemento de S.
pub fn s_elem() -> usize { if gdn16() { 2 } else { 4 } }

/// Os kernels da camada (os `Module` precisam viver tanto quanto as funcoes).
pub struct GdnKernels { _m: Module, _mc: Module, conv: Function, delta: Function, norm: Function, conv_t: Function, conv_st_t: Function, prep_t: Function, delta_t: Function, norm_t: Function,
    ch_prep: Function, ch_scan: Function }

/// Forma em chunks (kernels/gdn_chunk.cu): tokens por chunk e smem dinamica do prep e do scan (static_assert no .cu).
pub const CHUNK: usize = 64;
const CHUNK_PREP_SMEM: u32 = 50176;
const CHUNK_SCAN_SMEM: u32 = 99088;
impl GdnKernels {
    pub fn new() -> king_cuda::Result<Self> { Self::with(gdn16()) }
    /// `h`: variantes com S em f16 (o estado tem de ser `GdnState::with(.., true)`).
    pub fn with(h: bool) -> king_cuda::Result<Self> {
        let m = Module::load(cubin::GDN)?;
        let mc = Module::load(cubin::GDN_CHUNK)?;
        // QR_GDN16=1: as variantes *_h (S em f16) tomam o lugar das de f32
        let (ch_prep, ch_scan) = (mc.function("gdn_chunk_prep")?, mc.function(if h { "gdn_chunk_scan_h" } else { "gdn_chunk_scan" })?);
        ch_prep.set_max_dynamic_smem(CHUNK_PREP_SMEM)?;
        ch_scan.set_max_dynamic_smem(CHUNK_SCAN_SMEM)?;
        Ok(Self { conv: m.function("gdn_conv")?, delta: m.function(if h { "gdn_delta_h" } else { "gdn_delta" })?, norm: m.function("gdn_norm")?,
                   conv_t: m.function("gdn_conv_t")?, conv_st_t: m.function("gdn_conv_st_t")?, prep_t: m.function("gdn_prep_t")?, delta_t: m.function(if h { "gdn_delta_t_h" } else { "gdn_delta_t" })?, norm_t: m.function("gdn_norm_t")?,
                   ch_prep, ch_scan, _m: m, _mc: mc })
    }
}

/// Pesos F32 pequenos de uma camada.
pub struct GdnWeights { pub conv_w: DevBuf, pub dt_bias: DevBuf, pub ssm_a: DevBuf, pub norm: DevBuf, pub eps: f32 }
impl GdnWeights {
    pub fn load(s: &Stream, g: &Gguf, il: usize) -> Result<Self, String> {
        let f32s = |name: &str, n: usize| -> Result<DevBuf, String> {
            let t = g.tensor(&format!("blk.{il}.{name}")).ok_or(format!("blk.{il}.{name} ausente"))?;
            if t.info.ty != GgmlType::F32 || t.data.len() != n * 4 { return Err(format!("blk.{il}.{name}: esperado F32 x {n}")); }
            let v: Vec<f32> = t.data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            upload(s, &v).map_err(|e| e.to_string())
        };
        Ok(Self {
            conv_w: f32s("ssm_conv1d.weight", N_CH * 4)?,
            dt_bias: f32s("ssm_dt.bias", N_HEADS)?,
            ssm_a: f32s("ssm_a", N_HEADS)?,
            norm: f32s("ssm_norm.weight", HEAD)?,
            eps: g.hparams().map_err(|e| e.to_string())?.rms_eps,
        })
    }
}

/// Estado persistente de uma camada: conv `[8192 ch][3]` (qkv pre-conv, mais antigo primeiro) e
/// S `[32 heads][128 col][128 i]` (elemento (i,col) em `col*128+i`); conv e f32, S e f32 ou f16 (`gdn16`).
pub struct GdnState { pub conv: DevBuf, pub s: DevBuf, h16: bool }
impl GdnState {
    pub fn new(st: &Stream) -> king_cuda::Result<Self> { Self::with(st, gdn16()) }
    pub fn with(st: &Stream, h16: bool) -> king_cuda::Result<Self> {
        let r = Self { conv: DevBuf::new(CONV_STATE_LEN * 4)?, s: DevBuf::new(S_LEN * if h16 { 2 } else { 4 })?, h16 };
        st.memset(&r.conv, 0)?;
        st.memset(&r.s, 0)?;
        Ok(r)
    }
    pub fn from_host(st: &Stream, conv: &[f32], s: &[f32]) -> king_cuda::Result<Self> { Self::from_host_with(st, conv, s, gdn16()) }
    pub fn from_host_with(st: &Stream, conv: &[f32], s: &[f32], h16: bool) -> king_cuda::Result<Self> {
        assert!(conv.len() == CONV_STATE_LEN && s.len() == S_LEN);
        let r = Self { conv: upload(st, conv)?, s: DevBuf::new(S_LEN * if h16 { 2 } else { 4 })?, h16 };
        r.set_s(st, s)?;
        Ok(r)
    }
    /// Escreve S (f32 no host; vira f16 com `gdn16`).
    pub fn set_s(&self, st: &Stream, s: &[f32]) -> king_cuda::Result<()> {
        if self.h16 { st.copy_htod(&self.s, &s.iter().map(|&x| crate::forward::f32_to_f16(x)).collect::<Vec<u16>>()) } else { st.copy_htod(&self.s, s) }
    }
    /// S no host em f32.
    pub fn s_host(&self, st: &Stream) -> king_cuda::Result<Vec<f32>> {
        if !self.h16 { return crate::download(st, &self.s, S_LEN); }
        let mut v = vec![0u16; S_LEN];
        st.copy_dtoh(&mut v, &self.s)?;
        st.sync()?;
        Ok(v.into_iter().map(crate::forward::f16_to_f32).collect())
    }
}

/// Intermediarios (visiveis para os testes): `c` = silu(conv) [q|k|v], `o` = saida do delta antes da norm.
pub struct GdnScratch { pub c: DevBuf, pub o: DevBuf }
impl GdnScratch {
    pub fn new() -> king_cuda::Result<Self> { Ok(Self { c: DevBuf::new(N_CH * 4)?, o: DevBuf::new(N_HEADS * HEAD * 4)? }) }
}

/// `qkvz` [12288] (qkv = 0..8192, z = 8192..12288) e `ba` [64] (beta_raw | alpha) sao as saidas das projecoes.
/// Atualiza `state` no lugar e escreve em `y` [4096] a entrada de `ssm_out`.
pub fn gdn_decode(k: &GdnKernels, st: &Stream, w: &GdnWeights, state: &GdnState, scratch: &GdnScratch,
                  qkvz: &DevBuf, ba: &DevBuf, y: &DevBuf) -> king_cuda::Result<()> {
    let (mut qkv, mut z) = (qkvz.ptr, qkvz.ptr + (N_CH * 4) as u64);
    let (mut cs, mut cw, mut c) = (state.conv.ptr, w.conv_w.ptr, scratch.c.ptr);
    let (mut bap, mut dt, mut sa, mut s, mut o) = (ba.ptr, w.dt_bias.ptr, w.ssm_a.ptr, state.s.ptr, scratch.o.ptr);
    let (mut nw, mut yp, mut eps) = (w.norm.ptr, y.ptr, w.eps);
    unsafe {
        st.launch(k.conv, Launch { grid: ((N_CH / 256) as u32, 1, 1), block: (256, 1, 1), smem: 0 },
                  &mut [arg!(qkv), arg!(cs), arg!(cw), arg!(c)])?;
        st.launch(k.delta, Launch { grid: (8, N_HEADS as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(c), arg!(bap), arg!(dt), arg!(sa), arg!(s), arg!(o)])?;
        st.launch(k.norm, Launch { grid: (N_HEADS as u32, 1, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(o), arg!(z), arg!(nw), arg!(yp), arg!(eps)])?;
    }
    Ok(())
}

/// `gdn_decode` para `nt` tokens (F6b): qkvz [nt][12288], ba [nt][64], saidas `y` [nt][4096]; `c` [nt][8192] e `o` [nt][4096] sao
/// scratch; `ba` e sobrescrito (beta | decaimento). A recorrencia roda dentro dos kernels, com o estado S em registradores;
/// estado e saidas iguais bit a bit aos de `nt` chamadas de `gdn_decode`.
pub fn gdn_decode_t(k: &GdnKernels, st: &Stream, w: &GdnWeights, state: &GdnState, c: u64, o: u64, qkvz: u64, ba: u64, y: u64,
                    nt: usize) -> king_cuda::Result<()> {
    let (mut qkv, mut z) = (qkvz, qkvz + (N_CH * 4) as u64);
    let (mut cs, mut cw, mut cp, mut n_) = (state.conv.ptr, w.conv_w.ptr, c, nt as i32);
    let (mut bap, mut dt, mut sa, mut s, mut op) = (ba, w.dt_bias.ptr, w.ssm_a.ptr, state.s.ptr, o);
    let (mut nw, mut yp, mut eps) = (w.norm.ptr, y, w.eps);
    unsafe {
        st.launch(k.conv_t, Launch { grid: ((N_CH / 64) as u32, nt.div_ceil(32) as u32, 1), block: (64, 1, 1), smem: 0 },
                  &mut [arg!(qkv), arg!(cs), arg!(cw), arg!(cp), arg!(n_)])?;
        st.launch(k.conv_st_t, Launch { grid: ((N_CH / 256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(qkv), arg!(cs), arg!(n_)])?;
        st.launch(k.prep_t, Launch { grid: (16, nt as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(cp), arg!(bap), arg!(dt), arg!(sa)])?;
        st.launch(k.delta_t, Launch { grid: (8, N_HEADS as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(cp), arg!(bap), arg!(s), arg!(op), arg!(n_)])?;
        st.launch(k.norm_t, Launch { grid: (N_HEADS as u32, nt as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(op), arg!(z), arg!(nw), arg!(yp), arg!(eps)])?;
    }
    Ok(())
}

/// Rascunho de `gdn_chunk_t` para `nt` tokens, em bytes: (T e A em f16; b, gamma, gamma_C / gamma e gamma_C em f32).
pub fn chunk_scratch(nt: usize) -> (usize, usize) {
    let p = N_HEADS * nt.div_ceil(CHUNK);
    (p * 2 * CHUNK * CHUNK * 2, p * (3 * CHUNK + 4) * 4)
}

/// `gdn_decode_t` na forma em chunks de 64 tokens (WY/UT, mma f16 com acumulacao f32; kernels/gdn_chunk.cu): mesma
/// conv, mesmas normas, mesma saida e estado a menos do arredondamento (operandos f16; o residuo dos pseudo-valores e a
/// atualizacao do estado com operandos partidos em alto + baixo). `scr` e `fsc` sao o rascunho de `chunk_scratch(nt)`.
pub fn gdn_chunk_t(k: &GdnKernels, st: &Stream, w: &GdnWeights, state: &GdnState, c: u64, o: u64, qkvz: u64, ba: u64, y: u64,
                   nt: usize, scr: u64, fsc: u64) -> king_cuda::Result<()> {
    let (mut qkv, mut z) = (qkvz, qkvz + (N_CH * 4) as u64);
    let (mut cs, mut cw, mut cp, mut n_) = (state.conv.ptr, w.conv_w.ptr, c, nt as i32);
    let (mut bap, mut dt, mut sa_, mut s, mut op) = (ba, w.dt_bias.ptr, w.ssm_a.ptr, state.s.ptr, o);
    let (mut nw, mut yp, mut eps) = (w.norm.ptr, y, w.eps);
    let nch = nt.div_ceil(CHUNK);
    let (mut sc, mut g, mut nc) = (scr, fsc, nch as i32);
    unsafe {
        st.launch(k.conv_t, Launch { grid: ((N_CH / 64) as u32, nt.div_ceil(32) as u32, 1), block: (64, 1, 1), smem: 0 },
                  &mut [arg!(qkv), arg!(cs), arg!(cw), arg!(cp), arg!(n_)])?;
        st.launch(k.conv_st_t, Launch { grid: ((N_CH / 256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(qkv), arg!(cs), arg!(n_)])?;
        st.launch(k.prep_t, Launch { grid: (16, nt as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(cp), arg!(bap), arg!(dt), arg!(sa_)])?;
        // gdn_chunk_prep(const float* c, const float* ba, int m, half* scr, float* fsc), grid (32, chunks)
        st.launch(k.ch_prep, Launch { grid: (N_HEADS as u32, nch as u32, 1), block: (256, 1, 1), smem: CHUNK_PREP_SMEM },
                  &mut [arg!(cp), arg!(bap), arg!(n_), arg!(sc), arg!(g)])?;
        // gdn_chunk_scan(const float* c, const half* scr, const float* fsc, int nch, int m, float* S, float* o), grid (32, 2)
        st.launch(k.ch_scan, Launch { grid: (N_HEADS as u32, 2, 1), block: (128, 1, 1), smem: CHUNK_SCAN_SMEM },
                  &mut [arg!(cp), arg!(sc), arg!(g), arg!(nc), arg!(n_), arg!(s), arg!(op)])?;
        st.launch(k.norm_t, Launch { grid: (N_HEADS as u32, nt as u32, 1), block: (128, 1, 1), smem: 0 },
                  &mut [arg!(op), arg!(z), arg!(nw), arg!(yp), arg!(eps)])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, golden, test_model};
    use king_cuda::Device;

    fn g(step: &str, name: &str, il: usize) -> Vec<f32> { golden(step, &format!("{name}-{il}")).unwrap().data }

    fn report(tag: &str, got: &[f32], want: &[f32], min_cos: f64) {
        let (m, c) = compare(got, want);
        eprintln!("{tag:<24} cos={c:.7} max_abs={m:.3e}");
        assert!(c >= min_cos, "{tag}: cos {c}");
    }

    /// step_0 da camada `il` a partir do estado do golden, depois step_1 com o NOSSO estado.
    fn run_layer(il: usize, gg: &Gguf) {
        let _dev = Device::new().unwrap();
        let st = Stream::new().unwrap();
        let (k, w) = (GdnKernels::new().unwrap(), GdnWeights::load(&st, gg, il).unwrap());
        let sc = GdnScratch::new().unwrap();
        let y = DevBuf::new(4096 * 4).unwrap();

        // formulas escalares conferidas no host contra o golden (beta, softplus, gate = softplus*ssm_a)
        let host = |v: &DevBuf, n| download(&st, v, n).unwrap();
        let (dt, sa) = (host(&w.dt_bias, 32), host(&w.ssm_a, 32));
        let state = GdnState::from_host(&st, &g("step_0", "conv_state_at", il), &g("step_0", "state_predelta", il)).unwrap();

        for (step, tol_state) in [("step_0", 0.9999999), ("step_1", 0.999999)] {
            let (qkvz, ba) = (g(step, "linear_attn_qkvz", il), g(step, "beta_alpha", il));
            let alpha = g(step, "alpha", il);
            let sp: Vec<f32> = (0..32).map(|h| (1.0 + (alpha[h] + dt[h]).exp()).ln()).collect();
            report(&format!("{il} {step} a_softplus"), &sp, &g(step, "a_softplus", il), 0.999999);
            let gate: Vec<f32> = (0..32).map(|h| sp[h] * sa[h]).collect();
            report(&format!("{il} {step} gate"), &gate, &g(step, "gate", il), 0.999999);
            let beta: Vec<f32> = (0..32).map(|h| 1.0 / (1.0 + (-ba[h]).exp())).collect();
            report(&format!("{il} {step} beta"), &beta, &g(step, "beta_sigmoid", il), 0.999999);

            // o conv_state que entra tem de ser o do golden tambem no step_1 (prova da cadeia)
            let conv_in = download(&st, &state.conv, CONV_STATE_LEN).unwrap();
            report(&format!("{il} {step} conv_state_in"), &conv_in, &g(step, "conv_state_at", il), 0.9999999);
            let s_in = state.s_host(&st).unwrap();
            report(&format!("{il} {step} state_in"), &s_in, &g(step, "state_predelta", il), tol_state);

            let (dq, db) = (upload(&st, &qkvz).unwrap(), upload(&st, &ba).unwrap());
            gdn_decode(&k, &st, &w, &state, &sc, &dq, &db, &y).unwrap();
            let c = download(&st, &sc.c, N_CH).unwrap();
            report(&format!("{il} {step} conv_output_silu"), &c, &g(step, "conv_output_silu", il), 0.999999);
            report(&format!("{il} {step} q_conv"), &c[..2048], &g(step, "q_conv", il), 0.999999);
            report(&format!("{il} {step} k_conv"), &c[2048..4096], &g(step, "k_conv", il), 0.999999);
            report(&format!("{il} {step} new_state"), &state.s_host(&st).unwrap(), &g(step, "new_state", il), tol_state);
            report(&format!("{il} {step} final_output"), &download(&st, &y, 4096).unwrap(), &g(step, "final_output", il), 0.99999);
        }
    }

    /// Prefill: a recorrencia de T tokens num lancamento (`gdn_decode_t`) contra T passos de `gdn_decode`,
    /// sobre entradas e pesos sinteticos. Sem modelo.
    #[test]
    fn gdn_chunk_matches_sequential() {
        let _dev = Device::new().unwrap();
        let st = Stream::new().unwrap();
        let k = GdnKernels::new().unwrap();
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut r = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
        let mut v = |n: usize, s: f32| (0..n).map(|_| r() * s).collect::<Vec<f32>>();
        let w = GdnWeights { conv_w: upload(&st, &v(N_CH * 4, 0.5)).unwrap(), dt_bias: upload(&st, &v(N_HEADS, 1.0)).unwrap(),
                             ssm_a: upload(&st, &v(N_HEADS, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>()).unwrap(),
                             norm: upload(&st, &v(HEAD, 1.0)).unwrap(), eps: 1e-6 };
        for nt in [1, 2, 37, 300] { chunk_vs_seq(&k, &st, &w, &mut v, nt); }
        for nt in [1, 37, 64, 300, 1024] { wy_vs_seq(&k, &st, &w, &mut v, nt); }
    }

    /// Forma em chunks (`gdn_chunk_t`, operandos f16) contra `gdn_decode_t` (bit a bit com o decode): mesma conv, saida e
    /// estado S perto o bastante (cosseno e erro relativo ao maior valor).
    fn wy_vs_seq(k: &GdnKernels, st: &Stream, w: &GdnWeights, v: &mut impl FnMut(usize, f32) -> Vec<f32>, nt: usize) {
        let (qkvz, ba) = (v(nt * 12288, 1.0), v(nt * 64, 2.0));
        let (c0, s0) = (v(CONV_STATE_LEN, 1.0), v(S_LEN, 0.1));
        let run = |chunk: bool| {
            let b = GdnState::from_host(st, &c0, &s0).unwrap();
            let (dqt, dbt, c, o, y) = (upload(st, &qkvz).unwrap(), upload(st, &ba).unwrap(), DevBuf::new(nt * N_CH * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap());
            if chunk {
                let (a, b2) = chunk_scratch(nt);
                let (scr, g) = (DevBuf::new(a).unwrap(), DevBuf::new(b2).unwrap());
                gdn_chunk_t(k, st, w, &b, c.ptr, o.ptr, dqt.ptr, dbt.ptr, y.ptr, nt, scr.ptr, g.ptr).unwrap();
            } else { gdn_decode_t(k, st, w, &b, c.ptr, o.ptr, dqt.ptr, dbt.ptr, y.ptr, nt).unwrap(); }
            (download(st, &y, nt * 4096).unwrap(), download(st, &b.conv, CONV_STATE_LEN).unwrap(), b.s_host(st).unwrap())
        };
        let (a, b) = (run(false), run(true));
        for (tag, x, z) in [("y", &a.0, &b.0), ("conv", &a.1, &b.1), ("S", &a.2, &b.2)] {
            let (m, cs) = compare(z, x);
            let rel = m / x.iter().fold(0f32, |p, q| p.max(q.abs()));
            eprintln!("gdn wy {nt} {tag:<5} cos={cs:.9} max_abs={m:.3e} rel={rel:.2e}");
            assert!(cs > 0.99999 && rel < 5e-3, "{tag}: cos {cs} rel {rel}");
        }
    }

    fn chunk_vs_seq(k: &GdnKernels, st: &Stream, w: &GdnWeights, v: &mut impl FnMut(usize, f32) -> Vec<f32>, nt: usize) {
        let (qkvz, ba) = (v(nt * 12288, 1.0), v(nt * 64, 2.0));
        let (c0, s0) = (v(CONV_STATE_LEN, 1.0), v(S_LEN, 0.1));
        // sequencial
        let a = GdnState::from_host(st, &c0, &s0).unwrap();
        let sc = GdnScratch::new().unwrap();
        let (dq, db, y1) = (DevBuf::new(12288 * 4).unwrap(), DevBuf::new(64 * 4).unwrap(), DevBuf::new(4096 * 4).unwrap());
        let mut ya = vec![];
        for i in 0..nt {
            st.copy_htod(&dq, &qkvz[i * 12288..][..12288]).unwrap();
            st.copy_htod(&db, &ba[i * 64..][..64]).unwrap();
            gdn_decode(k, st, w, &a, &sc, &dq, &db, &y1).unwrap();
            ya.extend(download(st, &y1, 4096).unwrap());
        }
        // em lote
        let b = GdnState::from_host(st, &c0, &s0).unwrap();
        let (dqt, dbt, c, o, y) = (upload(st, &qkvz).unwrap(), upload(st, &ba).unwrap(), DevBuf::new(nt * N_CH * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap());
        gdn_decode_t(k, st, w, &b, c.ptr, o.ptr, dqt.ptr, dbt.ptr, y.ptr, nt).unwrap();
        let yb = download(st, &y, nt * 4096).unwrap();
        for (tag, x, z) in [("y", ya.clone(), yb), ("conv", download(st, &a.conv, CONV_STATE_LEN).unwrap(), download(st, &b.conv, CONV_STATE_LEN).unwrap()),
                            ("S", a.s_host(st).unwrap(), b.s_host(st).unwrap())] {
            let (m, cs) = compare(&x, &z);
            eprintln!("gdn chunk {nt} {tag:<5} cos={cs:.9} max_abs={m:.3e}");
            assert!(m == 0.0, "{tag}: max_abs {m} (esperado bit a bit)");
        }
    }


    /// S em f16 (QR_GDN16, so o armazenamento) contra S em f32, sobre entradas e pesos sinteticos, sem modelo: 400 passos de
    /// `gdn_decode` (o erro de arredondamento se acumula passo a passo) e `gdn_decode_t` / `gdn_chunk_t` num lote de 300 tokens.
    /// O desvio relativo (ao maior valor) de saida e estado tem de ficar pequeno.
    #[test]
    fn gdn_f16_state_tracks_f32() {
        let _dev = Device::new().unwrap();
        let st = Stream::new().unwrap();
        let (k32, k16) = (GdnKernels::with(false).unwrap(), GdnKernels::with(true).unwrap());
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut r = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
        let mut v = |n: usize, s: f32| (0..n).map(|_| r() * s).collect::<Vec<f32>>();
        let w = GdnWeights { conv_w: upload(&st, &v(N_CH * 4, 0.5)).unwrap(), dt_bias: upload(&st, &v(N_HEADS, 1.0)).unwrap(),
                             ssm_a: upload(&st, &v(N_HEADS, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>()).unwrap(),
                             norm: upload(&st, &v(HEAD, 1.0)).unwrap(), eps: 1e-6 };
        let chk = |tag: &str, a: &[f32], b: &[f32]| {
            let (m, cs) = compare(b, a);
            let rel = m / a.iter().fold(0f32, |p, q| p.max(q.abs()));
            eprintln!("gdn f16 {tag:<14} cos={cs:.9} max_abs={m:.3e} rel={rel:.2e}");
            assert!(cs > 0.9999 && rel < 5e-3, "{tag}: cos {cs} rel {rel}");
        };
        let (c0, s0) = (v(CONV_STATE_LEN, 1.0), v(S_LEN, 0.1));
        // passo a passo
        let (a, b) = (GdnState::from_host_with(&st, &c0, &s0, false).unwrap(), GdnState::from_host_with(&st, &c0, &s0, true).unwrap());
        let sc = GdnScratch::new().unwrap();
        let (dq, db, y1) = (DevBuf::new(12288 * 4).unwrap(), DevBuf::new(64 * 4).unwrap(), DevBuf::new(4096 * 4).unwrap());
        for i in 0..400 {
            st.copy_htod(&dq, &v(12288, 1.0)).unwrap();
            st.copy_htod(&db, &v(64, 2.0)).unwrap();
            gdn_decode(&k32, &st, &w, &a, &sc, &dq, &db, &y1).unwrap();
            let ya = download(&st, &y1, 4096).unwrap();
            gdn_decode(&k16, &st, &w, &b, &sc, &dq, &db, &y1).unwrap();
            let yb = download(&st, &y1, 4096).unwrap();
            if i % 100 == 99 { chk(&format!("decode y {}", i + 1), &ya, &yb); }
        }
        chk("decode S 400", &a.s_host(&st).unwrap(), &b.s_host(&st).unwrap());
        // lote
        let nt = 300;
        let (qkvz, ba) = (v(nt * 12288, 1.0), v(nt * 64, 2.0));
        let run = |k: &GdnKernels, h: bool, chunk: bool| {
            let s = GdnState::from_host_with(&st, &c0, &s0, h).unwrap();
            let (dqt, dbt, c, o, y) = (upload(&st, &qkvz).unwrap(), upload(&st, &ba).unwrap(), DevBuf::new(nt * N_CH * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap(), DevBuf::new(nt * 4096 * 4).unwrap());
            if chunk {
                let (x, z) = chunk_scratch(nt);
                let (scr, g) = (DevBuf::new(x).unwrap(), DevBuf::new(z).unwrap());
                gdn_chunk_t(k, &st, &w, &s, c.ptr, o.ptr, dqt.ptr, dbt.ptr, y.ptr, nt, scr.ptr, g.ptr).unwrap();
            } else { gdn_decode_t(k, &st, &w, &s, c.ptr, o.ptr, dqt.ptr, dbt.ptr, y.ptr, nt).unwrap(); }
            (download(&st, &y, nt * 4096).unwrap(), s.s_host(&st).unwrap())
        };
        for chunk in [false, true] {
            let (a, b) = (run(&k32, false, chunk), run(&k16, true, chunk));
            let t = if chunk { "chunk" } else { "delta_t" };
            chk(&format!("{t} y"), &a.0, &b.0);
            chk(&format!("{t} S"), &a.1, &b.1);
        }
    }

    #[test]
    fn gdn_layers_match_golden() {
        if golden("step_1", "final_output-0").is_none() { eprintln!("SKIP: sem golden"); return; }
        let Some(model) = test_model() else { return };
        let gg = Gguf::open(&model).unwrap();
        for il in [0, 36] { run_layer(il, &gg); }
    }
}
