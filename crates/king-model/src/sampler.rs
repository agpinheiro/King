//! Sampling na GPU (servidor): penalidade, temperatura, top-k, min-p e top-p sobre os logits no dispositivo, no mesmo
//! stream do passo. O token sorteado fica num buffer do dispositivo; ao host volta so o id, como no greedy, em vez de
//! 1 MiB de logits e uma varredura de 248k na CPU. Kernels em `kernels/sample.cu`; a semantica e a do
//! `king-server/src/sample.rs` (o teste de la compara os dois token a token).
use king_cuda::{arg, cubin, DevBuf, Function, Launch, Module, Stream};
use std::cell::RefCell;

type Res<T> = Result<T, String>;
fn e<E: std::fmt::Display>(x: E) -> String { x.to_string() }

/// Blocos do argmax (forward.cu: argmax_mb, 1024 threads).
const ARGMAX_G: u32 = 96;
/// Blocos do `samp_hist` e do `samp_pick` (1024 threads; o pick com 64 KiB de smem: um por SM).
const SAMP_G: u32 = 64;
/// sample.cu: SAMP_CAP (candidatos ordenados na smem do ultimo bloco) e SAMP_NB (faixas do histograma).
const CAP: usize = 8192;
const NB: usize = 2048;

/// Um passo de sampling. `temperature <= 0` = argmax (depois da penalidade); `pen_ids` = os tokens penalizados, sem
/// repeticao (`penalty == 1` desliga); `u` = uniforme em [0, 1) do gerador do chamador.
pub struct GpuSample<'a> {
    pub temperature: f32, pub top_k: usize, pub top_p: f32, pub min_p: f32,
    pub penalty: f32, pub pen_ids: &'a [u32], pub u: f64,
}

/// splitmix64: semente -> sequencia reproduzivel (um uniforme por token sorteado; o do king-server e o do `king --spec`).
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed) }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniforme em [0, 1).
    pub fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }
}

pub struct GpuSampler {
    _fm: Module, _m: Module, argmax: Function, pen: Function, hist: Function, pick: Function,
    /// Parciais e contador do argmax; histograma (NB u32 + NB f64); controle (sample.cu: C_*) e a soma de e (f64);
    /// chaves dos candidatos (u64); os ids da penalidade (cresce sob demanda).
    pv: DevBuf, pi: DevBuf, acnt: DevBuf, hb: DevBuf, ctl: DevBuf, stot: DevBuf, cand: DevBuf, ids: RefCell<DevBuf>,
}

impl GpuSampler {
    pub fn new(s: &Stream) -> Res<Self> {
        let fm = Module::load(cubin::FORWARD).map_err(e)?;
        let m = Module::load(cubin::SAMPLE).map_err(e)?;
        let (argmax, pen) = (fm.function("argmax_mb").map_err(e)?, m.function("samp_pen").map_err(e)?);
        let (hist, pick) = (m.function("samp_hist").map_err(e)?, m.function("samp_pick").map_err(e)?);
        pick.set_max_dynamic_smem((CAP * 8) as u32).map_err(e)?;
        let (acnt, hb, ctl) = (DevBuf::new(4).map_err(e)?, DevBuf::new(NB * 12).map_err(e)?, DevBuf::new(8 * 4).map_err(e)?);
        for b in [&acnt, &hb, &ctl] { s.memset(b, 0).map_err(e)?; }
        Ok(Self {
            _fm: fm, _m: m, argmax, pen, hist, pick, pv: DevBuf::new(ARGMAX_G as usize * 4).map_err(e)?, pi: DevBuf::new(ARGMAX_G as usize * 4).map_err(e)?,
            acnt, hb, ctl, stot: DevBuf::new(8).map_err(e)?, cand: DevBuf::new(CAP * 8).map_err(e)?, ids: RefCell::new(DevBuf::new(1024 * 4).map_err(e)?),
        })
    }

    /// Enfileira penalidade -> argmax -> sorteio sobre `logits` (f32, modificados no lugar pela penalidade); o id (ou -1:
    /// candidatos demais para a GPU, o host sorteia sobre os logits ja penalizados) fica em `tok` (i32). `posp` vai para o
    /// argmax (soma 1 na posicao do decode; 0 = nao mexe).
    pub fn enqueue(&self, s: &Stream, logits: &DevBuf, tok: &DevBuf, posp: u64, gs: &GpuSample) -> Res<()> {
        self.enqueue_ptr(s, logits.ptr, logits.bytes / 4, tok.ptr, posp, gs)
    }

    /// `enqueue` sobre ponteiros: `n` logits em `logits`, o id em `tok` (a verificacao especulativa: uma coluna por vez).
    pub fn enqueue_ptr(&self, s: &Stream, logits: u64, n: usize, tok: u64, posp: u64, gs: &GpuSample) -> Res<()> {
        let n = n as i32;
        if gs.penalty != 1.0 && !gs.pen_ids.is_empty() {
            let ids: Vec<u32> = gs.pen_ids.iter().copied().filter(|&t| t < n as u32).collect();
            if ids.len() * 4 > self.ids.borrow().bytes { *self.ids.borrow_mut() = DevBuf::new(ids.len().next_power_of_two() * 4).map_err(e)?; }
            let ib = self.ids.borrow();
            s.copy_htod(&ib, &ids).map_err(e)?;
            let (mut x, mut ip, mut nn, mut p) = (logits, ib.ptr, ids.len() as i32, gs.penalty);
            // SAFETY: samp_pen(float*, const int*, int, float); ids distintos e < n.
            unsafe { s.launch(self.pen, Launch { grid: (ids.len().div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(x), arg!(ip), arg!(nn), arg!(p)]).map_err(e)?; }
        }
        let (mut x, mut nn, mut pv, mut pi, mut ac, mut o, mut pp) = (logits, n, self.pv.ptr, self.pi.ptr, self.acnt.ptr, tok, posp);
        // SAFETY: argmax_mb(const float*, int, float*, int*, unsigned*, int*, unsigned*).
        unsafe { s.launch(self.argmax, Launch { grid: (ARGMAX_G, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(x), arg!(nn), arg!(pv), arg!(pi), arg!(ac), arg!(o), arg!(pp)]).map_err(e)?; }
        if gs.temperature > 0.0 {
            let (mut hc, mut hs, mut ctl, mut st, mut c) = (self.hb.ptr, self.hb.ptr + (NB * 4) as u64, self.ctl.ptr, self.stot.ptr, self.cand.ptr);
            let (mut t, mut it, mut tk, mut tp, mut mp, mut u) =
                (gs.temperature, 1.0f32 / gs.temperature, gs.top_k.min(i32::MAX as usize) as i32, gs.top_p, gs.min_p, gs.u);
            // SAFETY: samp_hist(const float*, int, const int*, unsigned*, double*, unsigned*, double*, float, float, int, float, float).
            unsafe { s.launch(self.hist, Launch { grid: (SAMP_G, 1, 1), block: (1024, 1, 1), smem: (NB * 12) as u32 },
                &mut [arg!(x), arg!(nn), arg!(o), arg!(hc), arg!(hs), arg!(ctl), arg!(st), arg!(t), arg!(it), arg!(tk), arg!(tp), arg!(mp)]).map_err(e)?; }
            // SAFETY: samp_pick(const float*, int, int*, u64*, unsigned*, const double*, float, float, int, float, float, double).
            unsafe { s.launch(self.pick, Launch { grid: (SAMP_G, 1, 1), block: (1024, 1, 1), smem: (CAP * 8) as u32 },
                &mut [arg!(x), arg!(nn), arg!(o), arg!(c), arg!(ctl), arg!(st), arg!(t), arg!(it), arg!(tk), arg!(tp), arg!(mp), arg!(u)]).map_err(e)?; }
        }
        Ok(())
    }

    /// Do ultimo sorteio: (candidatos no corte de 25 T, quantos o ultimo bloco ordenou). Diagnostico; sincroniza.
    pub fn last_candidates(&self, s: &Stream) -> Res<(u32, u32)> {
        let mut c = [0u32; 8];
        s.copy_dtoh(&mut c, &self.ctl).map_err(e)?;
        s.sync().map_err(e)?;
        Ok((c[3], c[5]))
    }
}
