//! F2: estagio de entrada (embedding -> 4 streams), PLE da camada 1 (hash n-gram + injecao) e cabeca de saida.
//! Referencia: docs/qwen4exp-forward.md secoes 3, 4 e 5. CPU onde e barato (hash, gather, cabeca), GPU na injecao.
use crate::upload;
use king_cuda::{arg, cubin, DevBuf, Function, Launch, Module, Stream};
use king_gguf::{Gguf, GgmlType as G, Qwen4Hparams};
use king_quant::{dequant_row, dot_row, GgmlType as Q};

pub type Res<T> = Result<T, String>;
fn e<E: std::fmt::Display>(x: E) -> String { x.to_string() }

pub const N_EMBD: usize = 2048;
pub const HC: usize = 4;
const PLE_ROW: usize = 128;
const N_HEADS: usize = 16;

fn qt(t: G) -> Res<Q> {
    Ok(match t {
        G::F32 => Q::F32, G::F16 => Q::F16, G::BF16 => Q::BF16, G::Q8_0 => Q::Q8_0, G::Q5K => Q::Q5K,
        G::Q6K => Q::Q6K, G::IQ4NL => Q::IQ4NL, t => return Err(format!("tipo {t:?} sem leitor")),
    })
}

fn tensor<'a>(g: &'a Gguf, name: &str) -> Res<(&'a [u8], Q, Vec<u64>)> {
    let t = g.tensor(name).ok_or(format!("tensor {name} ausente"))?;
    Ok((t.data, qt(t.info.ty)?, t.info.shape.clone()))
}

/// Tensor 1-D (ou qualquer) inteiro como f32.
fn f32s(g: &Gguf, name: &str) -> Res<Vec<f32>> {
    let (d, ty, sh) = tensor(g, name)?;
    let n: u64 = sh.iter().product();
    let mut v = vec![0f32; n as usize];
    dequant_row(ty, d, &mut v).map_err(e)?;
    Ok(v)
}

// ---------------------------------------------------------------- entrada

/// Embedding de um token (`token_embd.weight`, Q5_K, escala 1).
pub struct TokenEmbd<'a> { data: &'a [u8], ty: Q, row: usize, n_vocab: usize }
impl<'a> TokenEmbd<'a> {
    pub fn new(g: &'a Gguf) -> Res<Self> {
        let (data, ty, sh) = tensor(g, "token_embd.weight")?;
        if sh[0] as usize != N_EMBD { return Err(format!("token_embd shape {sh:?}")); }
        Ok(Self { data, ty, row: ty.row_bytes(N_EMBD), n_vocab: sh[1] as usize })
    }
    /// Tabela inteira (Q5_K) e o numero de linhas: o caminho rapido a sobe para a GPU.
    pub fn raw(&self) -> Option<(&'a [u8], usize)> { (self.ty == Q::Q5K).then_some((self.data, self.n_vocab)) }
    pub fn embed(&self, tok: u32) -> Res<Vec<f32>> {
        let t = tok as usize;
        if t >= self.n_vocab { return Err(format!("token {tok} >= vocab {}", self.n_vocab)); }
        let mut v = vec![0f32; N_EMBD];
        dequant_row(self.ty, &self.data[t * self.row..(t + 1) * self.row], &mut v).map_err(e)?;
        Ok(v)
    }
    /// `hc_init`: o embedding repetido nas 4 streams, `[4 * 2048]`.
    pub fn hc_init(&self, tok: u32) -> Res<Vec<f32>> {
        let v = self.embed(tok)?;
        Ok((0..HC).flat_map(|_| v.iter().copied()).collect())
    }
}

// ---------------------------------------------------------------- hash + gather (CPU)

/// Hash n-gram do PLE (llm_graph_input_qwen4exp_ple::set_input).
pub struct PleHash { mult: Vec<u64>, offsets: Vec<u64>, vocab: Vec<u64>, eos: u32, per_gram: usize, n_gram: usize }
impl PleHash {
    pub fn new(hp: &Qwen4Hparams) -> Res<Self> {
        let (n_gram, per_gram) = (hp.ple_ngram_size as usize, hp.ple_heads_per_ngram as usize);
        if (n_gram - 1) * per_gram != N_HEADS || hp.ple_head_dim as usize != PLE_ROW { return Err("PLE: geometria inesperada".into()); }
        Ok(Self { mult: hp.ple_layer_multipliers.clone(), offsets: hp.ple_head_offsets.clone(),
                  vocab: hp.ple_head_vocab_sizes.clone(), eos: hp.ple_eos_token_id, per_gram, n_gram })
    }
    /// Linhas da tabela para o token `tok`; `prev[s-1]` = token s posicoes atras (`None` = antes do inicio = EOS).
    /// Um EOS na janela troca ele e tudo mais antigo por EOS; o proprio token EOS nao corta.
    pub fn rows(&self, tok: u32, prev: &[Option<u32>]) -> [u64; N_HEADS] {
        let mut ctx = vec![tok as u64];
        let mut cut = false;
        for s in 1..self.n_gram {
            let t = prev.get(s - 1).copied().flatten();
            cut = cut || t.is_none() || t == Some(self.eos);
            ctx.push(if cut { self.eos as u64 } else { t.unwrap() as u64 });
        }
        let mut out = [0u64; N_HEADS];
        for n in 2..=self.n_gram {
            let mut mixed = ctx[0].wrapping_mul(self.mult[0]);
            for j in 1..n { mixed ^= ctx[j].wrapping_mul(self.mult[j]); }
            for g in 0..self.per_gram {
                let h = (n - 2) * self.per_gram + g;
                out[h] = mixed % self.vocab[h] + self.offsets[h];
            }
        }
        out
    }
}

/// `per_layer_token_embd.weight` (IQ4_NL, shard 2) lida pelo mmap: so as linhas tocadas sao paginadas.
/// `hot`: o `warm` terminou (a tabela inteira esta na RAM); so entao o King Engine copia as linhas com o kernel rodando.
pub struct PleTable<'a> { data: &'a [u8], row: usize, n_rows: usize, hot: std::sync::Arc<std::sync::atomic::AtomicBool> }
impl<'a> PleTable<'a> {
    pub fn new(g: &'a Gguf) -> Res<Self> {
        let (data, ty, sh) = tensor(g, "per_layer_token_embd.weight")?;
        if ty != Q::IQ4NL || sh[0] as usize != PLE_ROW { return Err(format!("per_layer_token_embd: {ty:?} {sh:?}")); }
        Ok(Self { data, row: ty.row_bytes(PLE_ROW), n_rows: sh[1] as usize, hot: Default::default() })
    }
    /// Bytes da linha (72 = 4 blocos IQ4_NL): e isto que a GPU leria da memoria pinned mapeada na F4.
    pub fn row_bytes(&self, r: u64) -> Res<&'a [u8]> {
        let r = r as usize;
        if r >= self.n_rows { return Err(format!("linha PLE {r} >= {}", self.n_rows)); }
        Ok(&self.data[r * self.row..(r + 1) * self.row])
    }
    /// `[16 * 128]` f32, cabeca 0 primeiro (= `ple_embd`).
    pub fn gather(&self, rows: &[u64; N_HEADS]) -> Res<Vec<f32>> {
        let mut out = vec![0f32; N_HEADS * PLE_ROW];
        self.prefetch(rows);
        for (h, &r) in rows.iter().enumerate() {
            dequant_row(Q::IQ4NL, self.row_bytes(r)?, &mut out[h * PLE_ROW..(h + 1) * PLE_ROW]).map_err(e)?;
        }
        Ok(out)
    }
    /// Confere as 16 linhas sem tocar o mmap (antes de lancar o kernel que vai esperar por elas).
    pub fn check(&self, rows: &[u64; N_HEADS]) -> Res<()> { rows.iter().try_for_each(|&r| self.row_bytes(r).map(|_| ())) }
    /// O `gather` sem o dequant: os bytes crus das 16 linhas, cabeca 0 primeiro, em `dst` (16 x 72 B; o King Engine
    /// dequantiza na GPU). Linhas ja conferidas por `check`.
    pub fn copy_raw(&self, rows: &[u64; N_HEADS], dst: &mut [u8]) {
        assert_eq!(dst.len(), N_HEADS * self.row, "copy_raw: destino");
        self.prefetch(rows);
        for (o, &r) in dst.chunks_exact_mut(self.row).zip(rows) { o.copy_from_slice(&self.data[r as usize * self.row..(r as usize + 1) * self.row]); }
    }
    /// Leva a tabela inteira para o cache de paginas numa thread de fundo, em fatias de 64 MiB, e liga `hot` no fim. Com ela
    /// quente nenhum token paga falta de pagina de disco nas 16 linhas (frias: ~0,3-2,6 ms por token num SSD SATA, mais que
    /// o kernel leva ate a camada da PLE); as paginas ficam na lista standby do sistema, que as devolve sob pressao de
    /// memoria. `QR_PLE_WARM`: 1 = sempre, 0 = nunca; sem ela, so se a RAM disponivel for o dobro da tabela (10,7 GiB).
    /// ~25 s num SSD SATA frio, ~1 s se ja esta no cache.
    pub fn warm(&self) {
        let (p, n, hot) = (self.data.as_ptr() as usize, self.data.len(), self.hot.clone());
        let on = match std::env::var("QR_PLE_WARM").as_deref() { Ok("1") => true, Ok("0") => false, _ => avail_ram().is_some_and(|a| a >= 2 * n as u64) };
        if !on { return; }
        std::thread::spawn(move || {
            const CH: usize = 64 << 20;
            let t = std::time::Instant::now();
            let ok = (0..n).step_by(CH).all(|o| prefetch_va(&[(p + o, CH.min(n - o))]));
            hot.store(ok, std::sync::atomic::Ordering::Relaxed);
            eprintln!("PLE: tabela de {:.1} GiB {} em {:.1} s", n as f64 / (1u64 << 30) as f64, if ok { "no cache de paginas" } else { "nao aqueceu" },
                      t.elapsed().as_secs_f64());
        });
    }
    /// A tabela esta na RAM (`warm` terminou e nenhuma copia viu falta de pagina de disco desde entao).
    pub fn hot(&self) -> bool { self.hot.load(std::sync::atomic::Ordering::Relaxed) }
    /// Uma copia demorou como leitura de disco: o sistema devolveu paginas da tabela, que deixa de contar como quente.
    pub fn cooled(&self) { self.hot.store(false, std::sync::atomic::Ordering::Relaxed) }
    #[cfg(test)]
    pub(crate) fn set_hot(&self, on: bool) { self.hot.store(on, std::sync::atomic::Ordering::Relaxed) }
    /// As 16 linhas caem em paginas espalhadas pela tabela (~11 GB no disco): texto novo = paginas frias, e 16 faltas de
    /// pagina em serie custam ~3 ms por token num SSD SATA (o salto que parecia vir do contexto > 2048). Pedir as 16 de uma
    /// vez deixa o disco ler em paralelo: ~uma latencia de leitura. Pagina ja residente: a chamada e quase de graca.
    fn prefetch(&self, rows: &[u64; N_HEADS]) {
        let r: Vec<&[u8]> = rows.iter().filter_map(|&r| self.row_bytes(r).ok()).collect();
        prefetch(&r);
    }
}

/// Pede ao sistema as paginas destas faixas do mmap sem esperar por elas (leitura em paralelo, para o cache de paginas).
pub(crate) fn prefetch(ranges: &[&[u8]]) {
    let r: Vec<(usize, usize)> = ranges.iter().map(|b| (b.as_ptr() as usize, b.len())).collect();
    prefetch_va(&r);
}
/// O `prefetch` por enderecos (inicio, bytes). So faz chamadas ao sistema, nunca le a memoria: uma faixa que ja nao esta
/// mapeada (o GGUF fechou antes do `warm` acabar) so faz a chamada falhar. `true` = as paginas estao na RAM na volta.
#[cfg(windows)]
fn prefetch_va(ranges: &[(usize, usize)]) -> bool {
    #[repr(C)]
    struct Range { va: usize, n: usize }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn PrefetchVirtualMemory(process: isize, n: usize, ranges: *const Range, flags: u32) -> i32;
    }
    let r: Vec<Range> = ranges.iter().map(|&(va, n)| Range { va, n }).collect();
    // SAFETY: `Range` = WIN32_MEMORY_RANGE_ENTRY { PVOID, SIZE_T }; a chamada so le o mapeamento do processo e devolve
    // erro numa faixa invalida.
    // A chamada volta depois das leituras (medido: 10,7 GiB em ~25 s, o ritmo do disco).
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), r.len(), r.as_ptr(), 0) != 0 }
}
/// O mesmo no Linux: `madvise(MADV_WILLNEED)` por faixa, alinhado a pagina, dispara a leitura sem esperar por ela.
/// No Linux o WILLNEED volta antes das leituras: `true` so diz que o pedido foi aceito (o `warm` confere com `mincore`).
#[cfg(target_os = "linux")]
fn prefetch_va(ranges: &[(usize, usize)]) -> bool {
    unsafe extern "C" { fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32; fn mincore(addr: *mut u8, len: usize, vec: *mut u8) -> i32; }
    const MADV_WILLNEED: i32 = 3;
    ranges.iter().all(|&(p, n)| {
        let a = p & !4095;
        let len = p + n - a;
        // SAFETY: WILLNEED so pede leitura antecipada e mincore so le a tabela de paginas; faixa nao mapeada = ENOMEM.
        if unsafe { madvise(a as *mut u8, len, MADV_WILLNEED) } != 0 { return false; }
        // espera as paginas chegarem (ate ~10 s por fatia): o King Engine so confia na tabela depois disto
        let mut v = vec![0u8; len.div_ceil(4096)];
        (0..1000).any(|_| {
            // SAFETY: `v` tem uma entrada por pagina da faixa.
            let ok = unsafe { mincore(a as *mut u8, len, v.as_mut_ptr()) } == 0 && v.iter().all(|&b| b & 1 == 1);
            if !ok { std::thread::sleep(std::time::Duration::from_millis(10)); }
            ok
        })
    })
}
#[cfg(not(any(windows, target_os = "linux")))]
fn prefetch_va(_: &[(usize, usize)]) -> bool { false }

/// RAM fisica disponivel (inclui o cache de paginas que o sistema pode reaproveitar), em bytes.
#[cfg(windows)]
fn avail_ram() -> Option<u64> {
    #[repr(C)]
    struct MemStatus { len: u32, load: u32, total: u64, avail: u64, rest: [u64; 5] }
    unsafe extern "system" { fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32; }
    let mut m = MemStatus { len: std::mem::size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
    // SAFETY: `MemStatus` = MEMORYSTATUSEX (64 B) com dwLength preenchido.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.avail)
}
#[cfg(target_os = "linux")]
fn avail_ram() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k * 1024)
}
#[cfg(not(any(windows, target_os = "linux")))]
fn avail_ram() -> Option<u64> { None }

// ---------------------------------------------------------------- injecao (GPU)

/// Pesos da camada PLE (blk.<il>) na GPU + o estado da conv (9 vetores `nrm` anteriores, por sequencia).
pub struct PleGpu {
    _m: Module, mv: Function, inj: Function, mv_t: Function, inj_t: Function, gate_t: Function, conv_t: Function, hist_t: Function,
    pub(crate) key_w: DevBuf, pub(crate) val_w: DevBuf, pub(crate) nk: DevBuf, pub(crate) nq: DevBuf, pub(crate) nc: DevBuf, pub(crate) conv_w: DevBuf, pub(crate) hist: DevBuf,
    pub(crate) emb: DevBuf, key: DevBuf, value: DevBuf,
    /// Saidas de depuracao do ultimo `step`: gate [4], gated [8192], silu(conv) [8192].
    pub gate: DevBuf, pub gated: DevBuf, pub conv: DevBuf,
    pub(crate) eps: f32,
}

impl PleGpu {
    pub fn new(g: &Gguf, hp: &Qwen4Hparams, il: usize, s: &Stream) -> Res<Self> {
        let nm = |t: &str| format!("blk.{il}.{t}.weight");
        let raw = |name: &str, want: Q, n_in: usize, n_out: usize| -> Res<DevBuf> {
            let (d, ty, sh) = tensor(g, name)?;
            if ty != want || sh != [n_in as u64, n_out as u64] { return Err(format!("{name}: {ty:?} {sh:?}")); }
            upload(s, d).map_err(e)
        };
        let up32 = |name: &str, n: usize| -> Res<DevBuf> {
            let v = f32s(g, name)?;
            if v.len() != n { return Err(format!("{name}: {} elementos, esperado {n}", v.len())); }
            upload(s, &v).map_err(e)
        };
        let m = Module::load(cubin::PLE).map_err(e)?;
        let ch = N_EMBD * HC;
        let this = Self {
            mv: m.function("ple_matvec_bf16").map_err(e)?, inj: m.function("ple_inject").map_err(e)?,
            mv_t: m.function("ple_matvec_bf16_t").map_err(e)?, inj_t: m.function("ple_inject_t").map_err(e)?,
            gate_t: m.function("ple_gate_t").map_err(e)?, conv_t: m.function("ple_conv_t").map_err(e)?, hist_t: m.function("ple_hist_t").map_err(e)?, _m: m,
            key_w: raw(&nm("ple_key"), Q::BF16, PLE_ROW * N_HEADS, ch)?,
            val_w: raw(&nm("ple_value"), Q::BF16, N_EMBD, N_EMBD)?,
            nk: up32(&nm("ple_norm_key"), ch)?, nq: up32(&nm("ple_norm_query"), ch)?, nc: up32(&nm("ple_norm_conv"), ch)?,
            conv_w: up32(&nm("ple_conv1d"), ch * 4)?,   // [kernel=4, 8192] -> c*4+k
            hist: DevBuf::new(9 * ch * 4).map_err(e)?,
            emb: DevBuf::new(N_EMBD * 4).map_err(e)?, key: DevBuf::new(ch * 4).map_err(e)?, value: DevBuf::new(N_EMBD * 4).map_err(e)?,
            gate: DevBuf::new(16).map_err(e)?, gated: DevBuf::new(ch * 4).map_err(e)?, conv: DevBuf::new(ch * 4).map_err(e)?,
            eps: hp.rms_eps,
        };
        if hp.ple_conv_kernel != 4 || hp.ple_ngram_size != 3 { return Err("PLE: kernel/dilatacao != 4/3".into()); }
        this.reset(s)?;
        Ok(this)
    }

    /// Nova sequencia: historico da conv zerado.
    pub fn reset(&self, s: &Stream) -> Res<()> { s.memset(&self.hist, 0).map_err(e) }

    /// Aplica o PLE a `r` (`[4*2048]` f32 na GPU, in-place) para um token; avanca o estado da conv.
    /// `emb` = `ple_embd` do token (`PleTable::gather`).
    pub fn step(&self, s: &Stream, emb: &[f32], r: &DevBuf) -> Res<()> {
        s.copy_htod(&self.emb, emb).map_err(e)?;
        self.step_dev(s, r)
    }

    /// Como `step`, com `self.emb` ja preenchido no dispositivo (caminho do CUDA graph).
    pub fn step_dev(&self, s: &Stream, r: &DevBuf) -> Res<()> {
        let ch = N_EMBD * HC;
        unsafe {
            let (mut w, mut x, mut y, mut n_out) = (self.key_w.ptr, self.emb.ptr, self.key.ptr, ch as i32);
            let mut n_in = (PLE_ROW * N_HEADS) as i32;
            s.launch(self.mv, Launch { grid: ((n_out as u32).div_ceil(8), 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(w), arg!(x), arg!(y), arg!(n_in), arg!(n_out)]).map_err(e)?;
            w = self.val_w.ptr; y = self.value.ptr; n_out = N_EMBD as i32; n_in = (PLE_ROW * N_HEADS) as i32;
            s.launch(self.mv, Launch { grid: ((n_out as u32).div_ceil(8), 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(w), arg!(x), arg!(y), arg!(n_in), arg!(n_out)]).map_err(e)?;
            let (mut rp, mut kp, mut vp, mut nk, mut nq, mut nc, mut cw, mut h, mut go, mut gd, mut co, mut eps) =
                (r.ptr, self.key.ptr, self.value.ptr, self.nk.ptr, self.nq.ptr, self.nc.ptr, self.conv_w.ptr,
                 self.hist.ptr, self.gate.ptr, self.gated.ptr, self.conv.ptr, self.eps);
            s.launch(self.inj, Launch { grid: (HC as u32, 1, 1), block: (512, 1, 1), smem: 0 },
                     &mut [arg!(rp), arg!(kp), arg!(vp), arg!(nk), arg!(nq), arg!(nc), arg!(cw), arg!(h), arg!(go), arg!(gd), arg!(co), arg!(eps)])
                .map_err(e)?;
        }
        Ok(())
    }

    /// `step_dev` para `t` tokens num so passe (F6b): `emb` [t][2048], `r` [t][8192] (cada token com o seu R, em ordem), `key`
    /// [t][8192] e `value` [t][2048] sao scratch.
    pub fn step_t(&self, s: &Stream, r: u64, emb: u64, key: u64, value: u64, t: usize) -> Res<()> {
        let ch = N_EMBD * HC;
        unsafe {
            let (mut w, mut x, mut y, mut n_out, mut n_in) = (self.key_w.ptr, emb, key, ch as i32, (PLE_ROW * N_HEADS) as i32);
            s.launch(self.mv_t, Launch { grid: ((n_out as u32).div_ceil(8), t as u32, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(w), arg!(x), arg!(y), arg!(n_in), arg!(n_out)]).map_err(e)?;
            w = self.val_w.ptr; y = value; n_out = N_EMBD as i32;
            s.launch(self.mv_t, Launch { grid: ((n_out as u32).div_ceil(8), t as u32, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(w), arg!(x), arg!(y), arg!(n_in), arg!(n_out)]).map_err(e)?;
        }
        self.inject_t(s, r, key, value, t)
    }

    /// `inject_t` em paralelo sobre os tokens (mesmo resultado, bit a bit): `g` = scratch de 8 T floats.
    pub fn inject_par(&self, s: &Stream, r: u64, key: u64, value: u64, g: u64, t: usize) -> Res<()> { self.inject_par_h(s, r, key, value, g, t, t) }

    /// `inject_par` com o historico avancado so `nh` <= `t` tokens (a verificacao fora do S6, `forward/fast/verify.rs`: o
    /// estado fica depois da coluna 0 e o `s6_commit` desliza o resto). R, `g` e `value` ficam como em `inject_par`.
    pub fn inject_par_h(&self, s: &Stream, r: u64, key: u64, value: u64, g: u64, t: usize, nh: usize) -> Res<()> {
        let ch = N_EMBD * HC;
        let (mut rp, mut kp, mut vp, mut nk, mut nq, mut gp, mut eps) = (r, key, value, self.nk.ptr, self.nq.ptr, g, self.eps);
        let (mut nc, mut cw, mut h, mut go, mut gd, mut co, mut nt, mut nh) = (self.nc.ptr, self.conv_w.ptr, self.hist.ptr, self.gate.ptr, self.gated.ptr, self.conv.ptr, t as i32, nh as i32);
        // SAFETY: assinaturas em ple.cu (ple_gate_t, ple_conv_t, ple_hist_t); ponteiros de dispositivo vivos.
        unsafe {
            s.launch(self.gate_t, Launch { grid: (HC as u32, t as u32, 1), block: (512, 1, 1), smem: 0 },
                     &mut [arg!(rp), arg!(kp), arg!(vp), arg!(nk), arg!(nq), arg!(gp), arg!(eps)]).map_err(e)?;
            s.launch(self.conv_t, Launch { grid: ((ch / 256) as u32, t as u32, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(rp), arg!(vp), arg!(gp), arg!(nc), arg!(cw), arg!(h), arg!(go), arg!(gd), arg!(co), arg!(nt)]).map_err(e)?;
            s.launch(self.hist_t, Launch { grid: ((ch / 256) as u32, 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(vp), arg!(gp), arg!(nc), arg!(h), arg!(nh)]).map_err(e)?;
        }
        Ok(())
    }

    /// So a injecao de `step_t` (key/value ja calculados, p. ex. pelo GEMM do prefill).
    pub fn inject_t(&self, s: &Stream, r: u64, key: u64, value: u64, t: usize) -> Res<()> {
        unsafe {
            let (mut rp, mut kp, mut vp, mut nk, mut nq, mut nc, mut cw, mut h, mut go, mut gd, mut co, mut eps, mut nt) =
                (r, key, value, self.nk.ptr, self.nq.ptr, self.nc.ptr, self.conv_w.ptr,
                 self.hist.ptr, self.gate.ptr, self.gated.ptr, self.conv.ptr, self.eps, t as i32);
            s.launch(self.inj_t, Launch { grid: (HC as u32, 1, 1), block: (512, 1, 1), smem: 0 },
                     &mut [arg!(rp), arg!(kp), arg!(vp), arg!(nk), arg!(nq), arg!(nc), arg!(cw), arg!(h), arg!(go), arg!(gd), arg!(co), arg!(eps), arg!(nt)])
                .map_err(e)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- saida (CPU)

/// Cabeca: HC_MIX final (`result_norm`) -> `output.weight` Q6_K -> logits -> argmax.
pub struct Head<'a> {
    norm: Vec<f32>, down: &'a [u8], up: &'a [u8], out: &'a [u8], out_ty: Q, n_vocab: usize, eps: f32,
}
impl<'a> Head<'a> {
    pub fn new(g: &'a Gguf, hp: &Qwen4Hparams) -> Res<Self> {
        let (down, dt, ds) = tensor(g, "output_hc_down.weight")?;
        let (up, ut, us) = tensor(g, "output_hc_up.weight")?;
        if dt != Q::Q8_0 || ut != Q::Q8_0 || ds != [8192, 256] || us != [256, 8192] { return Err(format!("output_hc: {dt:?}{ds:?} {ut:?}{us:?}")); }
        let (out, out_ty, os) = tensor(g, "output.weight")?;
        if os[0] as usize != N_EMBD { return Err(format!("output.weight {os:?}")); }
        Ok(Self { norm: f32s(g, "output_hc_norm.weight")?, down, up, out, out_ty, n_vocab: os[1] as usize, eps: hp.rms_eps })
    }

    /// `R` `[4*2048]` -> `c` `[2048]` (= `result_norm`).
    pub fn hc_mix(&self, r: &[f32]) -> Res<Vec<f32>> {
        assert_eq!(r.len(), N_EMBD * HC);
        let mut xn = vec![0f32; r.len()];
        for s in 0..HC {
            let x = &r[s * N_EMBD..(s + 1) * N_EMBD];
            let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            let k = 1.0 / ((ss / N_EMBD as f64) as f32 + self.eps).sqrt();
            for i in 0..N_EMBD { xn[s * N_EMBD + i] = x[i] * k * self.norm[s * N_EMBD + i]; }
        }
        let rb = Q::Q8_0.row_bytes(8192);
        let lo: Vec<f32> = (0..256).map(|i| {
            let v = dot_row(Q::Q8_0, &self.down[i * rb..(i + 1) * rb], &xn).map_err(e)? * 0.25;
            Ok::<f32, String>(v / (1.0 + (-v).exp()))
        }).collect::<Res<_>>()?;
        let rb = Q::Q8_0.row_bytes(256);
        let mut c = vec![0f32; N_EMBD];
        for i in 0..HC * N_EMBD {
            let gate = dot_row(Q::Q8_0, &self.up[i * rb..(i + 1) * rb], &lo).map_err(e)?;
            c[i % N_EMBD] += 0.25 * xn[i] / (1.0 + (-gate).exp());
        }
        Ok(c)
    }

    /// Logits completos (248320), em todas as threads da CPU.
    pub fn logits(&self, c: &[f32]) -> Res<Vec<f32>> {
        let rb = self.out_ty.row_bytes(N_EMBD);
        let mut out = vec![0f32; self.n_vocab];
        let nt = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = self.n_vocab.div_ceil(nt);
        std::thread::scope(|sc| {
            let hs: Vec<_> = out.chunks_mut(chunk).enumerate().map(|(ci, o)| sc.spawn(move || -> Res<()> {
                for (j, y) in o.iter_mut().enumerate() {
                    let r = ci * chunk + j;
                    *y = dot_row(self.out_ty, &self.out[r * rb..(r + 1) * rb], c).map_err(e)?;
                }
                Ok(())
            })).collect();
            hs.into_iter().try_for_each(|h| h.join().map_err(|_| "thread".to_string())?)
        })?;
        Ok(out)
    }
}

/// Menor id entre os maximos (desempate como o golden).
pub fn argmax(l: &[f32]) -> usize {
    l.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, golden, golden_dir, test_model};
    use king_cuda::Device;
    use std::time::Instant;

    fn ids(meta: &str, key: &str) -> Vec<u32> {
        let a = meta.split(&format!("\"{key}\": [")).nth(1).unwrap();
        a[..a.find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect()
    }
    /// top-20 `[(id, logit)]` do passo ("prompt" ou numero).
    fn top(meta: &str, step: &str) -> Vec<(usize, f32)> {
        let a = meta.split(&format!("\"step\": {step},")).nth(1).unwrap();
        let a = a.split("\"top\": [[").nth(1).unwrap();
        let a = &a[..a.find("]]").unwrap()];
        a.split("],").map(|p| {
            let mut it = p.trim().trim_start_matches('[').split(',');
            (it.next().unwrap().trim().parse().unwrap(), it.next().unwrap().trim().parse().unwrap())
        }).collect()
    }
    fn rep(name: &str, got: &[f32], want: &[f32]) {
        let (m, c) = compare(got, want);
        eprintln!("{name:<28} cos {c:.7}  max-abs {m:.3e}");
        assert!(c > 0.9999, "{name}: cos {c}");
    }

    /// `inject_par` (tokens em paralelo) contra `inject_t` (sequencial) com pesos, historico e entradas sinteticos:
    /// R, historico e saidas de depuracao iguais a 1 ulp (a contracao em FMA pode diferir entre os dois kernels). Sem modelo.
    #[test]
    fn ple_inject_par_matches_sequential() {
        let _d = king_cuda::Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut v = |n: usize, a: f32| -> Vec<f32> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a }).collect() };
        let ch = N_EMBD * HC;
        let m = Module::load(cubin::PLE).unwrap();
        let (nk, nq, nc, cw, hist) = (v(ch, 1.0), v(ch, 1.0), v(ch, 1.0), v(ch * 4, 0.5), v(9 * ch, 1.0));
        let mk = |m: &Module| PleGpu {
            mv: m.function("ple_matvec_bf16").unwrap(), inj: m.function("ple_inject").unwrap(), mv_t: m.function("ple_matvec_bf16_t").unwrap(),
            inj_t: m.function("ple_inject_t").unwrap(), gate_t: m.function("ple_gate_t").unwrap(), conv_t: m.function("ple_conv_t").unwrap(),
            hist_t: m.function("ple_hist_t").unwrap(), _m: Module::load(cubin::PLE).unwrap(),
            key_w: DevBuf::new(4).unwrap(), val_w: DevBuf::new(4).unwrap(), nk: upload(&s, &nk).unwrap(), nq: upload(&s, &nq).unwrap(),
            nc: upload(&s, &nc).unwrap(), conv_w: upload(&s, &cw).unwrap(), hist: upload(&s, &hist).unwrap(), emb: DevBuf::new(4).unwrap(),
            key: DevBuf::new(4).unwrap(), value: DevBuf::new(4).unwrap(), gate: DevBuf::new(16).unwrap(), gated: DevBuf::new(ch * 4).unwrap(),
            conv: DevBuf::new(ch * 4).unwrap(), eps: 1e-6 };
        for t in [1usize, 5, 40] {
            let (r, key, value) = (v(t * ch, 2.0), v(t * ch, 2.0), v(t * N_EMBD, 1.5));
            let (a, b) = (mk(&m), mk(&m));
            let (ra, rb, dk, dv, g) = (upload(&s, &r).unwrap(), upload(&s, &r).unwrap(), upload(&s, &key).unwrap(), upload(&s, &value).unwrap(), DevBuf::new(t * 32).unwrap());
            a.inject_t(&s, ra.ptr, dk.ptr, dv.ptr, t).unwrap();
            b.inject_par(&s, rb.ptr, dk.ptr, dv.ptr, g.ptr, t).unwrap();
            for (tag, x, y) in [("R", download(&s, &ra, t * ch).unwrap(), download(&s, &rb, t * ch).unwrap()),
                                ("hist", download(&s, &a.hist, 9 * ch).unwrap(), download(&s, &b.hist, 9 * ch).unwrap()),
                                ("gate", download(&s, &a.gate, 4).unwrap(), download(&s, &b.gate, 4).unwrap()),
                                ("conv", download(&s, &a.conv, ch).unwrap(), download(&s, &b.conv, ch).unwrap())] {
                let (mx, _) = compare(&x, &y);
                let sc = x.iter().fold(0f32, |a, b| a.max(b.abs()));
                eprintln!("ple inject t={t} {tag:<5} max|d| {mx:.3e} (max {sc:.2})");
                assert!(mx <= 1e-6 * sc, "{tag}: max|d| {mx}");
            }
        }
    }

    #[test]
    fn ple_hash_rules() {
        let h = PleHash { mult: vec![3, 5, 7], offsets: (0..16).map(|i| i * 1000).collect(), vocab: vec![101; 16], eos: 9, per_gram: 8, n_gram: 3 };
        // sem predecessores == EOS, EOS, e um EOS em prev1 corta prev2 tambem
        assert_eq!(h.rows(4, &[None, None]), h.rows(4, &[Some(9), Some(9)]));
        assert_eq!(h.rows(4, &[Some(9), Some(2)]), h.rows(4, &[Some(9), Some(9)]));
        assert_ne!(h.rows(4, &[Some(2), Some(2)]), h.rows(4, &[Some(2), Some(3)]));
        // bigrama (cabecas 0..8) nao enxerga prev2
        assert_eq!(h.rows(4, &[Some(2), Some(2)])[..8], h.rows(4, &[Some(2), Some(3)])[..8]);
        let r = h.rows(4, &[Some(2), Some(3)]);
        assert!(r.iter().enumerate().all(|(i, &v)| v / 1000 == i as u64));
    }

    #[test]
    fn ple_and_head_vs_golden() {
        let Some(_) = golden("step_0", "result_output") else { eprintln!("SKIP: sem golden"); return };
        let Some(model) = test_model() else { return };
        let meta = std::fs::read_to_string(format!("{}/meta.json", golden_dir("ref64").unwrap())).unwrap();
        let (prompt, gen_) = (ids(&meta, "prompt_ids"), ids(&meta, "generated_ids"));
        let g = Gguf::open(&model).unwrap();
        let hp = g.hparams().unwrap();
        let (te, hash, table) = (TokenEmbd::new(&g).unwrap(), PleHash::new(&hp).unwrap(), PleTable::new(&g).unwrap());
        let _dev = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let ple = PleGpu::new(&g, &hp, 1, &s).unwrap();
        let rbuf = DevBuf::new(N_EMBD * HC * 4).unwrap();

        // sequencia completa de tokens vistos: prompt, depois generated_ids[0], [1] (passos 0 e 1)
        let seq: Vec<u32> = prompt.iter().chain(&gen_[..2]).copied().collect();
        let np = prompt.len();
        let (mut t_hash, mut t_gather) = (0f64, 0f64);
        let (mut ple_embd, mut gate, mut gated, mut conv) = (vec![], vec![], vec![], vec![]);
        let mut firsts = vec![]; // (step, embd, gate, gated, conv) por passo de decode
        let mut embd_in = vec![]; // model.input_embed / hc_init
        for (t, &tok) in seq.iter().enumerate() {
            let prev: Vec<Option<u32>> = (1..3).map(|s| t.checked_sub(s).map(|i| seq[i])).collect();
            let t0 = Instant::now();
            let rows = hash.rows(tok, &prev);
            let t1 = Instant::now();
            let emb = table.gather(&rows).unwrap();
            let t2 = Instant::now();
            t_hash += (t1 - t0).as_secs_f64(); t_gather += (t2 - t1).as_secs_f64();
            embd_in.extend(te.hc_init(tok).unwrap());

            // R de entrada da camada 1 = saida da camada 0 (l_last-0): prompt em lote, depois 1 linha por passo
            let (step, row) = if t < np { ("step_prompt", t) } else { (if t == np { "step_0" } else { "step_1" }, 0) };
            let r_all = golden(step, "l_last-0").unwrap().data;
            let r = &r_all[row * N_EMBD * HC..(row + 1) * N_EMBD * HC];
            upload_into(&s, &rbuf, r);
            ple.step(&s, &emb, &rbuf).unwrap();
            let (gt, gd, cv) = (download(&s, &ple.gate, 4).unwrap(), download(&s, &ple.gated, 8192).unwrap(), download(&s, &ple.conv, 8192).unwrap());
            if t < np { ple_embd.extend(&emb); gate.extend(&gt); gated.extend(&gd); conv.extend(&cv); }
            else {
                let rn = download(&s, &rbuf, 8192).unwrap();
                let exp: Vec<f32> = (0..8192).map(|i| r[i] + gd[i] + cv[i]).collect();
                rep(&format!("{step} R+gated+conv (self)"), &rn, &exp);
                firsts.push((step, emb, gt, gd, cv));
            }
        }
        let n = (seq.len()) as f64;
        eprintln!("PLE CPU por token, 1a passada (paginas frias do mmap): hash {:.2} us, gather {:.1} us", t_hash / n * 1e6, t_gather / n * 1e6);
        let t0 = Instant::now();
        for (t, &tok) in seq.iter().enumerate() {
            let prev: Vec<Option<u32>> = (1..3).map(|s| t.checked_sub(s).map(|i| seq[i])).collect();
            std::hint::black_box(table.gather(&hash.rows(tok, &prev)).unwrap());
        }
        eprintln!("PLE CPU por token, 2a passada (paginas quentes): hash+gather {:.1} us", t0.elapsed().as_secs_f64() / n * 1e6);

        eprintln!("--- prompt ({np} tokens, estado da conv acumulado token a token)");
        let hc_init = golden("step_prompt", "hc_init").unwrap().data;
        rep("hc_init (prompt)", &embd_in[..np * 8192], &hc_init);
        let ie = golden("step_prompt", "model.input_embed").unwrap().data;
        let e0: Vec<f32> = (0..np).flat_map(|t| embd_in[t * 8192..t * 8192 + 2048].to_vec()).collect();
        rep("model.input_embed (prompt)", &e0, &ie);
        rep("ple_embd (prompt)", &ple_embd, &golden("step_prompt", "ple_embd").unwrap().data);
        rep("ple_gate (prompt)", &gate, &golden("step_prompt", "ple_gate-1").unwrap().data);
        rep("ple_gated_value (prompt)", &gated, &golden("step_prompt", "ple_gated_value-1").unwrap().data);
        rep("ple_conv_out (prompt)", &conv, &golden("step_prompt", "ple_conv_out-1").unwrap().data);
        for (i, (step, emb, gt, gd, cv)) in firsts.iter().enumerate() {
            eprintln!("--- {step} (token {}, conv state vindo de {} tokens)", gen_[i], np + i);
            rep("hc_init", &embd_in[(np + i) * 8192..(np + i + 1) * 8192], &golden(step, "hc_init").unwrap().data);
            rep("ple_embd", emb, &golden(step, "ple_embd").unwrap().data);
            rep("ple_gate", gt, &golden(step, "ple_gate-1").unwrap().data);
            rep("ple_gated_value", gd, &golden(step, "ple_gated_value-1").unwrap().data);
            rep("ple_conv_out", cv, &golden(step, "ple_conv_out-1").unwrap().data);
        }

        // saida: R final (l_last-39) -> result_norm -> logits -> argmax
        let head = Head::new(&g, &hp).unwrap();
        for (step, key) in [("step_prompt", "\"prompt\""), ("step_0", "0"), ("step_1", "1")] {
            let r = golden(step, "l_last-39").unwrap().data;
            let r = &r[r.len() - N_EMBD * HC..];
            let t0 = Instant::now();
            let c = head.hc_mix(r).unwrap();
            let t1 = Instant::now();
            let lg = head.logits(&c).unwrap();
            eprintln!("--- {step}: hc_mix {:.1} ms, logits(248320 linhas Q6_K) {:.0} ms", (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
            let rn = golden(step, "result_norm").unwrap().data;
            rep("result_norm", &c, &rn[rn.len() - N_EMBD..]);
            rep("result_output", &lg, &golden(step, "_logits").map_or_else(|| golden(step, "result_output").unwrap().data, |a| a.data));
            let tp = top(&meta, key);
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
            let mine: Vec<usize> = idx[..20].to_vec();
            let same = mine.iter().zip(&tp).filter(|(a, b)| **a == b.0).count();
            let set = mine.iter().filter(|a| tp.iter().any(|b| b.0 == **a)).count();
            eprintln!("argmax {} (golden {}), top-20: {same}/20 na mesma posicao, {set}/20 como conjunto", argmax(&lg), tp[0].0);
            assert_eq!(argmax(&lg), tp[0].0);
            assert!(set >= 19);
        }
    }

    fn upload_into(s: &Stream, b: &DevBuf, v: &[f32]) { s.copy_htod(b, v).unwrap(); }
}
