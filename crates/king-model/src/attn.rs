//! Parte nao-matmul de uma camada de atencao completa (il = 3, 7, ..., 39), decode de 1 token:
//! q-norm/k-norm, IMROPE, append no KV cache, atencao causal densa e gate sigmoid.
//! Os matmuls (attn_q/k/v/output, indexer) sao de outro modulo; aqui entram suas saidas.
//!
//! QSA: ate ~2048 tokens o indexer escolhe todas as celulas, ou seja, atencao causal densa
//! (conferido no dump: `indexer_sel` tem exatamente pos+1 zeros). So a fase F5 implementa o indexer.
use king_cuda::{DevBuf, Function, Launch, Module, Result, Stream, arg, cubin};

pub const HEAD_DIM: usize = 256;
pub const N_HEAD: usize = 16;
pub const N_KV: usize = 2;
pub const ROPE_BASE: f32 = 1e7;
pub const RMS_EPS: f32 = 1e-6;
/// Maximo de celulas por chamada de `decode` (scores em smem dinamica: 96 KiB + ~1 KiB estatica, abaixo dos 99 KiB do sm_86).
pub const MAX_CELLS: usize = 24576;

/// Tipo do KV cache: f16 (padrao, como o golden) ou q4_0 (`kernels/kvq4.cuh`: blocos do ggml, nibbles e escalas em
/// regioes separadas) com rotacao de Hadamard. `QR_KV=q4_0` (ou `king --kv q4_0`) escolhe; `QR_KV_ROT=0` desliga a rotacao.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KvType { F16, Q4_0 }
impl KvType {
    pub fn from_env() -> std::result::Result<Self, String> {
        match std::env::var("QR_KV").as_deref() {
            Err(_) | Ok("f16") => Ok(KvType::F16),
            Ok("q4_0") => Ok(KvType::Q4_0),
            Ok(v) => Err(format!("QR_KV={v}: esperado f16 ou q4_0")),
        }
    }
    /// Bytes de uma cabeca kv numa celula (K ou V): 256 f16, ou 8 blocos q4_0 de 18 B.
    pub fn cell_bytes(self) -> usize { match self { KvType::F16 => HEAD_DIM * 2, KvType::Q4_0 => HEAD_DIM / 32 * 18 } }
    /// Bytes de KV (K e V, 2 cabecas) por token e camada de atencao.
    pub fn token_bytes(self) -> usize { 2 * N_KV * self.cell_bytes() }
}

/// K e V de uma camada: f16 `[kv_head][cell][256]`; q4_0 `[kv_head][cell][128 B]` de nibbles e depois `[kv_head][cell][8 f16]`.
pub struct KvCache { pub k: DevBuf, pub v: DevBuf, pub max_ctx: usize, pub ty: KvType, pub rot: bool }
impl KvCache {
    pub fn new(max_ctx: usize, ty: KvType) -> Result<Self> {
        let n = N_KV * max_ctx * ty.cell_bytes();
        let (k, v) = (DevBuf::new(n)?, DevBuf::new(n)?);
        Ok(Self { k, v, max_ctx, ty, rot: ty == KvType::Q4_0 && std::env::var("QR_KV_ROT").map_or(true, |v| v != "0") })
    }
    /// Modo dos kernels: 0 f16, 1 q4_0, 3 q4_0 com rotacao.
    pub fn kvm(&self) -> i32 { match self.ty { KvType::F16 => 0, KvType::Q4_0 => 1 | (self.rot as i32) << 1 } }
}

/// Saidas intermediarias de `prep` (f32, para conferir contra o golden).
pub struct PrepOut { pub q_normed: DevBuf, pub q_rope: DevBuf, pub k_normed: DevBuf }
impl PrepOut {
    pub fn new() -> Result<Self> {
        Ok(Self { q_normed: DevBuf::new(N_HEAD * HEAD_DIM * 4)?, q_rope: DevBuf::new(N_HEAD * HEAD_DIM * 4)?,
                  k_normed: DevBuf::new(N_KV * HEAD_DIM * 4)? })
    }
}

pub struct Attn { _m: Module, prep: Function, decode: Function, prep_t: Function, decode_t: Function, emu: i32 }
impl Attn {
    pub fn new() -> Result<Self> {
        let m = Module::load(cubin::ATTN)?;
        let (prep, decode) = (m.function("attn_prep")?, m.function("attn_decode")?);
        let (prep_t, decode_t) = (m.function("attn_prep_t")?, m.function("attn_decode_t")?);
        for f in [&decode, &decode_t] { f.set_max_dynamic_smem((MAX_CELLS * 4) as u32)?; }
        Ok(Self { _m: m, prep, decode, prep_t, decode_t, emu: std::env::var("QR_Q8_1").is_ok_and(|v| v == "1") as i32 })
    }

    /// q-norm/k-norm + IMROPE de texto (posicao `pos`) + escrita de K (pos. rope) e V na celula `pos`.
    /// `qfull` [8192] = saida de attn_q (por cabeca q[256] | gate[256]); `k`,`v` [512] = saidas de attn_k/attn_v;
    /// `qw`,`kw` [256] f32 = attn_q_norm / attn_k_norm.
    pub fn prep(&self, s: &Stream, qfull: &DevBuf, k: &DevBuf, v: &DevBuf, qw: &DevBuf, kw: &DevBuf,
                pos: usize, kv: &KvCache, out: &PrepOut) -> Result<()> {
        assert!(pos < kv.max_ctx, "pos {pos} fora do cache");
        self.prep_ptrs(s, qfull.ptr, k.ptr, v.ptr, qw, kw, pos, 0, kv, out)
    }

    /// Como `prep`, com `qfull`/`k`/`v` por ponteiro e a posicao opcionalmente lida de `pos_dev` (u32 no dispositivo; 0 = usa `pos`).
    pub fn prep_ptrs(&self, s: &Stream, qfull: u64, k: u64, v: u64, qw: &DevBuf, kw: &DevBuf,
                     pos: usize, pos_dev: u64, kv: &KvCache, out: &PrepOut) -> Result<()> {
        let (mut qf, mut kp, mut vp, mut qwp, mut kwp) = (qfull, k, v, qw.ptr, kw.ptr);
        let (mut p, mut base, mut eps, mut mc) = (pos as u32, ROPE_BASE, RMS_EPS, kv.max_ctx as u32);
        let (mut kc, mut vc, mut qn, mut qr, mut kn, mut pd) = (kv.k.ptr, kv.v.ptr, out.q_normed.ptr, out.q_rope.ptr, out.k_normed.ptr, pos_dev);
        let mut kvm = kv.kvm();
        unsafe {
            s.launch(self.prep, Launch { grid: ((N_HEAD + 2 * N_KV) as u32, 1, 1), block: (256, 1, 1), smem: 0 },
                &mut [arg!(qf), arg!(kp), arg!(vp), arg!(qwp), arg!(kwp), arg!(p), arg!(base), arg!(eps),
                      arg!(kc), arg!(vc), arg!(mc), arg!(qn), arg!(qr), arg!(kn), arg!(pd), arg!(kvm)])
        }
    }

    /// Atencao causal sobre as celulas `0..n` (inclui a atual), scale 1/sqrt(256), depois gate sigmoid.
    /// `q` [16*256] = `PrepOut::q_rope`; `qfull` fornece o gate. Escreve `pregate` e `gated` [4096] f32.
    pub fn decode(&self, s: &Stream, q: &DevBuf, qfull: &DevBuf, kv: &KvCache, n: usize,
                  pregate: &DevBuf, gated: &DevBuf) -> Result<()> {
        assert!(n >= 1 && n <= kv.max_ctx && n <= MAX_CELLS);
        self.decode_ptrs(s, q.ptr, qfull.ptr, kv, n, 0, pregate.ptr, gated.ptr)
    }

    /// Como `decode`, por ponteiros. Com `pos_dev` != 0 o kernel usa `n = *pos_dev + 1` e a smem e a do maximo (`MAX_CELLS`).
    pub fn decode_ptrs(&self, s: &Stream, q: u64, qfull: u64, kv: &KvCache, n: usize, pos_dev: u64,
                       pregate: u64, gated: u64) -> Result<()> {
        let (mut qp, mut qf, mut kc, mut vc) = (q, qfull, kv.k.ptr, kv.v.ptr);
        let (mut mc, mut nn, mut sc) = (kv.max_ctx as u32, n as u32, 1.0 / (HEAD_DIM as f32).sqrt());
        let (mut pg, mut gt, mut emu, mut pd, mut kvm) = (pregate, gated, self.emu, pos_dev, kv.kvm());
        let smem = if pos_dev != 0 { MAX_CELLS * 4 } else { n * 4 };
        unsafe {
            s.launch(self.decode, Launch { grid: (N_HEAD as u32, 1, 1), block: (256, 1, 1), smem: smem as u32 },
                &mut [arg!(qp), arg!(qf), arg!(kc), arg!(vc), arg!(mc), arg!(nn), arg!(sc), arg!(pg), arg!(gt), arg!(emu), arg!(pd), arg!(kvm)])
        }
    }

    /// `prep` de `t` tokens (F6b): `qkv` [t][9216] (q 8192 | k 512 | v 512), posicoes em `posp[t]`; `out` com q_normed/q_rope
    /// [t][4096] e k_normed [t][512] em sequencia (ponteiros dados). Os K/V de cada token vao para o cache na sua posicao.
    /// `rp`: posicoes do rope [t][4] (t, y, x, 0) com imagens (M-RoPE), ou 0 (a celula - `g_rdel`).
    #[allow(clippy::too_many_arguments)]
    pub fn prep_t(&self, s: &Stream, qkv: u64, qw: &DevBuf, kw: &DevBuf, posp: u64, kv: &KvCache, qn: u64, qr: u64, kn: u64, t: usize, rp: u64) -> Result<()> {
        let mut rp = rp;
        let (mut x, mut qwp, mut kwp, mut base, mut eps, mut mc) = (qkv, qw.ptr, kw.ptr, ROPE_BASE, RMS_EPS, kv.max_ctx as u32);
        let (mut kc, mut vc, mut qn, mut qr, mut kn, mut pd, mut kvm) = (kv.k.ptr, kv.v.ptr, qn, qr, kn, posp, kv.kvm());
        unsafe {
            s.launch(self.prep_t, Launch { grid: ((N_HEAD + 2 * N_KV) as u32, t as u32, 1), block: (256, 1, 1), smem: 0 },
                &mut [arg!(x), arg!(qwp), arg!(kwp), arg!(base), arg!(eps), arg!(kc), arg!(vc), arg!(mc), arg!(qn), arg!(qr), arg!(kn), arg!(pd), arg!(kvm), arg!(rp)])
        }
    }

    /// Endereco do `g_rdel` do modulo (u32: o rope do decode usa a celula - g_rdel; imagens antes encurtam o texto).
    pub fn rdel_ptr(&self) -> Result<u64> { Ok(self._m.global("g_rdel")?.0) }

    /// `decode` de `t` tokens (F6b), cada um sobre as celulas `0..=posp[t]` (o K/V dos anteriores do lote ja esta no cache).
    pub fn decode_t(&self, s: &Stream, q: u64, qkv: u64, kv: &KvCache, posp: u64, pregate: u64, gated: u64, t: usize) -> Result<()> {
        let (mut qp, mut qf, mut kc, mut vc) = (q, qkv, kv.k.ptr, kv.v.ptr);
        let (mut mc, mut sc) = (kv.max_ctx as u32, 1.0 / (HEAD_DIM as f32).sqrt());
        let (mut pg, mut gt, mut emu, mut pd, mut kvm) = (pregate, gated, self.emu, posp, kv.kvm());
        unsafe {
            s.launch(self.decode_t, Launch { grid: (N_HEAD as u32, t as u32, 1), block: (256, 1, 1), smem: (MAX_CELLS * 4) as u32 },
                &mut [arg!(qp), arg!(qf), arg!(kc), arg!(vc), arg!(mc), arg!(sc), arg!(pg), arg!(gt), arg!(emu), arg!(pd), arg!(kvm)])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, golden, test_model, upload};
    use king_cuda::Device;

    fn f16_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
        let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
        if s == 1 { -v } else { v }
    }

    /// Walsh-Hadamard ortonormal em ordem natural (Sylvester), a referencia da rotacao dos kernels.
    fn fwht(v: &mut [f32]) {
        let n = v.len();
        let mut h = 1;
        while h < n {
            for i in (0..n).step_by(2 * h) { for j in i..i + h { let (a, b) = (v[j], v[j + h]); v[j] = a + b; v[j + h] = a - b; } }
            h *= 2;
        }
        v.iter_mut().for_each(|x| *x /= (n as f32).sqrt());
    }

    /// Le a celula `pos` (de volta para f32, na base original): [2][256]. q4_0: nibbles e escalas (kvq4.cuh) e, com
    /// rotacao, desfaz H 256 (K) ou H 64 por bloco (V); H e simetrica e ortonormal.
    fn read_cell(s: &Stream, b: &DevBuf, kv: &KvCache, pos: usize) -> Vec<f32> {
        if kv.ty == KvType::Q4_0 {
            let mc = kv.max_ctx;
            let mut raw = vec![0u8; N_KV * mc * kv.ty.cell_bytes()];
            s.copy_dtoh(&mut raw, b).unwrap();
            s.sync().unwrap();
            let mut out = vec![0f32; N_KV * HEAD_DIM];
            for h in 0..N_KV {
                let (nib, sc) = (&raw[(h * mc + pos) * 128..][..128], 2 * mc * 128 + (h * mc + pos) * 16);
                let o = &mut out[h * HEAD_DIM..][..HEAD_DIM];
                for blk in 0..8 {
                    let d = f16_to_f32(u16::from_le_bytes([raw[sc + 2 * blk], raw[sc + 2 * blk + 1]]));
                    for j in 0..16 {
                        let q = nib[16 * blk + j];
                        o[32 * blk + j] = ((q & 15) as f32 - 8.0) * d;
                        o[32 * blk + j + 16] = ((q >> 4) as f32 - 8.0) * d;
                    }
                }
                if kv.rot { if std::ptr::eq(b, &kv.k) { fwht(o) } else { o.chunks_mut(64).for_each(fwht) } }
            }
            return out;
        }
        let mut raw = vec![0u16; N_KV * kv.max_ctx * HEAD_DIM];
        s.copy_dtoh(&mut raw, b).unwrap();
        s.sync().unwrap();
        (0..N_KV).flat_map(|h| (0..HEAD_DIM).map(move |d| (h, d)))
            .map(|(h, d)| f16_to_f32(raw[(h * kv.max_ctx + pos) * HEAD_DIM + d])).collect()
    }

    fn weight(g: &king_gguf::Gguf, name: &str) -> Vec<f32> {
        let t = g.tensor(name).unwrap_or_else(|| panic!("sem {name}"));
        assert_eq!(t.data.len(), HEAD_DIM * 4, "{name} nao e f32[256]");
        t.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// Contra o golden (KV f16 do llama.cpp). q4_0: o cache e a atencao so batem ate o erro de quantizacao (cos > 0,99).
    fn check(il: usize, ty: KvType, rot: bool) {
        if golden("step_prompt", &format!("Qcur_full-{il}")).is_none() { eprintln!("SKIP: sem golden"); return; }
        let _dev = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let Some(model) = test_model() else { return };
        let g = king_gguf::Gguf::open(&model).unwrap();
        let (qw, kw) = (weight(&g, &format!("blk.{il}.attn_q_norm.weight")), weight(&g, &format!("blk.{il}.attn_k_norm.weight")));
        let (dqw, dkw) = (upload(&s, &qw).unwrap(), upload(&s, &kw).unwrap());
        let at = Attn::new().unwrap();
        let mut kv = KvCache::new(64, ty).unwrap();
        kv.rot = rot;
        // sem rotacao os outliers do K (il 39) derrubam o cos da celula para ~0,989: o motivo da rotacao
        let (tc, ta) = if ty == KvType::F16 { (0.9999, 0.999) } else if rot { (0.99, 0.99) } else { (0.98, 0.98) };
        let out = PrepOut::new().unwrap();
        let gt = |step: &str, name: &str| {
            let (n, suf) = name.split_once('#').map_or((name, String::new()), |(n, _)| (n, "#2".into()));
            golden(step, &format!("{n}-{il}{suf}")).unwrap_or_else(|| panic!("ref64/{step}/{n}-{il}{suf}")).data
        };

        // Prompt: 55 celulas, reconstruidas pelo nosso prep a partir de Qcur_full/Kcur/Vcur (cruas) do golden.
        let (qf, kr, vr) = (gt("step_prompt", "Qcur_full"), gt("step_prompt", "Kcur"), gt("step_prompt", "Vcur"));
        let kgold = gt("step_prompt", "Kcur#2");
        let np = 55;
        for p in 0..np {
            let (a, b, c) = (upload(&s, &qf[p * 8192..][..8192]).unwrap(), upload(&s, &kr[p * 512..][..512]).unwrap(), upload(&s, &vr[p * 512..][..512]).unwrap());
            at.prep(&s, &a, &b, &c, &dqw, &dkw, p, &kv, &out).unwrap();
            s.sync().unwrap();
        }
        let vgold = gt("step_prompt", "Vcur#2");
        for p in [0, 1, 27, 54] {
            let kc = read_cell(&s, &kv.k, &kv, p);
            let want: Vec<f32> = kgold[p * 512..][..512].to_vec();
            let (m, c) = compare(&kc, &want);
            let (mv, cv) = compare(&read_cell(&s, &kv.v, &kv, p), &vgold[p * 512..][..512]);
            eprintln!("il={il} {ty:?} rot={rot} prompt pos {p:2}: K cache max {m:.2e} cos {c:.6} | V cache max {mv:.2e} cos {cv:.6}");
            assert!(c > tc && cv > tc);
        }

        // Decode: step_0 (pos 55, n=56) e step_1 (pos 56, n=57; o cache ja tem o K/V do step_0 nosso).
        for (si, step) in ["step_0", "step_1"].iter().enumerate() {
            let pos = np + si;
            let (a, b, c) = (upload(&s, &gt(step, "Qcur_full")).unwrap(), upload(&s, &gt(step, "Kcur")).unwrap(), upload(&s, &gt(step, "Vcur")).unwrap());
            at.prep(&s, &a, &b, &c, &dqw, &dkw, pos, &kv, &out).unwrap();
            let (pre, gated) = (DevBuf::new(4096 * 4).unwrap(), DevBuf::new(4096 * 4).unwrap());
            at.decode(&s, &out.q_rope, &a, &kv, pos + 1, &pre, &gated).unwrap();
            s.sync().unwrap();
            let r = [
                ("Qcur_normed", compare(&download(&s, &out.q_normed, 4096).unwrap(), &gt(step, "Qcur_normed"))),
                ("Qcur (rope)", compare(&download(&s, &out.q_rope, 4096).unwrap(), &gt(step, "Qcur"))),
                ("Kcur_normed", compare(&download(&s, &out.k_normed, 512).unwrap(), &gt(step, "Kcur_normed"))),
                ("Kcur (rope, cache)", compare(&read_cell(&s, &kv.k, &kv, pos), &gt(step, "Kcur#2"))),
                ("V (cache)", compare(&read_cell(&s, &kv.v, &kv, pos), &gt(step, "Vcur#2"))),
                ("attn_pregate", compare(&download(&s, &pre, 4096).unwrap(), &gt(step, "attn_pregate"))),
                ("attn_gated", compare(&download(&s, &gated, 4096).unwrap(), &gt(step, "attn_gated"))),
            ];
            for (n, (m, c)) in &r { eprintln!("il={il} {ty:?} rot={rot} {step} {n:20} max-abs {m:.3e}  cos {c:.7}"); }
            // com rotacao o q_rope sai na base rodada: so as saidas que nao dependem da base entram
            assert!(r.iter().filter(|(n, _)| !(rot && *n == "Qcur (rope)")).all(|(_, (_, c))| *c > ta), "cos baixo");
        }
    }

    #[test]
    fn attn_layer_3() { check(3, KvType::F16, false); }
    #[test]
    fn attn_layer_39() { check(39, KvType::F16, false); }
    #[test]
    fn attn_layer_3_q4_0() { check(3, KvType::Q4_0, true); check(3, KvType::Q4_0, false); }
    #[test]
    fn attn_layer_39_q4_0() { check(39, KvType::Q4_0, true); check(39, KvType::Q4_0, false); }

    /// QSA e no-op aqui: o mask do indexer deixa passar exatamente as celulas 0..=pos.
    #[test]
    fn indexer_is_dense_below_2048() {
        let Some(_) = golden("step_prompt", "indexer_sel-3") else { eprintln!("SKIP: sem golden"); return };
        for il in [3, 39] {
            for (step, n) in [("step_0", 56), ("step_1", 57)] {
                let sel = golden(step, &format!("indexer_sel-{il}")).unwrap().data;
                let open: Vec<usize> = (0..sel.len()).filter(|&i| sel[i] == 0.0).collect();
                assert_eq!(open, (0..n).collect::<Vec<_>>(), "il={il} {step}");
            }
            let sp = golden("step_prompt", &format!("indexer_sel-{il}")).unwrap();
            let w = sp.shape[1];
            for r in 0..sp.shape[0] {
                let open: Vec<usize> = (0..w).filter(|&i| sp.data[r * w + i] == 0.0).collect();
                assert_eq!(open, (0..=r).collect::<Vec<_>>(), "il={il} prompt linha {r}");
            }
        }
    }
}
