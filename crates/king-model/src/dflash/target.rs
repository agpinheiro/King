//! O que o drafter pede do alvo: a linha do `token_embd` da ancora e a cabeca (top-16 + logits crus de ate 8 linhas).
//!
//! `LocalTarget` e a implementacao TEMPORARIA, isolada, enquanto o alvo (fase 1, branch ke-spec) nao expoe as dele:
//! linhas do `token_embd` Q5_K desquantizadas no host e o `output.weight` Q6_K inteiro numa copia propria na GPU
//! (417 MiB, `kernels/dflash_tmphead.cu`). No King de verdade a cabeca e a do alvo, com a triagem dele, e a linha do
//! embedding vem de onde ele ja a guarda.
use super::weights::{repack_q6k, Q6_ROW};
use super::{ck, Res, DM, TOPK};
use king_cuda::{arg, cubin, DevBuf, Function, Launch, Module, PinnedBuf, Stream};
use king_gguf::Gguf;

/// O lado do alvo que o drafter usa. Tudo no stream do chamador, sem sincronizar.
pub trait TargetSide {
    /// Linha `tok` do `token_embd`, f32 [2048], em `dst` (ponteiro de dispositivo).
    fn embed_row(&mut self, s: &Stream, tok: u32, dst: u64) -> Res<()>;
    /// Cabeca do alvo nas `n` (<= 8) linhas de `x` (f32 [n][2048], ja normalizadas pelo drafter): `ids` i32 [n][16] e
    /// `logits` f32 [n][16], os 16 maiores logits crus em ordem decrescente (empate: menor id primeiro).
    fn head_top16(&mut self, s: &Stream, x: u64, n: usize, ids: u64, logits: u64) -> Res<()>;
}

/// Cabeca e embedding locais (temporarios) a partir do GGUF do alvo.
pub struct LocalTarget {
    g: Gguf,
    vocab: usize,
    head: DevBuf,
    lg: DevBuf,
    pv: DevBuf,
    pi: DevBuf,
    row: PinnedBuf,
    _m: Module,
    fh: Vec<Function>,
    fa: Function,
    fb: Function,
}

const G: usize = 256;
/// Blocos do kernel persistente da cabeca: 2 por SM na 3090 (82 SMs; 256 threads x ~128 registradores). So afeta a
/// velocidade: cada bloco anda pelos ladrilhos de 32 linhas em passos de HEAD_GRID.
const HEAD_GRID: u32 = 164;

impl LocalTarget {
    /// Abre o GGUF (`KING_MODEL`) e sobe o `output.weight` re-arrumado.
    pub fn new(gguf: &str, s: &Stream) -> Res<Self> {
        let g = Gguf::open(gguf).map_err(|e| format!("{gguf}: {e:?}"))?;
        let te = g.info("token_embd.weight").ok_or("token_embd ausente")?;
        if te.ty != king_gguf::GgmlType::Q5K || te.shape[0] != DM as u64 { return Err("token_embd: esperava Q5_K [2048]".into()); }
        let vocab = te.shape[1] as usize;
        let t = g.tensor("output.weight").ok_or("output.weight ausente")?;
        if t.info.ty != king_gguf::GgmlType::Q6K || t.info.shape != [DM as u64, vocab as u64] { return Err("output.weight: esperava Q6_K [2048, vocab]".into()); }
        let rp = repack_q6k(t.data, vocab);
        let head = DevBuf::new(rp.len()).map_err(ck)?;
        s.copy_htod(&head, &rp).map_err(ck)?;
        s.sync().map_err(ck)?;
        drop(rp);
        let m = Module::load(cubin::DFLASH_TMPHEAD).map_err(ck)?;
        let mut fh = Vec::new();
        for n in 1..=7 {
            let f = m.function(&format!("tmp_head_n{n}")).map_err(ck)?;
            f.set_max_dynamic_smem((n * DM * 4) as u32).map_err(ck)?;
            fh.push(f);
        }
        let (fa, fb) = (m.function("tmp_topk_a").map_err(ck)?, m.function("tmp_topk_b").map_err(ck)?);
        Ok(Self {
            vocab,
            head,
            lg: DevBuf::new(7 * vocab * 4).map_err(ck)?,
            pv: DevBuf::new(7 * G * TOPK * 4).map_err(ck)?,
            pi: DevBuf::new(7 * G * TOPK * 4).map_err(ck)?,
            row: PinnedBuf::new(DM * 4).map_err(ck)?,
            _m: m,
            fh,
            fa,
            fb,
            g,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    /// Bytes na GPU (cabeca re-arrumada + logits + parciais do top-k).
    pub fn vram(&self) -> usize { self.head.bytes + self.lg.bytes + self.pv.bytes + self.pi.bytes }

    /// A linha do embedding no host (f32), desquantizada do Q5_K.
    pub fn embed_host(&self, tok: u32) -> Res<Vec<f32>> {
        let t = self.g.tensor("token_embd.weight").ok_or("token_embd ausente")?;
        let rb = 1408;
        let src = t.data.get(tok as usize * rb..(tok as usize + 1) * rb).ok_or("token fora do vocabulario")?;
        let mut v = vec![0f32; DM];
        king_quant::dequant_row(king_quant::GgmlType::Q5K, src, &mut v).map_err(|e| format!("{e:?}"))?;
        Ok(v)
    }
}

impl TargetSide for LocalTarget {
    fn embed_row(&mut self, s: &Stream, tok: u32, dst: u64) -> Res<()> {
        // a copia sai da memoria fixada (DMA de verdade); o Dflash sincroniza no fim de cada propose, antes do reuso
        let v = self.embed_host(tok)?;
        let row = unsafe { std::slice::from_raw_parts_mut(self.row.as_ptr() as *mut f32, DM) };
        row.copy_from_slice(&v);
        s.copy_htod_raw(dst, row).map_err(ck)
    }

    fn head_top16(&mut self, s: &Stream, x: u64, n: usize, ids: u64, logits: u64) -> Res<()> {
        assert!((1..=7).contains(&n), "cabeca temporaria: 1..7 linhas");
        let (mut w, mut xx, mut y, mut rows) = (self.head.ptr, x, self.lg.ptr, self.vocab as i32);
        let (mut pv, mut pi, mut v, mut ids, mut lo, mut g) = (self.pv.ptr, self.pi.ptr, self.vocab as i32, ids, logits, G as i32);
        unsafe {
            s.launch(self.fh[n - 1], Launch { grid: (HEAD_GRID.min(self.vocab.div_ceil(32) as u32), 1, 1), block: (256, 1, 1), smem: (n * DM * 4) as u32 },
                     &mut [arg!(w), arg!(xx), arg!(y), arg!(rows)]).map_err(ck)?;
            s.launch(self.fa, Launch { grid: (G as u32, n as u32, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(y), arg!(pv), arg!(pi), arg!(v)]).map_err(ck)?;
            s.launch(self.fb, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(pv), arg!(pi), arg!(ids), arg!(lo), arg!(g)]).map_err(ck)?;
        }
        Ok(())
    }
}

/// Bytes de uma linha Q6_K re-arrumada (para contas de VRAM).
pub const HEAD_ROW_BYTES: usize = Q6_ROW;
