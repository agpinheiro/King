//! O sampling na GPU (`crate::sampler`) dentro do passo: no King Engine ele entra no lugar do argmax.
use super::*;
use crate::sampler::GpuSample;
use crate::sampler::GpuSampler;

impl Model<'_> {
    /// Enfileira o sampling sobre `b.logits`; o id (ou -1) fica em `b.tok`.
    pub(super) fn enqueue_sample(&self, gs: &GpuSample, posp: u64) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("sampling na GPU so no caminho rapido")?;
        if fw.samp.get().is_none() { let k = GpuSampler::new(&self.s)?; let _ = fw.samp.set(k); }
        fw.samp.get().unwrap().enqueue(&self.s, &self.b.logits, &self.b.tok, posp, gs)
    }

    /// Sorteia o proximo token dos logits atuais (os do prefill ou do ultimo `decode`). `None` = candidatos demais para
    /// a GPU: os logits (ja penalizados) estao em `b.logits` para o sampling do host (`logits_into`).
    pub fn sample_logits(&mut self, gs: &GpuSample) -> Res<Option<u32>> {
        self.head_fresh()?;
        self.enqueue_sample(gs, 0)?;
        let mut id = [0i32];
        self.s.copy_dtoh(&mut id, &self.b.tok).map_err(e)?;
        self.s.sync().map_err(e)?;
        Ok((id[0] >= 0).then_some(id[0] as u32))
    }

    /// Um passo de decode com o sampling na GPU: no King Engine o sorteio entra no lugar do argmax do mesmo passo (um
    /// sync so); no graph vai depois dele. `None` como em `sample_logits`.
    pub fn decode_sample(&mut self, tok: u32, gs: &GpuSample) -> Res<Option<u32>> {
        if self.fast.as_ref().is_some_and(|f| f.mk == 2) {
            let id = self.decode_s6(tok, None, Some(gs))?;
            return Ok((id != u32::MAX).then_some(id));
        }
        self.decode(tok)?;
        self.sample_logits(gs)
    }

    /// Candidatos do ultimo sorteio na GPU (diagnostico).
    pub fn sample_candidates(&self) -> Res<(u32, u32)> {
        self.fast.as_ref().and_then(|f| f.samp.get()).map_or(Ok((0, 0)), |k| k.last_candidates(&self.s))
    }
}
