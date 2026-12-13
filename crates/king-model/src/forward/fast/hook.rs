//! Gancho do DFlash2 do lado do alvo (kernels/spec_hook.cu): a saida do HC_MIX de atencao (mistura 0) das camadas 20, 24,
//! 28, 32 e 36 em bf16 no anel [2048][5][2048] do `dflash::HookRing`, a cada passo do King Engine (coluna 0), em toda
//! coluna verificada (`Model::hook_cols`, chamado pelo laco especulativo depois do `verify`) e no prefill (as ultimas
//! min(2048, t) posicoes de cada bloco). So existe com `Model::enable_hook` (KING_DFLASH2).
use super::*;

pub(crate) struct HookK { ring: u64, _m: Module, fa: Function, fr: Function, frd: Function }

impl HookK {
    pub(crate) fn new(ring: u64) -> Res<Self> {
        let m = Module::load(king_cuda::cubin::SPEC_HOOK).map_err(e)?;
        let (fa, fr, frd) = (m.function("hook_acc").map_err(e)?, m.function("hook_rows").map_err(e)?, m.function("hook_rows_d").map_err(e)?);
        Ok(HookK { ring, _m: m, fa, fr, frd })
    }

    /// Colunas 0 .. ncol da regiao de acumuladores `acc` (stride `cw` u32), posicoes pos .. pos + ncol.
    pub(crate) fn acc(&self, s: &Stream, acc: u64, cw: usize, ncol: usize, pos: usize) -> Res<()> {
        let (mut a, mut c, mut p, mut r) = (acc, cw as u64, pos as i32, self.ring);
        // SAFETY: hook_acc(const u32*, u64, int, u16*): grade (ncol, 5) x 256; as regioes existem (ncol <= colunas alocadas).
        unsafe { s.launch(self.fa, Launch { grid: (ncol as u32, 5, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(c), arg!(p), arg!(r)]).map_err(e) }
    }

    /// Prefill: `a` f32 [t][2048] (linha i = posicao pos0 + i) da camada de indice `l` em HOOK_LAYERS; so as ultimas
    /// min(2048, t) linhas (as outras cairiam nos mesmos slots).
    pub(crate) fn rows(&self, s: &Stream, a: u64, t: usize, pos0: usize, l: usize) -> Res<()> {
        let from = t.saturating_sub(2048);
        let (mut x, mut f, mut p, mut ll, mut r) = (a, from as i32, pos0 as i32, l as i32, self.ring);
        // SAFETY: hook_rows(const float*, int, int, int, u16*): grade (t - from) x 256, linhas dentro de `a`.
        unsafe { s.launch(self.fr, Launch { grid: ((t - from) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(x), arg!(f), arg!(p), arg!(ll), arg!(r)]).map_err(e) }
    }
}

impl HookK {
    /// `rows` com a posicao da coluna 0 em `posp[0]` (no dispositivo; a verificacao fora do S6 roda num CUDA graph).
    pub(crate) fn rows_d(&self, s: &Stream, a: u64, t: usize, posp: u64, l: usize) -> Res<()> {
        let from = t.saturating_sub(2048);
        let (mut x, mut f, mut p, mut ll, mut r) = (a, from as i32, posp, l as i32, self.ring);
        // SAFETY: hook_rows_d(const float*, int, const unsigned*, int, u16*): grade (t - from) x 256.
        unsafe { s.launch(self.frd, Launch { grid: ((t - from) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(x), arg!(f), arg!(p), arg!(ll), arg!(r)]).map_err(e) }
    }
}

impl Model<'_> {
    /// Liga o gancho: o alvo passa a escrever o anel `ring` (ponteiro de dispositivo, `dflash::HOOK_BYTES`). So com o King
    /// Engine (o caminho do graph nao tem os acumuladores por camada).
    pub fn enable_hook(&mut self, ring: u64) -> Res<()> {
        if self.fast.as_ref().is_none_or(|f| f.mk_level() != 2) { return Err("gancho do DFlash2: so com o King Engine".into()); }
        self.hook = Some(HookK::new(ring)?);
        Ok(())
    }

    /// O gancho das `n` colunas da ultima verificacao (posicoes pos .. pos + n): os acumuladores das colunas ficam vivos ate
    /// o proximo lancamento, entao vale chamar logo depois do `verify` (no mesmo stream).
    pub fn hook_cols(&self, pos: usize, n: usize) -> Res<()> {
        let Some(h) = self.hook.as_ref() else { return Ok(()) };
        if self.vpath_last() { return Ok(()); }   // verify.rs: o `pf_layer` ja gravou o anel das colunas
        let k = self.fast.as_ref().and_then(|f| f.s6.get()).ok_or("gancho: sem King Engine")?;
        h.acc(&self.s, k.acc_ptr(), s6::CW, n, pos)
    }
}
