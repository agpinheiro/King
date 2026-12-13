//! Verificacao de T = 2..8 colunas fora do S6 (Fase V, frente V1; docs/fase-v/v1-esqueleto.md). `QR_VPATH=1` faz
//! `Model::verify` (s6.rs) trocar o `s6_run{T}` por uma sequencia de kernels de varias colunas, camada a camada, e o S6
//! continua sendo o passo T = 1 sobre o mesmo estado.
//!
//! Kernels PROVISORIOS: os do prefill (`Model::pf_layer`: MMQ, `gdn_decode_t`, `pf_fa` / `attn.decode_t`, HC, MoE agrupado)
//! chamados com T colunas. As frentes V0a/b/c os trocam, etapa por etapa, pelos de grade cheia; o encanamento em volta (estado
//! compartilhado, contrato do commit, cabeca) e o que esta aqui e nao muda. O criterio de fidelidade e o relaxado (D1): o
//! argmax pode trocar num quase-empate (`QR_VEPS`); `QR_VERIFY_EXACT=1` fica no S6, bit a bit.
//!
//! Contrato com o resto (o mesmo do `s6_run{T}`, para `spec_commit`, `head_in`, `logits_col`, a cabeca triada e o sorteio da
//! GPU serem os de sempre): depois daqui
//! - KV das T posicoes gravado (posicional: o que for rejeitado e regravado pelo proximo passo);
//! - GDN: S e conv DEPOIS DA COLUNA 0; as entradas das colunas 1 .. T - 1 em `pend` (conv cru, beta e decaimento por camada, nrm
//!   da PLE) e o `s6_commit` as aplica (a <= T - 1) com as contas do T = 1;
//! - historico da PLE: depois da coluna 0 (`PleGpu::inject_par_h`); o resto em `pend`;
//! - anel e pools do QSA: gravados pelo `pf_index` para as T colunas; o `s6_ring` (antes) e o commit os devolvem como no S6, e a
//!   entrada do misturador de cada coluna fica em `acc` (`v1_stash_a`) para o `s6_idx` do commit;
//! - `acc`, coluna j, regiao NLAY: a entrada da cabeca (`v1_head_in`), de onde a cabeca triada (`launch_v`) le;
//! - gancho do DFlash2: o `pf_layer` ja grava o anel dele para as T colunas; `hook_cols` nao faz nada depois deste caminho.
//! Sem CUDA graph por largura nesta etapa: os kernels do prefill recebem a posicao e os tamanhos como argumento (um graph
//! congelaria `pos`). Os kernels da V2 leem a posicao de um descritor no dispositivo e entram no graph (docs/fase-v/v1-esqueleto.md).
use super::*;
use super::prefill::Ws;
use super::s6::{LW, OA, NCMAX};
use crate::gdn::{GdnKernels, GdnState, GdnWeights, gdn_decode_t};
use king_cuda::Module;
use std::cell::Cell;

/// Seleciona o caminho novo? `QR_VPATH=1` (padrao desligado ate a V2).
fn vpath_env() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("QR_VPATH").is_ok_and(|v| v == "1"))
}

pub(super) struct VerK {
    _m: Module, gdn_pend: Function, ple_pend: Function, stash: Function, head_in: Function,
    /// Workspace de NCMAX colunas (o do prefill) e o estado GDN de rascunho das colunas 1 .. T - 1.
    ws: Ws, scr: GdnState,
    /// Dentro de `verify_seq` (o `pf_layer` so ve estas pontas nesse caso) e o ultimo `verify` foi por aqui (`hook_cols`).
    on: Cell<bool>, last: Cell<bool>,
    /// `acc` do S6 e o `pend` dele durante o `verify_seq`.
    acc: Cell<u64>, pend: Cell<u64>,
}

impl VerK {
    fn new(s: &Stream, qsa_ctx: Option<usize>) -> Res<Self> {
        let m = Module::load(king_cuda::cubin::VERIFY).map_err(e)?;
        let f = |n: &str| m.function(n).map_err(e);
        Ok(Self { gdn_pend: f("v1_gdn_pend")?, ple_pend: f("v1_ple_pend")?, stash: f("v1_stash_a")?, head_in: f("v1_head_in")?, _m: m,
                  ws: Ws::open(NCMAX, qsa_ctx)?, scr: GdnState::new(s).map_err(e)?,
                  on: Cell::new(false), last: Cell::new(false), acc: Cell::new(0), pend: Cell::new(0) })
    }
    pub(super) fn on(&self) -> bool { self.on.get() }

    /// Camada de atencao `il`: a entrada do misturador de cada coluna (`a` f32 [t][2048]) para o acumulador da coluna.
    pub(super) fn stash_a(&self, s: &Stream, il: usize, a: u64, t: usize) -> Res<()> {
        let (mut dst, mut a) = (self.acc.get() + ((il * LW + OA) * 4) as u64, a);
        // SAFETY: v1_stash_a(float*, const float*): grade t x 256; acc tem NCMAX regioes de CW palavras.
        unsafe { s.launch(self.stash, Launch { grid: (t as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(dst), arg!(a)]).map_err(e) }
    }

    /// GDN da camada `il` (as ponteiras de `gdn_decode_t`): a coluna 0 no estado do modelo; as outras `t - 1` num estado de
    /// rascunho (copia do estado depois da coluna 0), que da as saidas delas; as entradas delas vao para `pend` e o
    /// `s6_commit` refaz o estado real com as aceitas. Estado e saidas como o `gdn_decode_t` de T colunas, a menos de nada: sao
    /// as mesmas contas, so em duas chamadas.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(&self, k: &GdnKernels, s: &Stream, il: usize, w: &GdnWeights, st: &GdnState, c: u64, o: u64, qkvz: u64, ba: u64, y: u64, t: usize) -> Res<()> {
        gdn_decode_t(k, s, w, st, c, o, qkvz, ba, y, 1).map_err(e)?;
        if t < 2 { return Ok(()); }
        s.copy_dtod_raw(self.scr.conv.ptr, st.conv.ptr, st.conv.bytes).map_err(e)?;
        s.copy_dtod_raw(self.scr.s.ptr, st.s.ptr, st.s.bytes).map_err(e)?;
        gdn_decode_t(k, s, w, &self.scr, c + 8192 * 4, o + 4096 * 4, qkvz + 12288 * 4, ba + 64 * 4, y + 4096 * 4, t - 1).map_err(e)?;
        let (mut q, mut b, mut p, mut l) = (qkvz, ba, self.pend.get(), il as i32);
        // SAFETY: v1_gdn_pend(const float*, const float*, float*, int): grade (32, t - 1) x 256; ba ja passou pelo gdn_prep_t.
        unsafe { s.launch(self.gdn_pend, Launch { grid: (32, t as u32 - 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(q), arg!(b), arg!(p), arg!(l)]).map_err(e) }
    }
}

impl Model<'_> {
    /// `QR_VPATH=1` e a verificacao de `n` colunas cabe no caminho novo (nao e a bit a bit, sem imagens no estado).
    pub(super) fn vpath(&self, exact: bool, n: usize) -> bool { vpath_env() && !exact && self.imgs.is_empty() && (2..=NCMAX).contains(&n) }

    /// `QR_VPATH=1` esta ligado e a configuracao deixa (o que o `spec_fits` precisa saber antes de qualquer `verify`).
    pub(super) fn vpath_fits(&self, t: usize) -> bool {
        let Some(fw) = self.fast.as_ref() else { return false };
        let exact = self.verify_exact();
        self.vpath(exact, t) && fw.mk_level() == 2 && self.tokens.len() + t <= self.kv.iter().flatten().next().map_or(0, |k| k.max_ctx)
    }

    /// Registra por onde foi o `verify` que comeca (so o `verify_seq` poe a marca; um `verify` do S6 a tira).
    pub(super) fn vpath_mark(&self, vp: bool) { if !vp && let Some(v) = self.fast.as_ref().and_then(|f| f.vk.get()) { v.last.set(false); } }

    /// O ultimo `verify` foi pelo caminho novo (o gancho do DFlash2 ja foi gravado pelo `pf_layer`).
    pub(super) fn vpath_last(&self) -> bool { self.fast.as_ref().and_then(|f| f.vk.get()).is_some_and(|v| v.last.get()) }

    /// As `n` colunas `toks` nas posicoes `pos ..` (as de `self.tokens`, ja com elas): R das colunas em `rn` (embedding), entrada
    /// da PLE `emb` [n][2048] (do host, com o historico de cada coluna), `acc` / `pend` do S6. Deixa o estado como descrito no
    /// topo do arquivo; os logits e a escolha ficam com a cabeca e o `s6_accept` do chamador.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_seq(&self, toks: &[u32], pos: usize, emb: &[f32], rn: u64, acc: u64, pend: u64, qsa: bool) -> Res<()> {
        let fw = self.fast.as_ref().ok_or("verify_seq: sem caminho rapido")?;
        let (s, n) = (&self.s, toks.len());
        if fw.pf.get().is_none() {
            let k = prefill::PfK::new(self.dev.attr(king_cuda::ATTR_SM_COUNT).map_err(e)? as usize)?;
            let _ = fw.pf.set(k);
            self.vram_mark("modulos do prefill");
        }
        if fw.vk.get().is_none() {
            let max_ctx = self.kv.iter().flatten().next().ok_or("sem KV")?.max_ctx;
            let k = VerK::new(s, qsa.then_some(max_ctx))?;
            let _ = fw.vk.set(k);
            self.vram_mark("workspace da verificacao fora do S6");
        }
        let vk = fw.vk.get().unwrap();
        let w = &vk.ws;
        vk.acc.set(acc);
        vk.pend.set(pend);
        vk.on.set(true);
        vk.last.set(true);
        let r = (|| -> Res<()> {
            s.copy_dtod_raw(w.r(), rn, n * R_LEN * 4).map_err(e)?;
            s.copy_htod(w.pos(), &(pos..pos + n).map(|p| p as u32).collect::<Vec<_>>()).map_err(e)?;
            w.prof_start();
            for il in 0..N_LAYER {
                if il == self.ple_il {
                    // PLE: key/value como GEMM (o peso sai da DRAM uma vez), a injecao em paralelo nas colunas; o historico
                    // so avanca a coluna 0 (`nh` = 1) e o nrm das outras vai para `pend`
                    s.copy_htod(w.ple_in(), emb).map_err(e)?;
                    let (key, value, g) = w.ple_scr();
                    let (pl, ch) = (&self.ple, 4 * N_EMBD);
                    self.sgemm(true, pl.key_w.ptr, N_EMBD, ch, w.ple_in().ptr, N_EMBD, n, N_EMBD, key, ch)?;
                    self.sgemm(true, pl.val_w.ptr, N_EMBD, N_EMBD, w.ple_in().ptr, N_EMBD, n, N_EMBD, value, N_EMBD)?;
                    pl.inject_par_h(s, w.r(), key, value, g, n, 1)?;
                    let (mut v, mut gg, mut nc, mut pp) = (value, g, pl.nc.ptr, pend);
                    // SAFETY: v1_ple_pend(const float*, const float*, const float*, float*): grade (32, n - 1) x 256.
                    unsafe { s.launch(vk.ple_pend, Launch { grid: (32, n as u32 - 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(v), arg!(gg), arg!(nc), arg!(pp)]).map_err(e)?; }
                    self.tick(w, 8)?;
                }
                self.pf_layer(fw, w, il, n, pos, qsa, 0)?;
            }
            self.pf_head(fw, w, n)?;
            self.tick(w, 9)?;
            let (mut a, mut c) = (acc, w.head_in());
            // SAFETY: v1_head_in(u32*, const float*): grade n x 256; acc tem NCMAX regioes de CW palavras.
            unsafe { s.launch(vk.head_in, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(c)]).map_err(e) }
        })();
        vk.on.set(false);
        r
    }

    /// QR_PF_PROF=1: o tempo por etapa (s) das verificacoes fora do S6 desde a ultima chamada (a soma de cada categoria
    /// do `pf_layer`, com sync entre elas, entao o total passa do tempo sem o perfil).
    pub fn vpath_prof(&self) -> Vec<(&'static str, f64)> {
        self.fast.as_ref().and_then(|f| f.vk.get()).and_then(|v| v.ws.prof_take()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    /// Os numeros que `verify.cu` copia de `s6.cu` (enum de layout, PD_NC) e as constantes de `s6.rs` batem.
    #[test]
    fn glue_constants_match_s6() {
        let k = format!("{}/../king-cuda/kernels", env!("CARGO_MANIFEST_DIR"));
        let (s6, v) = (std::fs::read_to_string(format!("{k}/s6.cu")).unwrap(), std::fs::read_to_string(format!("{k}/verify.cu")).unwrap());
        let num = |src: &str, name: &str| -> usize {
            let at = src.find(&format!("{name} = ")).unwrap_or_else(|| panic!("{name}"));
            src[at + name.len() + 3..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
        };
        for n in ["OA", "LZ", "LW"] { assert_eq!(num(&s6, n), num(&v, n), "{n}"); }
        assert_eq!(num(&s6, "OA"), super::OA);
        assert_eq!(num(&s6, "LW"), super::LW);
        assert_eq!(num(&s6, "PD_NC"), num(&v, "PD_NC"));
        assert_eq!(num(&v, "PD_NC"), super::NCMAX);
        for l in ["#define PD_CONV(L, j)", "#define PD_BD(L, j)", "#define PD_PLE(j)"] {
            let line = |src: &str| src.lines().find(|x| x.starts_with(l)).unwrap().to_string();
            assert_eq!(line(&s6), line(&v));
        }
    }
}
