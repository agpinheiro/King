//! O laco especulativo do lado do host, comum ao `king --spec` e ao king-server: a politica (`spec::Policy`), o lookup e o
//! DFlash2 (`dflash`) com o gancho do alvo (`Model::enable_hook`).
//!
//! DFlash2 (KING_DFLASH2=caminho dos pesos):
//! - o alvo escreve a mistura 0 das camadas 20/24/28/32/36 no anel do gancho a cada passo T = 1, em cada coluna verificada
//!   (`Spec::verify` chama `Model::hook_cols`) e no prefill (as ultimas 2048 posicoes);
//! - a ingestao (`Dflash::observe`) e preguicosa: so antes de um `propose`, das posicoes ainda nao vistas (no maximo as
//!   ultimas RING - 8: as colunas rejeitadas de uma verificacao ja sobrescreveram os 7 slots seguintes do anel);
//! - o rascunho e sempre greedy (seletor desligado: top-1 da cabeca por slot), inclusive com amostragem no alvo;
//! - a cabeca e o embedding do drafter sao os do `dflash::target::LocalTarget`: a lista curta do `output.weight` Q6_K
//!   numa copia propria (as linhas mais frequentes + as dos tokens do contexto, `add_hot` antes de cada propose;
//!   `KING_DFLASH2_HEAD=full` volta a cabeca cheia de 417 MiB) e a linha Q5_K do `token_embd` desquantizada no host;
//! - so liga se, depois de carregar, a folga minima (`min_free`, 1,5 GiB por padrao) ainda sobra no meio do maior prefill
//!   (o workspace e alocado a cada prefill); para caber, o bloco do prefill encolhe ate 512; senao descarrega e segue sem ele.
use crate::dflash::target::LocalTarget;
use crate::dflash::{conf_of, Config, Dflash, HookRing, RING};
use crate::forward::Model;
use crate::spec::{k_fit, Cost, Plan, Policy, Src};

type Res<T> = Result<T, String>;

/// Fontes de rascunho (KING_SPEC_SRC).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrcMode { Lookup, Dflash, Both }
impl SrcMode {
    /// `KING_SPEC_SRC=lookup|dflash|both` (padrao: both; sem o DFlash2 carregado, both = lookup).
    pub fn from_env() -> Res<Self> {
        match std::env::var("KING_SPEC_SRC").as_deref() {
            Err(_) | Ok("") | Ok("both") => Ok(SrcMode::Both),
            Ok("lookup") => Ok(SrcMode::Lookup),
            Ok("dflash") => Ok(SrcMode::Dflash),
            Ok(v) => Err(format!("KING_SPEC_SRC={v}: esperava lookup, dflash ou both")),
        }
    }
}

/// O DFlash2 carregado, com o anel do gancho e o lado do alvo.
pub struct Dfl {
    d: Dflash,
    tgt: LocalTarget,
    _ring: HookRing,
    /// posicoes < obs ja ingeridas
    obs: usize,
    /// quantas o ultimo propose ingeriu (para ratear o custo)
    nobs: usize,
    /// tokens < hot ja passaram pelo `add_hot` da cabeca
    hot: usize,
    /// VRAM que a carga consumiu (bytes) e a livre depois
    pub vram: usize,
    pub free: usize,
}

impl Dfl {
    /// Carrega o DFlash2 de KING_DFLASH2 (None sem a variavel ou sem folga) e liga o gancho no alvo. `gguf`: o primeiro
    /// shard do alvo (cabeca e embedding do drafter). Chamar antes do primeiro prefill.
    pub fn load(m: &mut Model, gguf: &str) -> Res<Option<Dfl>> {
        let Some(mut cfg) = Config::from_env() else { return Ok(None) };
        // so o lookup: nem carrega. Um Dfl descartado depois do `enable_hook` deixaria o gancho escrevendo no anel liberado
        if SrcMode::from_env()? == SrcMode::Lookup { return Ok(None); }
        cfg.selector = false;
        let free0 = m.free_vram()?;
        let ring = HookRing::new()?;
        let mut tgt = LocalTarget::from_env(gguf, &m.s)?;
        let mut d = Dflash::load(&cfg, &m.s, &mut tgt, ring.ptr())?;
        d.set_selector(false);
        m.s.sync().map_err(|e| e.to_string())?;
        let free = m.free_vram()?;
        let vram = free0.saturating_sub(free);
        // o workspace do prefill e alocado a cada prefill: a folga tem que sobrar com ele. Se nao sobra, o bloco encolhe ate
        // 512 (prefill ~11 % mais lento) antes de desistir do DFlash2, que vale mais no decode
        let ws = |m: &Model, t: usize| m.prefill_ws_bytes(t).map_or(0, |b| b + (32 << 20));
        let (t0, mut t) = (m.prefill_t(), m.prefill_t());
        while free < crate::min_free() + ws(m, t) && t > 512 { t /= 2; }
        if free < crate::min_free() + ws(m, t) {
            eprintln!("DFlash2: desligado, sobrariam {} MiB livres no prefill em blocos de {t} (precisa de {} MiB; ele ocupa {} MiB)",
                      free.saturating_sub(ws(m, t)) >> 20, crate::min_free() >> 20, vram >> 20);
            return Ok(None);
        }
        if t < t0 {
            m.set_prefill_t(t);
            eprintln!("VRAM: prefill em blocos de {t} colunas em vez de {t0}, para o DFlash2 caber ({} MiB a menos de workspace)", (ws(m, t0) - ws(m, t)) >> 20);
        }
        m.enable_hook(ring.ptr())?;
        let (rows, nst) = tgt.rows();
        eprintln!("DFlash2: {} ({}), {} MiB de VRAM (drafter + anel do gancho + cabeca propria {} MiB: {}), {} MiB livres ({} no maior prefill)",
                  cfg.path, if cfg.int8 { "int8" } else { "bf16" }, vram >> 20, tgt.vram() >> 20,
                  if rows == tgt.vocab() && nst == rows { "cheia".to_string() } else { format!("lista curta de {nst} linhas + quentes") }, free >> 20, free.saturating_sub(ws(m, t)) >> 20);
        Ok(Some(Dfl { d, tgt, _ring: ring, obs: 0, nobs: 0, hot: 0, vram, free }))
    }

    /// O alvo voltou a ter so `n_pos` posicoes (reset, cache de prompt): o contexto do drafter tambem.
    pub fn rewind(&mut self, m: &Model, n_pos: usize) -> Res<()> {
        if self.obs > n_pos { self.d.truncate(&m.s, n_pos)?; self.obs = n_pos; }
        self.hot = self.hot.min(n_pos);
        Ok(())
    }

    /// `k` rascunhos depois do ultimo token de `hist` (o alvo ja processou hist[.. len - 1]).
    /// Com a confianca por slot (`dflash::conf_of` sobre os logits de `Dflash::last_head`).
    pub fn draft(&mut self, m: &Model, hist: &[u32], k: usize) -> Res<(Vec<u32>, Vec<(f32, f32)>)> {
        let pos = hist.len() - 1;
        self.rewind(m, pos)?;
        let from = self.obs.max(pos.saturating_sub(RING - 8));
        self.d.observe(&m.s, from, pos - from)?;
        (self.nobs, self.obs) = (pos - from, pos);
        // os tokens novos do contexto entram na cabeca (lista curta); o propose sincroniza antes do proximo add_hot
        self.tgt.add_hot(&m.s, &hist[self.hot.min(pos + 1)..=pos])?;
        self.hot = pos + 1;
        let ids = self.d.propose(&m.s, &mut self.tgt, hist[pos], pos, k, 0.0)?;
        Ok((ids, self.d.last_head().iter().map(|(_, l)| conf_of(l)).collect()))
    }

    /// Custo do ultimo rascunho (ms): o propose e a ingestao, esta rateada a 8 posicoes (a de um passo normal) para que
    /// a primeira depois de um prompt longo nao assuste a politica.
    pub fn ms(&self) -> f64 {
        let (p, o) = (self.d.propose_ms() as f64, (self.d.cost_ms() - self.d.propose_ms()) as f64);
        p + if self.nobs > 8 { o * 8.0 / self.nobs as f64 } else { o }
    }
}

/// A politica e as fontes.
pub struct Spec {
    pub pol: Policy,
    pub dfl: Option<Dfl>,
    pub mode: SrcMode,
}

impl Spec {
    /// `dfl` ja carregado (ou None). KING_SPEC_SRC escolhe as fontes, KING_SPEC_DFORCE=1 tira o DFlash2 da politica (todo
    /// passo sem lookup longo vira um rascunho dele: para medir a aceitacao crua).
    pub fn new(dfl: Option<Dfl>) -> Res<Spec> {
        let mode = SrcMode::from_env()?;
        if mode == SrcMode::Dflash && dfl.is_none() { return Err("KING_SPEC_SRC=dflash sem o DFlash2 (KING_DFLASH2)".into()); }
        let dfl = if mode == SrcMode::Lookup { None } else { dfl };
        // KING_SPEC_DK: o maior rascunho do DFlash2. Na regra por confianca (padrao) o tamanho e escolhido por passo em
        // {3, 5, 7} ate ele (padrao 7); na regra antiga (KING_SPEC_CONF=0) e o tamanho fixo (padrao 3). 7 para coletar o traco.
        let conf = std::env::var("KING_SPEC_CONF").map_or(true, |v| v != "0");
        let dk = std::env::var("KING_SPEC_DK").ok().and_then(|v| v.parse().ok()).unwrap_or(if conf { 7 } else { 3 });
        let mut pol = Policy::new(Cost::from_env(), dfl.is_some(), dk);
        pol.collect = std::env::var("KING_SPEC_COLLECT").is_ok_and(|v| v == "1");
        pol.lookup = mode != SrcMode::Dflash;
        pol.d_force = std::env::var("KING_SPEC_DFORCE").is_ok_and(|v| v == "1");
        Ok(Spec { pol, dfl, mode })
    }

    /// O alvo voltou a `n_pos` posicoes (reset/restauracao do cache de prompt).
    pub fn rewind(&mut self, m: &Model, n_pos: usize) -> Res<()> { self.dfl.as_mut().map_or(Ok(()), |d| d.rewind(m, n_pos)) }

    /// O passo seguinte: rascunho de no maximo `limit` tokens (0 = T = 1) que cabe numa verificacao.
    pub fn plan(&mut self, m: &Model, hist: &[u32], limit: usize) -> Res<Plan> {
        if limit == 0 || !m.spec_fits(2) { return Ok(Plan::none()); }
        let mut err = None;
        let mut p = {
            let dfl = &mut self.dfl;
            self.pol.plan(hist, &mut |k| {
                let k = k_fit(k.min(limit));
                let Some(d) = dfl.as_mut() else { return (vec![], vec![]) };
                if k == 0 || !m.spec_fits(k + 1) { return (vec![], vec![]); }
                d.draft(m, hist, k).unwrap_or_else(|e| { err = Some(e); (vec![], vec![]) })
            })
        };
        if let Some(e) = err { return Err(e); }
        p.draft.truncate(limit);
        p.draft.truncate(k_fit(p.draft.len()));
        if p.draft.is_empty() || !m.spec_fits(p.draft.len() + 1) { p.draft.clear(); p.src = Src::None; }
        Ok(p)
    }

    /// `Model::verify` do bloco [ultimo, rascunho] e o gancho das colunas.
    pub fn verify(&mut self, m: &mut Model, blk: &[u32], samp: Option<&[crate::sampler::GpuSample]>) -> Res<(Vec<i32>, usize)> {
        let t0 = std::time::Instant::now();
        let r = m.verify(blk, samp)?;
        self.pol.observe_v(blk.len(), t0.elapsed().as_secs_f64() * 1e3);
        // depois do verify: ele fecha antes uma verificacao pendente, e `tokens` passa a ser pos + n
        if self.dfl.is_some() { m.hook_cols(m.tokens.len() - blk.len(), blk.len())?; }
        Ok(r)
    }

    /// Informa a politica: `a` aceitos (ou o que foi usado, se o chamador parou antes).
    pub fn learn(&mut self, p: &Plan, a: usize) {
        // o custo do rascunho tambem quando ele foi feito e o passo ficou no T = 1 (regra por confianca, k = 0)
        let ms = if p.src == Src::Dflash || self.pol.drafted { self.dfl.as_ref().map_or(0.0, |d| d.ms()) } else { 0.0 };
        self.pol.learn(p, a, ms);
    }
}
