//! Decodificacao especulativa (docs/mtp-plan.md, Fase 1: resultado): rascunhadores e a politica que escolhe k.
//!
//! O laco (no `king --spec` e no king-server) e sempre o mesmo:
//! 1. a politica olha o historico e escolhe a fonte e k (0 = passo T = 1); antes, resolve contra os tokens emitidos as
//!    continuacoes que propos (ou teria proposto) nos passos anteriores e aprende delas;
//! 2. `Model::verify([ultimo, d1 .. dk])` da os ids das k + 1 colunas e quantos rascunhos o `s6_accept` aceitou (a);
//! 3. o chamador emite os ids 0 ..= a (ou para antes, num stop), faz `spec_commit(c)` e informa a politica (`learn`).
//!
//! Nada aqui toca a GPU: o lookup e a politica sao do host. O DFlash2 entra pelo `Drafter` do king-server/exemplo.
use std::collections::HashMap;

/// Colunas por verificacao que o King Engine tem (s6.cu: s6_run{2,3,4,6,8}): k = T - 1 em {1, 2, 3, 5, 7}.
pub const KS: [usize; 5] = [1, 2, 3, 5, 7];
/// Maior rascunho.
pub const KMAX: usize = 7;

/// O maior k de `KS` que nao passa de `k` (0 se k = 0).
pub fn k_fit(k: usize) -> usize { KS.iter().copied().filter(|&x| x <= k).max().unwrap_or(0) }

/// Uma fonte de rascunho: ate `k` tokens que continuariam `hist` (o historico inteiro, o ultimo token incluso).
pub trait Drafter {
    fn draft(&mut self, hist: &[u32], k: usize) -> Vec<u32>;
}

/// Tamanhos de sufixo indexados: os limites dos baldes da politica (`BUCKETS`). O casamento informado e o maior deles
/// que casa, o que da o mesmo balde que o casamento exato; indexar so esses 7 em vez de 1..=32 deixa o indice de um
/// prompt de 29k tokens em poucos ms (antes ~100 ms no primeiro passo).
const LENS: [usize; 7] = BUCKETS;
const NMAX: usize = LENS[LENS.len() - 1];

/// Hash sem mistura para chaves que ja sao hashes (FNV); o `SipHash` padrao custava mais que o resto do indice.
#[derive(Default, Clone, Copy)]
struct IdHash(u64);
impl std::hash::Hasher for IdHash {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, b: &[u8]) { for &x in b { self.0 = (self.0 ^ x as u64).wrapping_mul(0x100000001b3); } }
    fn write_u64(&mut self, x: u64) { self.0 = x; }
}
type IdMap = HashMap<u64, u32, std::hash::BuildHasherDefault<IdHash>>;

/// Lookup por n-gramas (prompt lookup) sobre o historico: o maior sufixo (dos tamanhos de `LENS`) que ja apareceu antes
/// e os tokens que seguiram a ocorrencia mais recente. Incremental: `sync` indexa so o que entrou desde a ultima vez.
#[derive(Default)]
pub struct Lookup {
    ctx: Vec<u32>,
    /// chave(n, hash do n-grama que termina em e) -> e (fim exclusivo da ocorrencia mais recente)
    last: IdMap,
    /// ate onde `last` tem os n-gramas (ocorrencias com fim < ind)
    ind: usize,
}

/// FNV-1a de 64 bits do n-grama que termina em `t.len()`, lido de tras para frente: o hash de n + 1 estende o de n, e
/// `key` separa os tamanhos. Colisao e conferida comparando os tokens.
fn keys(t: &[u32], mut f: impl FnMut(usize, u64) -> bool) {
    let mut h = 0xcbf29ce484222325u64;
    let mut li = 0;
    for n in 1..=NMAX.min(t.len()) {
        h = (h ^ t[t.len() - n] as u64).wrapping_mul(0x100000001b3);
        if n == LENS[li] {
            if !f(n, h ^ (n as u64).wrapping_mul(0x9e3779b97f4a7c15)) { return; }
            li += 1;
            if li == LENS.len() { return; }
        }
    }
}

impl Lookup {
    pub fn new() -> Self { Self::default() }

    /// Alinha o indice com `hist`: se `hist` nao continua o que estava indexado, recomeca.
    fn sync(&mut self, hist: &[u32]) {
        if hist.len() < self.ctx.len() || hist[..self.ctx.len()] != self.ctx[..] { *self = Self::default(); }
        self.ctx.extend_from_slice(&hist[self.ctx.len()..]);
        self.last.reserve(self.ctx.len().saturating_sub(self.ind) * LENS.len());
        // indexa as ocorrencias com fim e < len (o sufixo atual, fim = len, nao conta: ele e a consulta)
        while self.ind < self.ctx.len() {
            let e = self.ind;
            let last = &mut self.last;
            keys(&self.ctx[..e], |_, k| { last.insert(k, e as u32); true });
            self.ind += 1;
        }
    }

    /// (tamanho do casamento, continuacao de ate KMAX tokens). Casamento 0 = nada.
    pub fn find(&mut self, hist: &[u32]) -> (usize, Vec<u32>) {
        let l = hist.len();
        // a consulta e o sufixo que termina em l; o indice tem as ocorrencias que terminam antes de l
        self.sync(&hist[..l.saturating_sub(1)]);
        if self.ctx.len() < l { self.ctx.push(hist[l - 1]); }
        let mut hits = [(0usize, 0u64); LENS.len()];
        let mut m = 0;
        keys(&hist[..l], |n, k| { if n < l { hits[m] = (n, k); m += 1; } true });
        for &(n, k) in hits[..m].iter().rev() {
            let suf = &hist[l - n..l];
            if let Some(&e) = self.last.get(&k) {
                let e = e as usize;
                if e >= n && e < l && self.ctx[e - n..e] == *suf {
                    let cont = hist[e..(e + KMAX).min(l)].to_vec();
                    if !cont.is_empty() { return (n, cont); }
                }
            }
        }
        (0, vec![])
    }
}

impl Drafter for Lookup {
    fn draft(&mut self, hist: &[u32], k: usize) -> Vec<u32> { let (_, mut c) = self.find(hist); c.truncate(k); c }
}

/// Limites inferiores dos baldes de tamanho do casamento (sim.py: BUCKETS).
const BUCKETS: [usize; 7] = [1, 2, 3, 4, 6, 9, 16];
fn bucket(n: usize) -> usize { BUCKETS.iter().rposition(|&b| n >= b).unwrap_or(0) }

/// Custo de um passo de T colunas em ms (V(T)); V(1) = o passo normal.
#[derive(Clone, Debug)]
pub struct Cost(pub [f64; KMAX + 2]);
impl Cost {
    /// Medido no King (docs/mtp-plan.md, Fase 1c; contexto curto, f16, 2026-12-07). T = 5 e 7 interpolados. O laco
    /// corrige online (`observe_v`) so os T que usa: uma tabela velha e cara para T grande tambem prende o k embaixo.
    pub fn measured() -> Self {
        let (v1, v2, v3, v4, v6, v8) = (4.75, 8.23, 9.65, 11.19, 14.27, 16.98);
        Cost([0.0, v1, v2, v3, v4, (v4 + v6) / 2.0, v6, (v6 + v8) / 2.0, v8])
    }
    /// `KING_SPEC_V="v1,v2,v3,v4,v6,v8"` substitui a tabela medida.
    pub fn from_env() -> Self {
        let Ok(s) = std::env::var("KING_SPEC_V") else { return Self::measured() };
        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() != 6 { return Self::measured(); }
        Cost([0.0, v[0], v[1], v[2], v[3], (v[3] + v[4]) / 2.0, v[4], (v[4] + v[5]) / 2.0, v[5]])
    }
    pub fn v(&self, t: usize) -> f64 { self.0[t.min(KMAX + 1)] }
}

/// Fonte do rascunho escolhida num passo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src { None, Lookup, Dflash }

/// O que a politica decidiu para um passo: fonte e rascunho (k = len).
pub struct Plan { pub src: Src, pub draft: Vec<u32> }
impl Plan {
    /// Passo T = 1 (sem rascunho), para o `learn` quando o chamador desiste do rascunho.
    pub fn none() -> Self { Plan { src: Src::None, draft: vec![] } }
}

/// Esquecimento das contagens do lookup por observacao resolvida no balde, e das do DFlash2 por observacao dele (o 0,9 e
/// o da media movel de antes: ~10 rascunhos).
const DECAY: f64 = 0.97;
const D_DECAY: f64 = 0.9;
/// Observacoes esperando tokens; acima disso a mais velha cai (so acontece se o chamador parar de chamar `plan`).
const PEND_MAX: usize = 32;
/// Passos sem o DFlash2 ate um rascunho sombra dele (~1 ms a cada 16 passos de ~5,5 ms: ~1 %).
const D_SHADOW: u32 = 16;
/// Prior do lookup: aceitacao 0,5 com peso 2 (`accd`/`tried` = 1/2), pessimista de proposito: com qualquer V(T) real
/// (V(2) > 1,5 V(1)) ele nao rascunha sem evidencia, e a evidencia vem de graca pelo contrafactual (antes era 0,7, que
/// com a tabela da Fase 1c ja pagava k = 2 sem nada observado: o `new` rascunhava a toa em cada balde novo). O DFlash2
/// fica com 0,7 (1,4/2): la a evidencia custa um rascunho.
const L_PRIOR: f64 = 1.0;

/// Limites dos baldes de p1 (a probabilidade do top-1 do drafter no slot, softmax dos 16 maiores logits) na calibracao
/// P(aceita j | aceitou j - 1, p1_j) da regra por confianca.
const P1_EDGES: [f32; 8] = [0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995];
const NB: usize = P1_EDGES.len() + 1;
/// Slots com calibracao propria: 1 a 7.
const CSLOTS: usize = KMAX;
fn p1_bin(p: f32) -> usize { P1_EDGES.iter().take_while(|&&e| p >= e).count() }
/// O prior da calibracao: a aceitacao medida por (slot, balde de p1); no ke-conf (slots 1-4) em 12 fluxos de 29k (deep-new, deep-explain e deep-edit
/// sem e com raciocinio, chat com raciocinio; greedy e T 0,8; 2026-12-07, tools/spec/sim_conf.py), ~30 mil slots. Fica
/// perto da diagonal (p1 ja e quase calibrado) e e o mesmo em T 0 e T 0,8: a temperatura muda quantos slots tem p1 alto,
/// nao a aceitacao dado p1.
/// Slots 1 a 7 (ke-k6, 2026-12-07): os 12 fluxos acima mais 8 de codigo novo com 3k-12k de contexto (tools/spec/mk_code.py,
/// raciocinio off, T 0 e 0,8), ~80 mil slots. A curva quase nao muda de slot para slot: dado p1, o slot 7 aceita como o 2.
const P1_PRIOR: [[f64; NB]; CSLOTS] = [
    [0.13, 0.34, 0.50, 0.64, 0.74, 0.83, 0.90, 0.96, 0.995],
    [0.18, 0.29, 0.42, 0.56, 0.68, 0.79, 0.86, 0.94, 0.99],
    [0.14, 0.28, 0.43, 0.53, 0.68, 0.76, 0.87, 0.92, 0.99],
    [0.15, 0.28, 0.41, 0.53, 0.70, 0.78, 0.84, 0.92, 0.99],
    [0.10, 0.27, 0.40, 0.56, 0.67, 0.79, 0.85, 0.93, 0.99],
    [0.11, 0.29, 0.40, 0.52, 0.69, 0.80, 0.84, 0.95, 0.99],
    [0.19, 0.29, 0.45, 0.51, 0.72, 0.79, 0.86, 0.93, 0.99],
];
/// Peso do prior (observacoes) e esquecimento por observacao no balde.
const P1_W: f64 = 20.0;
const P1_DECAY: f64 = 0.995;
/// Regra por confianca: passos sem rascunho ate um rascunho mesmo com o ganho medio baixo (com a confianca dele o passo
/// ainda pode verificar), a fracao do custo do rascunho que o ganho medio tem de passar e a media movel do ganho.
const C_GATE: u32 = 8;
const C_GATE_FRAC: f64 = 0.75;
const C_GAIN_A: f64 = 0.1;
/// Tamanhos de rascunho do DFlash2 que a regra por confianca escolhe por passo (ate `dk`): o custo do rascunho cresce
/// com o tamanho (5 camadas sobre um bloco de dk + 1 linhas e a cabeca de dk linhas) e so paga com confianca alta.
const DKS: [usize; 3] = [3, 5, 7];
/// Custo inicial do rascunho por tamanho (ms: propose + ingestao rateada, lista curta, int8; o laco corrige online).
/// Peso do ultimo rascunho na estimativa da aceitacao por slot do proximo (o que escolhe o tamanho).
const DK_EMA: f64 = 0.5;
fn d_cost0(dk: usize) -> f64 { 1.05 + 0.12 * dk.saturating_sub(3) as f64 }
/// Observacoes sem amostra de um tamanho a partir das quais a estimativa dele anda para a dos medidos (`observe`).
const STALE: u32 = 64;

/// Media movel de `est[i]` com a amostra `ms`, limitada a 2x a media (um passo travado nao prende a estimativa la em
/// cima), e, para cada tamanho sem amostra ha mais de `STALE` observacoes, 2 % do caminho ate est[i] * prior[j] / prior[i]
/// (o medido agora, na razao dos priors). Sem isso um tamanho que um trecho lento deixou caro nao era mais escolhido, nao
/// era mais medido e ficava caro para sempre (log do usuario, 2026-12-10: o rascunho de 3 foi a 6,63 ms num trecho com a
/// VRAM no limite e nunca mais rascunhou; o normal e ~1,1 ms).
fn observe(est: &mut [f64], age: &mut [u32], prior: &[f64], i: usize, ms: f64) {
    est[i] = 0.9 * est[i] + 0.1 * ms.min(2.0 * est[i]);
    for j in 1..est.len() {
        if j == i { age[j] = 0; continue; }
        age[j] = age[j].saturating_add(1);
        if age[j] > STALE && prior[i] > 0.0 { est[j] += 0.02 * (est[i] * prior[j] / prior[i] - est[j]); }
    }
}

/// Uma continuacao proposta em `hist.len() == at` (o lookup inteiro, ate KMAX, ou o rascunho inteiro do DFlash2), esperando
/// os tokens emitidos para ser resolvida: quantas posicoes teriam sido aceitas se ela inteira tivesse sido verificada.
struct Pend { at: usize, last: u32, src: Src, b: usize, cont: Vec<u32>, conf: Vec<(f32, f32)> }

/// Politica adaptX do estudo do lookup (docs/lookup-aceitacao.md; tools/lookup/sim.py) e o DFlash2 por cima:
/// - lookup: por balde de casamento e posicao j, P(aceita j | aceitou j - 1) aprendida online (prior 0,5 peso 2,
///   esquecimento 0,97 por observacao); k maximiza (1 + sum_j prod p) / V(k + 1) contra 1 / V(1), so com k em `KS`;
/// - **contrafactual** (docs/mtp-plan.md, "Politica: exploracao de k"): todo passo em que o lookup casa guarda a
///   continuacao inteira (ate KMAX), rascunhe ele k = 0, 2 ou 7, e a resolve contra os tokens que de fato sairam quando eles
///   chegam (nos `plan` seguintes). Como os tokens emitidos nao dependem de k (greedy, e o sampling do King anda o RNG por
///   token emitido), isso e exatamente o que o verify teria aceitado com o rascunho inteiro. Antes, so as posicoes
///   verificadas (j <= min(a + 1, k)) aprendiam: as alem de k ficavam no prior e o k longo nunca era testado; e com
///   k = 0 nada aprendia, dai a sonda, que agora nao e necessaria;
/// - DFlash2: o rascunho e sempre de `dk` tokens (o custo dele quase nao depende de k: as 5 camadas leem os pesos uma vez
///   para o bloco), a verificacao so dos k que pagam mais, k em {1, 2, 3} pela aceitacao por posicao, e as posicoes alem
///   de k resolvidas como as do lookup. Entra se pagar V(k + 1) + o custo dele e se render mais que o rascunho do lookup
///   (o lookup com casamento >= `dflash_min` tem preferencia); senao, T = 1 (ou o lookup), e a cada `D_SHADOW` passos
///   assim ele rascunha **sem verificar** (sombra, ~1 ms): o contrafactual resolve o rascunho contra os tokens emitidos e
///   a estimativa dele nao envelhece. Antes era uma sonda (k = 1) com intervalo dobrando de 32 a 512: com a aceitacao
///   perto do limite, uma sequencia ruim o tirava por milhares de passos (log do usuario, 2026-12-07).
pub struct Policy {
    pub cost: Cost,
    tried: [[f64; KMAX + 1]; BUCKETS.len()],
    accd: [[f64; KMAX + 1]; BUCKETS.len()],
    pend: Vec<Pend>,
    lk: Lookup,
    /// DFlash2: tamanho do rascunho (o maior k que ele verifica)
    pub dk: usize,
    pub dflash: bool,
    pub dflash_min: usize,
    /// O lookup entra (KING_SPEC_SRC != dflash).
    pub lookup: bool,
    /// O DFlash2 sem o teste de custo: todo passo sem lookup longo vira rascunho dele com k = dk (KING_SPEC_DFORCE, medicao).
    pub d_force: bool,
    d_tried: [f64; KMAX + 1],
    d_accd: [f64; KMAX + 1],
    pub d_cost: f64,
    /// passos sem o DFlash2 desde o ultimo rascunho dele (sombra a cada `D_SHADOW`)
    d_skip: u32,
    /// rascunhos do DFlash2 sem verificacao (as sombras da regra antiga; na por confianca, os passos em que ela rascunhou e
    /// ficou no T = 1)
    pub d_shadow: u64,
    /// Contadores (passos, rascunhados, aceitos, tokens) por fonte: [lookup, dflash]
    pub stats: [[u64; 4]; 2],
    pub t1_steps: u64,
    /// KING_SPEC_TRACE=arquivo: cada continuacao resolvida vira uma linha (`L at balde n r` / `D at r n p1 m ...`), para
    /// a simulacao offline (tools/spec/sim_conf.py).
    trace: Option<std::fs::File>,
    /// Regra por confianca (padrao; KING_SPEC_CONF=0 volta a regra pela aceitacao media): o DFlash2 rascunha e o k do
    /// passo sai da confianca do drafter em cada slot (ver `plan`).
    pub conf: bool,
    /// calibracao P(aceita j | aceitou j - 1, balde de p1): tentados e aceitos com esquecimento, a partir de `P1_PRIOR`
    c_tried: [[f64; NB]; CSLOTS],
    c_accd: [[f64; NB]; CSLOTS],
    /// tokens/ms recentes (media movel por passo, com o V(T) da tabela online): o preco do ms na escolha de k
    lam: f64,
    /// ganho medio de ter rascunhado (tokens - lam ms, antes de pagar o rascunho), o portao do rascunho
    c_gain: f64,
    /// o `plan` deste passo chamou o DFlash2 (o custo dele entra no `lam`)
    pub(crate) drafted: bool,
    /// custo do rascunho por tamanho (ms, media movel 0,1 por tamanho) e quantos de cada
    pub d_costk: [f64; KMAX + 1],
    pub dk_n: [u64; KMAX + 1],
    /// observacoes desde a ultima amostra de cada tamanho (rascunho, V(T)) e a tabela inicial do V(T) (`observe`)
    dk_age: [u32; KMAX + 1],
    v_age: [u32; KMAX + 2],
    v0: [f64; KMAX + 2],
    /// tamanho do ultimo rascunho e a estimativa da aceitacao calibrada por slot do proximo (media movel dos rascunhos)
    last_dk: usize,
    prev_acc: Vec<f64>,
    /// KING_SPEC_COLLECT=1: toda posicao rascunha o lookup e o DFlash2 sem verificar nada (passo T = 1 sempre): o traco
    /// cobre todas as posicoes e a simulacao pode andar por qualquer politica.
    pub collect: bool,
}

impl Policy {
    pub fn new(cost: Cost, dflash: bool, dk: usize) -> Self {
        Policy { v0: cost.0, v_age: [0; KMAX + 2], dk_age: [0; KMAX + 1], cost, tried: [[2.0; KMAX + 1]; BUCKETS.len()], accd: [[L_PRIOR; KMAX + 1]; BUCKETS.len()], pend: vec![], lk: Lookup::new(),
                 dk: k_fit(dk.clamp(1, KMAX)), dflash, dflash_min: std::env::var("KING_SPEC_DMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(6),
                 lookup: true, d_force: false, d_tried: [2.0; KMAX + 1], d_accd: [1.4; KMAX + 1],
                 d_cost: 1.4, d_skip: 0, d_shadow: 0, stats: [[0; 4]; 2], t1_steps: 0,
                 trace: std::env::var("KING_SPEC_TRACE").ok().filter(|v| !v.is_empty())
                     .and_then(|f| std::fs::OpenOptions::new().create(true).append(true).open(f).ok()),
                 collect: false, conf: std::env::var("KING_SPEC_CONF").map_or(true, |v| v != "0"),
                 c_tried: [[P1_W; NB]; CSLOTS], c_accd: P1_PRIOR.map(|r| r.map(|x| x * P1_W)),
                 lam: 0.0, c_gain: 1.0, drafted: false,
                 d_costk: std::array::from_fn(d_cost0), dk_n: [0; KMAX + 1], last_dk: 0, prev_acc: vec![] }
    }

    /// O melhor k em `KS` (ate `kmax`) para a aceitacao por posicao `acc/tried` e o custo extra `extra` (ms): (k, tokens/ms).
    /// k = 0 e o T = 1.
    fn best_k(&self, accd: &[f64; KMAX + 1], tried: &[f64; KMAX + 1], kmax: usize, extra: f64) -> (usize, f64) {
        let (mut best, mut k, mut prod, mut e) = (1.0 / self.cost.v(1), 0usize, 1.0, 1.0);
        for j in 1..=kmax.min(KMAX) {
            prod *= accd[j] / tried[j];
            e += prod;
            let r = e / (self.cost.v(j + 1) + extra);
            if KS.contains(&j) && r > best { best = r; k = j; }
        }
        (k, best)
    }

    /// O melhor k em `KS` (ate `kmax`) por tokens - lam * ms (o passo que mais rende ao preco `lam` de tokens/ms; com o
    /// rascunho ja pago, maximizar a razao tokens/ms do passo isolado subestima k quando a confianca e alta): (k, valor).
    /// `acc[j]` = P(aceita j | aceitou j - 1).
    fn best_k_lam(&self, acc: &[f64], kmax: usize, lam: f64) -> (usize, f64) {
        let (mut best, mut k, mut prod, mut e) = (1.0 - lam * self.cost.v(1), 0usize, 1.0, 1.0);
        for j in 1..=kmax.min(KMAX).min(acc.len().saturating_sub(1)) {
            prod *= acc[j];
            e += prod;
            let r = e - lam * self.cost.v(j + 1);
            if KS.contains(&j) && r > best { best = r; k = j; }
        }
        (k, best)
    }

    /// P(aceita j | aceitou j - 1) pela calibracao, para a confianca de cada slot (acc[0] nao usado).
    fn conf_acc(&self, cf: &[(f32, f32)]) -> Vec<f64> {
        let mut acc = vec![0.0];
        for (j, &(p1, _)) in cf.iter().enumerate() {
            let (s, b) = ((j).min(CSLOTS - 1), p1_bin(p1));
            acc.push(self.c_accd[s][b] / self.c_tried[s][b]);
        }
        acc
    }

    /// Resolve as continuacoes pendentes contra os tokens emitidos (o fim de `hist`). Uma continuacao fecha no primeiro
    /// token que nao bate (tentada ate ali) ou quando todos os dela chegaram; um `hist` que nao continua o da proposta
    /// (outro pedido, cache de prompt) descarta tudo.
    fn resolve(&mut self, hist: &[u32]) {
        let mut i = 0;
        while i < self.pend.len() {
            let p = &self.pend[i];
            if hist.len() < p.at || hist[p.at - 1] != p.last { self.pend.clear(); return; }
            let got = &hist[p.at..];
            let n = p.cont.len().min(got.len());
            let r = p.cont[..n].iter().zip(got).take_while(|(x, y)| x == y).count();
            if r == n && n < p.cont.len() { i += 1; continue; }
            let p = self.pend.remove(i);
            let tr = (r + 1).min(p.cont.len());
            let (t, a, dc) = match p.src {
                Src::Dflash => (&mut self.d_tried, &mut self.d_accd, D_DECAY),
                _ => (&mut self.tried[p.b], &mut self.accd[p.b], DECAY),
            };
            for x in t.iter_mut().chain(a.iter_mut()) { *x *= dc; }
            for j in 1..=tr { t[j] += 1.0; a[j] += (j <= r) as u8 as f64; }
            // a calibracao por confianca: os slots tentados, cada um no balde do seu p1
            for (j, &(p1, _)) in p.conf.iter().enumerate().take(tr) {
                let (s, b) = (j.min(CSLOTS - 1), p1_bin(p1));
                self.c_tried[s][b] = self.c_tried[s][b] * P1_DECAY + 1.0;
                self.c_accd[s][b] = self.c_accd[s][b] * P1_DECAY + (j < r) as u8 as f64;
            }
            if let Some(f) = self.trace.as_mut() {
                use std::io::Write;
                let mut l = match p.src {
                    Src::Dflash => format!("D {} {r} {}", p.at, p.cont.len()),
                    _ => format!("L {} {} {} {r}", p.at, p.b, p.cont.len()),
                };
                for &(c, m) in &p.conf { l += &format!(" {c:.4} {m:.3}"); }
                l.push('\n');
                let _ = f.write_all(l.as_bytes());
            }
        }
    }

    fn push(&mut self, hist: &[u32], src: Src, b: usize, cont: &[u32], conf: Vec<(f32, f32)>) {
        if self.pend.len() >= PEND_MAX { self.pend.remove(0); }
        self.pend.push(Pend { at: hist.len(), last: hist[hist.len() - 1], src, b, cont: cont.to_vec(), conf });
    }

    /// O lookup sozinho (o adaptX): o rascunho, o tamanho do casamento e os tokens/ms esperados dele.
    fn lookup(&mut self, hist: &[u32]) -> (Vec<u32>, usize, f64) {
        let (n, cont) = self.lk.find(hist);
        if n == 0 || cont.is_empty() { return (vec![], 0, 0.0); }
        let b = bucket(n);
        self.push(hist, Src::Lookup, b, &cont, vec![]);
        let (k, r) = self.best_k(&self.accd[b], &self.tried[b], cont.len(), 0.0);
        (cont[..k].to_vec(), n, r)
    }

    /// Decide o passo. `dflash(k)` = o rascunho de k tokens do DFlash2 sob demanda (so chamado se a politica quiser ele)
    /// e a confianca por slot (p1, margem; vazio se o drafter nao der).
    pub fn plan(&mut self, hist: &[u32], dflash: &mut dyn FnMut(usize) -> (Vec<u32>, Vec<(f32, f32)>)) -> Plan {
        if hist.is_empty() { return Plan::none(); }
        self.resolve(hist);
        let (d, n, lr) = if self.lookup { self.lookup(hist) } else { (vec![], 0, 0.0) };
        if self.collect {
            if self.dflash {
                let (dd, cf) = dflash(self.dk);
                if !dd.is_empty() { self.push(hist, Src::Dflash, 0, &dd, cf); }
            }
            return Plan::none();
        }
        self.drafted = false;
        if !d.is_empty() && (n >= self.dflash_min || !self.dflash) { return Plan { src: Src::Lookup, draft: d }; }
        if self.dflash && self.conf && !self.d_force { return self.plan_conf(hist, &d, n, dflash); }
        if self.dflash {
            let (k, dr) = self.best_k(&self.d_accd, &self.d_tried, self.dk, self.d_cost);
            let pays = self.d_force || (k > 0 && (d.is_empty() || dr > lr));
            if pays { self.d_skip = 0; } else { self.d_skip += 1; }
            let shadow = !pays && self.d_skip >= D_SHADOW;
            if pays || shadow {
                let kv = if self.d_force { self.dk } else { k };
                let (mut dd, cf) = dflash(self.dk);
                if !dd.is_empty() {
                    self.push(hist, Src::Dflash, 0, &dd, cf);
                    if shadow { self.d_skip = 0; self.d_shadow += 1; }
                    else { dd.truncate(kv); return Plan { src: Src::Dflash, draft: dd }; }
                }
            }
        }
        if !d.is_empty() { return Plan { src: Src::Lookup, draft: d }; }
        Plan::none()
    }

    /// O DFlash2 pela confianca por slot (o caminho padrao sem KING_SPEC_DFORCE):
    /// - **portao**: rascunha se o ganho medio dos ultimos rascunhos (`c_gain`, tokens - lam ms do melhor k, menos o do
    ///   T = 1) passar de `C_GATE_FRAC` do preco do rascunho (lam * d_cost), ou a cada `C_GATE` passos sem rascunho;
    /// - **k do passo**: com o rascunho na mao, P(aceita j) = calibracao(slot j, p1_j) e k em {0} + KS maximiza
    ///   tokens - lam * V(k + 1); k = 0 e o T = 1 (o rascunho ja foi pago e vai para o contrafactual);
    /// - contra o lookup curto: o que render mais ao mesmo preco.
    ///
    /// Offline (tools/spec/sim_conf.py, 10 fluxos de 29k sem o deep-edit, prior fora do fluxo): +8,7 % de tokens/ms na media
    /// geometrica sobre a regra pela aceitacao media, de +3,8 % (chat com raciocinio, greedy) a +13,5 % (codigo novo, T 0,8).
    /// `d`/`n`: o rascunho do lookup e o tamanho do casamento. Sem a confianca do drafter, o k da regra antiga.
    fn plan_conf(&mut self, hist: &[u32], d: &[u32], n: usize, dflash: &mut dyn FnMut(usize) -> (Vec<u32>, Vec<(f32, f32)>)) -> Plan {
        let look = || if d.is_empty() { Plan::none() } else { Plan { src: Src::Lookup, draft: d.to_vec() } };
        if self.lam <= 0.0 { self.lam = 1.0 / self.cost.v(1); }
        let lam = self.lam;
        let dsz = self.pick_dk(lam);
        let want = self.c_gain > C_GATE_FRAC * lam * self.d_costk[dsz] || self.d_skip >= C_GATE;
        if !want { self.d_skip += 1; return look(); }
        self.d_skip = 0;
        let (mut dd, cf) = dflash(dsz);
        if dd.is_empty() { return look(); }
        self.drafted = true;
        self.last_dk = dd.len();
        self.dk_n[dd.len()] += 1;
        let acc = if cf.len() >= dd.len() { self.conf_acc(&cf[..dd.len()]) }
                  else { (0..=dd.len()).map(|j| if j == 0 { 0.0 } else { self.d_accd[j] / self.d_tried[j] }).collect() };
        self.prev_acc = if self.prev_acc.len() < 2 { acc.clone() } else {
            // media 0,5 com a estimativa anterior, slot a slot (o ultimo slot de cada uma repetido alem dela): com so o ultimo
            // rascunho o tamanho oscilava a toa no chat (sim: 0,975x contra 1,000x)
            let x = |v: &[f64], j: usize| v[j.min(v.len() - 1)];
            (0..=KMAX).map(|j| DK_EMA * x(&acc, j) + (1.0 - DK_EMA) * x(&self.prev_acc, j)).collect()
        };
        self.push(hist, Src::Dflash, 0, &dd, cf);
        let (k, dv) = self.best_k_lam(&acc, dd.len(), lam);
        self.c_gain = (1.0 - C_GAIN_A) * self.c_gain + C_GAIN_A * (dv - (1.0 - lam * self.cost.v(1)));
        if !d.is_empty() {
            // o lookup curto pelo mesmo preco (a aceitacao dele por balde, do adaptX)
            let b = bucket(n);
            let acc_l: Vec<f64> = (0..=KMAX).map(|j| if j == 0 { 0.0 } else { self.accd[b][j] / self.tried[b][j] }).collect();
            let (_, lv) = self.best_k_lam(&acc_l, d.len(), lam);
            if lv > dv { return look(); }
        }
        if k == 0 { self.d_shadow += 1; return Plan::none(); }
        dd.truncate(k);
        Plan { src: Src::Dflash, draft: dd }
    }

    /// O tamanho do proximo rascunho do DFlash2 (em `DKS`, ate `dk`): a aceitacao calibrada dos slots dos ultimos rascunhos
    /// (media movel `DK_EMA`) faz as vezes da do proximo (a confianca do drafter anda em trechos: codigo previsivel, texto
    /// livre), com o ultimo slot repetido alem dela, e o tamanho maximiza o valor do melhor k ate ele (tokens - lam * V(k + 1)) menos
    /// lam * custo(tamanho). Sem rascunho anterior, 3.
    fn pick_dk(&self, lam: f64) -> usize {
        let top = k_fit(self.dk);
        if self.prev_acc.len() < 2 || top <= 3 { return top.min(3); }
        let (mut best, mut bd) = (f64::NEG_INFINITY, 3);
        for &d in DKS.iter().filter(|&&d| d <= top) {
            let a: Vec<f64> = (0..=d).map(|j| self.prev_acc[j.min(self.prev_acc.len() - 1)]).collect();
            let v = self.best_k_lam(&a, d, lam).1 - lam * self.d_costk[d];
            if v > best + 1e-12 { best = v; bd = d; }
        }
        bd
    }

    /// O resultado do passo: `a` rascunhos aceitos de `p.draft.len()`, `ms` do rascunho (DFlash2: o custo medido). So
    /// contadores e o custo do DFlash2: a aceitacao por posicao vem do `resolve`, no `plan` seguinte.
    pub fn learn(&mut self, p: &Plan, a: usize, ms: f64) {
        let k = p.draft.len();
        // o preco do ms: tokens/ms deste passo pela tabela online (o rascunho do DFlash2 entra se foi feito)
        let dc = if self.conf && !self.d_force { self.d_costk[self.last_dk] } else { self.d_cost };
        let t = self.cost.v(k + 1) + if self.drafted { dc } else { 0.0 };
        if self.drafted && ms > 0.0 && self.last_dk > 0 {
            let prior: [f64; KMAX + 1] = std::array::from_fn(d_cost0);
            observe(&mut self.d_costk, &mut self.dk_age, &prior, self.last_dk, ms);
        }
        if self.lam > 0.0 && t > 0.0 { self.lam = 0.98 * self.lam + 0.02 * (a + 1) as f64 / t; }
        let i = match p.src {
            Src::None => { self.t1_steps += 1; return; }
            Src::Lookup => 0,
            Src::Dflash => { if ms > 0.0 { self.d_cost = 0.9 * self.d_cost + 0.1 * ms.min(2.0 * self.d_cost); } 1 }
        };
        let s = &mut self.stats[i];
        s[0] += 1; s[1] += k as u64; s[2] += a as u64; s[3] += a as u64 + 1;
    }

    /// Custo medido de um passo de `t` colunas (ms de parede, com a sincronizacao): media movel sobre a tabela.
    /// O V(T) cresce com a profundidade (curto 13,3 ms em T = 4, ~15 com 29k de contexto); a tabela fixa subestimava.
    /// O V(1) tambem: a tabela diz 4,75 ms e o passo real no server fica em 5,5-5,9 (QSA, contexto), o que exigia ~85 %
    /// de aceitacao do DFlash2 para pagar em vez de ~72 %.
    /// Cada amostra entra limitada a 2x a media atual: um passo travado (medido: um T = 1 de ~570 ms no king-server)
    /// levava o V(1) a 66 ms, a politica passava a rascunhar todo passo e, sem T = 1, a media nunca mais voltava. Um T
    /// sem amostra ha muito anda para os medidos (`observe`).
    pub fn observe_v(&mut self, t: usize, ms: f64) {
        if (1..=KMAX + 1).contains(&t) && ms > 0.0 { observe(&mut self.cost.0, &mut self.v_age, &self.v0, t, ms); }
    }

    /// Resumo para o log: "lookup p passos k/a; dflash ...; T=1 n".
    pub fn summary(&self) -> String { self.summary_since(&([[0; 4]; 2], 0)) }

    /// Os contadores agora (para `summary_since`).
    pub fn mark(&self) -> ([[u64; 4]; 2], u64) { (self.stats, self.t1_steps) }

    /// O resumo do que aconteceu desde `mark` (por pedido, no king-server).
    pub fn summary_since(&self, m0: &([[u64; 4]; 2], u64)) -> String {
        let d = |i: usize| -> [u64; 4] { std::array::from_fn(|j| self.stats[i][j] - m0.0[i][j]) };
        let (st, t1) = ([d(0), d(1)], self.t1_steps - m0.1);
        let f = |s: &[u64; 4]| if s[0] == 0 { "0".to_string() } else { format!("{} passos, {} rascunhados, {} aceitos ({:.0} %), {:.2} tokens/passo", s[0], s[1], s[2], 100.0 * s[2] as f64 / s[1].max(1) as f64, s[3] as f64 / s[0] as f64) };
        format!("lookup {}; dflash2 {}{}; T=1 {} passos; V(1) {:.2} ms, V(4) {:.2} ms, V(6) {:.2} ms, V(8) {:.2} ms", f(&st[0]), f(&st[1]),
                if self.d_shadow > 0 { format!(" ({} rascunhos sem verificar no total)", self.d_shadow) } else { String::new() }, t1,
                self.cost.v(1), self.cost.v(4), self.cost.v(6), self.cost.v(8))
            + &if self.dk_n[5] + self.dk_n[7] > 0 {
                format!("; rascunhos de 3/5/7 no total {}/{}/{} a {:.2}/{:.2}/{:.2} ms", self.dk_n[3], self.dk_n[5], self.dk_n[7],
                        self.d_costk[3], self.d_costk[5], self.d_costk[7])
            } else { String::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_finds_latest_longest() {
        let mut l = Lookup::new();
        let h = [1, 2, 3, 4, 9, 1, 2, 3, 5, 7, 1, 2, 3];
        // sufixo [1, 2, 3]: a ocorrencia mais recente (fim 8) e seguida por 5, 7, 1, 2, 3
        let (n, c) = l.find(&h);
        assert_eq!(n, 3);
        assert_eq!(c, vec![5, 7, 1, 2, 3]);
        // incremental: o mesmo historico mais um token
        let h2 = [1, 2, 3, 4, 9, 1, 2, 3, 5, 7, 1, 2, 3, 5];
        let (n, c) = l.find(&h2);
        assert_eq!((n, c), (4, vec![7, 1, 2, 3, 5]));
        assert_eq!(l.find(&[8]), (0, vec![]));
    }

    #[test]
    fn lookup_long_history() {
        // 30k tokens pseudoaleatorios com um trecho de 40 repetido no fim: casa no balde de 16 e continua o trecho
        let mut x = 12345u64;
        let mut h: Vec<u32> = (0..30000).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as u32 % 5000 }).collect();
        let seg = h[1000..1040].to_vec();
        h.extend_from_slice(&seg[..20]);
        let t = std::time::Instant::now();
        let mut l = Lookup::new();
        let (n, c) = l.find(&h);
        eprintln!("indice de {} tokens em {:.1} ms", h.len(), t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(n, 16);
        assert_eq!(c, seg[20..27].to_vec());
    }

    #[test]
    fn policy_prefers_t1_without_match() {
        let mut p = Policy::new(Cost::measured(), false, 3);
        let pl = p.plan(&[1, 2, 3, 4], &mut |_| (vec![], vec![]));
        assert_eq!(pl.src, Src::None);
        assert_eq!(k_fit(4), 3);
        assert_eq!(k_fit(6), 5);
    }

    /// Sequencia pseudoaleatoria de `n` tokens.
    fn seq(n: usize, mut x: u64) -> Vec<u32> {
        (0..n).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as u32 % 5000 }).collect()
    }

    /// O laco do `king --spec` contra uma "verdade" fixa: o verify aceita o prefixo do rascunho igual a ela e emite o
    /// token seguinte dela. Devolve (passos, tokens) da segunda metade e os k de cada passo.
    fn drive(p: &mut Policy, prompt: &[u32], truth: &[u32], df: &mut dyn FnMut(&[u32], usize) -> Vec<u32>, p1: f32) -> (usize, usize, Vec<usize>) {
        let mut hist = prompt.to_vec();
        let (mut i, mut steps2, mut toks2, mut ks) = (0, 0, 0, vec![]);
        while i < truth.len() {
            hist.push(truth[i]);
            i += 1;
            let h = hist.clone();
            let pl = p.plan(&hist, &mut |k| { let d = df(&h, k); let c = vec![(p1, 1.0); d.len()]; (d, c) });
            let k = pl.draft.len().min(truth.len() - i);
            let a = pl.draft[..k].iter().zip(&truth[i..]).take_while(|(x, y)| x == y).count();
            p.learn(&pl, a, 1.5);
            hist.extend_from_slice(&truth[i..i + a]);
            i += a;
            ks.push(k);
            if i > truth.len() / 2 { steps2 += 1; toks2 += a + 1; }
        }
        (steps2, toks2, ks)
    }

    #[test]
    fn counterfactual_reaches_long_k() {
        // edicao: a resposta copia um trecho do prompt; o lookup acerta tudo. O prior nao rascunha (k = 0 no 1o passo);
        // antes, as posicoes alem de k nunca saiam do prior (k ficava em 2-3). Com o contrafactual o k chega a 7.
        let s = seq(600, 7);
        let (prompt, truth) = (s.clone(), s[40..400].to_vec());
        let mut p = Policy::new(Cost::measured(), false, 3);
        let (st, tk, ks) = drive(&mut p, &prompt[..400], &truth, &mut |_, _| vec![], 0.0);
        assert!(tk as f64 / st as f64 > 7.5, "tokens/passo {} ({ks:?})", tk as f64 / st as f64);
        assert_eq!(ks[0], 0);
        // o ultimo passo pode ser cortado pelo fim da verdade
        assert!(ks[ks.len() - 21..ks.len() - 1].iter().all(|&k| k == 7), "{ks:?}");
    }

    #[test]
    fn counterfactual_credits_beyond_k() {
        let s = seq(100, 3);
        let mut p = Policy::new(Cost::measured(), false, 3);
        let hist = [&s[..], &s[..20]].concat();
        let pl = p.plan(&hist, &mut |_| (vec![], vec![]));
        assert!(pl.draft.is_empty());
        let b = bucket(16);
        assert_eq!(p.pend.len(), 1);
        assert_eq!(p.pend[0].cont, s[20..27].to_vec());
        // sairam s[20..23]: as posicoes 1..=3 batem, 4..7 esperam
        let h2 = [&hist[..], &s[20..23]].concat();
        p.plan(&h2, &mut |_| (vec![], vec![]));
        assert!(p.pend.iter().any(|q| q.at == hist.len()));
        assert!((p.tried[b][3] - 2.0).abs() < 1e-9 && (p.tried[b][4] - 2.0).abs() < 1e-9);
        // chegam s[23..26] e um token errado no lugar de s[26]: 4..6 aceitos, 7 tentado e recusado
        let h3 = [&h2[..], &s[23..26], &[9999]].concat();
        p.plan(&h3, &mut |_| (vec![], vec![]));
        assert!(!p.pend.iter().any(|q| q.at == hist.len()));
        // duas observacoes no balde: a do primeiro plan (6 aceitos, 7 tentados) e a do plan de h2 (continuacao s[23..30]:
        // 3 aceitos, a 4a recusada pelo 9999)
        let (t, a) = (p.tried[b], p.accd[b]);
        for j in 1..=7 {
            let t1 = 2.0 * DECAY + 1.0;
            let a1 = L_PRIOR * DECAY + (j <= 6) as u8 as f64;
            let (t2, a2) = (t1 * DECAY + (j <= 4) as u8 as f64, a1 * DECAY + (j <= 3) as u8 as f64);
            assert!((t[j] - t2).abs() < 1e-9 && (a[j] - a2).abs() < 1e-9, "j {j}: {} {} contra {t2} {a2}", t[j], a[j]);
        }
    }

    #[test]
    fn pending_dropped_on_new_history() {
        let s = seq(100, 5);
        let mut p = Policy::new(Cost::measured(), false, 3);
        p.plan(&[&s[..], &s[..20]].concat(), &mut |_| (vec![], vec![]));
        assert_eq!(p.pend.len(), 1);
        // outro pedido: historico que nao continua o anterior
        let t = seq(50, 9);
        p.plan(&t, &mut |_| (vec![], vec![]));
        assert!(p.pend.iter().all(|q| q.at == t.len()));
        assert!((p.tried[bucket(16)][1] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn dflash_k_adaptive() {
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        p.conf = false;
        let set = |p: &mut Policy, q: [f64; 3]| { for j in 1..=3 { p.d_tried[j] = 100.0; p.d_accd[j] = 100.0 * q[j - 1]; } };
        let mut asked = vec![];
        // p3 baixo: k = 2 paga mais que 3; o rascunho pedido continua sendo de 3 (as posicoes alem de k se resolvem depois)
        set(&mut p, [0.95, 0.95, 0.1]);
        let pl = p.plan(&[1, 2, 3], &mut |k| { asked.push(k); (vec![7, 8, 9], vec![]) });
        assert_eq!((pl.src, pl.draft.clone()), (Src::Dflash, vec![7, 8]));
        assert_eq!(p.pend.last().unwrap().cont, vec![7, 8, 9]);
        set(&mut p, [0.95, 0.95, 0.95]);
        let pl = p.plan(&[1, 2, 3], &mut |k| { asked.push(k); (vec![7, 8, 9], vec![]) });
        assert_eq!(pl.draft, vec![7, 8, 9]);
        assert!(asked.iter().all(|&k| k == 3));
        // aceitacao baixa: T = 1 sempre, com um rascunho sombra (nao verificado) a cada D_SHADOW passos
        set(&mut p, [0.3, 0.3, 0.3]);
        let mut n_asked = 0;
        for i in 0..64u32 {
            let pl = p.plan(&[1, 2, 3 + i], &mut |_| { n_asked += 1; (vec![7, 8, 9], vec![]) });
            assert_eq!(pl.src, Src::None);
            p.learn(&pl, 0, 1.5);
        }
        assert_eq!(n_asked, 64 / D_SHADOW as usize);
    }

    #[test]
    fn dflash_counterfactual_learns() {
        // o DFlash2 acerta tudo: depois de umas sondas (k = 1) o contrafactual leva o k a 3 sem precisar verificar 3
        let s = seq(400, 11);
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        p.conf = false;
        let truth = s[1..].to_vec();
        let (st, tk, ks) = drive(&mut p, &s[..1], &truth, &mut |h, k| { let i = s.len().min(h.len()); s[i..(i + k).min(s.len())].to_vec() }, 0.0);
        assert!(tk as f64 / st as f64 > 3.5, "tokens/passo {} ({ks:?})", tk as f64 / st as f64);
    }

    /// Regra por confianca: o k de cada passo sai do p1 de cada slot (rascunho sempre de 3, verificacao do que paga).
    #[test]
    fn conf_k_per_step() {
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        assert!(p.conf);
        let k_of = |p: &mut Policy, c: [f32; 3], i: u32| {
            let pl = p.plan(&[1, 2, 100 + i], &mut |k| { assert_eq!(k, 3); (vec![7, 8, 9], c.iter().map(|&x| (x, 1.0)).collect()) });
            p.learn(&pl, 0, 1.5);
            (pl.src, pl.draft.len())
        };
        assert_eq!(k_of(&mut p, [0.999, 0.999, 0.999], 0), (Src::Dflash, 3));
        assert_eq!(k_of(&mut p, [0.999, 0.999, 0.2], 1), (Src::Dflash, 2));
        assert_eq!(k_of(&mut p, [0.2, 0.999, 0.999], 2), (Src::None, 0));
        // o rascunho do passo k = 0 foi pago e vai para o contrafactual
        assert_eq!(p.pend.last().map(|q| (q.src, q.cont.clone())), Some((Src::Dflash, vec![7, 8, 9])));
        assert_eq!(p.d_shadow, 1);
    }

    /// Com o drafter sempre inseguro o ganho medio cai e o portao fecha: um rascunho a cada `C_GATE + 1` passos.
    #[test]
    fn conf_gate_closes() {
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        let mut n = 0;
        for i in 0..200u32 {
            let pl = p.plan(&[1, 2, 100 + i], &mut |_| { n += 1; (vec![7, 8, 9], vec![(0.2, 0.1); 3]) });
            assert_eq!(pl.src, Src::None);
            p.learn(&pl, 0, 1.5);
        }
        // abre no comeco (c_gain = 1) e fecha em poucos passos
        assert!(n < 200 / (C_GATE as usize + 1) + 20, "{n} rascunhos");
        assert!(n >= 200 / (C_GATE as usize + 1), "{n} rascunhos");
    }

    /// A calibracao aprende pelo contrafactual: um drafter que diz p1 = 0,999 e erra sempre leva o k a 0; um que diz 0,6
    /// e acerta sempre leva o k a 3.
    #[test]
    fn conf_calibration_learns() {
        let s = seq(3000, 13);
        for (p1, right) in [(0.999f32, false), (0.6, true)] {
            let mut p = Policy::new(Cost::measured(), true, 3);
            p.lookup = false;
            let truth = s[1..].to_vec();
            let (_, _, ks) = drive(&mut p, &s[..1], &truth, &mut |h, k| {
                let i = s.len().min(h.len());
                if right { s[i..(i + k).min(s.len())].to_vec() } else { vec![u32::MAX; k] }
            }, p1);
            // os ultimos passos ficam de fora: perto do fim da sequencia o "drafter" devolve menos de 3 tokens
            let tail = &ks[ks.len() - 50..ks.len() - 3];
            if right { assert!(tail.iter().all(|&k| k == 3), "{tail:?}"); } else { assert!(tail.iter().all(|&k| k == 0), "{tail:?}"); }
        }
    }

    /// Tamanho do rascunho por passo (ke-k6): com o drafter seguro o tamanho sobe de 3 para 7 e o k vai junto; inseguro,
    /// fica em 3 (o rascunho de 7 custa mais e os slots alem do 3 nao pagam).
    #[test]
    fn conf_dk_by_confidence() {
        for (p1, want) in [(0.999f32, 7usize), (0.6, 3)] {
            let mut p = Policy::new(Cost::measured(), true, 7);
            p.lookup = false;
            let mut asked = vec![];
            let mut ks = vec![];
            for i in 0..40u32 {
                let pl = p.plan(&[1, 2, 100 + i], &mut |k| { asked.push(k); ((0..k as u32).collect(), vec![(p1, 1.0); k]) });
                ks.push(pl.draft.len());
                p.learn(&pl, pl.draft.len(), d_cost0(asked.last().copied().unwrap_or(3)));
            }
            assert_eq!(asked[0], 3, "sem rascunho anterior: 3");
            assert!(asked[1..].iter().all(|&k| k == want), "p1 {p1}: {asked:?}");
            if want == 7 { assert!(ks[1..].iter().all(|&k| k == 7), "{ks:?}"); }
        }
        // dk = 3 (KING_SPEC_DK=3) prende o tamanho em 3
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        for i in 0..5u32 {
            let pl = p.plan(&[1, 2, 100 + i], &mut |k| { assert_eq!(k, 3); ((0..k as u32).collect(), vec![(0.999, 1.0); k]) });
            p.learn(&pl, 3, 1.0);
        }
    }

    /// O custo do rascunho e aprendido por tamanho.
    #[test]
    fn conf_dk_cost_per_size() {
        let mut p = Policy::new(Cost::measured(), true, 7);
        p.lookup = false;
        for i in 0..60u32 {
            let pl = p.plan(&[1, 2, 100 + i], &mut |k| ((0..k as u32).collect(), vec![(0.999, 1.0); k]));
            p.learn(&pl, pl.draft.len(), 2.5);
        }
        assert!((p.d_costk[7] - 2.5).abs() < 0.05, "{:?}", p.d_costk);
        assert!((p.d_costk[3] - d_cost0(3)).abs() < 0.2, "{:?}", p.d_costk);
    }

    /// KING_SPEC_DFORCE continua verificando os dk rascunhos, qualquer que seja a confianca.
    #[test]
    fn conf_dforce_keeps_k() {
        let mut p = Policy::new(Cost::measured(), true, 3);
        p.lookup = false;
        p.d_force = true;
        for i in 0..20u32 {
            let pl = p.plan(&[1, 2, 100 + i], &mut |_| (vec![7, 8, 9], vec![(0.1, 0.1); 3]));
            assert_eq!((pl.src, pl.draft.len()), (Src::Dflash, 3));
            p.learn(&pl, 0, 1.5);
        }
    }

    /// Um passo travado nao prende o V(1) la em cima (a amostra entra limitada a 2x a media).
    #[test]
    fn observe_v_outlier() {
        let mut p = Policy::new(Cost::measured(), true, 3);
        let v0 = p.cost.v(1);
        p.observe_v(1, 570.0);
        assert!((p.cost.v(1) - 1.1 * v0).abs() < 1e-9, "{}", p.cost.v(1));
        for _ in 0..60 { p.observe_v(1, 5.6); }
        assert!((p.cost.v(1) - 5.6).abs() < 0.01);
        for _ in 0..30 { p.observe_v(4, 13.0); }
        assert!((p.cost.v(4) - 13.0).abs() < 0.1);
    }

    /// Um tamanho que um trecho lento deixou caro volta quando nao e mais medido (log do usuario, 2026-12-10): o rascunho
    /// de 3 a 6,63 ms e o V(4) a 30 ms, depois so rascunhos de 7 e passos de T = 8 no custo normal.
    #[test]
    fn stale_cost_recovers() {
        let mut p = Policy::new(Cost::measured(), true, 7);
        p.lookup = false;
        // um rascunho travado entra limitado a 2x
        let pl = p.plan(&[1, 2, 99], &mut |k| ((0..k as u32).collect(), vec![(0.999, 1.0); k]));
        assert_eq!(p.last_dk, 3);
        p.learn(&pl, pl.draft.len(), 500.0);
        assert!((p.d_costk[3] - 1.1 * d_cost0(3)).abs() < 1e-9, "{:?}", p.d_costk);
        p.d_costk[3] = 6.63;
        p.cost.0[4] = 30.0;
        let v8 = p.cost.v(8);
        for i in 0..300u32 {
            let pl = p.plan(&[1, 2, 100 + i], &mut |k| ((0..k as u32).collect(), vec![(0.999, 1.0); k]));
            p.learn(&pl, pl.draft.len(), d_cost0(7));
            p.observe_v(8, v8);
        }
        assert!((p.d_costk[3] - d_cost0(3)).abs() < 0.1, "{:?}", p.d_costk);
        assert!((p.cost.v(4) - Cost::measured().v(4)).abs() < 0.5, "{:?}", p.cost);
        // com o drafter inseguro o tamanho volta a ser 3
        let mut asked = vec![];
        for i in 0..10u32 {
            let pl = p.plan(&[1, 2, 500 + i], &mut |k| { asked.push(k); ((0..k as u32).collect(), vec![(0.6, 1.0); k]) });
            p.learn(&pl, pl.draft.len(), d_cost0(*asked.last().unwrap()));
        }
        assert_eq!(asked.last(), Some(&3), "{asked:?}");
    }
}
