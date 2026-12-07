//! Decodificacao especulativa (docs/mtp-plan.md, Fase 1: resultado): rascunhadores e a politica que escolhe k.
//!
//! O laco (no `king --spec` e no king-server) e sempre o mesmo:
//! 1. a politica olha o historico e escolhe a fonte e k (0 = passo T = 1);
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
    /// Medido no King (docs/mtp-plan.md, Fase 1: resultado; contexto curto, 2026-12-07). T = 5 e 7 interpolados.
    pub fn measured() -> Self {
        let (v1, v2, v3, v4, v6, v8) = (4.78, 9.20, 10.91, 12.96, 17.06, 19.2);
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

/// O que a politica decidiu para um passo: fonte, rascunho (k = len) e o balde (para o `learn`).
pub struct Plan { pub src: Src, pub draft: Vec<u32>, bucket: usize }
impl Plan {
    /// Passo T = 1 (sem rascunho), para o `learn` quando o chamador desiste do rascunho.
    pub fn none() -> Self { Plan { src: Src::None, draft: vec![], bucket: 0 } }
}

/// Politica adaptX do estudo do lookup (docs/lookup-aceitacao.md; tools/lookup/sim.py) e o DFlash2 por cima:
/// - lookup: por balde de casamento e posicao j, P(aceita j | aceitou j - 1) aprendida online (prior 0,7 peso 2,
///   esquecimento 0,97 por passo com rascunho, sonda k = 1 depois de 32 casamentos sem rascunho); k maximiza
///   (1 + sum_j prod p) / V(k + 1) contra 1 / V(1), so com k em `KS`;
/// - sem lookup que pague (ou casamento < `dflash_min`): o DFlash2 com k fixo, se a media movel do que ele aceita pagar
///   V(k + 1) + o custo dele; senao, T = 1 (com uma sonda a cada 32 passos para reavaliar).
pub struct Policy {
    pub cost: Cost,
    tried: [[f64; KMAX + 1]; BUCKETS.len()],
    accd: [[f64; KMAX + 1]; BUCKETS.len()],
    skip: [u32; BUCKETS.len()],
    /// casamentos sem rascunho ate a proxima sonda, por balde (32 ..= 512)
    probe: [u32; BUCKETS.len()],
    lk: Lookup,
    /// DFlash2: k, media movel dos aceitos por passo, custo medio (ms), passos desde a ultima tentativa
    pub dk: usize,
    pub dflash: bool,
    pub dflash_min: usize,
    /// O lookup entra (KING_SPEC_SRC != dflash).
    pub lookup: bool,
    /// O DFlash2 sem o teste de custo: todo passo sem lookup longo vira rascunho dele (KING_SPEC_DFORCE, medicao).
    pub d_force: bool,
    d_acc: f64,
    pub d_cost: f64,
    d_skip: u32,
    /// passos sem pagar ate a proxima sonda do DFlash2 (32 ..= 512, dobra a cada sonda que nao pagou)
    d_probe: u32,
    /// Contadores (passos, rascunhados, aceitos, tokens) por fonte: [lookup, dflash]
    pub stats: [[u64; 4]; 2],
    pub t1_steps: u64,
}

impl Policy {
    pub fn new(cost: Cost, dflash: bool, dk: usize) -> Self {
        Policy { cost, tried: [[2.0; KMAX + 1]; BUCKETS.len()], accd: [[1.4; KMAX + 1]; BUCKETS.len()], skip: [0; BUCKETS.len()], probe: [32; BUCKETS.len()], lk: Lookup::new(),
                 dk: k_fit(dk.clamp(1, KMAX)), dflash, dflash_min: std::env::var("KING_SPEC_DMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(6),
                 lookup: true, d_force: false,
                 d_acc: 1.5, d_cost: 1.4, d_skip: 0, d_probe: 32, stats: [[0; 4]; 2], t1_steps: 0 }
    }

    /// O lookup sozinho (o adaptX): o rascunho e o balde, ou vazio.
    fn lookup(&mut self, hist: &[u32]) -> (Vec<u32>, usize, usize) {
        let (n, cont) = self.lk.find(hist);
        if n == 0 || cont.is_empty() { return (vec![], 0, 0); }
        let b = bucket(n);
        let c1 = self.cost.v(1);
        let (mut best, mut k, mut prod, mut e) = (1.0 / c1, 0usize, 1.0, 1.0);
        for j in 1..=cont.len().min(KMAX) {
            prod *= self.accd[b][j] / self.tried[b][j];
            e += prod;
            if KS.contains(&j) && e / self.cost.v(j + 1) > best { best = e / self.cost.v(j + 1); k = j; }
        }
        self.skip[b] = if k == 0 { self.skip[b] + 1 } else { 0 };
        // sonda: o V(T) medido e mais caro que o projetado no sim.py (k = 2 depois de 16): k = 1 depois de `probe[b]`
        // casamentos sem rascunho; sonda errada dobra o intervalo (ate 512), certa volta a 32 (`learn`)
        if self.skip[b] >= self.probe[b] { k = 1; self.skip[b] = 0; }
        (cont[..k].to_vec(), n, b)
    }

    /// Decide o passo. `dflash` = o rascunho do DFlash2 sob demanda (so chamado se a politica quiser ele).
    pub fn plan(&mut self, hist: &[u32], dflash: &mut dyn FnMut(usize) -> Vec<u32>) -> Plan {
        let (d, n, b) = if self.lookup { self.lookup(hist) } else { (vec![], 0, 0) };
        if !d.is_empty() && (n >= self.dflash_min || !self.dflash) { return Plan { src: Src::Lookup, draft: d, bucket: b }; }
        if self.dflash {
            let k = self.dk;
            let pays = self.d_force || (1.0 + self.d_acc) / (self.cost.v(k + 1) + self.d_cost) > 1.0 / self.cost.v(1);
            self.d_skip = if pays { 0 } else { self.d_skip + 1 };
            if pays || self.d_skip >= self.d_probe {
                self.d_skip = 0;
                let dd = dflash(k);
                if !dd.is_empty() { return Plan { src: Src::Dflash, draft: dd, bucket: 0 }; }
            }
        }
        if !d.is_empty() { return Plan { src: Src::Lookup, draft: d, bucket: b }; }
        Plan { src: Src::None, draft: vec![], bucket: 0 }
    }

    /// O resultado do passo: `a` rascunhos aceitos de `p.draft.len()`, `ms` do rascunho (DFlash2: o custo medido).
    pub fn learn(&mut self, p: &Plan, a: usize, ms: f64) {
        let k = p.draft.len();
        match p.src {
            Src::None => self.t1_steps += 1,
            Src::Lookup => {
                let b = p.bucket;
                for x in self.tried[b].iter_mut().chain(self.accd[b].iter_mut()) { *x *= 0.97; }
                for j in 1..=(a + 1).min(k) { self.tried[b][j] += 1.0; self.accd[b][j] += (j <= a) as u8 as f64; }
                self.probe[b] = if a > 0 { 32 } else { (self.probe[b] * 2).min(512) };
                let s = &mut self.stats[0]; s[0] += 1; s[1] += k as u64; s[2] += a as u64; s[3] += a as u64 + 1;
            }
            Src::Dflash => {
                self.d_acc = 0.9 * self.d_acc + 0.1 * a as f64;
                if ms > 0.0 { self.d_cost = 0.9 * self.d_cost + 0.1 * ms; }
                // a sonda pagou (tokens por ms acima do T = 1)? senao a proxima fica para o dobro de passos
                let paid = (1.0 + a as f64) / (self.cost.v(k + 1) + self.d_cost) > 1.0 / self.cost.v(1);
                self.d_probe = if paid { 32 } else { (self.d_probe * 2).min(512) };
                let s = &mut self.stats[1]; s[0] += 1; s[1] += k as u64; s[2] += a as u64; s[3] += a as u64 + 1;
            }
        }
    }

    /// Custo medido de uma verificacao de `t` colunas (ms de parede, com a sincronizacao): media movel sobre a tabela.
    /// O V(T) cresce com a profundidade (curto 13,3 ms em T = 4, ~15 com 29k de contexto); a tabela fixa subestimava.
    pub fn observe_v(&mut self, t: usize, ms: f64) {
        if (2..=KMAX + 1).contains(&t) && ms > 0.0 && ms < 1e3 { self.cost.0[t] = 0.9 * self.cost.0[t] + 0.1 * ms; }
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
        format!("lookup {}; dflash2 {}; T=1 {} passos", f(&st[0]), f(&st[1]), t1)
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
        let pl = p.plan(&[1, 2, 3, 4], &mut |_| vec![]);
        assert_eq!(pl.src, Src::None);
        assert_eq!(k_fit(4), 3);
        assert_eq!(k_fit(6), 5);
    }
}
