//! Especulativo guloso do Muse Glimmer com o drafter DFlash2 (`muse_df`), o driver do llama.cpp
//! (`common/speculative.cpp`, temperatura 0) sobre `Muse::verify` / `commit` e `MuseDraft::inject` / `propose`.
//!
//! Por rodada, com a ancora (o ultimo token emitido, ainda fora dos dois caches) na posicao `pos`:
//! 1. `propose(ancora, pos, k)`: k rascunhos;
//! 2. `verify([ancora, rascunhos], pos)`: o argmax do alvo em cada linha;
//! 3. aceita o maior prefixo a em que rascunho i == argmax da linha i; emite os a e o argmax da linha a (o bonus);
//! 4. `commit(a + 1)` grava o K/V da ancora e dos aceitos no alvo, `inject` as features das mesmas linhas no drafter;
//! 5. o bonus e a proxima ancora, em pos + a + 1.
//!
//! A saida e a do decode guloso (a menos de empates que a ordem das somas do verify e do decode desfaz diferente).
use crate::muse::{Muse, VMAX};
use crate::muse_df::MuseDraft;

type Res<T> = Result<T, String>;

/// Aceitos por rodada (sem o bonus) e o tamanho do rascunho de cada uma.
#[derive(Default, Debug)]
pub struct Stats {
    pub drafted: Vec<usize>, pub accepted: Vec<usize>,
    /// `conf` do lattice de cada rodada (a probabilidade de cada rascunho no drafter) e os ms de propose / verify /
    /// commit + inject, para calibrar a politica de k
    pub conf: Vec<Vec<f32>>, pub ms: Vec<[f32; 3]>,
}
impl Stats {
    pub fn rounds(&self) -> usize { self.accepted.len() }
    pub fn n_drafted(&self) -> usize { self.drafted.iter().sum() }
    pub fn n_accepted(&self) -> usize { self.accepted.iter().sum() }
}

/// P(rascunho i aceito | os anteriores aceitos) por faixa de 0,1 do `conf` do lattice, medida nos 4 prompts do bench
/// (591 rodadas greedy, k = 15; logs/muse-k): o drafter e bem calibrado so acima de 0,9. E o ponto de partida do `Cut`,
/// que aprende a taxa do pedido (com conf >= 0,9 o JSON aceita 99 %, a prosa 88 %).
const ACC: [f32; 10] = [0.05, 0.07, 0.20, 0.22, 0.29, 0.33, 0.50, 0.55, 0.66, 0.95];
/// Peso da tabela `ACC` em rascunhos observados.
const PRIOR: f32 = 16.0;

/// O corte dos rascunhos pela confianca do drafter: verifica o k que maximiza os tokens esperados por custo,
/// (1 + E[aceitos ate k]) / (cols + k), com E pela taxa de aceitacao de cada faixa de `conf` (a `ACC`, ajustada pelo que o
/// pedido aceitou). `cols` = o custo fixo da rodada em colunas do verify: propose (~5,4 ms) + verify(T) (~28,2 + 0,2 T ms,
/// `muse_bench` com QR_MUSE_VB) dao ~170; trocar de T entre rodadas custa ~0,5-1 ms (outro graph), entao o padrao e
/// mais alto (QR_MUSE_KCOLS). QR_MUSE_KCUT=0: todos os rascunhos.
pub struct Cut { hit: [f32; 10], n: [f32; 10], cols: f32, on: bool }

impl Default for Cut { fn default() -> Self { Self::new() } }

impl Cut {
    pub fn new() -> Self {
        let cols = std::env::var("QR_MUSE_KCOLS").ok().and_then(|v| v.parse().ok()).unwrap_or(400.0);
        Cut { hit: ACC.map(|a| a * PRIOR), n: [PRIOR; 10], cols, on: !std::env::var("QR_MUSE_KCUT").is_ok_and(|v| v == "0") }
    }

    fn bin(c: f32) -> usize { ((c.max(0.0) * 10.0) as usize).min(9) }

    /// Quantos dos rascunhos (com o `conf` de cada um) verificar: 1..=conf.len() (0 sem rascunhos).
    pub fn k(&self, conf: &[f32]) -> usize {
        if !self.on || conf.is_empty() { return conf.len(); }
        let (mut p, mut e, mut best, mut bk) = (1f32, 0f32, 0f32, 1);
        for (i, &c) in conf.iter().enumerate() {
            let b = Self::bin(c);
            p *= self.hit[b] / self.n[b];
            e += p;
            let v = (1.0 + e) / (self.cols + (i + 1) as f32);
            if v > best { (best, bk) = (v, i + 1); }
        }
        bk
    }

    /// Depois do verify de `k` rascunhos com `a` aceitos: os rascunhos 0..a vingaram, o `a` (se verificado) nao.
    pub fn learn(&mut self, conf: &[f32], k: usize, a: usize) {
        for (i, &c) in conf.iter().enumerate().take(k.min(a + 1)) {
            let b = Self::bin(c);
            self.n[b] += 1.0;
            if i < a { self.hit[b] += 1.0; }
        }
    }
}

/// Liga o gancho das features no alvo (as camadas que o drafter le).
pub fn hook(m: &mut Muse, d: &MuseDraft) -> Res<()> {
    let tl: Vec<usize> = d.hp.target_layers.iter().map(|&l| l as usize).collect();
    m.set_hook(&tl)
}

/// Prefill de `prompt` na posicao 0, chunk a chunk, injetando as features de cada um no drafter. Devolve o primeiro
/// token (o argmax do ultimo). Pede `hook` antes.
pub fn prefill(m: &mut Muse, d: &mut MuseDraft, prompt: &[u32]) -> Res<u32> {
    if prompt.is_empty() { return Err("muse_spec: prompt vazio".into()); }
    d.truncate(0);
    let mut tok = 0;
    for (i, ch) in prompt.chunks(m.chunk).enumerate() {
        let p0 = i * m.chunk;
        tok = m.prefill(ch, p0, None)?;
        d.inject(m, m.feats().ok_or("muse_spec: alvo sem gancho (hook)")?, ch.len(), p0)?;
    }
    Ok(tok)
}

/// Gera a partir de `first` (o token que o prefill devolveu) na posicao `pos` ate `n` tokens no total (contando `first`)
/// ou um token de `stop` (incluido na saida), com rascunhos de ate `k` tokens (1..=15).
pub fn generate(m: &mut Muse, d: &mut MuseDraft, first: u32, mut pos: usize, n: usize, k: usize, stop: &[u32]) -> Res<(Vec<u32>, Stats)> {
    if k == 0 || k >= VMAX { return Err(format!("muse_spec: k = {k} fora de 1..={}", VMAX - 1)); }
    let mut out = vec![first];
    let mut st = Stats::default();
    let mut anchor = first;
    let mut cut = Cut::new();
    while out.len() < n && !stop.contains(&first) {
        // a ancora mais k rascunhos cabem no contexto; o ultimo bonus pode ir ate n
        let kk = k.min(n - out.len()).min(m.ctx.saturating_sub(pos + 1));
        if kk == 0 { break; }
        let t0 = std::time::Instant::now();
        let mut drafts = d.propose(m, anchor, pos, kk)?;
        let t1 = std::time::Instant::now();
        let conf = d.lattice().map_or(vec![], |l| l.conf.clone());
        drafts.truncate(cut.k(&conf));
        let kk = drafts.len();
        let mut block = Vec::with_capacity(kk + 1);
        block.push(anchor);
        block.extend_from_slice(&drafts);
        let ids = m.verify(&block, pos)?;
        let t2 = std::time::Instant::now();
        let a = drafts.iter().zip(&ids).take_while(|(x, y)| x == y).count();
        cut.learn(&conf, kk, a);
        m.commit(a + 1)?;
        d.inject(m, m.feats().ok_or("muse_spec: alvo sem gancho (hook)")?, a + 1, pos)?;
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f32() * 1e3;
        st.ms.push([ms(t0, t1), ms(t1, t2), ms(t2, std::time::Instant::now())]);
        st.conf.push(conf);
        st.drafted.push(kk);
        st.accepted.push(a);
        for &t in &ids[..=a] {
            out.push(t);
            if out.len() == n || stop.contains(&t) { return Ok((out, st)); }
        }
        anchor = ids[a];
        pos += a + 1;
    }
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse::test_model;
    use crate::muse_df::test_draft;
    use king_cuda::Device;
    use king_gguf::Gguf;

    #[test]
    fn cut_keeps_confident_drafts() {
        let mut c = Cut { hit: ACC.map(|a| a * PRIOR), n: [PRIOR; 10], cols: 400.0, on: true };
        assert_eq!(c.k(&[0.99; 15]), 15);
        assert!(c.k(&[0.15; 15]) <= 2);
        assert_eq!(c.k(&[]), 0);
        // dois rascunhos de conf baixa seguidos: a cauda depois deles quase nao vinga
        let mid = [0.99, 0.99, 0.15, 0.15, 0.99, 0.99, 0.99, 0.99];
        let k0 = c.k(&mid);
        assert!(k0 <= 3, "{k0}");
        // um pedido em que a faixa de 0,1 sempre vinga: aprende e deixa de cortar
        for _ in 0..200 { c.learn(&[0.15; 4], 4, 4); }
        assert_eq!(c.k(&mid), mid.len());
    }

    fn id_list(meta: &str, key: &str) -> Vec<u32> {
        let i = meta.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("{key} ausente"));
        let r = &meta[i..];
        let (a, b) = (r.find('[').unwrap(), r.find(']').unwrap());
        r[a + 1..b].split(',').map(|v| v.trim().parse().unwrap()).collect()
    }

    /// argmax e a distancia ate o segundo maior.
    fn top2(l: &[f32]) -> (u32, f32) {
        let (mut i0, mut v0, mut v1) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, &v) in l.iter().enumerate() {
            if v > v0 { v1 = v0; v0 = v; i0 = i; } else if v > v1 { v1 = v; }
        }
        (i0 as u32, v0 - v1)
    }

    /// O especulativo emite a sequencia do decode guloso (golden `muse-df`: o prompt muse64 e as rodadas do llama.cpp).
    #[test]
    fn spec_matches_greedy() {
        let (Some(path), Some(dpath)) = (test_model(), test_draft()) else { return };
        let Some(dir) = crate::golden_dir("muse-df") else { eprintln!("SKIP: sem golden muse-df"); return };
        let meta = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let ids = id_list(&meta, "prompt_ids");
        let ref_spec = id_list(&meta, "generated_spec");
        let n = 64;
        let dev = Device::new().unwrap();
        let g = Gguf::open(&path).unwrap();
        let gd = Gguf::open(&dpath).unwrap();
        let mut m = Muse::load(&g, &dev, 4096).unwrap();
        // decode guloso: tokens e margem do argmax de cada passo
        let mut tok = m.prefill(&ids, 0, None).unwrap();
        let (mut greedy, mut margin) = (vec![tok], vec![top2(&m.read(&m.act.logits, m.vocab).unwrap()).1]);
        for i in 0..n - 1 {
            tok = m.step(tok, ids.len() + i).unwrap();
            greedy.push(tok);
            margin.push(top2(&m.read(&m.act.logits, m.vocab).unwrap()).1);
        }
        let mut d = MuseDraft::load(&gd, &dev, &m).unwrap();
        hook(&mut m, &d).unwrap();
        let first = prefill(&mut m, &mut d, &ids).unwrap();
        let t0 = std::time::Instant::now();
        let (out, st) = generate(&mut m, &mut d, first, ids.len(), n, 15, &[]).unwrap();
        let s = t0.elapsed().as_secs_f64();
        eprintln!("spec: {} tokens em {} rodadas, {:.1} t/s; aceitos {:?}", out.len(), st.rounds(), (out.len() - 1) as f64 / s, st.accepted);
        let same_llama = out.iter().zip(&ref_spec).take_while(|(a, b)| a == b).count();
        eprintln!("prefixo igual ao do llama.cpp: {same_llama} de {}", out.len().min(ref_spec.len()));
        assert_eq!(out.len(), n);
        match out.iter().zip(&greedy).position(|(a, b)| a != b) {
            None => eprintln!("spec == guloso nos {n} tokens"),
            Some(j) => {
                eprintln!("diverge no token {j}: spec {} guloso {} (margem do decode {:.3})", out[j], greedy[j], margin[j]);
                assert!(margin[j] < 0.1, "divergencia sem empate no token {j}");
            }
        }
        assert!(st.n_accepted() > 0, "nenhum rascunho aceito");
    }
}
