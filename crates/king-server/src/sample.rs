//! Sampling no host sobre a copia dos logits, e o corte por strings de parada.
//!
//! Ordem: penalidade de repeticao -> temperatura -> top-k -> softmax -> min-p -> top-p (como HF/vLLM: a temperatura vem
//! antes dos cortes). Tokens com logit/T mais de `CUT` abaixo do maximo pesam < e^-25 cada e ficam de fora antes de tudo:
//! a varredura de 248k logits vira uma passada so, e o resto trabalha sobre poucos candidatos.

const CUT: f32 = 25.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// 0 = greedy (argmax, o caminho do `king --prompt`).
    pub temperature: f32,
    /// 0 = sem corte.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: Option<u64>,
    /// 1 = desligada. Como o llama.cpp: logit > 0 divide, < 0 multiplica, nos ultimos `repeat_last_n` tokens.
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
}

impl Default for Params {
    /// Padroes do llama-server.
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, seed: None, repeat_penalty: 1.0, repeat_last_n: 64 }
    }
}

/// splitmix64: semente -> sequencia reproduzivel.
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed) }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniforme em [0, 1).
    pub fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }
}

/// Sorteia um token de `logits` (modificado no lugar pela penalidade). `recent` = tokens anteriores (prompt + gerados).
/// `cand` e um buffer reutilizado entre chamadas.
pub fn sample(logits: &mut [f32], recent: &[u32], p: &Params, rng: &mut Rng, cand: &mut Vec<(u32, f32)>) -> u32 {
    if p.repeat_penalty != 1.0 && p.repeat_last_n > 0 {
        for &t in &penalty_ids(recent, p) {
            if let Some(l) = logits.get_mut(t as usize) { *l = if *l > 0.0 { *l / p.repeat_penalty } else { *l * p.repeat_penalty }; }
        }
    }
    let mx = max_of(logits);
    if p.temperature <= 0.0 {
        return logits.iter().position(|&l| l == mx).unwrap_or(0) as u32;
    }
    let inv_t = 1.0 / p.temperature;
    let cut = mx - CUT * p.temperature;
    cand.clear();
    // blocos de 16: o teste do bloco vetoriza, e quase nenhum bloco tem candidato
    for (k, c) in logits.chunks(16).enumerate() {
        if c.iter().fold(false, |a, &l| a | (l >= cut)) {
            for (j, &l) in c.iter().enumerate() {
                if l >= cut { cand.push(((k * 16 + j) as u32, (l - mx) * inv_t)); }
            }
        }
    }
    let desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if p.top_k > 0 && cand.len() > p.top_k {
        cand.select_nth_unstable_by(p.top_k - 1, desc);
        cand.truncate(p.top_k);
    }
    cand.sort_unstable_by(desc);
    // softmax (o maior ja e 0 depois de subtrair mx)
    let mut sum = 0f64;
    for c in cand.iter_mut() { c.1 = c.1.exp(); sum += c.1 as f64; }
    let keep = keep_of(cand, sum, p);
    let total: f64 = cand[..keep].iter().map(|c| c.1 as f64).sum();
    let mut u = rng.f64() * total;
    for c in &cand[..keep] {
        u -= c.1 as f64;
        if u < 0.0 { return c.0; }
    }
    cand[keep - 1].0
}

/// Quantos dos candidatos (pesos ja exponenciados, em ordem decrescente, soma `sum`) sobram depois de min-p e top-p.
fn keep_of(cand: &[(u32, f32)], sum: f64, p: &Params) -> usize {
    let pmax = cand[0].1 as f64 / sum;
    let mut keep = cand.len();
    if p.min_p > 0.0 {
        let lim = p.min_p as f64 * pmax * sum;
        keep = cand.iter().take_while(|c| c.1 as f64 >= lim).count().max(1);
    }
    if p.top_p < 1.0 {
        let (mut acc, lim) = (0f64, p.top_p as f64 * sum);
        for (i, c) in cand[..keep].iter().enumerate() {
            acc += c.1 as f64;
            if acc >= lim { keep = i + 1; break; }
        }
    }
    keep
}

/// A distribuicao de onde `sample` acabou de sortear (`cand` como ele deixou): (id, probabilidade) dos que sobraram aos
/// cortes, normalizada. So para o dump de `KING_DUMP_PROBS`.
pub fn last_dist(cand: &[(u32, f32)], p: &Params) -> Vec<(u32, f32)> {
    let sum: f64 = cand.iter().map(|c| c.1 as f64).sum();
    let keep = keep_of(cand, sum, p);
    let total: f64 = cand[..keep].iter().map(|c| c.1 as f64).sum();
    cand[..keep].iter().map(|c| (c.0, (c.1 as f64 / total) as f32)).collect()
}

/// Os tokens que a penalidade de repeticao atinge: os ultimos `repeat_last_n` de `recent`, sem repeticao (vazio com a
/// penalidade desligada).
pub fn penalty_ids(recent: &[u32], p: &Params) -> Vec<u32> {
    if p.repeat_penalty == 1.0 || p.repeat_last_n == 0 { return vec![]; }
    let mut seen = recent[recent.len().saturating_sub(p.repeat_last_n)..].to_vec();
    seen.sort_unstable();
    seen.dedup();
    seen
}

/// Maximo em 16 pistas (vetoriza; `f32::max` em `fold` nao).
fn max_of(l: &[f32]) -> f32 {
    let mut m = [f32::NEG_INFINITY; 16];
    let ch = l.chunks_exact(16);
    let rest = ch.remainder();
    for c in ch {
        for i in 0..16 { m[i] = if c[i] > m[i] { c[i] } else { m[i] }; }
    }
    rest.iter().chain(m.iter()).fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a })
}

/// Corte por strings de parada num fluxo de texto: segura o fim que ainda pode virar uma delas.
#[derive(Default)]
pub struct Stopper {
    stops: Vec<String>,
    held: String,
}

impl Stopper {
    pub fn new(stops: Vec<String>) -> Self { Self { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: String::new() } }

    /// Recebe texto novo; devolve (texto liberado, parada encontrada). Com parada, o texto vai ate antes dela e o resto
    /// e descartado.
    pub fn push(&mut self, text: &str) -> (String, Option<String>) {
        self.held.push_str(text);
        let hit = self.stops.iter().filter_map(|s| self.held.find(s.as_str()).map(|i| (i, s))).min_by_key(|x| x.0);
        if let Some((i, s)) = hit {
            let out = self.held[..i].to_string();
            let s = s.clone();
            self.held.clear();
            return (out, Some(s));
        }
        // maior sufixo de `held` que e prefixo de alguma parada (em fronteira de caractere)
        let mut keep = 0;
        for s in &self.stops {
            for k in (1..s.len().min(self.held.len() + 1)).rev() {
                if k > keep && s.is_char_boundary(k) && self.held.is_char_boundary(self.held.len() - k) && self.held.ends_with(&s[..k]) { keep = k; break; }
            }
        }
        let out = self.held[..self.held.len() - keep].to_string();
        self.held.drain(..self.held.len() - keep);
        (out, None)
    }

    /// Fim do fluxo: o que estava seguro sai.
    pub fn finish(&mut self) -> String { std::mem::take(&mut self.held) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits() -> Vec<f32> {
        let mut l = vec![-20.0f32; 1000];
        l[7] = 5.0; l[3] = 4.0; l[9] = 3.0; l[500] = 1.0;
        l
    }

    #[test]
    fn greedy_is_argmax() {
        let p = Params { temperature: 0.0, ..Default::default() };
        let (mut rng, mut c) = (Rng::new(1), vec![]);
        assert_eq!(sample(&mut logits(), &[], &p, &mut rng, &mut c), 7);
    }

    #[test]
    fn top_k_1_and_seed_reproduces() {
        let (mut rng, mut c) = (Rng::new(1), vec![]);
        let p = Params { temperature: 1.0, top_k: 1, top_p: 1.0, min_p: 0.0, ..Default::default() };
        for _ in 0..50 { assert_eq!(sample(&mut logits(), &[], &p, &mut rng, &mut c), 7); }
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let run = |seed| { let mut r = Rng::new(seed); (0..200).map(|_| sample(&mut logits(), &[], &p, &mut r, &mut vec![])).collect::<Vec<_>>() };
        assert_eq!(run(42), run(42));
        assert_ne!(run(42), run(43));
    }

    /// Frequencias batem com o softmax a T = 1 entre os 4 candidatos (o resto fica abaixo do corte).
    #[test]
    fn frequencies_follow_softmax() {
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let (mut rng, mut c) = (Rng::new(7), vec![]);
        let mut n = [0usize; 1000];
        let iters = 40000;
        for _ in 0..iters { n[sample(&mut logits(), &[], &p, &mut rng, &mut c) as usize] += 1; }
        let z: f64 = [5.0f64, 4.0, 3.0, 1.0].iter().map(|x| x.exp()).sum();
        for (t, l) in [(7usize, 5.0f64), (3, 4.0), (9, 3.0), (500, 1.0)] {
            let f = n[t] as f64 / iters as f64;
            assert!((f - l.exp() / z).abs() < 0.01, "token {t}: {f} vs {}", l.exp() / z);
        }
        assert_eq!(n.iter().sum::<usize>(), iters);
    }

    #[test]
    fn top_p_and_min_p_cut() {
        let (mut rng, mut c) = (Rng::new(3), vec![]);
        // p(7) = 0.64 a T = 1: top_p 0.5 deixa so ele
        let p = Params { temperature: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0, ..Default::default() };
        for _ in 0..100 { assert_eq!(sample(&mut logits(), &[], &p, &mut rng, &mut c), 7); }
        // min_p 0.3: p(3)/p(7) = e^-1 = 0.37 fica, p(9)/p(7) = 0.14 sai
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.3, ..Default::default() };
        for _ in 0..200 { assert!([7, 3].contains(&sample(&mut logits(), &[], &p, &mut rng, &mut c))); }
    }

    #[test]
    fn last_dist_is_the_cut_softmax() {
        let (mut rng, mut c) = (Rng::new(3), vec![]);
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.3, ..Default::default() };
        sample(&mut logits(), &[], &p, &mut rng, &mut c);
        let d = last_dist(&c, &p);
        let e = 1f32 / (1.0 + (-1f32).exp());
        assert_eq!(d.iter().map(|x| x.0).collect::<Vec<_>>(), [7, 3]);
        assert!((d[0].1 - e).abs() < 1e-6 && (d[1].1 - (1.0 - e)).abs() < 1e-6, "{d:?}");
    }

    #[test]
    fn repeat_penalty_changes_argmax() {
        let p = Params { temperature: 0.0, repeat_penalty: 2.0, ..Default::default() };
        let (mut rng, mut c) = (Rng::new(1), vec![]);
        // 5 / 2 = 2.5 < 4
        assert_eq!(sample(&mut logits(), &[7, 7], &p, &mut rng, &mut c), 3);
    }

    /// Custo do sampling no host sobre 248320 logits (`cargo test --release -p king-server -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn bench_sample() {
        // como logits de verdade: a massa bem abaixo de uns poucos picos
        let mut r = Rng::new(5);
        let mut base: Vec<f32> = (0..248320).map(|_| (r.f64() * 10.0 - 10.0) as f32).collect();
        for (i, v) in [(77usize, 20.0f32), (1234, 18.5), (99999, 17.0), (200000, 15.0)] { base[i] = v; }
        let p = Params { temperature: 0.7, top_p: 0.9, ..Default::default() };
        let (mut l, mut c) = (base.clone(), vec![]);
        let t = std::time::Instant::now();
        for _ in 0..200 { l.copy_from_slice(&base); sample(&mut l, &[], &p, &mut r, &mut c); }
        let t1 = t.elapsed().as_secs_f64() / 200.0 * 1e3;
        let t = std::time::Instant::now();
        for _ in 0..200 { l.copy_from_slice(&base); }
        let t0 = t.elapsed().as_secs_f64() / 200.0 * 1e3;
        println!("sample: {:.3} ms (copia {t0:.3} ms)", t1 - t0);
    }

    /// Logits sinteticos com a forma dos de verdade: massa larga bem abaixo de um punhado de picos. `spread` abre a massa
    /// (mais candidatos no corte de 25 T); `step` > 0 arredonda para multiplos dele (empates, para o desempate por indice).
    fn synth(seed: u64, spread: f64, step: f32) -> Vec<f32> {
        let mut r = Rng::new(seed);
        let mut l: Vec<f32> = (0..248320).map(|_| {
            // soma de 4 uniformes: quase normal
            let g = (0..4).map(|_| r.f64()).sum::<f64>() - 2.0;
            (g * spread) as f32
        }).collect();
        for k in 0..12 { let i = (r.next_u64() % 248320) as usize; l[i] = 18.0 - k as f32 * 0.7; }
        if step > 0.0 { for v in l.iter_mut() { *v = (*v / step).round() * step; } }
        l
    }

    /// Sampling na GPU sobre uma copia dos logits (sobe de novo a cada chamada: a penalidade muda no lugar).
    struct Gpu { s: king_cuda::Stream, k: king_model::sampler::GpuSampler, lg: king_cuda::DevBuf, tok: king_cuda::DevBuf, _d: king_cuda::Device }
    impl Gpu {
        fn new() -> Option<Self> {
            let d = king_cuda::Device::new().map_err(|e| eprintln!("SKIP: sem GPU ({e})")).ok()?;
            let s = king_cuda::Stream::new().unwrap();
            let k = king_model::sampler::GpuSampler::new(&s).unwrap();
            Some(Self { lg: king_cuda::DevBuf::new(248320 * 4).unwrap(), tok: king_cuda::DevBuf::new(4).unwrap(), s, k, _d: d })
        }
        /// O id, ou `None` (candidatos demais para a GPU).
        fn pick(&self, l: &[f32], recent: &[u32], p: &Params, u: f64) -> Option<u32> {
            self.s.copy_htod(&self.lg, l).unwrap();
            let ids = penalty_ids(recent, p);
            let gs = king_model::sampler::GpuSample { temperature: p.temperature, top_k: p.top_k, top_p: p.top_p, min_p: p.min_p,
                                                      penalty: p.repeat_penalty, pen_ids: &ids, u };
            self.k.enqueue(&self.s, &self.lg, &self.tok, 0, &gs).unwrap();
            let mut id = [0i32];
            self.s.copy_dtoh(&mut id, &self.tok).unwrap();
            self.s.sync().unwrap();
            (id[0] >= 0).then_some(id[0] as u32)
        }
    }

    /// O sampling da GPU (`king_model::sampler`) da o mesmo token que o do host com o mesmo uniforme, em todas as
    /// combinacoes de parametros; `None` (o host sorteia) so sem top-k pequeno nem min-p e com mais de 8192 candidatos.
    /// Pula sem GPU.
    #[test]
    fn gpu_matches_host() {
        let Some(g) = Gpu::new() else { return };
        let recent: Vec<u32> = (0..300u64).map(|i| (i * 7919 % 248320) as u32).chain([5, 5, 5]).collect();
        let (mut cand, mut n, mut over) = (vec![], 0usize, 0usize);
        for (li, (spread, step)) in [(2.0, 0.0), (5.0, 0.0), (3.0, 0.5), (8.0, 0.0)].into_iter().enumerate() {
            let base = synth(100 + li as u64, spread, step);
            // metade dos picos tambem na janela da penalidade
            let peaks: Vec<u32> = base.iter().enumerate().filter(|x| *x.1 > 9.0).map(|x| x.0 as u32).step_by(2).collect();
            let recent: Vec<u32> = recent.iter().copied().chain(peaks).collect();
            for t in [0.0f32, 0.3, 0.7, 1.0, 1.6] {
                for (k, tp, mp) in [(40, 0.95, 0.05), (0, 1.0, 0.0), (0, 0.9, 0.0), (1, 1.0, 0.0), (5000, 0.5, 0.0), (0, 1.0, 0.3), (40, 1.0, 0.0)] {
                    for pen in [1.0f32, 1.3] {
                        let p = Params { temperature: t, top_k: k, top_p: tp, min_p: mp, seed: None, repeat_penalty: pen, repeat_last_n: 64 };
                        for seed in 0..6u64 {
                            let u = Rng::new(seed).f64();
                            let want = sample(&mut base.clone(), &recent, &p, &mut Rng::new(seed), &mut cand);
                            n += 1;
                            match g.pick(&base, &recent, &p, u) {
                                Some(got) => assert_eq!(got, want, "spread {spread} step {step} {p:?} u {u}"),
                                None => {
                                    // so com candidatos demais (contados como o host corta)
                                    let mut l = base.clone();
                                    for &i in &penalty_ids(&recent, &p) { let v = &mut l[i as usize]; *v = if *v > 0.0 { *v / pen } else { *v * pen }; }
                                    let mx = max_of(&l);
                                    let nc = l.iter().filter(|&&v| v >= mx - CUT * t).count();
                                    // e so quando o que sobra pode ser grande: sem top-k pequeno e sem min-p
                                    assert!(t > 0.0 && nc > 8192 && (k == 0 || k > 8192 / 2) && mp == 0.0, "None com {nc} candidatos ({p:?})");
                                    over += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("gpu_matches_host: {n} sorteios, {over} acima da capacidade da GPU");
    }

    /// Frequencias da GPU batem com o softmax (como `frequencies_follow_softmax`, com os uniformes do splitmix64).
    #[test]
    fn gpu_frequencies_follow_softmax() {
        let Some(g) = Gpu::new() else { return };
        let mut l = vec![-30.0f32; 248320];
        l[7] = 5.0; l[3] = 4.0; l[9] = 3.0; l[500] = 1.0;
        let p = Params { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
        let (mut rng, mut n, iters) = (Rng::new(11), [0usize; 501], 4000);
        for _ in 0..iters { n[g.pick(&l, &[], &p, rng.f64()).unwrap() as usize] += 1; }
        let z: f64 = [5.0f64, 4.0, 3.0, 1.0].iter().map(|x| x.exp()).sum();
        for (t, v) in [(7usize, 5.0f64), (3, 4.0), (9, 3.0), (500, 1.0)] {
            let f = n[t] as f64 / iters as f64;
            assert!((f - v.exp() / z).abs() < 0.025, "token {t}: {f} vs {}", v.exp() / z);
        }
        assert_eq!(n.iter().sum::<usize>(), iters);
    }

    /// Com logits de verdade (`KING_MODEL`): a cada passo de um decode greedy, o sorteio da GPU (`Model::sample_logits`)
    /// da o mesmo token que o do host com o mesmo uniforme, e diz quantos candidatos o corte de 25 T deixa. Pula sem modelo.
    #[test]
    fn gpu_matches_host_real_logits() {
        use king_model::forward::{GpuSample, Mode, Model};
        let Some(path) = king_model::test_model() else { return };
        let g = king_gguf::Gguf::open(&path).unwrap();
        let tok = crate::tokenizer(&g).unwrap();
        let w = tok.encode("<|im_start|>user\nEscreva um poema curto sobre o mar e explique a metrica.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
        let mut m = Model::new(&g, Mode::Resident, 4096).unwrap();
        let (mut next, _) = m.prefill(&w, None, &mut |_, _| Ok(())).unwrap();
        // a penalidade por ultimo: ela muda os logits do dispositivo no lugar
        let sets = [(0.8f32, 40usize, 0.95f32, 0.05f32, 1.0f32), (0.7, 40, 0.9, 0.0, 1.0), (0.7, 0, 0.9, 0.0, 1.0),
                    (1.0, 0, 0.95, 0.0, 1.0), (1.0, 0, 1.0, 0.05, 1.0), (0.6, 20, 0.95, 0.0, 1.1)];
        let (mut hist, mut cand) = (w.clone(), vec![]);
        let (mut ncs, mut nls, mut fb) = (vec![vec![]; sets.len()], vec![vec![]; sets.len()], vec![0usize; sets.len()]);
        for step in 0..48u64 {
            let base = m.logits().unwrap();
            for (si, &(t, k, tp, mp, pen)) in sets.iter().enumerate() {
                let p = Params { temperature: t, top_k: k, top_p: tp, min_p: mp, seed: None, repeat_penalty: pen, repeat_last_n: 64 };
                let seed = step * 31 + si as u64;
                let want = sample(&mut base.clone(), &hist, &p, &mut Rng::new(seed), &mut cand);
                let ids = penalty_ids(&hist, &p);
                let gs = GpuSample { temperature: t, top_k: k, top_p: tp, min_p: mp, penalty: pen, pen_ids: &ids, u: Rng::new(seed).f64() };
                match m.sample_logits(&gs).unwrap() {
                    Some(got) => assert_eq!(got, want, "passo {step} {p:?}"),
                    None => { assert!(k == 0 && mp == 0.0, "None com top-k/min-p ({p:?})"); fb[si] += 1; }
                }
                let (nc, nl) = m.sample_candidates().unwrap();
                ncs[si].push(nc); nls[si].push(nl);
            }
            // avanca com o argmax (o `next` do greedy e o mesmo do host: `sample` a T = 0 com a penalidade desligada)
            hist.push(next);
            next = m.decode(next).unwrap();
        }
        for (si, s) in sets.iter().enumerate() {
            let med = |v: &mut Vec<u32>| { v.sort_unstable(); (v[v.len() / 2], v[v.len() - 1]) };
            let ((cm, cx), (lm, lx)) = (med(&mut ncs[si]), med(&mut nls[si]));
            eprintln!("{s:?}: candidatos mediana {cm} max {cx}; ordenados mediana {lm} max {lx}; {} de 48 no host", fb[si]);
        }
    }

    /// Custo do sampling na GPU sobre 248320 logits, por chamada (enfileirar + sync; `-- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn bench_gpu_sample() {
        let Some(g) = Gpu::new() else { return };
        for (name, spread) in [("picos", 2.0), ("massa larga", 5.0)] {
            let base = synth(5, spread, 0.0);
            g.s.copy_htod(&g.lg, &base).unwrap();
            for (t, k, tp, mp) in [(0.0f32, 0, 1.0, 0.0), (0.7, 40, 0.9, 0.05), (1.0, 0, 0.95, 0.0)] {
                let gs = king_model::sampler::GpuSample { temperature: t, top_k: k, top_p: tp, min_p: mp, penalty: 1.0, pen_ids: &[], u: 0.5 };
                let mut id = [0i32];
                for _ in 0..20 { g.k.enqueue(&g.s, &g.lg, &g.tok, 0, &gs).unwrap(); }
                g.s.sync().unwrap();
                let it = 500;
                let t0 = std::time::Instant::now();
                for _ in 0..it { g.k.enqueue(&g.s, &g.lg, &g.tok, 0, &gs).unwrap(); g.s.copy_dtoh(&mut id, &g.tok).unwrap(); g.s.sync().unwrap(); }
                let ms = t0.elapsed().as_secs_f64() / it as f64 * 1e3;
                let (nc, nl) = g.k.last_candidates(&g.s).unwrap();
                eprintln!("{name}: T {t} top_k {k} top_p {tp} min_p {mp}: {ms:.4} ms por sorteio ({nc} candidatos, {nl} ordenados)");
            }
        }
    }

    #[test]
    fn stopper_holds_partial_and_cuts() {
        let mut s = Stopper::new(vec!["END".into(), "\n\n".into()]);
        assert_eq!(s.push("ab"), ("ab".into(), None));
        assert_eq!(s.push("cE"), ("c".into(), None));
        assert_eq!(s.push("N"), ("".into(), None));
        assert_eq!(s.push("Dxyz"), ("".into(), Some("END".into())));
        let mut s = Stopper::new(vec!["END".into()]);
        assert_eq!(s.push("aEN"), ("a".into(), None));
        assert_eq!(s.push("x"), ("ENx".into(), None));
        assert_eq!(s.push("E"), ("".into(), None));
        assert_eq!(s.finish(), "E");
        let mut s = Stopper::new(vec!["ção".into()]);
        assert_eq!(s.push("açã"), ("a".into(), None));
        assert_eq!(s.push("o!"), ("".into(), Some("ção".into())));
        let mut s = Stopper::new(vec![]);
        assert_eq!(s.push("tudo"), ("tudo".into(), None));
    }
}
