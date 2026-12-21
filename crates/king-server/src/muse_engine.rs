//! Motor do Muse Glimmer 1.5 (`general.architecture = muse-glimmer`) no king-server: prefill em chunks, decode pelo CUDA
//! graph ou, com o drafter DFlash2 (`--draft` / KING_DRAFT), o especulativo de `king_model::muse_spec` (greedy: aceita
//! enquanto rascunho == argmax; amostrado: sorteia cada linha do verify no host e aceita enquanto o sorteio == rascunho,
//! a mesma distribuicao do decode). Template e parser da saida (`<|start|>assistant to=...<|message|>`) em `muse_chat`.
//!
//! Cache de prompt de um slot: o estado vivo (prompt + gerado) e um retrato dos aneis SWA (alvo e drafter) no fim do
//! ultimo prompt. O cache global e por posicao; o anel de 2048 celulas so volta para tras dentro da janela
//! (`muse::rewind_ok`), por isso o retrato: a conversa seguinte reaproveita o prompt anterior inteiro mesmo depois de
//! uma resposta longa.
use crate::api::{Done, Ev, Finish, Req};
use crate::muse_chat::{Ids, Parser, Piece};
use crate::sample::{sample, Params, Rng, Stopper};
use crate::{end_think, think_limit, Job, Res};
use king_cuda::Device;
use king_gguf::{Gguf, Value as GV};
use king_model::muse::{rewind_ok, Muse, Ring, VMAX};
use king_model::muse_df::MuseDraft;
use king_model::muse_spec;
use king_tok::{StreamDecoder, Tokenizer};
use serde_json::json;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Retrato do fim do ultimo prompt: os aneis e os tokens.
/// `ok`: ate onde o cache global ainda e o do retrato (um prefill que comecou antes do fim dele sobrescreveu o resto).
struct Snap { t: Option<Ring>, d: Option<Ring>, toks: Vec<u32>, ok: usize }

pub struct Eng {
    m: Muse,
    d: Option<MuseDraft>,
    tok: Tokenizer,
    ctx: usize,
    win: usize,
    /// Rascunho maximo por rodada (KING_SPEC_K, 1..=15).
    k: usize,
    bos: Option<u32>,
    /// eos e `<|eot|>`.
    stops: Vec<u32>,
    ids: Ids,
    /// O que fecha o raciocinio no limite: `<|eom|><|start|>assistant to=user<|message|>`.
    close: Vec<u32>,
    /// Tokens com K/V no cache (alvo e drafter): as posicoes 0..len.
    live: Vec<u32>,
    snap: Snap,
    think_budget: Option<usize>,
    cand: Vec<(u32, f32)>,
    /// O corte dos rascunhos pela confianca (aprende a taxa de aceitacao do pedido) e o `conf` da ultima rodada.
    cut: muse_spec::Cut,
    conf: Vec<f32>,
}

/// Prefixo comum.
fn lcp(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

impl Eng {
    /// Carrega o alvo (`g`) e, com `draft`, o drafter; aquece (o maior chunk do prefill, o graph do decode, um verify e os
    /// retratos) para a VRAM de tudo ja estar tomada antes do primeiro pedido.
    pub fn load(g: &Gguf, tok: Tokenizer, draft: Option<&str>, ctx: usize, think_budget: Option<usize>) -> Res<Self> {
        let hp = g.muse_hparams().map_err(|x| x.to_string())?;
        let ctx = ctx.min(hp.context_length as usize);
        let dev = Device::new().map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let mut m = Muse::load(g, &dev, ctx)?;
        let d = match draft {
            Some(p) => {
                let gd = Gguf::open(p).map_err(|e| format!("{p}: {e}"))?;
                let d = MuseDraft::load(&gd, &dev, &m)?;
                muse_spec::hook(&mut m, &d)?;
                Some(d)
            }
            None => None,
        };
        let id = |s: &str| tok.token_id(s).ok_or(format!("token {s} ausente"));
        let meta = |k: &str| g.metadata().get(k);
        let eos = meta("tokenizer.ggml.eos_token_id").and_then(GV::as_u64).ok_or("eos_token_id ausente")? as u32;
        let bos = match meta("tokenizer.ggml.add_bos_token") {
            Some(GV::Bool(false)) => None,
            _ => Some(meta("tokenizer.ggml.bos_token_id").and_then(GV::as_u64).ok_or("bos_token_id ausente")? as u32),
        };
        let ids = Ids { start: id("<|start|>")?, message: id("<|message|>")?, eom: id("<|eom|>")?, eot: id("<|eot|>")? };
        let close = tok.encode("<|eom|><|start|>assistant to=user<|message|>", true);
        let k = std::env::var("KING_SPEC_K").ok().and_then(|v| v.parse().ok()).unwrap_or(VMAX - 1).clamp(1, VMAX - 1);
        let mut e = Eng { m, d, tok, ctx, win: hp.sliding_window as usize, k, bos, stops: vec![eos, ids.eot], ids, close,
                          live: vec![], snap: Snap { t: None, d: None, toks: vec![], ok: 0 }, think_budget, cand: vec![],
                          cut: muse_spec::Cut::new(), conf: vec![] };
        e.warm()?;
        eprintln!("muse: carga {:.1} s; ctx {ctx}; {}; VRAM livre {} MiB", t0.elapsed().as_secs_f64(),
                  if e.d.is_some() { format!("especulativo DFlash2, rascunho ate {k}") } else { "sem drafter (decode T = 1)".into() },
                  dev.mem_info().map_err(|x| x.to_string())?.0 >> 20);
        let free = dev.mem_info().map_err(|x| x.to_string())?.0;
        if free < king_model::min_free() {
            return Err(format!("muse: sobram {} MiB de VRAM depois da carga, o minimo e {} (--ctx menor)", free >> 20, king_model::min_free() >> 20));
        }
        Ok(e)
    }

    pub fn ctx(&self) -> usize { self.ctx }

    /// Prefill de um chunk inteiro, um passo do decode, um verify e os retratos; o cache volta a vazio.
    fn warm(&mut self) -> Res<()> {
        let n = self.m.chunk.min(self.ctx - VMAX);
        let w = vec![self.close[0]; n];
        let first = self.prefill(&w, 0, &mut |_| Ok(()))?;
        self.m.step(first, n)?;
        self.round(first, n, &[], &Params { temperature: 0.0, ..Params::default() }, &mut vec![], &mut Rng::new(0))?;
        self.save_snap(&w)?;
        self.live.clear();
        self.snap.toks.clear();
        if let Some(d) = self.d.as_mut() { d.truncate(0); }
        Ok(())
    }

    /// `p[p0..]` nas posicoes p0.., chunk a chunk (as features de cada um vao para o drafter); `progress(n)` depois de
    /// cada chunk com as posicoes prontas. Devolve o argmax do ultimo token (os logits ficam em `act.logits`).
    fn prefill(&mut self, p: &[u32], p0: usize, progress: &mut dyn FnMut(usize) -> Res<()>) -> Res<u32> {
        let mut at = p0;
        let mut first = 0;
        self.live.truncate(p0);
        while at < p.len() {
            let ch = &p[at..p.len().min(at + self.m.chunk)];
            first = self.m.prefill(ch, at, None)?;
            if let Some(d) = self.d.as_mut() {
                d.inject(&self.m, self.m.feats().ok_or("muse: alvo sem gancho")?, ch.len(), at)?;
            }
            self.live.extend_from_slice(ch);
            at += ch.len();
            progress(at)?;
        }
        Ok(first)
    }

    fn save_snap(&mut self, p: &[u32]) -> Res<()> {
        self.m.save_ring(&mut self.snap.t, p.len())?;
        if let Some(d) = self.d.as_ref() { d.save_ring(&self.m.s, &mut self.snap.d)?; }
        self.snap.toks = p.to_vec();
        self.snap.ok = p.len();
        Ok(())
    }

    /// Quantos tokens do inicio de `p` ja estao no cache (do estado vivo ou do retrato), sempre ao menos um a processar.
    fn reuse(&mut self, p: &[u32]) -> Res<usize> {
        let cap = p.len() - 1;
        let live = lcp(&self.live, p).min(cap);
        let live = if rewind_ok(self.live.len(), live, self.win) { live } else { 0 };
        let sn = lcp(&self.snap.toks, p).min(cap).min(self.snap.ok);
        let sn = if self.snap.t.is_some() && rewind_ok(self.snap.toks.len(), sn, self.win) { sn } else { 0 };
        if live >= sn {
            // o prefill a seguir sobrescreve o cache global a partir de `live`
            self.snap.ok = self.snap.ok.min(live);
            self.live.truncate(live);
            if let Some(d) = self.d.as_mut() { d.truncate(live); }
            return Ok(live);
        }
        self.m.restore_ring(self.snap.t.as_ref().unwrap())?;
        if let (Some(d), Some(r)) = (self.d.as_mut(), self.snap.d.as_ref()) {
            d.restore_ring(&self.m.s, r)?;
            d.truncate(sn);
        }
        self.live = self.snap.toks[..sn].to_vec();
        self.snap.ok = sn;
        Ok(sn)
    }

    /// Token de uma linha de logits: o argmax `id` (greedy) ou o sorteio com a penalidade sobre `hist`.
    fn pick(&mut self, id: u32, row: u64, pp: &Params, hist: &[u32], rng: &mut Rng) -> Res<u32> {
        if pp.temperature <= 0.0 && pp.repeat_penalty == 1.0 { return Ok(id); }
        let mut lg = self.m.read_raw(row, self.m.vocab)?;
        Ok(sample(&mut lg, hist, pp, rng, &mut self.cand))
    }

    /// Uma rodada a partir de `anchor` (o ultimo token emitido, fora do cache) na posicao `pos`: grava a ancora e os
    /// `forced` (se vierem) ou os rascunhos aceitos e devolve os tokens a emitir (os forcados ou aceitos e o seguinte).
    /// `hist` = prompt + emitidos ate a ancora (para a penalidade); volta como veio.
    fn round(&mut self, anchor: u32, pos: usize, forced: &[u32], pp: &Params, hist: &mut Vec<u32>, rng: &mut Rng) -> Res<Vec<u32>> {
        let room = self.ctx.saturating_sub(pos + 1);
        let Some(d) = self.d.as_mut() else {
            // sem drafter: um passo por token
            let mut x = self.m.step(anchor, pos)?;
            self.live.push(anchor);
            for (i, &f) in forced.iter().enumerate() {
                x = self.m.step(f, pos + 1 + i)?;
                self.live.push(f);
            }
            let row = self.m.act.logits.ptr;
            hist.extend_from_slice(forced);
            let next = self.pick(x, row, pp, hist, rng);
            hist.truncate(hist.len() - forced.len());
            let next = next?;
            let mut out = forced.to_vec();
            out.push(next);
            return Ok(out);
        };
        let drafts = if !forced.is_empty() { forced.to_vec() } else if room > 0 {
            // o corte pela confianca do drafter (`muse_spec::cut`): a cauda de conf baixa custa verify e quase nunca vinga
            let mut x = d.propose(&self.m, anchor, pos, self.k.min(room))?;
            self.conf = d.lattice().map_or(vec![], |l| l.conf.clone());
            x.truncate(self.cut.k(&self.conf));
            x
        } else { vec![] };
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(anchor);
        block.extend_from_slice(&drafts);
        let ids = self.m.verify(&block, pos)?;
        let lg = self.m.verify_logits().ok_or("muse: verify sem logits")?;
        let vocab = self.m.vocab;
        let mut out = Vec::with_capacity(block.len());
        for j in 0..block.len() {
            let t = if j < forced.len() { forced[j] } else { self.pick(ids[j], lg + (j * vocab * 4) as u64, pp, hist, rng)? };
            out.push(t);
            hist.push(t);
            if j == drafts.len() || t != drafts[j] { break; }
        }
        hist.truncate(hist.len() - out.len());
        let a = out.len() - 1;
        if forced.is_empty() { self.cut.learn(&self.conf, drafts.len(), a); }
        self.m.commit(a + 1)?;
        let d = self.d.as_mut().unwrap();
        d.inject(&self.m, self.m.feats().ok_or("muse: alvo sem gancho")?, a + 1, pos)?;
        self.live.extend_from_slice(&block[..=a]);
        Ok(out)
    }

    pub fn run(&mut self, job: Job) {
        if let Err(m) = self.generate(&job) {
            eprintln!("erro: {m}");
            let _ = job.tx.send(Ev::Err(m));
            // estado incerto: comeca do zero no proximo pedido
            self.live.clear();
            self.snap.toks.clear();
            if let Some(d) = self.d.as_mut() { d.truncate(0); }
        }
    }

    fn generate(&mut self, job: &Job) -> Res<()> {
        let (t0, r): (Instant, &Req) = (Instant::now(), &job.req);
        if !r.images.is_empty() { return Err("o Muse Glimmer nao le imagens".into()); }
        let mut p: Vec<u32> = self.bos.into_iter().collect();
        p.extend(self.tok.encode_prompt(&r.prompt));
        if p.len() >= self.ctx { return Err(format!("prompt de {} tokens nao cabe no contexto de {}", p.len(), self.ctx)); }
        if std::env::var("KING_NO_CACHE").is_ok_and(|v| v == "1") { self.live.clear(); self.snap.toks.clear(); }
        let cached = self.reuse(&p)?;
        let mut gone = false;
        let tx = &job.tx;
        let pf = self.prefill(&p, cached, &mut |n| {
            if !r.progress { return Ok(()); }
            let ev = Ev::Progress { total: p.len(), cache: cached, processed: n, ms: t0.elapsed().as_secs_f64() * 1e3 };
            if tx.send(ev).is_err() { gone = true; return Err(format!("cliente saiu no prefill ({n} de {} tokens)", p.len())); }
            Ok(())
        });
        let first = match pf {
            Ok(x) => x,
            Err(m) if gone => { eprintln!("{m}"); return Ok(()); }
            Err(m) => return Err(m),
        };
        self.save_snap(&p)?;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        if r.max_tokens == Some(0) {
            if job.tx.send(Ev::Start { prompt: p.len(), cached, prompt_ms }).is_ok() {
                let _ = job.tx.send(Ev::Done(Done { finish: Finish::Length, ntok: 0, prompt_ms, gen_ms: 0.0, step_ms: 0.0, debug: None }));
            }
            return Ok(());
        }
        let pp = &r.params;
        let mut rng = Rng::new(pp.seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)));
        let mut hist = p.clone();
        self.cut = muse_spec::Cut::new();
        let first = self.pick(first, self.m.act.logits.ptr, pp, &hist, &mut rng)?;
        let room = r.max_tokens.unwrap_or(usize::MAX).min(self.ctx.saturating_sub(p.len()));
        let budget = think_limit(r.think_budget, self.think_budget, room);
        let strength = r.prompt.text.split("Reasoning strength: ").nth(1).and_then(|t| t.split('.').next()).unwrap_or("-");
        let samp = if pp.temperature <= 0.0 { "greedy".to_string() } else {
            format!("T {} top_k {} top_p {} min_p {}", pp.temperature, pp.top_k, pp.top_p, pp.min_p) };
        eprintln!("prompt {} tokens ({cached} do cache) em {prompt_ms:.1} ms; raciocinio {strength}, fecha em {budget} tokens; {samp}, penalidade {}",
                  p.len(), pp.repeat_penalty);
        if job.tx.send(Ev::Start { prompt: p.len(), cached, prompt_ms }).is_err() { return Ok(()); }

        let mut parser = Parser::new(self.ids, &r.prompt.text);
        let (mut dec, mut stop) = (StreamDecoder::default(), Stopper::new(r.stop.clone()));
        let (t1, mut ntok, mut nthink, mut ids) = (Instant::now(), 0usize, 0usize, Vec::new());
        let (mut lead, mut closed) = ([true, true], false);
        let (mut steps, mut rounds, mut drafted, mut accepted) = (Vec::new(), 0usize, 0usize, 0usize);
        let mut pend = vec![first];
        let mut pos = p.len();
        let finish = 'g: loop {
            // `pend[..]` saem em ordem; o ultimo e a ancora da proxima rodada
            for &t in &pend {
                if parser.thinking() { nthink += 1; }
                ntok += 1;
                ids.push(t);
                hist.push(t);
                let text = if self.tok.is_control(t) { String::new() } else { dec.push(&self.tok, t) };
                let at = (ntok, t1.elapsed().as_secs_f64() * 1e3);
                let mut hit = None;
                for pc in parser.push(t, &text) {
                    let ev = match pc {
                        Piece::Think(s) => lead_trim(&mut lead[0], s).map(|s| Ev::Text { think: true, text: s, n: at.0, ms: at.1 }),
                        Piece::Text(s) => {
                            let (o, h) = stop.push(&s);
                            hit = hit.or(h);
                            lead_trim(&mut lead[1], o).map(|s| Ev::Text { think: false, text: s, n: at.0, ms: at.1 })
                        }
                        Piece::Tool(raw) => Some(Ev::Tool(raw)),
                    };
                    if let Some(ev) = ev && job.tx.send(ev).is_err() {
                        eprintln!("cliente saiu depois de {ntok} tokens");
                        return Ok(());
                    }
                }
                if let Some(s) = hit { break 'g Finish::StopSeq(s); }
                if self.stops.contains(&t) || parser.done() { break 'g if parser.had_tool() { Finish::Tool } else { Finish::Stop }; }
                if ntok >= r.max_tokens.unwrap_or(usize::MAX) || pos + 1 >= self.ctx { break 'g Finish::Length; }
            }
            let anchor = *pend.last().unwrap();
            // o raciocinio fecha no limite ou a pedido da UI: a ancora (ja emitida) e seguida do fechamento
            let force = !closed && parser.thinking() && (nthink >= budget || end_think(&job.id));
            if force && pos + self.close.len() + 1 > self.ctx { break Finish::Length; }
            if force { closed = true; }
            let ts = Instant::now();
            let close = if force { self.close.clone() } else { vec![] };
            let out = self.round(anchor, pos, &close, pp, &mut hist, &mut rng)?;
            steps.push(ts.elapsed().as_secs_f64() * 1e3);
            if self.d.is_some() && !force {
                rounds += 1;
                drafted += self.k.min(self.ctx.saturating_sub(pos + 1));
                accepted += out.len() - 1;
            }
            pos += out.len();
            pend = out;
        };
        if !matches!(finish, Finish::StopSeq(_)) {
            let at = (ntok, t1.elapsed().as_secs_f64() * 1e3);
            let tail = dec.finish();
            let mut pcs = if tail.is_empty() { vec![] } else { parser.push(u32::MAX, &tail) };
            pcs.extend(parser.finish());
            for pc in pcs {
                let ev = match pc {
                    Piece::Think(s) => lead_trim(&mut lead[0], s).map(|s| Ev::Text { think: true, text: s, n: at.0, ms: at.1 }),
                    Piece::Text(s) => { let (o, _) = stop.push(&s); lead_trim(&mut lead[1], o + &stop.finish()).map(|s| Ev::Text { think: false, text: s, n: at.0, ms: at.1 }) }
                    Piece::Tool(raw) => Some(Ev::Tool(raw)),
                };
                if let Some(ev) = ev { let _ = job.tx.send(ev); }
            }
        }
        steps.sort_by(f64::total_cmp);
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        let step_ms = steps.get(steps.len() / 2).copied().unwrap_or(0.0);
        let spec = if rounds > 0 { format!("; {rounds} rodadas, {accepted} de {drafted} rascunhos aceitos ({:.0} %)", 100.0 * accepted as f64 / drafted.max(1) as f64) } else { String::new() };
        eprintln!("gerados {ntok} tokens ({nthink} de raciocinio) em {gen_ms:.0} ms ({:.1} t/s; rodada mediana {step_ms:.1} ms{spec}); fim {finish:?}",
                  ntok as f64 / gen_ms * 1e3);
        let debug = r.debug.then(|| json!({"prompt": r.prompt.text, "prompt_ids": p, "text": self.tok.decode(&ids), "ids": ids}));
        let _ = job.tx.send(Ev::Done(Done { finish, ntok, prompt_ms, gen_ms, step_ms, debug }));
        Ok(())
    }
}

/// O comeco de cada canal perde o espaco inicial; `None` se nao sobra texto.
fn lead_trim(lead: &mut bool, s: String) -> Option<String> {
    let t = if *lead { s.trim_start().to_string() } else { s };
    if t.is_empty() { return None; }
    *lead = false;
    Some(t)
}
