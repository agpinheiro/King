//! king-server: API OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`) sobre o King Engine. Um modelo, batch 1,
//! um pedido por vez (os outros esperam na fila do canal). Cache de prompt de um slot: o KV e truncado por posicao e o
//! estado recorrente (GDN, PLE, anel do QSA) volta do retrato tirado no fim do ultimo prompt.
//!
//! Em `/` serve a web UI do llama.cpp (embutida, `ui.rs`) e o que ela pede: `/props`, `/v1/models`, progresso do prefill,
//! `timings` por token e o fim do raciocinio por `/v1/chat/completions/control`.
//!
//! king-server [--model GGUF] [--ctx 32768] [--kv q4_0|f16] [--host 127.0.0.1] [--port 8090] [--alias king]
//!             [--reasoning off|low|high|xhigh]  (esforco quando o pedido nao diz; o pedido ainda manda) [--env ARQ]
//!             [--temp T]  (temperatura quando o pedido nao diz; 0 = greedy; padrao 0,8)
//!             [--ui-mcp-proxy]  (KING_MCP_PROXY=1: a UI aceita servidores MCP, por `/cors-proxy`; ver proxy.rs)
//!             [--draft GGUF]  (KING_DRAFT: o drafter DFlash2 do Muse Glimmer)
//!             [--mmproj GGUF]  (KING_MMPROJ: o encoder de imagens; com ele os pedidos aceitam imagens em data: URL / base64.
//!                               KING_IMAGE_MAX_TOKENS, padrao 4096: o teto de celulas por imagem)
//! Tudo isso tambem vem de um `.env` (KING_MODEL, KING_CTX, KING_KV, KING_HOST, KING_PORT, KING_ALIAS, KING_REASONING,
//! KING_TEMP e qualquer QR_*); veja `.env.example`. Prioridade: flag > ambiente > arquivo.
//! Muse Glimmer 1.5 (`general.architecture = muse-glimmer`): `muse_engine` (prefill, decode, cache de prompt) com
//! `--draft GGUF` / KING_DRAFT = o drafter DFlash2 (especulativo; KING_SPEC_K = rascunho maximo, padrao 15). Sem imagens.
//! KING_SPEC=1: decodificacao especulativa (`king_model::spec_df`; lookup e, com KING_DFLASH2, o DFlash2), os mesmos
//! tokens que sem ela, greedy ou amostrado. Desligada por padrao: num prompt sem repeticao ela custa ~2 %.
mod api;
mod muse_chat;
mod cache;
mod proxy;
mod sample;
mod ui;
mod muse_engine;
mod libra;
mod voice;
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
mod extenso;

use api::{chunk, error_json, Done, Ev, Finish, Info, Out, Req};
use king_cuda::PinnedBuf;
use king_gguf::{Gguf, Value as GV};
use king_model::forward::{resident_bytes, GpuSample, ImgCols, ImgSpan, Mode, Model, Snapshot, PREFILL_T_MAX};
use king_model::vision::{self, Prepared, Vision};
use king_model::spec::Plan;
use king_model::spec_df::{Dfl, Spec};
use king_tok::{StreamDecoder, Tokenizer};
use sample::{last_dist, penalty_ids, sample, Params, Rng, Stopper};
use serde_json::json;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

type Res<T> = Result<T, String>;

/// Linhas do `output.weight` (logits por token).
const VOCAB: usize = 248320;

struct Job { req: Req, tx: Sender<Ev>, id: String }

/// Quantos tokens de raciocinio antes de fechar: o menor entre o orcamento do pedido, o do servidor e 3/4 de `room` (o que
/// sobra para gerar: `max_tokens` ou o resto do contexto). O ultimo quarto fica para a resposta: sem ele, um raciocinio que
/// nao termina (overthinking em xhigh) gasta o limite inteiro e a resposta sai vazia.
fn think_limit(client: Option<usize>, server: Option<usize>, room: usize) -> usize {
    client.into_iter().chain(server).fold(room - room / 4, usize::min)
}

/// `POST /v1/chat/completions/control` com `reasoning_end`: o id da resposta cujo raciocinio deve fechar agora.
static END_THINK: Mutex<Option<String>> = Mutex::new(None);

/// O pedido de fechar o raciocinio de `id` (consumido aqui).
fn end_think(id: &str) -> bool {
    let mut g = END_THINK.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_deref() == Some(id) { *g = None; true } else { false }
}

fn strs(g: &Gguf, k: &str) -> Res<Vec<String>> {
    let a = g.metadata().get(k).and_then(GV::as_arr).ok_or(format!("{k} ausente"))?;
    a.iter().map(|v| v.as_str().map(str::to_string).ok_or(format!("{k}: nao e string"))).collect()
}

fn tokenizer(g: &Gguf) -> Res<Tokenizer> {
    let ty = g.metadata().get("tokenizer.ggml.token_type").and_then(GV::as_arr).ok_or("token_type ausente")?;
    let ty = ty.iter().map(|v| v.as_u64().map(|x| x as i32).ok_or("token_type")).collect::<Result<_, _>>()?;
    let (tokens, merges) = (strs(g, "tokenizer.ggml.tokens")?, strs(g, "tokenizer.ggml.merges")?);
    // o Qwen4 (`qwen4` ou sem `pre`) e o regex padrao; o Muse Glimmer (`inkling2`) tem o seu
    match g.metadata().get("tokenizer.ggml.pre").and_then(GV::as_str) {
        Some("inkling2") => Tokenizer::for_pre("inkling2", tokens, merges, ty),
        _ => Tokenizer::new(tokens, merges, ty),
    }.map_err(|e| e.to_string())
}

fn now_s() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// A area pinned como f32.
fn f32s(b: &mut PinnedBuf) -> &mut [f32] {
    // SAFETY: VOCAB f32 alocados (cuMemAllocHost, alinhado a pagina); o &mut exclusivo vem do PinnedBuf.
    unsafe { std::slice::from_raw_parts_mut(b.as_ptr().cast::<f32>(), b.bytes / 4) }
}

struct Engine<'g> {
    m: Model<'g>,
    tok: Tokenizer,
    snap: Option<Snapshot>,
    /// Retratos ao longo do prompt (KING_CACHE_EVERY, KING_CACHE_MIB).
    ck: cache::Ckpts,
    /// Copia pinned dos logits (sampling no host: `KING_SAMPLE=host`, ou candidatos demais para a GPU).
    lg: PinnedBuf,
    cand: Vec<(u32, f32)>,
    ctx: usize,
    /// `--think-budget` / KING_THINK_BUDGET: teto do raciocinio quando o pedido nao traz um menor.
    think_budget: Option<usize>,
    /// EOS do GGUF, `<|endoftext|>` e `<|im_start|>`.
    stops: Vec<u32>,
    /// `<think>`, `</think>`, `<tool_call>`, `</tool_call>`.
    sp: [u32; 4],
    /// Decodificacao especulativa (KING_SPEC=1): lookup e, com KING_DFLASH2, o DFlash2.
    spec: Option<Spec>,
    /// `--mmproj`: o encoder de imagens.
    vis: Option<Vision>,
    /// `<|image_pad|>`: o marcador de cada imagem no prompt e o token de cada celula dela.
    pad: u32,
}

/// Um arquivo de imagem (PNG, JPEG, WebP, GIF, BMP) -> pixels no tamanho do encoder. `i`: a posicao, para o erro.
fn decode_image(b: &[u8], i: usize) -> Res<Prepared> {
    let im = image::load_from_memory(b).map_err(|e| format!("imagem {}: {e}", i + 1))?.to_rgb8();
    let (w, h) = im.dimensions();
    vision::prepare(im.as_raw(), w as usize, h as usize, vision::max_tokens()).map_err(|e| format!("imagem {}: {e}", i + 1))
}

/// Troca cada `pad` do prompt pelas `nx * ny` celulas da imagem (`grids`, na ordem): o prompt expandido e a celula inicial de
/// cada imagem.
fn expand(p: &[u32], pad: u32, grids: &[(usize, usize)]) -> Res<(Vec<u32>, Vec<usize>)> {
    let n = p.iter().filter(|&&t| t == pad).count();
    if n != grids.len() { return Err(format!("{n} lugares de imagem no prompt para {} imagens", grids.len())); }
    let (mut out, mut at, mut g) = (Vec::with_capacity(p.len()), vec![], grids.iter());
    for &t in p {
        if t != pad { out.push(t); continue; }
        let &(nx, ny) = g.next().unwrap();
        at.push(out.len());
        out.extend(std::iter::repeat_n(pad, nx * ny));
    }
    Ok((out, at))
}

/// O resto de um bloco verificado: os ids das colunas 0 ..= a (`i` = o proximo a sair) e, se o sorteio da coluna a caiu
/// no host (candidatos demais para a GPU), `fb` = a (o id dela sai do host depois do commit).
struct SpecBlk { ids: Vec<u32>, i: usize, fb: Option<usize> }

impl Engine<'_> {
    /// Quantos tokens do inicio de `p` ja estao no estado: o estado vivo (ultimo prompt + o que foi gerado), o retrato do
    /// fim do ultimo prompt ou o mais longo dos retratos ao longo dele. Sempre sobra ao menos um token para o prefill (dele
    /// saem os logits). Com imagens, as do estado tambem tem de ser as do prompt (mesma celula, grade e pixels) ate onde ele
    /// vai. Os retratos que nao sao prefixo de `p` saem: o KV deles vai ser sobrescrito.
    fn reuse(&mut self, p: &[u32], imgs: &[ImgSpan]) -> Res<usize> {
        let pre = |t: &[u32], have: &[ImgSpan]| p.starts_with(t) && have.iter().eq(imgs.iter().filter(|s| s.cell0 < t.len()));
        let usable = |s: &Snapshot| !s.tokens.is_empty() && s.tokens.len() < p.len() && pre(&s.tokens, &s.imgs);
        if let Some(s) = self.snap.as_mut().filter(|s| !pre(&s.tokens, &s.imgs)) { s.tokens.clear(); }
        self.ck.keep(|s| pre(&s.tokens, &s.imgs));
        let live = self.m.tokens.len();
        let live = if live < p.len() && pre(&self.m.tokens, self.m.imgs()) { live } else { 0 };
        let sn = self.snap.as_ref().filter(|s| usable(s)).map_or(0, |s| s.tokens.len());
        let ck = self.ck.best(usable).map_or(0, |s| s.tokens.len());
        if live > 0 && live >= sn.max(ck) { return Ok(live); }
        if sn > 0 && sn >= ck { self.m.restore_state(self.snap.as_ref().unwrap())?; return Ok(sn); }
        if ck > 0 {
            self.m.restore_state(self.ck.best(usable).unwrap())?;
            eprintln!("cache: do retrato em {ck} de {} (o prompt muda antes do fim do anterior)", self.ck.len());
            return Ok(ck);
        }
        self.m.reset()?;
        Ok(0)
    }

    /// O proximo token com temperatura > 0 ou penalidade (decodificando `tok` antes, se vier). Na GPU volta so o id; com
    /// `host` (ou candidatos demais para a GPU, contados em `nfb`) os logits vem para o host como antes.
    #[allow(clippy::too_many_arguments)]
    fn pick(&mut self, tok: Option<u32>, hist: &[u32], pp: &Params, rng: &mut Rng, cand: &mut Vec<(u32, f32)>, host: bool, nfb: &mut usize) -> Res<u32> {
        if !host {
            let ids = penalty_ids(hist, pp);
            // um uniforme por sorteio, do mesmo gerador: a semente reproduz a geracao como no host
            let back = rng.clone();
            let u = if pp.temperature > 0.0 { rng.f64() } else { 0.0 };
            let gs = GpuSample { temperature: pp.temperature, top_k: pp.top_k, top_p: pp.top_p, min_p: pp.min_p, penalty: pp.repeat_penalty, pen_ids: &ids, u };
            let r = match tok { Some(t) => self.m.decode_sample(t, &gs)?, None => self.m.sample_logits(&gs)? };
            if let Some(id) = r { return Ok(id); }
            // candidatos demais: os logits do dispositivo ja estao penalizados; o gerador volta para o host sortear com o
            // mesmo uniforme
            *nfb += 1;
            *rng = back;
            self.m.logits_into(f32s(&mut self.lg))?;
            return Ok(sample(f32s(&mut self.lg), hist, &Params { repeat_penalty: 1.0, ..pp.clone() }, rng, cand));
        }
        if let Some(t) = tok { self.m.decode(t)?; }
        self.m.logits_into(f32s(&mut self.lg))?;
        Ok(sample(f32s(&mut self.lg), hist, pp, rng, cand))
    }

    fn run(&mut self, job: Job) {
        if let Err(m) = self.generate(&job) {
            eprintln!("erro: {m}");
            let _ = job.tx.send(Ev::Err(m));
            // estado incerto: comeca do zero no proximo pedido
            let _ = self.m.reset();
            if let Some(s) = self.snap.as_mut() { s.tokens.clear(); }
            self.ck.clear();
        }
    }

    fn generate(&mut self, job: &Job) -> Res<()> {
        let (t0, r) = (Instant::now(), &job.req);
        // tokens especiais so na estrutura do template; o texto das mensagens e sempre texto
        let mut p = self.tok.encode_prompt(&r.prompt);
        // imagens: cada `<|image_pad|>` do template vira as celulas da sua imagem
        let (mut preps, mut spans) = (vec![], vec![]);
        if !r.images.is_empty() {
            if self.vis.is_none() { return Err("este servidor nao le imagens: suba com --mmproj (KING_MMPROJ)".into()); }
            preps = r.images.iter().enumerate().map(|(i, b)| decode_image(b, i)).collect::<Res<Vec<_>>>()?;
            let (q, at) = expand(&p, self.pad, &preps.iter().map(Prepared::grid).collect::<Vec<_>>())?;
            p = q;
            spans = preps.iter().zip(at).map(|(x, c)| x.span(c)).collect();
        }
        if p.is_empty() || p.len() >= self.ctx { return Err(format!("prompt de {} tokens nao cabe no contexto de {}", p.len(), self.ctx)); }
        if std::env::var("KING_NO_CACHE").is_ok_and(|v| v == "1") {
            self.m.reset()?;
            if let Some(s) = self.snap.as_mut() { s.tokens.clear(); }
            self.ck.clear();
        }
        let cached = self.reuse(&p, &spans)?;
        if let Some(sp) = self.spec.as_mut() { sp.rewind(&self.m, cached)?; }
        // o encoder so para as imagens que nao estao inteiras no cache; as linhas dele vivem ate o fim do prefill
        let (mut embs, mut cols, te) = (vec![], vec![], Instant::now());
        for (x, sp) in preps.iter().zip(&spans) {
            if sp.cell0 + sp.nx * sp.ny <= cached { continue; }
            // sem folga, os temporarios pegam emprestadas as copias por colunas do King Engine (o proximo token as restaura)
            let (vis, free) = (self.vis.as_ref().unwrap(), self.m.free_vram()?);
            let lent = if vis.need(x.cells(), 0) + min_free() > free { self.m.lend_cols()? } else { None };
            let b = vis.encode(x, free, lent)?;
            cols.push(ImgCols { span: *sp, emb: b.ptr });
            embs.push(b);
        }
        if !spans.is_empty() {
            eprintln!("imagens: {} ({}), {} codificadas em {:.0} ms", spans.len(),
                      spans.iter().map(|s| format!("{}x{} celulas", s.nx, s.ny)).collect::<Vec<_>>().join(", "), cols.len(), te.elapsed().as_secs_f64() * 1e3);
        }
        // com progresso, um `Ev::Progress` por bloco do prefill; se o cliente saiu, o prefill para ali e o estado vivo fica
        // com o prefixo ja processado (que o proximo pedido aproveita)
        let (mut gone, ck) = (false, &mut self.ck);
        let pf = self.m.prefill_with(&p[cached..], &cols, None, &mut |m, n, _| {
            if n < p.len() { ck.at(m, n)?; }
            if !r.progress { return Ok(()); }
            let ev = Ev::Progress { total: p.len(), cache: cached, processed: n, ms: t0.elapsed().as_secs_f64() * 1e3 };
            if job.tx.send(ev).is_err() { gone = true; return Err(format!("cliente saiu no prefill ({n} de {} tokens)", p.len())); }
            Ok(())
        });
        drop(embs);
        let mut next = match pf {
            Ok((x, _)) => x,
            Err(m) if gone => { eprintln!("{m}"); return Ok(()); }
            Err(m) => return Err(m),
        };
        self.m.save_state(&mut self.snap)?;
        if r.max_tokens == Some(0) {
            // so o prompt (o pre-encode da UI: `n_predict: 0`)
            let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("prompt {} tokens ({cached} do cache) em {prompt_ms:.1} ms; nada a gerar", p.len());
            if job.tx.send(Ev::Start { prompt: p.len(), cached, prompt_ms }).is_ok() {
                let _ = job.tx.send(Ev::Done(Done { finish: Finish::Length, ntok: 0, prompt_ms, gen_ms: 0.0, step_ms: 0.0, debug: None }));
            }
            return Ok(());
        }
        let pp = &r.params;
        let greedy = pp.temperature <= 0.0 && pp.repeat_penalty == 1.0;
        let mut rng = Rng::new(pp.seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)));
        let mut hist = p.clone();
        let mut cand = std::mem::take(&mut self.cand);
        // sampling na GPU, salvo `KING_SAMPLE=host` (o caminho antigo, para comparar) ou sem o caminho rapido
        // `KING_DUMP_PROBS=1` (estudo do draft por lookup, docs/lookup-aceitacao.md): sampling no host e, no `king_debug`,
        // a distribuicao cortada de cada token sorteado
        let dump = !greedy && std::env::var("KING_DUMP_PROBS").is_ok_and(|v| v == "1");
        let host = dump || !self.m.is_fast() || std::env::var("KING_SAMPLE").is_ok_and(|v| v == "host");
        let (mut samp_ms, mut nfb, mut probs) = (0.0, 0usize, Vec::new());
        if !greedy { next = self.pick(None, &hist, pp, &mut rng, &mut cand, host, &mut nfb)?; }
        if dump { probs.push(last_dist(&cand, pp)); }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        // o esforco que foi para o prompt (a 1a linha do system) e o orcamento: para conferir o que o cliente pediu
        let effort = r.prompt.text.split("Reasoning effort is set to ").nth(1).and_then(|t| t.split('.').next()).unwrap_or("?");
        // e a amostragem efetiva (o padrao do servidor preenche o que o cliente nao mandou): a aceitacao do rascunho cai com T
        let budget = think_limit(r.think_budget, self.think_budget, r.max_tokens.unwrap_or(usize::MAX).min(self.ctx.saturating_sub(p.len())));
        let samp = if pp.temperature <= 0.0 { "greedy".to_string() } else {
            format!("T {} top_k {} top_p {} min_p {}", pp.temperature, pp.top_k, pp.top_p, pp.min_p) };
        eprintln!("prompt {} tokens ({cached} do cache) em {prompt_ms:.1} ms; raciocinio {effort}, fecha em {budget} tokens; {samp}, penalidade {} (ultimos {})",
                  p.len(), pp.repeat_penalty, pp.repeat_last_n);
        if job.tx.send(Ev::Start { prompt: p.len(), cached, prompt_ms }).is_err() { self.cand = cand; return Ok(()); }
        let [think_on, think_off, tool_on, tool_off] = self.sp;
        let mut think = p.last() == Some(&think_on);
        let (mut lead, mut tool, mut had_tool) = ([true, true], None::<String>, false);
        let (mut dec, mut stop) = (StreamDecoder::default(), Stopper::new(r.stop.clone()));
        let (t1, mut ntok, mut nthink, mut steps, mut ids) = (Instant::now(), 0usize, 0usize, Vec::new(), Vec::new());
        // especulativo: o bloco em curso e o indice de `next` nele (None = `next` veio de um passo T = 1). Parar ou trocar
        // `next` no meio do bloco = `spec_commit(indice)`: o estado fica o de quem so viu os tokens ate ele.
        let (mut blk, mut cur, mut vs) = (None::<SpecBlk>, None::<usize>, 0usize);
        let mark = self.spec.as_ref().map(|sp| sp.pol.mark());
        let spec_on = self.spec.is_some() && !host;
        // texto novo de um canal; o comeco de cada canal perde o espaco inicial. `at` = (tokens gerados, ms)
        let push = |emit: &mut Vec<Ev>, lead: &mut bool, think: bool, text: String, at: (usize, f64)| {
            let t = if *lead { text.trim_start() } else { &text };
            if t.is_empty() { return; }
            *lead = false;
            emit.push(Ev::Text { think, text: t.to_string(), n: at.0, ms: at.1 });
        };
        let finish = loop {
            // o raciocinio fecha no limite (`think_limit`) ou a pedido da UI: o token sorteado, que o modelo ainda nao viu,
            // vira `</think>`
            if think && next != think_off && (nthink >= budget || end_think(&job.id)) {
                next = think_off;
                if let Some(c) = cur.take() { self.m.spec_commit(c)?; blk = None; }
            }
            if think { nthink += 1; }
            ntok += 1;
            ids.push(next);
            hist.push(next);
            if self.stops.contains(&next) { break if had_tool { Finish::Tool } else { Finish::Stop }; }
            let (mut emit, mut hit) = (vec![], None);
            if next == think_on { think = true; }
            else if next == think_off { think = false; }
            else if next == tool_on { tool = Some(String::new()); }
            else if next == tool_off { if let Some(t) = tool.take() { emit.push(Ev::Tool(t)); had_tool = true; } }
            else {
                let text = dec.push(&self.tok, next);
                let at = (ntok, t1.elapsed().as_secs_f64() * 1e3);
                if let Some(t) = tool.as_mut() { t.push_str(&text); }
                else if think { push(&mut emit, &mut lead[0], true, text, at); }
                else { let (o, h) = stop.push(&text); push(&mut emit, &mut lead[1], false, o, at); hit = h; }
            }
            for e in emit {
                if job.tx.send(e).is_err() {
                    eprintln!("cliente saiu depois de {ntok} tokens");
                    if let Some(c) = cur { self.m.spec_commit(c)?; }
                    self.cand = cand;
                    return Ok(());
                }
            }
            if let Some(s) = hit { break Finish::StopSeq(s); }
            // posicoes ja processadas = hist sem `next` (com uma verificacao pendente, `tokens` tem o bloco inteiro)
            if ntok >= r.max_tokens.unwrap_or(usize::MAX) || hist.len() - 1 >= self.ctx { break Finish::Length; }
            if let Some(b) = blk.as_mut() {
                if b.i < b.ids.len() {
                    // o proximo id do bloco: o sorteio dele ja foi feito na coluna, o gerador anda como no T = 1
                    (next, cur) = (b.ids[b.i], Some(b.i));
                    b.i += 1;
                    if pp.temperature > 0.0 { rng.f64(); }
                    continue;
                }
                let b = blk.take().unwrap();
                cur = None;
                if let Some(a) = b.fb {
                    // o sorteio da coluna a no host: commit, cabeca cheia da coluna a (sem penalidade) e o mesmo gerador
                    self.m.spec_commit(a)?;
                    self.m.logits_into(f32s(&mut self.lg))?;
                    nfb += 1;
                    next = sample(f32s(&mut self.lg), &hist, pp, &mut rng, &mut cand);
                    continue;
                }
                self.m.spec_commit(b.ids.len() - 1)?;
            }
            let ts = Instant::now();
            let room = r.max_tokens.map_or(usize::MAX, |x| x - ntok).saturating_sub(1).min(self.ctx.saturating_sub(hist.len()));
            let plan = match self.spec.as_mut() { Some(sp) if spec_on => sp.plan(&self.m, &hist, room)?, _ => Plan::none() };
            if !plan.draft.is_empty() {
                let sp = self.spec.as_mut().unwrap();
                let blk_t: Vec<u32> = [&[next][..], &plan.draft[..]].concat();
                let (out, a) = if greedy { sp.verify(&mut self.m, &blk_t, None)? } else {
                    // coluna j: penalidade sobre hist + d1 .. dj e o j-esimo uniforme de uma copia do gerador
                    let mut rr = rng.clone();
                    let pens: Vec<Vec<u32>> = (0..blk_t.len()).map(|j| penalty_ids(&[&hist[..], &plan.draft[..j]].concat(), pp)).collect();
                    let gs: Vec<GpuSample> = pens.iter().map(|ids| GpuSample { temperature: pp.temperature, top_k: pp.top_k, top_p: pp.top_p, min_p: pp.min_p,
                        penalty: pp.repeat_penalty, pen_ids: ids, u: if pp.temperature > 0.0 { rr.f64() } else { 0.0 } }).collect();
                    sp.verify(&mut self.m, &blk_t, Some(&gs))?
                };
                sp.learn(&plan, a);
                vs += 1;
                let fb = (out[a] < 0).then_some(a);
                let ids_ok: Vec<u32> = out[..a + fb.is_none() as usize].iter().map(|&x| x as u32).collect();
                blk = Some(SpecBlk { ids: ids_ok, i: 0, fb });
                steps.push(ts.elapsed().as_secs_f64() * 1e3);
                // o primeiro id sai pelo comeco do bloco acima (ou o do host, se a = 0 caiu no host)
                let b = blk.as_mut().unwrap();
                if b.i < b.ids.len() {
                    (next, cur) = (b.ids[0], Some(0));
                    b.i = 1;
                    if pp.temperature > 0.0 { rng.f64(); }
                } else {
                    blk = None;
                    self.m.spec_commit(0)?;
                    self.m.logits_into(f32s(&mut self.lg))?;
                    nfb += 1;
                    next = sample(f32s(&mut self.lg), &hist, pp, &mut rng, &mut cand);
                }
                continue;
            }
            if let Some(sp) = self.spec.as_mut().filter(|_| spec_on) { sp.learn(&plan, 0); }
            let tv = Instant::now();
            if greedy { next = self.m.decode(next)?; }
            else if host {
                self.m.decode(next)?;
                let tsm = Instant::now();
                next = self.pick(None, &hist, pp, &mut rng, &mut cand, true, &mut nfb)?;
                samp_ms += tsm.elapsed().as_secs_f64() * 1e3;
                if dump { probs.push(last_dist(&cand, pp)); }
            } else { next = self.pick(Some(next), &hist, pp, &mut rng, &mut cand, false, &mut nfb)?; }
            // V(1) online (sem o rascunho sombra do plan): a politica compara a especulacao com o passo real
            if let Some(sp) = self.spec.as_mut().filter(|_| spec_on) { sp.pol.observe_v(1, tv.elapsed().as_secs_f64() * 1e3); }
            steps.push(ts.elapsed().as_secs_f64() * 1e3);
        };
        self.cand = cand;
        if let Some(c) = cur { self.m.spec_commit(c)?; }
        if let (Some(sp), Some(m0)) = (self.spec.as_ref(), mark.as_ref()) {
            eprintln!("especulativo: {vs} verificacoes; {}", sp.pol.summary_since(m0));
        }
        if !matches!(finish, Finish::StopSeq(_)) {
            let mut emit = vec![];
            let (tail, at) = (dec.finish(), (ntok, t1.elapsed().as_secs_f64() * 1e3));
            if tool.is_none() {
                if think { push(&mut emit, &mut lead[0], true, tail, at); }
                else { let (o, _) = stop.push(&tail); let o = o + &stop.finish(); push(&mut emit, &mut lead[1], false, o, at); }
            }
            for e in emit { let _ = job.tx.send(e); }
        }
        steps.sort_by(f64::total_cmp);
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        let step_ms = steps.get(steps.len() / 2).copied().unwrap_or(0.0);
        // sampling no host: o tempo da copia + sorteio por token; na GPU ele esta dentro do passo (e os fallbacks contam)
        let samp = if greedy { "greedy".to_string() } else if host { format!("sampling no host {:.3} ms/token", if steps.is_empty() { 0.0 } else { samp_ms / steps.len() as f64 }) }
            else { format!("sampling na GPU, {nfb} no host") };
        eprintln!("gerados {ntok} tokens ({nthink} de raciocinio) em {gen_ms:.0} ms ({:.1} t/s; passo mediano {step_ms:.3} ms; {samp}); fim {finish:?}",
            ntok as f64 / gen_ms * 1e3);
        let mut debug = r.debug.then(|| json!({"prompt": r.prompt.text, "prompt_ids": p, "text": self.tok.decode(&ids), "ids": ids}));
        if let (Some(d), true) = (debug.as_mut(), dump) { d["probs"] = json!(probs); }
        let _ = job.tx.send(Ev::Done(Done { finish, ntok, prompt_ms, gen_ms, step_ms, debug }));
        Ok(())
    }
}

fn hdr(k: &str, v: &str) -> Header { Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap() }

fn reply(rq: Request, code: u16, v: &serde_json::Value) -> std::io::Result<()> {
    // o erro vai tambem para o log (o cliente pode nao mostrar); o 403 do `/tools` sai a cada carga da UI
    if code >= 400 && code != 403 {
        eprintln!("http {} {}: {code} {}", rq.method(), rq.url(), v.pointer("/error/message").and_then(|m| m.as_str()).unwrap_or(""));
    }
    rq.respond(Response::from_string(v.to_string()).with_status_code(code).with_header(hdr("Content-Type", "application/json")))
}

/// Um arquivo da UI, em gzip como esta guardado (como o llama-server: 415 para quem nao aceita gzip).
fn static_file(rq: Request, a: &ui::Asset) -> std::io::Result<()> {
    let gz = rq.headers().iter().any(|h| h.field.equiv("Accept-Encoding") && h.value.as_str().contains("gzip"));
    if !gz { return rq.respond(Response::from_string("Error: gzip is not supported by this browser").with_status_code(415)); }
    let mut hs = vec![hdr("Content-Type", a.mime), hdr("Content-Encoding", "gzip"), hdr("Cache-Control", ui::cache_control(a))];
    if a.path == "index.html" { hs.extend([hdr("Cross-Origin-Embedder-Policy", "credentialless"), hdr("Cross-Origin-Opener-Policy", "same-origin")]); }
    rq.respond(Response::new(StatusCode(200), hs, a.gz, Some(a.gz.len()), None))
}

/// `POST /v1/chat/completions/control`: so `{"action": "reasoning_end", "id": <id da resposta>}` (o botao de pular o
/// raciocinio da UI). O motor fecha o raciocinio no proximo token, se a resposta ainda estiver raciocinando.
fn control(mut rq: Request) -> std::io::Result<()> {
    let mut body = String::new();
    let _ = rq.as_reader().read_to_string(&mut body);
    let b: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
    match (b.get("action").and_then(|v| v.as_str()), b.get("id").and_then(|v| v.as_str())) {
        (Some("reasoning_end"), Some(id)) => {
            *END_THINK.lock().unwrap_or_else(|e| e.into_inner()) = Some(id.to_string());
            reply(rq, 200, &json!({"success": true}))
        }
        _ => reply(rq, 400, &error_json(false, "esperado {\"action\": \"reasoning_end\", \"id\": ...}")),
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Um pedido de geracao: interpreta, poe na fila e devolve a resposta (JSON) ou o fluxo SSE. Se o cliente fecha a conexao
/// no meio do fluxo, a escrita falha, o receptor morre e o motor para no proximo token.
fn generate(mut rq: Request, anthropic: bool, jobs: &Sender<Job>, alias: &str) -> std::io::Result<()> {
    let mut body = String::new();
    if let Err(e) = rq.as_reader().read_to_string(&mut body) { return reply(rq, 400, &error_json(anthropic, &e.to_string())); }
    let p = match if anthropic { api::parse_anthropic(&body) } else { api::parse_openai(&body) } {
        Ok(p) => p,
        Err(m) => return reply(rq, 400, &error_json(anthropic, &m)),
    };
    let (tx, rx) = mpsc::channel();
    let id = format!("{}{:x}{:04}", if anthropic { "msg_" } else { "chatcmpl-" }, now_s(), NEXT_ID.fetch_add(1, Ordering::Relaxed));
    let (stream, mut out) = (p.stream, Out::new(anthropic, id.clone(), alias.to_string(), now_s(), p.tools));
    out.per_token = p.per_token;
    if jobs.send(Job { req: p.req, tx, id }).is_err() { return reply(rq, 503, &error_json(anthropic, "motor parado")); }
    // o primeiro evento decide entre erro (JSON) e resposta
    let first = match rx.recv() {
        Ok(Ev::Err(m)) => return reply(rq, 400, &error_json(anthropic, &m)),
        Ok(e) => e,
        Err(_) => return reply(rq, 500, &error_json(anthropic, "motor parado")),
    };
    if !stream {
        let mut e = first;
        loop {
            match e {
                Ev::Done(d) => return reply(rq, 200, &out.json(&d)),
                Ev::Err(m) => return reply(rq, 500, &error_json(anthropic, &m)),
                e => { out.on(e); }
            }
            e = match rx.recv() { Ok(e) => e, Err(_) => return reply(rq, 500, &error_json(anthropic, "motor parado")) };
        }
    }
    // SSE em chunked manual: cada evento sai na hora (o writer do tiny_http juntaria 8 KiB) e a conexao fecha no fim
    let mut w = rq.into_writer();
    w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n")?;
    for e in std::iter::once(first).chain(rx.iter()) {
        let end = matches!(e, Ev::Done(_) | Ev::Err(_));
        for s in out.on(e) { w.write_all(chunk(&s).as_bytes())?; }
        w.flush()?;
        if end { break; }
    }
    w.write_all(chunk("").as_bytes())?;
    w.flush()
}

/// O corpo inteiro, ate `max` bytes.
fn body_bytes(rq: &mut Request, max: usize) -> Result<Vec<u8>, String> {
    let mut b = vec![];
    rq.as_reader().take(max as u64 + 1).read_to_end(&mut b).map_err(|e| e.to_string())?;
    if b.len() > max { return Err(format!("corpo maior que {} MiB", max >> 20)); }
    Ok(b)
}

/// `POST /v1/audio/transcriptions` (OpenAI): multipart com o WAV em `file`; `response_format` `text` ou JSON `{text}`. A
/// lingua sai do audio (o Parakeet detecta); `language`, `model` e `prompt` sao aceitos e ignorados.
fn transcription(mut rq: Request) -> std::io::Result<()> {
    if !voice::has_stt() { return reply(rq, 501, &error_json(false, "sem transcricao: inicie o king-server com --stt DIR")); }
    let ct = rq.headers().iter().find(|h| h.field.equiv("Content-Type")).map(|h| h.value.as_str().to_string()).unwrap_or_default();
    let r = body_bytes(&mut rq, 64 << 20).and_then(|b| {
        let parts = voice::multipart(&ct, &b)?;
        let field = |k: &str| parts.iter().find(|p| p.0 == k).map(|p| p.1);
        let text = voice::transcribe(field("file").ok_or("multipart sem o campo `file`")?)?;
        Ok((text, field("response_format").map(|f| String::from_utf8_lossy(f).trim().to_string())))
    });
    match r {
        Ok((t, Some(f))) if f == "text" => rq.respond(Response::from_string(t).with_header(hdr("Content-Type", "text/plain; charset=utf-8"))),
        Ok((t, _)) => reply(rq, 200, &json!({"text": t})),
        Err(m) => reply(rq, 400, &error_json(false, &m)),
    }
}

/// `POST /v1/audio/speech` (OpenAI): `{input, voice?, speed?, instructions?, response_format?}` e, do Libra, `style`
/// (`warm`, `calm`... o `/props` lista) e `pace` (`slow`, `fast`) -> WAV (padrao, inteiro) ou `pcm` (s16le mono na taxa do
/// modelo, 24 kHz, em fluxo: cada pedaco sai assim que gerado; a taxa vai em `X-Sample-Rate`). A fala
/// roda numa thread; se o cliente fecha a conexao (a UI interrompe a fala), a escrita falha e a geracao para no proximo
/// pedaco. Uma frase por pedido: a UI corta a resposta e pede a proxima enquanto toca esta.
fn speech(mut rq: Request) -> std::io::Result<()> {
    if !voice::has_tts() { return reply(rq, 501, &error_json(false, "sem fala: inicie o king-server com --tts DIR")); }
    let r = body_bytes(&mut rq, 1 << 20).and_then(|b| {
        let b: serde_json::Value = serde_json::from_slice(&voice::mend_surrogates(&b)).map_err(|e| format!("JSON invalido: {e}"))?;
        let s = |k: &str| b.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let fmt = s("response_format").unwrap_or("wav".into());
        if fmt != "wav" && fmt != "pcm" { return Err(format!("response_format `{fmt}` nao suportado (wav ou pcm)")); }
        let speed = b.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        Ok((fmt, s("input").ok_or("`input` ausente")?, s("voice"), speed, [s("style"), s("pace"), s("instructions")]))
    });
    let (fmt, text, v, speed, [style, pace, instructions]) = match r { Ok(x) => x, Err(m) => return reply(rq, 400, &error_json(false, &m)) };
    let (tx, rx) = mpsc::channel::<Result<(Vec<f32>, u32), String>>();
    std::thread::spawn(move || {
        let tone = voice::Tone { style: style.as_deref(), pace: pace.as_deref(), instructions: instructions.as_deref() };
        let r = voice::speak(&text, v.as_deref(), speed, &tone, &mut |s, rate| tx.send(Ok((s.to_vec(), rate))).is_ok());
        if let Err(m) = r { let _ = tx.send(Err(m)); }
    });
    // o primeiro pedaco decide entre erro (JSON) e audio
    let (first, rate) = match rx.recv() {
        Ok(Ok(x)) => x,
        Ok(Err(m)) => return reply(rq, 400, &error_json(false, &m)),
        Err(_) => return reply(rq, 500, &error_json(false, "o TTS nao gerou audio")),
    };
    let pcm16 = |s: &[f32]| voice::wav_encode(s, rate)[44..].to_vec();
    if fmt == "wav" {
        let mut all = first;
        for x in rx.iter() { match x { Ok((s, _)) => all.extend(s), Err(m) => return reply(rq, 500, &error_json(false, &m)) } }
        return rq.respond(Response::from_data(voice::wav_encode(&all, rate)).with_header(hdr("Content-Type", "audio/wav")).with_header(hdr("X-Sample-Rate", &rate.to_string())));
    }
    let mut w = rq.into_writer();
    write!(w, "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nX-Sample-Rate: {rate}\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n")?;
    for s in std::iter::once(first).chain(rx.iter().map_while(Result::ok).map(|x| x.0)) {
        let b = pcm16(&s);
        write!(w, "{:x}\r\n", b.len())?;
        w.write_all(&b)?;
        w.write_all(b"\r\n")?;
        w.flush()?;
    }
    w.write_all(b"0\r\n\r\n")?;
    w.flush()
}

fn handle(rq: Request, jobs: &Sender<Job>, info: &Info) {
    let url = rq.url().split('?').next().unwrap_or("").to_string();
    let r = match (rq.method(), url.as_str()) {
        (Method::Get, "/health") => reply(rq, 200, &json!({"status": "ok"})),
        (Method::Get, "/props") => reply(rq, 200, &api::props(info)),
        (Method::Get, "/v1/models" | "/models") => reply(rq, 200, &api::models(info, now_s())),
        (Method::Post, "/v1/chat/completions" | "/chat/completions") => generate(rq, false, jobs, &info.alias),
        (Method::Post, "/v1/messages") => generate(rq, true, jobs, &info.alias),
        (Method::Post, "/v1/chat/completions/control") => control(rq),
        (Method::Post, "/v1/audio/transcriptions") => transcription(rq),
        (Method::Post, "/v1/audio/speech") => speech(rq),
        // a UI pergunta por streams retomaveis e por ferramentas do servidor; o King nao tem nenhum dos dois (o 403 e o
        // do llama-server sem `--tools`, que a UI entende como desligado)
        (Method::Post, "/v1/streams/lookup") => reply(rq, 200, &json!([])),
        // e, ao parar uma resposta, apaga o buffer de retomada dela: nao ha nenhum
        (Method::Delete, "/v1/stream") => reply(rq, 200, &json!({"success": true})),
        (_, "/cors-proxy") if info.mcp_proxy => proxy::handle(rq),
        (_, "/tools") => reply(rq, 403, &json!({"error": {"message": "sem ferramentas no servidor", "type": "not_supported_error"}})),
        (Method::Get, "/service-worker.js" | "/sw.js") => rq.respond(Response::from_string(ui::SW_JS).with_header(hdr("Content-Type", "application/javascript")).with_header(hdr("Cache-Control", "no-cache"))),
        (Method::Get, u) if ui::find(u).is_some() => static_file(rq, ui::find(u).unwrap()),
        _ => reply(rq, 404, &json!({"error": {"message": format!("rota {url} nao existe"), "type": "not_found"}})),
    };
    if let Err(e) = r { eprintln!("http {url}: {e}"); }
}

/// Le `KEY=VALUE` de um `.env` para o ambiente do processo (linhas vazias e `#` ignoradas, ` # ...` no fim da linha e
/// aspas em volta do valor tirados). O que ja esta no ambiente vence o arquivo; as flags vencem os dois. `--env ARQ` escolhe o arquivo; sem
/// ele, `.env` na pasta atual, se existir.
fn load_env() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let explicit = args.iter().position(|a| a == "--env").map(|i| args.get(i + 1).cloned().ok_or("--env precisa de valor")).transpose()?;
    let path = explicit.clone().unwrap_or_else(|| ".env".into());
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) if explicit.is_none() => return Ok(()),
        Err(e) => return Err(format!("{path}: {e}")),
    };
    for (n, l) in text.lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        let (k, v) = l.split_once('=').ok_or(format!("{path}:{}: esperava CHAVE=valor", n + 1))?;
        // comentario no fim da linha: ` #` fora de aspas
        let v = if v.trim_start().starts_with(['"', '\'']) { v } else { v.split(" #").next().unwrap_or(v) };
        let (k, v) = (k.trim().trim_start_matches("export ").trim(), v.trim());
        let v = v.strip_prefix('"').and_then(|x| x.strip_suffix('"')).or_else(|| v.strip_prefix('\'').and_then(|x| x.strip_suffix('\''))).unwrap_or(v);
        // SAFETY: chamada no comeco do main, single-thread.
        if std::env::var_os(k).is_none() { unsafe { std::env::set_var(k, v) }; }
    }
    eprintln!("config de {path}");
    Ok(())
}

/// Folga minima de VRAM, tambem no meio do maior prefill (KING_MIN_FREE_MIB, padrao 1536): abaixo disso o WDDM pagina VRAM
/// para a RAM e o Windows engasga.
fn min_free() -> usize { king_model::min_free() }

/// Depois da carga: com tudo ligado, o retrato do estado e o workspace do maior prefill ainda deixam `min_free()` livres? Se
/// nao, solta primeiro o que custa menos: o retrato vai para a RAM pinned (alguns ms por pedido que volta ao cache), depois
/// o bloco do prefill encolhe de 1024 ate 128 colunas (prefill mais lento; o decode nao muda). Se nem assim couber, erro
/// com o contexto que cabe. O padrao (ctx 32768) fica com tudo ligado. O caminho inverso (bloco maior) e `prefill_t_up`.
fn vram_policy(m: &Model, ctx: usize, per_pos: usize) -> Res<()> {
    let free = m.free_vram()?;
    let snap = m.state_bytes();
    // a arena do workspace sobra ate uma regiao (32 MiB) alem do pedido
    let ws = |t: usize| m.prefill_ws_bytes(t).unwrap_or(0) + (32 << 20);
    let fits = |host: bool, t: usize| free >= min_free() + ws(t) + if host { 0 } else { snap };
    let mib = |b: usize| b >> 20;
    let mut t = m.prefill_t();
    let host = std::env::var("QR_SNAP_HOST").is_ok_and(|v| v == "1") || !fits(false, t);
    if host {
        m.set_snap_host(true);
        eprintln!("VRAM: retrato do estado na RAM pinned ({} MiB a menos na GPU; +~5 ms por pedido que reaproveita o cache)", mib(snap));
    }
    while !fits(host, t) && t > 128 {
        let t2 = t / 2;
        eprintln!("VRAM: prefill em blocos de {t2} colunas em vez de {t} ({} MiB a menos de workspace; prefill mais lento, ver README)", mib(ws(t) - ws(t2)));
        t = t2;
    }
    m.set_prefill_t(t);
    if !fits(host, t) {
        let short = min_free() + ws(t) + if host { 0 } else { snap } - free;
        return Err(format!("ctx {ctx} nao cabe: com o retrato na RAM e o prefill em blocos de {t} sobrariam {} MiB livres, o minimo e {}; cabe ~{} (--ctx)",
                           mib(free.saturating_sub(ws(t))), mib(min_free()), ctx.saturating_sub(short.div_ceil(per_pos))));
    }
    Ok(())
}

/// Depois de tudo carregado (retrato, DFlash2): o prefill sobe para o maior bloco (PREFILL_T_MAX = 4096, senao 2048) cujo
/// workspace ainda deixa `min_free()` livres (~310 MiB por 1024 colunas; 2048 da ~9 % e 4096 mais 4-5 % sobre o 2048,
/// ver docs/prefill-chunks.md). Se 4096 nao cabe inteiro, vale mais o 4096 com as copias por colunas do King Engine
/// emprestadas (so em prompts de 2048 tokens ou mais, ~25 ms por pedido) do que o 2048 inteiro: com o DFlash2 carregado
/// e e assim que o prefill de 29k tokens roda a ~5000 t/s e nao a ~4700. `QR_PREFILL_T` fixa o bloco e desliga isto.
fn prefill_t_up(m: &Model) -> Res<()> {
    let t = m.prefill_t();
    if std::env::var_os("QR_PREFILL_T").is_some() || t >= PREFILL_T_MAX { return Ok(()); }
    let ws = |t: usize| m.prefill_ws_bytes(t).unwrap_or(0) + (32 << 20);
    let lent = |u: usize| m.prefill_ws_lent(u).map(|b| b + (32 << 20));
    let (free, lend_ok) = (m.free_vram()?, !std::env::var("KING_PF_LEND").is_ok_and(|v| v == "0"));
    for (up, lend) in [(PREFILL_T_MAX, false), (PREFILL_T_MAX, true), (2048, false), (2048, true)] {
        if up <= t { continue; }
        if !lend && free >= min_free() + ws(up) {
            m.set_prefill_t(up);
            eprintln!("VRAM: prefill em blocos de {up} colunas ({} MiB a mais de workspace)", (ws(up) - ws(t)) >> 20);
            return Ok(());
        }
        if lend && lend_ok && lent(up).is_some_and(|b| free >= min_free() + b) {
            m.set_prefill_t(up);
            m.set_prefill_lend(t)?;
            eprintln!("VRAM: prefill em blocos de {up} colunas nos prompts de 2048 tokens ou mais, com as copias por colunas do King Engine emprestadas ao workspace ({} MiB de VRAM, {} MiB de RAM pinned, ~25 ms por pedido); nos outros, {t}",
                      lent(up).unwrap() >> 20, m.prefill_lend_bytes() >> 20);
            return Ok(());
        }
    }
    Ok(())
}

fn main() -> Res<()> {
    load_env()?;
    // KING_KV do .env/ambiente vale como --kv
    if let Ok(v) = std::env::var("KING_KV") {
        // SAFETY: single-thread.
        unsafe { std::env::set_var("QR_KV", v) };
    }
    // KV q4_0 por padrao: com f16 em ctx 32768 sobram so ~1,4 GiB de VRAM; q4_0 deixa ~2,5 GiB (PPL +~0,5 %)
    if std::env::var_os("QR_KV").is_none() {
        // SAFETY: ainda single-thread, antes de qualquer outra thread existir.
        unsafe { std::env::set_var("QR_KV", "q4_0") };
    }
    let mut a = std::env::args().skip(1);
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let (mut model, mut ctx, mut host, mut port, mut alias) = (
        std::env::var("KING_MODEL").ok(),
        env("KING_CTX", "32768").parse::<usize>().map_err(|_| "KING_CTX")?,
        env("KING_HOST", "127.0.0.1"),
        env("KING_PORT", "8090").parse::<u16>().map_err(|_| "KING_PORT")?,
        env("KING_ALIAS", "king"),
    );
    let mut reasoning = std::env::var("KING_REASONING").ok();
    let mut temp = std::env::var("KING_TEMP").ok().filter(|v| !v.is_empty());
    let mut think_budget = std::env::var("KING_THINK_BUDGET").ok().filter(|v| !v.is_empty())
        .map(|v| v.parse::<usize>().map_err(|_| "KING_THINK_BUDGET")).transpose()?;
    let mut mcp_proxy = std::env::var("KING_MCP_PROXY").is_ok_and(|v| v == "1");
    let mut mmproj = std::env::var("KING_MMPROJ").ok().filter(|v| !v.is_empty());
    let mut draft = std::env::var("KING_DRAFT").ok().filter(|v| !v.is_empty());
    let mut stt = std::env::var("KING_STT").ok().filter(|v| !v.is_empty());
    let mut tts = std::env::var("KING_TTS").ok().filter(|v| !v.is_empty());
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--model" => model = Some(v()?),
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--host" => host = v()?,
            "--port" => port = v()?.parse().map_err(|_| "--port")?,
            "--alias" => alias = v()?,
            "--reasoning" => reasoning = Some(v()?),
            "--temp" => temp = Some(v()?),
            "--think-budget" => think_budget = Some(v()?.parse().map_err(|_| "--think-budget")?),
            "--ui-mcp-proxy" => mcp_proxy = true,
            "--mmproj" => mmproj = Some(v()?),
            "--draft" => draft = Some(v()?),
            "--stt" => stt = Some(v()?),
            "--tts" => tts = Some(v()?),
            "--env" => { v()?; } // ja lido em load_env
            // SAFETY: ainda single-thread; o Model le QR_KV ao criar os caches.
            "--kv" => unsafe { std::env::set_var("QR_KV", v()?) },
            _ => return Err(format!("argumento desconhecido {k}")),
        }
    }
    if let Some(r) = reasoning {
        api::DEFAULT_EFFORT.set(api::effort_of(&r).map_err(|_| "--reasoning / KING_REASONING: off|low|high|xhigh")?).ok();
    }
    if let Some(t) = temp {
        let t = t.trim().parse::<f32>().ok().filter(|t| t.is_finite() && *t >= 0.0).ok_or("--temp / KING_TEMP: numero >= 0 (0 = greedy)")?;
        sample::DEFAULT_TEMP.set(t).ok();
    }
    let model = model.ok_or("--model GGUF (o primeiro shard) ou KING_MODEL obrigatorio")?;
    // voz antes do modelo: um diretorio errado falha logo, sem esperar a carga
    voice::load(stt.as_deref(), tts.as_deref())?;
    let g = Gguf::open(&model).map_err(|e| format!("{model}: {e}"))?;
    let tok = tokenizer(&g)?;
    if g.metadata().get("general.architecture").and_then(GV::as_str) == Some("muse-glimmer") {
        if mmproj.is_some() { return Err("--mmproj / KING_MMPROJ: o Muse Glimmer nao le imagens".into()); }
        return serve_muse(&g, tok, &model, draft.as_deref(), ctx, think_budget, &host, port, alias, mcp_proxy);
    }
    let id = |s: &str| tok.token_id(s).ok_or(format!("token {s} ausente"));
    let eos = g.metadata().get("tokenizer.ggml.eos_token_id").and_then(GV::as_u64).ok_or("eos_token_id ausente")? as u32;
    let stops = vec![eos, id("<|endoftext|>")?, id("<|im_start|>")?];
    let sp = [id("<think>")?, id("</think>")?, id("<tool_call>")?, id("</tool_call>")?];

    // pre-voo, como o `king`: pesos + KV (10 camadas) + indexer QSA + a folga minima; mais o resto fixo medido (contexto
    // CUDA, modulos, estados GDN, PLE, copias por colunas do King Engine, sobra das arenas: ~0,9 GiB) e o menor workspace do
    // prefill. E a conta da configuracao minima (retrato na RAM, blocos de 128): so descarta o que nao tem chance; quem
    // decide o que fica ligado e `vram_policy`, com a VRAM real depois da carga.
    let kvt = king_model::attn::KvType::from_env()?;
    let qsa = std::env::var("QR_QSA").map_or(true, |v| v != "0") && ctx > 2048 && std::env::var("QR_MK").map_or(true, |v| v != "0");
    let per_pos = 10 * kvt.token_bytes() as u64 + if qsa { 640 } else { 0 };
    let need = resident_bytes(&g) + ctx as u64 * per_pos + (900 << 20) + (min_free() as u64) + (64 << 20);
    let dev = king_cuda::Device::new().map_err(|e| e.to_string())?;
    let (free, total) = dev.mem_info().map_err(|e| e.to_string())?;
    eprintln!("VRAM livre {} MiB de {} MiB; precisa de ~{} MiB (ctx {ctx}, KV {kvt:?})", free >> 20, total >> 20, need >> 20);
    if (free as u64) < need {
        let max = (ctx as u64).saturating_sub((need - free as u64).div_ceil(per_pos));
        return Err(format!("VRAM livre insuficiente para ctx {ctx}: cabe ~{max} (ou pare o llama-server)"));
    }
    let t0 = Instant::now();
    let mut m = Model::new(&g, Mode::Resident, ctx)?;
    // aquecimento: monta o King Engine e os kernels do prefill
    let w = tok.encode("<|im_start|>user
hi<|im_end|>
", true);
    let (x, _) = m.prefill(&w, None, &mut |_, _| Ok(()))?;
    m.vram_mark("prefill de aquecimento (workspace solto)");
    m.decode(x)?;
    m.vram_mark("primeiro decode");
    vram_policy(&m, ctx, per_pos as usize)?;
    let mut snap = None;
    m.save_state(&mut snap)?;
    m.vram_mark("retrato do estado");
    m.reset()?;
    if let Some(s) = snap.as_mut() { s.tokens.clear(); }
    eprintln!("carga {:.1} s; caminho {}; VRAM livre {} MiB; prefill em blocos de {}", t0.elapsed().as_secs_f64(),
        if m.mk_level() == 2 { "King Engine" } else { "graph" }, m.free_vram()? >> 20, m.prefill_t());
    let vis = match &mmproj {
        Some(path) => {
            let t = Instant::now();
            let v = Vision::load(path).map_err(|e| format!("{path}: {e}"))?;
            eprintln!("visao: {path} em {:.1} s ({} MiB de RAM pinned; ate {} celulas por imagem)", t.elapsed().as_secs_f64(), v.host_bytes() >> 20, vision::max_tokens());
            Some(v)
        }
        None => None,
    };
    let pad = id("<|image_pad|>")?;
    let lg = PinnedBuf::new(VOCAB * 4).map_err(|e| e.to_string())?;
    let meta = |k: &str| g.metadata().get(k);
    let info = Arc::new(Info {
        alias, path: model.clone(), n_ctx: ctx, n_vocab: VOCAB,
        n_ctx_train: meta("qwen4exp.context_length").and_then(GV::as_u64).unwrap_or(0),
        template: meta("tokenizer.chat_template").and_then(GV::as_str).unwrap_or("").to_string(),
        bos: meta("tokenizer.ggml.bos_token_id").and_then(GV::as_u64).map_or(String::new(), |b| tok.decode(&[b as u32])),
        eos: tok.decode(&[eos]), mcp_proxy, vision: vis.is_some(), audio: voice::has_stt(), voices: voice::voices(), styles: voice::styles(),
    });
    // KING_SPEC=1: decodificacao especulativa (f16 e q4_0 em qualquer posicao; um bloco que cruzaria 2048 vira T = 1)
    // Configuracao que nao sabe verificar T colunas (p. ex. QR_S6_NSM < 82 na 3090): avisa e fica no T = 1, nunca falha o pedido
    let spec_ok = std::env::var("KING_SPEC").is_ok_and(|v| v == "1") && match m.verify_supported() {
        Ok(()) => true,
        Err(e) => { eprintln!("especulativo: desligado ({e}); decodificando com T = 1"); false }
    };
    let spec = if spec_ok {
        let dfl = Dfl::load(&mut m, &model)?;
        let sp = Spec::new(dfl)?;
        eprintln!("especulativo: fontes {:?}{}", sp.mode, if sp.dfl.is_some() { " (com DFlash2)" } else { "" });
        Some(sp)
    } else { None };
    prefill_t_up(&m)?;
    // retratos ao longo do prompt: a cada KING_CACHE_EVERY tokens, ate KING_CACHE_MIB de RAM pinned (0 desliga)
    let every = env("KING_CACHE_EVERY", "4096").parse::<usize>().map_err(|_| "KING_CACHE_EVERY")?;
    let ck_mib = env("KING_CACHE_MIB", "2048").parse::<usize>().map_err(|_| "KING_CACHE_MIB")?;
    let ck_max = (ck_mib << 20) / m.state_bytes();
    if ck_max > 0 {
        eprintln!("cache: retrato a cada {every} tokens do prompt, ate {ck_max} ({} MiB de RAM pinned cada)", m.state_bytes() >> 20);
    }
    let ck = cache::Ckpts::new(every, ck_max);
    let mut eng = Engine { m, tok, snap, ck, lg, cand: Vec::new(), ctx, think_budget, stops, sp, spec, vis, pad };

    serve(&host, port, info, |job| eng.run(job))
}

/// Escuta em `host:port`; cada conexao numa thread, os pedidos de geracao na fila de `run` (um por vez).
fn serve(host: &str, port: u16, info: Arc<Info>, mut run: impl FnMut(Job)) -> Res<()> {
    let server = Server::http(format!("{host}:{port}")).map_err(|e| format!("{host}:{port}: {e}"))?;
    eprintln!("ouvindo em http://{host}:{port} (modelo `{}`; a UI esta em /)", info.alias);
    let (jobs, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for rq in server.incoming_requests() {
            let (jobs, info) = (jobs.clone(), info.clone());
            std::thread::spawn(move || handle(rq, &jobs, &info));
        }
    });
    for job in rx { run(job); }
    Ok(())
}

/// O caminho do Muse Glimmer (`general.architecture = muse-glimmer`): `muse_engine`, o template e o parser de `muse_chat`.
#[allow(clippy::too_many_arguments)]
fn serve_muse(g: &Gguf, tok: Tokenizer, model: &str, draft: Option<&str>, ctx: usize, think_budget: Option<usize>, host: &str, port: u16,
              alias: String, mcp_proxy: bool) -> Res<()> {
    api::MUSE.store(true, Ordering::Relaxed);
    let meta = |k: &str| g.metadata().get(k);
    let vocab = meta("tokenizer.ggml.tokens").and_then(GV::as_arr).map_or(0, |a| a.len());
    let id = |k: &str| meta(k).and_then(GV::as_u64).map_or(String::new(), |b| tok.decode(&[b as u32]));
    let (bos, eos) = (id("tokenizer.ggml.bos_token_id"), id("tokenizer.ggml.eos_token_id"));
    let mut eng = muse_engine::Eng::load(g, tok, draft, ctx, think_budget)?;
    let info = Arc::new(Info {
        alias, path: model.to_string(), n_ctx: eng.ctx(), n_vocab: vocab,
        n_ctx_train: meta("muse-glimmer.context_length").and_then(GV::as_u64).unwrap_or(0),
        template: meta("tokenizer.chat_template").and_then(GV::as_str).unwrap_or("").to_string(),
        bos, eos, mcp_proxy, vision: false,
        audio: voice::has_stt(), voices: voice::voices(), styles: voice::styles(),
    });
    serve(host, port, info, |job| eng.run(job))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// Tokenizer do GGUF de `KING_MODEL` (so os metadados, sem GPU); sem ele, SKIP.
    fn tok() -> Option<Tokenizer> {
        let Ok(m) = std::env::var("KING_MODEL") else { eprintln!("SKIP: sem KING_MODEL"); return None };
        Some(tokenizer(&Gguf::open(&m).unwrap()).unwrap())
    }

    #[test]
    fn think_limit_keeps_a_quarter_for_the_answer() {
        // so o limite do pedido: 3/4 dele; sem limite nenhum, o contexto que sobra
        assert_eq!(think_limit(None, None, 32768), 24576);
        assert_eq!(think_limit(None, None, 65536 - 162), 49031);
        // o menor dos tres vale
        assert_eq!(think_limit(Some(512), Some(8000), 32768), 512);
        assert_eq!(think_limit(Some(30000), Some(8000), 32768), 8000);
        assert_eq!(think_limit(None, Some(30000), 32768), 24576);
        // limites minimos: com 1 token a fechar o raciocinio ja na saida; com 0, nada
        assert_eq!((think_limit(None, None, 1), think_limit(None, None, 0)), (1, 0));
    }

    #[test]
    fn expand_images() {
        let (p, at) = expand(&[1, 9, 2, 9, 3], 9, &[(2, 1), (1, 3)]).unwrap();
        assert_eq!((p, at), (vec![1, 9, 9, 2, 9, 9, 9, 3], vec![1, 4]));
        assert!(expand(&[1, 9], 9, &[]).is_err());
        assert!(expand(&[1], 9, &[(1, 1)]).is_err());
    }

    /// Como o Read do Claude Code: numero da linha, tab, linha.
    fn numbered(t: &str) -> String { t.lines().enumerate().map(|(i, l)| format!("{:6}\t{l}\n", i + 1)).collect() }

    /// Uma sessao de agente nos dois protocolos: system, pedido, Read de um arquivo do repo, raciocinio, Edit com codigo de
    /// varias linhas, resultado, resposta final e pedido seguinte; mais conversas simples. `file` vai no resultado do Read;
    /// o Edit acrescenta `add` depois do trecho citado.
    fn requests(file: &str, add: &str) -> Vec<(bool, Value)> {
        let read = numbered(file);
        let old: String = file.lines().skip(20).take(6).map(|l| format!("{l}\n")).collect();
        let s = json!({"type": "string"});
        let schema = json!({"type": "object", "properties": {"file_path": s, "old_string": s, "new_string": s, "replace_all": {"type": "boolean"}},
                            "required": ["file_path", "old_string", "new_string"]});
        let oa_tools = json!([{"type": "function", "function": {"name": "Read", "description": "Reads a file.", "parameters": {"type": "object", "properties": {"file_path": s}}}},
                              {"type": "function", "function": {"name": "Edit", "description": "Exact string replacement.\n\nUsage:\n- old_string must be unique.", "parameters": schema}}]);
        let an_tools = json!([{"name": "Read", "description": "Reads a file.", "input_schema": {"type": "object", "properties": {"file_path": s}}},
                              {"name": "Edit", "description": "Exact string replacement.\n\nUsage:\n- old_string must be unique.", "input_schema": schema}]);
        let sys = "You are an interactive CLI coding agent.\n\n# Rules\n- Read before editing.\n- Be concise.\n";
        let edit = json!({"file_path": "E:/DEV/King/x.rs", "old_string": old, "new_string": format!("{old}{add}"), "replace_all": false});
        let mut v = vec![];
        for effort in ["off", "low", "high", "xhigh"] {
            v.push((false, json!({"reasoning_effort": effort, "tools": oa_tools, "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "Em x.rs, acrescente um comentario depois do bloco da linha 21.\n"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "Read", "arguments": "{\"file_path\": \"E:/DEV/King/x.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c0", "content": read},
                {"role": "assistant", "content": "\nVou editar.\n\n", "reasoning_content": "\n\nO bloco esta nas linhas 21-26.\n", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Edit", "arguments": edit.to_string()}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "The file E:/DEV/King/x.rs has been updated successfully."},
                {"role": "assistant", "content": "Pronto: comentario acrescentado.", "reasoning_content": "Feito."},
                {"role": "user", "content": "  Agora rode os testes.  "}]})));
        }
        for think in [None, Some("enabled"), Some("adaptive")] {
            let mut b = json!({"max_tokens": 100, "system": [{"type": "text", "text": sys}], "tools": an_tools, "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Em x.rs, acrescente um comentario depois do bloco da linha 21."}]},
                {"role": "system", "content": "Contexto extra: o repo e em Rust.\n"},
                {"role": "assistant", "content": [{"type": "text", "text": "Vou ler."}, {"type": "tool_use", "id": "t0", "name": "Read", "input": {"file_path": "E:/DEV/King/x.rs"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": read}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "\nO bloco esta nas linhas 21-26.\n"}, {"type": "tool_use", "id": "t1", "name": "Edit", "input": edit}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "The file has been updated successfully."}]},
                                             {"type": "text", "text": "Agora rode os testes.\n"}]}]});
            if let Some(t) = think { b["thinking"] = json!({"type": t, "budget_tokens": 1024}); }
            v.push((true, b));
        }
        v.push((false, json!({"messages": [{"role": "user", "content": "Name three primary colors."}]})));
        v.push((false, json!({"chat_template_kwargs": {"enable_thinking": false}, "messages": [{"role": "system", "content": "Seja breve."},
            {"role": "user", "content": "oi\n\n"}, {"role": "assistant", "content": "\n\nOla!\n"}, {"role": "user", "content": "\ntudo bem?"}]})));
        v.push((true, json!({"max_tokens": 9, "system": "You are terse.", "messages": [{"role": "user", "content": "Name three primary colors."},
            {"role": "assistant", "content": "red, yellow, blue"}, {"role": "user", "content": "And the secondary ones?"}]})));
        v
    }

    fn parse(an: bool, b: &Value) -> api::Parsed {
        if an { api::parse_anthropic(&b.to_string()).unwrap() } else { api::parse_openai(&b.to_string()).unwrap() }
    }

    /// Sem especial no conteudo, os ids do prompt sao os do caminho antigo (o texto todo com `parse_special`), um por um.
    #[test]
    fn prompt_ids_unchanged_without_specials() {
        let Some(tok) = tok() else { return };
        let mut n = 0;
        for file in [include_str!("../../king-gguf/src/lib.rs"), include_str!("../../king-model/src/gdn.rs")] {
            for (an, b) in requests(file, "// novo\n") {
                let p = parse(an, &b).req.prompt;
                let ids = tok.encode_prompt(&p);
                assert_eq!(ids, tok.encode(&p.text, true), "{}", &p.text[..200.min(p.text.len())]);
                n += ids.len();
            }
        }
        eprintln!("{n} ids identicos");
    }

    /// Um arquivo com `<|im_end|>` e `<think>` literais (o proprio tokenizer) no resultado do Read e citado de volta no
    /// Edit: os especiais do prompt sao so os do template, e o texto do arquivo volta inteiro no decode.
    #[test]
    fn specials_in_files_stay_text() {
        let Some(tok) = tok() else { return };
        let file = include_str!("../../king-tok/src/lib.rs");
        let clean = include_str!("../../king-gguf/src/lib.rs");
        let old: String = file.lines().filter(|l| l.contains("<|im_end|>")).take(1).map(|l| format!("{l}\n")).collect();
        assert!(!old.is_empty());
        // o Edit tambem cita a linha com o especial; as 7 primeiras sao as sessoes de agente (as outras nao tem o arquivo)
        for ((an, b), (_, c)) in requests(file, &old).into_iter().zip(requests(clean, "// novo\n")).take(7) {
            let (p, q) = (parse(an, &b).req.prompt, parse(an, &c).req.prompt);
            let ids = tok.encode_prompt(&p);
            let ctl = |ids: &[u32]| ids.iter().copied().filter(|&i| tok.is_control(i)).collect::<Vec<_>>();
            assert_eq!(ctl(&ids), ctl(&tok.encode_prompt(&q)));
            assert!(tok.decode(&ids).contains(&numbered(file)), "o arquivo numerado volta inteiro");
            assert_ne!(ids, tok.encode(&p.text, true), "o caminho antigo fazia do conteudo tokens especiais");
        }
    }
}
