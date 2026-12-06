//! king-server: API OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`) sobre o King Engine. Um modelo, batch 1,
//! um pedido por vez (os outros esperam na fila do canal). Cache de prompt de um slot: o KV e truncado por posicao e o
//! estado recorrente (GDN, PLE, anel do QSA) volta do retrato tirado no fim do ultimo prompt.
//!
//! king-server [--model GGUF] [--ctx 32768] [--kv f16|q4_0] [--host 127.0.0.1] [--port 8090] [--alias king]
mod api;
mod sample;

use api::{chunk, error_json, Done, Ev, Finish, Out, Req};
use king_cuda::PinnedBuf;
use king_gguf::{Gguf, Value as GV};
use king_model::forward::{resident_bytes, Mode, Model, Snapshot};
use king_tok::{StreamDecoder, Tokenizer};
use sample::{sample, Rng, Stopper};
use serde_json::json;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server};

type Res<T> = Result<T, String>;

/// Linhas do `output.weight` (logits por token).
const VOCAB: usize = 248320;

struct Job { req: Req, tx: Sender<Ev> }

fn strs(g: &Gguf, k: &str) -> Res<Vec<String>> {
    let a = g.metadata().get(k).and_then(GV::as_arr).ok_or(format!("{k} ausente"))?;
    a.iter().map(|v| v.as_str().map(str::to_string).ok_or(format!("{k}: nao e string"))).collect()
}

fn tokenizer(g: &Gguf) -> Res<Tokenizer> {
    let ty = g.metadata().get("tokenizer.ggml.token_type").and_then(GV::as_arr).ok_or("token_type ausente")?;
    let ty = ty.iter().map(|v| v.as_u64().map(|x| x as i32).ok_or("token_type")).collect::<Result<_, _>>()?;
    Tokenizer::new(strs(g, "tokenizer.ggml.tokens")?, strs(g, "tokenizer.ggml.merges")?, ty).map_err(|e| e.to_string())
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
    /// Copia pinned dos logits (so com temperatura > 0 ou penalidade).
    lg: PinnedBuf,
    cand: Vec<(u32, f32)>,
    ctx: usize,
    /// EOS do GGUF, `<|endoftext|>` e `<|im_start|>`.
    stops: Vec<u32>,
    /// `<think>`, `</think>`, `<tool_call>`, `</tool_call>`.
    sp: [u32; 4],
}

impl Engine<'_> {
    /// Quantos tokens do inicio de `p` ja estao no estado: o estado vivo (ultimo prompt + o que foi gerado) ou o retrato do
    /// fim do ultimo prompt. Sempre sobra ao menos um token para o prefill (dele saem os logits).
    fn reuse(&mut self, p: &[u32]) -> Res<usize> {
        let live = self.m.tokens.len();
        let live_ok = live > 0 && live < p.len() && p.starts_with(&self.m.tokens);
        let sn = self.snap.as_ref().map_or(0, |s| s.tokens.len());
        let snap_ok = sn > 0 && sn < p.len() && self.snap.as_ref().is_some_and(|s| p.starts_with(&s.tokens));
        if live_ok && (live >= sn || !snap_ok) { return Ok(live); }
        if snap_ok { self.m.restore_state(self.snap.as_ref().unwrap())?; return Ok(sn); }
        self.m.reset()?;
        Ok(0)
    }

    fn run(&mut self, job: Job) {
        if let Err(m) = self.generate(&job) {
            eprintln!("erro: {m}");
            let _ = job.tx.send(Ev::Err(m));
            // estado incerto: comeca do zero no proximo pedido
            let _ = self.m.reset();
            if let Some(s) = self.snap.as_mut() { s.tokens.clear(); }
        }
    }

    fn generate(&mut self, job: &Job) -> Res<()> {
        let (t0, r) = (Instant::now(), &job.req);
        let p = self.tok.encode(&r.prompt, true);
        if p.is_empty() || p.len() >= self.ctx { return Err(format!("prompt de {} tokens nao cabe no contexto de {}", p.len(), self.ctx)); }
        if std::env::var("KING_NO_CACHE").is_ok_and(|v| v == "1") { self.m.reset()?; }
        let cached = self.reuse(&p)?;
        let (mut next, _) = self.m.prefill(&p[cached..], None, &mut |_, _| Ok(()))?;
        self.m.save_state(&mut self.snap)?;
        let pp = &r.params;
        let greedy = pp.temperature <= 0.0 && pp.repeat_penalty == 1.0;
        let mut rng = Rng::new(pp.seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)));
        let mut hist = p.clone();
        let mut cand = std::mem::take(&mut self.cand);
        let mut samp_ms = 0.0;
        if !greedy { self.m.logits_into(f32s(&mut self.lg))?; next = sample(f32s(&mut self.lg), &hist, pp, &mut rng, &mut cand); }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("prompt {} tokens ({cached} do cache) em {prompt_ms:.1} ms", p.len());
        if job.tx.send(Ev::Start { prompt: p.len(), cached }).is_err() { self.cand = cand; return Ok(()); }
        let [think_on, think_off, tool_on, tool_off] = self.sp;
        let mut think = p.last() == Some(&think_on);
        let (mut lead, mut tool, mut had_tool) = ([true, true], None::<String>, false);
        let (mut dec, mut stop) = (StreamDecoder::default(), Stopper::new(r.stop.clone()));
        let (t1, mut ntok, mut steps, mut ids) = (Instant::now(), 0usize, Vec::new(), Vec::new());
        // texto novo de um canal; o comeco de cada canal perde o espaco inicial
        let push = |emit: &mut Vec<Ev>, lead: &mut bool, think: bool, text: String| {
            let t = if *lead { text.trim_start() } else { &text };
            if t.is_empty() { return; }
            *lead = false;
            emit.push(Ev::Text { think, text: t.to_string() });
        };
        let finish = loop {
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
                if let Some(t) = tool.as_mut() { t.push_str(&text); }
                else if think { push(&mut emit, &mut lead[0], true, text); }
                else { let (o, h) = stop.push(&text); push(&mut emit, &mut lead[1], false, o); hit = h; }
            }
            for e in emit { if job.tx.send(e).is_err() { eprintln!("cliente saiu depois de {ntok} tokens"); self.cand = cand; return Ok(()); } }
            if let Some(s) = hit { break Finish::StopSeq(s); }
            if ntok >= r.max_tokens.unwrap_or(usize::MAX) || self.m.tokens.len() >= self.ctx { break Finish::Length; }
            let ts = Instant::now();
            next = self.m.decode(next)?;
            if !greedy {
                let tsm = Instant::now();
                self.m.logits_into(f32s(&mut self.lg))?;
                next = sample(f32s(&mut self.lg), &hist, pp, &mut rng, &mut cand);
                samp_ms += tsm.elapsed().as_secs_f64() * 1e3;
            }
            steps.push(ts.elapsed().as_secs_f64() * 1e3);
        };
        self.cand = cand;
        if !matches!(finish, Finish::StopSeq(_)) {
            let mut emit = vec![];
            let tail = dec.finish();
            if tool.is_none() {
                if think { push(&mut emit, &mut lead[0], true, tail); }
                else { let (o, _) = stop.push(&tail); let o = o + &stop.finish(); push(&mut emit, &mut lead[1], false, o); }
            }
            for e in emit { let _ = job.tx.send(e); }
        }
        steps.sort_by(f64::total_cmp);
        let gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        let step_ms = steps.get(steps.len() / 2).copied().unwrap_or(0.0);
        eprintln!("gerados {ntok} tokens em {gen_ms:.0} ms ({:.1} t/s; passo mediano {step_ms:.3} ms; sampling {:.3} ms/token); fim {finish:?}",
            ntok as f64 / gen_ms * 1e3, if steps.is_empty() { 0.0 } else { samp_ms / steps.len() as f64 });
        let debug = r.debug.then(|| json!({"prompt": r.prompt, "prompt_ids": p, "text": self.tok.decode(&ids), "ids": ids}));
        let _ = job.tx.send(Ev::Done(Done { finish, ntok, prompt_ms, gen_ms, step_ms, debug }));
        Ok(())
    }
}

fn reply(rq: Request, code: u16, v: &serde_json::Value) -> std::io::Result<()> {
    let h = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    rq.respond(Response::from_string(v.to_string()).with_status_code(code).with_header(h))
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
    let (stream, mut out) = (p.stream, Out::new(anthropic, id, alias.to_string(), now_s(), p.tools));
    if jobs.send(Job { req: p.req, tx }).is_err() { return reply(rq, 503, &error_json(anthropic, "motor parado")); }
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

fn handle(rq: Request, jobs: &Sender<Job>, alias: &str) {
    let url = rq.url().split('?').next().unwrap_or("").to_string();
    let r = match (rq.method(), url.as_str()) {
        (Method::Get, "/health") => reply(rq, 200, &json!({"status": "ok"})),
        (Method::Get, "/v1/models" | "/models") => reply(rq, 200, &json!({"object": "list", "data": [{"id": alias, "object": "model", "created": 0, "owned_by": "king"}]})),
        (Method::Post, "/v1/chat/completions" | "/chat/completions") => generate(rq, false, jobs, alias),
        (Method::Post, "/v1/messages") => generate(rq, true, jobs, alias),
        _ => reply(rq, 404, &json!({"error": {"message": format!("rota {url} nao existe"), "type": "not_found"}})),
    };
    if let Err(e) = r { eprintln!("http {url}: {e}"); }
}

fn main() -> Res<()> {
    let mut a = std::env::args().skip(1);
    let (mut model, mut ctx, mut host, mut port, mut alias) = (king_model::MODEL.to_string(), 32768usize, "127.0.0.1".to_string(), 8090u16, "king".to_string());
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--model" => model = v()?,
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--host" => host = v()?,
            "--port" => port = v()?.parse().map_err(|_| "--port")?,
            "--alias" => alias = v()?,
            // SAFETY: ainda single-thread; o Model le QR_KV ao criar os caches.
            "--kv" => unsafe { std::env::set_var("QR_KV", v()?) },
            _ => return Err(format!("argumento desconhecido {k}")),
        }
    }
    // King Engine por padrao (QR_MK=2, x int8 nas linhas Q8_0); o ambiente manda se ja estiver definido.
    for (k, v) in [("QR_MK", "2"), ("QR_S6_X8R", "1")] {
        // SAFETY: single-thread ate aqui.
        if std::env::var(k).is_err() { unsafe { std::env::set_var(k, v) } }
    }
    let g = Gguf::open(&model).map_err(|e| e.to_string())?;
    let tok = tokenizer(&g)?;
    let id = |s: &str| tok.token_id(s).ok_or(format!("token {s} ausente"));
    let eos = g.metadata().get("tokenizer.ggml.eos_token_id").and_then(GV::as_u64).ok_or("eos_token_id ausente")? as u32;
    let stops = vec![eos, id("<|endoftext|>")?, id("<|im_start|>")?];
    let sp = [id("<think>")?, id("</think>")?, id("<tool_call>")?, id("</tool_call>")?];

    // pre-voo, como o `king`: pesos + KV (10 camadas) + indexer QSA + 1,5 GiB de folga; mais as copias por colunas do King
    // Engine (~560 MiB), o retrato do estado (~64 MiB) e o workspace do prefill (~210 MiB a T = 512)
    let kvt = king_model::attn::KvType::from_env()?;
    let qsa = std::env::var("QR_QSA").map_or(true, |v| v != "0") && ctx > 2048 && std::env::var("QR_MK").is_ok_and(|v| v == "2");
    let need = resident_bytes(&g) + (ctx as u64) * (10 * kvt.token_bytes() as u64 + if qsa { 640 } else { 0 }) + (64 << 20) + (3 << 29) + ((560 + 64 + 210) << 20);
    let dev = king_cuda::Device::new().map_err(|e| e.to_string())?;
    let (free, total) = dev.mem_info().map_err(|e| e.to_string())?;
    eprintln!("VRAM livre {} MiB de {} MiB; precisa de {} MiB (ctx {ctx}, KV {kvt:?})", free >> 20, total >> 20, need >> 20);
    if (free as u64) < need { return Err("VRAM livre insuficiente (pare o llama-server ou reduza --ctx)".into()); }
    let t0 = Instant::now();
    let mut m = Model::new(&g, Mode::Resident, ctx)?;
    // aquecimento: monta o King Engine, os kernels do prefill e o retrato
    let w = tok.encode("<|im_start|>user\nhi<|im_end|>\n", true);
    let (x, _) = m.prefill(&w, None, &mut |_, _| Ok(()))?;
    m.decode(x)?;
    let mut snap = None;
    m.save_state(&mut snap)?;
    m.reset()?;
    if let Some(s) = snap.as_mut() { s.tokens.clear(); }
    let free = m.free_vram()?;
    eprintln!("carga {:.1} s; caminho {}; VRAM livre {} MiB", t0.elapsed().as_secs_f64(),
        match m.mk_level() { 2 => "King Engine", 1 => "S4", _ => "graph" }, free >> 20);
    if free < (1536 + 210) << 20 { return Err(format!("sobram {} MiB de VRAM; o minimo e 1536 + o workspace do prefill (210)", free >> 20)); }
    let lg = PinnedBuf::new(VOCAB * 4).map_err(|e| e.to_string())?;
    let mut eng = Engine { m, tok, snap, lg, cand: Vec::new(), ctx, stops, sp };

    let server = Server::http(format!("{host}:{port}")).map_err(|e| format!("{host}:{port}: {e}"))?;
    eprintln!("ouvindo em http://{host}:{port} (modelo `{alias}`)");
    let (jobs, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for rq in server.incoming_requests() {
            let (jobs, alias) = (jobs.clone(), alias.clone());
            std::thread::spawn(move || handle(rq, &jobs, &alias));
        }
    });
    for job in rx { eng.run(job); }
    Ok(())
}
