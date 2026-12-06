//! Protocolos: pedido OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`) -> `Req` (prompt ja renderizado pelo
//! template do GGUF) e os eventos do motor (`Ev`) -> respostas JSON / SSE de cada um.
use crate::sample::Params;
use king_tok::{Effort, Message, Role, ToolCall};
use serde_json::{json, Map, Value};

/// O que o motor precisa para gerar.
#[derive(Debug, Default)]
pub struct Req {
    pub prompt: String,
    pub params: Params,
    /// None = ate encher o contexto.
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    /// `"king_debug": true`: a resposta traz o prompt renderizado e os ids.
    pub debug: bool,
}

/// Pedido ja interpretado: o `Req` e o que a resposta precisa saber.
pub struct Parsed {
    pub req: Req,
    pub stream: bool,
    /// Ferramentas no formato OpenAI (`{"type": "function", "function": {...}}`), para tipar os argumentos.
    pub tools: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Finish { Stop, Length, StopSeq(String), Tool }

#[derive(Debug)]
pub enum Ev {
    /// Prompt processado: tokens do prompt e quantos vieram do cache.
    Start { prompt: usize, cached: usize },
    /// Texto novo, de raciocinio (`think`) ou de resposta.
    Text { think: bool, text: String },
    /// Texto cru entre `<tool_call>` e `</tool_call>`.
    Tool(String),
    Done(Done),
    Err(String),
}

#[derive(Debug)]
pub struct Done {
    pub finish: Finish,
    pub ntok: usize,
    pub prompt_ms: f64,
    pub gen_ms: f64,
    /// Mediana do tempo de um passo de decode (ms).
    pub step_ms: f64,
    pub debug: Option<Value>,
}

fn bad(m: impl Into<String>) -> String { m.into() }

/// `tojson` do Jinja (= `json.dumps` do Python): separadores ", " e ": ", sem escapar nao-ASCII, ordem das chaves mantida.
pub fn pyjson(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(pyjson).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), pyjson(v))).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}

/// Texto de um `content` (string, lista de partes `text`, ou null). Midia -> erro.
fn text_of(c: Option<&Value>) -> Result<String, String> {
    match c {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(a)) => {
            let mut s = String::new();
            for p in a {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => s.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                    Some(t) => return Err(bad(format!("parte de conteudo `{t}` nao suportada (so texto)"))),
                    None => if let Some(t) = p.as_str() { s.push_str(t) } else { return Err(bad("parte de conteudo sem `type`")) },
                }
            }
            Ok(s)
        }
        Some(v) => Ok(v.to_string()),
    }
}

/// Argumentos de uma chamada (objeto, ou string JSON de objeto) -> pares renderizados como o template.
fn render_args(a: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let o = match a {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(vec![]),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).map_err(|e| bad(format!("arguments nao e JSON: {e}")))?,
        Some(v) => v.clone(),
    };
    let Value::Object(o) = o else { return Err(bad("arguments: esperado objeto")) };
    Ok(o.into_iter().map(|(k, v)| (k, match v { Value::String(s) => s, v => pyjson(&v) })).collect())
}

fn num<T: serde::de::DeserializeOwned>(b: &Value, k: &str) -> Result<Option<T>, String> {
    match b.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone()).map(Some).map_err(|_| bad(format!("`{k}` invalido"))),
    }
}

/// Parametros de sampling comuns aos dois protocolos.
fn params(b: &Value) -> Result<Params, String> {
    let mut p = Params::default();
    if let Some(v) = num::<f32>(b, "temperature")? { p.temperature = v; }
    if let Some(v) = num::<usize>(b, "top_k")? { p.top_k = v; }
    if let Some(v) = num::<f32>(b, "top_p")? { p.top_p = v; }
    if let Some(v) = num::<f32>(b, "min_p")? { p.min_p = v; }
    if let Some(v) = num::<u64>(b, "seed")? { p.seed = Some(v); }
    if let Some(v) = num::<f32>(b, "repeat_penalty")? { p.repeat_penalty = v; }
    if let Some(v) = num::<usize>(b, "repeat_last_n")? { p.repeat_last_n = v; }
    Ok(p)
}

fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

fn effort_of(s: &str) -> Result<Effort, String> {
    Ok(match s {
        "off" | "none" | "minimal" => Effort::Off,
        "low" => Effort::Low,
        "medium" | "high" => Effort::High,
        "xhigh" | "max" => Effort::XHigh,
        _ => return Err(bad(format!("reasoning_effort `{s}` desconhecido"))),
    })
}

fn body(text: &str) -> Result<Value, String> {
    let b: Value = serde_json::from_str(text).map_err(|e| bad(format!("JSON invalido: {e}")))?;
    if !b.is_object() { return Err(bad("corpo nao e objeto JSON")); }
    Ok(b)
}

/// `/v1/chat/completions`.
pub fn parse_openai(text: &str) -> Result<Parsed, String> {
    let b = body(text)?;
    let msgs = b.get("messages").and_then(Value::as_array).ok_or("`messages` ausente")?;
    let mut out = vec![];
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).ok_or("mensagem sem `role`")?;
        let content = text_of(m.get("content"))?;
        out.push(match role {
            "system" | "developer" => Message::new(Role::System, content),
            "user" => Message::new(Role::User, content),
            "tool" => Message::new(Role::Tool, content),
            "assistant" => {
                let mut a = Message::new(Role::Assistant, content);
                a.reasoning = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).map(String::from);
                for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    let f = c.get("function").unwrap_or(c);
                    a.tool_calls.push(ToolCall { name: f.get("name").and_then(Value::as_str).unwrap_or("").into(), args: render_args(f.get("arguments"))? });
                }
                a
            }
            r => return Err(bad(format!("role `{r}` desconhecido"))),
        });
    }
    let no_tools = b.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = if no_tools { vec![] } else {
        b.get("tools").and_then(Value::as_array).into_iter().flatten().map(|t| {
            if t.get("function").is_some() { json!({"type": "function", "function": t["function"]}) } else { json!({"type": "function", "function": t}) }
        }).collect()
    };
    let mut effort = match b.get("reasoning_effort").and_then(Value::as_str) { Some(s) => effort_of(s)?, None => Effort::High };
    if b.pointer("/chat_template_kwargs/enable_thinking") == Some(&Value::Bool(false)) { effort = Effort::Off; }
    if let Some(s) = b.pointer("/chat_template_kwargs/reasoning_effort").and_then(Value::as_str) { effort = effort_of(s)?; }
    let tj: Vec<String> = tools.iter().map(pyjson).collect();
    let req = Req {
        prompt: king_tok::format_chat(&out, &tj, effort, true),
        params: params(&b)?,
        max_tokens: num::<usize>(&b, "max_completion_tokens")?.or(num::<usize>(&b, "max_tokens")?),
        stop: strings(b.get("stop")),
        debug: b.get("king_debug") == Some(&Value::Bool(true)),
    };
    Ok(Parsed { req, stream: b.get("stream") == Some(&Value::Bool(true)), tools })
}

/// `/v1/messages`. `system` no topo e mensagens `role: "system"` no meio (o Claude Code manda) viram turnos de system.
pub fn parse_anthropic(text: &str) -> Result<Parsed, String> {
    let b = body(text)?;
    let msgs = b.get("messages").and_then(Value::as_array).ok_or("`messages` ausente")?;
    let mut out = vec![];
    let sys = text_of(b.get("system"))?;
    if !sys.is_empty() { out.push(Message::new(Role::System, sys)); }
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).ok_or("mensagem sem `role`")?;
        let blocks: Vec<Value> = match m.get("content") {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(a)) => a.clone(),
            _ => vec![],
        };
        match role {
            "system" => out.push(Message::new(Role::System, text_of(Some(&Value::Array(blocks)))?)),
            "user" => {
                // resultados de ferramenta primeiro (cada um num turno `tool`), depois o texto do usuario
                let mut user = String::new();
                for bl in &blocks {
                    match bl.get("type").and_then(Value::as_str) {
                        Some("tool_result") => {
                            let c = match bl.get("content") { Some(Value::Array(a)) => text_of(Some(&Value::Array(a.iter().filter(|x| x.get("type").and_then(Value::as_str) == Some("text")).cloned().collect())))?, c => text_of(c)? };
                            out.push(Message::new(Role::Tool, c));
                        }
                        Some("text") => user.push_str(bl.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some(t) => return Err(bad(format!("bloco `{t}` nao suportado (so texto e ferramentas)"))),
                        None => return Err(bad("bloco sem `type`")),
                    }
                }
                if !user.is_empty() || !blocks.iter().any(|x| x.get("type").and_then(Value::as_str) == Some("tool_result")) { out.push(Message::new(Role::User, user)); }
            }
            "assistant" => {
                let mut a = Message::new(Role::Assistant, "");
                for bl in &blocks {
                    match bl.get("type").and_then(Value::as_str) {
                        Some("text") => a.content.push_str(bl.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some("thinking") => a.reasoning.get_or_insert_default().push_str(bl.get("thinking").and_then(Value::as_str).unwrap_or("")),
                        Some("redacted_thinking") => {}
                        Some("tool_use") => a.tool_calls.push(ToolCall { name: bl.get("name").and_then(Value::as_str).unwrap_or("").into(), args: render_args(bl.get("input"))? }),
                        Some(t) => return Err(bad(format!("bloco `{t}` nao suportado no assistente"))),
                        None => return Err(bad("bloco sem `type`")),
                    }
                }
                out.push(a);
            }
            r => return Err(bad(format!("role `{r}` desconhecido"))),
        }
    }
    let no_tools = b.pointer("/tool_choice/type").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = if no_tools { vec![] } else {
        b.get("tools").and_then(Value::as_array).into_iter().flatten().filter(|t| t.get("input_schema").is_some()).map(|t| {
            let mut f = Map::new();
            f.insert("name".into(), t.get("name").cloned().unwrap_or(Value::Null));
            if let Some(d) = t.get("description") { f.insert("description".into(), d.clone()); }
            f.insert("parameters".into(), t["input_schema"].clone());
            json!({"type": "function", "function": f})
        }).collect()
    };
    let effort = match b.pointer("/thinking/type").and_then(Value::as_str) {
        Some("enabled") | Some("adaptive") => Effort::High,
        _ => Effort::Off,
    };
    let tj: Vec<String> = tools.iter().map(pyjson).collect();
    let req = Req {
        prompt: king_tok::format_chat(&out, &tj, effort, true),
        params: params(&b)?,
        max_tokens: num::<usize>(&b, "max_tokens")?,
        stop: strings(b.get("stop_sequences")),
        debug: b.get("king_debug") == Some(&Value::Bool(true)),
    };
    Ok(Parsed { req, stream: b.get("stream") == Some(&Value::Bool(true)), tools })
}

/// Texto entre `<tool_call>` e `</tool_call>` (`<function=N>\n<parameter=P>\nV\n</parameter>\n...</function>`) -> (nome,
/// argumentos). O tipo do parametro vem do schema da ferramenta: `string` fica texto; o resto tenta JSON.
pub fn parse_tool(raw: &str, tools: &[Value]) -> Option<(String, Map<String, Value>)> {
    let r = raw.trim();
    let rest = r.strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim().to_string();
    let props = tools.iter().find(|t| t.pointer("/function/name").and_then(Value::as_str) == Some(name.as_str()))
        .and_then(|t| t.pointer("/function/parameters/properties").cloned());
    let mut args = Map::new();
    while let Some(i) = rest.find("<parameter=") {
        let (k, after) = rest[i + 11..].split_once('>')?;
        let end = after.find("</parameter>")?;
        let mut v = &after[..end];
        v = v.strip_prefix('\n').unwrap_or(v);
        v = v.strip_suffix('\n').unwrap_or(v);
        let ty = props.as_ref().and_then(|p| p.get(k)).and_then(|p| p.get("type")).and_then(Value::as_str);
        let val = if ty == Some("string") { Value::String(v.into()) } else { serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.into())) };
        args.insert(k.trim().to_string(), val);
        rest = &after[end + 12..];
    }
    rest.trim().strip_prefix("</function>")?;
    Some((name, args))
}

/// Um evento SSE: `event:` opcional e a linha `data:`.
pub fn sse(event: Option<&str>, data: &str) -> String {
    match event { Some(e) => format!("event: {e}\ndata: {data}\n\n"), None => format!("data: {data}\n\n") }
}

/// Um pedaco do corpo em `Transfer-Encoding: chunked` (o vazio termina o corpo).
pub fn chunk(s: &str) -> String { format!("{:x}\r\n{s}\r\n", s.len()) }

fn finish_openai(f: &Finish) -> &'static str { match f { Finish::Stop | Finish::StopSeq(_) => "stop", Finish::Length => "length", Finish::Tool => "tool_calls" } }
fn finish_anthropic(f: &Finish) -> &'static str { match f { Finish::Stop => "end_turn", Finish::StopSeq(_) => "stop_sequence", Finish::Length => "max_tokens", Finish::Tool => "tool_use" } }

fn timings(start: (usize, usize), d: &Done) -> Value {
    json!({"prompt_n": start.0 - start.1, "cache_n": start.1, "prompt_ms": d.prompt_ms, "predicted_n": d.ntok, "predicted_ms": d.gen_ms,
           "predicted_per_second": if d.gen_ms > 0.0 { d.ntok as f64 / d.gen_ms * 1e3 } else { 0.0 }, "decode_step_ms_median": d.step_ms})
}

/// Uma chamada de ferramenta pronta: (nome, argumentos) ou, se nao deu para ler, `None` (o texto cru vai como resposta).
fn tool_or_text(raw: &str, tools: &[Value]) -> Result<(String, Map<String, Value>), String> {
    parse_tool(raw, tools).ok_or_else(|| format!("<tool_call>{raw}</tool_call>"))
}

/// Estado de uma resposta (stream ou nao) de um dos dois protocolos: recebe os eventos do motor e devolve os eventos SSE a
/// escrever (no modo stream) ou acumula para o JSON final.
pub struct Out {
    pub anthropic: bool,
    pub id: String,
    pub model: String,
    pub created: u64,
    pub tools: Vec<Value>,
    start: (usize, usize),
    think: String,
    text: String,
    calls: Vec<(String, Map<String, Value>)>,
    /// Anthropic stream: bloco aberto (0 = nenhum, 1 = thinking, 2 = text) e o indice do proximo.
    open: u8,
    idx: usize,
}

impl Out {
    pub fn new(anthropic: bool, id: String, model: String, created: u64, tools: Vec<Value>) -> Self {
        Self { anthropic, id, model, created, tools, start: (0, 0), think: String::new(), text: String::new(), calls: vec![], open: 0, idx: 0 }
    }

    fn chunk_oa(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }

    fn usage_oa(&self, d: &Done) -> Value {
        json!({"prompt_tokens": self.start.0, "completion_tokens": d.ntok, "total_tokens": self.start.0 + d.ntok,
               "prompt_tokens_details": {"cached_tokens": self.start.1}})
    }

    fn usage_an(&self, d: &Done) -> Value {
        json!({"input_tokens": self.start.0 - self.start.1, "output_tokens": d.ntok, "cache_read_input_tokens": self.start.1, "cache_creation_input_tokens": 0})
    }

    /// Anthropic stream: fecha o bloco aberto e, se `kind` != 0, abre um novo desse tipo.
    fn block(&mut self, kind: u8, ev: &mut Vec<String>) {
        if self.open == kind { return; }
        if self.open != 0 {
            ev.push(sse(Some("content_block_stop"), &json!({"type": "content_block_stop", "index": self.idx - 1}).to_string()));
        }
        self.open = kind;
        if kind == 0 { return; }
        let cb = if kind == 1 { json!({"type": "thinking", "thinking": ""}) } else { json!({"type": "text", "text": ""}) };
        ev.push(sse(Some("content_block_start"), &json!({"type": "content_block_start", "index": self.idx, "content_block": cb}).to_string()));
        self.idx += 1;
    }

    /// Eventos SSE para um evento do motor (no modo nao-stream so acumula; a saida pode ser ignorada).
    pub fn on(&mut self, e: Ev) -> Vec<String> {
        let mut ev = vec![];
        match e {
            Ev::Start { prompt, cached } => {
                self.start = (prompt, cached);
                if self.anthropic {
                    let msg = json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null,
                                     "stop_sequence": null, "usage": {"input_tokens": prompt - cached, "output_tokens": 0, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}});
                    ev.push(sse(Some("message_start"), &json!({"type": "message_start", "message": msg}).to_string()));
                } else {
                    ev.push(sse(None, &self.chunk_oa(json!({"role": "assistant", "content": ""}), None).to_string()));
                }
            }
            Ev::Text { think, text } => {
                if text.is_empty() { return ev; }
                if think { self.think.push_str(&text) } else { self.text.push_str(&text) }
                if self.anthropic {
                    self.block(if think { 1 } else { 2 }, &mut ev);
                    let d = if think { json!({"type": "thinking_delta", "thinking": text}) } else { json!({"type": "text_delta", "text": text}) };
                    ev.push(sse(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": self.idx - 1, "delta": d}).to_string()));
                } else {
                    let d = if think { json!({"reasoning_content": text}) } else { json!({"content": text}) };
                    ev.push(sse(None, &self.chunk_oa(d, None).to_string()));
                }
            }
            Ev::Tool(raw) => match tool_or_text(&raw, &self.tools) {
                Err(t) => return self.on(Ev::Text { think: false, text: t }),
                Ok((name, args)) => {
                    let n = self.calls.len();
                    if self.anthropic {
                        self.block(0, &mut ev);
                        let tid = format!("toolu_{}_{n}", self.id);
                        ev.push(sse(Some("content_block_start"), &json!({"type": "content_block_start", "index": self.idx,
                            "content_block": {"type": "tool_use", "id": tid, "name": name, "input": {}}}).to_string()));
                        ev.push(sse(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": self.idx,
                            "delta": {"type": "input_json_delta", "partial_json": Value::Object(args.clone()).to_string()}}).to_string()));
                        ev.push(sse(Some("content_block_stop"), &json!({"type": "content_block_stop", "index": self.idx}).to_string()));
                        self.idx += 1;
                    } else {
                        let c = json!([{"index": n, "id": format!("call_{}_{n}", self.id), "type": "function",
                                        "function": {"name": name, "arguments": Value::Object(args.clone()).to_string()}}]);
                        ev.push(sse(None, &self.chunk_oa(json!({"tool_calls": c}), None).to_string()));
                    }
                    self.calls.push((name, args));
                }
            },
            Ev::Done(d) => {
                if self.anthropic {
                    self.block(0, &mut ev);
                    let sseq = match &d.finish { Finish::StopSeq(s) => json!(s), _ => Value::Null };
                    ev.push(sse(Some("message_delta"), &json!({"type": "message_delta", "delta": {"stop_reason": finish_anthropic(&d.finish), "stop_sequence": sseq},
                        "usage": self.usage_an(&d), "timings": timings(self.start, &d)}).to_string()));
                    ev.push(sse(Some("message_stop"), &json!({"type": "message_stop"}).to_string()));
                } else {
                    let mut c = self.chunk_oa(json!({}), Some(finish_openai(&d.finish)));
                    c["usage"] = self.usage_oa(&d);
                    c["timings"] = timings(self.start, &d);
                    if let Some(x) = &d.debug { c["king"] = x.clone(); }
                    ev.push(sse(None, &c.to_string()));
                    ev.push(sse(None, "[DONE]"));
                }
            }
            Ev::Err(m) => {
                if self.anthropic {
                    ev.push(sse(Some("error"), &json!({"type": "error", "error": {"type": "api_error", "message": m}}).to_string()));
                } else {
                    ev.push(sse(None, &json!({"error": {"message": m, "type": "server_error"}}).to_string()));
                    ev.push(sse(None, "[DONE]"));
                }
            }
        }
        ev
    }

    /// Resposta nao-stream (depois do `Done`).
    pub fn json(&self, d: &Done) -> Value {
        let (think, text) = (self.think.trim(), self.text.trim());
        if self.anthropic {
            let mut content = vec![];
            if !think.is_empty() { content.push(json!({"type": "thinking", "thinking": think, "signature": ""})); }
            if !text.is_empty() { content.push(json!({"type": "text", "text": text})); }
            for (n, (name, args)) in self.calls.iter().enumerate() {
                content.push(json!({"type": "tool_use", "id": format!("toolu_{}_{n}", self.id), "name": name, "input": args}));
            }
            let sseq = match &d.finish { Finish::StopSeq(s) => json!(s), _ => Value::Null };
            json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": content,
                   "stop_reason": finish_anthropic(&d.finish), "stop_sequence": sseq, "usage": self.usage_an(d), "timings": timings(self.start, d)})
        } else {
            let mut msg = json!({"role": "assistant", "content": if text.is_empty() && !self.calls.is_empty() { Value::Null } else { json!(text) }});
            if !think.is_empty() { msg["reasoning_content"] = json!(think); }
            if !self.calls.is_empty() {
                msg["tool_calls"] = self.calls.iter().enumerate().map(|(n, (name, args))| json!({"id": format!("call_{}_{n}", self.id), "type": "function",
                    "function": {"name": name, "arguments": Value::Object(args.clone()).to_string()}})).collect();
            }
            let mut r = json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                               "choices": [{"index": 0, "message": msg, "finish_reason": finish_openai(&d.finish)}],
                               "usage": self.usage_oa(d), "timings": timings(self.start, d)});
            if let Some(x) = &d.debug { r["king"] = x.clone(); }
            r
        }
    }
}

/// Erro no formato de cada protocolo.
pub fn error_json(anthropic: bool, m: &str) -> Value {
    if anthropic { json!({"type": "error", "error": {"type": "invalid_request_error", "message": m}}) }
    else { json!({"error": {"message": m, "type": "invalid_request_error"}}) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(f: Finish) -> Done { Done { finish: f, ntok: 3, prompt_ms: 1.0, gen_ms: 2.0, step_ms: 0.5, debug: None } }

    #[test]
    fn pyjson_like_python() {
        let v: Value = serde_json::from_str(r#"{"b": [1, 2.5, "x\"é\n"], "a": {"z": null, "y": true}}"#).unwrap();
        assert_eq!(pyjson(&v), r#"{"b": [1, 2.5, "x\"é\n"], "a": {"z": null, "y": true}}"#);
    }

    #[test]
    fn openai_request_renders_template() {
        let p = parse_openai(r#"{"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "oi"}]},
            {"role": "assistant", "content": "ola", "reasoning_content": "r"}, {"role": "user", "content": "e?"}],
            "temperature": 0, "max_tokens": 5, "stop": "X", "stream": true, "reasoning_effort": "low"}"#).unwrap();
        assert_eq!(p.req.prompt, "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n<|im_start|>user\noi<|im_end|>\n\
<|im_start|>assistant\n<think>r</think>ola<|im_end|>\n<|im_start|>user\ne?<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!((p.req.params.temperature, p.req.max_tokens, p.req.stop.clone(), p.stream), (0.0, Some(5), vec!["X".to_string()], true));
        let p = parse_openai(r#"{"messages": [{"role": "user", "content": "oi"}], "chat_template_kwargs": {"enable_thinking": false}}"#).unwrap();
        assert!(p.req.prompt.ends_with("<think></think>") && p.req.prompt.contains("effort is set to off"));
        assert!(parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"#).is_err());
    }

    #[test]
    fn anthropic_request_with_system_in_middle_and_tools() {
        let p = parse_anthropic(r#"{"system": [{"type": "text", "text": "S"}], "max_tokens": 9, "thinking": {"type": "enabled", "budget_tokens": 100},
            "tools": [{"name": "get", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "S2"},
              {"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}, {"type": "tool_use", "id": "a", "name": "get", "input": {"city": "Rio", "n": 2}}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "30"}]}]}]}"#).unwrap();
        assert_eq!(p.req.prompt, "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
{\"type\": \"function\", \"function\": {\"name\": \"get\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n</tools>\n\n\
If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>system\nS2<|im_end|>\n\
<|im_start|>assistant\n<think>t</think><tool_call>\n<function=get>\n<parameter=city>\nRio\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>tool\n30\n<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!(p.req.max_tokens, Some(9));
        let p = parse_anthropic(r#"{"max_tokens": 9, "messages": [{"role": "user", "content": "u"}]}"#).unwrap();
        assert!(p.req.prompt.ends_with("<think></think>"));
    }

    #[test]
    fn tool_call_parse_types_from_schema() {
        let tools = vec![json!({"type": "function", "function": {"name": "get", "parameters": {"properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}}})];
        let (n, a) = parse_tool("\n<function=get>\n<parameter=city>\n123\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n", &tools).unwrap();
        assert_eq!((n.as_str(), a["city"].clone(), a["n"].clone()), ("get", json!("123"), json!(2)));
        let (_, a) = parse_tool("<function=other>\n<parameter=x>\n{\"k\": [1]}\n</parameter>\n</function>", &tools).unwrap();
        assert_eq!(a["x"], json!({"k": [1]}));
        assert!(parse_tool("lixo", &tools).is_none());
    }

    #[test]
    fn sse_and_chunk_framing() {
        assert_eq!(sse(None, "{}"), "data: {}\n\n");
        assert_eq!(sse(Some("message_stop"), "{\"a\":1}"), "event: message_stop\ndata: {\"a\":1}\n\n");
        assert_eq!(chunk("data: x\n\n"), "9\r\ndata: x\n\n\r\n");
        assert_eq!(chunk(""), "0\r\n\r\n");
        assert_eq!(chunk(&"a".repeat(26)), format!("1a\r\n{}\r\n", "a".repeat(26)));
    }

    fn data(ev: &[String]) -> Vec<Value> {
        ev.iter().map(|e| { let d = e.lines().find_map(|l| l.strip_prefix("data: ")).unwrap(); serde_json::from_str(d).unwrap_or(json!(d)) }).collect()
    }

    #[test]
    fn openai_stream_sequence() {
        let mut o = Out::new(false, "x".into(), "king".into(), 1, vec![]);
        let mut all = vec![];
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4 }));
        all.extend(o.on(Ev::Text { think: true, text: "hm".into() }));
        all.extend(o.on(Ev::Text { think: false, text: "oi".into() }));
        all.extend(o.on(Ev::Done(done(Finish::Stop))));
        let d = data(&all);
        assert_eq!(d[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(d[1]["choices"][0]["delta"]["reasoning_content"], "hm");
        assert_eq!(d[2]["choices"][0]["delta"]["content"], "oi");
        assert_eq!(d[3]["choices"][0]["finish_reason"], "stop");
        assert_eq!(d[3]["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        assert_eq!(d[4], json!("[DONE]"));
        let j = o.json(&done(Finish::Stop));
        assert_eq!((j["choices"][0]["message"]["content"].clone(), j["choices"][0]["message"]["reasoning_content"].clone()), (json!("oi"), json!("hm")));
    }

    #[test]
    fn anthropic_stream_sequence() {
        let tools = vec![json!({"type": "function", "function": {"name": "get"}})];
        let mut o = Out::new(true, "m".into(), "king".into(), 1, tools);
        let mut all = vec![];
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4 }));
        all.extend(o.on(Ev::Text { think: true, text: "a".into() }));
        all.extend(o.on(Ev::Text { think: true, text: "b".into() }));
        all.extend(o.on(Ev::Text { think: false, text: "c".into() }));
        all.extend(o.on(Ev::Tool("<function=get>\n<parameter=x>\n1\n</parameter>\n</function>".into())));
        all.extend(o.on(Ev::Done(done(Finish::Tool))));
        let names: Vec<&str> = all.iter().map(|e| e.lines().next().unwrap().strip_prefix("event: ").unwrap()).collect();
        assert_eq!(names, ["message_start", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
                           "content_block_start", "content_block_delta", "content_block_stop",
                           "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]);
        let d = data(&all);
        assert_eq!(d[0]["message"]["usage"]["cache_read_input_tokens"], 4);
        assert_eq!((d[1]["index"].clone(), d[1]["content_block"]["type"].clone()), (json!(0), json!("thinking")));
        assert_eq!((d[5]["index"].clone(), d[6]["delta"]["text"].clone()), (json!(1), json!("c")));
        assert_eq!((d[8]["index"].clone(), d[8]["content_block"]["name"].clone(), d[9]["delta"]["partial_json"].clone()), (json!(2), json!("get"), json!("{\"x\":1}")));
        assert_eq!(d[11]["delta"]["stop_reason"], "tool_use");
        let j = o.json(&done(Finish::Tool));
        assert_eq!(j["content"].as_array().unwrap().iter().map(|c| c["type"].as_str().unwrap()).collect::<Vec<_>>(), ["thinking", "text", "tool_use"]);
    }
}
