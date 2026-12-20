//! Protocolos: pedido OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`) -> `Req` (prompt ja renderizado pelo
//! template do GGUF) e os eventos do motor (`Ev`) -> respostas JSON / SSE de cada um.
use crate::sample::Params;
use king_tok::{Effort, Message, Prompt, Role, ToolCall};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// O modelo servido e o Muse Glimmer (nao o Qwen4): o prompt sai de `king_tok::muse`, as chamadas de ferramenta vem em
/// `<atem:...>`. O `main` liga uma vez, na partida; cada pedido e cada `Out` leem aqui o seu valor.
pub static MUSE: AtomicBool = AtomicBool::new(false);

/// O que o motor precisa para gerar.
#[derive(Debug, Default)]
pub struct Req {
    /// O texto e o que nele veio das mensagens (tokenizado sem tokens especiais).
    pub prompt: Prompt,
    pub params: Params,
    /// None = ate encher o contexto.
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    /// `"king_debug": true`: a resposta traz o prompt renderizado e os ids.
    pub debug: bool,
    /// `return_progress` (com stream): um `Ev::Progress` por bloco do prefill.
    pub progress: bool,
    /// `thinking_budget_tokens`: o raciocinio fecha (`</think>`) depois de tantos tokens.
    pub think_budget: Option<usize>,
    /// Imagens (o arquivo, PNG/JPEG/...), na ordem em que aparecem no prompt: uma por `<|image_pad|>` estrutural.
    pub images: Vec<Vec<u8>>,
}

/// Pedido ja interpretado: o `Req` e o que a resposta precisa saber.
pub struct Parsed {
    pub req: Req,
    pub stream: bool,
    /// Ferramentas no formato OpenAI (`{"type": "function", "function": {...}}`), para tipar os argumentos.
    pub tools: Vec<Value>,
    /// `timings_per_token`: todo pedaco do stream leva `timings`.
    pub per_token: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Finish { Stop, Length, StopSeq(String), Tool }

#[derive(Debug)]
pub enum Ev {
    /// Um bloco do prefill pronto: `processed` de `total` tokens do prompt (contando os `cache` do cache), em `ms`.
    Progress { total: usize, cache: usize, processed: usize, ms: f64 },
    /// Prompt processado: tokens do prompt, quantos vieram do cache e o tempo do prefill.
    Start { prompt: usize, cached: usize, prompt_ms: f64 },
    /// Texto novo, de raciocinio (`think`) ou de resposta; `n` tokens gerados ate aqui em `ms`.
    Text { think: bool, text: String, n: usize, ms: f64 },
    /// Texto cru entre `<tool_call>` e `</tool_call>` (Muse: o bloco `<atem:function_calls>`, que pode ter varias chamadas).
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

pub use king_tok::muse::pyjson;

/// Texto e imagens de um `content`: `at` sao as posicoes (bytes de `text`) das imagens `data`.
#[derive(Default)]
struct Content { text: String, at: Vec<usize>, data: Vec<Vec<u8>> }

impl Content {
    /// Uma parte: texto, `image_url` (OpenAI: string ou `{url}`) ou `image` (Anthropic: `source` base64 ou url).
    fn part(&mut self, p: &Value) -> Result<(), String> {
        match p.get("type").and_then(Value::as_str) {
            Some("text") => self.text.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("image_url") => {
                let u = p.get("image_url").map(|v| v.get("url").unwrap_or(v)).and_then(Value::as_str).ok_or("`image_url` sem `url`")?;
                self.image(data_url(u)?);
            }
            Some("image") => {
                let src = p.get("source").ok_or("imagem sem `source`")?;
                let get = |k: &str| src.get(k).and_then(Value::as_str).ok_or(bad(format!("imagem: `source.{k}` ausente")));
                match src.get("type").and_then(Value::as_str) {
                    Some("base64") => self.image(base64(get("data")?)?),
                    Some("url") => self.image(data_url(get("url")?)?),
                    t => return Err(bad(format!("imagem: `source.type` {t:?} nao suportado (base64 ou url)"))),
                }
            }
            // audio (a UI manda o WAV gravado): entra o que foi dito, transcrito na CPU (`--stt`)
            Some("input_audio") => {
                let a = p.get("input_audio").ok_or("parte `input_audio` sem `input_audio`")?;
                if let Some(f) = a.get("format").and_then(Value::as_str).filter(|f| *f != "wav") { return Err(bad(format!("audio `{f}` nao suportado (so wav)"))); }
                let t = crate::voice::transcribe(&base64(a.get("data").and_then(Value::as_str).ok_or("`input_audio` sem `data`")?)?)?;
                if !self.text.is_empty() && !self.text.ends_with(char::is_whitespace) { self.text.push('\n'); }
                self.text.push_str(&t);
            }
            Some(t) => return Err(bad(format!("parte de conteudo `{t}` nao suportada (so texto, imagem e audio)"))),
            None => if let Some(t) = p.as_str() { self.text.push_str(t) } else { return Err(bad("parte de conteudo sem `type`")) },
        }
        Ok(())
    }

    fn image(&mut self, d: Vec<u8>) {
        self.at.push(self.text.len());
        self.data.push(d);
    }

    /// A mensagem; as imagens vao para `imgs` (chamar na ordem das mensagens).
    fn msg(self, role: Role, imgs: &mut Vec<Vec<u8>>) -> Message {
        imgs.extend(self.data);
        let mut m = Message::new(role, self.text);
        m.images = self.at;
        m
    }
}

/// `content`: string, lista de partes (texto, imagem) ou null.
fn content_of(c: Option<&Value>) -> Result<Content, String> {
    let mut o = Content::default();
    match c {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => o.text = s.clone(),
        Some(Value::Array(a)) => for p in a { o.part(p)? },
        Some(v) => o.text = v.to_string(),
    }
    Ok(o)
}

/// So o texto de um `content`; imagem -> erro.
fn text_of(c: Option<&Value>) -> Result<String, String> {
    let o = content_of(c)?;
    if !o.at.is_empty() { return Err(bad("imagem so em mensagens de system, user e ferramenta")); }
    Ok(o.text)
}

/// `data:<mime>;base64,<dados>` -> bytes. Imagem por endereco remoto nao: o servidor nao busca nada na rede.
fn data_url(u: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = u.strip_prefix("data:") else {
        return Err(bad(format!("imagem por URL ({}...) nao suportada: mande o arquivo como data: URL em base64", u.chars().take(40).collect::<String>())));
    };
    let (head, data) = rest.split_once(',').ok_or("data: URL sem `,`")?;
    if !head.ends_with(";base64") { return Err(bad("data: URL de imagem sem `;base64`")); }
    base64(data)
}

/// Base64 padrao ou de URL, com ou sem `=`; espacos e quebras de linha ignorados.
fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let (mut acc, mut n) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(bad(format!("base64 invalido (byte {c:#04x})"))),
        };
        acc = acc << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((acc >> n) as u8);
            acc &= (1 << n) - 1;
        }
    }
    Ok(out)
}

/// Argumentos de uma chamada (objeto, ou string JSON de objeto) -> pares renderizados como o template. O que nao e objeto
/// (o JetBrains AI Assistant manda array; string que nao e JSON) vira um parametro so, `arguments`, em vez de recusar o
/// pedido: e historico, o modelo so precisa ler.
fn render_args(a: Option<&Value>) -> Vec<(String, String)> {
    let text = |v: Value| match v { Value::String(s) => s, v => pyjson(&v) };
    let v = match a {
        None | Some(Value::Null) => return vec![],
        Some(Value::String(s)) if s.trim().is_empty() => return vec![],
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) => v,
            Err(_) => return vec![("arguments".into(), s.clone())],
        },
        Some(v) => v.clone(),
    };
    match v {
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, text(v))).collect(),
        v => vec![("arguments".into(), text(v))],
    }
}

fn num<T: serde::de::DeserializeOwned>(b: &Value, k: &str) -> Result<Option<T>, String> {
    match b.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone()).map(Some).map_err(|_| bad(format!("`{k}` invalido"))),
    }
}

/// Inteiro (aceita `2.0`); negativo = `None` (o -1 do llama.cpp: sem limite / aleatorio / o contexto todo).
fn count(b: &Value, k: &str) -> Result<Option<usize>, String> {
    Ok(num::<f64>(b, k)?.and_then(|v| (v >= 0.0).then_some(v as usize)))
}

/// Parametros de sampling comuns aos dois protocolos.
fn params(b: &Value) -> Result<Params, String> {
    let mut p = Params::default();
    if let Some(v) = num::<f32>(b, "temperature")? { p.temperature = v; }
    if let Some(v) = num::<f64>(b, "top_k")? { p.top_k = v.max(0.0) as usize; }
    if let Some(v) = num::<f32>(b, "top_p")? { p.top_p = v; }
    if let Some(v) = num::<f32>(b, "min_p")? { p.min_p = v; }
    if let Some(v) = num::<f64>(b, "seed")? { p.seed = (v >= 0.0).then_some(v as u64); }
    if let Some(v) = num::<f32>(b, "repeat_penalty")? { p.repeat_penalty = v; }
    if let Some(v) = num::<f64>(b, "repeat_last_n")? { p.repeat_last_n = if v < 0.0 { usize::MAX } else { v as usize }; }
    Ok(p)
}

fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}

/// Esforco de raciocinio quando o pedido nao diz nenhum (`--reasoning` do king-server; sem ele, `High`).
pub static DEFAULT_EFFORT: std::sync::OnceLock<Effort> = std::sync::OnceLock::new();

pub fn effort_of(s: &str) -> Result<Effort, String> {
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

/// A conversa por voz da UI (`"king_voice": true`): a resposta vai ser falada.
const VOICE_PROMPT: &str = "Esta é uma conversa falada: a sua resposta vai ser lida em voz alta. Escreva só o que \
vai ser dito, sem pensar em voz alta nem comentar estas instruções. Seja o mais breve possível: no máximo duas frases \
curtas, umas 30 palavras, só o essencial. Se houver mais a dizer, termine perguntando em poucas palavras se a pessoa \
quer que você continue. Sem markdown, listas, \
tabelas, blocos de código, links nem emoji. Responda no mesmo idioma em que o usuário escreveu a última mensagem.";

/// Poe o `VOICE_PROMPT` logo antes da ultima mensagem do usuario: o que vem antes dela no prompt nao muda (o cache do
/// prefixo vale entre voz e texto) e a instrucao fica perto da resposta.
fn voice_turn(msgs: &mut Vec<Message>) {
    let at = msgs.iter().rposition(|m| m.role == Role::User).unwrap_or(msgs.len());
    msgs.insert(at, Message::new(Role::System, VOICE_PROMPT));
}

/// `/v1/chat/completions`.
pub fn parse_openai(text: &str) -> Result<Parsed, String> {
    parse_openai_as(text, MUSE.load(Ordering::Relaxed))
}

fn parse_openai_as(text: &str, muse: bool) -> Result<Parsed, String> {
    let b = body(text)?;
    let msgs = b.get("messages").and_then(Value::as_array).ok_or("`messages` ausente")?;
    let (mut out, mut imgs) = (vec![], vec![]);
    // id da chamada -> nome da ferramenta (o Muse poe o nome no resultado)
    let mut names = HashMap::new();
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).ok_or("mensagem sem `role`")?;
        out.push(match role {
            "system" | "developer" => content_of(m.get("content"))?.msg(Role::System, &mut imgs),
            "user" => content_of(m.get("content"))?.msg(Role::User, &mut imgs),
            "tool" => {
                let mut t = content_of(m.get("content"))?.msg(Role::Tool, &mut imgs);
                let id = m.get("tool_call_id").and_then(Value::as_str);
                t.name = tool_name(m.get("name"), id, &names);
                t
            }
            "assistant" => {
                let mut a = Message::new(Role::Assistant, text_of(m.get("content"))?);
                a.reasoning = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).map(String::from);
                for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                    let f = c.get("function").unwrap_or(c);
                    if let (Some(id), Some(n)) = (c.get("id").and_then(Value::as_str), f.get("name").and_then(Value::as_str)) { names.insert(id.to_string(), n.to_string()); }
                    a.tool_calls.push(ToolCall { name: f.get("name").and_then(Value::as_str).unwrap_or("").into(), args: render_args(f.get("arguments")) });
                }
                a
            }
            r => return Err(bad(format!("role `{r}` desconhecido"))),
        });
    }
    let voice = b.get("king_voice") == Some(&Value::Bool(true));
    if voice { voice_turn(&mut out); }
    let no_tools = b.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = if no_tools { vec![] } else {
        b.get("tools").and_then(Value::as_array).into_iter().flatten().map(|t| {
            if t.get("function").is_some() { json!({"type": "function", "function": t["function"]}) } else { json!({"type": "function", "function": t}) }
        }).collect()
    };
    let mut effort = match b.get("reasoning_effort").and_then(Value::as_str) { Some(s) => effort_of(s)?, None => *DEFAULT_EFFORT.get().unwrap_or(&Effort::High) };
    if b.pointer("/chat_template_kwargs/enable_thinking") == Some(&Value::Bool(false)) { effort = Effort::Off; }
    if let Some(s) = b.pointer("/chat_template_kwargs/reasoning_effort").and_then(Value::as_str) { effort = effort_of(s)?; }
    // a voz fala a resposta: sem raciocinio, qualquer que seja o esforco da conversa
    if voice { effort = Effort::Off; }
    if muse && !imgs.is_empty() { return Err(bad("este modelo nao aceita imagens")); }
    // o primeiro limite presente vale; -1 (a UI do llama.cpp manda) = sem limite; `n_predict: 0` so processa o prompt
    let lim = ["max_completion_tokens", "max_tokens", "n_predict"].into_iter().find(|k| b.get(*k).is_some_and(|v| !v.is_null()));
    let stream = b.get("stream") == Some(&Value::Bool(true));
    let req = Req {
        prompt: render(muse, &out, &tools, effort),
        params: params(&b)?,
        max_tokens: match lim { Some(k) => count(&b, k)?, None => None },
        stop: strings(b.get("stop")),
        debug: b.get("king_debug") == Some(&Value::Bool(true)),
        progress: stream && b.get("return_progress") == Some(&Value::Bool(true)),
        think_budget: count(&b, "thinking_budget_tokens")?,
        images: imgs,
    };
    Ok(Parsed { req, stream, tools, per_token: b.get("timings_per_token") == Some(&Value::Bool(true)) })
}

/// `/v1/messages`. `system` no topo e mensagens `role: "system"` no meio (o Claude Code manda) viram turnos de system.
pub fn parse_anthropic(text: &str) -> Result<Parsed, String> {
    parse_anthropic_as(text, MUSE.load(Ordering::Relaxed))
}

fn parse_anthropic_as(text: &str, muse: bool) -> Result<Parsed, String> {
    let b = body(text)?;
    let msgs = b.get("messages").and_then(Value::as_array).ok_or("`messages` ausente")?;
    let (mut out, mut imgs) = (vec![], vec![]);
    let mut names = HashMap::new();
    let sys = content_of(b.get("system"))?;
    if !sys.text.is_empty() || !sys.at.is_empty() { out.push(sys.msg(Role::System, &mut imgs)); }
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).ok_or("mensagem sem `role`")?;
        let blocks: Vec<Value> = match m.get("content") {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(a)) => a.clone(),
            _ => vec![],
        };
        match role {
            "system" => out.push(content_of(Some(&Value::Array(blocks)))?.msg(Role::System, &mut imgs)),
            "user" => {
                // resultados de ferramenta primeiro (cada um num turno `tool`), depois o texto do usuario
                let mut user = Content::default();
                for bl in &blocks {
                    match bl.get("type").and_then(Value::as_str) {
                        Some("tool_result") => {
                            let keep = |x: &&Value| matches!(x.get("type").and_then(Value::as_str), Some("text" | "image"));
                            let c = match bl.get("content") { Some(Value::Array(a)) => content_of(Some(&Value::Array(a.iter().filter(keep).cloned().collect())))?, c => content_of(c)? };
                            let mut t = c.msg(Role::Tool, &mut imgs);
                            t.name = tool_name(None, bl.get("tool_use_id").and_then(Value::as_str), &names);
                            out.push(t);
                        }
                        Some("text" | "image") => user.part(bl)?,
                        Some(t) => return Err(bad(format!("bloco `{t}` nao suportado (so texto, imagem e ferramentas)"))),
                        None => return Err(bad("bloco sem `type`")),
                    }
                }
                if !user.text.is_empty() || !user.at.is_empty() || !blocks.iter().any(|x| x.get("type").and_then(Value::as_str) == Some("tool_result")) { out.push(user.msg(Role::User, &mut imgs)); }
            }
            "assistant" => {
                let mut a = Message::new(Role::Assistant, "");
                for bl in &blocks {
                    match bl.get("type").and_then(Value::as_str) {
                        Some("text") => a.content.push_str(bl.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some("thinking") => a.reasoning.get_or_insert_default().push_str(bl.get("thinking").and_then(Value::as_str).unwrap_or("")),
                        Some("redacted_thinking") => {}
                        Some("tool_use") => {
                            if let (Some(id), Some(n)) = (bl.get("id").and_then(Value::as_str), bl.get("name").and_then(Value::as_str)) { names.insert(id.to_string(), n.to_string()); }
                            a.tool_calls.push(ToolCall { name: bl.get("name").and_then(Value::as_str).unwrap_or("").into(), args: render_args(bl.get("input")) });
                        }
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
    if muse && !imgs.is_empty() { return Err(bad("este modelo nao aceita imagens")); }
    let stream = b.get("stream") == Some(&Value::Bool(true));
    let req = Req {
        prompt: render(muse, &out, &tools, effort),
        params: params(&b)?,
        max_tokens: num::<usize>(&b, "max_tokens")?,
        stop: strings(b.get("stop_sequences")),
        debug: b.get("king_debug") == Some(&Value::Bool(true)),
        // no stream o prefill longo manda `message_start` e `ping`s (o cliente nao fica mudo), e o cliente que sai o interrompe
        progress: stream,
        // `thinking.budget_tokens` (so com o raciocinio ligado): o mesmo papel do `thinking_budget_tokens` do OpenAI
        think_budget: (effort != Effort::Off).then(|| b.pointer("/thinking/budget_tokens").and_then(Value::as_u64)).flatten().map(|n| n as usize),
        images: imgs,
        ..Req::default()
    };
    Ok(Parsed { req, stream, tools, per_token: false })
}

/// O prompt do modelo servido: `tools` no formato OpenAI (`{"type": "function", "function": ...}`).
fn render(muse: bool, msgs: &[Message], tools: &[Value], effort: Effort) -> Prompt {
    if muse {
        king_tok::muse::format_chat(msgs, tools, effort, true)
    } else {
        let tj: Vec<String> = tools.iter().map(pyjson).collect();
        king_tok::format_chat(msgs, &tj, effort, true)
    }
}

/// Nome da ferramenta de um resultado: o `name` da mensagem, senao o da chamada de mesmo id, senao o proprio id.
fn tool_name(name: Option<&Value>, id: Option<&str>, names: &HashMap<String, String>) -> Option<String> {
    name.and_then(Value::as_str).filter(|n| !n.is_empty()).map(String::from)
        .or_else(|| id.and_then(|i| names.get(i).cloned()))
        .or_else(|| id.filter(|i| !i.is_empty()).map(String::from))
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

/// `timings` do llama-server: `start` = (tokens do prompt, do cache), `n` tokens gerados em `gen_ms`.
fn timings(start: (usize, usize), prompt_ms: f64, n: usize, gen_ms: f64) -> Value {
    let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 / ms * 1e3 } else { 0.0 };
    let pn = start.0 - start.1;
    json!({"cache_n": start.1, "prompt_n": pn, "prompt_ms": prompt_ms, "prompt_per_second": rate(pn, prompt_ms),
           "predicted_n": n, "predicted_ms": gen_ms, "predicted_per_second": rate(n, gen_ms)})
}

fn timings_done(start: (usize, usize), d: &Done) -> Value {
    let mut t = timings(start, d.prompt_ms, d.ntok, d.gen_ms);
    t["decode_step_ms_median"] = json!(d.step_ms);
    t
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
    /// Muse: `Ev::Tool` traz `<atem:function_calls>` (com uma ou mais chamadas).
    pub muse: bool,
    /// `timings` em todo pedaco de texto (OpenAI stream).
    pub per_token: bool,
    start: (usize, usize),
    prompt_ms: f64,
    think: String,
    text: String,
    calls: Vec<(String, Map<String, Value>)>,
    /// Anthropic stream: bloco aberto (0 = nenhum, 1 = thinking, 2 = text) e o indice do proximo.
    open: u8,
    idx: usize,
    /// Anthropic stream: `message_start` ja saiu (no primeiro bloco do prefill ou no `Start`).
    started: bool,
}

impl Out {
    pub fn new(anthropic: bool, id: String, model: String, created: u64, tools: Vec<Value>) -> Self {
        Self { anthropic, id, model, created, tools, muse: MUSE.load(Ordering::Relaxed), per_token: false, start: (0, 0), prompt_ms: 0.0, think: String::new(), text: String::new(), calls: vec![], open: 0, idx: 0, started: false }
    }

    /// Anthropic: o `message_start` (uma vez), com o uso do prompt ja conhecido.
    fn message_start(&mut self, prompt: usize, cached: usize, ev: &mut Vec<String>) {
        if self.started { return; }
        self.started = true;
        let msg = json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null,
                         "stop_sequence": null, "usage": {"input_tokens": prompt - cached, "output_tokens": 0, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}});
        ev.push(sse(Some("message_start"), &json!({"type": "message_start", "message": msg}).to_string()));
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

    /// As chamadas de um `Ev::Tool`; se nao deu para ler, o texto cru, que vai como resposta.
    fn read_calls(&self, raw: &str) -> Result<Vec<(String, Map<String, Value>)>, String> {
        if self.muse {
            let c = crate::muse_chat::parse_atem(raw, &self.tools);
            if c.is_empty() { Err(raw.to_string()) } else { Ok(c) }
        } else {
            tool_or_text(raw, &self.tools).map(|c| vec![c])
        }
    }

    /// Eventos SSE para um evento do motor (no modo nao-stream so acumula; a saida pode ser ignorada).
    pub fn on(&mut self, e: Ev) -> Vec<String> {
        let mut ev = vec![];
        match e {
            Ev::Progress { total, cache, processed, ms } => {
                if self.anthropic {
                    // o protocolo nao tem progresso: o primeiro bloco abre a mensagem, os outros mantem a conexao viva
                    if self.started { ev.push(sse(Some("ping"), r#"{"type": "ping"}"#)); } else { self.message_start(total, cache, &mut ev); }
                } else {
                    let mut c = self.chunk_oa(json!({"role": "assistant", "content": null}), None);
                    c["prompt_progress"] = json!({"total": total, "cache": cache, "processed": processed, "time_ms": ms});
                    ev.push(sse(None, &c.to_string()));
                }
            }
            Ev::Start { prompt, cached, prompt_ms } => {
                (self.start, self.prompt_ms) = ((prompt, cached), prompt_ms);
                if self.anthropic {
                    self.message_start(prompt, cached, &mut ev);
                } else {
                    ev.push(sse(None, &self.chunk_oa(json!({"role": "assistant", "content": ""}), None).to_string()));
                }
            }
            Ev::Text { think, text, n, ms } => {
                if text.is_empty() { return ev; }
                if think { self.think.push_str(&text) } else { self.text.push_str(&text) }
                if self.anthropic {
                    self.block(if think { 1 } else { 2 }, &mut ev);
                    let d = if think { json!({"type": "thinking_delta", "thinking": text}) } else { json!({"type": "text_delta", "text": text}) };
                    ev.push(sse(Some("content_block_delta"), &json!({"type": "content_block_delta", "index": self.idx - 1, "delta": d}).to_string()));
                } else {
                    let d = if think { json!({"reasoning_content": text}) } else { json!({"content": text}) };
                    let mut c = self.chunk_oa(d, None);
                    if self.per_token && n > 0 { c["timings"] = timings(self.start, self.prompt_ms, n, ms); }
                    ev.push(sse(None, &c.to_string()));
                }
            }
            Ev::Tool(raw) => match self.read_calls(&raw) {
                Err(t) => return self.on(Ev::Text { think: false, text: t, n: 0, ms: 0.0 }),
                Ok(calls) => for (name, args) in calls {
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
                },
            },
            Ev::Done(d) => {
                if self.anthropic {
                    self.block(0, &mut ev);
                    let sseq = match &d.finish { Finish::StopSeq(s) => json!(s), _ => Value::Null };
                    ev.push(sse(Some("message_delta"), &json!({"type": "message_delta", "delta": {"stop_reason": finish_anthropic(&d.finish), "stop_sequence": sseq},
                        "usage": self.usage_an(&d), "timings": timings_done(self.start, &d)}).to_string()));
                    ev.push(sse(Some("message_stop"), &json!({"type": "message_stop"}).to_string()));
                } else {
                    let mut c = self.chunk_oa(json!({}), Some(finish_openai(&d.finish)));
                    c["usage"] = self.usage_oa(&d);
                    c["timings"] = timings_done(self.start, &d);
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
                   "stop_reason": finish_anthropic(&d.finish), "stop_sequence": sseq, "usage": self.usage_an(d), "timings": timings_done(self.start, d)})
        } else {
            let mut msg = json!({"role": "assistant", "content": if text.is_empty() && !self.calls.is_empty() { Value::Null } else { json!(text) }});
            if !think.is_empty() { msg["reasoning_content"] = json!(think); }
            if !self.calls.is_empty() {
                msg["tool_calls"] = self.calls.iter().enumerate().map(|(n, (name, args))| json!({"id": format!("call_{}_{n}", self.id), "type": "function",
                    "function": {"name": name, "arguments": Value::Object(args.clone()).to_string()}})).collect();
            }
            let mut r = json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                               "choices": [{"index": 0, "message": msg, "finish_reason": finish_openai(&d.finish)}],
                               "usage": self.usage_oa(d), "timings": timings_done(self.start, d)});
            if let Some(x) = &d.debug { r["king"] = x.clone(); }
            r
        }
    }
}

/// O modelo servido, para `/props` e `/v1/models`.
pub struct Info {
    pub alias: String,
    pub path: String,
    pub n_ctx: usize,
    pub n_ctx_train: u64,
    pub n_vocab: usize,
    /// `tokenizer.chat_template` do GGUF (a UI le dele se o modelo raciocina).
    pub template: String,
    pub bos: String,
    pub eos: String,
    /// `--ui-mcp-proxy`: `/cors-proxy` ligado (a UI so deixa adicionar servidores MCP com ele)
    pub mcp_proxy: bool,
    /// `--mmproj`: aceita imagens.
    pub vision: bool,
    /// `--stt`: aceita audio (transcrito); `--tts`: fala (`/v1/audio/speech`).
    pub audio: bool,
    /// As vozes do `--tts`, a padrao primeiro; vazio = sem fala.
    pub voices: Vec<String>,
    /// Os estilos de entonacao da fala (os do Libra).
    pub styles: Vec<String>,
}

/// `GET /props` no formato do llama-server (`get_res_props`), um slot, so texto. Os parametros sao os padroes do King; os
/// samplers que ele nao tem aparecem desligados.
pub fn props(i: &Info) -> Value {
    let p = Params::default();
    let params = json!({
        "seed": -1, "temperature": p.temperature, "dynatemp_range": 0.0, "dynatemp_exponent": 1.0, "top_k": p.top_k, "top_p": p.top_p,
        "min_p": p.min_p, "top_n_sigma": -1.0, "xtc_probability": 0.0, "xtc_threshold": 0.1, "typical_p": 1.0, "repeat_last_n": p.repeat_last_n,
        "repeat_penalty": p.repeat_penalty, "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "dry_base": 1.75,
        "dry_allowed_length": 2, "dry_penalty_last_n": -1, "mirostat": 0, "mirostat_tau": 5.0, "mirostat_eta": 0.1, "max_tokens": -1,
        "n_predict": -1, "n_keep": 0, "n_discard": 0, "ignore_eos": false, "stream": true, "n_probs": 0, "min_keep": 0,
        "reasoning_format": "auto", "reasoning_in_content": false, "samplers": ["penalties", "temperature", "top_k", "min_p", "top_p"],
        "timings_per_token": false, "post_sampling_probs": false, "backend_sampling": false, "lora": [],
    });
    json!({
        "default_generation_settings": {"params": params, "n_ctx": i.n_ctx},
        "total_slots": 1,
        "model_alias": i.alias,
        "model_path": i.path,
        "modalities": {"vision": i.vision, "video": false, "audio": i.audio},
        // so do King: o modo conversa da UI fala com `/v1/audio/speech` quando ha `--tts`
        "king_voice": {"transcription": i.audio, "speech": !i.voices.is_empty(), "voices": i.voices, "styles": i.styles},
        "endpoint_slots": false,
        "endpoint_props": false,
        "endpoint_metrics": false,
        "ui": true,
        "ui_settings": {},
        "chat_template": i.template,
        // o que o llama-server diz deste template; a UI monta o menu de raciocinio com `reasoning_effort_levels` e manda
        // `reasoning_effort` (sem eles, so `thinking_budget_tokens`). O King aceita os rejeitados como sinonimos (`effort_of`).
        "chat_template_caps": {
            "supports_object_arguments": true, "supports_parallel_tool_calls": true, "supports_preserve_reasoning": true,
            "supports_reasoning_effort": true, "supports_string_content": true, "supports_system_role": true,
            "supports_tool_calls": true, "supports_tools": true, "supports_typed_content": true,
            "reasoning_effort_levels": ["low", "high", "xhigh"], "reasoning_effort_rejected": ["minimal", "medium", "max"],
        },
        "bos_token": i.bos,
        "eos_token": i.eos,
        "build_info": concat!("king-server ", env!("CARGO_PKG_VERSION")),
        "is_sleeping": false,
        "cors_proxy_enabled": i.mcp_proxy,
        "ui_agent": false,
    })
}

/// `GET /v1/models`: o modelo, com a arquitetura (so texto) e o `meta` que a UI mostra.
pub fn models(i: &Info, created: u64) -> Value {
    json!({"object": "list", "data": [{
        "id": i.alias, "object": "model", "created": created, "owned_by": "king", "aliases": [], "tags": [],
        "architecture": {"input_modalities": (["text"].into_iter().chain(i.vision.then_some("image")).chain(i.audio.then_some("audio")).collect::<Vec<_>>()),
                         "output_modalities": ["text"]},
        "meta": {"n_ctx": i.n_ctx, "n_ctx_train": i.n_ctx_train, "n_vocab": i.n_vocab},
    }]})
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
        assert_eq!(p.req.prompt.text, "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n<|im_start|>user\noi<|im_end|>\n\
<|im_start|>assistant\n<think>r</think>ola<|im_end|>\n<|im_start|>user\ne?<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!((p.req.params.temperature, p.req.max_tokens, p.req.stop.clone(), p.stream), (0.0, Some(5), vec!["X".to_string()], true));
        let p = parse_openai(r#"{"messages": [{"role": "user", "content": "oi"}], "chat_template_kwargs": {"enable_thinking": false}}"#).unwrap();
        assert!(p.req.prompt.text.ends_with("<think></think>") && p.req.prompt.text.contains("effort is set to off"));
        assert!(parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"#).is_err());
    }

    #[test]
    fn voice_prompt_goes_before_the_last_user_message() {
        let m = r#""messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]"#;
        let plain = parse_openai(&format!(r#"{{{m}, "reasoning_effort": "off"}}"#)).unwrap().req.prompt.text;
        let voice = parse_openai(&format!(r#"{{{m}, "king_voice": true}}"#)).unwrap().req.prompt.text;
        let cut = plain.find("<|im_start|>user\nc").unwrap();
        assert_eq!(voice[..cut], plain[..cut]);
        assert!(voice[cut..].starts_with(&format!("<|im_start|>system\n{VOICE_PROMPT}<|im_end|>\n<|im_start|>user\nc<|im_end|>")));
        assert_eq!(parse_openai(&format!(r#"{{{m}, "king_voice": false, "reasoning_effort": "off"}}"#)).unwrap().req.prompt.text, plain);
        let high = parse_openai(&format!(r#"{{{m}, "king_voice": true, "reasoning_effort": "high"}}"#)).unwrap().req.prompt.text;
        assert_eq!(high, voice, "na voz o raciocinio fica desligado");
        assert!(voice.ends_with("<think></think>"));
    }

    #[test]
    fn anthropic_request_with_system_in_middle_and_tools() {
        let p = parse_anthropic(r#"{"system": [{"type": "text", "text": "S"}], "max_tokens": 9, "thinking": {"type": "enabled", "budget_tokens": 100},
            "tools": [{"name": "get", "description": "d", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "S2"},
              {"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}, {"type": "tool_use", "id": "a", "name": "get", "input": {"city": "Rio", "n": 2}}]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "30"}]}]}]}"#).unwrap();
        assert_eq!(p.req.prompt.text, "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
{\"type\": \"function\", \"function\": {\"name\": \"get\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n</tools>\n\n\
If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>system\nS2<|im_end|>\n\
<|im_start|>assistant\n<think>t</think><tool_call>\n<function=get>\n<parameter=city>\nRio\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>tool\n30\n<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!((p.req.max_tokens, p.req.think_budget), (Some(9), Some(100)));
        let p = parse_anthropic(r#"{"max_tokens": 9, "messages": [{"role": "user", "content": "u"}]}"#).unwrap();
        assert!(p.req.prompt.text.ends_with("<think></think>") && p.req.think_budget.is_none());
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
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4, prompt_ms: 3.0 }));
        all.extend(o.on(Ev::Text { think: true, text: "hm".into(), n: 1, ms: 5.0 }));
        all.extend(o.on(Ev::Text { think: false, text: "oi".into(), n: 2, ms: 10.0 }));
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
    fn ui_request_is_accepted() {
        // o corpo que a UI do llama.cpp manda (chat.service.ts: sendMessage), com os samplers que o King ignora
        let p = parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "oi"}]}], "stream": true,
            "return_progress": true, "sse_ping_interval": 1, "reasoning_format": "auto", "chat_template_kwargs": {"enable_thinking": true},
            "thinking_budget_tokens": 512, "reasoning_control": true, "temperature": 0.8, "max_tokens": -1, "dynatemp_range": 0,
            "dynatemp_exponent": 1, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "xtc_probability": 0, "xtc_threshold": 0.1, "typ_p": 1,
            "repeat_last_n": -1, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0, "dry_multiplier": 0, "dry_base": 1.75,
            "dry_allowed_length": 2, "dry_penalty_last_n": -1, "samplers": ["top_k", "top_p"], "backend_sampling": false,
            "timings_per_token": true, "model": "king"}"#).unwrap();
        assert_eq!((p.stream, p.per_token, p.req.progress, p.req.max_tokens, p.req.think_budget), (true, true, true, None, Some(512)));
        assert_eq!((p.req.params.top_k, p.req.params.repeat_last_n), (40, usize::MAX));
        // a UI nova (b12994) manda so o que mudou dos padroes, e o esforco do menu em `reasoning_effort` (capturado no Edge)
        for e in ["low", "high", "xhigh"] {
            let p = parse_openai(&format!(r#"{{"messages":[{{"content":"oi","role":"user"}}],"return_progress":true,"sse_ping_interval":1,
                "stream":true,"reasoning_format":"auto","chat_template_kwargs":{{"enable_thinking":true}},"reasoning_effort":"{e}",
                "reasoning_control":true,"backend_sampling":false,"timings_per_token":true}}"#)).unwrap();
            assert!(p.req.prompt.text.starts_with(&format!("<|im_start|>system
Reasoning effort is set to {e}.<|im_end|>")), "{}", p.req.prompt.text);
            assert_eq!((p.req.max_tokens, p.req.think_budget), (None, None));
        }
        // pre-encode: so o prompt; sem stream nao ha progresso
        let p = parse_openai(r#"{"messages": [{"role": "user", "content": "oi"}], "n_predict": 0, "stream": false, "return_progress": true}"#).unwrap();
        assert_eq!((p.req.max_tokens, p.req.progress), (Some(0), false));
        let p = parse_openai(r#"{"messages": [{"role": "user", "content": "oi"}], "max_tokens": 7, "n_predict": 0, "seed": -1}"#).unwrap();
        assert_eq!((p.req.max_tokens, p.req.params.seed), (Some(7), None));
    }

    #[test]
    fn openai_progress_and_per_token_timings() {
        let mut o = Out::new(false, "x".into(), "king".into(), 1, vec![]);
        o.per_token = true;
        let mut all = o.on(Ev::Progress { total: 10, cache: 4, processed: 10, ms: 2.5 });
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4, prompt_ms: 3.0 }));
        all.extend(o.on(Ev::Text { think: false, text: "oi".into(), n: 2, ms: 10.0 }));
        let d = data(&all);
        assert_eq!(d[0]["prompt_progress"], json!({"total": 10, "cache": 4, "processed": 10, "time_ms": 2.5}));
        assert_eq!(d[0]["choices"][0]["delta"]["content"], Value::Null);
        let t = &d[2]["timings"];
        assert_eq!((t["prompt_n"].clone(), t["cache_n"].clone(), t["predicted_n"].clone(), t["predicted_per_second"].clone()), (json!(6), json!(4), json!(2), json!(200.0)));
    }

    /// Anthropic stream com prefill em blocos: `message_start` no primeiro bloco, `ping` nos outros, e o `Start` nao repete.
    #[test]
    fn anthropic_prefill_progress() {
        assert!(parse_anthropic(r#"{"max_tokens": 5, "stream": true, "messages": [{"role": "user", "content": "u"}]}"#).unwrap().req.progress);
        assert!(!parse_anthropic(r#"{"max_tokens": 5, "messages": [{"role": "user", "content": "u"}]}"#).unwrap().req.progress);
        let mut o = Out::new(true, "m".into(), "king".into(), 1, vec![]);
        let mut all = o.on(Ev::Progress { total: 10, cache: 4, processed: 7, ms: 1.0 });
        all.extend(o.on(Ev::Progress { total: 10, cache: 4, processed: 10, ms: 2.0 }));
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4, prompt_ms: 3.0 }));
        all.extend(o.on(Ev::Text { think: false, text: "c".into(), n: 1, ms: 1.0 }));
        let names: Vec<&str> = all.iter().map(|e| e.lines().next().unwrap().strip_prefix("event: ").unwrap()).collect();
        assert_eq!(names, ["message_start", "ping", "content_block_start", "content_block_delta"]);
        let d = data(&all);
        assert_eq!((d[0]["message"]["usage"]["input_tokens"].clone(), d[0]["message"]["usage"]["cache_read_input_tokens"].clone()), (json!(6), json!(4)));
        assert_eq!(d[1], json!({"type": "ping"}));
    }

    /// Argumentos que nao sao objeto (array do JetBrains, string que nao e JSON) viram o parametro `arguments`.
    #[test]
    fn tool_call_arguments_not_object() {
        let call = |args: &str| format!(r#"{{"messages": [{{"role": "user", "content": "u"}}, {{"role": "assistant", "content": null,
            "tool_calls": [{{"id": "a", "type": "function", "function": {{"name": "get", "arguments": {args}}}}}]}}]}}"#);
        let p = parse_openai(&call(r#""[\"Moscow\", \"C\"]""#)).unwrap();
        assert!(p.req.prompt.text.contains("<function=get>\n<parameter=arguments>\n[\"Moscow\", \"C\"]\n</parameter>"), "{}", p.req.prompt.text);
        let p = parse_openai(&call(r#""Moscow""#)).unwrap();
        assert!(p.req.prompt.text.contains("<parameter=arguments>\nMoscow\n</parameter>"), "{}", p.req.prompt.text);
        let p = parse_openai(&call(r#""{\"city\": \"Rio\"}""#)).unwrap();
        assert!(p.req.prompt.text.contains("<parameter=city>\nRio\n</parameter>"), "{}", p.req.prompt.text);
    }

    #[test]
    fn base64_variants() {
        assert_eq!(base64("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64("aGVsbG8gd29ybGQ").unwrap(), b"hello world");
        assert_eq!(base64("aGVs
bG8=").unwrap(), b"hello");
        assert_eq!(base64("-_-_").unwrap(), [0xfb, 0xff, 0xbf]);
        assert_eq!(base64("+/+/").unwrap(), [0xfb, 0xff, 0xbf]);
        assert!(base64("a$b").is_err());
        assert_eq!(data_url("data:image/png;base64,AAEC").unwrap(), [0, 1, 2]);
        assert!(data_url("https://x/y.png").unwrap_err().contains("data: URL"));
        assert!(data_url("data:image/png,abc").is_err());
    }

    /// Imagens nos dois protocolos: o marcador do template na posicao da parte e os bytes na ordem do prompt.
    #[test]
    fn images_in_requests() {
        let im = king_tok::IMAGE;
        let o = parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}, {"type": "text", "text": "b"},
            {"type": "image_url", "image_url": "data:image/jpeg;base64,Ag=="}]}]}"#).unwrap();
        assert!(o.req.prompt.text.contains(&format!("user
a{im}b{im}<|im_end|>")));
        assert_eq!(o.req.images, [vec![1u8], vec![2]]);
        assert!(parse_openai(r#"{"messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": "data:image/png;base64,AQ=="}]}]}"#).is_err());
        assert!(parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x"}}]}]}"#).is_err());
        // Anthropic: o resultado de ferramenta (com a sua imagem) vem antes do texto do usuario
        let a = parse_anthropic(r#"{"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "Aw=="}},
            {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "r"}, {"type": "image", "source": {"type": "base64", "data": "BA=="}}]},
            {"type": "text", "text": "que e?"}]}]}"#).unwrap();
        assert!(a.req.prompt.text.contains(&format!("tool
r{im}
<|im_end|>
<|im_start|>user
{im}que e?<|im_end|>")));
        assert_eq!(a.req.images, [vec![4u8], vec![3]]);
    }

    #[test]
    fn props_and_models_like_llama_server() {
        let i = Info { alias: "king".into(), path: "m.gguf".into(), n_ctx: 4096, n_ctx_train: 262144, n_vocab: 7, template: "{% if x %}<think>{% endif %}".into(),
                       bos: "".into(), eos: "<|im_end|>".into(), mcp_proxy: false, vision: false, audio: false, voices: vec![], styles: vec![] };
        let p = props(&i);
        assert_eq!((p["default_generation_settings"]["n_ctx"].clone(), p["total_slots"].clone(), p["model_path"].clone()), (json!(4096), json!(1), json!("m.gguf")));
        assert_eq!(p["modalities"], json!({"vision": false, "video": false, "audio": false}));
        assert_eq!(p["default_generation_settings"]["params"]["top_k"], 40);
        assert!(p["chat_template"].as_str().unwrap().contains("<think>") && p.get("role").is_none());
        assert_eq!(p["chat_template_caps"]["reasoning_effort_levels"], json!(["low", "high", "xhigh"]));
        assert_eq!(p["chat_template_caps"]["supports_reasoning_effort"], json!(true));
        // cada nivel anunciado (e cada rejeitado) e aceito por `reasoning_effort`
        for l in p["chat_template_caps"]["reasoning_effort_levels"].as_array().unwrap().iter().chain(p["chat_template_caps"]["reasoning_effort_rejected"].as_array().unwrap()) {
            assert!(effort_of(l.as_str().unwrap()).is_ok(), "{l}");
        }
        let m = models(&i, 5);
        assert_eq!((m["data"][0]["id"].clone(), m["data"][0]["meta"]["n_ctx_train"].clone()), (json!("king"), json!(262144)));
        assert_eq!(m["data"][0]["architecture"]["input_modalities"], json!(["text"]));
        assert_eq!(p["king_voice"], json!({"transcription": false, "speech": false, "voices": [], "styles": []}));
        // com --stt o modelo "ouve" (a UI grava mensagens de voz e dita); com --tts a UI ganha o modo conversa
        let i = Info { vision: true, audio: true, voices: vec!["nina".into(), "omar".into()], styles: vec!["calm".into()], ..i };
        assert_eq!(props(&i)["modalities"], json!({"vision": true, "video": false, "audio": true}));
        assert_eq!(props(&i)["king_voice"], json!({"transcription": true, "speech": true, "voices": ["nina", "omar"], "styles": ["calm"]}));
        assert_eq!(models(&i, 5)["data"][0]["architecture"]["input_modalities"], json!(["text", "image", "audio"]));
        // sem --stt, audio no chat e erro claro (nao some calado)
        let e = parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}]}]}"#).err().unwrap();
        assert!(e.contains("--stt") || e.contains("voz"), "{e}");
        assert!(parse_openai(r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "mp3"}}]}]}"#).err().unwrap().contains("so wav"));
    }

    #[test]
    fn anthropic_stream_sequence() {
        let tools = vec![json!({"type": "function", "function": {"name": "get"}})];
        let mut o = Out::new(true, "m".into(), "king".into(), 1, tools);
        let mut all = vec![];
        all.extend(o.on(Ev::Start { prompt: 10, cached: 4, prompt_ms: 3.0 }));
        all.extend(o.on(Ev::Text { think: true, text: "a".into(), n: 1, ms: 1.0 }));
        all.extend(o.on(Ev::Text { think: true, text: "b".into(), n: 1, ms: 1.0 }));
        all.extend(o.on(Ev::Text { think: false, text: "c".into(), n: 1, ms: 1.0 }));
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

    const MUSE_TOOLS: &str = r#""tools": [{"type": "function", "function": {"name": "get", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}}}]"#;

    /// O pedido OpenAI com historico de ferramentas vira o prompt do Muse; o nome do resultado vem do `tool_call_id`.
    #[test]
    fn muse_openai_request() {
        let p = parse_openai_as(&format!(r#"{{"messages": [{{"role": "system", "content": "S"}}, {{"role": "user", "content": "tempo?"}},
            {{"role": "assistant", "content": null, "reasoning_content": "r", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "get", "arguments": "{{\"city\": \"Rio\", \"n\": 2}}"}}}}]}},
            {{"role": "tool", "tool_call_id": "c1", "content": "30"}}, {{"role": "tool", "tool_call_id": "zz", "content": "x"}}], {MUSE_TOOLS}, "reasoning_effort": "high"}}"#), true).unwrap();
        let t = &p.req.prompt.text;
        assert!(t.starts_with("<|start|>system<|message|>You are an open source large language model") && t.contains("\n\nS\n\nIn this environment you have access"), "{t}");
        assert!(t.contains("Reasoning strength: 256."));
        assert!(t.contains(r#"{"name": "get", "description": "d", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}}, "additionalProperties": false}}"#));
        assert!(t.ends_with("<|eot|><|start|>user<|message|>tempo?<|eot|><|start|>assistant to=self<|message|>r<|eom|><|start|>assistant to=get<|message|>\
<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"city\">Rio</atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>\
<|start|>tool get<|message|><tool_output name=\"get\">\n30\n</tool_output><|eot|><|start|>tool zz<|message|><tool_output name=\"zz\">\nx\n</tool_output><|eot|><|start|>assistant"), "{t}");
        assert_eq!(p.tools.len(), 1);
        // sem raciocinio: a resposta ja aberta
        let p = parse_openai_as(r#"{"messages": [{"role": "user", "content": "oi"}], "chat_template_kwargs": {"enable_thinking": false}}"#, true).unwrap();
        assert!(p.req.prompt.text.ends_with("<|start|>user<|message|>oi<|eot|><|start|>assistant to=user<|message|>"));
        assert!(parse_openai_as(r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "data:image/png;base64,AAAA"}]}]}"#, true).is_err());
        // o Qwen continua o mesmo
        assert!(parse_openai_as(r#"{"messages": [{"role": "user", "content": "oi"}]}"#, false).unwrap().req.prompt.text.contains("<|im_start|>"));
    }

    #[test]
    fn muse_anthropic_request() {
        let p = parse_anthropic_as(r#"{"system": "S", "max_tokens": 9, "thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "oi"},
            {"role": "assistant", "content": [{"type": "text", "text": "vou"}, {"type": "tool_use", "id": "tu", "name": "get", "input": {"city": "SP"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu", "content": "ok"}, {"type": "text", "text": "e agora?"}]}]}"#, true);
        let t = p.unwrap().req.prompt.text;
        assert!(t.contains("<|start|>assistant to=commentary<|message|>vou<|eom|><|start|>assistant to=get<|message|><atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"city\">SP</atem:parameter>\n"), "{t}");
        assert!(t.ends_with("<|start|>tool get<|message|><tool_output name=\"get\">\nok\n</tool_output><|eot|><|start|>user<|message|>e agora?<|eot|><|start|>assistant"), "{t}");
    }

    #[test]
    fn muse_tool_events() {
        let tools = vec![json!({"type": "function", "function": {"name": "get", "parameters": {"properties": {"city": {"type": "string"}, "n": {"type": "integer"}}}}})];
        let raw = "<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"city\">Rio</atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut o = Out::new(false, "x".into(), "king".into(), 1, tools.clone());
        o.muse = true;
        let ev = o.on(Ev::Tool(raw.into()));
        let c = &data(&ev)[0]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!((c["index"].clone(), c["function"]["name"].clone(), c["function"]["arguments"].clone()), (json!(0), json!("get"), json!("{\"city\":\"Rio\",\"n\":2}")));
        o.on(Ev::Tool(raw.replace("Rio", "SP")));
        let j = o.json(&done(Finish::Tool));
        let calls = j["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1]["function"]["arguments"], "{\"city\":\"SP\",\"n\":2}");
        assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
        // um bloco com duas chamadas (varias `invoke`) gera dois eventos; um bloco ilegivel vira texto
        let mut o = Out::new(true, "m".into(), "king".into(), 1, tools);
        o.muse = true;
        o.on(Ev::Tool(raw.replace("</atem:function_calls>", &format!("{}</atem:function_calls>", &raw[raw.find("<atem:invoke").unwrap()..raw.find("</atem:function_calls>").unwrap()]))));
        o.on(Ev::Tool("<atem:function_calls>\n<atem:inv".into()));
        let j = o.json(&done(Finish::Tool));
        assert_eq!(j["content"].as_array().unwrap().iter().map(|c| c["type"].as_str().unwrap()).collect::<Vec<_>>(), ["text", "tool_use", "tool_use"]);
    }
}
