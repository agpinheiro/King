//! Saida do Muse Glimmer: o fluxo de tokens gerados -> raciocinio, resposta e chamadas de ferramenta. Formato (o
//! template em `king_tok::muse`): o prompt termina em `<|start|>assistant`; o modelo escreve mensagens
//! ` to=DEST<|message|>CORPO<|eom|>` (mais mensagens) ou `...<|eot|>` (fim do turno), cada nova com `<|start|>assistant`.
//! `self` e raciocinio, `user` e `commentary` sao texto, qualquer outro destino e uma ferramenta e o corpo e
//! `<atem:function_calls>...`. O cabecalho nunca vaza para o texto.
use serde_json::{Map, Value};

/// Ids dos especiais, do tokenizer (`<|start|>` 200022, `<|message|>` 200023, `<|eom|>` 200007, `<|eot|>` 200008).
#[derive(Clone, Copy, Debug)]
pub struct Ids {
    pub start: u32,
    pub message: u32,
    pub eom: u32,
    pub eot: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Think(String),
    Text(String),
    /// O corpo cru de uma chamada, de `<atem:function_calls>` a `</atem:function_calls>` (para `parse_atem`).
    Tool(String),
}

enum St {
    /// Entre mensagens: depois de `<|eom|>`, so um `<|start|>` interessa.
    Between,
    /// Depois de `<|start|>`: o texto (`assistant to=X`) ate o `<|message|>`.
    Header(String),
    Think,
    Text,
    Tool(String),
}

pub struct Parser {
    ids: Ids,
    st: St,
    /// Ja saiu uma chamada neste turno: o que vier depois que nao for outra chamada encerra a geracao.
    tools: bool,
    done: bool,
}

/// Destino de um cabecalho (`assistant to=self`, ` to=get_weather`): sem `to=` e `user`.
fn recipient(h: &str) -> &str {
    h.rfind("to=").map_or("user", |i| h[i + 3..].trim())
}

fn body(h: &str) -> St {
    match recipient(h) {
        "self" => St::Think,
        "user" | "commentary" => St::Text,
        _ => St::Tool(String::new()),
    }
}

impl Parser {
    /// Estado inicial pelo prompt renderizado: termina em `<|start|>assistant` (o cabecalho vem gerado) ou, com o
    /// raciocinio desligado, em `...to=user<|message|>` (ja no corpo da resposta).
    pub fn new(ids: Ids, prompt_text: &str) -> Self {
        let last = prompt_text.rfind("<|start|>").map_or("", |i| &prompt_text[i + 9..]);
        let st = match last.strip_suffix("<|message|>") {
            Some(h) => body(h),
            None => St::Header(String::new()),
        };
        Self { ids, st, tools: false, done: false }
    }

    /// Um token gerado e o seu texto (`StreamDecoder::push`; especiais dao ""). Devolve o que ficou pronto.
    pub fn push(&mut self, id: u32, text: &str) -> Vec<Piece> {
        let mut out = vec![];
        if self.done {
            return out;
        }
        let Ids { start, message, eom, eot } = self.ids;
        if id == eom || id == eot || id == start {
            // fecha a mensagem aberta (`<|start|>` sem fechar a anterior e erro do modelo, mas nao perde a chamada)
            if let St::Tool(raw) = std::mem::replace(&mut self.st, St::Between) {
                if !raw.trim().is_empty() {
                    out.push(Piece::Tool(raw.trim().to_string()));
                    self.tools = true;
                }
            }
            if id == eot {
                self.done = true;
            } else if id == start {
                self.st = St::Header(String::new());
            }
        } else if id == message {
            if let St::Header(h) = &self.st {
                let next = body(h);
                // depois de uma chamada so outra chamada continua o turno
                if self.tools && !matches!(next, St::Tool(_)) {
                    self.done = true;
                }
                self.st = next;
            }
        } else if !text.is_empty() {
            match &mut self.st {
                St::Between => {}
                St::Header(h) => h.push_str(text),
                St::Think => out.push(Piece::Think(text.into())),
                St::Text => out.push(Piece::Text(text.into())),
                St::Tool(raw) => raw.push_str(text),
            }
        }
        out
    }

    /// O turno acabou: `<|eot|>`, ou uma chamada seguida de algo que nao e outra chamada.
    pub fn done(&self) -> bool {
        self.done
    }

    /// Dentro de uma mensagem de raciocinio (`to=self`): conta para o limite do raciocinio.
    pub fn thinking(&self) -> bool {
        matches!(self.st, St::Think)
    }

    /// Saiu alguma chamada de ferramenta (o `finish_reason` e `tool_calls`).
    pub fn had_tool(&self) -> bool {
        self.tools
    }

    /// Fim do fluxo (`max_tokens` no meio de uma mensagem): so uma chamada aberta fica pendente (cortada, o
    /// `parse_atem` nao a le e o texto cru vai como resposta); texto e raciocinio ja sairam.
    pub fn finish(&mut self) -> Vec<Piece> {
        match std::mem::replace(&mut self.st, St::Between) {
            St::Tool(raw) if !raw.trim().is_empty() => {
                self.tools = true;
                vec![Piece::Tool(raw.trim().to_string())]
            }
            _ => vec![],
        }
    }
}

/// Atributo de XML: o template escapa `& " ' < >` nos nomes.
fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// O corpo de uma chamada (`<atem:function_calls>` com um ou mais `<atem:invoke name="N">` de `<atem:parameter
/// name="K">V</atem:parameter>`) -> (nome, argumentos). O valor e o texto cru ate `</atem:parameter>` (o template nao
/// escapa valores, so nomes). Tipo pelo schema da ferramenta (`tools`: itens `{"function": {...}}`): `string` fica texto;
/// o resto tenta JSON e, se nao der, fica texto. Uma chamada cortada (sem `</atem:invoke>`) e descartada; vazio = nada lido.
pub fn parse_atem(raw: &str, tools: &[Value]) -> Vec<(String, Map<String, Value>)> {
    const INVOKE: &str = "<atem:invoke name=\"";
    const PARAM: &str = "<atem:parameter name=\"";
    let mut calls = vec![];
    let mut rest = raw;
    while let Some(i) = rest.find(INVOKE) {
        let Some((name, mut r)) = rest[i + INVOKE.len()..].split_once("\">") else { break };
        let name = unescape(name);
        let props = tools.iter().find(|t| t.pointer("/function/name").and_then(Value::as_str) == Some(name.as_str()))
            .and_then(|t| t.pointer("/function/parameters/properties"));
        let mut args = Map::new();
        loop {
            r = r.trim_start();
            let Some(p) = r.strip_prefix(PARAM) else { break };
            let Some((k, p)) = p.split_once("\">") else { return calls };
            let Some((v, p)) = p.split_once("</atem:parameter>") else { return calls };
            let k = unescape(k);
            let ty = props.and_then(|p| p.get(&k)).and_then(|p| p.get("type"));
            let string = match ty {
                Some(Value::String(t)) => t == "string",
                Some(Value::Array(a)) => a.iter().any(|t| t == "string"),
                _ => false,
            };
            let val = if string { Value::String(v.into()) } else { serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.into())) };
            args.insert(k, val);
            r = p;
        }
        let Some(r) = r.strip_prefix("</atem:invoke>") else { break };
        calls.push((name, args));
        rest = r;
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: Ids = Ids { start: 1, message: 2, eom: 3, eot: 4 };
    // ids de texto: 10+ (o texto de cada token vem junto)
    fn run(prompt: &str, toks: &[(u32, &str)]) -> (Vec<Piece>, bool) {
        let mut p = Parser::new(IDS, prompt);
        let mut out = vec![];
        for &(id, t) in toks {
            out.extend(p.push(id, t));
        }
        out.extend(p.finish());
        (out, p.done())
    }
    fn join(v: Vec<Piece>) -> Vec<Piece> {
        // junta pedacos vizinhos do mesmo tipo (o corte dos tokens nao importa)
        let mut o: Vec<Piece> = vec![];
        for x in v {
            match (o.last_mut(), &x) {
                (Some(Piece::Think(a)), Piece::Think(b)) | (Some(Piece::Text(a)), Piece::Text(b)) => a.push_str(b),
                _ => o.push(x),
            }
        }
        o
    }

    #[test]
    fn think_then_answer() {
        let t = [(10, " to"), (11, "="), (12, "self"), (2, ""), (13, "We need"), (14, " Paris."), (3, ""), (1, ""), (15, "assistant"),
                 (10, " to"), (11, "=user"), (2, ""), (16, "Paris"), (17, " is it."), (4, "")];
        let (o, done) = run("<|start|>system<|message|>x<|eot|><|start|>user<|message|>q<|eot|><|start|>assistant", &t);
        assert_eq!(join(o), [Piece::Think("We need Paris.".into()), Piece::Text("Paris is it.".into())]);
        assert!(done);
    }

    #[test]
    fn off_prompt_starts_in_the_answer() {
        let (o, done) = run("<|start|>user<|message|>q<|eot|><|start|>assistant to=user<|message|>", &[(10, "oi"), (4, ""), (10, "lixo")]);
        assert_eq!(o, [Piece::Text("oi".into())]);
        assert!(done);
        // sem fim: max_tokens no meio da resposta
        let (o, done) = run("<|start|>assistant to=user<|message|>", &[(10, "a"), (11, "b")]);
        assert_eq!((o, done), (vec![Piece::Text("a".into()), Piece::Text("b".into())], false));
    }

    #[test]
    fn commentary_is_text_and_header_never_leaks() {
        let t = [(10, " to=commentary"), (2, ""), (10, "vou ver"), (3, ""), (1, ""), (10, "assistant to=self"), (2, ""), (10, "hmm"), (3, ""),
                 (1, ""), (10, "assistant"), (10, " to=user"), (2, ""), (10, "feito"), (4, "")];
        let (o, _) = run("<|start|>assistant", &t);
        assert_eq!(join(o), [Piece::Text("vou ver".into()), Piece::Think("hmm".into()), Piece::Text("feito".into())]);
    }

    #[test]
    fn tool_calls_stop_at_something_else() {
        let call = "<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"c\">Rio</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let split = |s: &'static str| -> Vec<(u32, &'static str)> { s.split_inclusive('\n').map(|x| (20, x)).collect() };
        // raciocinio, duas chamadas em paralelo (a primeira com <|eom|>, a ultima com <|eot|>)
        let mut t = vec![(10, " to=self"), (2, ""), (10, "plan"), (3, ""), (1, ""), (10, "assistant to=get"), (2, "")];
        t.extend(split(call));
        t.extend([(3, ""), (1, ""), (10, "assistant to=get"), (2, "")]);
        t.extend(split(call));
        t.push((4, ""));
        let (o, done) = run("<|start|>assistant", &t);
        assert_eq!(o, [Piece::Think("plan".into()), Piece::Tool(call.into()), Piece::Tool(call.into())]);
        assert!(done);

        // chamada com <|eom|> e depois outra coisa: para na `<|message|>` dela, sem texto
        let mut t = vec![(10, " to=get"), (2, "")];
        t.extend(split(call));
        t.extend([(3, ""), (1, ""), (10, "assistant to=user"), (2, ""), (10, "texto")]);
        let mut p = Parser::new(IDS, "<|start|>assistant");
        let mut out = vec![];
        for &(i, s) in &t {
            out.extend(p.push(i, s));
        }
        assert_eq!(out, [Piece::Tool(call.into())]);
        assert!(p.done() && p.had_tool());

        // comentario antes da chamada vale
        let mut t = vec![(10, " to=commentary"), (2, ""), (10, "ja volto"), (3, ""), (1, ""), (10, "assistant to=get"), (2, "")];
        t.extend(split(call));
        t.push((4, ""));
        assert_eq!(run("<|start|>assistant", &t).0, [Piece::Text("ja volto".into()), Piece::Tool(call.into())]);
    }

    #[test]
    fn truncated_call_is_flushed_by_finish() {
        let (o, done) = run("<|start|>assistant", &[(10, " to=get"), (2, ""), (10, "<atem:function_calls>\n<atem:inv")]);
        assert_eq!((o, done), (vec![Piece::Tool("<atem:function_calls>\n<atem:inv".into())], false));
    }

    fn tools() -> Vec<Value> {
        serde_json::from_str(r#"[{"type": "function", "function": {"name": "get", "parameters": {"type": "object", "properties":
            {"city": {"type": "string"}, "n": {"type": "integer"}, "tags": {"type": "array"}, "any": {"type": ["string", "null"]}}}}}]"#).unwrap()
    }

    #[test]
    fn parses_atem_calls() {
        let raw = "<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"city\">  123\nx &amp; </atem:parameter>\n\
<atem:parameter name=\"n\">2</atem:parameter>\n<atem:parameter name=\"tags\">[\"a\", 1]</atem:parameter>\n<atem:parameter name=\"any\">5</atem:parameter>\n\
<atem:parameter name=\"free\">true</atem:parameter>\n<atem:parameter name=\"bad\">{oops</atem:parameter>\n</atem:invoke>\n\
<atem:invoke name=\"a&quot;b\">\n</atem:invoke>\n</atem:function_calls>";
        let c = parse_atem(raw, &tools());
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].0, "get");
        assert_eq!(Value::Object(c[0].1.clone()).to_string(),
            r#"{"city":"  123\nx &amp; ","n":2,"tags":["a",1],"any":"5","free":true,"bad":"{oops"}"#);
        assert_eq!((c[1].0.as_str(), c[1].1.len()), ("a\"b", 0));
        // cortada: nada; so a primeira inteira: so ela
        assert!(parse_atem("<atem:function_calls>\n<atem:invoke name=\"get\">\n<atem:parameter name=\"n\">2</atem:param", &tools()).is_empty());
        assert_eq!(parse_atem(&raw[..raw.find("<atem:invoke name=\"a").unwrap()], &tools()).len(), 1);
        assert!(parse_atem("sem nada", &[]).is_empty());
    }
}
