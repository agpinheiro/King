//! Chat template do Muse Glimmer (`tokenizer.chat_template` do GGUF, Jinja), byte a byte para texto, system/developer,
//! raciocinio, chamadas de ferramenta (`<atem:...>`), resultados e definicoes de ferramentas. Sem imagens, sem
//! `response_format`, sem namespaces de ferramentas, sem `recipient`/`end_turn` nas mensagens, sem timestamps. O BOS
//! (200000) nao e do template: o servidor poe.
//!
//! Turno do assistente: `<|start|>assistant to=self<|message|>RACIOCINIO<|eom|><|start|>assistant to=user<|message|>
//! RESPOSTA<|eot|>`; o prompt de geracao e so `<|start|>assistant` e o modelo escreve o ` to=...` sozinho.

use crate::chat::{Effort, Message, Prompt, Role};
use serde_json::Value;

/// `tojson` do Jinja (= `json.dumps` do Python): separadores ", " e ": ", sem escapar nao-ASCII, ordem das chaves mantida.
pub fn pyjson(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(pyjson).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), pyjson(v))).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}

/// Texto de chamador sem controle: `<|` (todo especial e `<|...|>`) e os marcadores de midia viram texto inerte.
fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

fn falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// `Reasoning strength: N.` do template (low = 8, medium = 32, high = 256, xhigh = 512). `Off` pede o minimo e, sem
/// ferramentas, o prompt de geracao ja abre a resposta (`GEN_OFF`); com ferramentas o modelo escolhe o destino (preso no
/// `to=user` ele nao chama nenhuma).
fn strength(e: Effort) -> u32 {
    match e {
        Effort::Off | Effort::Low => 8,
        Effort::High => 256,
        Effort::XHigh => 512,
    }
}

/// Prompt de geracao.
pub const GEN: &str = "<|start|>assistant";
/// Prompt de geracao com o raciocinio desligado: o modelo ja esta no corpo da resposta ao usuario.
pub const GEN_OFF: &str = "<|start|>assistant to=user<|message|>";

/// Uma chamada em ATEM: o que o template poe depois de `<|start|>assistant to=NOME<|message|>`.
fn atem(p: &mut Prompt, name: &str, args: &[(String, String)]) {
    p.t("<atem:function_calls>\n<atem:invoke name=\"");
    p.m(&esc_attr(name));
    p.t("\">\n");
    for (k, v) in args {
        p.t("<atem:parameter name=\"");
        p.m(&esc_attr(k));
        p.t("\">");
        p.m(&esc(v));
        p.t("</atem:parameter>\n");
    }
    p.t("</atem:invoke>\n</atem:function_calls>");
}

/// Definicoes de ferramentas (`render_tool_defs`) e destinatarios validos (`render_valid_recipients`). `tools`: itens
/// `{"type": "function", "function": {...}}` ou so a funcao.
fn tool_defs(p: &mut Prompt, tools: &[Value]) {
    p.t("In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n\
// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
        let params = match f.get("parameters").filter(|v| !falsy(v)) {
            None => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string(),
            Some(v @ Value::Object(o)) if !o.contains_key("additionalProperties") => {
                let s = pyjson(v);
                format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1])
            }
            Some(v) => pyjson(v),
        };
        p.t("\n{\"name\": ");
        p.m(&esc(&pyjson(&Value::String(name.into()))));
        p.t(", \"description\": ");
        p.m(&esc(&pyjson(&Value::String(desc.into()))));
        p.t(", \"parameters\": ");
        p.m(&esc(&params));
        p.t("}");
    }
    p.t("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
}

fn recipients(p: &mut Prompt, tools: &[Value]) {
    p.t("Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if !tools.is_empty() {
        p.t("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    p.t("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\"");
    if let Some(t) = tools.first() {
        let name = t.get("function").unwrap_or(t).get("name").and_then(Value::as_str).unwrap_or("");
        p.t(", \"[func_name] (e.g., ");
        p.m(&esc_header(name));
        p.t(")\"");
    }
    p.t(", \"user\".");
}

/// Prompt renderizado, sem a linha `Current date` (o template so a poe com `strftime_now`; sem ela o prefixo fica estavel
/// entre dias e o cache de prefixo vale). Veja `format_chat_dated`.
pub fn format_chat(messages: &[Message], tools: &[Value], effort: Effort, add_generation_prompt: bool) -> Prompt {
    format_chat_dated(messages, tools, effort, add_generation_prompt, None)
}

/// Como `format_chat`; `date` (`2026-12-20`) vira a linha `Current date: ...` do system.
/// Com `add_generation_prompt` termina em `<|start|>assistant` (`GEN`), ou em `GEN_OFF` se `effort` e `Off` e nao ha
/// ferramentas.
pub fn format_chat_dated(messages: &[Message], tools: &[Value], effort: Effort, add_generation_prompt: bool, date: Option<&str>) -> Prompt {
    let mut p = Prompt::default();
    p.t("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
    if let Some(d) = date {
        p.t("\n\nCurrent date: ");
        p.m(d);
        p.t(".");
    }
    let (instr, rest) = match messages.first() {
        Some(m) if m.role == Role::System => (esc(&m.content), &messages[1..]),
        _ => (String::new(), messages),
    };
    let instr = instr
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH");
    if !instr.is_empty() {
        p.t("\n\n");
        p.m(&instr);
    }
    if !tools.is_empty() {
        p.t("\n\n");
        tool_defs(&mut p, tools);
    }
    if !instr.to_lowercase().contains("reasoning strength:") {
        p.t(&format!("\n\nReasoning strength: {}.", strength(effort)));
    }
    p.t("\n\n");
    recipients(&mut p, tools);
    p.t("<|eot|>");
    for (i, m) in rest.iter().enumerate() {
        match m.role {
            Role::System | Role::User => {
                p.t(if m.role == Role::System { "<|start|>system<|message|>" } else { "<|start|>user<|message|>" });
                p.m(&esc(&m.content));
                p.t("<|eot|>");
            }
            Role::Tool => {
                let name = m.name.as_deref().filter(|n| !n.is_empty()).unwrap_or("tool");
                p.t("<|start|>tool ");
                p.m(&esc_header(name));
                p.t("<|message|><tool_output name=\"");
                p.m(&esc_attr(name));
                p.t("\">\n");
                p.m(&esc(&m.content));
                p.t("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                if let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty()) {
                    p.t("<|start|>assistant to=self<|message|>");
                    p.m(&esc(r));
                    p.t("<|eom|>");
                }
                if !m.tool_calls.is_empty() {
                    if !m.content.is_empty() {
                        p.t("<|start|>assistant to=commentary<|message|>");
                        p.m(&esc(&m.content));
                        p.t("<|eom|>");
                    }
                    // o fim da ultima chamada e `<|eom|>` se a proxima mensagem tambem e do assistente
                    let eom = rest.get(i + 1).is_some_and(|n| n.role == Role::Assistant);
                    for (j, c) in m.tool_calls.iter().enumerate() {
                        p.t("<|start|>assistant to=");
                        p.m(&esc_header(&c.name));
                        p.t("<|message|>");
                        atem(&mut p, &c.name, &c.args);
                        p.t(if j + 1 == m.tool_calls.len() && !eom { "<|eot|>" } else { "<|eom|>" });
                    }
                } else if !m.content.is_empty() || m.reasoning.as_deref().is_none_or(str::is_empty) {
                    p.t("<|start|>assistant to=user<|message|>");
                    p.m(&esc(&m.content));
                    p.t("<|eot|>");
                }
            }
        }
    }
    if add_generation_prompt {
        p.t(if effort == Effort::Off && tools.is_empty() { GEN_OFF } else { GEN });
    }
    p
}
