//! `king_tok::muse::format_chat` contra o chat template Jinja do Muse Glimmer (tests/muse_template.jinja), renderizado
//! pelo jinja2 em tools/muse_chat_fixtures.py -> tests/fixtures/muse_chat.json. Tokenizacao do prompt contra o
//! `llama-tokenize` (ids em fixtures/muse_chat.ids); vocab do GGUF de `KING_MUSE_MODEL`, sem ele SKIP.
use king_gguf::{Gguf, Value as GV};
use king_tok::muse::{self, format_chat, format_chat_dated, pyjson};
use king_tok::{Effort, Message, Role, ToolCall, Tokenizer};
use serde_json::Value;
use std::path::PathBuf;

fn fixture(name: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

fn message(m: &Value) -> Message {
    let role = match m["role"].as_str().unwrap() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => Role::Tool,
    };
    let mut o = Message::new(role, m["content"].as_str().unwrap());
    o.reasoning = m["reasoning_content"].as_str().map(String::from);
    o.name = m["name"].as_str().map(String::from);
    for c in m["tool_calls"].as_array().into_iter().flatten() {
        let args = c["function"]["arguments"].as_object().unwrap().iter()
            .map(|(k, v)| (k.clone(), v.as_str().map(String::from).unwrap_or_else(|| pyjson(v)))).collect();
        o.tool_calls.push(ToolCall { name: c["function"]["name"].as_str().unwrap().into(), args });
    }
    o
}

fn cases() -> Vec<Value> {
    serde_json::from_str(&fixture("muse_chat.json")).unwrap()
}

fn render(c: &Value) -> king_tok::Prompt {
    let msgs: Vec<Message> = c["messages"].as_array().unwrap().iter().map(message).collect();
    let tools = c["tools"].as_array().unwrap();
    let effort = match c["effort"].as_str().unwrap() { "off" => Effort::Off, "low" => Effort::Low, "high" => Effort::High, _ => Effort::XHigh };
    format_chat_dated(&msgs, tools, effort, c["gen"].as_bool().unwrap(), c["date"].as_str())
}

#[test]
fn matches_jinja_template() {
    for c in cases() {
        let got = render(&c).text;
        assert_eq!(got, c["expected"].as_str().unwrap(), "caso {}", c["name"]);
    }
}

#[test]
fn undated_has_no_date_line() {
    let m = [Message::new(Role::User, "oi")];
    let t = format_chat(&m, &[], Effort::XHigh, true).text;
    assert!(!t.contains("Current date"));
    assert!(t.ends_with("<|eot|><|start|>user<|message|>oi<|eot|><|start|>assistant"));
}

/// O texto das mensagens fica em `plain` (nenhum especial vale nele); a estrutura, fora.
#[test]
fn plain_ranges_cover_message_text() {
    for c in cases() {
        let p = render(&c);
        assert!(p.plain.windows(2).all(|w| w[0].end <= w[1].start), "{}", c["name"]);
        for r in &p.plain {
            assert!(!p.text[r.clone()].contains("<|"), "{}: especial dentro de texto de mensagem", c["name"]);
        }
    }
}

fn load() -> Option<Tokenizer> {
    let Some(m) = std::env::var_os("KING_MUSE_MODEL") else {
        eprintln!("SKIP: KING_MUSE_MODEL nao definido (GGUF do Muse Glimmer)");
        return None;
    };
    let g = Gguf::open(&m).unwrap();
    let md = g.metadata();
    let strs = |k: &str| -> Vec<String> { md[k].as_arr().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect() };
    let types = md["tokenizer.ggml.token_type"].as_arr().unwrap().iter().map(|v| GV::as_u64(v).unwrap() as i32).collect();
    Some(Tokenizer::for_pre(md["tokenizer.ggml.pre"].as_str().unwrap(), strs("tokenizer.ggml.tokens"), strs("tokenizer.ggml.merges"), types).unwrap())
}

/// Os prompts `tool_round` e `escaping` tokenizados (`encode_prompt`, sem BOS) contra `llama-tokenize --ids --no-bos`
/// do mesmo texto (fixtures/muse_chat.ids, por `tools/muse_chat_fixtures.py --ids`). No `escaping` nada do texto das
/// mensagens vira especial, entao o texto cru com `parse_special` tem de dar o mesmo.
#[test]
fn tokenizes_like_llama_cpp() {
    let Some(tok) = load() else { return };
    let want: Value = serde_json::from_str(&fixture("muse_chat.ids")).unwrap();
    for c in cases() {
        let name = c["name"].as_str().unwrap();
        let Some(w) = want.get(name) else { continue };
        let w: Vec<u32> = serde_json::from_value(w.clone()).unwrap();
        let p = render(&c);
        assert_eq!(tok.encode_prompt(&p), w, "caso {name}");
    }
}

#[test]
fn off_opens_the_answer_only_without_tools() {
    let m = [Message::new(Role::User, "oi")];
    assert!(muse::format_chat(&m, &[], Effort::Off, true).text.ends_with(muse::GEN_OFF));
    let tool = serde_json::json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}});
    let p = muse::format_chat(&m, &[tool], Effort::Off, true);
    assert!(p.text.ends_with(muse::GEN) && p.text.contains("Reasoning strength: 8."));
}
