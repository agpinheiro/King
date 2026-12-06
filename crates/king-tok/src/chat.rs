//! ChatML do Qwen4, o que o `tokenizer.chat_template` do GGUF emite para turnos de texto e ferramentas
//! (sem midia, sem reordenar resultados de ferramenta). Nao e Jinja.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// `reasoning_effort` do template. `enable_thinking = false` equivale a `Off`; o padrao do
/// template (sem nada configurado) e `High`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

/// Chamada de ferramenta de um turno anterior do assistente. `args`: (nome, valor ja renderizado: string crua, ou o
/// `tojson` do valor para os outros tipos).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub args: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// So para `Assistant`: raciocinio de turnos anteriores (vai dentro de `<think>`; o template preserva por padrao).
    pub reasoning: Option<String>,
    /// So para `Assistant`.
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None, tool_calls: vec![] }
    }
}

/// Texto do prompt. Sempre abre com o system padrao "Reasoning effort is set to ..." (+ a secao `# Tools` se `tools`
/// nao e vazio; cada item e o `tojson` de `{"type": "function", "function": ...}`).
/// Com `add_generation_prompt` termina em `<|im_start|>assistant\n<think>` (+ `</think>` se `Off`).
pub fn format_chat(messages: &[Message], tools: &[String], effort: Effort, add_generation_prompt: bool) -> String {
    let e = match effort {
        Effort::Off => "off",
        Effort::Low => "low",
        Effort::High => "high",
        Effort::XHigh => "xhigh",
    };
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {e}.");
    if !tools.is_empty() {
        s.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            s.push_str(t);
            s.push('\n');
        }
        s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    s.push_str("<|im_end|>\n");
    for m in messages {
        match m.role {
            Role::System => s.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", m.content)),
            Role::User => s.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", m.content)),
            Role::Tool => s.push_str(&format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.content)),
            Role::Assistant => {
                s.push_str(&format!(
                    "<|im_start|>assistant\n<think>{}</think>{}",
                    m.reasoning.as_deref().unwrap_or("").trim(),
                    m.content.trim()
                ));
                for c in &m.tool_calls {
                    s.push_str(&format!("<tool_call>\n<function={}>\n", c.name));
                    for (k, v) in &c.args {
                        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
                    }
                    s.push_str("</function>\n</tool_call>");
                }
                s.push_str("<|im_end|>\n");
            }
        }
    }
    if add_generation_prompt {
        s.push_str("<|im_start|>assistant\n<think>");
        if effort == Effort::Off {
            s.push_str("</think>");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_turn_thinking_off() {
        let m = [Message::new(Role::User, "oi")];
        assert_eq!(
            format_chat(&m, &[], Effort::Off, true),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\noi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    /// Conversa com system no meio, raciocinio preservado, chamada de ferramenta e resultado: a saida que o template do
    /// GGUF (Jinja) da para as mesmas mensagens.
    #[test]
    fn tools_and_history() {
        let mut a = Message::new(Role::Assistant, " vou ver \n");
        a.reasoning = Some("\npensando\n".into());
        a.tool_calls = vec![ToolCall { name: "get".into(), args: vec![("city".into(), "Rio".into()), ("n".into(), "2".into())] }];
        let m = [
            Message::new(Role::System, "S"),
            Message::new(Role::User, "u1"),
            Message::new(Role::System, "S2"),
            a,
            Message::new(Role::Tool, "{\"t\": 30}"),
        ];
        let tools = ["{\"type\": \"function\", \"function\": {\"name\": \"get\"}}".to_string()];
        assert_eq!(
            format_chat(&m, &tools, Effort::High, true),
            "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get\"}}\n</tools>\n\n\
If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu1<|im_end|>\n<|im_start|>system\nS2<|im_end|>\n\
<|im_start|>assistant\n<think>pensando</think>vou ver<tool_call>\n<function=get>\n<parameter=city>\nRio\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>tool\n{\"t\": 30}\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }
}
