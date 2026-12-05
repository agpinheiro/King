//! ChatML do Qwen4, so o que o `tokenizer.chat_template` do GGUF emite para turnos de texto
//! (sem ferramentas, sem midia). Nao e Jinja.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    System,
    User,
    Assistant,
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

pub struct Message<'a> {
    pub role: Role,
    pub content: &'a str,
    /// So para `Assistant`: raciocinio de turnos anteriores (vai dentro de `<think>`).
    pub reasoning: Option<&'a str>,
}

/// Texto do prompt. Sempre abre com o system padrao "Reasoning effort is set to ...".
/// Com `add_generation_prompt` termina em `<|im_start|>assistant\n<think>` (+ `</think>` se `Off`).
pub fn format_chat(messages: &[Message], effort: Effort, add_generation_prompt: bool) -> String {
    let e = match effort {
        Effort::Off => "off",
        Effort::Low => "low",
        Effort::High => "high",
        Effort::XHigh => "xhigh",
    };
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {e}.<|im_end|>\n");
    for m in messages {
        match m.role {
            Role::System => s.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", m.content)),
            Role::User => s.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", m.content)),
            Role::Assistant => s.push_str(&format!(
                "<|im_start|>assistant\n<think>{}</think>{}<|im_end|>\n",
                m.reasoning.unwrap_or("").trim(),
                m.content.trim()
            )),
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
        let m = [Message { role: Role::User, content: "oi", reasoning: None }];
        assert_eq!(
            format_chat(&m, Effort::Off, true),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\noi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }
}
