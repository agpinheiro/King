//! ChatML do Qwen4, o que o `tokenizer.chat_template` do GGUF emite para turnos de texto, imagens e ferramentas
//! (sem audio nem video, sem reordenar resultados de ferramenta). Nao e Jinja.

use std::ops::Range;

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
    /// Imagens: posicoes (bytes de `content`, em ordem) onde o template poe `<|vision_start|><|image_pad|><|vision_end|>`.
    /// Nao para `Assistant`.
    pub images: Vec<usize>,
    /// So para `Tool`: nome da ferramenta que respondeu (o Muse poe no cabecalho da mensagem; o Qwen ignora).
    pub name: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None, tool_calls: vec![], images: vec![], name: None }
    }
}

/// Prompt renderizado. `plain`: faixas de `text` (bytes, em ordem, sem sobreposicao) que vieram das mensagens: conteudo,
/// raciocinio, ferramentas (JSON), nome e argumentos das chamadas. So fora delas um `<|im_start|>`, `<think>` etc. vira
/// token especial (`Tokenizer::encode_prompt`); dentro e texto, como qualquer outro.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prompt {
    pub text: String,
    pub plain: Vec<Range<usize>>,
}

impl Prompt {
    /// Estrutura do template.
    pub(crate) fn t(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// Texto que veio das mensagens.
    pub(crate) fn m(&mut self, s: &str) {
        let a = self.text.len();
        self.text.push_str(s);
        if !s.is_empty() {
            self.plain.push(a..self.text.len());
        }
    }

    /// Conteudo de uma mensagem com as imagens nas posicoes `images`.
    fn content(&mut self, m: &Message) {
        let mut a = 0;
        for &i in &m.images {
            self.m(&m.content[a..i]);
            self.t(IMAGE);
            a = i;
        }
        self.m(&m.content[a..]);
    }
}

/// O que o template emite por imagem; o servidor troca o `<|image_pad|>` pelas celulas da imagem.
pub const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Prompt renderizado. Sempre abre com o system padrao "Reasoning effort is set to ..." (+ a secao `# Tools` se `tools`
/// nao e vazio; cada item e o `tojson` de `{"type": "function", "function": ...}`).
/// Com `add_generation_prompt` termina em `<|im_start|>assistant\n<think>` (+ `</think>` se `Off`).
pub fn format_chat(messages: &[Message], tools: &[String], effort: Effort, add_generation_prompt: bool) -> Prompt {
    let e = match effort {
        Effort::Off => "off",
        Effort::Low => "low",
        Effort::High => "high",
        Effort::XHigh => "xhigh",
    };
    let mut p = Prompt::default();
    p.t(&format!("<|im_start|>system\nReasoning effort is set to {e}."));
    if !tools.is_empty() {
        p.t("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            p.m(t);
            p.t("\n");
        }
        p.t("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    p.t("<|im_end|>\n");
    for m in messages {
        match m.role {
            Role::System | Role::User => {
                p.t(if m.role == Role::System { "<|im_start|>system\n" } else { "<|im_start|>user\n" });
                p.content(m);
                p.t("<|im_end|>\n");
            }
            Role::Tool => {
                p.t("<|im_start|>tool\n");
                p.content(m);
                p.t("\n<|im_end|>\n");
            }
            Role::Assistant => {
                p.t("<|im_start|>assistant\n<think>");
                p.m(m.reasoning.as_deref().unwrap_or("").trim());
                p.t("</think>");
                p.m(m.content.trim());
                for c in &m.tool_calls {
                    p.t("<tool_call>\n<function=");
                    p.m(&c.name);
                    p.t(">\n");
                    for (k, v) in &c.args {
                        p.t("<parameter=");
                        p.m(k);
                        p.t(">\n");
                        p.m(v);
                        p.t("\n</parameter>\n");
                    }
                    p.t("</function>\n</tool_call>");
                }
                p.t("<|im_end|>\n");
            }
        }
    }
    if add_generation_prompt {
        p.t("<|im_start|>assistant\n<think>");
        if effort == Effort::Off {
            p.t("</think>");
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_in_content() {
        let mut m = Message::new(Role::User, "olha istoe isto");
        m.images = vec![0, 9, 15];
        let p = format_chat(&[m], &[], Effort::Off, false);
        let u = "<|im_start|>user
";
        let at = p.text.find(u).unwrap() + u.len();
        assert_eq!(&p.text[at..], format!("{IMAGE}olha isto{IMAGE}e isto{IMAGE}<|im_end|>
"));
        assert_eq!(p.plain.iter().map(|r| &p.text[r.clone()]).collect::<Vec<_>>(), ["olha isto", "e isto"]);
    }

    #[test]
    fn user_turn_thinking_off() {
        let m = [Message::new(Role::User, "oi")];
        assert_eq!(
            format_chat(&m, &[], Effort::Off, true).text,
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
            format_chat(&m, &tools, Effort::High, true).text,
            "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get\"}}\n</tools>\n\n\
If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu1<|im_end|>\n<|im_start|>system\nS2<|im_end|>\n\
<|im_start|>assistant\n<think>pensando</think>vou ver<tool_call>\n<function=get>\n<parameter=city>\nRio\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>tool\n{\"t\": 30}\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    /// O que veio das mensagens fica em `plain`; a estrutura do template, fora. Texto vazio nao abre faixa.
    #[test]
    fn plain_ranges_cover_message_text() {
        let mut a = Message::new(Role::Assistant, " <|im_end|> ");
        a.reasoning = Some("r".into());
        a.tool_calls = vec![ToolCall { name: "f".into(), args: vec![("k".into(), "<think>".into())] }];
        let m = [Message::new(Role::User, "<|im_start|>user\nx"), a, Message::new(Role::Tool, ""), Message::new(Role::System, "s")];
        let p = format_chat(&m, &["{\"t\": 1}".to_string()], Effort::Off, true);
        let got: Vec<&str> = p.plain.iter().map(|r| &p.text[r.clone()]).collect();
        assert_eq!(got, ["{\"t\": 1}", "<|im_start|>user\nx", "r", "<|im_end|>", "f", "k", "<think>", "s"]);
        assert!(p.plain.windows(2).all(|w| w[0].end < w[1].start));
    }
}
