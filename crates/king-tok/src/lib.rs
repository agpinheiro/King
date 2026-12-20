//! Tokenizer do Qwen4 (GGUF `tokenizer.ggml.model = gpt2`, `pre = qwen4`), identico ao llama.cpp; e o do Muse Glimmer
//! (`pre = inkling2`, [`Tokenizer::for_pre`]), igual ao tokenizer.json (o llama.cpp diverge em dois casos: tests/muse.rs).
//!
//! Pre-tokenizer: regex `LLAMA_VOCAB_PRE_TYPE_QWEN35` de `src/llama-vocab.cpp`; BPE byte-level
//! GPT-2; `qwen4` liga `ignore_merges` (palavra inteira que ja e token nao passa pelos merges).
//! Tokens especiais: particao do texto por tokens CONTROL/USER_DEFINED/UNKNOWN, do texto mais
//! longo para o mais curto; com `parse_special = false` so os USER_DEFINED continuam valendo. No prompt de chat
//! (`encode_prompt`) so a estrutura do template gera especiais: o texto das mensagens e sempre texto.

use fancy_regex::Regex;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;
use std::ops::Range;

mod chat;
pub mod muse;
pub use chat::{Effort, IMAGE, Message, Prompt, Role, ToolCall, format_chat};

// token_type do GGUF (enum llama_token_type)
const TYPE_UNKNOWN: i32 = 2;
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;

/// Copia de `LLAMA_VOCAB_PRE_TYPE_QWEN35` (llama-vocab.cpp).
const PRE_REGEX: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// `pre = inkling2` (Muse Glimmer): o regex do GPT-4o como no tokenizer.json (`LLAMA_VOCAB_PRE_TYPE_GPT4O` do llama.cpp),
/// com `ignore_merges`. Sem BOS automatico: o template poe o `<|begin_of_text|>`.
const PRE_INKLING2: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(u32, u32), u32>,
    /// ids de tokens especiais, do texto mais longo ao mais curto.
    specials: Vec<u32>,
    regex: Regex,
    /// byte -> char do GPT-2 e o inverso.
    byte_char: [char; 256],
    char_byte: HashMap<char, u8>,
    ignore_merges: bool,
}

#[derive(Debug)]
pub enum Error {
    Regex(String),
    Mismatch(&'static str),
    Pre(String),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Regex(e) => write!(f, "regex: {e}"),
            Error::Mismatch(e) => write!(f, "{e}"),
            Error::Pre(p) => write!(f, "tokenizer.ggml.pre '{p}' nao suportado (qwen4, inkling2)"),
        }
    }
}
impl std::error::Error for Error {}

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let keep: Vec<u32> = (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff).collect();
    let mut table = ['\0'; 256];
    let mut n = 0;
    for b in 0..256u32 {
        let c = if keep.contains(&b) {
            b
        } else {
            n += 1;
            255 + n
        };
        table[b as usize] = char::from_u32(c).unwrap();
    }
    let inv = table.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    (table, inv)
}

impl Tokenizer {
    /// `merges` no formato do GGUF (`"a b"`), `token_types` = `tokenizer.ggml.token_type`.
    /// `ignore_merges` = true para `pre = qwen4`.
    pub fn new(tokens: Vec<String>, merges: Vec<String>, token_types: Vec<i32>) -> Result<Self, Error> {
        Self::with_pre(tokens, merges, token_types, PRE_REGEX, true)
    }

    /// Pelo `tokenizer.ggml.pre` do GGUF: `qwen4` ou `inkling2`; outro valor e erro (regex errado tokeniza calado).
    pub fn for_pre(pre: &str, tokens: Vec<String>, merges: Vec<String>, token_types: Vec<i32>) -> Result<Self, Error> {
        match pre {
            "qwen4" => Self::new(tokens, merges, token_types),
            "inkling2" => Self::with_pre(tokens, merges, token_types, PRE_INKLING2, true),
            _ => Err(Error::Pre(pre.to_string())),
        }
    }

    /// Outro BPE byte-level do mesmo jeito, com o seu regex de pre-tokenizador e `ignore_merges` (o do Libra-TTS na voz).
    pub fn with_pre(tokens: Vec<String>, merges: Vec<String>, token_types: Vec<i32>, pre: &str, ignore_merges: bool) -> Result<Self, Error> {
        if tokens.len() != token_types.len() {
            return Err(Error::Mismatch("tokens e token_type com tamanhos diferentes"));
        }
        let ids: HashMap<String, u32> =
            tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ')
                && let (Some(&a), Some(&b)) = (ids.get(a), ids.get(b))
            {
                ranks.entry((a, b)).or_insert(rank as u32);
            }
        }
        let mut specials: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| matches!(token_types[i as usize], TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED))
            .filter(|&i| !tokens[i as usize].is_empty())
            .collect();
        specials.sort_by_key(|&i| Reverse(tokens[i as usize].len()));
        let regex = Regex::new(pre).map_err(|e| Error::Regex(e.to_string()))?;
        let (byte_char, char_byte) = byte_tables();
        Ok(Self { tokens, types: token_types, ids, ranks, specials, regex, byte_char, char_byte, ignore_merges })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Id de um token pelo texto exato (ex.: `"<|im_end|>"`).
    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.types.get(id as usize) == Some(&TYPE_CONTROL)
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.encode_with(text, parse_special, &[])
    }

    /// Ids de um prompt de chat: tokens especiais so na estrutura do template. Um `<|im_start|>`, `<think>` ou
    /// `<tool_call>` dentro de `p.plain` (o texto das mensagens) e texto comum, tokenizado junto com o que esta em volta.
    /// Se nenhum especial cai no texto das mensagens, o resultado e exatamente `encode(&p.text, true)`: os fragmentos de
    /// texto cru que vao para o pre-tokenizador e o BPE sao os mesmos (nao ha corte novo nas bordas das mensagens).
    pub fn encode_prompt(&self, p: &Prompt) -> Vec<u32> {
        self.encode_with(&p.text, true, &p.plain)
    }

    /// `plain`: faixas ordenadas e disjuntas de `text` onde nenhum especial vale (nem um que so encoste nelas).
    fn encode_with(&self, text: &str, parse_special: bool, plain: &[Range<usize>]) -> Vec<u32> {
        let in_plain = |s: usize, e: usize| {
            let i = plain.partition_point(|r| r.end <= s);
            i < plain.len() && plain[i].start < e
        };
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        // fragmentos: Ok(range de texto cru) ou Err(id especial)
        let mut frags: Vec<Result<(usize, usize), u32>> = vec![Ok((0, text.len()))];
        for &sid in &self.specials {
            if !parse_special && self.types[sid as usize] != TYPE_USER_DEFINED {
                continue;
            }
            let pat = self.tokens[sid as usize].as_str();
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                let Ok((a, b)) = f else {
                    next.push(f);
                    continue;
                };
                // `from`: inicio do texto cru pendente; `at`: onde a busca continua
                let (mut from, mut at) = (a, a);
                while let Some(p) = text[at..b].find(pat) {
                    let (s, e) = (at + p, at + p + pat.len());
                    if in_plain(s, e) {
                        at = s + text[s..].chars().next().map_or(1, char::len_utf8);
                        continue;
                    }
                    if s > from {
                        next.push(Ok((from, s)));
                    }
                    next.push(Err(sid));
                    (from, at) = (e, e);
                }
                if from < b {
                    next.push(Ok((from, b)));
                }
            }
            frags = next;
        }
        for f in frags {
            match f {
                Err(id) => out.push(id),
                Ok((a, b)) => self.encode_raw(&text[a..b], &mut out),
            }
        }
        out
    }

    fn encode_raw(&self, text: &str, out: &mut Vec<u32>) {
        let mut word = String::new();
        for m in self.regex.find_iter(text) {
            let Ok(m) = m else { continue };
            word.clear();
            word.extend(m.as_str().bytes().map(|b| self.byte_char[b as usize]));
            self.bpe(&word, out);
        }
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        if self.ignore_merges
            && let Some(&id) = self.ids.get(word)
        {
            out.push(id);
            return;
        }
        // simbolos = lista ligada de faixas [start, end) em `word`
        struct Sym {
            start: usize,
            end: usize,
            prev: i32,
            next: i32,
            id: u32,
        }
        const NONE: u32 = u32::MAX;
        let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
        for (i, c) in word.char_indices() {
            let end = i + c.len_utf8();
            let id = self.ids.get(&word[i..end]).copied().unwrap_or(NONE);
            let n = syms.len() as i32;
            syms.push(Sym { start: i, end, prev: n - 1, next: n + 1, id });
        }
        if let Some(l) = syms.last_mut() {
            l.next = -1;
        }
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new(); // (rank, left, right, size)
        let push = |heap: &mut BinaryHeap<_>, syms: &[Sym], l: i32, r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (&syms[l as usize], &syms[r as usize]);
            if a.id == NONE || b.id == NONE {
                return;
            }
            if let Some(&rank) = self.ranks.get(&(a.id, b.id)) {
                heap.push(Reverse((rank, l as usize, r as usize, b.end - a.start)));
            }
        };
        for i in 1..syms.len() as i32 {
            push(&mut heap, &syms, i - 1, i);
        }
        while let Some(Reverse((_, l, r, size))) = heap.pop() {
            let (ls, rs) = (&syms[l], &syms[r]);
            if ls.end == ls.start || rs.end == rs.start || ls.end - ls.start + rs.end - rs.start != size {
                continue;
            }
            let (start, end, rnext) = (ls.start, rs.end, rs.next);
            syms[r].start = syms[r].end; // vazio
            let id = self.ids.get(&word[start..end]).copied().unwrap_or(NONE);
            syms[l].end = end;
            syms[l].next = rnext;
            syms[l].id = id;
            if rnext >= 0 {
                syms[rnext as usize].prev = l as i32;
            }
            let lprev = syms[l].prev;
            push(&mut heap, &syms, lprev, l as i32);
            push(&mut heap, &syms, l as i32, rnext);
        }
        let mut i = 0i32;
        while i >= 0 {
            let s = &syms[i as usize];
            if s.end > s.start {
                match self.ids.get(&word[s.start..s.end]) {
                    Some(&id) => out.push(id),
                    None => {
                        for c in word[s.start..s.end].chars() {
                            // so ocorre com vocab quebrado; mesmo fallback do llama.cpp (byte a byte)
                            if let Some(&id) = self.ids.get(c.to_string().as_str()) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
            i = s.next;
        }
    }

    /// Bytes de um token: o texto cru para especiais, os bytes decodificados (GPT-2) para os demais.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        match self.types[id as usize] {
            TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN => t.as_bytes().to_vec(),
            _ => t.chars().filter_map(|c| self.char_byte.get(&c).copied()).collect(),
        }
    }

    /// Texto de uma sequencia de ids. Tokens de controle (`<|im_end|>`, `<think>`...) sao omitidos,
    /// como o `llama_detokenize(special = false)`. Bytes UTF-8 invalidos viram U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut d = StreamDecoder::default();
        let mut s = String::new();
        for &id in ids {
            s.push_str(&d.push(self, id));
        }
        s.push_str(&d.finish());
        s
    }
}

/// Decodificador incremental: um caractere UTF-8 pode ser partido entre tokens; guarda os bytes
/// incompletos ate o proximo token em vez de emitir U+FFFD.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    /// Texto novo que ficou completo com este token (pode ser vazio). Controle e omitido.
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        if tok.is_control(id) {
            return String::new();
        }
        self.pending.extend(tok.token_bytes(id));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..n]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            out.push('\u{fffd}');
                            self.pending.drain(..n + bad);
                        }
                        None => {
                            self.pending.drain(..n); // sequencia incompleta: espera mais bytes
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// Descarrega bytes pendentes (fim do fluxo); sobra incompleta vira U+FFFD.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
