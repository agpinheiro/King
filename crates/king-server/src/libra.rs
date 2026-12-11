//! Libra-TTS (Ekam, Apache 2.0, github.com/ekambrar100/Libra-TTS) na CPU, pelo ONNX Runtime que o sherpa-onnx ja traz.
//! Tres modelos: o talker (texto -> o primeiro codigo de cada quadro de 80 ms), o predictor (os outros 15 codigos do
//! quadro) e o decoder (codigos -> audio a 24 kHz, de 8 em 8 quadros, levando o estado). O laco e o do worker de voz do
//! Freegma (porta do api.py): prompt, sorteio com o hash do pacote Python, corte do silencio que sobra no fim; a pasta do
//! modelo sai de `tools/libra-n8.py`. Aqui fica o que nao depende do ONNX Runtime (testado sem a feature `voz`); o motor
//! esta em `engine`.
#![cfg_attr(not(feature = "voz"), allow(dead_code))]

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
pub struct Dims { pub layers: usize, pub kv_heads: usize, pub head_dim: usize, #[serde(default)] pub vocab: usize }

#[derive(Deserialize)]
pub struct Tokens { pub im_start: i64, pub im_end: i64, pub tts_pad: i64, pub tts_bos: i64, pub tts_eos: i64 }

#[derive(Deserialize)]
pub struct Codec { pub pad: i64, pub bos: i64, pub eos: i64, pub think: i64, pub think_bos: i64, pub think_eos: i64 }

#[derive(Deserialize)]
pub struct Sampling { pub temperature: f32, pub top_k: usize, pub repetition_penalty: f32, pub min_new_frames: usize, pub sub_temperature: f32, pub sub_top_k: usize }

#[derive(Deserialize)]
pub struct Lang { pub id: i64, pub chars_per_second: f32 }

#[derive(Deserialize)]
pub struct Voice { pub name: String, pub id: i64 }

/// O `config.json` do modelo (o `libra-config.json` do Freegma).
#[derive(Deserialize)]
pub struct Config {
    pub sample_rate: u32,
    pub frame_rate: f32,
    pub max_frames: usize,
    pub talker: Dims,
    pub predictor: Dims,
    pub num_code_groups: usize,
    pub tokens: Tokens,
    pub codec_ids: Codec,
    pub suppressed_code0: [usize; 2],
    pub sampling: Sampling,
    pub languages: HashMap<String, Lang>,
    pub voices: Vec<Voice>,
    pub default_voice: String,
    /// Entonacao: cada estilo com as frases que o modelo aprendeu ("warm and gentle"); o ritmo ("slowly") vai depois.
    #[serde(default)]
    pub styles: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub paces: HashMap<String, String>,
}

/// A instrucao de estilo como o modelo aprendeu: "warm and gentle, quickly" (a primeira frase do estilo e o ritmo).
pub fn instruction(c: &Config, style: Option<&str>, pace: Option<&str>) -> Result<Option<String>, String> {
    let s = match style {
        Some(s) => Some(c.styles.get(s).and_then(|p| p.first()).ok_or_else(|| {
            let mut v: Vec<&str> = c.styles.keys().map(String::as_str).collect();
            v.sort();
            format!("estilo `{s}` desconhecido (estilos: {})", v.join(", "))
        })?.as_str()),
        None => None,
    };
    let p = match pace {
        Some(p) => Some(c.paces.get(p).ok_or(format!("ritmo `{p}` desconhecido (slow ou fast)"))?.as_str()),
        None => None,
    };
    Ok(match (s, p) { (Some(s), Some(p)) => Some(format!("{s}, {p}")), (s, p) => s.or(p).map(str::to_string) })
}

/// O prompt de uma fala: um id de texto e um de codec por posicao (prompt.py, build_prompt). `ids` e o
/// `<|im_start|>assistant\n{texto}<|im_end|>\n<|im_start|>assistant\n` tokenizado; `style`, o turno da instrucao
/// (`<|im_start|>user\n{instrucao}<|im_end|>\n`) ou vazio. A instrucao e o papel ficam fora da mascara do codec.
pub fn prompt(c: &Config, style: &[i64], ids: &[i64], voice: i64, lang: i64) -> Result<(Vec<i64>, Vec<i64>, Vec<f32>), String> {
    let (t, k) = (&c.tokens, &c.codec_ids);
    if ids.len() < 8 || ids[0] != t.im_start || ids[ids.len() - 5] != t.im_end { return Err("libra: prompt fora do formato do modelo".into()); }
    let role = [style, &ids[..3]].concat();
    let text = &ids[3..ids.len() - 5];
    let ctrl = [k.think, k.think_bos, lang, k.think_eos, voice, k.pad];
    let mut ti = role.clone();
    ti.extend(std::iter::repeat_n(t.tts_pad, ctrl.len() - 1));
    ti.push(t.tts_bos);
    ti.extend_from_slice(text);
    ti.extend([t.tts_eos, t.tts_pad]);
    let mut ci = vec![0; role.len()];
    ci.extend(ctrl);
    ci.extend(std::iter::repeat_n(k.pad, text.len() + 1));
    ci.push(k.bos);
    let mask = (0..ci.len()).map(|i| if i < role.len() { 0.0 } else { 1.0 }).collect();
    Ok((ti, ci, mask))
}

// ---- Sorteio (sampling.py): top-k e temperatura com ruido de Gumbel de um hash, o mesmo do pacote Python ----

fn fmix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

fn stream_key(seed: u32, frame: u32, group: u32) -> u32 {
    fmix(seed.wrapping_mul(0x9e37_79b1).wrapping_add(frame.wrapping_mul(0x85eb_ca77)).wrapping_add(group.wrapping_mul(0xc2b2_ae3d)))
}

/// A uniforme em (0, 1) do token (hash_uniform).
fn uniform(key: u32, token: u32) -> f32 {
    let h = fmix(fmix(key ^ token.wrapping_mul(0x27d4_eb2f)).wrapping_add(0x6a09_e667));
    ((h >> 8) as f32 + 0.5) / 16_777_216.0
}

/// O token sorteado: argmax(x - log(-log u)); os que estao em -inf nunca saem.
pub fn sample(x: &[f32], seed: u32, frame: usize, group: usize) -> usize {
    let key = stream_key(seed, frame as u32, group as u32);
    let (mut best, mut pick) = (f64::NEG_INFINITY, 0);
    for (i, &v) in x.iter().enumerate() {
        if v == f32::NEG_INFINITY { continue; }
        let y = v as f64 - (-(uniform(key, i as u32) as f64).ln()).ln();
        if y > best { best = y; pick = i; }
    }
    pick
}

/// So os k maiores ficam (os outros vao a -inf).
fn top_k(x: &mut [f32], k: usize) {
    if k == 0 || k >= x.len() { return; }
    let mut s = x.to_vec();
    s.sort_by(f32::total_cmp);
    let kth = s[x.len() - k];
    for v in x.iter_mut() { if *v < kth { *v = f32::NEG_INFINITY; } }
}

/// first_code: penalidade nos codigos ja usados, sem fim antes de `min_new_frames`, ids de controle fora, temperatura e top-k.
pub fn first_code(c: &Config, logits: &[f32], seen: &[bool], frame: usize) -> Vec<f32> {
    let s = &c.sampling;
    let eos = c.codec_ids.eos as usize;
    let p = s.repetition_penalty;
    let mut x: Vec<f32> = logits.iter().zip(seen).map(|(&v, &u)| if u && p != 1.0 { if v < 0.0 { v * p } else { v / p } } else { v }).collect();
    let keep = if frame >= s.min_new_frames { x[eos] } else { f32::NEG_INFINITY };
    let [lo, hi] = c.suppressed_code0;
    let n = x.len();
    x[lo.min(n)..hi.min(n)].fill(f32::NEG_INFINITY);
    x[eos] = keep;
    for v in x.iter_mut() { *v /= s.temperature; }
    top_k(&mut x, s.top_k);
    x
}

pub fn residual_code(c: &Config, logits: &[f32]) -> Vec<f32> {
    let mut x: Vec<f32> = logits.iter().map(|v| v / c.sampling.sub_temperature).collect();
    top_k(&mut x, c.sampling.sub_top_k);
    x
}

/// A semente de cada fala de um texto (api.py).
pub fn utterance_seed(seed: u32, index: usize) -> u32 {
    ((seed as u64 * 1_000_003 + 7919 * index as u64) % 0x8000_0000) as u32
}

/// Quadros estimados de uma fala e o teto da geracao (api.py).
pub fn frame_budget(c: &Config, utterance: &str, cps: f32) -> (f32, usize) {
    let est = utterance.chars().count() as f32 / cps * c.frame_rate;
    (est, c.max_frames.min((est * 2.5) as usize + 75))
}

// ---- Texto (frontend.py): falas de ate 20 s, cortadas em frase, oracao ou palavra ----

const MAX_SECONDS: f32 = 20.0;
const ABBREV: [&str; 17] = ["mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "no", "fig", "vol", "mt", "approx"];

/// Um ponto que nao fecha a frase: "Dr.", "J.", "e.g.", "U.S.".
fn abbrev_end(s: &str) -> bool {
    let Some(w) = s.strip_suffix('.').and_then(|s| s.split_whitespace().last()) else { return false };
    let one = w.chars().count() == 1 && w.chars().all(char::is_uppercase);
    one || ABBREV.contains(&w.to_lowercase().as_str()) || (w.contains('.') && w.split('.').all(|x| x.chars().count() == 1))
}

/// As frases: terminam em `.!?…` (com aspas ou parenteses depois) antes de um espaco ou do fim, ou na pontuacao CJK.
pub fn sentences(text: &str) -> Vec<String> {
    let c: Vec<char> = text.trim().chars().collect();
    let (mut out, mut start, mut i) = (Vec::<String>::new(), 0, 0);
    let push = |s: String, out: &mut Vec<String>| {
        let s = s.trim().to_string();
        if s.is_empty() { return; }
        match out.last_mut() { Some(l) if abbrev_end(l) => { l.push(' '); l.push_str(&s) } _ => out.push(s) }
    };
    while i < c.len() {
        let (latin, cjk) = (".!?…".contains(c[i]), "。！？؟।॥".contains(c[i]));
        if latin || cjk {
            let ends: &str = if latin { ".!?…" } else { "。！？؟।॥" };
            let mut j = i;
            while j < c.len() && ends.contains(c[j]) { j += 1; }
            while j < c.len() && (if latin { "\"'”’)]" } else { "」』”’)）" }).contains(c[j]) { j += 1; }
            if cjk || j == c.len() || c[j].is_whitespace() {
                push(c[start..j].iter().collect(), &mut out);
                start = j;
            }
            i = j;
        } else { i += 1; }
    }
    push(c[start..].iter().collect(), &mut out);
    out
}

/// Uma frase maior que o limite, cortada na pontuacao de oracao ou entre palavras.
fn pieces(s: &str, budget: usize) -> Vec<String> {
    if s.chars().count() <= budget { return vec![s.to_string()]; }
    let mut parts = vec![];
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        cur.push(ch);
        if ",;:，、；：".contains(ch) {
            while chars.peek().is_some_and(|c| c.is_whitespace()) { chars.next(); }
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() { parts.push(cur); }
    if parts.len() > 1 { return parts.iter().flat_map(|p| pieces(p, budget)).collect(); }
    let spaced = s.contains(' ');
    let words: Vec<String> = if spaced { s.split(' ').map(str::to_string).collect() } else { s.chars().map(String::from).collect() };
    let (mut out, mut cur) = (vec![], String::new());
    for w in words {
        if !cur.is_empty() && cur.chars().count() + w.chars().count() + 1 > budget { out.push(std::mem::replace(&mut cur, w)); }
        else if cur.is_empty() { cur = w; } else { if spaced { cur.push(' '); } cur.push_str(&w); }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

/// As falas de um texto (espacos juntados, `<laugh>` como palavra propria), cada uma de ate 20 s na velocidade da lingua.
pub fn utterances(text: &str, cps: f32) -> Vec<String> {
    let mut t = String::new();
    let mut tag = false;
    for ch in text.chars() {
        if tag && !ch.is_whitespace() { t.push(' '); }
        // fechou uma marca: `<` e ate 40 caracteres sem `<` nem `>`
        tag = ch == '>' && t.rfind('<').is_some_and(|i| !t[i + 1..].contains('>') && (1..=40).contains(&t[i + 1..].chars().count()));
        t.push(ch);
    }
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    let budget = 20.max((cps * MAX_SECONDS) as usize);
    let (mut out, mut cur) = (vec![], String::new());
    for u in sentences(&t).iter().flat_map(|s| pieces(s, budget)) {
        let sep = if u.starts_with(|c: char| ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{3400}'..='\u{9fff}').contains(&c)) { "" } else { " " };
        if !cur.is_empty() && cur.chars().count() + sep.len() + u.chars().count() > budget { out.push(std::mem::replace(&mut cur, u)); }
        else if cur.is_empty() { cur = u; } else { cur.push_str(sep); cur.push_str(&u); }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

// ---- Fim da fala (end_run_on do api.py), em fluxo ----

/// Corta a fala que terminou mas seguiu em quase silencio: depois de 3,5 s sem voz (nao antes de 30% da duracao
/// estimada) a fala para. Em fluxo: o silencio depois da voz fica retido ate a voz voltar (sai inteiro) ou o fim (sai so a
/// cauda). As bordas saem curtas, porque a conversa por voz junta uma fala por frase: antes da primeira voz ficam 60 ms,
/// depois da ultima, 0,15 s.
pub struct Trim { n: usize, need: usize, min_frames: f32, tail: usize, lead: usize, frame: usize, voiced: bool, run: usize, held: Vec<f32>, part: Vec<f32> }

impl Trim {
    pub fn new(rate: u32, frame_rate: f32, estimated_frames: f32) -> Self {
        let n = (rate as f32 / frame_rate).round() as usize;
        Trim { n, need: 1.max((3.5 * frame_rate).round() as usize), min_frames: 0.3 * estimated_frames, tail: (0.15 * rate as f32).round() as usize,
               lead: (0.06 * rate as f32).round() as usize, frame: 0, voiced: false, run: 0, held: vec![], part: vec![] }
    }

    /// Recebe audio decodificado e poe em `out` o que ja pode tocar; `true` = a fala acabou aqui.
    pub fn push(&mut self, audio: &[f32], out: &mut Vec<f32>) -> bool {
        self.part.extend_from_slice(audio);
        let floor = 10f32.powf(-50.0 / 10.0);
        let mut at = 0;
        while self.part.len() - at >= self.n {
            let f = &self.part[at..at + self.n];
            at += self.n;
            self.frame += 1;
            if f.iter().map(|x| x * x).sum::<f32>() / self.n as f32 > floor {
                // antes da primeira voz, `held` e o silencio do comeco: so o fim dele sai
                if !self.voiced { let k = self.held.len().saturating_sub(self.lead); self.held.drain(..k); }
                self.voiced = true;
                self.run = 0;
                out.append(&mut self.held);
                out.extend_from_slice(f);
            } else if self.voiced {
                self.run += 1;
                self.held.extend_from_slice(f);
                if self.run >= self.need && self.frame as f32 >= self.min_frames {
                    out.extend_from_slice(&self.held[..self.tail.min(self.held.len())]);
                    self.held.clear();
                    self.part.clear();
                    return true;
                }
            } else { self.held.extend_from_slice(f); }
        }
        self.part.drain(..at);
        false
    }

    /// A fala acabou sem corte: sai a cauda do que estava retido (uma fala sem voz nenhuma sai inteira).
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        self.held.append(&mut self.part);
        if self.voiced { self.held.truncate(self.tail); }
        out.append(&mut self.held);
    }
}

#[cfg(feature = "voz")]
pub mod engine {
    use super::*;
    use king_tok::Tokenizer;
    use ort::environment::Environment;
    use ort::session::{Session, SessionInputValue as In, builder::GraphOptimizationLevel};
    use ort::value::{DynValue, Tensor};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    /// Quadros por chamada do decoder (como no worker do Freegma).
    const DECODE_CHUNK: usize = 8;
    /// Silencio entre as falas de um texto longo.
    const GAP_S: f32 = 0.3;

    pub struct Libra {
        pub cfg: Config,
        tok: Tokenizer,
        talker: Session,
        predictor: Session,
        decoder: Session,
        /// Nome e forma de cada estado do decoder (entra zerado no comeco de cada fala).
        state: Vec<(String, Vec<i64>)>,
        _env: Environment,
    }

    fn err<E: std::fmt::Display>(e: E) -> String { format!("libra: {e}") }

    /// O tokenizer do modelo (BPE byte-level do Qwen, `tokenizer.json`) no tokenizer do King, com o regex de la.
    pub(crate) fn tokenizer(path: &str) -> Result<Tokenizer, String> {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
        let m = &j["model"];
        if m["type"] != "BPE" { return Err(format!("{path}: esperado um BPE")); }
        let pre = j["pre_tokenizer"]["pretokenizers"].as_array()
            .filter(|p| p.len() == 2 && p[0]["type"] == "Split" && p[0]["behavior"] == "Isolated" && p[1]["type"] == "ByteLevel")
            .and_then(|p| p[0]["pattern"]["Regex"].as_str()).ok_or(format!("{path}: pre-tokenizador nao e Split + ByteLevel"))?;
        let mut tokens: Vec<String> = vec![];
        let mut types: Vec<i32> = vec![];
        let mut put = |id: u64, s: &str, ty: i32| {
            let id = id as usize;
            if tokens.len() <= id { tokens.resize(id + 1, String::new()); types.resize(id + 1, 1); }
            tokens[id] = s.to_string();
            types[id] = ty;
        };
        for (s, id) in m["vocab"].as_object().ok_or(format!("{path}: sem vocab"))? { put(id.as_u64().ok_or("vocab")?, s, 1); }
        // os tokens adicionados (<|im_start|>, <|tts_pad|>...) valem como especiais no texto, como no tokenizers do Python
        for a in j["added_tokens"].as_array().ok_or(format!("{path}: sem added_tokens"))? {
            put(a["id"].as_u64().ok_or("added_tokens")?, a["content"].as_str().ok_or("added_tokens")?, 3);
        }
        let merges = m["merges"].as_array().ok_or(format!("{path}: sem merges"))?.iter().map(|x| match x {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(p) => Some(format!("{} {}", p.first()?.as_str()?, p.get(1)?.as_str()?)),
            _ => None,
        }).collect::<Option<Vec<_>>>().ok_or(format!("{path}: merges"))?;
        Tokenizer::with_pre(tokens, merges, types, pre, m["ignore_merges"].as_bool().unwrap_or(false)).map_err(|e| format!("{path}: {e}"))
    }

    fn session(env: &Environment, path: String, threads: usize) -> Result<Session, String> {
        Session::builder(env).map_err(err)?
            .with_optimization_level(GraphOptimizationLevel::Level3).map_err(err)?
            .with_intra_threads(threads).map_err(err)?
            .with_inter_threads(1).map_err(err)?
            .commit_from_file(&path).map_err(|e| format!("{path}: {e}"))
    }

    fn i64s(shape: Vec<i64>, v: Vec<i64>) -> Result<DynValue, String> { Ok(Tensor::from_array((shape, v)).map_err(err)?.into_dyn()) }
    fn f32s(shape: Vec<i64>, v: Vec<f32>) -> Result<DynValue, String> { Ok(Tensor::from_array((shape, v)).map_err(err)?.into_dyn()) }
    fn kv(d: &Dims) -> Result<DynValue, String> { f32s(vec![d.layers as i64, 1, d.kv_heads as i64, 0, d.head_dim as i64], vec![]) }
    fn floats(v: &DynValue) -> Result<Vec<f32>, String> { Ok(v.try_extract_tensor::<f32>().map_err(err)?.1.to_vec()) }

    impl Libra {
        /// `dir`: `tokenizer.json`, `config.json` e `onnx/{talker,predictor,decoder}.onnx`. O predictor faz 16 chamadas
        /// pequenas por quadro: mais de uma thread so atrapalha (Ryzen 7 5700X3D: 1 thread = ~1,6 ms por chamada).
        pub fn load(dir: &str, threads: usize) -> Result<Libra, String> {
            let p = |f: &str| std::path::Path::new(dir).join(f).to_string_lossy().into_owned();
            let cfg: Config = serde_json::from_slice(&std::fs::read(p("config.json")).map_err(|e| format!("{}: {e}", p("config.json")))?)
                .map_err(|e| format!("{}: {e}", p("config.json")))?;
            let tok = tokenizer(&p("tokenizer.json"))?;
            let env = ort::init().with_name("king-voz").build().map_err(err)?;
            let (talker, predictor, decoder) = (session(&env, p("onnx/talker.onnx"), threads)?, session(&env, p("onnx/predictor.onnx"), 1)?, session(&env, p("onnx/decoder.onnx"), threads)?);
            let state = decoder.inputs().iter().filter(|i| i.name() != "codes" && i.name() != "start")
                .map(|i| (i.name().to_string(), i.dtype().tensor_shape().map(|s| s.iter().map(|&d| d.max(0)).collect()).unwrap_or_default())).collect();
            Ok(Libra { cfg, tok, talker, predictor, decoder, state, _env: env })
        }

        /// A voz pelo nome (ou o numero da lista); nenhuma = a padrao do modelo.
        pub fn voice(&self, v: Option<&str>) -> Result<i64, String> {
            let v = v.map(str::trim).filter(|v| !v.is_empty()).unwrap_or(&self.cfg.default_voice);
            if let Ok(n) = v.parse::<usize>() && let Some(x) = self.cfg.voices.get(n) { return Ok(x.id); }
            self.cfg.voices.iter().find(|x| x.name.eq_ignore_ascii_case(v)).map(|x| x.id)
                .ok_or(format!("voz `{v}` desconhecida (vozes: {})", self.voices().join(", ")))
        }

        /// Os nomes das vozes, a padrao primeiro.
        pub fn voices(&self) -> Vec<String> {
            let mut v: Vec<String> = self.cfg.voices.iter().map(|x| x.name.clone()).collect();
            if let Some(i) = v.iter().position(|n| *n == self.cfg.default_voice) { let d = v.remove(i); v.insert(0, d); }
            v
        }

        /// O texto em fala, em pedacos de ~640 ms conforme saem: `emit` recebe cada um e devolve `false` para parar (o
        /// cliente foi embora). O decoder roda numa thread ao lado da geracao: um pedaco decodifica enquanto o proximo e gerado.
        pub fn speak(&mut self, text: &str, voice: i64, lang: &str, instruction: Option<&str>, seed: u32, emit: &mut (dyn FnMut(&[f32]) -> bool + Send)) -> Result<(), String> {
            let l = self.cfg.languages.get(lang).ok_or(format!("lingua `{lang}` fora do Libra"))?;
            let (lang_id, cps) = (l.id, l.chars_per_second);
            let style: Vec<i64> = match instruction.map(str::trim).filter(|s| !s.is_empty()) {
                Some(i) => self.tok.encode(&format!("<|im_start|>user\n{i}<|im_end|>\n"), true).iter().map(|&x| x as i64).collect(),
                None => vec![],
            };
            for (i, u) in utterances(text, cps).iter().enumerate() {
                if i > 0 && !emit(&vec![0.0; (GAP_S * self.cfg.sample_rate as f32) as usize]) { return Ok(()); }
                let ids: Vec<i64> = self.tok.encode(&format!("<|im_start|>assistant\n{u}<|im_end|>\n<|im_start|>assistant\n"), true).iter().map(|&x| x as i64).collect();
                let (est, cap) = frame_budget(&self.cfg, u, cps);
                if !self.utterance(&style, &ids, voice, lang_id, utterance_seed(seed, i), est, cap, emit)? { return Ok(()); }
            }
            Ok(())
        }

        /// Uma fala; `false` = `emit` pediu para parar.
        #[allow(clippy::too_many_arguments)]
        fn utterance(&mut self, style: &[i64], ids: &[i64], voice: i64, lang: i64, seed: u32, est: f32, cap: usize, emit: &mut (dyn FnMut(&[f32]) -> bool + Send)) -> Result<bool, String> {
            let Libra { cfg, talker, predictor, decoder, state, .. } = self;
            let cfg = &*cfg;
            let (ti, ci, mask) = prompt(cfg, style, ids, voice, lang)?;
            let g = cfg.num_code_groups;
            let stop = AtomicBool::new(false);
            let quit = AtomicBool::new(false);
            let (tx, rx) = mpsc::sync_channel::<(usize, Vec<i64>)>(4);
            std::thread::scope(|s| {
                let dec = s.spawn(|| -> Result<(), String> {
                    let mut st: Vec<DynValue> = state.iter().map(|(_, d)| f32s(d.clone(), vec![0.0; d.iter().product::<i64>() as usize])).collect::<Result<_, _>>()?;
                    let mut trim = Trim::new(cfg.sample_rate, cfg.frame_rate, est);
                    let mut out = vec![];
                    let mut end = false;
                    for (start, codes) in rx {
                        let n = codes.len() / g;
                        let mut inputs: Vec<(String, DynValue)> = vec![("codes".into(), i64s(vec![1, n as i64, g as i64], codes)?), ("start".into(), i64s(vec![1], vec![start as i64])?)];
                        inputs.extend(state.iter().map(|(k, _)| k.clone()).zip(st.drain(..)));
                        let mut o = decoder.run(inputs).map_err(err)?;
                        let wave = floats(o.get("wave").ok_or("libra: decoder sem `wave`")?)?;
                        st = state.iter().map(|(k, _)| o.remove(format!("new_{k}")).ok_or(format!("libra: decoder sem `new_{k}`"))).collect::<Result<_, _>>()?;
                        end = trim.push(&wave, &mut out);
                        if !out.is_empty() && !emit(&out) { quit.store(true, Ordering::Relaxed); }
                        out.clear();
                        if end || quit.load(Ordering::Relaxed) { stop.store(true, Ordering::Relaxed); break; }
                    }
                    if !end && !quit.load(Ordering::Relaxed) {
                        trim.finish(&mut out);
                        if !out.is_empty() && !emit(&out) { quit.store(true, Ordering::Relaxed); }
                    }
                    Ok(())
                });
                let r = (|| -> Result<(), String> {
                    let n = ti.len() as i64;
                    let mut o = talker.run(vec![
                        ("text_ids", i64s(vec![1, n], ti)?), ("text_mask", f32s(vec![1, n], vec![1.0; n as usize])?),
                        ("codec_ids", i64s(vec![1, n], ci)?), ("codec_mask", f32s(vec![1, n], mask)?),
                        ("codes", i64s(vec![1, 0, g as i64], vec![])?), ("past_k", kv(&cfg.talker)?), ("past_v", kv(&cfg.talker)?),
                    ]).map_err(err)?;
                    let mut seen = vec![false; cfg.talker.vocab.max(1)];
                    let mut chunk: Vec<i64> = vec![];
                    let mut start = 0;
                    for f in 0..cap {
                        if stop.load(Ordering::Relaxed) { break; }
                        let logits = floats(o.get("logits").ok_or("libra: talker sem `logits`")?)?;
                        seen.resize(logits.len(), false);
                        let c0 = sample(&first_code(cfg, &logits, &seen, f), seed, f, 0);
                        if c0 as i64 == cfg.codec_ids.eos { break; }
                        seen[c0] = true;
                        let h = o.remove("h").ok_or("libra: talker sem `h`")?;
                        let (pk, pv) = (o.remove("present_k").ok_or("libra: talker sem `present_k`")?, o.remove("present_v").ok_or("libra: talker sem `present_v`")?);
                        drop(o);
                        let mut codes = vec![c0 as i64];
                        let mut q = predictor.run(vec![("h", In::from(&h)), ("code", In::from(i64s(vec![1], vec![c0 as i64])?)),
                                                       ("past_k", In::from(kv(&cfg.predictor)?)), ("past_v", In::from(kv(&cfg.predictor)?))]).map_err(err)?;
                        let mut code = c0 as i64;
                        for gi in 1..g {
                            let (qk, qv) = (q.remove("present_k").ok_or("libra: predictor sem `present_k`")?, q.remove("present_v").ok_or("libra: predictor sem `present_v`")?);
                            drop(q);
                            q = predictor.run(vec![("h", In::from(&h)), ("code", In::from(i64s(vec![1], vec![code])?)),
                                                   ("past_k", In::from(qk)), ("past_v", In::from(qv))]).map_err(err)?;
                            code = sample(&residual_code(cfg, &floats(q.get("logits").ok_or("libra: predictor sem `logits`")?)?), seed, f, gi) as i64;
                            codes.push(code);
                        }
                        drop(q);
                        chunk.extend_from_slice(&codes);
                        if chunk.len() == DECODE_CHUNK * g {
                            if tx.send((start, std::mem::take(&mut chunk))).is_err() { break; }
                            start += DECODE_CHUNK;
                        }
                        o = talker.run(vec![
                            ("text_ids", i64s(vec![1, 0], vec![])?), ("text_mask", f32s(vec![1, 0], vec![])?),
                            ("codec_ids", i64s(vec![1, 0], vec![])?), ("codec_mask", f32s(vec![1, 0], vec![])?),
                            ("codes", i64s(vec![1, 1, g as i64], codes)?), ("past_k", pk), ("past_v", pv),
                        ]).map_err(err)?;
                    }
                    if !chunk.is_empty() { let _ = tx.send((start, chunk)); }
                    Ok(())
                })();
                drop(tx);
                let d = dec.join().unwrap_or_else(|_| Err("libra: a thread do decoder caiu".into()));
                r.and(d)
            })?;
            Ok(!quit.load(Ordering::Relaxed))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O tokenizer do modelo, se a pasta estiver aqui (`KING_TTS` ou E:/models/voz/libra-n8), contra o `tokenizers` do Python.
    #[cfg(feature = "voz")]
    #[test]
    fn tokenizer_like_python() {
        let dir = std::env::var("KING_TTS").unwrap_or("E:/models/voz/libra-n8".into());
        let path = format!("{dir}/tokenizer.json");
        if !std::path::Path::new(&path).exists() { eprintln!("sem {path}: pulado"); return; }
        let t = engine::tokenizer(&path).unwrap();
        let ids = |s: &str| t.encode(s, true).iter().map(|&x| x as i64).collect::<Vec<_>>();
        assert_eq!(ids("<|im_start|>assistant\nEm 2026, a cafeteria completou dez anos. São mais de 3.500 xícaras por mês — R$ 14,99 cada!<|im_end|>\n<|im_start|>assistant\n"),
                   [151644, 77091, 198, 2269, 220, 17, 15, 17, 21, 11, 264, 93848, 3459, 283, 70768, 37001, 13, 47690, 9870, 409, 220, 18, 13, 20, 15, 15, 856, 2426,
                    6918, 300, 4154, 296, 36830, 1959, 431, 3, 220, 16, 19, 11, 24, 24, 18862, 0, 151645, 198, 151644, 77091, 198]);
        assert_eq!(ids("Olá!!  Tudo bem?\n\nSim <laugh> e você? It's John's book 😀👍🏽 中文测试"),
                   [42719, 1953, 2928, 220, 350, 7680, 31915, 1939, 14027, 366, 4260, 7443, 29, 384, 24709, 30, 1084, 594, 3757, 594, 2311, 90316, 144349, 145375, 72858,
                    16744, 81705]);
    }

    fn cfg() -> Config {
        serde_json::from_str(r#"{"sample_rate": 24000, "frame_rate": 12.5, "max_frames": 1200,
            "talker": {"layers": 14, "kv_heads": 8, "head_dim": 128, "vocab": 3072}, "predictor": {"layers": 5, "kv_heads": 8, "head_dim": 128},
            "num_code_groups": 16, "tokens": {"im_start": 151644, "im_end": 151645, "tts_pad": 151671, "tts_bos": 151672, "tts_eos": 151673},
            "codec_ids": {"pad": 2148, "bos": 2149, "eos": 2150, "think": 2154, "think_bos": 2156, "think_eos": 2157},
            "suppressed_code0": [2048, 3072],
            "sampling": {"temperature": 0.5, "top_k": 50, "repetition_penalty": 1.05, "min_new_frames": 2, "sub_temperature": 0.5, "sub_top_k": 50},
            "languages": {"pt": {"id": 2071, "chars_per_second": 13.5}}, "voices": [{"name": "nina", "id": 3062}, {"name": "jon", "id": 3068}],
            "default_voice": "nina", "styles": {"warm": ["warm and gentle", "soft and kind"], "calm": ["calm and soothing"]},
            "paces": {"slow": "slowly", "fast": "quickly"}}"#).unwrap()
    }

    #[test]
    fn same_uniforms_as_python() {
        // libra.fixtures.json do Freegma (hash_uniform do pacote Python)
        let k = stream_key(0, 0, 0);
        for (i, u) in [0.03888508677482605f32, 0.2608843743801117, 0.6431727409362793, 0.969001293182373].iter().enumerate() {
            assert_eq!(uniform(k, i as u32), *u);
        }
        let k = stream_key(123456789, 7, 3);
        assert_eq!(uniform(k, 0), 0.030054479837417603);
        assert_eq!(uniform(k, 1), 0.30741825699806213);
        assert_eq!(utterance_seed(5, 2), 5 * 1000003 + 7919 * 2);
        assert_eq!(utterance_seed(2147483647, 1), ((2147483647u64 * 1000003 + 7919) % (1 << 31)) as u32);
    }

    #[test]
    fn sampling_rules() {
        let c = cfg();
        let x: Vec<f32> = (0..100).map(|i| i as f32 / 10.0).collect();
        let c3 = Config { sampling: Sampling { sub_top_k: 3, ..serde_json::from_str(r#"{"temperature": 0.5, "top_k": 50, "repetition_penalty": 1.05, "min_new_frames": 2, "sub_temperature": 0.5, "sub_top_k": 3}"#).unwrap() }, ..cfg() };
        for s in 0..50 { assert!(sample(&residual_code(&c3, &x), s, 0, 1) >= 97); }
        // sem fim antes do segundo quadro, nunca um id de controle
        let mut l = vec![-100.0f32; 3072];
        l[2150] = 100.0;
        l[2500] = 100.0;
        l[7] = 1.0;
        let seen = vec![false; 3072];
        assert_eq!(sample(&first_code(&c, &l, &seen, 0), 1, 0, 0), 7);
        assert_eq!(sample(&first_code(&c, &l, &seen, 5), 1, 5, 0), 2150);
    }

    #[test]
    fn prompt_side_by_side() {
        let c = cfg();
        let t = &c.tokens;
        let ids = [t.im_start, 77091, 198, 10, 11, 12, t.im_end, 198, t.im_start, 77091, 198];
        let (ti, ci, m) = prompt(&c, &[], &ids, 3068, 2071).unwrap();
        assert_eq!(ti, [t.im_start, 77091, 198, t.tts_pad, t.tts_pad, t.tts_pad, t.tts_pad, t.tts_pad, t.tts_bos, 10, 11, 12, t.tts_eos, t.tts_pad]);
        assert_eq!(ci, [0, 0, 0, 2154, 2156, 2071, 2157, 3068, 2148, 2148, 2148, 2148, 2148, 2149]);
        assert_eq!(m, [[0.0; 3].as_slice(), &[1.0; 11]].concat());
        assert!(prompt(&c, &[], &ids[1..], 3068, 2071).is_err());
        // a instrucao entra antes do papel, fora da mascara
        let (ti2, ci2, m2) = prompt(&c, &[7, 8], &ids, 3068, 2071).unwrap();
        assert_eq!((&ti2[..2], &ti2[2..]), (&[7, 8][..], &ti[..]));
        assert_eq!((&ci2[..2], &ci2[2..]), (&[0, 0][..], &ci[..]));
        assert_eq!((&m2[..2], &m2[2..]), (&[0.0, 0.0][..], &m[..]));
        let (est, cap) = frame_budget(&c, &"x".repeat(135), 13.5);
        assert!((est - 125.0).abs() < 1e-3 && cap == (125.0f32 * 2.5) as usize + 75);
    }

    #[test]
    fn style_and_pace() {
        let c = cfg();
        assert_eq!(instruction(&c, Some("warm"), Some("fast")).unwrap().as_deref(), Some("warm and gentle, quickly"));
        assert_eq!(instruction(&c, Some("calm"), None).unwrap().as_deref(), Some("calm and soothing"));
        assert_eq!(instruction(&c, None, Some("slow")).unwrap().as_deref(), Some("slowly"));
        assert_eq!(instruction(&c, None, None).unwrap(), None);
        assert!(instruction(&c, Some("angry"), None).unwrap_err().contains("calm, warm"));
        assert!(instruction(&c, None, Some("rapido")).is_err());
    }

    #[test]
    fn text_into_utterances() {
        assert_eq!(sentences("O Dr. Silva chegou. Depois saiu!"), ["O Dr. Silva chegou.", "Depois saiu!"]);
        assert_eq!(sentences("Oi (tudo bem?) Sim... e 3.5 mil"), ["Oi (tudo bem?)", "Sim...", "e 3.5 mil"]);
        let text = vec!["Uma frase curta para o teste."; 30].join(" ");
        let parts = utterances(&text, 13.5);
        assert!(parts.len() > 1 && parts.iter().all(|p| p.chars().count() <= 270));
        assert_eq!(parts.join(" "), text);
        assert_eq!(utterances("Oi<laugh>tudo   bem?", 13.5), ["Oi<laugh> tudo bem?"]);
        // frase sem pontuacao maior que o limite: corta na virgula, depois entre palavras
        let long = format!("{}, {}", "palavra ".repeat(30).trim(), "outra ".repeat(30).trim());
        assert!(utterances(&long, 5.0).iter().all(|p| p.chars().count() <= 100));
    }

    #[test]
    fn trim_cuts_long_silence_after_voice() {
        let (sr, n) = (24000usize, 1920usize);
        let mut a = vec![0.0f32; sr * 8];
        for (i, x) in a.iter_mut().enumerate().take(n * 12) { *x = (i as f32 / 10.0).sin() * 0.5; }
        // em pedacos de 8 quadros, como sai do decoder
        let (mut t, mut out, mut end) = (Trim::new(24000, 12.5, 12.5), vec![], false);
        for c in a.chunks(n * 8) { if t.push(c, &mut out) { end = true; break; } }
        assert!(end);
        assert_eq!(out.len(), n * 12 + 3600);
        // sem silencio no fim: tudo sai, inclusive o pedaco final que nao fecha um quadro
        let a: Vec<f32> = (0..sr * 2 + 100).map(|i| (i as f32 / 10.0).sin() * 0.5).collect();
        let (mut t, mut out) = (Trim::new(24000, 12.5, 25.0), vec![]);
        for c in a.chunks(n * 8) { assert!(!t.push(c, &mut out)); }
        t.finish(&mut out);
        assert_eq!(out.len(), a.len());
        // silencio nas bordas: 60 ms antes da voz, 0,15 s depois (a voz comeca num quadro)
        let v0 = n * 13;
        let a: Vec<f32> = (0..sr * 3).map(|i| if (v0..v0 + n * 12).contains(&i) { (i as f32 / 10.0).sin() * 0.5 } else { 0.0 }).collect();
        let (mut t, mut out) = (Trim::new(24000, 12.5, 37.5), vec![]);
        for c in a.chunks(n * 8) { assert!(!t.push(c, &mut out)); }
        t.finish(&mut out);
        assert_eq!(out.len(), 1440 + n * 12 + 3600);
        assert!(out[..1440].iter().all(|&x| x == 0.0) && out[1440] == a[v0]);
        // so silencio: sai inteiro (a fala nao some)
        let (mut t, mut out) = (Trim::new(24000, 12.5, 12.5), vec![]);
        t.push(&[0.0; 5000], &mut out);
        t.finish(&mut out);
        assert_eq!(out.len(), 5000);
    }
}
