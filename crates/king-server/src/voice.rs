//! Voz, na CPU: transcricao (`POST /v1/audio/transcriptions` e as partes `input_audio` do chat) e fala
//! (`POST /v1/audio/speech`), com o sherpa-onnx (feature `voz`). `--stt DIR`: um transducer NeMo (Parakeet TDT v3, 25
//! linguas europeias, portugues incluso); `--tts DIR`: o Libra-TTS (pasta com `onnx/talker.onnx`, de `tools/libra-n8.py`;
//! 8 vozes, a fala sai em pedacos enquanto e gerada) ou o Kokoro multi-lang v1.0, de preferencia o fp32 (vozes pt-br
//! pf_dora, pm_alex, pm_santa).
//! A GPU fica so com o King: as duas rodam em `KING_VOICE_THREADS` threads (padrao 4 dos nucleos).
//! WAV e multipart sao daqui (sem a feature tambem, para os testes).

#[cfg_attr(not(feature = "voz"), allow(dead_code))]
/// Audio mono em f32 (-1..1) e a taxa.
#[derive(Debug)]
pub struct Pcm { pub rate: u32, pub samples: Vec<f32> }

#[cfg_attr(not(feature = "voz"), allow(dead_code))]
fn le16(b: &[u8], i: usize) -> u16 { u16::from_le_bytes([b[i], b[i + 1]]) }
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
fn le32(b: &[u8], i: usize) -> u32 { u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) }

#[cfg_attr(not(feature = "voz"), allow(dead_code))]
/// WAV (RIFF): PCM inteiro de 8, 16, 24 ou 32 bits ou float de 32, qualquer taxa; os canais viram a media.
pub fn wav_decode(b: &[u8]) -> Result<Pcm, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" { return Err("audio nao e WAV (RIFF/WAVE); mande WAV".into()); }
    let (mut fmt, mut data) = (None, None);
    let mut i = 12;
    while i + 8 <= b.len() {
        let (id, n) = (&b[i..i + 4], le32(b, i + 4) as usize);
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        match id { b"fmt " => fmt = Some(body), b"data" => data = Some(body), _ => {} }
        i += 8 + n + (n & 1);
    }
    let f = fmt.filter(|f| f.len() >= 16).ok_or("WAV sem bloco `fmt `")?;
    let data = data.ok_or("WAV sem bloco `data`")?;
    let (mut tag, ch, rate, bits) = (le16(f, 0), le16(f, 2) as usize, le32(f, 4), le16(f, 14) as usize);
    // WAVE_FORMAT_EXTENSIBLE: o formato de verdade abre o GUID do subformato
    if tag == 0xFFFE && f.len() >= 26 { tag = le16(f, 24); }
    if ch == 0 || rate == 0 { return Err("WAV sem canais ou sem taxa".into()); }
    let w = bits / 8;
    let one = |s: &[u8]| -> Option<f32> {
        Some(match (tag, bits) {
            (1, 8) => (s[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
            (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2147483648.0,
            (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            _ => return None,
        })
    };
    if w == 0 || one(&[0; 4]).is_none() { return Err(format!("WAV formato {tag} de {bits} bits nao suportado (PCM 8/16/24/32 ou float 32)")); }
    let samples = data.chunks_exact(w * ch).map(|fr| fr.chunks_exact(w).map(|s| one(s).unwrap()).sum::<f32>() / ch as f32).collect();
    Ok(Pcm { rate, samples })
}

/// Muda a velocidade da fala sem mudar o tom (WSOLA): janelas de Hann de 30 ms saem a cada 15 ms enquanto a entrada anda
/// 15 ms x `speed`, e cada janela sai de ate 7,5 ms antes ou depois de onde cairia, onde mais se parece com a continuacao
/// natural da anterior (sem a quebra de fase de um corte cego). Em fluxo: `push` devolve o que ja fechou, `finish` o resto.
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
pub struct Stretch { speed: f64, hs: usize, tol: usize, win: Vec<f32>, inp: Vec<f32>, base: usize, k: usize, prev: Option<usize>, acc: Vec<f32>, out_n: usize }

#[cfg_attr(not(feature = "voz"), allow(dead_code))]
impl Stretch {
    pub fn new(rate: u32, speed: f32) -> Self {
        let hs = (rate as usize * 15 / 1000).max(8);
        let win = (0..2 * hs).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (2 * hs) as f32).cos()).collect();
        Stretch { speed: speed as f64, hs, tol: hs / 2, win, inp: vec![], base: 0, k: 0, prev: None, acc: vec![0.0; 2 * hs], out_n: 0 }
    }

    fn same(&self) -> bool { (self.speed - 1.0).abs() < 1e-3 }

    pub fn push(&mut self, s: &[f32]) -> Vec<f32> {
        if self.same() { return s.to_vec(); }
        self.inp.extend_from_slice(s);
        self.run(None)
    }

    /// O resto: a saida inteira fica com a duracao da entrada / `speed`.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.same() { return vec![]; }
        let (n, before) = (self.base + self.inp.len(), self.out_n);
        self.inp.extend(std::iter::repeat_n(0.0, 2 * self.hs + 2 * self.tol));
        let mut out = self.run(Some(n));
        out.extend_from_slice(&self.acc);
        out.truncate(((n as f64 / self.speed).round() as usize).saturating_sub(before));
        out
    }

    /// Inicio nominal (absoluto, na entrada) da janela `k`.
    fn at(&self, k: usize) -> usize { (k as f64 * self.hs as f64 * self.speed).round() as usize }

    fn run(&mut self, end: Option<usize>) -> Vec<f32> {
        let (hs, w, tol) = (self.hs, 2 * self.hs, self.tol);
        let mut out = vec![];
        loop {
            let a = self.at(self.k);
            if end.is_some_and(|n| a >= n) || a + tol + w > self.base + self.inp.len() { break; }
            let x = match self.prev {
                None => a,
                // a janela que mais se parece (correlacao) com o que viria depois da anterior
                Some(p) => {
                    let nat = &self.inp[p + hs - self.base..p + w - self.base];
                    let corr = |x: usize| self.inp[x - self.base..x - self.base + hs].iter().zip(nat).map(|(a, b)| a * b).sum::<f32>();
                    (a.saturating_sub(tol).max(self.base)..=a + tol).max_by(|&x, &y| corr(x).total_cmp(&corr(y))).unwrap_or(a)
                }
            };
            for (i, (acc, w)) in self.acc.iter_mut().zip(&self.win).enumerate() { *acc += w * self.inp[x - self.base + i]; }
            out.extend(self.acc.drain(..hs));
            self.acc.resize(w, 0.0);
            self.prev = Some(x);
            self.k += 1;
            // a entrada que nenhuma janela vai mais ler sai
            let keep = self.at(self.k).saturating_sub(tol).min(x + hs).max(self.base);
            self.inp.drain(..keep - self.base);
            self.base = keep;
        }
        self.out_n += out.len();
        out
    }
}

/// Mono f32 -> WAV PCM de 16 bits.
pub fn wav_encode(s: &[f32], rate: u32) -> Vec<u8> {
    let n = s.len() as u32 * 2;
    let mut o = Vec::with_capacity(44 + n as usize);
    o.extend_from_slice(b"RIFF");
    o.extend_from_slice(&(36 + n).to_le_bytes());
    o.extend_from_slice(b"WAVEfmt ");
    for v in [16u32.to_le_bytes(), [1, 0, 1, 0], rate.to_le_bytes(), (rate * 2).to_le_bytes(), [2, 0, 16, 0]] { o.extend_from_slice(&v); }
    o.extend_from_slice(b"data");
    o.extend_from_slice(&n.to_le_bytes());
    for x in s { o.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()); }
    o
}

/// `multipart/form-data` -> (nome do campo, conteudo) de cada parte.
pub fn multipart<'a>(ctype: &str, body: &'a [u8]) -> Result<Vec<(String, &'a [u8])>, String> {
    let bd = ctype.split(';').map(str::trim).find_map(|p| p.strip_prefix("boundary=")).ok_or("esperado multipart/form-data com boundary")?;
    let delim = format!("--{}", bd.trim_matches('"'));
    let find = |h: &[u8], n: &[u8], from: usize| h.get(from..).and_then(|t| t.windows(n.len()).position(|w| w == n)).map(|p| p + from);
    let mut out = vec![];
    let mut at = find(body, delim.as_bytes(), 0).ok_or("multipart sem o primeiro boundary")? + delim.len();
    loop {
        if body[at..].starts_with(b"--") { break; }
        let head_end = find(body, b"\r\n\r\n", at).ok_or("parte do multipart sem cabecalho")?;
        let head = String::from_utf8_lossy(&body[at..head_end]);
        let next = find(body, format!("\r\n{delim}").as_bytes(), head_end + 4).ok_or("multipart sem o boundary final")?;
        let name = head.lines().find(|l| l.to_ascii_lowercase().starts_with("content-disposition"))
            .and_then(|l| l.split(';').map(str::trim).find_map(|p| p.strip_prefix("name=")))
            .map(|n| n.trim_matches('"').to_string()).unwrap_or_default();
        out.push((name, &body[head_end + 4..next]));
        at = next + 2 + delim.len();
    }
    Ok(out)
}

/// Fala mais longa que isto vira erro: o pedido e por frase (a UI corta), e o TTS na CPU leva ~0,2-0,8 s por segundo de audio.
pub const SPEECH_MAX_CHARS: usize = 4000;

/// O JSON com `\uXXXX` de surrogate solto (um cliente que cortou um emoji ao meio, em UTF-16) passa com U+FFFD no lugar:
/// o serde_json recusaria o pedido inteiro.
pub fn mend_surrogates(b: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let hex = |i: usize| b.get(i + 2..i + 6).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u16::from_str_radix(h, 16).ok());
    let esc = |i: usize| b.get(i) == Some(&b'\\') && b.get(i + 1) == Some(&b'u');
    let (mut out, mut i, mut last) = (Vec::new(), 0, 0);
    while i < b.len() {
        if b[i] != b'\\' { i += 1; continue; }
        let Some(u) = esc(i).then(|| hex(i)).flatten() else { i += 2; continue; };
        let pair = (0xd800..0xdc00).contains(&u) && esc(i + 6) && hex(i + 6).is_some_and(|l| (0xdc00..0xe000).contains(&l));
        if pair { i += 12; continue; }
        if (0xd800..0xe000).contains(&u) {
            out.extend_from_slice(&b[last..i]);
            out.extend_from_slice(b"\\ufffd");
            last = i + 6;
        }
        i += 6;
    }
    if last == 0 { return b.into(); }
    out.extend_from_slice(&b[last..]);
    out.into()
}

/// O texto sem o que nao se le: emoji, pictogramas, seletores de variacao, juntores e U+FFFD.
pub fn audible(text: &str) -> String {
    text.chars().filter(|c| !matches!(*c as u32, 0x1f000..=0x1faff | 0x2600..=0x27bf | 0x2b00..=0x2bff | 0xfe00..=0xfe0f | 0x200d | 0x20e3 | 0xfffd | 0xe0000..=0xe007f)).collect()
}

/// As vozes pt-br do Kokoro multi-lang v1.0 e o `sid` de cada uma (tabela do sherpa-onnx).
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
const VOICES: [(&str, i32); 3] = [("pf_dora", 42), ("pm_alex", 43), ("pm_santa", 44)];

/// `voice` do pedido no Kokoro: o nome (`pf_dora`, ou so `dora`) ou o numero; nenhum = `KING_TTS_VOICE` (padrao pf_dora).
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
fn voice_sid(v: Option<&str>) -> Result<i32, String> {
    let d = std::env::var("KING_TTS_VOICE").unwrap_or_else(|_| VOICES[0].0.into());
    let v = v.filter(|v| !v.trim().is_empty()).unwrap_or(&d).trim();
    if let Ok(n) = v.parse::<i32>() { return Ok(n); }
    VOICES.iter().find(|(n, _)| *n == v || n.split('_').nth(1) == Some(v)).map(|x| x.1)
        .ok_or(format!("voz `{v}` desconhecida (vozes: {})", VOICES.map(|x| x.0).join(", ")))
}

#[cfg(feature = "voz")]
mod engine {
    use super::*;
    use sherpa_onnx::{GenerationConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig, OfflineTts,
                      OfflineTtsConfig, OfflineTtsKokoroModelConfig};
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::Mutex;

    /// Ate tantas transcricoes guardadas: a UI manda de novo todo audio da conversa a cada turno, e a mesma transcricao
    /// mantem o prompt igual (o cache de prefixo do King continua valendo).
    pub const SEEN_MAX: usize = 256;

    pub enum Tts { Kokoro(OfflineTts), Libra(Box<crate::libra::engine::Libra>) }

    pub struct Voice { pub stt: Option<OfflineRecognizer>, pub tts: Option<Mutex<Tts>>, pub seen: Mutex<HashMap<u64, String>> }

    /// FNV-1a: so para reconhecer o mesmo arquivo.
    pub fn hash(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3)) }

    /// O arquivo de `dir` que comeca com `pre` e termina em `suf`; com as duas versoes, `int8` escolhe. O Parakeet so sai
    /// em int8; no Kokoro o int8 e 4x mais lento nesta CPU (Ryzen 7 5700X3D: RTF 0,9 contra 0,2 do fp32, com 4 a 12 threads).
    fn file(dir: &str, pre: &str, suf: &str, int8: bool) -> Result<String, String> {
        let mut v: Vec<String> = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?.filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with(pre) && n.ends_with(suf)).collect();
        v.sort_by_key(|n| n.contains("int8") != int8);
        v.first().map(|n| Path::new(dir).join(n).to_string_lossy().into_owned()).ok_or(format!("{dir}: sem {pre}*{suf}"))
    }

    pub fn load(stt: Option<&str>, tts: Option<&str>, threads: i32) -> Result<Voice, String> {
        let stt = stt.map(|d| {
            let mut c = OfflineRecognizerConfig::default();
            c.model_config.transducer = OfflineTransducerModelConfig {
                encoder: Some(file(d, "encoder", ".onnx", true)?), decoder: Some(file(d, "decoder", ".onnx", true)?), joiner: Some(file(d, "joiner", ".onnx", true)?),
            };
            c.model_config.tokens = Some(file(d, "tokens", ".txt", true)?);
            c.model_config.model_type = Some("nemo_transducer".into());
            c.model_config.num_threads = threads;
            OfflineRecognizer::create(&c).ok_or(format!("--stt {d}: o sherpa-onnx recusou o modelo (esperado um transducer NeMo: encoder/decoder/joiner/tokens)"))
        }).transpose()?;
        let tts = tts.map(|d| {
            if Path::new(d).join("onnx/talker.onnx").exists() {
                return crate::libra::engine::Libra::load(d, threads as usize).map(|l| Mutex::new(Tts::Libra(Box::new(l))));
            }
            let mut c = OfflineTtsConfig::default();
            c.model.kokoro = OfflineTtsKokoroModelConfig {
                model: Some(file(d, "model", ".onnx", false)?), voices: Some(file(d, "voices", ".bin", false)?), tokens: Some(file(d, "tokens", ".txt", true)?),
                data_dir: Some(Path::new(d).join("espeak-ng-data").to_string_lossy().into_owned()),
                lang: Some(std::env::var("KING_TTS_LANG").unwrap_or_else(|_| "pt-br".into())),
                ..Default::default()
            };
            c.model.num_threads = threads;
            c.max_num_sentences = 1;
            OfflineTts::create(&c).map(|t| Mutex::new(Tts::Kokoro(t))).ok_or(format!("--tts {d}: o sherpa-onnx recusou o modelo (esperado o Kokoro multi-lang: model/voices.bin/tokens/espeak-ng-data)"))
        }).transpose()?;
        Ok(Voice { stt, tts, seen: Mutex::new(HashMap::new()) })
    }

    pub fn recognize(r: &OfflineRecognizer, p: &Pcm) -> String {
        let s = r.create_stream();
        s.accept_waveform(p.rate as i32, &p.samples);
        r.decode(&s);
        s.get_result().map(|x| x.text.trim().to_string()).unwrap_or_default()
    }

    pub fn speak(t: &OfflineTts, text: &str, sid: i32, speed: f32) -> Option<(Vec<f32>, u32)> {
        let g = GenerationConfig { sid, speed, ..Default::default() };
        let a = t.generate_with_config(text, &g, None::<fn(&[f32], f32) -> bool>)?;
        Some((a.samples().to_vec(), a.sample_rate() as u32))
    }
}

#[cfg(feature = "voz")]
static VOICE: std::sync::OnceLock<engine::Voice> = std::sync::OnceLock::new();

/// Carrega o que foi pedido (`--stt`, `--tts`); sem a feature `voz`, qualquer um e erro.
pub fn load(stt: Option<&str>, tts: Option<&str>) -> Result<(), String> {
    if stt.is_none() && tts.is_none() { return Ok(()); }
    #[cfg(feature = "voz")]
    {
        let threads = std::env::var("KING_VOICE_THREADS").ok().map(|v| v.parse::<i32>().map_err(|_| "KING_VOICE_THREADS")).transpose()?.unwrap_or(4);
        let t = std::time::Instant::now();
        let v = engine::load(stt, tts, threads)?;
        eprintln!("voz: {}{} em {:.1} s ({threads} threads de CPU)", stt.map_or(String::new(), |d| format!("transcricao {d}; ")),
                  tts.map_or(String::new(), |d| format!("fala {d}")), t.elapsed().as_secs_f64());
        let _ = VOICE.set(v);
        Ok(())
    }
    #[cfg(not(feature = "voz"))]
    Err("--stt / --tts: king-server compilado sem a feature `voz` (cargo build --features voz)".into())
}

pub fn has_stt() -> bool {
    #[cfg(feature = "voz")] { VOICE.get().is_some_and(|v| v.stt.is_some()) }
    #[cfg(not(feature = "voz"))] { false }
}

pub fn has_tts() -> bool {
    #[cfg(feature = "voz")] { VOICE.get().is_some_and(|v| v.tts.is_some()) }
    #[cfg(not(feature = "voz"))] { false }
}

/// WAV -> texto; o mesmo arquivo de novo sai do que ja foi transcrito.
pub fn transcribe(wav: &[u8]) -> Result<String, String> {
    #[cfg(feature = "voz")]
    {
        let v = VOICE.get().filter(|v| v.stt.is_some()).ok_or("sem transcricao: inicie o king-server com --stt DIR")?;
        let h = engine::hash(wav);
        if let Some(t) = v.seen.lock().unwrap_or_else(|e| e.into_inner()).get(&h) { return Ok(t.clone()); }
        let p = wav_decode(wav)?;
        let t0 = std::time::Instant::now();
        let text = engine::recognize(v.stt.as_ref().unwrap(), &p);
        eprintln!("voz: {:.1} s de audio transcritos em {:.0} ms", p.samples.len() as f64 / p.rate as f64, t0.elapsed().as_secs_f64() * 1e3);
        let mut s = v.seen.lock().unwrap_or_else(|e| e.into_inner());
        if s.len() >= engine::SEEN_MAX { s.clear(); }
        s.insert(h, text.clone());
        Ok(text)
    }
    #[cfg(not(feature = "voz"))]
    { let _ = wav; Err("sem transcricao: king-server compilado sem a feature `voz`".into()) }
}

/// Os estilos de entonacao do `--tts` (so o Libra tem), em ordem alfabetica.
pub fn styles() -> Vec<String> {
    #[cfg(feature = "voz")]
    if let Some(t) = VOICE.get().and_then(|v| v.tts.as_ref()) {
        if let engine::Tts::Libra(l) = &*t.lock().unwrap_or_else(|e| e.into_inner()) {
            let mut v: Vec<String> = l.cfg.styles.keys().cloned().collect();
            v.sort();
            return v;
        }
    }
    vec![]
}

/// Entonacao de uma fala (so o Libra): `style` e `pace` sao os do modelo (`warm`, `fast`); `instructions` e o texto
/// livre da instrucao ("calm and steady, quickly") e passa na frente dos dois.
#[derive(Default)]
#[cfg_attr(not(feature = "voz"), allow(dead_code))]
pub struct Tone<'a> { pub style: Option<&'a str>, pub pace: Option<&'a str>, pub instructions: Option<&'a str> }

/// As vozes do `--tts`, a padrao primeiro (vazio sem fala).
pub fn voices() -> Vec<String> {
    #[cfg(feature = "voz")]
    if let Some(t) = VOICE.get().and_then(|v| v.tts.as_ref()) {
        return match &*t.lock().unwrap_or_else(|e| e.into_inner()) {
            engine::Tts::Libra(l) => {
                let mut v = l.voices();
                if let Some(i) = std::env::var("KING_TTS_VOICE").ok().and_then(|d| v.iter().position(|n| n.eq_ignore_ascii_case(&d))) { let d = v.remove(i); v.insert(0, d); }
                v
            }
            engine::Tts::Kokoro(_) => {
                let d = voice_sid(None).ok();
                let mut v: Vec<(&str, i32)> = VOICES.to_vec();
                v.sort_by_key(|x| Some(x.1) != d);
                v.iter().map(|x| x.0.to_string()).collect()
            }
        };
    }
    vec![]
}

/// Texto -> audio mono: `emit(pedaco, taxa)` recebe a fala em pedacos conforme sai (o Libra, ~640 ms cada; o Kokoro, tudo
/// de uma vez) e devolve `false` para parar. Erro so antes do primeiro pedaco.
pub fn speak(text: &str, voice: Option<&str>, speed: f32, tone: &Tone, emit: &mut (dyn FnMut(&[f32], u32) -> bool + Send)) -> Result<(), String> {
    if text.chars().count() > SPEECH_MAX_CHARS { return Err(format!("`input` com mais de {SPEECH_MAX_CHARS} caracteres: mande por frase")); }
    if !(0.25..=4.0).contains(&speed) { return Err("`speed` entre 0.25 e 4".into()); }
    let text = &audible(text);
    if !text.chars().any(char::is_alphanumeric) { return Err("`input` sem nada para falar".into()); }
    #[cfg(feature = "voz")]
    {
        // uma fala por vez: duas juntas so dividiriam as mesmas threads de CPU, e o espeak-ng do Kokoro tem estado global
        let mut t = VOICE.get().and_then(|v| v.tts.as_ref()).ok_or("sem fala: inicie o king-server com --tts DIR")?.lock().unwrap_or_else(|e| e.into_inner());
        let t0 = std::time::Instant::now();
        let (mut n, mut rate, mut first) = (0usize, 0u32, None);
        let mut count = |s: &[f32], r: u32| { n += s.len(); rate = r; first.get_or_insert_with(|| t0.elapsed()); emit(s, r) };
        match &mut *t {
            engine::Tts::Kokoro(k) => {
                let sid = voice_sid(voice)?;
                let (s, r) = engine::speak(k, text, sid, speed).ok_or("o TTS nao gerou audio")?;
                count(&s, r);
            }
            // a velocidade do Libra e o WSOLA na saida (o ritmo do modelo, `pace`, muda pouco)
            engine::Tts::Libra(l) => {
                let d = std::env::var("KING_TTS_VOICE").ok();
                let v = l.voice(voice.filter(|v| !v.trim().is_empty()).or(d.as_deref()))?;
                let lang = std::env::var("KING_TTS_LANG").unwrap_or_else(|_| "pt-br".into());
                let lang = lang.split(['-', '_']).next().unwrap_or("pt").to_ascii_lowercase();
                let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos()) & 0x7fff_ffff;
                let rate = l.cfg.sample_rate;
                let i = match tone.instructions.filter(|s| !s.trim().is_empty()) {
                    Some(s) => Some(s.trim().to_string()),
                    None => crate::libra::instruction(&l.cfg, tone.style.filter(|s| !s.is_empty()), tone.pace.filter(|s| !s.is_empty() && *s != "normal"))?,
                };
                let mut st = Stretch::new(rate, speed);
                // numeros, simbolos e abreviacoes por extenso: o Libra le mal "1.234", "R$ 10,50", "14h30"
                let text = if lang == "pt" { crate::extenso::pt(text) } else { text.to_string() };
                l.speak(&text, v, &lang, i.as_deref(), seed, &mut |s| { let o = st.push(s); o.is_empty() || count(&o, rate) })?;
                let o = st.finish();
                if !o.is_empty() { count(&o, rate); }
            }
        }
        if rate > 0 {
            eprintln!("voz: {:.1} s de fala em {:.0} ms (primeiro pedaco em {:.0} ms)", n as f64 / rate as f64, t0.elapsed().as_secs_f64() * 1e3,
                      first.unwrap_or_default().as_secs_f64() * 1e3);
        }
        Ok(())
    }
    #[cfg(not(feature = "voz"))]
    { let _ = (voice, tone, emit); Err("sem fala: king-server compilado sem a feature `voz`".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mends_lone_surrogates() {
        let m = |s: &str| String::from_utf8(mend_surrogates(s.as_bytes()).into_owned()).unwrap();
        assert_eq!(m(r#"{"input":"\ud83d Oi"}"#), r#"{"input":"\ufffd Oi"}"#);
        assert_eq!(m(r#"{"input":"a\ude00"}"#), r#"{"input":"a\ufffd"}"#);
        // par inteiro, barra escapada e texto comum ficam
        for s in [r#"{"input":"\ud83d\ude00 \\ud83d \u00e9"}"#, r#"{"input":"ok"}"#] { assert_eq!(m(s), s); }
        let v: serde_json::Value = serde_json::from_slice(&mend_surrogates(br#"{"input":"\ud83d Oi"}"#)).unwrap();
        assert_eq!(audible(v["input"].as_str().unwrap()), " Oi");
        assert_eq!(audible("Pronto! \u{1f60a}\u{1f44d}\u{1f3fd} \u{2764}\u{fe0f} 1\u{fe0f}\u{20e3} ok"), "Pronto!   1 ok");
    }

    #[test]
    fn stretch_keeps_pitch() {
        let sr = 24000;
        let a: Vec<f32> = (0..sr * 2).map(|i| (std::f32::consts::TAU * 220.0 * i as f32 / sr as f32).sin() * 0.5).collect();
        // 1x nao mexe
        let mut s = Stretch::new(sr as u32, 1.0);
        assert_eq!(s.push(&a), a);
        assert!(s.finish().is_empty());
        for speed in [1.5f32, 0.8] {
            let mut s = Stretch::new(sr as u32, speed);
            let mut o: Vec<f32> = a.chunks(1000).flat_map(|c| s.push(c)).collect();
            o.extend(s.finish());
            assert_eq!(o.len(), (a.len() as f32 / speed).round() as usize, "{speed}");
            // a mesma frequencia: cruzamentos por zero no meio
            let m = &o[o.len() / 4..o.len() * 3 / 4];
            let z = m.windows(2).filter(|p| p[0] < 0.0 && p[1] >= 0.0).count() as f32 / (m.len() as f32 / sr as f32);
            assert!((z - 220.0).abs() < 4.0, "{speed}: {z} Hz");
            // aos pedacos ou de uma vez, igual
            let mut t = Stretch::new(sr as u32, speed);
            let mut p = t.push(&a);
            p.extend(t.finish());
            assert_eq!(p, o);
        }
    }

    #[test]
    fn wav_roundtrip_and_formats() {
        let s = [0.0, 0.5, -0.5, 1.0, -1.0];
        let p = wav_decode(&wav_encode(&s, 16000)).unwrap();
        assert_eq!(p.rate, 16000);
        assert!(p.samples.iter().zip(s).all(|(a, b)| (a - b).abs() < 1e-3), "{:?}", p.samples);
        // estereo float 32 com um bloco extra (LIST) antes do data: vira a media dos canais
        let mut w = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        for v in [16u32.to_le_bytes(), [3, 0, 2, 0], 48000u32.to_le_bytes(), (48000u32 * 8).to_le_bytes(), [8, 0, 32, 0]] { w.extend(v); }
        w.extend(b"LIST\x03\0\0\0abc\0");
        w.extend(b"data");
        w.extend(16u32.to_le_bytes());
        for x in [0.2f32, 0.4, -1.0, 0.0] { w.extend(x.to_le_bytes()); }
        let p = wav_decode(&w).unwrap();
        assert_eq!((p.rate, p.samples.len()), (48000, 2));
        assert!((p.samples[0] - 0.3).abs() < 1e-6 && (p.samples[1] + 0.5).abs() < 1e-6);
        assert!(wav_decode(b"ID3 mp3...").is_err());
    }

    #[test]
    fn multipart_fields() {
        let body = b"--XY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--X\r\n--XY\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\npt\r\n--XY--\r\n";
        let p = multipart("multipart/form-data; boundary=XY", body).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].0.as_str(), p[0].1), ("file", &b"RIFF\r\n--X"[..]));
        assert_eq!((p[1].0.as_str(), p[1].1), ("language", &b"pt"[..]));
        assert!(multipart("application/json", body).is_err());
    }

    #[test]
    fn voices_by_name_or_number() {
        assert_eq!(voice_sid(Some("pm_alex")), Ok(43));
        assert_eq!(voice_sid(Some("santa")), Ok(44));
        assert_eq!(voice_sid(Some("7")), Ok(7));
        assert!(voice_sid(Some("nova")).is_err());
    }
}
