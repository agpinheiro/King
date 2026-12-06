//! Compara com ids gerados por `llama-tokenize --ids` (vocab_only, sem GPU).
//! Precisa de `$KING_GOLDEN/tok/vocab.json` (sem `KING_GOLDEN`, `golden/` na raiz do repo; gitignored).
use king_tok::Tokenizer;
use std::path::PathBuf;

fn load() -> Option<Tokenizer> {
    let root = std::env::var_os("KING_GOLDEN").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    let p = root.join("tok/vocab.json");
    let Ok(s) = std::fs::read_to_string(&p) else {
        eprintln!("SKIP: {} ausente (gerar com gguf-py)", p.display());
        return None;
    };
    let v: serde_json::Value = serde_json::from_str(&s).unwrap();
    let strs = |k: &str| -> Vec<String> {
        v[k].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
    };
    let types = v["tokenizer.ggml.token_type"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
    Some(Tokenizer::new(strs("tokenizer.ggml.tokens"), strs("tokenizer.ggml.merges"), types).unwrap())
}

fn fixture(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read_to_string(p).unwrap()
}

#[test]
fn matches_llama_cpp() {
    let Some(tok) = load() else { return };
    let names = [
        "chatml", "ptbr", "code", "emoji", "digits", "spaces", "contractions",
        "specials_nospace", "trailing_ws", "empty_edge", "warpeace20k",
    ];
    let mut bad = 0;
    for n in names {
        let text = fixture(&format!("{n}.txt"));
        for (mode, sp) in [("sp", true), ("nosp", false)] {
            let want: Vec<u32> = serde_json::from_str(&fixture(&format!("{n}.{mode}.ids"))).unwrap();
            let got = tok.encode(&text, sp);
            if got != want {
                bad += 1;
                let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                eprintln!("MISMATCH {n}.{mode}: len {} vs {}, first diff at {i}", got.len(), want.len());
            } else {
                eprintln!("ok {n}.{mode} ({} ids)", got.len());
            }
            // roundtrip quando o texto nao tem tokens especiais
            if !text.contains("<|") && !text.contains("<think") && !text.contains("<tool") {
                assert_eq!(tok.decode(&got), text, "roundtrip {n}.{mode}");
            }
        }
    }
    assert_eq!(bad, 0, "{bad} divergencias");
}

#[test]
fn special_ids_and_stream_decode() {
    let Some(tok) = load() else { return };
    assert_eq!(tok.token_id("<|im_start|>"), Some(248045));
    assert_eq!(tok.token_id("<|im_end|>"), Some(248046));
    assert_eq!(tok.encode("<|im_end|>", true), vec![248046]);
    // emoji partido em varios tokens: o stream nao pode emitir U+FFFD no meio
    let ids = tok.encode("😀", false);
    let mut d = king_tok::StreamDecoder::default();
    let mut out = String::new();
    for &i in &ids {
        out.push_str(&d.push(&tok, i));
    }
    out.push_str(&d.finish());
    assert_eq!(out, "😀");
    if ids.len() > 1 {
        assert_eq!(d_first(&tok, ids[0]), "");
    }
}

fn d_first(tok: &Tokenizer, id: u32) -> String {
    king_tok::StreamDecoder::default().push(tok, id)
}

#[test]
fn speed_20k() {
    let Some(tok) = load() else { return };
    let text = fixture("warpeace20k.txt");
    let t = std::time::Instant::now();
    let n = tok.encode(&text, true).len();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("encode 20 KB: {n} ids em {ms:.1} ms");
    if !cfg!(debug_assertions) {
        assert!(ms < 100.0, "lento: {ms} ms");
    }
}
