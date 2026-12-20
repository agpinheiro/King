//! Tokenizer do Muse Glimmer (`pre = inkling2`) contra `llama-tokenize --ids --no-bos` (com e sem `--no-parse-special`),
//! ids em `tests/fixtures/muse/`. Vocab do GGUF de `KING_MUSE_MODEL` (so os metadados, sem GPU); sem ele, SKIP.
use king_gguf::{Gguf, Value as GV};
use king_tok::Tokenizer;
use std::path::PathBuf;

fn load() -> Option<Tokenizer> {
    let Some(m) = std::env::var_os("KING_MUSE_MODEL") else {
        eprintln!("SKIP: KING_MUSE_MODEL nao definido (GGUF do Muse Glimmer)");
        return None;
    };
    let g = Gguf::open(&m).unwrap();
    let md = g.metadata();
    let strs = |k: &str| -> Vec<String> { md[k].as_arr().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect() };
    let types = md["tokenizer.ggml.token_type"].as_arr().unwrap().iter().map(|v| GV::as_u64(v).unwrap() as i32).collect();
    let pre = md["tokenizer.ggml.pre"].as_str().unwrap();
    assert_eq!(pre, "inkling2");
    Some(Tokenizer::for_pre(pre, strs("tokenizer.ggml.tokens"), strs("tokenizer.ggml.merges"), types).unwrap())
}

fn fixture(name: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
}

#[test]
fn matches_llama_cpp() {
    let Some(tok) = load() else { return };
    let names = [
        "musechat", "chatml", "ptbr", "code", "emoji", "digits", "spaces", "contractions",
        "specials_nospace", "trailing_ws", "empty_edge", "warpeace20k",
    ];
    // Divergencias do llama.cpp, nao do King:
    // - musechat.nosp: o llama.cpp marca `<|start|>` e `<|message|>` como USER_DEFINED (gambiarra do gpt-oss em
    //   llama-vocab.cpp), que viram especiais mesmo sem parse_special; no tokenizer.json sao controle.
    // - ptbr: o GPT4O do llama.cpp troca as classes de caixa por lookaheads `[^a-z]`/`[^A-Z]` e corta " ÓRGÃO" em dois;
    //   o regex do tokenizer.json (e o pretok_cased do basalt) da uma palavra so (`orgao_is_one_piece`).
    let known = ["musechat.nosp", "ptbr.sp", "ptbr.nosp"];
    let mut bad = 0;
    for n in names {
        let text = fixture(&format!("{n}.txt"));
        for (mode, sp) in [("sp", true), ("nosp", false)] {
            if known.contains(&format!("{n}.{mode}").as_str()) { continue; }
            let want: Vec<u32> = serde_json::from_str(&fixture(&format!("muse/{n}.{mode}.ids"))).unwrap();
            let got = tok.encode(&text, sp);
            if got != want {
                bad += 1;
                let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                let w = |v: &[u32]| v[i.saturating_sub(2)..(i + 4).min(v.len())].to_vec();
                eprintln!("MISMATCH {n}.{mode}: len {} vs {}, first diff at {i}: got {:?} want {:?}", got.len(), want.len(), w(&got), w(&want));
            }
            if !sp || !text.contains("<|") {
                assert_eq!(tok.decode(&got), text, "roundtrip {n}.{mode}");
            }
        }
    }
    assert_eq!(bad, 0, "{bad} divergencias");
}

#[test]
fn orgao_is_one_piece() {
    let Some(tok) = load() else { return };
    // " Ó" "RG" "ÃO": letras todas Lu, uma palavra pela 2a alternativa do o200k
    assert_eq!(tok.encode(" ÓRGÃO", false), [59301, 71944, 17108]);
}

#[test]
fn special_ids() {
    let Some(tok) = load() else { return };
    for (s, id) in [("<|begin_of_text|>", 200000), ("<|eom|>", 200007), ("<|eot|>", 200008), ("<|start|>", 200022), ("<|message|>", 200023)] {
        assert_eq!(tok.token_id(s), Some(id), "{s}");
        assert!(tok.is_control(id), "{s}");
    }
    assert!(Tokenizer::for_pre("gpt2", vec![], vec![], vec![]).is_err());
}
