//! Frequencia de tokens num corpus (para a lista curta da cabeca do DFlash2, `tools/dflash/shortlist.py`).
//!
//! vocab_freq --model GGUF --out counts.u64 ARQUIVO_COM_A_LISTA_DE_ARQUIVOS
//!   tokeniza cada arquivo (texto puro, sem tokens especiais) e grava u64 LE [vocab] com as contagens.
use king_gguf::{Gguf, Value};
use king_tok::Tokenizer;

fn strs(g: &Gguf, k: &str) -> Result<Vec<String>, String> {
    let a = g.metadata().get(k).and_then(Value::as_arr).ok_or(format!("{k} ausente"))?;
    a.iter().map(|v| v.as_str().map(str::to_string).ok_or(format!("{k}: nao e string"))).collect()
}

fn main() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let (mut model, mut out, mut list) = (std::env::var("KING_MODEL").ok(), None, None);
    while let Some(k) = a.next() {
        match k.as_str() {
            "--model" => model = a.next(),
            "--out" => out = a.next(),
            _ => list = Some(k),
        }
    }
    let (model, out, list) = (model.ok_or("--model")?, out.ok_or("--out")?, list.ok_or("lista de arquivos")?);
    let g = Gguf::open(&model).map_err(|e| format!("{e:?}"))?;
    let ty = g.metadata().get("tokenizer.ggml.token_type").and_then(Value::as_arr).ok_or("token_type ausente")?;
    let ty = ty.iter().map(|v| v.as_u64().map(|x| x as i32).ok_or("token_type")).collect::<Result<_, _>>()?;
    let tok = Tokenizer::new(strs(&g, "tokenizer.ggml.tokens")?, strs(&g, "tokenizer.ggml.merges")?, ty).map_err(|e| e.to_string())?;
    let mut c = vec![0u64; tok.vocab_size()];
    let (mut nf, mut nt) = (0usize, 0usize);
    for p in std::fs::read_to_string(&list).map_err(|e| format!("{list}: {e}"))?.lines().filter(|l| !l.is_empty()) {
        let Ok(b) = std::fs::read(p) else { continue };
        let s = String::from_utf8_lossy(&b);
        for id in tok.encode(&s, false) { c[id as usize] += 1; nt += 1; }
        nf += 1;
    }
    let bytes: Vec<u8> = c.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&out, bytes).map_err(|e| format!("{out}: {e}"))?;
    eprintln!("{nf} arquivos, {nt} tokens, {} ids distintos", c.iter().filter(|&&x| x > 0).count());
    Ok(())
}
