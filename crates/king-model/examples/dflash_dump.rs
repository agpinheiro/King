//! Estudo de aceitacao do DFlash2 (docs/dflash2-aceitacao.md): refaz o forward de sequencias ja geradas (teacher-forcing)
//! e grava, por posicao, o que o drafter le do alvo. Fora do caminho padrao: so usa `prefill` e `decode_hook`, que ja
//! existem. NAO rodar com o llama-server no ar (modo Resident, ~21 GiB com o KV).
//!
//! dflash_dump --seq FILE --out DIR [--ctx 32768] [--win 2048] [--layers 19,23,27,31,35] [--full] [--model GGUF]
//!   FILE: uma linha por turno, `n_prompt id0 id1 ...` (prompt seguido dos ids gerados), escrito pelo accept.py.
//!   Por turno, DIR/t<k>.bin, em duas passadas. (1) A janela do prompt que o drafter le, `n_prompt - win ..
//!   n_prompt`: prefill do que vem antes e `decode_hook` token a token. (2) Do zero: o prompt inteiro pelo prefill, como
//!   o king-server fez ao gerar (o KV q4_0 do prompt muda com o caminho, e o greedy da geracao so se repete com o
//!   prefill), e a geracao pelo `decode_hook`. Para cada posicao p (o token p ja consumido), grava:
//!     - o residuo R depois das camadas de `--layers` (padrao 19, 23, 27, 31 e 35 = a entrada das camadas 20, 24, 28, 32
//!       e 36): sem `--full`, a media das 4 correntes, f16 [nl][2048] (a leitura do llama.cpp,
//!       src/models/qwen4exp.cpp:344-356 e 508-511, que o estudo mediu como errada); com `--full`, as 4 correntes
//!       inteiras, f16 [nl][8192], de onde o accept.py tira o HC_MIX de atencao da camada seguinte (a leitura certa);
//!     - R depois da camada 39 (a entrada da cabeca), f16 [8192];
//!     - o argmax que o King devolveu (o greedy do alvo naquela posicao).
//!   Formato: 8 u32 de cabecalho (magic "DFL2", versao 1, n_prompt, d0, n_tok, full, nl, 0), as camadas u32 [nl],
//!   tokens u32 [n_tok], argmax u32 [m], estados f16 [m][nl][2048 ou 8192], R39 f16 [m][8192], com m = n_tok - 1 - d0
//!   (a ultima posicao nao tem o que prever).
use king_gguf::Gguf;
use king_model::download;
use king_model::forward::{f32_to_f16, Mode, Model};
use std::io::Write;
use std::time::Instant;

const LAST: usize = 39;
const D: usize = 2048;
const R_LEN: usize = 4 * D;

fn put_u32(w: &mut impl Write, v: &[u32]) -> std::io::Result<()> {
    for x in v { w.write_all(&x.to_le_bytes())?; }
    Ok(())
}

fn put_u16(w: &mut impl Write, v: &[u16]) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(v.len() * 2);
    for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    w.write_all(&b)
}

fn main() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let (mut seq, mut out, mut ctx, mut win, mut full) = (None::<String>, None::<String>, 32768usize, 2048usize, false);
    let mut model = std::env::var("KING_MODEL").ok();
    let mut hook: Vec<usize> = vec![19, 23, 27, 31, 35];
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--seq" => seq = Some(v()?),
            "--out" => out = Some(v()?),
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--win" => win = v()?.parse().map_err(|_| "--win")?,
            "--full" => full = true,
            "--layers" => hook = v()?.split(',').map(|x| x.parse().map_err(|_| "--layers".to_string())).collect::<Result<_, _>>()?,
            "--model" => model = Some(v()?),
            _ => return Err(format!("argumento desconhecido: {k}")),
        }
    }
    let (seq, out) = (seq.ok_or("falta --seq")?, out.ok_or("falta --out")?);
    let model = model.ok_or("falta --model (ou KING_MODEL)")?;
    let turns: Vec<(usize, Vec<u32>)> = std::fs::read_to_string(&seq).map_err(|x| format!("{seq}: {x}"))?.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<u32> = l.split_whitespace().map(|x| x.parse().map_err(|_| format!("{seq}: numero invalido {x:?}"))).collect::<Result<_, _>>()?;
            if v.len() < 3 || v[0] as usize >= v.len() - 1 { return Err(format!("{seq}: turno sem tokens gerados")); }
            Ok((v[0] as usize, v[1..].to_vec()))
        }).collect::<Result<_, String>>()?;
    std::fs::create_dir_all(&out).map_err(|x| x.to_string())?;
    let g = Gguf::open(&model).map_err(|x| x.to_string())?;
    let mut m = Model::new(&g, Mode::Resident, ctx)?;
    if hook.is_empty() || hook.windows(2).any(|w| w[0] >= w[1]) || hook[hook.len() - 1] > LAST { return Err("--layers: camadas crescentes, ate 39".into()); }
    let (feat_len, nl) = (if full { R_LEN } else { D }, hook.len());
    for (k, &(np, ref toks)) in turns.iter().enumerate() {
        let t0 = Instant::now();
        if toks.len() > ctx { return Err(format!("turno {k}: {} tokens, --ctx {ctx}", toks.len())); }
        let d0 = np.saturating_sub(win);
        let n = toks.len() - 1 - d0;
        let (mut am, mut feat, mut r39) = (Vec::with_capacity(n), Vec::with_capacity(n * nl * feat_len), Vec::with_capacity(n * R_LEN));
        let mut step = |m: &mut Model, tok: u32, am: &mut Vec<u32>| -> Result<(), String> {
            let id = m.decode_hook(tok, &mut |il, st, r| {
                let h = hook.contains(&il);
                if h || il == LAST {
                    let x = download(st, r, R_LEN).map_err(|x| format!("{x:?}"))?;
                    if il == LAST { r39.extend(x.iter().map(|&v| f32_to_f16(v))); }
                    if h {
                        if full { feat.extend(x.iter().map(|&v| f32_to_f16(v))); } else {
                            feat.extend((0..D).map(|e| f32_to_f16(0.25 * (x[e] + x[D + e] + x[2 * D + e] + x[3 * D + e]))));
                        }
                    }
                }
                Ok(())
            })?;
            am.push(id);
            Ok(())
        };
        if d0 < np {
            m.reset()?;
            if d0 > 0 { m.prefill(&toks[..d0], None, &mut |_, _| Ok(()))?; }
            for &tok in &toks[d0..np] { step(&mut m, tok, &mut am)?; }
        }
        m.reset()?;
        let (first, _) = m.prefill(&toks[..np], None, &mut |_, _| Ok(()))?;
        // o argmax depois do prompt e o do prefill, que foi o que o servidor usou
        if np > d0 { am[np - 1 - d0] = first; }
        for &tok in &toks[np..toks.len() - 1] { step(&mut m, tok, &mut am)?; }
        let path = format!("{out}/t{k}.bin");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&path).map_err(|x| format!("{path}: {x}"))?);
        let hdr = [u32::from_le_bytes(*b"DFL2"), 1, np as u32, d0 as u32, toks.len() as u32, full as u32, nl as u32, 0];
        let lay: Vec<u32> = hook.iter().map(|&l| l as u32).collect();
        (|| -> std::io::Result<()> {
            put_u32(&mut w, &hdr)?;
            put_u32(&mut w, &lay)?;
            put_u32(&mut w, toks)?;
            put_u32(&mut w, &am)?;
            put_u16(&mut w, &feat)?;
            put_u16(&mut w, &r39)?;
            w.flush()
        })().map_err(|x| format!("{path}: {x}"))?;
        let hit = (0..n).filter(|&i| am[i] == toks[d0 + i + 1]).count();
        let gen_hit = (np.saturating_sub(1).max(d0)..toks.len() - 1).filter(|&p| am[p - d0] == toks[p + 1]).count();
        eprintln!("turno {k}: prompt {np}, total {}, estados de {d0} em diante ({n} posicoes) em {:.1} s; argmax = proximo token em {hit}/{n} (na geracao {gen_hit}/{})",
            toks.len(), t0.elapsed().as_secs_f64(), toks.len() - np.max(d0 + 1));
    }
    Ok(())
}
