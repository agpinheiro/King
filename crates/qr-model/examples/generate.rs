//! Geracao greedy com o forward F2 (modo Resident, ~18 GiB de VRAM). NAO rodar com o llama-server no ar.
//!
//! generate --prompt FILE [-n 128] [--ctx 4096] [--check golden/greedy1000/greedy.json] [--model GGUF]
//!   sem --check: tokeniza o arquivo (tokens especiais literais), roda o prompt token a token, gera N tokens.
//!   --bench N [--prompt FILE]: prompt curto (padrao embutido) e N tokens greedy cronometrados; t/s, us/token, host us e
//!                GB/s efetivos (bytes do GGUF, ver `token_bytes`) contra o teto de 884.
//!   com --check: teacher-forcing do prompt + tokens do golden; imprime a concordancia top-1 por posicao e a
//!                primeira divergencia (= onde o greedy livre divergiria, pois antes dela as entradas sao iguais).
use qr_gguf::{Gguf, Value};
use qr_model::forward::{resident_bytes, token_bytes, Mode, Model};
use qr_tok::{StreamDecoder, Tokenizer};
use std::io::Write;
use std::time::Instant;

const EOS: u32 = 248046; // <|im_end|>

fn strs(g: &Gguf, k: &str) -> Result<Vec<String>, String> {
    let a = g.metadata().get(k).and_then(Value::as_arr).ok_or(format!("{k} ausente"))?;
    a.iter().map(|v| v.as_str().map(str::to_string).ok_or(format!("{k}: nao e string"))).collect()
}

fn tokenizer(g: &Gguf) -> Result<Tokenizer, String> {
    let ty = g.metadata().get("tokenizer.ggml.token_type").and_then(Value::as_arr).ok_or("token_type ausente")?;
    let ty = ty.iter().map(|v| v.as_u64().map(|x| x as i32).ok_or("token_type")).collect::<Result<_, _>>()?;
    Tokenizer::new(strs(g, "tokenizer.ggml.tokens")?, strs(g, "tokenizer.ggml.merges")?, ty).map_err(|e| e.to_string())
}

fn ids(json: &str, key: &str) -> Vec<u32> {
    let a = json.split(&format!("\"{key}\": [")).nth(1).unwrap_or_else(|| panic!("sem {key}"));
    a[..a.find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect()
}

fn main() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let (mut prompt, mut n, mut ctx, mut check) = (None, 128usize, 4096usize, None);
    let mut model = qr_model::MODEL.to_string();
    let (mut ppl, mut chunks) = (None::<String>, 4usize);
    let mut dump_lp = None::<String>;
    let mut bench = None::<usize>;
    let mut mtp_acc = None::<usize>;
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--prompt" => prompt = Some(v()?),
            "-n" => n = v()?.parse().map_err(|_| "-n")?,
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--check" => check = Some(v()?),
            "--ppl" => ppl = Some(v()?),
            "--bench" => bench = Some(v()?.parse().map_err(|_| "--bench")?),
            "--mtp-acc" => mtp_acc = Some(v()?.parse().map_err(|_| "--mtp-acc")?),
            "--dump-lp" => dump_lp = Some(v()?),
            "--chunks" => chunks = v()?.parse().map_err(|_| "--chunks")?,
            "--model" => model = v()?,
            _ => return Err(format!("argumento desconhecido {k}")),
        }
    }
    let g = Gguf::open(&model).map_err(|e| e.to_string())?;
    let tok = tokenizer(&g)?;

    // pre-voo: pesos + KV (f16, 10 camadas, 2 KiB/token/camada) + estados GDN (2 MiB x 30) + 1.5 GiB de folga
    let need = resident_bytes(&g) + (ctx as u64) * 20480 + (64 << 20) + (3 << 29);
    let dev = qr_cuda::Device::new().map_err(|e| e.to_string())?;
    let (free, total) = dev.mem_info().map_err(|e| e.to_string())?;
    eprintln!("VRAM livre {} MiB de {} MiB; precisa de {} MiB (pesos {} MiB + KV/estado + 1,5 GiB)",
        free >> 20, total >> 20, need >> 20, resident_bytes(&g) >> 20);
    if (free as u64) < need { return Err("VRAM livre insuficiente: pare o llama-server antes".into()); }

    let t0 = Instant::now();
    let mut m = Model::new(&g, Mode::Resident, ctx)?;
    eprintln!("carga: {:.1} s; livre depois {} MiB", t0.elapsed().as_secs_f64(), m.free_vram()? >> 20);

    if let Some(path) = ppl {
        // igual ao llama-perplexity: tokeniza (o vocab Qwen nao adiciona BOS), chunks de `ctx` tokens, estado zerado por
        // chunk, so a segunda metade (posicoes ctx/2 .. ctx-2, alvo = token seguinte) entra no NLL.
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let text: String = text.chars().filter(|&c| c as u32 != 13).collect(); // llama-perplexity le em modo texto no Windows: CRLF vira LF
        let toks = tok.encode(&text, true);
        if toks.len() < (chunks + std::env::var("QR_PPL_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) * ctx { return Err(format!("{} tokens < {chunks} x {ctx}", toks.len())); }
        let first = ctx / 2;
        std::fs::write("logs/ppl-ours-tokens.txt", format!("{:?}", &toks[..chunks * ctx])).ok();
        let (mut nll, mut nll2, mut count) = (0f64, 0f64, 0usize);
        let mut all: Vec<f64> = vec![];
        let mut lpw = dump_lp.as_ref().map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("dump-lp")));
        let t0 = Instant::now();
        let skip: usize = std::env::var("QR_PPL_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for c in skip..skip + chunks {
            m.reset()?;
            let ch = &toks[c * ctx..(c + 1) * ctx];
            let (mut cn, mut cc) = (0f64, 0usize);
            for (pos, &t) in ch[..ctx - 1].iter().enumerate() {
                m.decode(t)?;
                if pos >= first {
                    let l = m.logits()?;
                    let mx = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
                    let lse = l.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() + mx;
                    let v = lse - l[ch[pos + 1] as usize] as f64;
                    if let Some(w) = lpw.as_mut() { for &x in l.iter() { w.write_all(&((x as f64 - lse) as f32).to_le_bytes()).ok(); } }
                    nll += v; nll2 += v * v; count += 1; cn += v; cc += 1; all.push(v);
                }
            }
            println!("chunk {} PPL = {:.4}  | acumulado {:.4}  ({:.1} s)", c + 1, (cn / cc as f64).exp(), (nll / count as f64).exp(), t0.elapsed().as_secs_f64());
        }
        let (av, av2) = (nll / count as f64, nll2 / count as f64);
        let sd = ((av2 - av * av) / (count as f64 - 1.0)).sqrt();
        println!("Final estimate: PPL = {:.4} +/- {:.5}  ({count} tokens)", av.exp(), sd * av.exp());
        let nl: Vec<String> = all.iter().map(|v| format!("{v:.5}")).collect();
        std::fs::write("logs/ppl-ours-nll.txt", nl.join("
")).ok();
        return Ok(());
    }

    if let Some(path) = check {
        let j = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let (p, gen_) = (ids(&j, "prompt_ids"), ids(&j, "generated_ids"));
        let t0 = Instant::now();
        let (mut agree, mut first_div) = (0usize, None);
        let mut out = 0u32;
        for (i, &t) in p.iter().chain(&gen_[..gen_.len() - 1]).enumerate() {
            out = m.decode(t)?;
            if i + 1 >= p.len() { // a saida depois do ultimo token do prompt e gen_[0]; depois de gen_[k], gen_[k+1]
                let want = gen_[i + 1 - p.len()];
                if out == want { agree += 1; } else { println!("MISS {}", i + 1 - p.len()); }
                if out != want && first_div.is_none() { first_div = Some(i + 1 - p.len()); eprintln!("pos {}: obtido {out} ({:?}), esperado {want} ({:?})", i + 1 - p.len(), tok.decode(&[out]), tok.decode(&[want])); }
            }
        }
        let _ = out;
        println!("top-1 igual ao golden em {agree}/{} posicoes ({:.2}%); {:.1} t/s", gen_.len(), 100.0 * agree as f64 / gen_.len() as f64,
            (p.len() + gen_.len() - 1) as f64 / t0.elapsed().as_secs_f64());
        match first_div {
            Some(d) => println!("primeira divergencia do greedy livre: token gerado #{d}"),
            None => println!("sem divergencia: o greedy livre seria identico em {} tokens", gen_.len()),
        }
        return Ok(());
    }

    if let Some(depth) = mtp_acc {
        // F6a: aceitacao do rascunho MTP (greedy) contra o proprio greedy do tronco. Fase 1: tronco greedy guardando h_nextn
        // por posicao; fase 2: para cada posicao, passo MTP verdadeiro (h_{q-1}, x_q) e cadeia de `depth` rascunhos.
        use qr_model::forward::HSrc;
        let path = prompt.ok_or("--prompt FILE obrigatorio")?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let p = tok.encode(&text, true);
        if p.is_empty() || p.len() + n + depth + 1 > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
        m.enable_mtp()?;
        let (mut seq, mut hns, mut next) = (p.clone(), Vec::new(), 0);
        for &t in &p { next = m.decode(t)?; hns.push(m.hn_host()?); }
        for _ in 0..n { seq.push(next); next = m.decode(next)?; hns.push(m.hn_host()?); }
        seq.push(next);
        let (mut reach, mut hit) = (vec![0usize; depth], vec![0usize; depth]);
        let zero = vec![0f32; 8192];
        let t0 = Instant::now();
        for q in 0..seq.len() - 1 - depth {
            let d1 = m.mtp_step(HSrc::Host(if q == 0 { &zero } else { &hns[q - 1] }), seq[q], q)?;
            if q + 1 < p.len() { continue; } // so a regiao gerada (o prompt e texto dado, nao greedy)
            let (mut cur, mut alive) = (d1, true);
            for k in 0..depth {
                if k > 0 { cur = m.mtp_step(HSrc::Chain, cur, q + k)?; }
                reach[k] += 1;
                alive = cur == seq[q + k + 1];
                if alive { hit[k] += 1; } else { break; }
            }
            let _ = alive;
        }
        println!("MTP: prompt {} + {n} gerados; {:.1} s", p.len(), t0.elapsed().as_secs_f64());
        let (mut prod, mut exp) = (1f64, 1f64);
        for k in 0..depth {
            let acc = hit[k] as f64 / reach[k].max(1) as f64;
            prod *= acc; exp += prod;
            println!("profundidade {}: alcancou {:4}  acertou {:4}  aceitacao condicional {:.1}%  tokens/passo esperados (profundidade {}) {:.2}", k + 1, reach[k], hit[k], acc * 100.0, k + 1, exp);
        }
        return Ok(());
    }

    if let Some(nb) = bench {
        let text = match &prompt { Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, None => "Write a short story about a lighthouse keeper who finds a message in a bottle.".into() };
        let p = tok.encode(&text, true);
        if p.is_empty() || p.len() + nb > ctx { return Err(format!("prompt {} + bench {nb} nao cabe em ctx {ctx}", p.len())); }
        let mut next = 0;
        for &t in &p { next = m.decode(t)?; } // aquece (o 1o token captura o graph)
        let (tm0, t0) = (m.timing.get(), Instant::now());
        let mut per = Vec::with_capacity(nb);
        let chain = !std::env::var("QR_NO_CHAIN").is_ok_and(|v| v == "1");
        let mut ids = Vec::with_capacity(nb);
        for i in 0..nb {
            let t = Instant::now();
            next = m.decode_chain(next, chain && i + 1 < nb)?;
            per.push(t.elapsed().as_secs_f64() * 1e6);
            ids.push(next);
        }
        std::fs::write("logs/bench-ids.txt", ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")).ok();
        let wall = t0.elapsed().as_secs_f64();
        let tm = m.timing.get();
        let us = |a: f64, b: f64| (a - b) / nb as f64 * 1e6;
        per.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = wall / nb as f64 * 1e6;
        println!("caminho: {}  tokens {nb}  prompt {}", if m.is_fast() { "rapido (gemv_fast, graph sem QR_NO_GRAPH=1)" } else { "F2 (QR_SLOW=1)" }, p.len());
        println!("{:.1} t/s  | {mean:.0} us/token (mediana {:.0}, p95 {:.0}, min {:.0})", nb as f64 / wall, per[nb / 2], per[nb * 95 / 100], per[0]);
        println!("host por token: prep (PLE hash+gather+area) {:.1} us, lancamento {:.1} us, espera do id {:.1} us", us(tm.prep, tm0.prep), us(tm.launch, tm0.launch), us(tm.wait, tm0.wait));
        if tm.crit_n > tm0.crit_n { println!("caminho critico do host (id visto -> B lancado): {:.1} us/token em {} tokens", (tm.crit - tm0.crit) / (tm.crit_n - tm0.crit_n) as f64 * 1e6, tm.crit_n - tm0.crit_n); }
        let rows = token_bytes(&g, p.len() + nb / 2)?;
        let total: u64 = rows.iter().map(|r| r.1).sum();
        for (n, b) in &rows { println!("  {n:52} {:8.2} MiB", *b as f64 / 1048576.0); }
        let gbs = total as f64 / (mean * 1e-6) / 1e9;
        println!("bytes por token {:.1} MiB = {:.3} GB; GB/s efetivos {gbs:.1} = {:.1}% de 884 (meta 840)", total as f64 / 1048576.0, total as f64 / 1e9, gbs / 884.0 * 100.0);
        return Ok(());
    }

    let path = prompt.ok_or("--prompt FILE obrigatorio")?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let p = tok.encode(&text, true);
    if p.is_empty() || p.len() + n > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
    let t0 = Instant::now();
    let mut next = 0;
    for &t in &p { next = m.decode(t)?; }
    let tp = t0.elapsed().as_secs_f64();
    eprintln!("prompt: {} tokens em {tp:.2} s ({:.1} t/s)", p.len(), p.len() as f64 / tp);
    let (t0, mut dec, mut gen_) = (Instant::now(), StreamDecoder::default(), 0);
    while gen_ < n {
        gen_ += 1;
        if next == EOS { break; }
        print!("{}", dec.push(&tok, next));
        std::io::stdout().flush().ok();
        next = m.decode_chain(next, gen_ < n)?;
    }
    println!("{}", dec.finish());
    eprintln!("geracao: {gen_} tokens em {:.2} s ({:.1} t/s)", t0.elapsed().as_secs_f64(), gen_ as f64 / t0.elapsed().as_secs_f64());
    Ok(())
}
