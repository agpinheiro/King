//! Geracao greedy (modo Resident, ~18 GiB de VRAM). NAO rodar com o llama-server no ar.
//! Decode pelo King Engine por padrao (x int8 nas linhas Q8_0; `QR_S6_X8R=0` desliga); `QR_MK=0` usa o CUDA graph.
//! `--mtp`, `--mtp-acc` e `--vtest` rodam sobre o graph (o MTP e a verificacao em lote so existem nele).
//!
//! king --prompt FILE [-n 128] [--ctx 4096] [--kv f16|q4_0] [--check golden/greedy1000/greedy.json] [--model GGUF]
//!   --kv: tipo do KV cache (= QR_KV; q4_0 com rotacao de Hadamard, QR_KV_ROT=0 desliga a rotacao).
//!   sem --check: tokeniza o arquivo (tokens especiais literais), roda o prompt token a token, gera N tokens.
//!   --bench N [--prompt FILE]: prompt curto (padrao embutido) e N tokens greedy cronometrados; t/s, us/token, host us e
//!                GB/s efetivos (bytes do GGUF, ver `token_bytes`) contra o teto de 884.
//!   com --check: teacher-forcing do prompt + tokens do golden; imprime a concordancia top-1 por posicao e a
//!                primeira divergencia (= onde o greedy livre divergiria, pois antes dela as entradas sao iguais).
use king_gguf::{Gguf, Value};
use king_model::forward::{resident_bytes, token_bytes, Mode, Model};
use king_tok::{StreamDecoder, Tokenizer};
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
    let mut model = king_model::MODEL.to_string();
    let (mut ppl, mut chunks) = (None::<String>, 4usize);
    let mut dump_lp = None::<String>;
    let mut bench = None::<usize>;
    let mut mtp_acc = None::<usize>;
    let mut vtest = None::<String>;
    let mut mtp_spec = None::<String>;
    let mut mkdiff = None::<String>;
    let (mut pfcheck, mut pfbench, mut pflen) = (None::<String>, None::<String>, vec![1024usize]);
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--prompt" => prompt = Some(v()?),
            "-n" => n = v()?.parse().map_err(|_| "-n")?,
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--check" => check = Some(v()?),
            "--ppl" => ppl = Some(v()?),
            "--bench" => bench = Some(v()?.parse().map_err(|_| "--bench")?),
            "--vtest" => vtest = Some(v()?),
            "--mtp" => mtp_spec = Some(v()?),
            "--mtp-acc" => mtp_acc = Some(v()?.parse().map_err(|_| "--mtp-acc")?),
            "--dump-lp" => dump_lp = Some(v()?),
            "--chunks" => chunks = v()?.parse().map_err(|_| "--chunks")?,
            "--model" => model = v()?,
            "--mkdiff" => mkdiff = Some(v()?),
            "--pfcheck" => pfcheck = Some(v()?),
            "--pfbench" => pfbench = Some(v()?),
            "--pflen" => pflen = v()?.split(',').map(|x| x.parse().map_err(|_| "--pflen".to_string())).collect::<Result<_, _>>()?,
            // SAFETY: ainda single-thread (nada foi lancado); o Model le QR_KV ao criar os caches.
            "--kv" => unsafe { std::env::set_var("QR_KV", v()?) },
            _ => return Err(format!("argumento desconhecido {k}")),
        }
    }
    let g = Gguf::open(&model).map_err(|e| e.to_string())?;
    let tok = tokenizer(&g)?;

    // pre-voo: pesos + KV (10 camadas, +1 com MTP; f16 2 KiB/token/camada, q4_0 576 B) + estados GDN (2 MiB x 30) + 1.5 GiB de folga
    let kvt = king_model::attn::KvType::from_env()?;
    let n_kv = 10 + (mtp_spec.is_some() || mtp_acc.is_some()) as u64;
    // indexer QSA do King Engine (acima de 2048): pooled f16 [128] a cada 4 posicoes, 10 camadas = 640 B/token
    let qsa = std::env::var("QR_QSA").map_or(true, |v| v != "0") && ctx > 2048 && std::env::var("QR_MK").map_or(true, |v| v != "0");
    let need = resident_bytes(&g) + (ctx as u64) * (n_kv * kvt.token_bytes() as u64 + if qsa { 640 } else { 0 }) + (64 << 20) + (3 << 29);
    let dev = king_cuda::Device::new().map_err(|e| e.to_string())?;
    // 16 = CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT. O King Engine lanca 82 blocos cooperativos (layout da 3090):
    // numa placa maior roda igual, mas usa so 82 SMs.
    let nsm = dev.attr(16).map_err(|e| e.to_string())?;
    eprintln!("GPU {} ({nsm} SMs){}", dev.name().map_err(|e| e.to_string())?,
              if nsm > 82 { "; o King Engine usa 82 deles (layout da 3090)" } else { "" });
    let (free, total) = dev.mem_info().map_err(|e| e.to_string())?;
    eprintln!("VRAM livre {} MiB de {} MiB; precisa de {} MiB (pesos {} MiB + KV {kvt:?}/estado + 1,5 GiB)",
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
        let mut top1: Vec<u32> = vec![];   // QR_TOP1=arquivo: argmax de todas as posicoes (A/B de top-1 entre caminhos)
        let pf = m.prefill_on();
        eprintln!("ppl: {}", if pf { "prefill em lote (QR_PREFILL=0 volta ao token a token)" } else { "token a token" });
        for c in skip..skip + chunks {
            m.reset()?;
            let ch = &toks[c * ctx..(c + 1) * ctx];
            let (mut cn, mut cc) = (0f64, 0usize);
            let mut take = |pos: usize, l: &[f32]| {
                let mx = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let lse = l.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() + mx;
                let v = lse - l[ch[pos + 1] as usize] as f64;
                if let Some(w) = lpw.as_mut() { for &x in l.iter() { w.write_all(&((x as f64 - lse) as f32).to_le_bytes()).ok(); } }
                nll += v; nll2 += v * v; count += 1; cn += v; cc += 1; all.push(v);
            };
            if pf {
                m.prefill(&ch[..ctx - 1], Some(first), &mut |pos, l| {
                    top1.push(l.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32);
                    take(pos, l); Ok(())
                })?;
            } else {
                for (pos, &t) in ch[..ctx - 1].iter().enumerate() {
                    top1.push(m.decode(t)?);
                    if pos >= first { let l = m.logits()?; take(pos, &l); }
                }
            }
            println!("chunk {} PPL = {:.4}  | acumulado {:.4}  ({:.1} s)", c + 1, (cn / cc as f64).exp(), (nll / count as f64).exp(), t0.elapsed().as_secs_f64());
        }
        let (av, av2) = (nll / count as f64, nll2 / count as f64);
        let sd = ((av2 - av * av) / (count as f64 - 1.0)).sqrt();
        println!("Final estimate: PPL = {:.4} +/- {:.5}  ({count} tokens)", av.exp(), sd * av.exp());
        if let Ok(f) = std::env::var("QR_TOP1") { std::fs::write(f, top1.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")).ok(); }
        let nl: Vec<String> = all.iter().map(|v| format!("{v:.5}")).collect();
        std::fs::write("logs/ppl-ours-nll.txt", nl.join("
")).ok();
        return Ok(());
    }

    if let Some(path) = pfbench {
        // velocidade do prefill: `--pflen` tokens do arquivo, uma vez para aquecer e outra medida
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let text: String = text.chars().filter(|&c| c as u32 != 13).collect();
        let all = tok.encode(&text, true);
        for &pflen in &pflen {
        if all.len() < pflen || pflen > ctx { return Err(format!("{} tokens no arquivo, --pflen {pflen}, ctx {ctx}", all.len())); }
        let p = &all[..pflen];
        for run in 0..2 {
            m.reset()?;
            let (id, st) = m.prefill(p, None, &mut |_, _| Ok(()))?;
            println!("prefill {} tokens (T = {}): {:.3} s = {:.1} t/s  workspace {:.1} MiB  argmax {id}{}", st.tokens, st.chunk, st.secs, st.tokens as f64 / st.secs,
                     st.ws_bytes as f64 / 1048576.0, if run == 0 { "  (aquecimento)" } else { "" });
            if run == 1 { for (n, s) in &st.prof { println!("  {n:24} {:8.3} s  {:5.1}%", s, s / st.secs * 100.0); } }
        }
        }
        return Ok(());
    }

    if let Some(path) = pfcheck {
        // equivalencia: `--pflen` tokens do arquivo token a token (decode) e em lote (prefill), mesmo estado inicial;
        // depois `-n` tokens greedy em cada um (decode token a token nos dois).
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let text: String = text.chars().filter(|&c| c as u32 != 13).collect();
        let all = tok.encode(&text, true);
        for &pflen in &pflen {
        if all.len() < pflen || pflen + n > ctx { return Err(format!("{} tokens no arquivo, --pflen {pflen} + -n {n}, ctx {ctx}", all.len())); }
        let p = &all[..pflen];
        let cos = |a: &[f32], b: &[f32]| { let (mut d, mut x, mut y) = (0f64, 0f64, 0f64); for (&u, &v) in a.iter().zip(b) { d += u as f64 * v as f64; x += (u as f64).powi(2); y += (v as f64).powi(2); } d / (x.sqrt() * y.sqrt()).max(1e-300) };
        let mad = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&u, &v)| (u - v).abs()).fold(0f32, f32::max);
        let mut res = vec![];
        // QR_PFCHECK_T=1,4,128: o mesmo prefill com varios T (o primeiro e o token a token)
        let ts: Vec<String> = std::env::var("QR_PFCHECK_T").map(|v| v.split(',').map(String::from).collect()).unwrap_or_else(|_| vec![String::new()]);
        for k in 0..=ts.len() {
            let pf = k > 0;
            // SAFETY: single-thread; QR_PREFILL_T e lido a cada prefill.
            if pf && !ts[k - 1].is_empty() { unsafe { std::env::set_var("QR_PREFILL_T", &ts[k - 1]) } }
            m.reset()?;
            let t0 = Instant::now();
            let next = if pf { m.prefill(p, None, &mut |_, _| Ok(()))?.0 } else { let mut x = 0; for &t in p { x = m.decode(t)?; } x };
            let secs = t0.elapsed().as_secs_f64();
            let (lg, hn, gd) = (m.logits()?, m.hn_host()?, m.gdn_host()?);
            let mut gen_ = vec![next];
            let mut x = next;
            for _ in 1..n { x = m.decode(x)?; gen_.push(x); }
            eprintln!("{}: {pflen} tokens em {secs:.2} s ({:.1} t/s)", if pf { "prefill" } else { "token a token" }, pflen as f64 / secs);
            res.push((next, lg, hn, gd, gen_, secs));
        }
        for k in 1..res.len() {
        let (a, b) = (&res[0], &res[k]);
        let agree = a.4.iter().zip(&b.4).filter(|(x, y)| x == y).count();
        let first = a.4.iter().zip(&b.4).position(|(x, y)| x != y);
        let gconv = a.3.iter().zip(&b.3).map(|(x, y)| cos(&x.0, &y.0)).fold(1f64, f64::min);
        let gs = a.3.iter().zip(&b.3).map(|(x, y)| cos(&x.1, &y.1)).fold(1f64, f64::min);
        let top5 = |l: &[f32]| { let mut ix: Vec<usize> = (0..l.len()).collect(); ix.sort_by(|&i, &j| l[j].partial_cmp(&l[i]).unwrap()); ix.truncate(5); ix };
        println!("pfcheck len {pflen} kv {:?} mk {} T {}: top1 {} vs {} {}; top5 {:?} vs {:?}", king_model::attn::KvType::from_env()?, m.mk_level(), if ts[k - 1].is_empty() { "padrao" } else { &ts[k - 1] }, a.0, b.0, if a.0 == b.0 { "IGUAL" } else { "DIFERENTE" }, top5(&a.1), top5(&b.1));
        println!("  logits cos {:.7} max|d| {:.4}; h final cos {:.7}; GDN conv cos min {:.7}, S cos min {:.7}", cos(&a.1, &b.1), mad(&a.1, &b.1), cos(&a.2, &b.2), gconv, gs);
        println!("  greedy {n}: {agree}/{n} iguais, primeira divergencia {}; velocidade token a token {:.1} t/s, prefill {:.1} t/s",
                 first.map_or("nenhuma".to_string(), |i| i.to_string()), pflen as f64 / a.5, pflen as f64 / b.5);
        }
        }
        return Ok(());
    }

    if let Some(path) = mkdiff {
        // depuracao do King Engine: os primeiros `-n` tokens do arquivo pelos dois caminhos (graph, depois King Engine, mesmo estado
        // inicial), com o cosseno de R depois de cada camada e o argmax de cada posicao.
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let p: Vec<u32> = tok.encode(&text, true).into_iter().take(n).collect();
        // QR_RDUMP=arq: so grava a referencia (R por camada + argmax) do caminho atual, p. ex. QR_SLOW=1, e sai.
        // QR_RREF=arq: usa essa referencia no lugar do graph (o modelo lento nao cabe na VRAM junto com o rapido).
        // Contexto longo: QR_MKD_FROM=k e QR_MKD_EVERY=s guardam R por camada so nas posicoes >= k e nas multiplas de s (cada
        // posicao guardada custa 1,3 MB de RAM); nas outras so o argmax e comparado. Sem elas, todas as posicoes.
        let envn = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let (from, every) = (envn("QR_MKD_FROM").unwrap_or(0), envn("QR_MKD_EVERY").unwrap_or(0));
        let keep = |i: usize| i >= from || (every > 0 && i % every == 0);
        let (mut rs, mut out_ref): (Vec<Vec<Vec<f32>>>, Vec<u32>) = (Vec::new(), Vec::new());
        if let Ok(rf) = std::env::var("QR_RREF") {
            let b = std::fs::read(&rf).map_err(|e| format!("{rf}: {e}"))?;
            // por posicao: argmax e, se keep(i) (mesmos QR_MKD_FROM/EVERY do dump), R das 40 camadas
            let (rec, mut off) = (40 * 8192 * 4, 0usize);
            if b.len() != p.len() * 4 + (0..p.len()).filter(|&i| keep(i)).count() * rec { return Err(format!("{rf}: {} bytes nao batem com {} tokens e QR_MKD_*", b.len(), p.len())); }
            for i in 0..p.len() {
                out_ref.push(u32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                off += 4;
                if !keep(i) { rs.push(Vec::new()); continue; }
                rs.push(b[off..off + rec].chunks_exact(8192 * 4).map(|l| l.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()).collect());
                off += rec;
            }
        } else {
            let dump = std::env::var("QR_RDUMP").ok();
            if dump.is_none() { m.set_mk(false); }
            for (i, &t) in p.iter().enumerate() {
                let mut per = Vec::new();
                if !keep(i) { out_ref.push(m.decode(t)?); rs.push(per); continue; }
                out_ref.push(m.decode_hook(t, &mut |_, s, r| { per.push(king_model::download(s, r, 8192).map_err(|e| e.to_string())?); Ok(()) })?);
                rs.push(per);
            }
            if let Some(d) = dump {
                let mut b = Vec::new();
                for (o, per) in out_ref.iter().zip(&rs) { b.extend(o.to_le_bytes()); for l in per { for x in l { b.extend(x.to_le_bytes()); } } }
                std::fs::write(&d, b).map_err(|e| format!("{d}: {e}"))?;
                println!("referencia de {} tokens gravada em {d}", p.len());
                return Ok(());
            }
            m.reset()?;
        }
        m.set_mk(true);
        let (mut agree, mut worst) = (0usize, vec![(1f64, 0usize); 40]);
        let (mut agree_l, mut n_l, mut csum, mut cn) = (0usize, 0usize, vec![0f64; 40], 0usize);
        for (i, &t) in p.iter().enumerate() {
            let mut cs = Vec::new();
            if rs[i].is_empty() {
                let o = m.decode(t)?;
                if o == out_ref[i] { agree += 1; }
                if i >= 2048 { n_l += 1; if o == out_ref[i] { agree_l += 1; } }
                continue;
            }
            let o = m.decode_hook(t, &mut |il, s, r| {
                let v = king_model::download(s, r, 8192).map_err(|e| e.to_string())?;
                let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                for (x, y) in v.iter().zip(&rs[i][il]) { ab += *x as f64 * *y as f64; aa += *x as f64 * *x as f64; bb += *y as f64 * *y as f64; }
                cs.push(ab / (aa * bb).sqrt());
                Ok(())
            })?;
            if o == out_ref[i] { agree += 1; }
            if i >= 2048 { n_l += 1; if o == out_ref[i] { agree_l += 1; } }
            for (il, c) in cs.iter().enumerate() { if !(*c >= worst[il].0) { worst[il] = (*c, i); } csum[il] += c; }
            cn += 1;
            if i < 4 || o != out_ref[i] {
                println!("pos {i}: argmax mk {o} ref {}  cos por camada: {}", out_ref[i], cs.iter().map(|c| format!("{c:.5}")).collect::<Vec<_>>().join(" "));
            }
        }
        println!("argmax igual em {agree}/{} posicoes; nas posicoes >= 2048: {agree_l}/{n_l}; R comparado em {cn} posicoes", p.len());
        if cn > 0 { println!("cosseno medio por camada: {}", csum.iter().enumerate().map(|(il, c)| format!("{il}:{:.5}", c / cn as f64)).collect::<Vec<_>>().join(" ")); }
        println!("pior cosseno por camada (posicao): {}", worst.iter().enumerate().map(|(il, (c, i))| format!("{il}:{c:.5}@{i}")).collect::<Vec<_>>().join(" "));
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

    if let Some(depths) = mtp_spec {
        // F6b: greedy especulativo (rascunho MTP + verificacao em lote) contra o greedy normal do mesmo runner.
        // `--prompt a.txt,b.txt --mtp 1,2,3`: por prompt, o greedy normal uma vez e cada profundidade; confere token a token.
        let depths: Vec<usize> = depths.split(',').map(|x| x.parse().map_err(|_| "--mtp".to_string())).collect::<Result<_, _>>()?;
        let paths = prompt.ok_or("--prompt FILE[,FILE] obrigatorio")?;
        m.set_mk(false);
        m.enable_mtp()?;
        m.enable_spec()?;
        eprintln!("MTP + buffers de lote: livre {} MiB", m.free_vram()? >> 20);
        let mut all_ok = true;
        for path in paths.split(',') {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let p = tok.encode(&text, true);
            if p.is_empty() || p.len() + n + 8 > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
            // greedy normal (decode_chain, o caminho de 149 t/s)
            m.reset()?;
            let mut next = 0;
            for &t in &p { next = m.decode(t)?; }
            let mut plain = Vec::with_capacity(n);
            let t0 = Instant::now();
            for i in 0..n { plain.push(next); next = m.decode_chain(next, i + 1 < n)?; }
            let pw = t0.elapsed().as_secs_f64();
            let bytes = |pos: usize| token_bytes(&g, pos).map(|r| (r[1].1 as f64, r.iter().map(|x| x.1).sum::<u64>() as f64, r[9].1 as f64 + r[10].1 as f64));
            let (exp_b, tot_b, st_b) = bytes(p.len() + n / 2)?;
            println!("== {path}  prompt {} tokens, {n} gerados", p.len());
            println!("greedy normal: {:.1} t/s  {:.2} ms/token  {:.0} GB/s efetivos ({:.0} MiB/token)", n as f64 / pw, pw / n as f64 * 1e3, tot_b * n as f64 / pw / 1e9, tot_b / 1048576.0);
            println!("{:>5} {:>7} {:>9} {:>10} {:>9} {:>9} {:>7} {:>26} {:>10} {:>14} {:>7}", "n", "t/s", "ms/passo", "tok/passo", "verif ms", "mtp ms", "x", "aceitacao por profundidade", "MiB/passo", "GB/s (cota)", "igual");
            for &d in &depths {
                m.reset()?;
                let (out, st) = m.spec_generate(&p, n, d)?;
                let same = out == plain;
                let first_div = out.iter().zip(&plain).position(|(a, b)| a != b);
                all_ok &= same;
                let t = d + 1;
                // cota superior: pesos densos uma vez, experts / estado / KV por token (os experts de tokens vizinhos se sobrepoem pouco)
                let step_b = (tot_b - exp_b - st_b) + t as f64 * (exp_b + st_b);
                let acc: Vec<String> = (0..d).map(|k| format!("{:.0}%", 100.0 * st.hit[k] as f64 / st.tried[k].max(1) as f64)).collect();
                println!("{:>5} {:>7.1} {:>9.2} {:>10.2} {:>9.2} {:>9.2} {:>7.2} {:>26} {:>10.0} {:>14.0} {:>7}", d, n as f64 / st.total_s, st.total_s / st.steps as f64 * 1e3, st.tokens as f64 / st.steps as f64,
                    st.verify_s / st.steps as f64 * 1e3, st.mtp_s / st.steps as f64 * 1e3, (n as f64 / st.total_s) / (n as f64 / pw), acc.join(" "),
                    step_b / 1048576.0, step_b / (st.verify_s / st.steps as f64) / 1e9, if same { "sim".to_string() } else { format!("NAO @{}", first_div.unwrap_or(0)) });
            }
        }
        println!("{}", if all_ok { "GATE: greedy especulativo == greedy normal em todos os prompts" } else { "GATE FALHOU: saidas diferentes" });
        return if all_ok { Ok(()) } else { Err("saida especulativa diferente da normal".into()) };
    }

    if let Some(path) = vtest {
        // F6b: verify/commit contra o greedy de um token, sem MTP no meio. Para cada T: tokens certos em lote, depois lote com
        // rascunhos errados + commit parcial e continuacao.
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let p = tok.encode(&text, true);
        m.set_mk(false);
        m.enable_spec()?;
        m.reset()?;
        let mut next = 0;
        for &t in &p { next = m.decode(t)?; }
        let mut seq = vec![next];
        for _ in 0..24 { next = m.decode(next)?; seq.push(next); }
        if std::env::var("QR_VBENCH").is_ok() {
            m.reset()?;
            for &x in &p { m.decode(x)?; }
            let toks: Vec<u32> = seq.iter().copied().take(4).collect();
            let only = std::env::var("QR_VBT").ok().and_then(|v| v.parse::<usize>().ok());
            for t in 1..=4usize {
                if only.is_some_and(|o| o != t) { continue; }
                for _ in 0..3 { m.verify(&toks[..t])?; m.commit(t)?; }
                let t0 = Instant::now();
                for _ in 0..40 { m.verify(&toks[..t])?; m.commit(t)?; }
                println!("VBENCH verify T={t}: {:.3} ms", t0.elapsed().as_secs_f64() * 1000.0 / 40.0);
            }
            if only.is_some() { return Ok(()); }
            let t0 = Instant::now();
            let mut nx = seq[0];
            for _ in 0..40 { nx = m.decode(nx)?; }
            println!("VBENCH decode T=1: {:.3} ms", t0.elapsed().as_secs_f64() * 1000.0 / 40.0);
            return Ok(());
        }
        if std::env::var("QR_VDIAG").is_ok() {
            for t in 2..=3usize {
                m.reset()?;
                for &x in &p { m.decode(x)?; }
                let mut lref: Vec<Vec<f32>> = Vec::new(); let mut refr: Vec<Vec<Vec<f32>>> = Vec::new(); // [token][camada]
                for k in 0..t {
                    let mut v = Vec::new();
                    m.decode_hook(seq[k], &mut |_, st, r| { v.push(king_model::download(st, r, 8192).map_err(|e| format!("{e:?}"))?); Ok(()) })?;
                    refr.push(v);
                    lref.push(m.logits()?);
                }
                m.reset()?;
                for &x in &p { m.decode(x)?; }
                m.set_dbg(true);
                m.verify(&seq[0..t])?;
                let d = m.take_dbg();
                let lg = m.dbg_logits(t)?;
                for k in 0..t {
                    let g = &lg[k * 248320..(k + 1) * 248320];
                    let (mut mx, mut am, mut ai) = (0f32, 0f32, 0usize);
                    for (i, (x, y)) in g.iter().zip(&lref[k]).enumerate() { mx = mx.max((x - y).abs()); if *x > am { am = *x; ai = i; } }
                    let ra = lref[k].iter().enumerate().fold((0usize, f32::MIN), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
                    println!("VDIAG T={t} col {k}: logits maxdiff {mx} argmax batch {ai} ref {}", ra.0);
                }
                for k in 0..t {
                    let mut first = None;
                    for il in 0..d.len() {
                        let g = &d[il][k * 8192..(k + 1) * 8192];
                        let mx = g.iter().zip(&refr[k][il]).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                        if mx != 0.0 && first.is_none() { first = Some((il, mx)); }
                    }
                    println!("VDIAG T={t} col {k}: primeira camada diferente {first:?}");
                }
            }
            return Ok(());
        }
        for t in 1..=4usize {
            m.reset()?;
            for &x in &p { m.decode(x)?; }
            let mut i = 0;
            let mut bad = 0;
            while i + t < seq.len() {
                let got = m.verify(&seq[i..i + t])?;
                let ok = got.iter().zip(&seq[i + 1..]).all(|(a, b)| a == b);
                if !ok { bad += 1; println!("T={t} pos {i}: got {got:?} want {:?}", &seq[i + 1..i + 1 + t]); }
                m.commit(t)?;
                i += t;
            }
            println!("T={t} certos: {} lotes ruins", bad);
        }
        for t in 2..=4usize {
            m.reset()?;
            for &x in &p { m.decode(x)?; }
            let mut i = 0;
            let mut bad = 0;
            while i + t < seq.len() {
                // token certo seguido de lixo; so o primeiro e mantido
                let mut toks = vec![seq[i]];
                toks.extend((1..t).map(|k| 1000 + k as u32));
                let got = m.verify(&toks)?;
                if got[0] != seq[i + 1] { bad += 1; println!("T={t} parcial pos {i}: got {} want {}", got[0], seq[i + 1]); }
                m.commit(1)?;
                i += 1;
            }
            println!("T={t} commit parcial: {bad} ruins");
        }
        return Ok(());
    }

    if let Some(depth) = mtp_acc {
        // F6a: aceitacao do rascunho MTP (greedy) contra o proprio greedy do tronco. Fase 1: tronco greedy guardando h_nextn
        // por posicao; fase 2: para cada posicao, passo MTP verdadeiro (h_{q-1}, x_q) e cadeia de `depth` rascunhos.
        use king_model::forward::HSrc;
        let path = prompt.ok_or("--prompt FILE obrigatorio")?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let p = tok.encode(&text, true);
        if p.is_empty() || p.len() + n + depth + 1 > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
        m.set_mk(false);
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
        let first = next; // 1o token gerado (saida do ultimo token do prompt)
        for i in 0..nb {
            let t = Instant::now();
            next = m.decode_chain(next, chain && i + 1 < nb)?;
            per.push(t.elapsed().as_secs_f64() * 1e6);
            ids.push(next);
        }
        std::fs::write("logs/bench-ids.txt", ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")).ok();
        // o mesmo no formato do --check: confere outro caminho (p. ex. QR_MK=0) token a token contra este greedy
        let js = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
        std::fs::write(std::env::var("QR_BENCH_JSON").unwrap_or("logs/bench-greedy.json".into()), format!("{{\"prompt_ids\": [{}], \"generated_ids\": [{}]}}", js(&p), js(&[&[first][..], &ids[..nb - 1]].concat()))).ok();
        let wall = t0.elapsed().as_secs_f64();
        let tm = m.timing.get();
        let us = |a: f64, b: f64| (a - b) / nb as f64 * 1e6;
        per.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = wall / nb as f64 * 1e6;
        println!("caminho: {}  tokens {nb}  prompt {}", if m.mk_level() == 2 { if std::env::var("QR_QSA").is_ok_and(|v| v == "0") { "King Engine (S6: intermediario local, um lancamento por token, atencao densa: QR_QSA=0)" } else { "King Engine (S6: intermediario local, um lancamento por token, QSA acima de 2048)" } } else if m.is_fast() { "rapido (gemv_fast, graph sem QR_NO_GRAPH=1)" } else { "F2 (QR_SLOW=1)" }, p.len());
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
    if m.prefill_on() { next = m.prefill(&p, None, &mut |_, _| Ok(()))?.0; }
    else { for &t in &p { next = m.decode(t)?; } }
    let tp = t0.elapsed().as_secs_f64();
    eprintln!("prompt: {} tokens em {tp:.2} s ({:.1} t/s, {})", p.len(), p.len() as f64 / tp, if m.prefill_on() { "prefill em lote" } else { "token a token" });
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
