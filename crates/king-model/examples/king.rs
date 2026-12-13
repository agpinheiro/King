//! Geracao greedy (modo Resident, ~18 GiB de VRAM). NAO rodar com o llama-server no ar.
//! Decode pelo King Engine por padrao (x int8 nas linhas Q8_0; `QR_S6_X8R=0` desliga); `QR_MK=0` usa o CUDA graph.
//!
//! king --prompt FILE [-n 128] [--ctx 4096] [--kv f16|q4_0] [--check golden/greedy1000/greedy.json] [--model GGUF]
//!   --kv: tipo do KV cache (= QR_KV; q4_0 com rotacao de Hadamard, QR_KV_ROT=0 desliga a rotacao).
//!   sem --check: tokeniza o arquivo (tokens especiais literais), roda o prompt token a token, gera N tokens.
//!   --bench N [--prompt FILE]: prompt curto (padrao embutido) e N tokens greedy cronometrados; t/s, us/token, host us e
//!                GB/s efetivos (bytes do GGUF, ver `token_bytes`) contra o teto de 884. QR_BENCH_PF=1: o prompt pelo
//!                prefill em lote (bench numa posicao funda; sem ele o prompt vai token a token).
//!   --vcheck 2,4,8 [-n N]: a verificacao de T colunas (`Model::verify`) contra o greedy T = 1 de N tokens depois do prompt
//!                do --bench: mesmos ids e mesmos bits na entrada da cabeca de cada coluna; V(T) em ms (mediana).
//!   --spec --prompt FILE [-n N]: decodificacao especulativa (`king_model::spec_df`: lookup adaptX e o DFlash2 com
//!                KING_DFLASH2; KING_SPEC_SRC=lookup|dflash|both) contra o greedy T = 1 do mesmo prompt: tokens identicos,
//!                t/s dos dois, aceitacao por fonte. O prompt vai pelo prefill em lote.
//!     com --temp T > 0 [--seeds 7,8,9] [--top-k 40] [--top-p 0.95] [--min-p 0.05] [--penalty 1.0]: amostrado, como o
//!                king-server (sorteio na GPU, um uniforme do splitmix64 por token, penalidade nos ultimos 64). Por semente,
//!                o T = 1 amostrado e o especulativo (sorteio por coluna na verificacao) tem de dar os mesmos n tokens; na
//!                primeira diferenca imprime a distribuicao do T = 1 ali e o uniforme. `--chat off|low|high|xhigh`: o prompt
//!                como o king-server o monta (template com o esforco; do arquivo, a mensagem do usuario entre
//!                `<|im_start|>user` e `<|im_end|>`, ou o arquivo inteiro), os mesmos ids de um pedido ao server.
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
    let mut model = std::env::var("KING_MODEL").ok();
    let (mut ppl, mut chunks) = (None::<String>, 4usize);
    let mut dump_lp = None::<String>;
    let mut bench = None::<usize>;
    let mut vcheck: Vec<usize> = vec![];
    let mut spec = false;
    // --spec amostrado: temperatura, cortes e penalidade (padroes do king-server) e as sementes
    let (mut temp, mut top_k, mut top_p, mut min_p, mut pen) = (0f32, 40usize, 0.95f32, 0.05f32, 1f32);
    let mut seeds: Vec<u64> = vec![7];
    let mut chat = None::<String>;
    let mut mkdiff = None::<String>;
    let (mut pfcheck, mut pfbench, mut pflen, mut pfprefix) = (None::<String>, None::<String>, vec![1024usize], 0usize);
    while let Some(k) = a.next() {
        let mut v = || a.next().ok_or(format!("{k} precisa de valor"));
        match k.as_str() {
            "--prompt" => prompt = Some(v()?),
            "-n" => n = v()?.parse().map_err(|_| "-n")?,
            "--ctx" => ctx = v()?.parse().map_err(|_| "--ctx")?,
            "--check" => check = Some(v()?),
            "--ppl" => ppl = Some(v()?),
            "--bench" => bench = Some(v()?.parse().map_err(|_| "--bench")?),
            "--dump-lp" => dump_lp = Some(v()?),
            "--chunks" => chunks = v()?.parse().map_err(|_| "--chunks")?,
            "--model" => model = Some(v()?),
            "--mkdiff" => mkdiff = Some(v()?),
            "--pfcheck" => pfcheck = Some(v()?),
            "--pfbench" => pfbench = Some(v()?),
            "--spec" => spec = true,
            "--temp" => temp = v()?.parse().map_err(|_| "--temp")?,
            "--top-k" => top_k = v()?.parse().map_err(|_| "--top-k")?,
            "--top-p" => top_p = v()?.parse().map_err(|_| "--top-p")?,
            "--min-p" => min_p = v()?.parse().map_err(|_| "--min-p")?,
            "--penalty" => pen = v()?.parse().map_err(|_| "--penalty")?,
            "--chat" => chat = Some(v()?),
            "--seeds" => seeds = v()?.split(',').map(|x| x.parse().map_err(|_| "--seeds".to_string())).collect::<Result<_, _>>()?,
            "--vcheck" => vcheck = v()?.split(',').map(|x| x.parse().map_err(|_| "--vcheck".to_string())).collect::<Result<_, _>>()?,
            "--pfprefix" => pfprefix = v()?.parse().map_err(|_| "--pfprefix")?,
            "--pflen" => pflen = v()?.split(',').map(|x| x.parse().map_err(|_| "--pflen".to_string())).collect::<Result<_, _>>()?,
            // SAFETY: ainda single-thread (nada foi lancado); o Model le QR_KV ao criar os caches.
            "--kv" => unsafe { std::env::set_var("QR_KV", v()?) },
            _ => return Err(format!("argumento desconhecido {k}")),
        }
    }
    let model = model.ok_or("--model GGUF (o primeiro shard) ou KING_MODEL obrigatorio")?;
    let g = Gguf::open(&model).map_err(|e| format!("{model}: {e}"))?;
    let tok = tokenizer(&g)?;

    // pre-voo: pesos + KV (10 camadas; f16 2 KiB/token/camada, q4_0 576 B) + estados GDN (2 MiB x 30) + a folga minima (KING_MIN_FREE_MIB)
    let kvt = king_model::attn::KvType::from_env()?;
    let n_kv = 10u64;
    // indexer QSA do King Engine (acima de 2048): pooled f16 [128] a cada 4 posicoes, 10 camadas = 640 B/token
    let qsa = std::env::var("QR_QSA").map_or(true, |v| v != "0") && ctx > 2048 && std::env::var("QR_MK").map_or(true, |v| v != "0");
    let need = resident_bytes(&g) + (ctx as u64) * (n_kv * kvt.token_bytes() as u64 + if qsa { 640 } else { 0 }) + (64 << 20) + king_model::min_free() as u64;
    let dev = king_cuda::Device::new().map_err(|e| e.to_string())?;
    // O King Engine lanca um bloco cooperativo por SM (QR_S6_NSM usa menos); o layout sai na carga ("King Engine (S6): ...").
    let nsm = dev.attr(king_cuda::ATTR_SM_COUNT).map_err(|e| e.to_string())?;
    eprintln!("GPU {} ({nsm} SMs)", dev.name().map_err(|e| e.to_string())?);
    let (free, total) = dev.mem_info().map_err(|e| e.to_string())?;
    eprintln!("VRAM livre {} MiB de {} MiB; precisa de {} MiB (pesos {} MiB + KV {kvt:?}/estado + {} MiB de folga)",
        free >> 20, total >> 20, need >> 20, resident_bytes(&g) >> 20, king_model::min_free() >> 20);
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
        // velocidade do prefill: `--pflen` tokens do arquivo, uma vez para aquecer e outra medida. `--pfprefix N`: como numa
        // sessao, os N primeiros tokens entram antes (fora da medida) e o prefill medido e o dos `--pflen` seguintes.
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let text: String = text.chars().filter(|&c| c as u32 != 13).collect();
        let all = tok.encode(&text, true);
        for &pflen in &pflen {
        if all.len() < pfprefix + pflen || pfprefix + pflen > ctx { return Err(format!("{} tokens no arquivo, --pfprefix {pfprefix} + --pflen {pflen}, ctx {ctx}", all.len())); }
        let p = &all[pfprefix..pfprefix + pflen];
        for run in 0..2 {
            m.reset()?;
            if pfprefix > 0 { m.prefill(&all[..pfprefix], None, &mut |_, _| Ok(()))?; }
            let (id, st) = m.prefill(p, None, &mut |_, _| Ok(()))?;
            println!("prefill {} tokens (T = {}): {:.3} s = {:.1} t/s  workspace {:.1} MiB  host {:.1} ms  argmax {id}{}", st.tokens, st.chunk, st.secs, st.tokens as f64 / st.secs,
                     st.ws_bytes as f64 / 1048576.0, st.host * 1e3, if run == 0 { "  (aquecimento)" } else { "" });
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
        // QR_PFCHECK_T=1,4,128: o mesmo prefill com varios T (o primeiro e o token a token). Um item VAR=valor (p. ex.
        // QR_PF_GDN=0) troca essa variavel no lugar do T; do segundo item em diante a comparacao e tambem contra o primeiro.
        let ts: Vec<String> = std::env::var("QR_PFCHECK_T").map(|v| v.split(',').map(String::from).collect()).unwrap_or_else(|_| vec![String::new()]);
        for k in 0..=ts.len() {
            let pf = k > 0;
            // SAFETY: single-thread; as variaveis do prefill sao lidas a cada prefill (o T vai direto ao modelo).
            if pf && !ts[k - 1].is_empty() {
                match ts[k - 1].split_once('=') {
                    Some((var, val)) => unsafe { std::env::set_var(var, val) },
                    None => m.set_prefill_t(ts[k - 1].parse().map_err(|_| format!("QR_PFCHECK_T: {}", ts[k - 1]))?),
                }
            }
            m.reset()?;
            let t0 = Instant::now();
            let next = if pf { m.prefill(p, None, &mut |_, _| Ok(()))?.0 } else { let mut x = 0; for &t in p { x = m.decode(t)?; } x };
            let secs = t0.elapsed().as_secs_f64();
            let (lg, gd) = (m.logits()?, m.gdn_host()?);
            let mut gen_ = vec![next];
            let mut x = next;
            for _ in 1..n { x = m.decode(x)?; gen_.push(x); }
            eprintln!("{}: {pflen} tokens em {secs:.2} s ({:.1} t/s)", if pf { "prefill" } else { "token a token" }, pflen as f64 / secs);
            res.push((next, lg, gd, gen_, secs));
        }
        for (r, k) in (1..res.len()).map(|k| (0, k)).chain((2..res.len()).map(|k| (1, k))) {
        let (a, b) = (&res[r], &res[k]);
        let agree = a.3.iter().zip(&b.3).filter(|(x, y)| x == y).count();
        let first = a.3.iter().zip(&b.3).position(|(x, y)| x != y);
        let gconv = a.2.iter().zip(&b.2).map(|(x, y)| cos(&x.0, &y.0)).fold(1f64, f64::min);
        let gs = a.2.iter().zip(&b.2).map(|(x, y)| cos(&x.1, &y.1)).fold(1f64, f64::min);
        // erro relativo do estado S: max |d| / max |S| por camada, o pior das camadas GDN
        let grel = a.2.iter().zip(&b.2).map(|(x, y)| mad(&x.1, &y.1) / x.1.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30)).fold(0f32, f32::max);
        let top5 = |l: &[f32]| { let mut ix: Vec<usize> = (0..l.len()).collect(); ix.sort_by(|&i, &j| l[j].partial_cmp(&l[i]).unwrap()); ix.truncate(5); ix };
        println!("pfcheck len {pflen} kv {:?} mk {} T {}{}: top1 {} vs {} {}; top5 {:?} vs {:?}", king_model::attn::KvType::from_env()?, m.mk_level(), if ts[k - 1].is_empty() { "padrao" } else { &ts[k - 1] },
                 if r == 0 { String::new() } else { format!(" contra {}", ts[0]) }, a.0, b.0, if a.0 == b.0 { "IGUAL" } else { "DIFERENTE" }, top5(&a.1), top5(&b.1));
        println!("  logits cos {:.7} max|d| {:.4}; GDN conv cos min {:.7}, S cos min {:.7}, S erro rel max {:.2e}", cos(&a.1, &b.1), mad(&a.1, &b.1), gconv, gs, grel);
        println!("  greedy {n}: {agree}/{n} iguais, primeira divergencia {}; velocidade token a token {:.1} t/s, prefill {:.1} t/s",
                 first.map_or("nenhuma".to_string(), |i| i.to_string()), pflen as f64 / a.4, pflen as f64 / b.4);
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
            if dump.is_none() { m.set_mk(false)?; }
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
        m.set_mk(true)?;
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
        if let Some(&t) = vcheck.first() {
            // --check com --vcheck T: teacher-forcing do golden em blocos de T pela verificacao (`Model::verify` + commit da
            // parte aceita; a coluna j compara com o golden). Cada posicao conta uma vez: a coluna da primeira troca de
            // argmax em relacao ao golden termina o bloco.
            m.reset()?;
            let first = if m.prefill_on() { m.prefill(&p, None, &mut |_, _| Ok(()))?.0 } else { let mut x = 0; for &t in &p { x = m.decode(t)?; } x };
            let (mut agree, mut i, mut blocks) = (usize::from(first == gen_[0]), 0usize, 0usize);
            let t0 = Instant::now();
            while i + t < gen_.len() {
                let (idv, a) = m.verify(&gen_[i..i + t], None)?;
                m.spec_commit(a)?;
                for j in 0..=a { if idv[j] as u32 == gen_[i + j + 1] { agree += 1; } }
                i += a + 1;
                blocks += 1;
            }
            println!("golden por verificacao T={t}: top-1 igual em {agree}/{} posicoes ({blocks} blocos, {:.1} s)", i + 1, t0.elapsed().as_secs_f64());
            return Ok(());
        }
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

    if !vcheck.is_empty() {
        // verificacao de T colunas (fase 1 do MTP): o greedy T = 1 de -n tokens depois do prompt do --bench, com a entrada da
        // cabeca de cada passo; depois, para cada T de --vcheck, os mesmos tokens em blocos de T (teacher-forcing) pelo
        // `verify`: ids e entradas da cabeca tem de ser os mesmos bits. Tempo: mediana por lancamento, V(T) em ms.
        let text = match &prompt { Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, None => "Write a short story about a lighthouse keeper who finds a message in a bottle.".into() };
        let p = tok.encode(&text, true);
        // o prompt pelo prefill em blocos quando ha (um prompt fundo passo a passo levaria minutos por T)
        let pre = |m: &mut Model| -> Result<u32, String> {
            m.reset()?;
            if m.prefill_on() { Ok(m.prefill(&p, None, &mut |_, _| Ok(()))?.0) } else { let mut x = 0; for &t in &p { x = m.decode(t)?; } Ok(x) }
        };
        let first = pre(&mut m)?;
        let (mut fed, mut out, mut hin, mut per) = (vec![first], vec![], vec![], vec![]);
        // QR_VDUMP=1: acumuladores das 8 primeiras posicoes, e no primeiro bloco de cada T a primeira regiao diferente por coluna
        let vdump = std::env::var("QR_VDUMP").is_ok_and(|v| v == "1");
        let mut accs = vec![];
        // fidelidade (Fase 1e): o top-8 dos logits inteiros (cabeca cheia) de cada passo T = 1, contra os da coluna
        let top8 = |l: &[f32]| -> Vec<(u32, f32)> {
            let mut t: Vec<(u32, f32)> = Vec::with_capacity(9);
            for (i, &v) in l.iter().enumerate() {
                if t.len() < 8 || v > t[7].1 { let p = t.partition_point(|x| x.1 >= v); t.insert(p, (i as u32, v)); t.truncate(8); }
            }
            t
        };
        let mut tops = vec![];
        for i in 0..n {
            let t = Instant::now();
            let x = m.decode(fed[i])?;
            per.push(t.elapsed().as_secs_f64() * 1e3);
            hin.push(m.head_in(0)?);
            tops.push(top8(&m.logits()?));
            if vdump && i < 8 { accs.push(m.acc_col(0)?); }
            out.push(x);
            fed.push(x);
        }
        let exact = m.verify_exact();
        // empate: abaixo disso de distancia entre o 1o e o 2o logit do T = 1, trocar o argmax e diferenca de arredondamento
        let eps: f32 = std::env::var("QR_VEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05);
        let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        let v1 = med(&mut per);
        println!("T=1: {n} passos, mediana {v1:.3} ms ({:.1} t/s)", 1e3 / v1);
        let mut res = vec![];
        for &t in &vcheck {
            let first2 = pre(&mut m)?;
            if first2 != first { return Err(format!("T={t}: o prompt deu {first2}, antes {first}")); }
            let (mut bad_id, mut bad_h, mut per) = (0usize, 0usize, vec![]);
            let mut first_bad = None;
            // fidelidade: |dif| dos logits no top-8 do T = 1 (max por posicao), argmax dos logits inteiros, trocas e o gap delas
            let (mut dmax, mut dsum, mut dn, mut np, mut full_bad) = (vec![], 0f64, 0usize, 0usize, 0usize);
            let mut miss: Vec<(usize, f32, f32)> = vec![];   // (posicao, gap top1 - top2 do T = 1, gap T = 1 entre os dois ids)
            let mut i = 0;
            // QR_VREJ=1: o ultimo rascunho de cada bloco errado de proposito: a = T - 2 e o commit desfaz a coluna T - 1.
            // QR_VREJ=2: o primeiro: a = 0 e o commit desfaz as colunas 1 .. T - 1 (o anel do QSA passa por cima das aceitas)
            let rej: usize = std::env::var("QR_VREJ").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(2);
            let mut bad_a = 0usize;
            while i + t <= n {
                let mut blk = fed[i..i + t].to_vec();
                match rej { 1 => blk[t - 1] ^= 1, 2 => blk[1] ^= 1, _ => {} }
                let tt = Instant::now();
                let (ids, a) = m.verify(&blk, None)?;
                m.spec_commit(a)?;   // o commit roda junto com o proximo lancamento (entra no tempo dele)
                per.push(tt.elapsed().as_secs_f64() * 1e3);
                let ids: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
                // sem bit a bit, a aceitacao para antes numa troca de argmax (contada abaixo, com o gap dela)
                let ea = [t - 1, t - 2, 0][rej];
                if a != ea && (exact || a > ea || ids[a] == out[i + a]) { bad_a += 1; }
                for j in 0..=a {
                    if vdump && i == 0 { println!("  T={t} coluna {j}: {}", Model::acc_first_diff(&m.acc_col(j)?, &accs[j]).unwrap_or("igual".into())); }
                    let h = m.head_in(j)?;
                    let hb = h.iter().zip(&hin[i + j]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    if ids[j] != out[i + j] { bad_id += 1; }
                    if hb > 0 { bad_h += 1; }
                    let lv = m.logits_col(j)?;
                    let tp = &tops[i + j];
                    let mut mx = 0f32;
                    for &(id, v) in tp { let d = (lv[id as usize] - v).abs(); mx = mx.max(d); dsum += d as f64; dn += 1; }
                    dmax.push(mx); np += 1;
                    let am = lv.iter().enumerate().fold((0usize, f32::MIN), |b, (k, &v)| if v > b.1 { (k, v) } else { b }).0 as u32;
                    if am != tp[0].0 { full_bad += 1; }
                    if ids[j] != out[i + j] {
                        let g2 = tp[0].1 - tp[1].1;
                        let gx = tp.iter().find(|x| x.0 == ids[j]).map_or(f32::INFINITY, |x| tp[0].1 - x.1);
                        miss.push((i + j, g2, gx));
                    }
                    if (hb > 0 || ids[j] != out[i + j]) && first_bad.is_none() { first_bad = Some((i + j, hb, ids[j], out[i + j])); }
                }
                i += a + 1;
            }
            let vt = med(&mut per);
            let prof = m.vpath_prof();   // QR_VPATH=1 QR_PF_PROF=1: ms por lancamento em cada etapa (com sync entre elas)
            if prof.iter().any(|x| x.1 > 0.0) {
                println!("  etapas T={t} (ms/lancamento, com sync): {}", prof.iter().map(|(c, s)| format!("{c} {:.3}", s * 1e3 / per.len() as f64)).collect::<Vec<_>>().join(", "));
            }
            println!("T={t}: {} lancamentos, V({t}) mediana {vt:.3} ms = {:.2} x T=1; ids diferentes {bad_id}, entradas da cabeca diferentes {bad_h} de {i}{}{}", per.len(), vt / v1,
                     if bad_a > 0 { format!("; aceitacao errada em {bad_a} blocos") } else { String::new() },
                     first_bad.map_or(String::new(), |(p, hb, a, b)| format!("; primeira na posicao {p} ({hb} de 2048 floats, id {a} contra {b})")));
            dmax.sort_by(f32::total_cmp);
            let q = |f: f64| dmax.get(((dmax.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
            let fora = miss.iter().filter(|x| x.2 >= eps).count();
            println!("  fidelidade T={t}: {np} posicoes; argmax igual {}/{np} ({:.3}%), dos logits inteiros {}/{np}; |dif| no top-8 do T=1: media {:.4}, max por posicao p50 {:.4} p99 {:.4} max {:.4}",
                     np - bad_id, 100.0 * (np - bad_id) as f64 / np.max(1) as f64, np - full_bad, dsum / dn.max(1) as f64, q(0.5), q(0.99), q(1.0));
            if !miss.is_empty() {
                let mut g: Vec<f32> = miss.iter().map(|x| x.2).collect(); g.sort_by(f32::total_cmp);
                println!("  trocas de argmax: {} (gap no T=1 entre os dois ids: {}; {fora} com gap >= {eps}); primeiras: {}", miss.len(),
                         g.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "),
                         miss.iter().take(8).map(|(p, g2, gx)| format!("pos {p} gap12 {g2:.3} gap {gx:.3}")).collect::<Vec<_>>().join(", "));
            }
            res.push((t, vt, if exact { bad_id + bad_h + bad_a } else { bad_a + fora }));
        }
        println!("V(T) ms: {}", res.iter().map(|(t, v, _)| format!("V({t}) {v:.3}")).collect::<Vec<_>>().join("  "));
        if res.iter().any(|r| r.2 > 0) { return Err(if exact { "verificacao diferente do passo T = 1".into() } else { format!("verificacao: troca de argmax fora do empate (gap >= {eps}) ou aceitacao errada") }); }
        return Ok(());
    }

    if spec && (temp > 0.0 || pen != 1.0) {
        // amostrado: por semente, o T = 1 (decode_sample) e o especulativo com o sorteio de cada coluna na verificacao, o
        // uniforme e a penalidade de cada token como no king-server (main.rs: rng.clone() para as colunas, um rng.f64() por
        // token que sai do bloco). A politica e o DFlash2 seguem de uma semente para a outra, como entre pedidos do server.
        use king_model::sampler::{GpuSample, Rng};
        let path = prompt.as_ref().ok_or("--spec precisa de --prompt FILE")?;
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let p = match chat.as_deref() {
            None => tok.encode(&text, true),
            Some(e) => {
                use king_tok::{Effort, Message, Role};
                let eff = match e { "off" => Effort::Off, "low" => Effort::Low, "high" => Effort::High, "xhigh" => Effort::XHigh, _ => return Err(format!("--chat {e}")) };
                let user = text.split("<|im_start|>user
").nth(1).and_then(|t| t.split("<|im_end|>").next()).unwrap_or(&text);
                tok.encode_prompt(&king_tok::format_chat(&[Message::new(Role::User, user)], &[], eff, true))
            }
        };
        if p.is_empty() || p.len() + n + 8 > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
        let dfl = king_model::spec_df::Dfl::load(&mut m, &model)?;
        let mut sp = king_model::spec_df::Spec::new(dfl)?;
        eprintln!("prompt {} tokens; fontes: {:?}; T {temp} top_k {top_k} top_p {top_p} min_p {min_p} penalidade {pen}; sementes {seeds:?}", p.len(), sp.mode);
        // KING_SPEC_IDS=ARQ: uma linha JSON por semente com os ids do T = 1 e do especulativo (para comparar com o server)
        let mut dump = std::env::var("KING_SPEC_IDS").ok().map(|f| std::fs::File::create(&f).map_err(|e| format!("{f}: {e}"))).transpose()?;
        let pre = |m: &mut Model, sp: &mut king_model::spec_df::Spec| -> Result<(), String> {
            m.reset()?;
            sp.rewind(m, 0)?;
            if m.prefill_on() { m.prefill(&p, None, &mut |_, _| Ok(()))?; } else { for &t in &p { m.decode(t)?; } }
            Ok(())
        };
        // os ids penalizados: os ultimos 64 de `h`, sem repeticao (sample.rs: penalty_ids)
        let pids = |h: &[u32]| -> Vec<u32> {
            if pen == 1.0 { return vec![]; }
            let mut s = h[h.len().saturating_sub(64)..].to_vec(); s.sort_unstable(); s.dedup(); s
        };
        let sc = (temp, top_k, top_p, min_p, pen);
        let fb = |x: Option<u32>| x.ok_or_else(|| "candidatos demais para o sorteio na GPU (use --top-k)".to_string());
        let mut bad = vec![];
        for &seed in &seeds {
            pre(&mut m, &mut sp)?;
            let mut rng = Rng::new(seed);
            let mut next = fb(m.sample_logits(&gsamp(&(pids(&p), rng.f64()), sc))?)?;
            let (t0, mut hist, mut base) = (Instant::now(), p.clone(), Vec::with_capacity(n));
            for i in 0..n {
                base.push(next); hist.push(next);
                if i + 1 < n { next = fb(m.decode_sample(next, &gsamp(&(pids(&hist), rng.f64()), sc))?)?; }
            }
            let t1 = t0.elapsed().as_secs_f64();
            pre(&mut m, &mut sp)?;
            let mut rng = Rng::new(seed);
            let mut next = fb(m.sample_logits(&gsamp(&(pids(&p), rng.f64()), sc))?)?;
            let (t0, mut hist, mut out, mut vs) = (Instant::now(), p.clone(), Vec::with_capacity(n + 8), 0usize);
            while out.len() < n {
                out.push(next); hist.push(next);
                if out.len() >= n { break; }
                let plan = sp.plan(&m, &hist, n - out.len())?;
                if plan.draft.is_empty() {
                    next = fb(m.decode_sample(next, &gsamp(&(pids(&hist), rng.f64()), sc))?)?;
                    sp.learn(&plan, 0);
                    continue;
                }
                let blk: Vec<u32> = [&[next][..], &plan.draft[..]].concat();
                // coluna j: penalidade sobre hist + d1 .. dj e o j-esimo uniforme de uma copia do gerador
                let mut rr = rng.clone();
                let g: Vec<(Vec<u32>, f64)> = (0..blk.len()).map(|j| (pids(&[&hist[..], &plan.draft[..j]].concat()), rr.f64())).collect();
                let g: Vec<GpuSample> = g.iter().map(|x| gsamp(x, sc)).collect();
                let (ids, a) = sp.verify(&mut m, &blk, Some(&g))?;
                m.spec_commit(a)?;
                vs += 1;
                if ids[..=a].iter().any(|&x| x < 0) { return Err("candidatos demais para o sorteio na GPU (use --top-k)".into()); }
                for &x in &ids[..a] { out.push(x as u32); hist.push(x as u32); rng.f64(); }
                next = ids[a] as u32;
                rng.f64();
                sp.learn(&plan, a);
            }
            let t2 = t0.elapsed().as_secs_f64();
            out.truncate(n);
            if let Some(f) = dump.as_mut() { writeln!(f, "{{\"seed\": {seed}, \"base\": {base:?}, \"out\": {out:?}}}").map_err(|e| e.to_string())?; }
            println!("semente {seed}: T=1 {:.1} t/s; especulativo {:.1} t/s ({:.2}x), {vs} verificacoes", n as f64 / t1, n as f64 / t2, t1 / t2);
            let Some(i) = base.iter().zip(&out).position(|(a, b)| a != b) else { println!("  tokens identicos ao T = 1 ({n})"); continue };
            // a distribuicao do T = 1 no token i (refeito ate la, cabeca cheia) e o uniforme dele
            pre(&mut m, &mut sp)?;
            if i > 0 { m.sample_logits(&gsamp(&(pids(&p), 0.0), sc))?; }
            for k in 0..i.saturating_sub(1) { m.decode(base[k])?; }
            if i > 0 { m.decode(base[i - 1])?; }
            let mut l = m.logits()?;
            let mut r = Rng::new(seed);
            for _ in 0..i { r.f64(); }
            let u = r.f64();
            for &t in &pids(&hist[..p.len() + i]) { let v = &mut l[t as usize]; *v = if *v > 0.0 { *v / pen } else { *v * pen }; }
            let d = host_dist(&l, temp, top_k, top_p, min_p);
            let pick = |m: usize| { let tot: f64 = d[..m].iter().map(|x| x.1).sum(); let mut acc = 0.0; d[..m].iter().find(|x| { acc += x.1; acc > u * tot }).map_or(d[m - 1].0, |x| x.0) };
            println!("  primeira diferenca no token {i} de {n}: especulativo {} contra T = 1 {}; u = {u:.6}; T = 1 ali (id, p): {}", out[i], base[i],
                     d.iter().take(8).map(|x| format!("{} {:.4}", x.0, x.1)).collect::<Vec<_>>().join(", "));
            if pick(d.len()) != base[i] { println!("  (o sorteio do host com a cabeca cheia da {}: o T = 1 refeito nao confere)", pick(d.len())); }
            let pre_m: Vec<usize> = (1..d.len()).filter(|&m| pick(m) == out[i]).collect();
            if !pre_m.is_empty() { println!("  o id do especulativo e o sorteio sobre os {} primeiros candidatos (de {}): faltaram candidatos na coluna", pre_m[0], d.len()); }
            bad.push((seed, i));
        }
        println!("{}", sp.pol.summary());
        if !bad.is_empty() { return Err(format!("especulativo amostrado diferente do T = 1 (semente, token): {bad:?}")); }
        println!("amostrado: tokens identicos ao T = 1 em {} sementes x {n} tokens", seeds.len());
        return Ok(());
    }

    if spec {
        // greedy T = 1 e depois o mesmo prompt com a politica (lookup adaptX e/ou DFlash2, KING_SPEC_SRC): os mesmos n
        // tokens, t/s de cada um. O DFlash2 (KING_DFLASH2) carrega antes do T = 1: o gancho fica ligado nos dois.
        let path = prompt.as_ref().ok_or("--spec precisa de --prompt FILE")?;
        let p = tok.encode(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?, true);
        if p.is_empty() || p.len() + n + 8 > ctx { return Err(format!("prompt {} + n {n} nao cabe em ctx {ctx}", p.len())); }
        let dfl = king_model::spec_df::Dfl::load(&mut m, &model)?;
        let mut sp = king_model::spec_df::Spec::new(dfl)?;
        eprintln!("fontes: {:?}{}", sp.mode, if sp.pol.d_force { " (DFlash2 forcado)" } else { "" });
        let pre = |m: &mut Model, sp: &mut king_model::spec_df::Spec| -> Result<u32, String> {
            m.reset()?;
            sp.rewind(m, 0)?;
            if m.prefill_on() { Ok(m.prefill(&p, None, &mut |_, _| Ok(()))?.0) } else { let mut x = 0; for &t in &p { x = m.decode(t)?; } Ok(x) }
        };
        let mut next = pre(&mut m, &mut sp)?;
        let t0 = Instant::now();
        let mut base = Vec::with_capacity(n);
        for i in 0..n { base.push(next); if i + 1 < n { next = m.decode_chain(next, i + 2 < n)?; } }
        let t1 = t0.elapsed().as_secs_f64();
        next = pre(&mut m, &mut sp)?;
        let (t0, mut hist, mut out) = (Instant::now(), p.clone(), Vec::with_capacity(n + 8));
        let mut vs = 0usize;
        while out.len() < n {
            out.push(next); hist.push(next);
            if out.len() >= n { break; }
            let plan = sp.plan(&m, &hist, n - out.len())?;
            if plan.draft.is_empty() { next = m.decode(next)?; sp.learn(&plan, 0); continue; }
            let blk: Vec<u32> = [&[next][..], &plan.draft[..]].concat();
            let (ids, a) = sp.verify(&mut m, &blk, None)?;
            m.spec_commit(a)?;
            vs += 1;
            for &x in &ids[..a] { out.push(x as u32); hist.push(x as u32); }
            next = ids[a] as u32;
            sp.learn(&plan, a);
        }
        let t2 = t0.elapsed().as_secs_f64();
        out.truncate(n);
        let d = base.iter().zip(&out).position(|(a, b)| a != b);
        println!("prompt {} tokens; T=1: {n} tokens em {t1:.3} s ({:.1} t/s); especulativo: {:.3} s ({:.1} t/s, {:.2}x), {vs} verificacoes",
                 p.len(), n as f64 / t1, t2, n as f64 / t2, t1 / t2);
        println!("{}", sp.pol.summary());
        if let Some(d) = &sp.dfl { println!("DFlash2: {} MiB de VRAM, {} MiB livres; custo medio {:.2} ms/rascunho", d.vram >> 20, d.free >> 20, sp.pol.d_cost); }
        match d {
            None => println!("tokens identicos ao T = 1 ({n})"),
            Some(i) if m.verify_exact() => return Err(format!("especulativo diferente do T = 1 no token {i}: {} contra {}", out[i], base[i])),
            Some(i) => {
                // sem bit a bit: a primeira divergencia tem de ser um empate. Os logits do T = 1 naquele passo (refeito ate la)
                let same = base.iter().zip(&out).filter(|(a, b)| a == b).count();
                let mut x = pre(&mut m, &mut sp)?;
                for k in 0..i { x = m.decode(base[k])?; }
                if x != base[i] { return Err(format!("T = 1 refeito deu {x} no token {i}, antes {}", base[i])); }
                let l = m.logits()?;
                let mut v: Vec<f32> = l.clone(); v.sort_by(|a, b| b.total_cmp(a));
                let (g12, gx) = (v[0] - v[1], l[base[i] as usize] - l[out[i] as usize]);
                println!("primeira divergencia no token {i} de {n} ({} contra {}): gap no T = 1 entre os dois {gx:.4} (1o - 2o {g12:.4}); {same}/{n} posicoes iguais ({:.1}%)",
                         out[i], base[i], 100.0 * same as f64 / n as f64);
            }
        }
        return Ok(());
    }

    if let Some(nb) = bench {
        let text = match &prompt { Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, None => "Write a short story about a lighthouse keeper who finds a message in a bottle.".into() };
        let p = tok.encode(&text, true);
        if p.is_empty() || p.len() + nb > ctx { return Err(format!("prompt {} + bench {nb} nao cabe em ctx {ctx}", p.len())); }
        let mut next = 0;
        // QR_BENCH_PF=1: o prompt pelo prefill em lote (bench numa posicao funda sem decodificar o prompt token a token)
        if std::env::var("QR_BENCH_PF").is_ok_and(|v| v == "1") && m.prefill_on() { next = m.prefill(&p, None, &mut |_, _| Ok(()))?.0; }
        else { for &t in &p { next = m.decode(t)?; } } // aquece (o 1o token captura o graph)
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
        println!("host por token: prep (antes do lancamento) {:.1} us, lancamento {:.1} us (linhas PLE com o kernel rodando {:.1}), espera do id {:.1} us", us(tm.prep, tm0.prep), us(tm.launch, tm0.launch), us(tm.ple, tm0.ple), us(tm.wait, tm0.wait));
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

/// O sorteio de um token do `--spec` amostrado: (ids penalizados, uniforme) e (T, top_k, top_p, min_p, penalidade).
fn gsamp(g: &(Vec<u32>, f64), p: (f32, usize, f32, f32, f32)) -> king_model::sampler::GpuSample<'_> {
    king_model::sampler::GpuSample { temperature: p.0, top_k: p.1, top_p: p.2, min_p: p.3, penalty: p.4, pen_ids: &g.0, u: g.1 }
}

/// A distribuicao final do sampling do host (sample.rs: corte de 25 T, top-k, softmax, min-p, top-p), (id, p) em ordem
/// decrescente. So para o diagnostico do `--spec` amostrado.
fn host_dist(l: &[f32], t: f32, top_k: usize, top_p: f32, min_p: f32) -> Vec<(u32, f64)> {
    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut c: Vec<(u32, f32)> = l.iter().enumerate().filter(|x| *x.1 >= mx - 25.0 * t).map(|(i, &v)| (i as u32, (v - mx) / t)).collect();
    c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if top_k > 0 && c.len() > top_k { c.truncate(top_k); }
    let e: Vec<f64> = c.iter().map(|x| (x.1 as f64).exp() as f32 as f64).collect();
    let sum: f64 = e.iter().sum();
    let mut keep = if min_p > 0.0 { e.iter().filter(|&&x| x >= min_p as f64).count().max(1) } else { e.len() };
    if top_p < 1.0 { let mut acc = 0.0; if let Some(k) = e.iter().position(|&x| { acc += x; acc >= top_p as f64 * sum }) { keep = keep.min(k + 1); } }
    let tot: f64 = e[..keep].iter().sum();
    c[..keep].iter().zip(&e).map(|(x, &v)| (x.0, v / tot)).collect()
}
