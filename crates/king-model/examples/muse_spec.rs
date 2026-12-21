//! Especulativo do Muse Glimmer com o DFlash2: `muse_spec <muse.gguf> <dflash.gguf> <ids>... [-n 512] [-k 15]`. Cada `ids`
//! e um arquivo com a lista de ids do prompt (`[200000, 200022, ...]`, a saida de `llama-tokenize --ids`, o chat template
//! ja aplicado). Para no `eos`/`eot` do GGUF; imprime t/s do decode e a aceitacao como o bench do llama-server.
use king_cuda::Device;
use king_gguf::{Gguf, Value};
use king_model::muse::Muse;
use king_model::muse_df::MuseDraft;
use king_model::muse_spec;
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let mut opt = |k: &str, d: usize| -> Result<usize, String> {
        match a.iter().position(|x| x == k) {
            Some(i) => { let v = a.remove(i + 1).parse().map_err(|e| format!("{k}: {e}"))?; a.remove(i); Ok(v) }
            None => Ok(d),
        }
    };
    let (n, k) = (opt("-n", 512)?, opt("-k", 15)?);
    if a.len() < 3 { return Err("uso: muse_spec <muse.gguf> <dflash.gguf> <ids>... [-n 512] [-k 15]".into()); }
    let dev = Device::new().map_err(|e| e.to_string())?;
    let g = Gguf::open(&a[0]).map_err(|e| e.to_string())?;
    let gd = Gguf::open(&a[1]).map_err(|e| e.to_string())?;
    let stop: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"].iter()
        .filter_map(|k| g.metadata().get(*k).and_then(Value::as_u64)).map(|v| v as u32).collect();
    let t = Instant::now();
    let mut m = Muse::load(&g, &dev, 4096)?;
    let mut d = MuseDraft::load(&gd, &dev, &m)?;
    muse_spec::hook(&mut m, &d)?;
    eprintln!("carga {:.1} s, parada {stop:?}", t.elapsed().as_secs_f64());
    for f in &a[2..] {
        let txt = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
        let ids: Vec<u32> = txt.trim().trim_start_matches('[').trim_end_matches(']').split(',')
            .map(|v| v.trim().parse().map_err(|e| format!("{f}: {e}"))).collect::<Result<_, _>>()?;
        for rep in 0..2 {
            let t = Instant::now();
            let first = muse_spec::prefill(&mut m, &mut d, &ids)?;
            let tp = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (out, st) = muse_spec::generate(&mut m, &mut d, first, ids.len(), n, k, &stop)?;
            let tg = t.elapsed().as_secs_f64();
            if rep == 0 { continue; }   // a primeira passada aquece (alocacoes, cache do driver)
            // MUSE_DUMP=dir: uma linha por rodada (aceitos, ms de propose / verify / commit, conf de cada rascunho)
            if let Ok(dir) = std::env::var("MUSE_DUMP") {
                let stem = std::path::Path::new(f).file_stem().unwrap().to_string_lossy().to_string();
                let mut w = String::new();
                for i in 0..st.rounds() {
                    let c: Vec<String> = st.conf[i].iter().map(|x| format!("{x:.4}")).collect();
                    w += &format!("{} {:.3} {:.3} {:.3} {}\n", st.accepted[i], st.ms[i][0], st.ms[i][1], st.ms[i][2], c.join(" "));
                }
                std::fs::write(format!("{dir}/{stem}.rounds"), w).map_err(|e| e.to_string())?;
            }
            println!("{:10} pp {} tok {:7.1} t/s | tg {} tok {:6.1} t/s | draft {}/{} = {:.0}% | {:.2} por rodada",
                     std::path::Path::new(f).file_stem().unwrap().to_string_lossy(), ids.len(), ids.len() as f64 / tp,
                     out.len(), (out.len() - 1) as f64 / tg, st.n_accepted(), st.n_drafted(),
                     100.0 * st.n_accepted() as f64 / st.n_drafted().max(1) as f64, (out.len() - 1) as f64 / st.rounds().max(1) as f64);
        }
    }
    Ok(())
}
