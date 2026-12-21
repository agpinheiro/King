//! Decode do Muse Glimmer pelo CUDA graph: `muse_bench <gguf> [tokens=128] [ctx=4096] [pp=0]`. Prompt fixo (BOS + alguns
//! ids), depois greedy; imprime t/s do decode. Para o nsys: `--cuda-graph-trace=node`. `pp` > 0: antes, 3 prefills de pp
//! tokens (o prompt repetido) na posicao 0, t/s de cada (chunk em QR_MUSE_CHUNK). `QR_MUSE_VB=1,2,4,8,16`: depois do
//! decode, o tempo do `verify` de cada tamanho (media de 10, sem commit; QR_MUSE_VALT=1: tambem alternados).
use king_cuda::Device;
use king_gguf::Gguf;
use king_model::muse::Muse;
use std::time::Instant;

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let path = a.get(1).ok_or("uso: muse_bench <gguf> [tokens] [ctx]")?;
    let n: usize = a.get(2).map_or(Ok(128), |v| v.parse()).map_err(|e| format!("tokens: {e}"))?;
    let ctx: usize = a.get(3).map_or(Ok(4096), |v| v.parse()).map_err(|e| format!("ctx: {e}"))?;
    let pp: usize = a.get(4).map_or(Ok(0), |v| v.parse()).map_err(|e| format!("pp: {e}"))?;
    let dev = Device::new().map_err(|e| e.to_string())?;
    let g = Gguf::open(path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let mut m = Muse::load(&g, &dev, ctx)?;
    eprintln!("carga {:.1} s", t.elapsed().as_secs_f64());
    let prompt = [200000u32, 200022, 1556, 200023, 3668, 373, 290, 7963, 323, 11698];
    if pp > 0 {
        let ids: Vec<u32> = prompt.iter().cycle().take(pp).copied().collect();
        for _ in 0..3 {
            let t = Instant::now();
            m.prefill(&ids, 0, None)?;
            let s = t.elapsed().as_secs_f64();
            println!("prefill {pp} tokens (chunk {}): {:.1} ms, {:.0} t/s", m.chunk, s * 1e3, pp as f64 / s);
        }
    }
    let mut tok = 0;
    for (p, &x) in prompt.iter().enumerate() { tok = m.step(x, p)?; }
    let t = Instant::now();
    for i in 0..n { tok = m.step(tok, prompt.len() + i)?; }
    let s = t.elapsed().as_secs_f64();
    println!("decode {n} tokens: {:.2} ms/token, {:.2} t/s", s * 1e3 / n as f64, n as f64 / s);
    if let Ok(vb) = std::env::var("QR_MUSE_VB") {
        let p0 = prompt.len() + n;
        for t in vb.split(',').filter_map(|v| v.parse::<usize>().ok()) {
            let block: Vec<u32> = prompt.iter().cycle().take(t).copied().collect();
            m.verify(&block, p0)?;
            m.commit(0)?;
            let c = Instant::now();
            for _ in 0..10 { m.verify(&block, p0)?; m.commit(0)?; }
            println!("verify {t}: {:.2} ms", c.elapsed().as_secs_f64() * 1e2);
        }
        // QR_MUSE_VALT=1: os mesmos tamanhos alternados (um verify de cada por volta, 10 voltas): o custo de trocar de graph
        if std::env::var("QR_MUSE_VALT").is_ok_and(|v| v == "1") {
            let ts: Vec<usize> = vb.split(',').filter_map(|v| v.parse().ok()).collect();
            let mut acc = vec![0f64; ts.len()];
            for _ in 0..10 {
                for (i, &t) in ts.iter().enumerate() {
                    let block: Vec<u32> = prompt.iter().cycle().take(t).copied().collect();
                    let c = Instant::now();
                    m.verify(&block, p0)?; m.commit(0)?;
                    acc[i] += c.elapsed().as_secs_f64() * 1e2;
                }
            }
            for (t, a) in ts.iter().zip(acc) { println!("verify {t} alternado: {a:.2} ms"); }
        }
    }
    Ok(())
}
