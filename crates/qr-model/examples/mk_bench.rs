//! F4 (prototipo): megakernel persistente de decode. `cargo run --release -p qr-model --example mk_bench -- <cmd>`
//!   dbg [t_hi] [mode]   roda tarefas [0,t_hi) e imprime o erro do kernel
use qr_cuda::Stream;
use qr_model::mk::*;

fn used_mib() -> u32 {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(u32::MAX)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cmd = a.first().map(|s| s.as_str()).unwrap_or("check");
    let u = used_mib();
    if u > 21500 { eprintln!("GPU com {u} MiB usados (> 21500): abortando"); return; }
    let _dev = qr_cuda::Device::new().unwrap();
    let s = Stream::new().unwrap();
    let layers: usize = std::env::var("MK_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let head: usize = std::env::var("MK_HEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let mut mk = Mk::build(&s, Params { layers, head_rows: head, pool_rs: 16, ..Default::default() }).unwrap();
    eprintln!("tarefas {} VRAM {} MiB leitura/token {:.1} MB", mk.tasks.len(), mk.vram_bytes() >> 20, mk.read_bytes as f64 / 1e6);
    match cmd {
        "dbg" => {
            let t_hi: i32 = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(mk.tasks.len() as i32);
            let mode: i32 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
            mk.reset(&s).unwrap();
            let t0 = std::time::Instant::now();
            let ev = |k: &str, d: i32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let rc = Rc { mode, cw: ev("MK_CW", 8), pw: ev("MK_PW", 7), ns: ev("MK_NS", 8), ..Default::default() };
            mk.token_to(&s, &rc, t_hi).unwrap();
            s.sync().unwrap();
            let ei = mk.err_info(&s).unwrap();
            eprintln!("t_hi {t_hi} mode {mode}: {:?} err {:?}", t0.elapsed(), ei);
            if ei[0] != 0 && mode & M_DBG != 0 {
                let pr = mk.progress(&s).unwrap();
                let blk = ei[1] as usize;
                for w in 0..16 { let o = (blk * 16 + w) * 4; eprintln!("  blk {blk} warp {w}: t {} q {} fase {}", pr[o], pr[o + 1], pr[o + 2]); }
            }
        }
        _ => {
            let r = mk.verify(&s, &Rc::default(), None).unwrap();
            for c in &r { println!("{} {:<64} err {:.2e} cos {:.6}", if c.ok() { "ok " } else { "BAD" }, c.name, c.err, c.cos); }
        }
    }
}
