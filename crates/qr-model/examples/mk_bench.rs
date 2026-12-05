//! F4 (prototipo): megakernel persistente de decode. `cargo run --release -p qr-model --example mk_bench -- <cmd>`
//!   dbg [t_hi] [mode]   roda tarefas [0,t_hi) e imprime o erro do kernel
use qr_cuda::Stream;
use qr_model::mk::*;

fn used_mib() -> u32 {
    std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(u32::MAX)
}

fn ev(k: &str, d: i32) -> i32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn smi() -> (u32, u32) {
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let mut it = o.trim().split(',').map(|x| x.trim().parse::<u32>().unwrap_or(u32::MAX));
    (it.next().unwrap_or(u32::MAX), it.next().unwrap_or(u32::MAX))
}

/// Trava da GPU compartilhada: mkdir atomico; so mede com GPU ociosa (<=3% util, <3000 MiB). Solta ao sair (Drop).
struct Lock;
const LOCK: &str = "E:/DEV/QwenRunner/logs/gpu.lock";
impl Lock {
    fn take() -> Lock {
        let t0 = std::time::Instant::now();
        loop {
            if std::fs::create_dir(LOCK).is_ok() {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                let (u, m) = smi();
                if u <= 3 && m < 3000 { return Lock; }
                eprintln!("GPU ocupada (util {u}% mem {m} MiB), soltando a trava");
                let _ = std::fs::remove_dir(LOCK);
            }
            if t0.elapsed().as_secs() > 1800 { panic!("sem trava da GPU em 30 min"); }
            std::thread::sleep(std::time::Duration::from_secs(10));
        }
    }
}
impl Drop for Lock { fn drop(&mut self) { let _ = std::fs::remove_dir(LOCK); } }

/// ms por token (media de `n` tokens em sequencia, melhor de 3 repeticoes) e dispersao entre repeticoes.
fn timeit(mk: &mut Mk, s: &Stream, rc: &Rc, per_task: bool) -> (f64, f64, i32) {
    let run = |mk: &mut Mk, n: usize| {
        s.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n { if per_task { mk.token_per_task(s, rc).unwrap() } else { mk.token(s, rc).unwrap() } }
        s.sync().unwrap();
        t0.elapsed().as_secs_f64() * 1e3 / n as f64
    };
    mk.reset(s).unwrap();
    run(mk, 3);
    let n = if per_task { 8 } else { 40 };
    let v: Vec<f64> = (0..3).map(|_| run(mk, n)).collect();
    let (lo, hi) = (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max));
    (lo, (hi - lo) / lo * 100.0, mk.err_code(s).unwrap())
}

fn line(label: &str, mk: &Mk, ms: f64, spread: f64, err: i32) {
    let gbs = mk.read_bytes as f64 / (ms * 1e-3) / 1e9;
    let mut flags = String::new();
    if err != 0 { flags += " SUSPECT(err)"; }
    if gbs > 884.0 { flags += " SUSPECT(>884)"; }
    if spread > 5.0 { flags += " SUSPECT(ruido)"; }
    println!("{label:<44} {ms:8.3} ms {gbs:7.1} GB/s {:5.1}% de 884  (+-{spread:.1}%){flags}", gbs / 884.0 * 100.0);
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
    let mut mk = Mk::build(&s, Params { layers, head_rows: head, pool_rs: ev("MK_POOL", 16) as usize, k: ev("MK_K", 4) as usize, ..Default::default() }).unwrap();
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
        "pro" => {
            // microbench do prologo HCN+int8 (8192 floats): ciclos por repeticao no bloco 0, 82 blocos ativos
            let _lock = Lock::take();
            let m = qr_cuda::Module::load(qr_cuda::cubin::MKPRO).unwrap();
            let f = m.function("pro_micro").unwrap();
            let n = 8192usize;
            let r: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
            let (dr, dw) = (qr_model::upload(&s, &r).unwrap(), qr_model::upload(&s, &r).unwrap());
            let (xq, sc, cy) = (qr_cuda::DevBuf::new(n).unwrap(), qr_cuda::DevBuf::new(1024 * 4).unwrap(), qr_cuda::DevBuf::new(82 * 8).unwrap());
            for (var, nw) in [(0i32, 8i32), (0, 16), (1, 16)] {
                let reps = 200i32;
                s.sync().unwrap(); let tw = std::time::Instant::now();
                let (mut p0, mut p1, mut p2, mut p3, mut p4) = (dr.ptr, dw.ptr, xq.ptr, sc.ptr, cy.ptr);
                let (mut v, mut w, mut rp) = (var, nw, reps);
                // SAFETY: argumentos na ordem de pro_micro.
                unsafe { s.launch(f, qr_cuda::Launch { grid: (std::env::var("MK_GRID").ok().and_then(|v| v.parse().ok()).unwrap_or(82), 1, 1), block: (512, 1, 1), smem: 0 }, &mut [qr_cuda::arg!(p0), qr_cuda::arg!(p1), qr_cuda::arg!(p2), qr_cuda::arg!(p3), qr_cuda::arg!(p4), qr_cuda::arg!(v), qr_cuda::arg!(w), qr_cuda::arg!(rp)]).unwrap(); }
                s.sync().unwrap();
                let mut c = vec![0i64; 82];
                s.copy_dtoh(&mut c, &cy).unwrap(); s.sync().unwrap();
                println!("variante {var} warps {nw}: {} ciclos/rep; parede {:.2} us/rep => {:.2} GHz efetivo", c[0], tw.elapsed().as_secs_f64() * 1e6 / reps as f64, c[0] as f64 / (tw.elapsed().as_secs_f64() * 1e9 / reps as f64));
            }
        }
        "prof" => {
            // perfil da SM 0 por nome de tarefa (media entre camadas), 1 token apos aquecer; fases em us a ~1.7 GHz
            let _lock = Lock::take();
            let mode: i32 = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(0);
            let rc = Rc { mode: mode | M_PROF, ..Rc::default() };
            mk.reset(&s).unwrap();
            for _ in 0..4 { mk.token(&s, &rc).unwrap(); }
            s.sync().unwrap();
            let p = mk.prof(&s).unwrap();
            let mut agg: std::collections::BTreeMap<String, (usize, [f64; 8], f64)> = Default::default();
            for (t, m) in mk.meta.iter().enumerate() {
                let n = m.name.split('.').last().unwrap_or(&m.name).to_string();
                let e = agg.entry(n).or_insert((0, [0.0; 8], 0.0));
                e.0 += 1; for k in 0..8 { e.1[k] += p[t][k] as f64 / 1700.0; } e.2 += m.bytes as f64;
            }
            println!("# SM 0, us por tarefa (media): espera-deps / prologo (dele: pre_pass) / estagios / cauda | bytes/tarefa (todas as SMs)");
            let mut tot = [0.0f64; 4];
            for (n, (c, v, b)) in &agg {
                println!("{n:<16} x{c:<3} {:7.2} {:7.2} ({:6.2}: bar0 {:5.2} loop {:5.2} bar1 {:5.2}) {:7.2} {:7.2} | {:9.0} KB", v[0] / *c as f64, v[1] / *c as f64, v[4] / *c as f64, v[5] / *c as f64, v[6] / *c as f64, v[7] / *c as f64, v[2] / *c as f64, v[3] / *c as f64, b / *c as f64 / 1e3);
                for k in 0..4 { tot[k] += v[k]; }
            }
            println!("soma por token (us): deps {:.0} prologo {:.0} estagios {:.0} cauda {:.0}", tot[0], tot[1], tot[2], tot[3]);
        }
        "time" | "sweep" => {
            let _lock = Lock::take();
            let (u, m) = smi();
            println!("# trava ok: util {u}% mem {m} MiB; {} tarefas, {:.1} MB lidos/token, VRAM {} MiB", mk.tasks.len(), mk.read_bytes as f64 / 1e6, mk.vram_bytes() >> 20);
            let d = Rc::default();
            let base = Rc { cw: ev("MK_CW", d.cw), pw: ev("MK_PW", d.pw), ns: ev("MK_NS", d.ns), xbytes: ev("MK_XB", d.xbytes), poll: ev("MK_POLL", 0), l2_ahead: ev("MK_L2A", 0), mode: 0 };
            let go = |mk: &mut Mk, label: &str, rc: Rc, pt: bool| {
                if !rc.ok() { println!("{label:<44} (config invalida)"); return; }
                let (ms, sp, e) = timeit(mk, &s, &rc, pt);
                line(label, mk, ms, sp, e);
            };
            if cmd == "time" {
                println!("# (a) so streaming / decomposicao / (b) cadeia em 1 lancamento / (c) 1 lancamento por tarefa");
                go(&mut mk, "(a) streaming puro (sem deps/prologo/conta)", Rc { mode: M_NODEPS | M_NOPRO | M_NOCOMP, ..base }, false);
                go(&mut mk, "(a2) + conta dos estagios (sem deps, sem prologo)", Rc { mode: M_NODEPS | M_NOPRO, ..base }, false);
                go(&mut mk, "(a3) + prologos (sem esperar deps)", Rc { mode: M_NODEPS, ..base }, false);
                go(&mut mk, "(b) cadeia completa, 1 lancamento", base, false);
                go(&mut mk, "(c) 1 lancamento por tarefa", base, true);
            } else {
                for (cw, pw, ns) in [(8, 7, 8), (4, 11, 8), (4, 11, 4), (2, 13, 8), (1, 14, 8), (8, 7, 16)] {
                    go(&mut mk, &format!("cw={cw} pw={pw} ns={ns}"), Rc { cw, pw, ns, ..base }, false);
                }
                for xb in [8192, 12288, 16384] { go(&mut mk, &format!("cw=3 pw=12 ns=9 xbytes={xb}"), Rc { cw: 3, pw: 12, ns: 9, xbytes: xb, ..base }, false); }
                go(&mut mk, "expert prefetch OFF (so apos started)", Rc { mode: M_EXPPF_OFF, ..base }, false);
                go(&mut mk, "L2-only (prefetch L2, consumidor le global)", Rc { mode: M_L2ONLY, ..base }, false);
                go(&mut mk, "poll nanosleep", Rc { poll: 1, ..base }, false);
                for l in [4, 8, 16, 32] { go(&mut mk, &format!("l2_ahead={l}"), Rc { l2_ahead: l, ..base }, false); }
                for (n, m) in [("(a) stream", M_NODEPS | M_NOPRO | M_NOCOMP), ("(a2)", M_NODEPS | M_NOPRO)] {
                    for (cw, pw) in [(8, 7), (4, 11)] { go(&mut mk, &format!("{n} cw={cw} pw={pw}"), Rc { cw, pw, mode: m, ..base }, false); }
                }
            }
        }
        _ => {
            let r = mk.verify(&s, &Rc::default(), None).unwrap();
            for c in &r { println!("{} {:<64} err {:.2e} cos {:.6}", if c.ok() { "ok " } else { "BAD" }, c.name, c.err, c.cos); }
        }
    }
}
