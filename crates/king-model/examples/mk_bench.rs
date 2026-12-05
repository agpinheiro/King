//! F4 (prototipo): megakernel persistente de decode. `cargo run --release -p king-model --example mk_bench -- <cmd>`
//!   dbg [t_hi] [mode]   roda tarefas [0,t_hi) e imprime o erro do kernel
use king_cuda::Stream;
use king_model::mk::*;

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
const LOCK: &str = "E:/DEV/King/logs/gpu.lock";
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
    let _dev = king_cuda::Device::new().unwrap();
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
            let m = king_cuda::Module::load(king_cuda::cubin::MKPRO).unwrap();
            let f = m.function("pro_micro").unwrap();
            let n = 8192usize;
            let r: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
            let (dr, dw) = (king_model::upload(&s, &r).unwrap(), king_model::upload(&s, &r).unwrap());
            let (xq, sc, cy) = (king_cuda::DevBuf::new(n).unwrap(), king_cuda::DevBuf::new(1024 * 4).unwrap(), king_cuda::DevBuf::new(82 * 8).unwrap());
            for (var, nw) in [(0i32, 8i32), (0, 16), (1, 16)] {
                let reps = 200i32;
                s.sync().unwrap(); let tw = std::time::Instant::now();
                let (mut p0, mut p1, mut p2, mut p3, mut p4) = (dr.ptr, dw.ptr, xq.ptr, sc.ptr, cy.ptr);
                let (mut v, mut w, mut rp) = (var, nw, reps);
                // SAFETY: argumentos na ordem de pro_micro.
                unsafe { s.launch(f, king_cuda::Launch { grid: (std::env::var("MK_GRID").ok().and_then(|v| v.parse().ok()).unwrap_or(82), 1, 1), block: (512, 1, 1), smem: 0 }, &mut [king_cuda::arg!(p0), king_cuda::arg!(p1), king_cuda::arg!(p2), king_cuda::arg!(p3), king_cuda::arg!(p4), king_cuda::arg!(v), king_cuda::arg!(w), king_cuda::arg!(rp)]).unwrap(); }
                s.sync().unwrap();
                let mut c = vec![0i64; 82];
                s.copy_dtoh(&mut c, &cy).unwrap(); s.sync().unwrap();
                println!("variante {var} warps {nw}: {} ciclos/rep; parede {:.2} us/rep => {:.2} GHz efetivo", c[0], tw.elapsed().as_secs_f64() * 1e6 / reps as f64, c[0] as f64 / (tw.elapsed().as_secs_f64() * 1e9 / reps as f64));
            }
        }
        "tl" => {
            // linha do tempo de 1 token: eventos por SM e por tarefa, relativos ao instante em que o x da tarefa fica pronto
            let _lock = Lock::take();
            let st: usize = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(120);
            let nn: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(16);
            let rc = Rc { mode: M_TL | ev("MK_MODE", 0), ..Rc::default() };
            mk.reset(&s).unwrap();
            for _ in 0..3 { mk.token(&s, &rc).unwrap(); }
            s.sync().unwrap();
            mk.clear_tl(&s).unwrap();
            mk.token(&s, &rc).unwrap();
            s.sync().unwrap();
            let v = mk.timeline(&s).unwrap();
            let nsm = mk.nsm; let nt = mk.tasks.len();
            let g = |sm: usize, t: usize, e: usize| v[(sm * 640 + t) * 32 + e];
            let col = |t: usize, e: usize| -> Vec<u64> { (0..nsm).map(|sm| g(sm, t, e)).filter(|&x| x != 0).collect() };
            let mx = |t: usize, e: usize| col(t, e).into_iter().max().unwrap_or(0);
            let mn = |t: usize, e: usize| col(t, e).into_iter().min().unwrap_or(0);
            let med = |t: usize, e: usize| { let mut c = col(t, e); c.sort(); if c.is_empty() { 0 } else { c[c.len() / 2] } };
            // instante em que o x da tarefa fica disponivel: flag do run_x; no caso de dependencia do top-k, o fim do top-k
            let ready = |t: usize| -> u64 {
                let r = mx(t, 10); if r != 0 { return r; }
                mk.tasks[t].dep.iter().filter(|&&d| d >= 0).map(|&d| { let d = d as usize; if mk.tasks[d].kind == 3 { mx(d, 5) } else { mx(d, 6) } }).max().unwrap_or(0)
            };
            let o = mn(st, 2) as i64;
            let us = |x: u64| if x == 0 { f64::NAN } else { (x as i64 - o) as f64 / 1e3 };
            println!("# globaltimer: resolucao 1.024 us. Tempos absolutos em us desde o 1o 'comeca esperar' da tarefa {st}");
            println!("# R = x pronto (flag); colunas: espera0(med) | R | visto(max) | estagios(min..max) | release(max) | listeners(max) | pos(max) | run_x dur | ult.chegou->run_x | R-liberacao(t-1)");
            let mut prev_rel = 0u64;
            for t in st..(st + nn).min(nt) {
                if mk.tasks[t].kind == 3 { println!("{t:4} {:<18} topk: deps vistas (min..max) {:8.1} {:8.1}  pronto {:8.1}", mk.meta[t].name, us(mn(t, 4)), us(mx(t, 4)), us(mx(t, 5))); continue; }
                let r = ready(t);
                let x9 = mx(t, 9); let x10 = mx(t, 10); let x8 = mx(t, 8);
                println!("{t:4} {:<18} {:8.1} | R {:8.1} | visto {:8.1} | est {:8.1}..{:8.1} | rel {:8.1} | lis {:8.1} | pos {:8.1} | runx {:5.1} | arr->runx {:5.1} | R-rel(t-1) {:6.1} | runx: init {:5.1} carga+red {:5.1} fim-xfast {:5.1} generico-pre {:5.1} | sonda ld {:5.1} fim tid0 {:5.1} fence {:5.1}",
                    mk.meta[t].name, us(med(t, 2)), us(r), us(mx(t, 3)), us(mn(t, 5)), us(mx(t, 5)), us(mx(t, 6)), us(mx(t, 7)), us(mx(t, 11)),
                    if x10 != 0 { (x10 as i64 - x9 as i64) as f64 / 1e3 } else { f64::NAN }, if x9 != 0 { (x9 as i64 - x8 as i64) as f64 / 1e3 } else { f64::NAN },
                    if prev_rel != 0 { (r as i64 - prev_rel as i64) as f64 / 1e3 } else { f64::NAN },
                    if x9 != 0 && mx(t, 12) != 0 { (mx(t, 12) as i64 - x9 as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 13) != 0 { (mx(t, 13) as i64 - mx(t, 12) as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 14) != 0 { (mx(t, 14) as i64 - mx(t, 13).max(mx(t, 12)) as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 15) != 0 { (mx(t, 15) as i64 - mx(t, 12) as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 17) != 0 { (mx(t, 17) as i64 - mx(t, 12) as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 16) != 0 { (mx(t, 16) as i64 - mx(t, 12) as i64) as f64 / 1e3 } else { f64::NAN },
                    if mx(t, 18) != 0 { (mx(t, 18) as i64 - mx(t, 14) as i64) as f64 / 1e3 } else { f64::NAN });
                prev_rel = mx(t, 6);
            }
            // prefetch: o cp.async de cada tarefa foi emitido antes de o consumidor comecar a esperar / ver o x?
            let (mut tot, mut pre_w, mut pre_x) = (0usize, 0usize, 0usize);
            let mut early: Vec<i64> = vec![];
            for t in 0..nt { for sm in 0..nsm {
                let (a0, a2, a3) = (g(sm, t, 0), g(sm, t, 2), g(sm, t, 3));
                if a0 == 0 || a3 == 0 { continue; }
                tot += 1; if a0 <= a2 { pre_w += 1; } if a0 <= a3 { pre_x += 1; }
                early.push(a3 as i64 - a0 as i64);
            } }
            early.sort();
            println!("# prefetch: cp.async antes de comecar a esperar {pre_w}/{tot}; antes de ver o x {pre_x}/{tot}; antecedencia (x visto - pedido) us: p10 {:.1} med {:.1} p90 {:.1}", early[early.len()/10] as f64/1e3, early[early.len()/2] as f64/1e3, early[early.len()*9/10] as f64/1e3);
            // somas por token, por componente (tarefas que tem tudo)
            let (mut s_stage, mut s_imb, mut s_rel, mut s_lis, mut s_runx, mut s_arr, mut s_vis, mut s_gap, mut s_nt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
            for t in 0..nt {
                if mk.tasks[t].kind == 3 || col(t, 5).is_empty() { continue; }
                let r = ready(t); if r == 0 { continue; }
                s_nt += 1;
                s_vis += (mx(t, 3) as i64 - r as i64) as f64 / 1e3;           // x pronto -> ultima SM ve
                s_stage += (mn(t, 5) as i64 - mx(t, 3) as i64) as f64 / 1e3;  // vista -> 1a SM termina (prologo + estagios da mais rapida)
                s_imb += (mx(t, 5) as i64 - mn(t, 5) as i64) as f64 / 1e3;    // 1a -> ultima SM termina
                s_rel += (mx(t, 6) as i64 - mx(t, 5) as i64) as f64 / 1e3;    // ultima termina -> ultimo release
                s_lis += (mx(t, 7) as i64 - mx(t, 6) as i64) as f64 / 1e3;    // release -> listeners
                let x9 = mx(t, 9); let x10 = mx(t, 10); let x8 = mx(t, 8);
                if x10 != 0 { s_runx += (x10 as i64 - x9 as i64) as f64 / 1e3; s_arr += (x9 as i64 - x8 as i64) as f64 / 1e3; }
                let _ = &mut s_gap;
            }
            let first = (0..nt).map(|t| mn(t, 2)).filter(|&x| x != 0).min().unwrap();
            let last = (0..nt).map(|t| mx(t, 11)).max().unwrap();
            println!("# soma sobre {s_nt} tarefas (us/token): x-pronto->visto(max) {s_vis:.0} | visto->1a SM termina {s_stage:.0} | desequilibrio (1a->ultima termina) {s_imb:.0} | ultima termina->ultimo release {s_rel:.0} | release->listeners {s_lis:.0} | run_x {s_runx:.0} | ultimo chegou->run_x ini {s_arr:.0}");
            println!("# token inteiro (1o wait -> ultimo pos-tarefa): {:.0} us", (last - first) as f64 / 1e3);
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
                go(&mut mk, "(a-self) 16 warps, ld.global.nc, sem anel", Rc { mode: M_SELF | M_NODEPS, ..base }, false);
                go(&mut mk, "(a2) + conta dos estagios (sem deps, sem prologo)", Rc { mode: M_NODEPS | M_NOPRO, ..base }, false);
                go(&mut mk, "(a3) + prologos (sem esperar deps)", Rc { mode: M_NODEPS, ..base }, false);
                go(&mut mk, "(b) cadeia completa, 1 lancamento", base, false);
                go(&mut mk, "(b+) cadeia com nanosleep nos spins dos produtores/aux", Rc { mode: M_PSLEEP, ..base }, false);
                go(&mut mk, "(b++) x montado na smem e publicado em rajadas", Rc { mode: M_XSTG, ..base }, false);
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
