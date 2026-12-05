//! F4b rodada 4: megakernel com barreira de grade + streaming M_SELF + lookahead (kernels/mk4.cu).
//!   cargo run --release -p king-model --example mk4_bench -- <bar|stream|tl>   (env: MK_LAYERS=40 MK_HEAD=248320 MK_PFR MK_PFB MK_XR)
use king_cuda::{arg, cubin, DevBuf, Device, Launch, Module, Stream};
use king_model::mk::*;

const LOCK: &str = "E:/DEV/King/logs/gpu.lock";
fn smi() -> (u32, u32) {
    let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]).output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let mut it = o.trim().split(',').map(|x| x.trim().parse::<u32>().unwrap_or(u32::MAX));
    (it.next().unwrap_or(u32::MAX), it.next().unwrap_or(u32::MAX))
}
/// Trava da GPU compartilhada (mkdir atomico), segurada ate o Drop; so mede com GPU ociosa.
struct Lock(bool);
impl Lock {
    fn take() -> Lock {
        if std::env::var("MK_NOLOCK").is_ok() { return Lock(false); }  // trava ja segurada por tools/gpulock.sh
        let t0 = std::time::Instant::now();
        loop {
            if std::fs::create_dir(LOCK).is_ok() {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                let (u, m) = smi();
                if u <= 3 && m < 3000 { return Lock(true); }
                eprintln!("GPU ocupada (util {u}% mem {m} MiB), soltando a trava");
                let _ = std::fs::remove_dir(LOCK);
            }
            if t0.elapsed().as_secs() > 1800 { panic!("sem trava da GPU em 30 min"); }
            std::thread::sleep(std::time::Duration::from_secs(10));
        }
    }
}
impl Drop for Lock { fn drop(&mut self) { if self.0 { let _ = std::fs::remove_dir(LOCK); } } }

thread_local! { static GPU: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) }; }
fn ev(k: &str, d: i32) -> i32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

#[repr(C)] #[derive(Clone, Copy, Default)]
struct Seg { ptr: u64, tiles: u32, tb: u32, pool_eb: u32, pool_rs: u32, j: i32, wr: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct Stage { nseg: u32, flags: u32, bytes: u64, pad: [u64; 2], seg: [Seg; 12] }
const _: () = assert!(std::mem::size_of::<Stage>() == 416);
#[repr(C)] #[derive(Clone, Copy)]
struct Cfg4 { st: u64, nst: i32, mode: i32, epoch: u32, pfr: i32, pfb: i32, xr: i32, pad: i32, ctr: u64, err: u64, tl: u64, y: u64 }

/// floats que cada bloco le da L2 para montar o x do estagio (desenho com epilogos que acumulam: z dos experts, x pre-combinado)
const XF: [usize; 10] = [10240, 256, 2048, 3072, 8192, 11264, 256, 2048, 2048, 16384];
const LV: [&str; 10] = ["hc_down", "hc_up", "mix_in", "mix", "mix_out", "ffn_hc_down", "ffn_hc_up", "router+shgu", "exp_gu+shdn", "exp_dn"];
fn level(name: &str) -> usize {
    match name.split('.').last().unwrap() {
        "hc_attn_down" | "hc_down" => 0, "hc_attn_up" | "hc_up" => 1,
        "attn_qkv_gate" | "ssm_beta_alpha" | "attn_q" | "attn_kv" | "output" => 2,
        "gdn" | "attn" => 3, "ssm_out" | "attn_out" => 4, "hc_ffn_down" => 5, "hc_ffn_up" => 6,
        "router" | "shexp_gate_up" => 7, "shexp_down" | "exp_gate_up" => 8, "exp_down" => 9, n => panic!("tarefa {n}"),
    }
}

/// Agrupa as tarefas do Mk em estagios (niveis de dependencia), com os segmentos de peso de cada um. (camada, nivel, classe)
fn stages(mk: &Mk) -> (Vec<Stage>, Vec<(i32, usize, String)>) {
    let mut xl: Vec<usize> = vec![];
    let (mut out, mut keys): (Vec<Stage>, Vec<(i32, usize, String)>) = (vec![], vec![]);
    for (i, t) in mk.tasks.iter().enumerate() {
        if t.kind == K_TOPK { continue; }
        let m = &mk.meta[i];
        let head = m.name.starts_with("head.");
        let lv = level(&m.name);
        let key = (m.layer, if head { 10 + lv } else { lv });
        let cls = if head { ["head.hc_down", "head.hc_up", "head.output"][lv].to_string() } else { LV[lv].to_string() };
        if keys.last().map(|k| (k.0, k.1)) != Some(key) { out.push(Stage::default()); xl.push(if head { [0, 1, 2][lv] } else { lv }); keys.push((key.0, key.1, cls)); }
        let st = out.last_mut().unwrap();
        let mut add = |s: Seg| { assert!(st.nseg < 12, "estagio cheio"); st.seg[st.nseg as usize] = s; st.nseg += 1; };
        match t.kind {
            K_GEMV if t.flags & FL_EXPERT != 0 => { if t.flags & FL_STORETOPK == 0 { st.flags |= 1; } for j in 0..t.nmat { add(Seg { ptr: t.w, tiles: t.tpm as u32, tb: t.tb as u32, pool_eb: t.pool_eb as u32, pool_rs: t.pool_rs as u32, j, wr: 0 }); } }
            K_GEMV => add(Seg { ptr: t.w, tiles: (t.nmat * t.tpm) as u32, tb: t.tb as u32, ..Default::default() }),
            K_GDN => add(Seg { ptr: t.w, tiles: 256, tb: 8192, wr: 1, ..Default::default() }),
            _ => add(Seg { ptr: t.w, tiles: 8, tb: 8192, ..Default::default() }),
        }
    }
    for (i, s) in out.iter_mut().enumerate() {
        // segmentos conhecidos antes dos de experts (os ponteiros destes so existem depois do top-k)
        let n = s.nseg as usize;
        s.seg[..n].sort_by_key(|g| g.pool_eb != 0);
        s.pad[0] = XF[xl[i]] as u64;
        s.bytes = s.seg[..n].iter().map(|g| g.tiles as u64 * g.tb as u64).sum();
    }
    (out, keys)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let cmd = a.first().map(|s| s.as_str()).unwrap_or("stream");
    let _lock = Lock::take();
    let (_, used) = smi();
    if used > 21500 { eprintln!("GPU com {used} MiB usados: abortando"); return; }
    let _dev = Device::new().unwrap();
    let s = Stream::new().unwrap();
    let layers = ev("MK_LAYERS", 40) as usize;
    let head = ev("MK_HEAD", 248320) as usize;
    let mk = Mk::build(&s, Params { layers, head_rows: head, pool_rs: 16, k: 4, ..Default::default() }).unwrap();
    let (mut stg, keys) = stages(&mk);
    if cmd == "skel" || cmd == "fence" {
        // esqueleto: N niveis uniformes [stream de MB MiB -> y -> barreira -> todos leem 8 KB]
        let (n, mb) = (ev("SK_N", 400) as usize, ev("SK_KB", 2048) as u64 * 1024);
        let base = mk.ws.last().unwrap().dev.ptr;
        let span = mk.ws.last().unwrap().dev.bytes as u64;
        stg = (0..n).map(|i| { let mut g = Stage::default(); g.nseg = 1;
            g.seg[0] = Seg { ptr: base + (i as u64 * mb) % (span - mb), tiles: (mb / 2048) as u32, tb: 2048, ..Default::default() };
            g.bytes = mb; g.pad[0] = ev("SK_XF", 2048) as u64; g }).collect();
    }
    let nst = stg.len();
    let rb = if cmd == "skel" || cmd == "fence" { stg.iter().map(|g| g.bytes).sum::<u64>() } else { mk.read_bytes };
    let sbytes: u64 = stg.iter().map(|g| g.bytes).sum();
    let free = Device::new().unwrap().mem_info().map(|m| m.0 >> 20).unwrap_or(0);
    println!("# {} estagios, {:.1} MB nos segmentos (Mk.read_bytes {:.1} MB), VRAM livre {} MiB, travado", nst, sbytes as f64 / 1e6, mk.read_bytes as f64 / 1e6, free);
    let d_st = DevBuf::new(nst * 416).unwrap();
    s.copy_htod(&d_st, &stg).unwrap();
    let d_ctr = DevBuf::new(256).unwrap();
    let d_err = DevBuf::new(256).unwrap();
    let d_tl = DevBuf::new(mk.nsm * nst * 16).unwrap();
    let d_y = DevBuf::new(2 * 16384 * 4).unwrap();
    for b in [&d_ctr, &d_err, &d_tl, &d_y] { s.memset(b, 0).unwrap(); }
    let m = Module::load(cubin::MK4).unwrap();
    let f = m.function("mk4_run").unwrap();
    let smem = 8 * 416 + 32 * 208 + 64 + 16 * 2 * 4 * 512;  // + lookahead cp.async (LACH=4, 2 buffers)
    f.set_max_dynamic_smem(smem as u32).unwrap();
    s.sync().unwrap();
    let nsm = mk.nsm as u32;
    let epoch_c = std::cell::Cell::new(0u32);
    let mut run = |mode: i32, pfr: i32, pfb: i32, xr: i32, n: usize| -> f64 {
        let (e0, e1) = (king_cuda::Event::new().unwrap(), king_cuda::Event::new().unwrap());
        s.record(&e0).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            epoch_c.set(epoch_c.get() + 1);
            let epoch = epoch_c.get();
            let mut c = Cfg4 { st: d_st.ptr, nst: nst as i32, mode, epoch, pfr, pfb, xr, pad: 0, ctr: d_ctr.ptr, err: d_err.ptr, tl: d_tl.ptr, y: d_y.ptr };
            // SAFETY: Cfg4 espelha a struct de mk4.cu (repr(C), passada por valor).
            unsafe { s.launch_cooperative(f, Launch { grid: (nsm, 1, 1), block: (512, 1, 1), smem: smem as u32 }, &mut [arg!(c)]).unwrap(); }
        }
        s.record(&e1).unwrap();
        s.sync().unwrap();
        let wall = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        let gpu = e1.elapsed_ms(&e0).unwrap() as f64 / n as f64;
        GPU.with(|g| g.set(gpu));
        wall
    };
    let err = |s: &Stream| { let mut e = [0i32; 4]; s.copy_dtoh(&mut e, &d_err).unwrap(); s.sync().unwrap(); e };
    let best = |mode: i32, pfr: i32, pfb: i32, xr: i32, run: &mut dyn FnMut(i32, i32, i32, i32, usize) -> f64| -> f64 {
        s.memset(&d_ctr, 0).unwrap(); s.memset(&d_err, 0).unwrap(); s.sync().unwrap(); epoch_c.set(0);
        run(mode, pfr, pfb, xr, 3);
        let mut b = (f64::MAX, f64::MAX);
        for _ in 0..3 { let w = run(mode, pfr, pfb, xr, 30); let g = GPU.with(|g| g.get()); b = (b.0.min(w), b.1.min(g)); }
        println!("      (parede {:.3} ms/token, GPU entre eventos {:.3} ms/token)", b.0, b.1);
        b.1
    };
    let rep = |label: &str, ms: f64, e: [i32; 4]| {
        let gbs = rb as f64 / (ms * 1e-3) / 1e9;
        println!("{label:<52} {ms:8.3} ms {gbs:7.1} GB/s {:5.1}% de 884 {}", gbs / 884.0 * 100.0, if e[0] != 0 { format!("ERR {e:?}") } else { String::new() });
    };
    let (pfr, pfb, xr) = (ev("MK_PFR", 2), ev("MK_PFB", 3 << 20), ev("MK_XR", 1));
    match cmd {
        "bar" => {
            for (label, mode, xr) in [("(1a) so barreiras", 1 | 2, 1), ("(1a-tl) so barreiras com carimbos", 1 | 2 | 8, 1), ("(1b) barreiras + x stub (1 leitura L2)", 1, 1), ("(1c) barreiras + x stub (2 leituras dep.)", 1, 2)] {
                let ms = best(mode, 0, 0, xr, &mut run);
                rep(label, ms, err(&s));
                println!("      -> {:.2} us por dependencia ({} estagios)", ms * 1e3 / nst as f64, nst);
            }
        }
        "stream" => {
            for (label, mode, pfr, pfb) in [
                ("(2a) streaming, sem lookahead (NOLOOK, sem pf)", 4, 0, 0),
                ("(2b) + lookahead de regs (s+1)", 0, 0, 0),
                ("(2c) + prefetch L2 s+2.. (pfr/pfb do env)", 0, pfr, pfb),
                ("(2d) idem com ld.global.nc (LDG)", 16, pfr, pfb),
            ] {
                let ms = best(mode, pfr, pfb, xr, &mut run);
                rep(label, ms, err(&s));
            }
        }
        "skel" => {
            for (label, mode) in [("sem barreira, sem x (so streaming)", 64 | 2), ("barreira + x 8 KB, NOLOOK", 4), ("barreira + x 8 KB, lookahead regs", 0), ("barreira + sem x, lookahead", 2)] {
                let ms = best(mode, 0, 0, xr, &mut run);
                rep(label, ms, err(&s));
            }
            let ms0 = best(1, 0, 0, xr, &mut run); rep("so barreira + x 8 KB (sem pesos)", ms0, err(&s));
        }
        "fence" => {
            // A2: o fence da barreira drena o lookahead? delta = (T - T_ref) / niveis; T_ref = o MESMO pipeline sem barreira
            let n = nst as f64;
            for (cl, ctrl) in [("16 warps leem; thread 0 (warp 0) faz o arrive", 0), ("15 warps leem; warp 0 so sincroniza (CTRL)", 256)] {
                for (xl, xm) in [("com x 8 KB (L2)", 0), ("sem x", 2)] {
                    println!("## {cl} | {xl}");
                    let mut refs = std::collections::HashMap::new();
                    for (label, pipe, mode) in [
                        ("NOLOOK", 4, 4), ("lookahead regs", 0, 0), ("regs, lookahead DEPOIS do arrive (LATE)", 0, 1024),
                        ("cp.async 1 nivel", 512, 512), ("cp.async 1 nivel, LATE", 512, 512 | 1024),
                        ("cp.async 2 niveis", 2048, 2048), ("cp.async 2 niveis, LATE", 2048, 2048 | 1024),
                        ("SEM fence, regs", 0, 128), ("SEM fence, NOLOOK", 4, 128 | 4), ("SEM fence, cp.async 1", 512, 128 | 512), ("SEM fence, cp.async 2", 2048, 128 | 2048)] {
                        let r0 = *refs.entry(pipe).or_insert_with(|| { let r = best(64 | 2 | ctrl | pipe, 0, 0, xr, &mut run); r });
                        let ms = best(mode | ctrl | xm, 0, 0, xr, &mut run);
                        rep(&format!("  {label}"), ms, err(&s));
                        println!("      ref (mesmo pipeline, sem barreira) {r0:.3} ms -> delta = {:.2} us/nivel", (ms - r0) * 1e3 / n);
                    }
                }
            }
        }
        "ab" => {
            for (label, mode) in [("sem barreira, sem x, regs lookahead", 64 | 2), ("sem barreira, sem x, NOLOOK", 64 | 2 | 4), ("barreira, sem x, lookahead", 2), ("barreira, sem x, NOLOOK", 2 | 4)] {
                let ms = best(mode, pfr, pfb, xr, &mut run);
                rep(label, ms, err(&s));
            }
        }
        "sweep" => {
            for pfr in [0, 1, 2, 3, 4] { for pfb in [0, 1 << 20, 2 << 20, 3 << 20, 4 << 20, 6 << 20] {
                if pfr == 0 && pfb != 0 { continue; }
                let ms = best(0, pfr, pfb, xr, &mut run);
                rep(&format!("pfr={pfr} pfb={} MiB", pfb >> 20), ms, err(&s));
            } }
        }
        "tl" => {
            let mode = M_TL_ | ev("MK_MODE", 0);
            best(mode, pfr, pfb, xr, &mut run);
            run(mode, pfr, pfb, xr, 1);
            let mut v = vec![0u64; mk.nsm * nst * 2];
            s.copy_dtoh(&mut v, &d_tl).unwrap(); s.sync().unwrap();
            let e = |b: usize, s: usize| v[(b * nst + s) * 2];
            let r = |b: usize, s: usize| v[(b * nst + s) * 2 + 1];
            let mx = |f: &dyn Fn(usize) -> u64| (0..mk.nsm).map(f).max().unwrap();
            let mn = |f: &dyn Fn(usize) -> u64| (0..mk.nsm).map(f).min().unwrap();
            let mut prev = mn(&|b| e(b, 0)); // t0: 1a chegada
            let mut agg: std::collections::BTreeMap<String, (usize, f64, f64, f64, f64)> = Default::default();
            for si in 0..nst {
                let (emax, emin, rmax) = (mx(&|b| e(b, si)), mn(&|b| e(b, si)), mx(&|b| r(b, si)));
                let a = agg.entry(keys[si].2.clone()).or_default();
                a.0 += 1;
                a.1 += (rmax - prev) as f64 / 1e3;               // tempo do estagio (barreira a barreira)
                a.2 += (emax.saturating_sub(prev)) as f64 / 1e3;  // ate a ultima SM chegar (dados+conta+x)
                a.3 += (rmax - emax) as f64 / 1e3;               // barreira exposta (ultima chegada -> ultimo liberado)
                a.4 += (emax - emin) as f64 / 1e3;               // desequilibrio entre SMs
                prev = rmax;
            }
            println!("# classe  n  total_us  ate_ultima_chegada_us  barreira_us  desequilibrio_us (somas por token)");
            let tot: f64 = agg.values().map(|x| x.1).sum();
            for (k, (n, t, c, b, i)) in &agg { println!("{k:<14} {n:3} {t:8.0} {c:8.0} {b:8.0} {i:8.0}"); }
            println!("# soma {tot:.0} us (1o chegou -> ultima barreira); estagios {nst}");
        }
        _ => eprintln!("cmd: bar | stream | sweep | tl"),
    }
}
const M_TL_: i32 = 8; // modos de mk4.cu: 1 NOSTREAM, 2 NOX, 4 NOLOOK, 8 TL, 16 LDG, 32 NOEVL
