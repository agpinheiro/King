//! Drafter DFlash2 do King (crates/king-model/src/dflash) em teacher-forcing sobre os ganchos gravados pelo
//! tools/dflash/hook.py, para validar contra a referencia (tools/dflash/compare.py) e medir (docs/dflash2-aceitacao.md,
//! "Implementacao no King"). Nao carrega o alvo: a cabeca e a `LocalTarget` (output.weight do GGUF numa copia propria).
//!
//! dflash_run --hooks DIR [--out FILE] [--k 7] [--w int8|bf16] [--sel 1|0] [--temp 0] [--limit N]
//!            [--trace TURNO:P DIR] [--bench N] [--weights PATH] [--model GGUF] [--head full|list]
//!   --head list: a cabeca da lista curta (`LocalTarget::from_env`, como no laco especulativo), com os tokens do turno ate a
//!   ancora como linhas quentes; full (padrao): o output.weight inteiro.
//!   Por turno DIR/t<k>.hk: ingere o contexto d0 .. np - 1 e, para cada ancora P = np .. n - 2 (o token de P ja
//!   gerado), ingere P - 1 e propoe k tokens. --out grava (u32) "DFR1", k, registros; cada registro: turno, P, n e
//!   os 7 ids (0xffffffff alem de k).
//!   --trace TURNO:P DIR: nessa ancora grava em DIR o estado h depois de cada camada (f32 [5][k + 1][2048]), hs
//!   (f32 [k][2048]), os 16 candidatos e logits por slot e K/V do anel na posicao P - 1 (f16 [5][2][256]).
//!   --bench N: no fim (ultima ancora processada), N passos como no laco especulativo (trunca 4, ingere 4 posicoes, propoe k),
//!   com o tempo por etapa (eventos de GPU) e a VRAM.
use king_cuda::{Device, Stream};
use king_model::dflash::{Config, Dflash, HookRing, LocalTarget, HOOK_ROW};
use std::io::Write;
use std::time::Instant;

struct Hk { np: usize, d0: usize, n: usize, toks: Vec<u32>, hook: Vec<u16> }

fn read_hk(path: &str) -> Result<Hk, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let u = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    if &b[0..4] != b"DFH1" { return Err(format!("{path}: nao e DFH1")); }
    let (np, d0, n, m) = (u(2), u(3), u(4), u(5));
    let toks: Vec<u32> = (0..n).map(|i| u(8 + i) as u32).collect();
    let o = 32 + 4 * n;
    let hook: Vec<u16> = b[o..o + m * HOOK_ROW * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    Ok(Hk { np, d0, n, toks, hook })
}

fn put_f32(path: &str, v: &[f32]) -> Result<(), String> {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{path}: {e}"))
}

fn main() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let (mut hooks, mut out, mut k, mut int8, mut sel, mut temp, mut limit) = (None::<String>, None::<String>, 7usize, true, true, 0f32, usize::MAX);
    let (mut trace, mut bench) = (None::<(usize, usize, String)>, 0usize);
    let mut weights = std::env::var("KING_DFLASH2").unwrap_or_else(|_| "E:/models/Qwen4-35B-A3B-Dflash2".into());
    let mut model = std::env::var("KING_MODEL").ok();
    let mut list = false;
    while let Some(key) = a.next() {
        let mut v = || a.next().ok_or(format!("{key} precisa de valor"));
        match key.as_str() {
            "--hooks" => hooks = Some(v()?),
            "--out" => out = Some(v()?),
            "--k" => k = v()?.parse().map_err(|_| "--k")?,
            "--w" => int8 = v()? != "bf16",
            "--sel" => sel = v()? != "0",
            "--temp" => temp = v()?.parse().map_err(|_| "--temp")?,
            "--limit" => limit = v()?.parse().map_err(|_| "--limit")?,
            "--bench" => bench = v()?.parse().map_err(|_| "--bench")?,
            "--trace" => {
                let tp = v()?;
                let (t, p) = tp.split_once(':').ok_or("--trace TURNO:P DIR")?;
                trace = Some((t.parse().map_err(|_| "--trace")?, p.parse().map_err(|_| "--trace")?, v()?));
            }
            "--weights" => weights = v()?,
            "--model" => model = Some(v()?),
            "--head" => list = v()? == "list",
            _ => return Err(format!("argumento desconhecido: {key}")),
        }
    }
    let hooks = hooks.ok_or("falta --hooks")?;
    let model = model.ok_or("falta --model (ou KING_MODEL)")?;
    let _dev = Device::new().map_err(|e| e.to_string())?;
    let s = Stream::new().map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut tg = if list { LocalTarget::from_env(&model, &s)? } else { LocalTarget::new(&model, &s)? };
    let ring = HookRing::new()?;
    let cfg = Config { path: weights, int8, selector: sel };
    let mut d = Dflash::load(&cfg, &s, &mut tg, ring.ptr())?;
    let v = d.vram();
    eprintln!("drafter {} sel {} carregado em {:.1} s; VRAM: pesos {:.1} MiB, codebooks {:.1} MiB, anel KV {:.1} MiB, scratch {:.2} MiB; gancho {:.1} MiB; cabeca {:.1} MiB ({} linhas)",
              if int8 { "int8" } else { "bf16" }, sel, t0.elapsed().as_secs_f64(),
              v[0] as f64 / 1048576.0, v[1] as f64 / 1048576.0, v[2] as f64 / 1048576.0, v[3] as f64 / 1048576.0,
              king_model::dflash::HOOK_BYTES as f64 / 1048576.0, tg.vram() as f64 / 1048576.0, tg.rows().1);
    if trace.is_some() { d.set_trace(true)?; }
    let mut files: Vec<_> = std::fs::read_dir(&hooks).map_err(|e| format!("{hooks}: {e}"))?.flatten()
        .map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "hk")).collect();
    files.sort_by_key(|p| p.file_stem().unwrap().to_string_lossy()[1..].parse::<usize>().unwrap_or(0));
    let mut rec: Vec<u32> = Vec::new();
    let mut na = 0usize;
    let t1 = Instant::now();
    let mut cost = (0f64, 0f64);
    let mut last = None::<(usize, u32)>;
    'turns: for (ti, f) in files.iter().enumerate() {
        let h = read_hk(f.to_str().unwrap())?;
        d.truncate(&s, 0)?;
        // contexto antes da primeira ancora, em pedacos (o anel do gancho tem 2048 slots)
        let p0 = h.np.max(h.d0 + 1);
        let mut hot = 0usize;
        let mut p = h.d0;
        while p < p0 - 1 {
            let e = (p + 512).min(p0 - 1);
            ring.write(&s, p, &h.hook[(p - h.d0) * HOOK_ROW..(e - h.d0) * HOOK_ROW])?;
            d.observe(&s, p, e - p)?;
            p = e;
        }
        for pa in p0..h.n - 1 {
            let q = pa - 1;
            ring.write(&s, q, &h.hook[(q - h.d0) * HOOK_ROW..(q + 1 - h.d0) * HOOK_ROW])?;
            d.observe(&s, q, 1)?;
            tg.add_hot(&s, &h.toks[hot..=pa])?;
            hot = pa + 1;
            let ids = d.propose(&s, &mut tg, h.toks[pa], pa, k, temp)?;
            cost.0 += d.propose_ms() as f64;
            cost.1 += d.cost_ms() as f64;
            rec.extend_from_slice(&[ti as u32, pa as u32, h.n as u32]);
            rec.extend((0..7).map(|j| ids.get(j).copied().unwrap_or(u32::MAX)));
            if let Some((tt, tp, dir)) = &trace {
                if *tt == ti && *tp == pa {
                    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    put_f32(&format!("{dir}/h_layers.f32"), &d.debug_trace(&s, k + 1)?)?;
                    put_f32(&format!("{dir}/hs.f32"), &d.debug_state(&s, k + 1)?.1)?;
                    let mut kv = Vec::new();
                    for l in 0..5 { let (kk, vv) = d.debug_kv(&s, l, pa - 1)?; kv.extend(kk); kv.extend(vv); }
                    std::fs::write(format!("{dir}/kv.f16"), kv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
                    std::fs::write(format!("{dir}/ids.txt"), format!("{ids:?}\n")).map_err(|e| e.to_string())?;
                    eprintln!("trace do turno {tt} P {tp} em {dir}: ids {ids:?}");
                }
            }
            last = Some((pa, h.toks[pa]));
            na += 1;
            if na >= limit { break 'turns; }
        }
        eprintln!("{}: {} ancoras, {:.1} s", f.display(), h.n - 1 - p0, t1.elapsed().as_secs_f64());
    }
    if let (true, Some((pa, tok))) = (bench > 0, last) {
        // passos como no laco especulativo, na ultima ancora: as 4 posicoes antes dela ingeridas de novo e um propose de k
        d.set_profile(true);
        d.prof = Default::default();
        let tb = Instant::now();
        let mut tot = 0f64;
        for i in 0..bench + 20 {
            if i == 20 { d.prof = Default::default(); tot = 0.0; }
            d.truncate(&s, pa - 4)?;
            d.observe(&s, pa - 4, 4)?;
            d.propose(&s, &mut tg, tok, pa, k, temp)?;
            tot += d.cost_ms() as f64;
        }
        let pr = &d.prof;
        let c = pr.calls as f64;
        eprintln!("bench k={k} {} sel {}: {} passos, {:.1} s de parede; por passo (ms, eventos de GPU): observe(4) {:.3}, propose {:.3} \
                   [embed+prep {:.3}, 5 camadas {:.3}, norma+cabeca {:.3}, seletor {:.3}]; propose + observe {:.3}",
                  if int8 { "int8" } else { "bf16" }, sel, pr.calls, tb.elapsed().as_secs_f64(), pr.observe / pr.obs_calls.max(1) as f64,
                  pr.total / c, pr.prep / c, pr.body / c, pr.head / c, pr.select / c, tot / c);
        d.set_profile(false);
    }
    eprintln!("{na} ancoras em {:.1} s; propose medio {:.3} ms, com o observe de 1 posicao {:.3} ms; cabeca com {} linhas no fim", t1.elapsed().as_secs_f64(),
              cost.0 / na.max(1) as f64, cost.1 / na.max(1) as f64, tg.rows().0);
    if let Some(o) = out {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&o).map_err(|e| format!("{o}: {e}"))?);
        let hdr = [u32::from_le_bytes(*b"DFR1"), k as u32, na as u32];
        for x in hdr.iter().chain(rec.iter()) { w.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?; }
    }
    Ok(())
}
