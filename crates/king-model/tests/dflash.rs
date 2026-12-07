//! Drafter DFlash2 (src/dflash) contra a referencia em Python (tools/dflash/ref_run.py fixture), numa fixture pequena
//! gravada no repo (tests/fixtures/dflash: ganchos de 16 posicoes de contexto e as saidas da referencia; sem pesos).
//! Pula sem KING_MODEL (a cabeca temporaria le o output.weight do GGUF) ou sem os pesos do DFlash2 (KING_DFLASH2,
//! padrao E:/models/Qwen4-35B-A3B-Dflash2). Rodar pelo lock da GPU.
use king_cuda::{Device, Stream};
use king_model::dflash::{Config, Dflash, HookRing, LocalTarget, DM, HOOK_ROW};
use king_model::npy;

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dflash");

fn weights() -> Option<String> {
    let p = std::env::var("KING_DFLASH2").unwrap_or_else(|_| "E:/models/Qwen4-35B-A3B-Dflash2".into());
    let f = if std::path::Path::new(&p).is_dir() { format!("{p}/model.safetensors") } else { p.clone() };
    if std::path::Path::new(&f).exists() { Some(p) } else { eprintln!("SKIP: pesos do DFlash2 ausentes ({p})"); None }
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { num += ((x - y) as f64).powi(2); den += (y as f64).powi(2); }
    (num / den.max(1e-30)).sqrt()
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as u32);
    let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1024 + m) as f32 * 2f32.powi(e - 25) };
    if s == 1 { -v } else { v }
}

/// Uma ancora com contexto de 16 posicoes, k = 3: h depois de cada camada, hs, K/V no anel e os ids, em bf16 e int8.
#[test]
fn matches_reference_fixture() {
    let Some(model) = king_model::test_model() else { return };
    let Some(w) = weights() else { return };
    let rd = |n: &str| npy::read(&format!("{FIX}/{n}.npy")).unwrap_or_else(|e| panic!("{n}: {e}"));
    let meta: Vec<usize> = rd("meta").data.iter().map(|&x| x as usize).collect();
    let (p, lo, anchor, k) = (meta[0], meta[1], meta[2] as u32, meta[3]);
    let hb = std::fs::read(format!("{FIX}/hook.bf16")).unwrap();
    let hook: Vec<u16> = hb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(hook.len(), (p - lo) * HOOK_ROW);
    let (hl, hs_ref, kv_ref) = (rd("h_layers"), rd("hs"), rd("kv_last"));
    let ids_ref: Vec<u32> = rd("ids").data.iter().map(|&x| x as u32).collect();
    let u1_ref: Vec<u32> = rd("u1").data.iter().map(|&x| x as u32).collect();

    let _dev = Device::new().unwrap();
    let s = Stream::new().unwrap();
    let mut tg = LocalTarget::new(&model, &s).unwrap();
    let ring = HookRing::new().unwrap();
    ring.write(&s, lo, &hook).unwrap();
    for int8 in [false, true] {
        let mut d = Dflash::load(&Config { path: w.clone(), int8, selector: true }, &s, &mut tg, ring.ptr()).unwrap();
        d.set_trace(true).unwrap();
        d.observe(&s, lo, p - lo).unwrap();
        let ids = d.propose(&s, &mut tg, anchor, p, k, 0.0).unwrap();
        let nb = k + 1;
        let tr = d.debug_trace(&s, nb).unwrap();
        let (_, hs) = d.debug_state(&s, nb).unwrap();
        let tag = if int8 { "int8" } else { "bf16" };
        // tolerancias: bf16 = mesmos pesos da referencia (diferenca: KV f16, ordem de soma); int8 ~ 1 % por matriz
        let (tl, th) = if int8 { (6e-2, 6e-2) } else { (5e-3, 5e-3) };
        for l in 0..5 {
            let e = rel(&tr[l * nb * DM..(l + 1) * nb * DM], &hl.data[l * nb * DM..(l + 1) * nb * DM]);
            eprintln!("{tag} camada {l}: erro relativo de h {e:.2e}");
            assert!(e < tl, "{tag} camada {l}: {e}");
        }
        let e = rel(&hs, &hs_ref.data);
        eprintln!("{tag} hs: {e:.2e}; ids {ids:?} (referencia {ids_ref:?}, top-1 da cabeca {u1_ref:?})");
        assert!(e < th, "{tag} hs: {e}");
        for l in 0..5 {
            let (kk, vv) = d.debug_kv(&s, l, p - 1).unwrap();
            let kf: Vec<f32> = kk.iter().map(|&h| f16(h)).collect();
            let vf: Vec<f32> = vv.iter().map(|&h| f16(h)).collect();
            let (ek, ev) = (rel(&kf, &kv_ref.data[l * 512..l * 512 + 256]), rel(&vf, &kv_ref.data[l * 512 + 256..l * 512 + 512]));
            assert!(ek < tl && ev < tl, "{tag} camada {l}: K {ek} V {ev}");
        }
        if !int8 { assert_eq!(ids, ids_ref, "bf16: ids diferentes da referencia"); }
        // sem o seletor: o top-1 da cabeca por slot
        d.set_selector(false);
        let u1 = d.propose(&s, &mut tg, anchor, p, k, 0.0).unwrap();
        if !int8 { assert_eq!(u1, u1_ref, "bf16 sem seletor: top-1 diferente"); }
        eprintln!("{tag} sem seletor: {u1:?}");
        // sem o trace as camadas rodam num grafo (capturado agora, repetido na segunda chamada): mesmos ids
        d.set_trace(false).unwrap();
        d.set_selector(true);
        for _ in 0..2 {
            assert_eq!(d.propose(&s, &mut tg, anchor, p, k, 0.0).unwrap(), ids, "{tag}: grafo diferente do caminho direto");
        }
    }
}

/// A cabeca da lista curta contra a cheia (so o GGUF, sem os pesos do drafter): com os 16 maiores de cada linha na lista
/// o top-16 e o mesmo (ids e bits dos logits); sem o maior de uma linha, sai ele e o resto sobe; `add_hot` o devolve; e as
/// linhas quentes, quando enchem, recomecam pelos tokens da chamada.
#[test]
fn short_list_head_matches_full() {
    use king_cuda::DevBuf;
    use king_model::dflash::TargetSide;
    let Some(model) = king_model::test_model() else { return };
    let _dev = Device::new().unwrap();
    let s = Stream::new().unwrap();
    let n = 3;
    // x pseudo-aleatorio, escala de uma saida de RMSNorm
    let mut st = 0x2545F491u32;
    let x: Vec<f32> = (0..n * DM).map(|_| { st ^= st << 13; st ^= st >> 17; st ^= st << 5; (st as f32 / u32::MAX as f32 - 0.5) * 3.0 }).collect();
    let (xb, ib, lb) = (DevBuf::new(n * DM * 4).unwrap(), DevBuf::new(n * 16 * 4).unwrap(), DevBuf::new(n * 16 * 4).unwrap());
    s.copy_htod(&xb, &x).unwrap();
    let top = |t: &mut LocalTarget| -> (Vec<i32>, Vec<u32>) {
        t.head_top16(&s, xb.ptr, n, ib.ptr, lb.ptr).unwrap();
        let (mut i, mut l) = (vec![0i32; n * 16], vec![0f32; n * 16]);
        s.copy_dtoh_raw(&mut i, ib.ptr).unwrap();
        s.copy_dtoh_raw(&mut l, lb.ptr).unwrap();
        s.sync().unwrap();
        (i, l.iter().map(|v| v.to_bits()).collect())
    };
    let (fi, fl) = top(&mut LocalTarget::new(&model, &s).unwrap());
    // lista: os top-16 das 3 linhas + 5000 ids quaisquer (os pares), sem o top-1 da linha 0
    let gone = fi[0] as u32;
    let mut ids: Vec<u32> = fi.iter().map(|&i| i as u32).chain((0..10000).step_by(2)).filter(|&i| i != gone).collect();
    ids.sort();
    ids.dedup();
    let mut t = LocalTarget::with_list(&model, &s, &ids, 2).unwrap();
    let (si, sl) = top(&mut t);
    assert_eq!((&si[16..], &sl[16..]), (&fi[16..], &fl[16..]), "linhas 1 e 2: o top-16 da lista e o da cheia");
    assert_eq!((&si[..15], &sl[..15]), (&fi[1..16], &fl[1..16]), "linha 0 sem o top-1: os outros sobem");
    assert!(si[15] != gone as i32);
    t.add_hot(&s, &[gone, gone]).unwrap();
    assert_eq!(t.rows(), (ids.len() + 1, ids.len()));
    assert_eq!(top(&mut t), (fi.clone(), fl.clone()), "com o token quente: igual a cheia");
    // 2 linhas quentes: mais 2 tokens novos enchem e esvaziam; ficam so os 2 da chamada
    t.add_hot(&s, &[1, 3]).unwrap();
    assert_eq!(t.rows(), (ids.len() + 2, ids.len()));
    assert_eq!(top(&mut t).0[0], fi[1], "o token quente antigo saiu");
}
