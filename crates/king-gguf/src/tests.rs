use super::*;

fn s(out: &mut Vec<u8>, x: &str) {
    out.extend((x.len() as u64).to_le_bytes());
    out.extend(x.as_bytes());
}

fn val(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U32(x) => out.extend(x.to_le_bytes()),
        Value::U16(x) => out.extend(x.to_le_bytes()),
        Value::U64(x) => out.extend(x.to_le_bytes()),
        Value::F32(x) => out.extend(x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::Str(x) => s(out, x),
        Value::Arr(a) => {
            out.extend(tid(&a[0]).to_le_bytes());
            out.extend((a.len() as u64).to_le_bytes());
            a.iter().for_each(|e| val(out, e));
        }
        _ => unimplemented!(),
    }
}

fn tid(v: &Value) -> u32 {
    match v {
        Value::U16(_) => 2,
        Value::U32(_) => 4,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Arr(_) => 9,
        Value::U64(_) => 10,
        _ => unimplemented!(),
    }
}

/// kv, then tensors as (name, dims, type id, bytes); data is laid out with the given alignment.
fn build(kv: &[(&str, Value)], tensors: &[(&str, &[u64], u32, usize)], align: usize) -> Vec<u8> {
    let mut o = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((tensors.len() as u64).to_le_bytes());
    o.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        s(&mut o, k);
        o.extend(tid(v).to_le_bytes());
        val(&mut o, v);
    }
    let mut off = 0;
    for (name, dims, ty, n) in tensors {
        s(&mut o, name);
        o.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| o.extend(d.to_le_bytes()));
        o.extend(ty.to_le_bytes());
        o.extend((off as u64).to_le_bytes());
        off += n.div_ceil(align) * align;
    }
    o.resize(o.len().div_ceil(align) * align, 0);
    for (i, (_, _, _, n)) in tensors.iter().enumerate() {
        let start = o.len();
        o.extend((0..*n).map(|j| (i * 31 + j) as u8));
        o.resize(start + n.div_ceil(align) * align, 0);
    }
    o
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("king-gguf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn basic() -> Vec<u8> {
    let nested = Value::Arr(vec![Value::Arr(vec![Value::U32(1), Value::U32(2)]), Value::Arr(vec![Value::U32(3)])]);
    build(
        &[
            ("general.architecture", Value::Str("qwen4exp".into())),
            ("x.nested", nested),
            ("x.bools", Value::Arr(vec![Value::Bool(true), Value::Bool(false)])),
            ("x.f", Value::F32(1.5)),
        ],
        // Q8_0 [64,2] = 2 blocks/row * 34 * 2 rows = 136 bytes; F32 [3] = 12 bytes
        &[("a.weight", &[64, 2], 8, 136), ("b", &[3], 0, 12), ("c", &[5], 99, 7)],
        32,
    )
}

#[test]
fn parses_synthetic() {
    let d = tmpdir("basic");
    let p = d.join("m.gguf");
    std::fs::write(&p, basic()).unwrap();
    let g = Gguf::open(&p).unwrap();
    assert_eq!(g.alignment(), 32);
    assert_eq!(g.metadata()["x.f"], Value::F32(1.5));
    let n = g.metadata()["x.nested"].as_arr().unwrap();
    assert_eq!(n[0].as_arr().unwrap()[1], Value::U32(2));
    assert_eq!(n[1].as_arr().unwrap().len(), 1);
    let a = g.tensor("a.weight").unwrap();
    assert_eq!((a.info.ty, a.info.shape.clone(), a.data.len()), (GgmlType::Q8_0, vec![64, 2], 136));
    assert_eq!(a.data[0], 0);
    let b = g.tensor("b").unwrap();
    assert_eq!(b.data.len(), 12);
    assert_eq!(b.data[0], 31); // tensor index 1
    assert_eq!(b.info.offset % 32, 0);
    // unknown type: info is there, bytes are not
    assert!(g.info("c").is_some() && g.tensor("c").is_none());
    assert!(g.tensor("nope").is_none());
    drop(g);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn every_truncation_is_an_error() {
    let full = basic();
    // c has an unknown type (size 0 as far as bounds go), so the last real byte of b ends the file
    // check: every strict prefix shorter than the end of tensor b must fail; none may panic.
    let b_end = full.len() - 32; // c's padded 7 bytes occupy the last 32
    for n in 0..b_end {
        assert!(parse(&full[..n], 0).is_err(), "prefix {n} parsed");
    }
    assert!(parse(&full, 0).is_ok());
}

#[test]
fn rejects_malformed() {
    let good = basic();
    let mut bad = good.clone();
    bad[0] = b'X';
    assert!(parse(&bad, 0).is_err());
    let mut bad = good.clone();
    bad[4] = 2; // version
    assert!(parse(&bad, 0).is_err());
    let mut bad = good.clone();
    bad[8..16].copy_from_slice(&u64::MAX.to_le_bytes()); // tensor count
    assert!(parse(&bad, 0).is_err());
    let mut bad = good.clone();
    bad[16..24].copy_from_slice(&u64::MAX.to_le_bytes()); // kv count
    assert!(parse(&bad, 0).is_err());
    // huge array length
    let mut o = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend(0u64.to_le_bytes());
    o.extend(1u64.to_le_bytes());
    s(&mut o, "k");
    o.extend(9u32.to_le_bytes());
    o.extend(4u32.to_le_bytes());
    o.extend(u64::MAX.to_le_bytes());
    assert!(parse(&o, 0).is_err());
    // ne0 not a multiple of the block size
    let t = build(&[], &[("w", &[33], 8, 34)], 32);
    assert!(parse(&t, 0).is_err());
    // tensor extends past EOF
    let t = build(&[], &[("w", &[32], 8, 34)], 32);
    assert!(parse(&t, 0).is_ok());
    assert!(parse(&t[..t.len() - 31], 0).is_err()); // 33 of 34 bytes left
}

#[test]
fn split_shards_merge() {
    let d = tmpdir("split");
    let kv = |no: u16| vec![("split.no", Value::U16(no)), ("split.count", Value::U16(2)), ("split.tensors.count", Value::U32(2))];
    // split.tensors.count is stored as i32 in real files; U32 is accepted by as_u64 all the same
    std::fs::write(d.join("m-00001-of-00002.gguf"), build(&kv(0), &[("t1", &[2], 0, 8)], 32)).unwrap();
    std::fs::write(d.join("m-00002-of-00002.gguf"), build(&kv(1), &[("t2", &[4], 0, 16)], 32)).unwrap();
    let g = Gguf::open(d.join("m-00001-of-00002.gguf")).unwrap();
    assert_eq!(g.n_shards(), 2);
    assert_eq!(g.tensors().len(), 2);
    assert_eq!(g.tensor("t2").unwrap().data.len(), 16);
    assert_eq!(g.info("t2").unwrap().shard, 1);
    // missing sibling
    std::fs::remove_file(d.join("m-00002-of-00002.gguf")).unwrap();
    assert!(Gguf::open(d.join("m-00001-of-00002.gguf")).is_err());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn split_pattern_parse() {
    assert_eq!(split_pattern(Path::new("a/x-y-00001-of-00002.gguf")), Some(("x-y".into(), 2)));
    assert_eq!(split_pattern(Path::new("x-00002-of-00002.gguf")), None);
    assert_eq!(split_pattern(Path::new("x.gguf")), None);
}

fn hp_kv() -> Vec<(&'static str, Value)> {
    let u = |n: &str, v: u32| (Box::leak(format!("qwen4exp.{n}").into_boxed_str()) as &str, Value::U32(v));
    let ua = |n: &str, v: &[u32]| (Box::leak(format!("qwen4exp.{n}").into_boxed_str()) as &str, Value::Arr(v.iter().map(|&x| Value::U32(x)).collect()));
    let la = |n: &str, v: &[u64]| (Box::leak(format!("qwen4exp.{n}").into_boxed_str()) as &str, Value::Arr(v.iter().map(|&x| Value::U64(x)).collect()));
    vec![
        ("general.architecture", Value::Str("qwen4exp".into())),
        u("block_count", 8), u("nextn_predict_layers", 1), u("context_length", 1000), u("embedding_length", 64),
        u("attention.head_count", 4), u("attention.head_count_kv", 2), u("attention.key_length", 16),
        u("attention.value_length", 16), ("qwen4exp.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        u("rope.dimension_count", 8), ua("rope.dimension_sections", &[1, 1, 2, 0]),
        ("qwen4exp.rope.freq_base", Value::F32(1e7)), u("expert_count", 4), u("expert_used_count", 2),
        u("expert_feed_forward_length", 8), u("expert_shared_feed_forward_length", 8), u("full_attention_interval", 4),
        u("ssm.conv_kernel", 4), u("ssm.state_size", 8), u("ssm.group_count", 2), u("ssm.time_step_rank", 4),
        u("ssm.inner_size", 32), u("hyper_connection.count", 4), u("hyper_connection.low_rank", 8),
        u("attention.indexer.head_count", 2), u("attention.indexer.key_length", 8), u("attention.indexer.top_k", 8),
        ua("attention.compress_ratios", &[0, 0, 0, 4, 0, 0, 0, 4]), ua("ple.layers", &[1]),
        u("ple.ngram_size", 3), u("ple.heads_per_ngram", 2), u("ple.conv_kernel", 4), u("ple.eos_token_id", 5),
        u("ple.image_token_id", 6), u("embedding_length_per_layer_input", 8),
        la("ple.layer_multipliers", &[1 << 40, 2, 3]), la("ple.head_offsets", &[0, 10, 20, 30]),
        la("ple.head_vocab_sizes", &[10, 11, 12, 13]),
    ]
}

fn meta(kv: Vec<(&'static str, Value)>) -> HashMap<String, Value> {
    kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

#[test]
fn hparams_defaults_and_required() {
    let h = Qwen4Hparams::from_metadata(&meta(hp_kv())).unwrap();
    assert_eq!(h.n_layer(), 7);
    assert_eq!(h.ple_layer_multipliers[0], 1 << 40);
    // absent -> spec defaults, and flagged
    assert_eq!(h.expert_weights_scale, 0.0);
    assert_eq!(h.recurrent_layers, [true, true, true, false, true, true, true, false]);
    assert_eq!(h.defaulted.len(), 2);

    // required key missing -> error naming it
    let kv: Vec<_> = hp_kv().into_iter().filter(|(k, _)| *k != "qwen4exp.expert_count").collect();
    let e = Qwen4Hparams::from_metadata(&meta(kv)).unwrap_err();
    assert!(e.0.contains("expert_count"), "{e}");

    // wrong array length
    let mut kv = hp_kv();
    kv.push(("qwen4exp.attention.recurrent_layers", Value::Arr(vec![Value::Bool(true)])));
    assert!(Qwen4Hparams::from_metadata(&meta(kv)).is_err());

    // wrong architecture
    let mut kv = hp_kv();
    kv[0].1 = Value::Str("llama".into());
    assert!(Qwen4Hparams::from_metadata(&meta(kv)).is_err());
}

fn muse_kv() -> Vec<(&'static str, Value)> {
    let u = |k: &'static str, v: u32| (k, Value::U32(v));
    let f = |k: &'static str, v: f32| (k, Value::F32(v));
    vec![
        ("general.architecture", Value::Str("muse-glimmer".into())),
        u("muse-glimmer.block_count", 8), u("muse-glimmer.context_length", 4096), u("muse-glimmer.embedding_length", 64),
        u("muse-glimmer.feed_forward_length", 128), u("muse-glimmer.attention.head_count", 4),
        u("muse-glimmer.attention.head_count_kv", 2), u("muse-glimmer.attention.key_length", 16),
        u("muse-glimmer.attention.value_length", 16), f("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5),
        f("muse-glimmer.rope.freq_base", 5e5), u("muse-glimmer.attention.sliding_window", 32),
        f("muse-glimmer.logit_scale", 0.2),
    ]
}

#[test]
fn muse_hparams_defaults_and_checks() {
    let h = MuseHparams::from_metadata(&meta(muse_kv())).unwrap();
    assert_eq!(h.swa_layers, [true, true, true, false, true, true, true, false]);
    assert_eq!((h.n_swa(), h.rope_freq_base_swa, h.final_logit_softcapping), (6, 5e5, 0.0));
    assert_eq!(h.defaulted.len(), 3);

    let mut kv = muse_kv();
    kv.push(("muse-glimmer.attention.sliding_window_pattern", Value::Arr(vec![Value::Bool(true); 7])));
    assert!(MuseHparams::from_metadata(&meta(kv)).is_err(), "pattern com tamanho errado");

    let mut kv = muse_kv();
    kv.retain(|(k, _)| *k != "muse-glimmer.logit_scale");
    assert!(MuseHparams::from_metadata(&meta(kv)).unwrap_err().0.contains("logit_scale"));

    let mut kv = muse_kv();
    kv[6].1 = Value::U32(3); // head_count_kv 3 nao divide 4
    assert!(MuseHparams::from_metadata(&meta(kv)).is_err());

    let mut kv = muse_kv();
    kv[0].1 = Value::Str("qwen4exp".into());
    assert!(MuseHparams::from_metadata(&meta(kv)).is_err());
}
