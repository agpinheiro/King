//! Cross-checked against gguf-py (`GGUFReader`) on the real shards; skipped if they are absent.
use king_gguf::{GgmlType::*, Gguf};

#[test]
fn real_model_matches_gguf_py() {
    // KING_MODEL = first shard of Qwen4-35B-A3B-UD-IQ4_XS
    let Ok(first) = std::env::var("KING_MODEL") else { eprintln!("SKIP: KING_MODEL not set (path to the first GGUF shard)"); return };
    if !std::path::Path::new(&first).exists() {
        eprintln!("SKIP: {first} not found");
        return;
    }
    let g = Gguf::open(&first).unwrap();
    assert_eq!(g.n_shards(), 2);
    assert_eq!(g.tensors().len(), 912); // 911 + 1
    assert_eq!(g.alignment(), 32);

    // (name, type, shape, absolute offset, bytes, shard)
    let cases = [
        ("blk.0.ffn_gate_inp.weight", F32, vec![2048, 256], 11006560, 2097152, 0),
        ("blk.0.hc_attn_down_inject.weight", Q8_0, vec![8192, 260], 13111904, 2263040, 0),
        ("blk.0.ffn_gate_exps.weight", IQ4XS, vec![2048, 512, 256], 359859296, 142606336, 0),
        ("blk.0.ffn_down_exps.weight", Q4K, vec![512, 2048, 256], 11768366176, 150994944, 0),
        ("blk.0.attn_qkv_gate.weight", Q5K, vec![2048, 12288], 17941857376, 17301504, 0),
        ("blk.0.hc_attn_up.weight", Q6K, vec![256, 8192], 19017958496, 1720320, 0),
        ("blk.1.ple_conv1d.weight", F16, vec![4, 8192], 24671584, 65536, 0),
        ("output.weight", Q6K, vec![2048, 248320], 19749470304, 417177600, 0),
        ("token_embd.weight", Q5K, vec![2048, 248320], 20166647904, 349634560, 0),
        ("per_layer_token_embd.weight", IQ4NL, vec![128, 160003584], 192, 11520258048, 1),
    ];
    for (name, ty, shape, off, n, shard) in cases {
        let t = g.tensor(name).unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!((t.info.ty, &t.info.shape, t.info.offset, t.data.len() as u64, t.info.shard), (ty, &shape, off, n, shard), "{name}");
    }
    assert!(g.tensors().iter().any(|t| t.ty == BF16)); // 24 BF16 tensors (indexer, ple_key/value)

    let h = g.hparams().unwrap();
    assert_eq!((h.block_count, h.n_layer(), h.n_embd, h.n_expert), (41, 40, 2048, 256));
    assert_eq!(h.rope_sections, [11, 11, 10, 0]);
    assert_eq!(h.ple_head_vocab_sizes.len(), 16);
    assert_eq!(h.ple_layer_multipliers, [23703573157769, 20109073645365, 8052911324071]);
    assert_eq!(h.recurrent_layers.iter().filter(|&&r| r).count(), 30);
    assert_eq!(h.compress_ratios[40], 4);
    // keys absent in this file get defaults and are flagged
    assert_eq!(h.defaulted, ["qwen4exp.expert_weights_scale"]);
    // first byte of a tensor is readable through the mmap (touches one page of shard 2 only)
    let ple = g.tensor("per_layer_token_embd.weight").unwrap();
    let _ = ple.data[0] ^ ple.data[ple.data.len() - 1];
}
