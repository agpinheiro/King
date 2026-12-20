//! Muse Glimmer 1.5 UD-IQ4_XS (`KING_MUSE_MODEL`) e o seu drafter DFlash2 (`KING_MUSE_DRAFT`) contra o gguf-py
//! (`GGUFReader`); cada teste pula se a variavel nao esta definida.
use king_gguf::{GgmlType::*, Gguf};

fn open(var: &str) -> Option<Gguf> {
    match std::env::var(var) {
        Ok(p) if std::path::Path::new(&p).exists() => Some(Gguf::open(&p).unwrap()),
        _ => { eprintln!("SKIP: {var} nao definido ou ausente"); None }
    }
}

#[test]
fn muse_matches_gguf_py() {
    let Some(g) = open("KING_MUSE_MODEL") else { return };
    assert_eq!((g.n_shards(), g.tensors().len()), (1, 731));
    // (nome, tipo, forma, offset absoluto, bytes)
    let cases = [
        ("output.weight", Q4K, vec![6656, 202048], 13138208, 756467712),
        ("token_embd.weight", IQ4XS, vec![6656, 202048], 769632544, 714441728),
        ("blk.0.attn_gate.weight", Q4K, vec![6656, 4096], 1484074272, 15335424),
        ("blk.0.attn_q.weight", Q5K, vec![6656, 4096], 1515943712, 18743296),
        ("blk.0.attn_q_norm.weight", F32, vec![128], 1534687008, 512),
        ("blk.0.post_attention_norm.weight", F32, vec![6656], 1742514464, 26624),
        ("blk.3.ffn_down.weight", IQ3S, vec![19968, 6656], 2311339296, 57108480),
        ("blk.51.ffn_up.weight", Q4K, vec![6656, 19968], 15603952928, 74760192),
    ];
    for (name, ty, shape, off, n) in cases {
        let t = g.info(name).unwrap_or_else(|| panic!("{name} ausente"));
        // este GGUF grava n_dims = 4 com 1s no fim ([6656, 202048, 1, 1]); o carregador tem de aceitar
        assert_eq!(t.shape.len(), 4, "{name}");
        let dims = &t.shape[..t.shape.iter().rposition(|&d| d != 1).map_or(1, |i| i + 1)];
        assert_eq!((t.ty, dims, t.offset, t.nbytes), (ty, &shape[..], off, Some(n)), "{name}");
    }

    let h = g.muse_hparams().unwrap();
    assert_eq!((h.block_count, h.n_embd, h.n_ff, h.n_head, h.n_head_kv, h.key_length), (52, 6656, 19968, 32, 2, 128));
    assert_eq!((h.sliding_window, h.n_swa(), h.context_length), (2048, 39, 1048576));
    assert!((0..52).all(|il| h.swa_layers[il] == (il % 4 != 3)));
    assert_eq!((h.rope_freq_base, h.rope_freq_base_swa, h.final_logit_softcapping), (500000.0, 500000.0, 20.0));
    assert!((h.logit_scale - 0.196_116_13).abs() < 1e-7 && (h.rms_eps - 1e-5).abs() < 1e-10);
    assert_eq!(h.defaulted, ["muse-glimmer.rope.freq_base_swa"]);
    assert!(g.hparams().is_err(), "nao e qwen4exp");
}

#[test]
fn muse_draft_matches_gguf_py() {
    let Some(g) = open("KING_MUSE_DRAFT") else { return };
    assert_eq!(g.tensors().len(), 81);
    let fc = g.info("fc.weight").unwrap();
    assert_eq!((fc.ty, &fc.shape), (Q4K, &vec![33280, 6656]));
    let sel = g.info("selector_successor.weight").unwrap();
    assert_eq!((sel.ty, &sel.shape), (BF16, &vec![256, 202048]));
    let h = g.dflash_hparams().unwrap();
    assert_eq!((h.block_count, h.n_embd, h.n_ff, h.n_head, h.n_head_kv, h.key_length), (5, 6656, 19968, 32, 8, 128));
    assert_eq!((h.block_size, h.conv_kernel_size, h.conv_group_size, h.selector_rank, h.selector_top_k), (16, 2, 16, 256, 16));
    assert_eq!(h.target_layers, [2, 14, 26, 38, 50]);
    assert!(!h.causal && h.swa_layers == [true; 5] && h.sliding_window == 2048);
}
