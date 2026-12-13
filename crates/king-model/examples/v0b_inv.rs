//! V0b: inventario dos tensores lidos por token no decode (densos, HC, expert compartilhado, roteador, cabeca, PLE) e
//! pisos de banda a 884 GB/s. So le o cabecalho do GGUF.  `KING_MODEL=... cargo run --release -p king-model --example v0b_inv`
use king_gguf::Gguf;
use std::collections::BTreeMap;

const CEIL: f64 = 884.0e9;
const MIB: f64 = 1048576.0;

fn main() {
    let gg = Gguf::open(std::env::var("KING_MODEL").expect("KING_MODEL")).expect("gguf");
    let hp = gg.hparams().expect("hparams");
    let nl = hp.n_layer() as usize;
    println!("camadas de tronco: {nl}");
    // (grupo, camada tipo) -> bytes ; grupos pela ordem de impressao
    let mut groups: BTreeMap<(usize, String), (f64, usize)> = BTreeMap::new();
    let mut rows: Vec<(String, String, Vec<u64>, f64)> = Vec::new();
    let mut add = |ord: usize, g: &str, name: &str, ty: String, shape: &[u64], bytes: f64, mult: usize, rows: &mut Vec<_>| {
        let e = groups.entry((ord, g.to_string())).or_insert((0.0, 0));
        e.0 += bytes * mult as f64; e.1 += mult;
        rows.push((name.to_string(), ty, shape.to_vec(), bytes));
    };
    let gdn: Vec<usize> = (0..nl).filter(|i| (i + 1) % 4 != 0).collect();
    let att: Vec<usize> = (0..nl).filter(|i| (i + 1) % 4 == 0).collect();
    println!("GDN {} camadas, atencao {}", gdn.len(), att.len());
    let find = |il: usize, suf: &str| gg.info(&format!("blk.{il}.{suf}")).unwrap_or_else(|| panic!("blk.{il}.{suf}"));
    // (ordem, grupo, sufixo, camadas)
    let spec: Vec<(usize, &str, &str, &[usize])> = vec![
        (0, "HC down_inject (attn+ffn)", "hc_attn_down_inject.weight", &[0]),
        (0, "HC down_inject (attn+ffn)", "hc_ffn_down_inject.weight", &[0]),
        (1, "HC up (attn+ffn)", "hc_attn_up.weight", &[0]),
        (1, "HC up (attn+ffn)", "hc_ffn_up.weight", &[0]),
        (2, "GDN qkv_gate", "attn_qkv_gate.weight", &[0]),
        (3, "GDN beta_alpha", "ssm_beta_alpha.weight", &[0]),
        (4, "GDN ssm_out", "ssm_out.weight", &[0]),
        (5, "ATN q", "attn_q.weight", &[3]),
        (6, "ATN k", "attn_k.weight", &[3]),
        (6, "ATN v", "attn_v.weight", &[3]),
        (7, "ATN o", "attn_output.weight", &[3]),
        (8, "ATN indexer q_proj", "indexer.q_proj.weight", &[3]),
        (8, "ATN indexer k_proj", "indexer.k_proj.weight", &[3]),
        (9, "roteador F32 ffn_gate_inp", "ffn_gate_inp.weight", &[0]),
        (9, "roteador F32 ffn_gate_inp", "ffn_gate_inp_shexp.weight", &[0]),
        (10, "expert compartilhado gate/up", "ffn_gate_shexp.weight", &[0]),
        (10, "expert compartilhado gate/up", "ffn_up_shexp.weight", &[0]),
        (11, "expert compartilhado down", "ffn_down_shexp.weight", &[0]),
    ];
    let mult = |g: &str| -> usize { if g.starts_with("GDN") { gdn.len() } else if g.starts_with("ATN") { att.len() } else { nl } };
    for (ord, g, suf, ly) in spec {
        let il = if g.starts_with("ATN") { att[0] } else { ly[0] };
        let i = find(il, suf);
        add(ord, g, suf, format!("{:?}", i.ty), &i.shape, i.nbytes.unwrap() as f64, mult(g), &mut rows);
    }
    // globais
    for (ord, g, name) in [(12, "cabeca output (Q6_K, cheia)", "output.weight"), (13, "HC da cabeca (down+up)", "output_hc_down.weight"), (13, "HC da cabeca (down+up)", "output_hc_up.weight")] {
        let i = gg.info(name).unwrap();
        add(ord, g, name, format!("{:?}", i.ty), &i.shape, i.nbytes.unwrap() as f64, 1, &mut rows);
    }
    for (name, suf) in [("PLE key (il=1)", "ple_key.weight"), ("PLE value (il=1)", "ple_value.weight")] {
        let i = find(1, suf);
        add(14, "PLE (so il=1)", name, format!("{:?}", i.ty), &i.shape, i.nbytes.unwrap() as f64, 1, &mut rows);
    }
    println!("\n{:34} {:>8} {:>16} {:>9}", "tensor (por camada)", "tipo", "forma [in,out]", "MiB");
    for (n, t, s, b) in &rows { println!("{:34} {:>8} {:>16} {:>9.3}", n, t, format!("{:?}", s), b / MIB); }
    println!("\n{:34} {:>6} {:>10} {:>12}", "grupo", "camadas", "MiB total", "piso (us)");
    let (mut tot, mut tot_nohead) = (0.0, 0.0);
    for ((_, g), (b, n)) in &groups {
        println!("{:34} {:>6} {:>10.1} {:>12.1}", g, n, b / MIB, b / CEIL * 1e6);
        tot += b;
        if !g.starts_with("cabeca") { tot_nohead += b; }
    }
    println!("\nTOTAL denso/token (cabeca cheia): {:.1} MiB, piso {:.3} ms a 884 GB/s", tot / MIB, tot / CEIL * 1e3);
    println!("TOTAL sem cabeca:                 {:.1} MiB, piso {:.3} ms", tot_nohead / MIB, tot_nohead / CEIL * 1e3);
    // por camada
    let per = |names: &[&str], il: usize| -> f64 { names.iter().map(|s| find(il, s).nbytes.unwrap() as f64).sum() };
    let common = ["hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"];
    let g1 = per(&common, 0) + per(&["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_out.weight"], 0);
    let a1 = per(&common, 3) + per(&["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"], 3);
    println!("camada GDN (densos): {:.3} MiB, piso {:.1} us ; camada atencao: {:.3} MiB, piso {:.1} us", g1 / MIB, g1 / CEIL * 1e6, a1 / MIB, a1 / CEIL * 1e6);
    println!("40 camadas: {:.3} ms", (30.0 * g1 + 10.0 * a1) / CEIL * 1e3);
    let _ = tot_nohead;
}
