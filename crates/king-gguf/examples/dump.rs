use std::collections::BTreeMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: dump <first-shard.gguf>")?;
    let g = king_gguf::Gguf::open(&path)?;
    println!("shards {}  tensors {}  alignment {}", g.n_shards(), g.tensors().len(), g.alignment());
    println!("{:#?}", g.hparams()?);
    // group by name with the `blk.N.` prefix stripped
    if let Some(pre) = std::env::args().nth(2) {
        for t in g.tensors().iter().filter(|t| t.name.starts_with(&pre)) { println!("{} {:?} {:?}", t.name, t.ty, t.shape); }
        return Ok(());
    }
    let mut groups: BTreeMap<String, (usize, u64, String)> = BTreeMap::new();
    for t in g.tensors() {
        let key = match t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((_, rest)) => format!("blk.*.{rest}"),
            None => t.name.clone(),
        };
        let e = groups.entry(key).or_insert((0, 0, format!("{:?}", t.ty)));
        e.0 += 1;
        e.1 += t.nbytes.unwrap_or(0);
    }
    let mut v: Vec<_> = groups.into_iter().collect();
    v.sort_by_key(|(_, (_, b, _))| std::cmp::Reverse(*b));
    let mut total = 0;
    for (k, (n, b, ty)) in &v {
        total += b;
        println!("{k:42} x{n:<3} {ty:7} {:>10.2} MiB", *b as f64 / 1048576.0);
    }
    println!("{:42} {:>25.2} MiB", "total", total as f64 / 1048576.0);
    Ok(())
}
