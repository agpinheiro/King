//! Gera a tabela da web UI embutida (`ui.rs` inclui `$OUT_DIR/ui_assets.rs`): um `Asset` por arquivo `.gz` de `ui/`,
//! com o caminho de URL (sem o `.gz`) e o tipo pela extensao. `tools/ui-refresh.sh` preenche `ui/` a partir de um build
//! da UI do llama.cpp; aqui nao ha lista a manter.

use std::path::{Path, PathBuf};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let p = e.unwrap().path();
        if p.is_dir() { walk(&p, out) } else if p.extension().is_some_and(|x| x == "gz") { out.push(p) }
    }
}

fn mime(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "png" => "image/png",
        "woff2" => "font/woff2",
        x => panic!("ui/{path}: extensao `{x}` sem tipo em build.rs"),
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("ui");
    println!("cargo:rerun-if-changed=ui");
    let mut files = vec![];
    walk(&root, &mut files);
    let mut rows: Vec<(String, PathBuf)> = files.into_iter().map(|p| {
        let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        (rel.strip_suffix(".gz").unwrap().to_string(), p)
    }).collect();
    rows.sort();
    assert!(rows.iter().any(|(r, _)| r == "index.html"), "ui/index.html.gz ausente");
    let mut s = String::from("pub const ASSETS: &[Asset] = &[\n");
    for (rel, p) in &rows {
        s += &format!("    Asset {{ path: {rel:?}, mime: {:?}, gz: include_bytes!({:?}) }},\n", mime(rel), p.to_string_lossy());
    }
    s += "];\n";
    std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("ui_assets.rs"), s).unwrap();
    // icone do king-server.exe (assets/king.ico)
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|o| o == "windows") {
        println!("cargo:rerun-if-changed=assets/king.ico");
        embed_resource::compile("assets/king.rc", embed_resource::NONE).manifest_optional().unwrap();
    }
}
