//! A web UI do llama.cpp (`tools/ui`, build pronto em `ui/`, MIT; veja THIRD_PARTY.md), embutida no binario. Os arquivos
//! ficam em gzip e saem assim (`Content-Encoding: gzip`); o `index.html` foi aparado das telas de splash, do manifest e
//! do icone da Apple (nada disso e preciso para carregar e conversar).

pub struct Asset {
    pub path: &'static str,
    pub mime: &'static str,
    /// Conteudo em gzip.
    pub gz: &'static [u8],
}

macro_rules! asset {
    ($path:literal, $mime:literal) => { Asset { path: $path, mime: $mime, gz: include_bytes!(concat!("../ui/", $path, ".gz")) } };
}

pub const ASSETS: &[Asset] = &[
    asset!("index.html", "text/html; charset=utf-8"),
    asset!("_app/immutable/bundle.DtgWMvCH.js", "application/javascript; charset=utf-8"),
    asset!("_app/immutable/assets/bundle.BE-nW3gm.css", "text/css; charset=utf-8"),
    asset!("_app/version.json", "application/json"),
    asset!("build.json", "application/json"),
    asset!("favicon.ico", "image/x-icon"),
    asset!("favicon.svg", "image/svg+xml"),
    asset!("favicon-dark.ico", "image/x-icon"),
    asset!("favicon-dark.svg", "image/svg+xml"),
];

/// O service worker que a UI registra (`./sw.js`): um que nao guarda nada, assume as abas e apaga caches de um worker
/// anterior na mesma origem (o do llama-server guardaria a UI velha).
pub const SW_JS: &str = "self.addEventListener('install', () => self.skipWaiting());\n\
self.addEventListener('activate', (e) => e.waitUntil((async () => {\n\
    for (const k of await caches.keys()) await caches.delete(k);\n\
    await self.clients.claim();\n\
})()));\n";

/// O arquivo de um caminho de URL (`/` = `index.html`).
pub fn find(url: &str) -> Option<&'static Asset> {
    let p = url.strip_prefix('/')?;
    let p = if p.is_empty() { "index.html" } else { p };
    ASSETS.iter().find(|a| a.path == p)
}

/// Cache: o que tem hash no nome nunca muda; o resto revalida.
pub fn cache_control(a: &Asset) -> &'static str {
    if a.path.starts_with("_app/immutable/") { "public, max-age=31536000, immutable" } else { "no-cache" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_and_gzip() {
        assert_eq!(find("/").unwrap().path, "index.html");
        assert_eq!(find("/index.html").unwrap().mime, "text/html; charset=utf-8");
        assert_eq!(find("/_app/immutable/bundle.DtgWMvCH.js").unwrap().mime, "application/javascript; charset=utf-8");
        assert!(find("/favicon.ico").is_some() && find("/nada.js").is_none() && find("").is_none());
        assert_eq!(cache_control(find("/").unwrap()), "no-cache");
        assert!(cache_control(find("/_app/immutable/assets/bundle.BE-nW3gm.css").unwrap()).contains("immutable"));
        for a in ASSETS { assert_eq!(&a.gz[..2], &[0x1f, 0x8b], "{} nao e gzip", a.path); }
    }
}
