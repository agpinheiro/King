//! A web UI do llama.cpp (`ui/apps/chat`, build pronto em `ui/`, MIT; veja THIRD_PARTY.md), embutida no binario. Os
//! arquivos ficam em gzip e saem assim (`Content-Encoding: gzip`); o `index.html` foi aparado das telas de splash, do
//! manifest e do icone da Apple (nada disso e preciso para carregar e conversar). A tabela `ASSETS` sai do `build.rs`,
//! que percorre `ui/`; `tools/ui-refresh.sh` troca o conteudo de `ui/` por um build novo.

pub struct Asset {
    pub path: &'static str,
    pub mime: &'static str,
    /// Conteudo em gzip.
    pub gz: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/ui_assets.rs"));

/// O service worker da UI (`service-worker.js`; o `sw.js` dos builds anteriores tambem): um que nao guarda nada, assume as
/// abas e apaga caches de um worker anterior na mesma origem (o do llama-server guardaria a UI velha).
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
        assert!(find("/favicon.ico").is_some() && find("/build.json").is_some() && find("/config.json").is_some());
        assert!(find("/nada.js").is_none() && find("").is_none() && find("/manifest.webmanifest").is_none() && find("/sw.js").is_none());
        assert_eq!(cache_control(find("/").unwrap()), "no-cache");
        // a entrada do SvelteKit e o resto imutavel; o que tem hash no nome e JS/CSS/fonte/imagem
        for e in ["_app/immutable/entry/start.", "_app/immutable/entry/app.", "_app/immutable/nodes/0.", "_app/immutable/assets/app."] {
            assert!(ASSETS.iter().any(|a| a.path.starts_with(e) && cache_control(a).contains("immutable")), "{e}");
        }
        assert_eq!(find("/_app/version.json").unwrap().mime, "application/json");
        assert!(ASSETS.len() > 200 && ASSETS.windows(2).all(|w| w[0].path < w[1].path));
        for a in ASSETS { assert_eq!(&a.gz[..2], &[0x1f, 0x8b], "{} nao e gzip", a.path); }
    }
}
