//! `/cors-proxy?url=DESTINO` (`--ui-mcp-proxy` / KING_MCP_PROXY=1), como o do llama-server: a UI fala com servidores MCP
//! pelo King, sem depender do CORS deles. Os cabecalhos do pedido chegam com o prefixo `x-llama-server-proxy-header-`
//! (a UI prefixa todos) e vao sem ele; a resposta volta com o status, o corpo em stream (SSE sai evento a evento) e os
//! cabecalhos do MCP. So http(s). E um proxy aberto para quem alcanca a porta: com KING_HOST=0.0.0.0, a rede local inteira.
use std::io::{Read, Write};
use tiny_http::Request;

const PREFIX: &str = "x-llama-server-proxy-header-";
/// Cabecalhos da resposta que voltam para a UI (o resto e do transporte: tamanho, codificacao, conexao).
const BACK: [&str; 7] = ["content-type", "mcp-session-id", "mcp-protocol-version", "cache-control", "www-authenticate", "location", "retry-after"];
/// Cabecalhos que o pedido leva sem prefixo (os da UI ao King que tambem valem para o destino).
const PLAIN: [&str; 2] = ["content-type", "accept"];

/// Decodifica um valor de query (`application/x-www-form-urlencoded`: `%XX` e `+` = espaco).
pub fn query_decode(s: &str) -> String {
    let (b, mut out, mut i) = (s.as_bytes(), Vec::with_capacity(s.len()), 0);
    while i < b.len() {
        match b[i] {
            b'+' => { out.push(b' '); i += 1; }
            b'%' if i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() => {
                out.push(u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap(), 16).unwrap());
                i += 3;
            }
            c => { out.push(c); i += 1; }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// O destino (`url` da query), so http(s).
pub fn target(url: &str) -> Result<String, String> {
    let q = url.split_once('?').map_or("", |(_, q)| q);
    let t = q.split('&').find_map(|kv| kv.strip_prefix("url=")).map(query_decode).ok_or("cors-proxy: falta ?url=")?;
    if !(t.starts_with("http://") || t.starts_with("https://")) { return Err(format!("cors-proxy: so http(s), veio {t}")); }
    Ok(t)
}

/// Cabecalhos para o destino: os prefixados sem o prefixo, mais `PLAIN` quando a UI nao mandou a versao prefixada.
pub fn forward_headers(h: &[(String, String)]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = h.iter().filter_map(|(k, v)| k.to_ascii_lowercase().strip_prefix(PREFIX).map(|k| (k.to_string(), v.clone()))).collect();
    for (k, v) in h {
        let k = k.to_ascii_lowercase();
        if PLAIN.contains(&k.as_str()) && !out.iter().any(|(o, _)| *o == k) { out.push((k, v.clone())); }
    }
    out.retain(|(k, _)| !matches!(k.as_str(), "host" | "content-length" | "connection" | "transfer-encoding" | "accept-encoding"));
    out
}

fn chunk(w: &mut dyn Write, b: &[u8]) -> std::io::Result<()> {
    write!(w, "{:x}\r\n", b.len())?;
    w.write_all(b)?;
    w.write_all(b"\r\n")?;
    w.flush()
}

pub fn handle(mut rq: Request) -> std::io::Result<()> {
    let t = match target(rq.url()) {
        Ok(t) => t,
        Err(m) => return rq.respond(tiny_http::Response::from_string(m).with_status_code(400)),
    };
    let hs: Vec<(String, String)> = rq.headers().iter().map(|h| (h.field.as_str().as_str().to_string(), h.value.as_str().to_string())).collect();
    let mut body = Vec::new();
    rq.as_reader().take(16 << 20).read_to_end(&mut body)?;
    let agent = ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(15)).redirects(0).build();
    let mut out = agent.request(rq.method().as_str(), &t);
    for (k, v) in forward_headers(&hs) { out = out.set(&k, &v); }
    let res = match if body.is_empty() && matches!(rq.method(), tiny_http::Method::Get | tiny_http::Method::Head | tiny_http::Method::Delete) { out.call() } else { out.send_bytes(&body) } {
        Ok(r) | Err(ureq::Error::Status(_, r)) => r,
        Err(e) => {
            eprintln!("cors-proxy {t}: {e}");
            return rq.respond(tiny_http::Response::from_string(format!("cors-proxy: {e}")).with_status_code(502));
        }
    };
    // stream em chunked manual: cada pedaco sai na hora (SSE do MCP), conexao fecha no fim
    let mut w = rq.into_writer();
    write!(w, "HTTP/1.1 {} {}\r\n", res.status(), res.status_text())?;
    for k in BACK { if let Some(v) = res.header(k) { write!(w, "{k}: {v}\r\n")?; } }
    w.write_all(b"Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n")?;
    w.flush()?;
    let (mut r, mut buf) = (res.into_reader(), vec![0u8; 16 << 10]);
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 { break; }
        chunk(&mut w, &buf[..n])?;
    }
    chunk(&mut w, b"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_and_headers() {
        assert_eq!(query_decode("http%3A%2F%2Fa.b%2Fmcp%3Fx%3D1+2%zz%4"), "http://a.b/mcp?x=1 2%zz%4");
        assert_eq!(target("/cors-proxy?url=https%3A%2F%2Fmcp.exa.ai%2Fmcp").unwrap(), "https://mcp.exa.ai/mcp");
        assert!(target("/cors-proxy?url=file%3A%2F%2F%2Fetc%2Fpasswd").is_err() && target("/cors-proxy").is_err());
        let h = |k: &str, v: &str| (k.to_string(), v.to_string());
        let f = forward_headers(&[h("X-Llama-Server-Proxy-Header-Authorization", "Bearer k"), h("x-llama-server-proxy-header-accept", "text/event-stream"),
                                  h("Accept", "*/*"), h("Content-Type", "application/json"), h("Host", "127.0.0.1:8090"), h("Cookie", "c=1"),
                                  h("x-llama-server-proxy-header-host", "x")]);
        assert_eq!(f, [h("authorization", "Bearer k"), h("accept", "text/event-stream"), h("content-type", "application/json")]);
    }

    /// Ponta a ponta: um destino falso (tiny_http) atras do proxy; metodo, cabecalho prefixado, corpo, status e
    /// `mcp-session-id` atravessam, e um 404 do destino volta como 404.
    #[test]
    fn proxies_round_trip() {
        let dst = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let dport = dst.server_addr().to_ip().unwrap().port();
        std::thread::spawn(move || for mut rq in dst.incoming_requests() {
            let mut b = String::new();
            rq.as_reader().read_to_string(&mut b).unwrap();
            let auth = rq.headers().iter().find(|h| h.field.equiv("authorization")).map_or("-".to_string(), |h| h.value.to_string());
            let code = if rq.url() == "/mcp" { 200 } else { 404 };
            let r = tiny_http::Response::from_string(format!("{}|{auth}|{b}", rq.method())).with_status_code(code)
                .with_header(tiny_http::Header::from_bytes("Content-Type", "text/event-stream").unwrap())
                .with_header(tiny_http::Header::from_bytes("Mcp-Session-Id", "s1").unwrap());
            rq.respond(r).unwrap();
        });
        let front = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let fport = front.server_addr().to_ip().unwrap().port();
        std::thread::spawn(move || for rq in front.incoming_requests() { handle(rq).unwrap(); });
        let url = |p: &str| format!("http://127.0.0.1:{fport}/cors-proxy?url=http%3A%2F%2F127.0.0.1%3A{dport}%2F{p}");
        let r = ureq::post(&url("mcp")).set("x-llama-server-proxy-header-authorization", "Bearer k").set("Content-Type", "application/json")
            .send_string(r#"{"a":1}"#).unwrap();
        assert_eq!((r.status(), r.header("mcp-session-id"), r.header("content-type")), (200, Some("s1"), Some("text/event-stream")));
        assert_eq!(r.into_string().unwrap(), r#"POST|Bearer k|{"a":1}"#);
        match ureq::get(&url("nada")).call() {
            Err(ureq::Error::Status(404, r)) => assert_eq!(r.into_string().unwrap(), "GET|-|"),
            x => panic!("esperava 404, veio {:?}", x.map(|r| r.status())),
        }
    }
}
