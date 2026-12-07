//! Pesos do drafter DFlash2: leitura do safetensors (bf16), quantizacao int8 com escala por grupo de 128 colunas e
//! re-arrumacao para o GEMV do `kernels/dflash.cu` (lane L le 16 B contiguos por span).
//!
//! Layout re-arrumado (por linha):
//!   int8: spans de 512 colunas; no span, o byte L * 16 + j * 4 + e e a coluna 128 j + 4 L + e (j = faixa 0..3);
//!         escala f32 [linha][K / 128], o grupo g cobre as colunas 128 g .. + 128 (= a faixa j do span).
//!   bf16: spans de 256 colunas; no span, o elemento L * 8 + j * 4 + e e a coluna 128 j + 4 L + e (j = 0, 1).
//! Os pesos nao vem com licenca declarada: so sao lidos do caminho dado (KING_DFLASH2), nunca copiados para o repo.
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

pub type Res<T> = Result<T, String>;

// ---------------------------------------------------------------------------------------------------------------------
// JSON minimo (so o cabecalho do safetensors: objetos, listas, strings, numeros inteiros)

#[derive(Debug)]
enum J { Obj(Vec<(String, J)>), Arr(Vec<J>), Str(String), Num(f64), Other }

struct P<'a> { b: &'a [u8], i: usize }
impl P<'_> {
    fn ws(&mut self) { while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() { self.i += 1; } }
    fn eat(&mut self, c: u8) -> Res<()> {
        self.ws();
        if self.b.get(self.i) == Some(&c) { self.i += 1; Ok(()) } else { Err(format!("json: esperava '{}' em {}", c as char, self.i)) }
    }
    fn str(&mut self) -> Res<String> {
        self.eat(b'"')?;
        let mut s = String::new();
        while let Some(&c) = self.b.get(self.i) {
            self.i += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    let e = *self.b.get(self.i).ok_or("json: escape no fim")?;
                    self.i += 1;
                    match e {
                        b'u' => {
                            let h = std::str::from_utf8(self.b.get(self.i..self.i + 4).ok_or("json: \\u curto")?).map_err(|e| e.to_string())?;
                            s.push(char::from_u32(u32::from_str_radix(h, 16).map_err(|e| e.to_string())?).unwrap_or('?'));
                            self.i += 4;
                        }
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        o => s.push(o as char),
                    }
                }
                _ => {
                    // utf-8: copia os bytes da sequencia inteira
                    let st = self.i - 1;
                    let mut en = self.i;
                    while en < self.b.len() && (self.b[en] & 0xC0) == 0x80 { en += 1; }
                    s.push_str(std::str::from_utf8(&self.b[st..en]).map_err(|e| e.to_string())?);
                    self.i = en;
                }
            }
        }
        Err("json: string sem fim".into())
    }
    fn val(&mut self) -> Res<J> {
        self.ws();
        match *self.b.get(self.i).ok_or("json: fim inesperado")? {
            b'{' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.i) == Some(&b'}') { self.i += 1; return Ok(J::Obj(v)); }
                loop {
                    let k = self.str()?;
                    self.eat(b':')?;
                    v.push((k, self.val()?));
                    self.ws();
                    match self.b.get(self.i) { Some(b',') => self.i += 1, Some(b'}') => { self.i += 1; return Ok(J::Obj(v)); } _ => return Err("json: objeto".into()) }
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.b.get(self.i) == Some(&b']') { self.i += 1; return Ok(J::Arr(v)); }
                loop {
                    v.push(self.val()?);
                    self.ws();
                    match self.b.get(self.i) { Some(b',') => self.i += 1, Some(b']') => { self.i += 1; return Ok(J::Arr(v)); } _ => return Err("json: lista".into()) }
                }
            }
            b'"' => Ok(J::Str(self.str()?)),
            _ => {
                let st = self.i;
                while self.i < self.b.len() && !b",}] \n\r\t".contains(&self.b[self.i]) { self.i += 1; }
                let t = std::str::from_utf8(&self.b[st..self.i]).map_err(|e| e.to_string())?;
                Ok(t.parse::<f64>().map(J::Num).unwrap_or(J::Other))
            }
        }
    }
}

/// Um tensor do safetensors: dtype, forma e intervalo de bytes (relativo ao fim do cabecalho).
struct Ent { dtype: String, shape: Vec<usize>, a: u64, b: u64 }

/// Arquivo safetensors aberto (le tensor a tensor, sem mapear o arquivo inteiro).
pub struct St { f: File, base: u64, ents: HashMap<String, Ent> }
impl St {
    pub fn open(path: &str) -> Res<St> {
        let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| format!("{path}: {e}"))?;
        let n = u64::from_le_bytes(n);
        if n > 100 << 20 { return Err(format!("{path}: cabecalho de {n} bytes")); }
        let mut h = vec![0u8; n as usize];
        f.read_exact(&mut h).map_err(|e| format!("{path}: {e}"))?;
        let J::Obj(top) = (P { b: &h, i: 0 }).val()? else { return Err("safetensors: cabecalho nao e objeto".into()) };
        let mut ents = HashMap::new();
        for (k, v) in top {
            if k == "__metadata__" { continue; }
            let J::Obj(fs) = v else { return Err(format!("safetensors: {k}")) };
            let (mut dtype, mut shape, mut off) = (String::new(), vec![], vec![]);
            for (fk, fv) in fs {
                match (fk.as_str(), fv) {
                    ("dtype", J::Str(s)) => dtype = s,
                    ("shape", J::Arr(a)) => shape = a.iter().map(|x| if let J::Num(n) = x { *n as usize } else { 0 }).collect(),
                    ("data_offsets", J::Arr(a)) => off = a.iter().map(|x| if let J::Num(n) = x { *n as u64 } else { 0 }).collect(),
                    _ => {}
                }
            }
            if off.len() != 2 { return Err(format!("safetensors: {k} sem data_offsets")); }
            ents.insert(k, Ent { dtype, shape, a: off[0], b: off[1] });
        }
        Ok(St { f, base: 8 + n, ents })
    }

    /// Forma do tensor (None se ausente).
    pub fn shape(&self, name: &str) -> Option<&[usize]> { self.ents.get(name).map(|e| e.shape.as_slice()) }

    /// O tensor bf16 inteiro como u16 (a forma tem que ser `shape`).
    pub fn bf16(&mut self, name: &str, shape: &[usize]) -> Res<Vec<u16>> {
        let e = self.ents.get(name).ok_or_else(|| format!("safetensors: falta {name}"))?;
        if e.dtype != "BF16" { return Err(format!("{name}: dtype {} (esperava BF16)", e.dtype)); }
        if e.shape != shape { return Err(format!("{name}: forma {:?} (esperava {shape:?})", e.shape)); }
        let n: usize = shape.iter().product();
        if e.b - e.a != 2 * n as u64 { return Err(format!("{name}: {} bytes para {n} elementos", e.b - e.a)); }
        let mut raw = vec![0u8; 2 * n];
        self.f.seek(SeekFrom::Start(self.base + e.a)).map_err(|e| e.to_string())?;
        self.f.read_exact(&mut raw).map_err(|e| format!("{name}: {e}"))?;
        Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// O tensor bf16 convertido para f32.
    pub fn f32(&mut self, name: &str, shape: &[usize]) -> Res<Vec<f32>> {
        Ok(self.bf16(name, shape)?.into_iter().map(bf2f).collect())
    }
}

#[inline]
pub fn bf2f(u: u16) -> f32 { f32::from_bits((u as u32) << 16) }

// ---------------------------------------------------------------------------------------------------------------------
// Quantizacao e re-arrumacao

/// Aplica `f(linha, saida)` a cada linha em paralelo (saida de `ow` elementos por linha).
pub(crate) fn par_rows<T: Copy + Default + Send>(rows: usize, ow: usize, f: impl Fn(usize, &mut [T]) + Sync) -> Vec<T> {
    let mut out = vec![T::default(); rows * ow];
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per = rows.div_ceil(nt).max(1);
    std::thread::scope(|sc| {
        for (ci, ch) in out.chunks_mut(per * ow).enumerate() {
            let f = &f;
            sc.spawn(move || {
                for (i, r) in ch.chunks_mut(ow).enumerate() { f(ci * per + i, r); }
            });
        }
    });
    out
}

/// Posicao, no layout re-arrumado int8, da coluna c (dentro da linha).
#[inline]
pub fn pos_i8(c: usize) -> usize {
    let (s, w) = (c / 512, c % 512);
    let (j, r) = (w / 128, w % 128);
    s * 512 + (r / 4) * 16 + j * 4 + (r % 4)
}

/// Posicao, no layout re-arrumado bf16, da coluna c.
#[inline]
pub fn pos_bf(c: usize) -> usize {
    let (s, w) = (c / 256, c % 256);
    let (j, r) = (w / 128, w % 128);
    s * 256 + (r / 4) * 8 + j * 4 + (r % 4)
}

/// int8 simetrico por grupo de 128 colunas: (bytes re-arrumados [rows][k], escalas [rows][k / 128]).
pub fn quant_i8(w: &[u16], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    assert!(k % 512 == 0 && w.len() == rows * k);
    let ng = k / 128;
    let sc = par_rows(rows, ng, |r, o: &mut [f32]| {
        for (g, s) in o.iter_mut().enumerate() {
            let m = w[r * k + g * 128..r * k + g * 128 + 128].iter().fold(0f32, |m, &u| m.max(bf2f(u).abs()));
            *s = if m > 0.0 { m / 127.0 } else { 1.0 };
        }
    });
    let q = par_rows(rows, k, |r, o: &mut [u8]| {
        for c in 0..k {
            let v = (bf2f(w[r * k + c]) / sc[r * ng + c / 128]).round().clamp(-127.0, 127.0) as i8;
            o[pos_i8(c)] = v as u8;
        }
    });
    (q, sc)
}

/// bf16 re-arrumado [rows][k].
pub fn repack_bf(w: &[u16], rows: usize, k: usize) -> Vec<u16> {
    assert!(k % 256 == 0 && w.len() == rows * k);
    par_rows(rows, k, |r, o: &mut [u16]| {
        for c in 0..k { o[pos_bf(c)] = w[r * k + c]; }
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// Q6_K re-arrumado para a cabeca temporaria (kernels/dflash_tmphead.cu), 1680 B por linha de 2048

pub const Q6_ROW: usize = 1680;

/// q (0..63, sem o -32) da coluna c de um super-bloco Q6_K de 210 B (ql 128, qh 64, escalas 16, d f16).
#[inline]
fn q6_q(b: &[u8], c: usize) -> u8 {
    let (n, k, l) = (c / 128, (c % 128) / 32, c % 32);
    let ql = b[64 * n + l + if k & 1 == 1 { 32 } else { 0 }];
    let lo = if k >= 2 { ql >> 4 } else { ql & 0xF };
    let hi = (b[128 + 32 * n + l] >> (2 * k)) & 3;
    lo | (hi << 4)
}

/// Uma linha Q6_K do GGUF (8 super-blocos, 1680 B) no layout do `tmp_head_n*`.
pub fn repack_q6k_row(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() == 8 * 210 && dst.len() == Q6_ROW);
    dst.fill(0);
    for c in 0..2048 {
        let sb = &src[(c / 256) * 210..(c / 256 + 1) * 210];
        let q = q6_q(sb, c % 256);
        let (s, w) = (c / 512, c % 512);
        let (j, r) = (w / 128, w % 128);
        let (lane, e) = (r / 4, r % 4);
        // nibble baixo: u32 h = j / 2, faixa par nos bits 0-3 do byte e, impar nos 4-7
        let ob = s * 256 + lane * 8 + (j / 2) * 4 + e;
        dst[ob] |= (q & 0xF) << (4 * (j & 1));
        // 2 bits altos: byte e, bits 2j
        dst[1024 + s * 128 + lane * 4 + e] |= (q >> 4) << (2 * j);
    }
    // escalas: grupo de 16 colunas (s * 512 + j * 128 + (lane / 4) * 16) em 1536 + s * 32 + (lane / 4) * 4 + j
    for s in 0..4 {
        for lg in 0..8 {
            for j in 0..4 {
                let c = s * 512 + j * 128 + lg * 16;
                dst[1536 + s * 32 + lg * 4 + j] = src[(c / 256) * 210 + 192 + (c % 256) / 16];
            }
        }
    }
    for b in 0..8 { dst[1664 + 2 * b..1666 + 2 * b].copy_from_slice(&src[b * 210 + 208..b * 210 + 210]); }
}

/// output.weight Q6_K inteiro re-arrumado (em paralelo).
pub fn repack_q6k(src: &[u8], rows: usize) -> Vec<u8> {
    par_rows(rows, Q6_ROW, |r, o: &mut [u8]| repack_q6k_row(&src[r * 1680..(r + 1) * 1680], o))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_are_permutations() {
        let mut a = vec![false; 2048];
        let mut b = vec![false; 2048];
        for c in 0..2048 { a[pos_i8(c)] = true; b[pos_bf(c)] = true; }
        assert!(a.iter().all(|&x| x) && b.iter().all(|&x| x));
        // lane 1, faixa 2, elemento 3 do span 1 (int8): coluna 512 + 256 + 4 + 3
        assert_eq!(pos_i8(512 + 256 + 7), 512 + 16 + 8 + 3);
        assert_eq!(pos_bf(256 + 128 + 5), 256 + 8 + 4 + 1);
    }

    #[test]
    fn i8_quant_roundtrip() {
        let (rows, k) = (3, 1024);
        let w: Vec<u16> = (0..rows * k).map(|i| ((((i * 2654435761usize) >> 7) % 2000) as f32 / 1000.0 - 1.0).to_bits().wrapping_shr(16) as u16).collect();
        let (q, sc) = quant_i8(&w, rows, k);
        for r in 0..rows {
            for c in 0..k {
                let x = bf2f(w[r * k + c]);
                let y = q[r * k + pos_i8(c)] as i8 as f32 * sc[r * (k / 128) + c / 128];
                assert!((x - y).abs() <= sc[r * (k / 128) + c / 128] * 0.5 + 1e-6, "{r} {c}: {x} {y}");
            }
        }
    }

    #[test]
    fn json_header() {
        let h = br#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2, 3],"data_offsets":[0,12]}}"#;
        let J::Obj(v) = (P { b: h, i: 0 }).val().unwrap() else { panic!() };
        assert_eq!(v.len(), 2);
        assert_eq!(v[1].0, "a.weight");
    }

    /// O Q6_K re-arrumado, lido como o kernel le, da o mesmo que o dequant do king-quant (linha do GGUF real).
    #[test]
    fn q6k_repack_matches_dequant() {
        let Some(p) = crate::test_model() else { return };
        let g = king_gguf::Gguf::open(&p).unwrap();
        let t = g.tensor("output.weight").unwrap();
        for row in [0usize, 1, 77_777, 248_319] {
            let src = &t.data[row * 1680..(row + 1) * 1680];
            let mut want = vec![0f32; 2048];
            king_quant::dequant_row(king_quant::GgmlType::Q6K, src, &mut want).unwrap();
            let mut d = vec![0u8; Q6_ROW];
            repack_q6k_row(src, &mut d);
            for c in 0..2048 {
                let (s, w) = (c / 512, c % 512);
                let (j, r) = (w / 128, w % 128);
                let (lane, e) = (r / 4, r % 4);
                let lo = (d[s * 256 + lane * 8 + (j / 2) * 4 + e] >> (4 * (j & 1))) & 0xF;
                let hi = (d[1024 + s * 128 + lane * 4 + e] >> (2 * j)) & 3;
                let q = (lo | hi << 4) as f32 - 32.0;
                let sc = d[1536 + s * 32 + (lane / 4) * 4 + j] as i8 as f32;
                let sb = 2 * s + j / 2;
                let dd = half_to_f32(u16::from_le_bytes([d[1664 + 2 * sb], d[1665 + 2 * sb]]));
                let got = dd * sc * q;
                assert!((got - want[c]).abs() <= 1e-6 * want[c].abs().max(1.0), "linha {row} coluna {c}: {got} vs {}", want[c]);
            }
        }
    }

    fn half_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as u32);
        let v = if e == 0 { m as f32 * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1024 + m) as f32 * 2f32.powi(e - 25) };
        if s == 1 { -v } else { v }
    }
}
