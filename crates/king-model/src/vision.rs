//! Visao: o encoder do mmproj do Qwen4 (clip `qwen3vl_merger`, `kernels/vision.cu`) e o preparo da imagem como o
//! llama.cpp (tools/mtmd: tamanho que preserva a proporcao, alinhado a 32 px, e resize bicubico do Pillow).
//!
//! Uma imagem de W x H px (multiplos de 32) vira (W / 32) x (H / 32) celulas do prompt, cada uma com uma linha de 2048 f32
//! para o `Model::prefill_img`. Os pesos (~0,85 GB F16) ficam na RAM pinned e sobem por camada durante o encode (copia de
//! uma camada enquanto a anterior roda); na VRAM so o workspace do encode, que volta ao driver no fim.
use crate::forward::ImgSpan;
use king_cuda::{arg, cubin, DevBuf, Event, Function, Launch, Module, PinnedBuf, Stream};
use king_gguf::{GgmlType, Gguf, Value};

type Res<T> = Result<T, String>;
fn e(x: impl std::fmt::Display) -> String { x.to_string() }

const D: usize = 1152;
const NLAYER: usize = 27;
const FF: usize = 4304;
const NH: usize = 16;
const DH: usize = 72;
const OUT: usize = 2048;
const POS_SIDE: usize = 48;
/// Pixels por celula do prompt (patch 16, merge 2x2) e o piso de celulas (`set_limit_image_tokens(8, ..)` do llama.cpp).
const CELL_PX: usize = 32;
const MIN_TOKENS: usize = 8;
const FA_WS: u32 = 5120 + 2048 + 5120 + 128;

/// Teto de celulas por imagem: `KING_IMAGE_MAX_TOKENS` (padrao 4096, como o llama.cpp).
pub fn max_tokens() -> usize {
    std::env::var("KING_IMAGE_MAX_TOKENS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n >= MIN_TOKENS).unwrap_or(4096)
}

/// Tamanho de entrada do encoder para uma imagem `w` x `h`: o `calc_size_preserved_ratio` do llama.cpp (alinha a 32 com
/// arredondamento par; acima de `max_px` reduz, abaixo de `min_px` aumenta, mantendo a proporcao; contas em f32).
pub fn smart_size(w: usize, h: usize, min_px: usize, max_px: usize) -> (usize, usize) {
    let f = CELL_PX as f32;
    let round = |x: f32| ((x / f).round_ties_even() as i64 * CELL_PX as i64) as usize;
    let floor = |x: f32| ((x / f).floor() as i64 * CELL_PX as i64) as usize;
    let ceil = |x: f32| ((x / f).ceil() as i64 * CELL_PX as i64) as usize;
    let (mut wb, mut hb) = (round(w as f32).max(CELL_PX), round(h as f32).max(CELL_PX));
    if hb * wb > max_px {
        let beta = (h as f32 * w as f32 / max_px as f32).sqrt();
        hb = floor(h as f32 / beta).max(CELL_PX);
        wb = floor(w as f32 / beta).max(CELL_PX);
    } else if hb * wb < min_px {
        let beta = (min_px as f32 / (h as f32 * w as f32)).sqrt();
        hb = ceil(h as f32 * beta);
        wb = ceil(w as f32 * beta);
    }
    (wb, hb)
}

const PREC: u32 = 22;

/// Pesos do filtro bicubico (a = -0.5) do Pillow para uma dimensao, em ponto fixo de 22 bits: (inicio, quantos) por saida
/// e `ksize` pesos por saida.
fn bicubic_weights(n_in: usize, n_out: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let filter = |x: f64| {
        let x = x.abs();
        let a = -0.5;
        if x < 1.0 { ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0 } else if x < 2.0 { (((x - 5.0) * x + 8.0) * x - 4.0) * a } else { 0.0 }
    };
    let scale = n_in as f64 / n_out as f64;
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; n_out * ksize];
    let mut bounds = Vec::with_capacity(n_out);
    for xx in 0..n_out {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / fscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize - xmin;
        let k = &mut pre[xx * ksize..][..ksize];
        let mut ww = 0.0;
        for x in 0..xmax { k[x] = filter((x as f64 + xmin as f64 - center + 0.5) * ss); ww += k[x]; }
        if ww != 0.0 { for v in &mut k[..xmax] { *v /= ww; } }
        bounds.push((xmin, xmax));
    }
    let fx = (1u64 << PREC) as f64;
    let w = pre.iter().map(|&v| (v * fx + if v < 0.0 { -0.5 } else { 0.5 }) as i32).collect();
    (bounds, w, ksize)
}

fn clip8(v: i32) -> u8 { (v >> PREC).clamp(0, 255) as u8 }

/// Resize RGB8 de `w` x `h` para `ow` x `oh` como o `resize_pillow` (bicubico) do llama.cpp: horizontal, depois vertical,
/// cada passo so se a dimensao muda.
pub fn resize_bicubic(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert_eq!(src.len(), w * h * 3);
    let half = 1i32 << (PREC - 1);
    let mut cur = src.to_vec();
    let mut cw = w;
    if ow != w {
        let (b, k, ks) = bicubic_weights(w, ow);
        let mut out = vec![0u8; ow * h * 3];
        for y in 0..h {
            let row = &cur[y * w * 3..][..w * 3];
            for (xx, &(x0, n)) in b.iter().enumerate() {
                let kk = &k[xx * ks..][..n];
                let mut s = [half; 3];
                for (x, &wt) in kk.iter().enumerate() {
                    let p = &row[(x0 + x) * 3..][..3];
                    for c in 0..3 { s[c] += p[c] as i32 * wt; }
                }
                for c in 0..3 { out[(y * ow + xx) * 3 + c] = clip8(s[c]); }
            }
        }
        cur = out;
        cw = ow;
    }
    if oh != h {
        let (b, k, ks) = bicubic_weights(h, oh);
        let re = cw * 3;
        let mut out = vec![0u8; re * oh];
        let mut acc = vec![0i32; re];
        for (yy, &(y0, n)) in b.iter().enumerate() {
            acc.fill(half);
            for y in 0..n {
                let wt = k[yy * ks + y];
                for (a, &p) in acc.iter_mut().zip(&cur[(y0 + y) * re..][..re]) { *a += p as i32 * wt; }
            }
            for (o, &a) in out[yy * re..][..re].iter_mut().zip(&acc) { *o = clip8(a); }
        }
        cur = out;
    }
    cur
}

/// Uma imagem pronta para o encoder: tamanho de entrada, pixels normalizados ([3][H][W] f32, (x / 255 - 0.5) / 0.5) e o
/// hash do que entra (pixels e tamanho), que o servidor compara para reaproveitar o cache.
pub struct Prepared { pub w: usize, pub h: usize, pub px: Vec<f32>, pub hash: u64 }
impl Prepared {
    /// Celulas do prompt por linha e linhas.
    pub fn grid(&self) -> (usize, usize) { (self.w / CELL_PX, self.h / CELL_PX) }
    pub fn cells(&self) -> usize { let (x, y) = self.grid(); x * y }
    /// A imagem a partir da celula `cell0`.
    pub fn span(&self, cell0: usize) -> ImgSpan { let (nx, ny) = self.grid(); ImgSpan { cell0, nx, ny, hash: self.hash } }
}

/// Prepara uma imagem RGB8 (`w` x `h`, linha a linha) com o teto de `max_tok` celulas.
pub fn prepare(rgb: &[u8], w: usize, h: usize, max_tok: usize) -> Res<Prepared> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 { return Err(format!("imagem {w}x{h} com {} bytes", rgb.len())); }
    let (ow, oh) = smart_size(w, h, MIN_TOKENS * CELL_PX * CELL_PX, max_tok * CELL_PX * CELL_PX);
    let img = resize_bicubic(rgb, w, h, ow, oh);
    use std::hash::{Hash, Hasher};
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    (ow, oh).hash(&mut hs);
    img.hash(&mut hs);
    let n = ow * oh;
    let mut px = vec![0f32; 3 * n];
    for (i, p) in img.chunks_exact(3).enumerate() {
        for c in 0..3 { px[c * n + i] = (p[c] as f32 / 255.0 - 0.5) / 0.5; }
    }
    Ok(Prepared { w: ow, h: oh, px, hash: hs.finish() })
}

/// Embedding de posicao [48 * 48][D] interpolado para `gw` x `gh` patches (bilinear com cantos alinhados, o
/// `ggml_interpolate` do `resize_position_embeddings`) e posto na ordem do merge 2x2: [gw * gh][D].
fn pos_embd(tab: &[f32], gw: usize, gh: usize) -> Vec<f32> {
    let s = POS_SIDE;
    let grid: Vec<f32> = if gw == s && gh == s { tab.to_vec() } else {
        let sf = |o: usize| if o > 1 { (o - 1) as f32 / (s - 1) as f32 } else { o as f32 / s as f32 };
        let (sx, sy) = (sf(gw), sf(gh));
        let mut g = vec![0f32; gw * gh * D];
        for y in 0..gh {
            let fy = y as f32 / sy;
            let y0 = (fy.floor() as i64).clamp(0, s as i64 - 1) as usize;
            let y1 = (fy.floor() as i64 + 1).clamp(0, s as i64 - 1) as usize;
            let dy = (fy - y0 as f32).clamp(0.0, 1.0);
            for x in 0..gw {
                let fx = x as f32 / sx;
                let x0 = (fx.floor() as i64).clamp(0, s as i64 - 1) as usize;
                let x1 = (fx.floor() as i64 + 1).clamp(0, s as i64 - 1) as usize;
                let dx = (fx - x0 as f32).clamp(0.0, 1.0);
                let (a, b, c, d) = (&tab[(y0 * s + x0) * D..][..D], &tab[(y0 * s + x1) * D..][..D], &tab[(y1 * s + x0) * D..][..D], &tab[(y1 * s + x1) * D..][..D]);
                let o = &mut g[(y * gw + x) * D..][..D];
                for i in 0..D { o[i] = a[i] * (1.0 - dx) * (1.0 - dy) + b[i] * dx * (1.0 - dy) + c[i] * (1.0 - dx) * dy + d[i] * dx * dy; }
            }
        }
        g
    };
    let mut out = vec![0f32; gw * gh * D];
    for n in 0..gw * gh {
        let (mi, sb) = (n / 4, n % 4);
        let (py, px) = ((mi / (gw / 2)) * 2 + sb / 2, (mi % (gw / 2)) * 2 + sb % 2);
        out[n * D..][..D].copy_from_slice(&grid[(py * gw + px) * D..][..D]);
    }
    out
}

/// Secoes de uma camada na area pinned (bytes, alinhadas a 256): ln1 w b, qkv w b, out w b, ln2 w b, up w b, down w b.
const LSECS: [(&str, GgmlType, usize); 12] = [
    ("ln1.weight", GgmlType::F32, D), ("ln1.bias", GgmlType::F32, D),
    ("attn_qkv.weight", GgmlType::F16, 3 * D * D), ("attn_qkv.bias", GgmlType::F32, 3 * D),
    ("attn_out.weight", GgmlType::F16, D * D), ("attn_out.bias", GgmlType::F32, D),
    ("ln2.weight", GgmlType::F32, D), ("ln2.bias", GgmlType::F32, D),
    ("ffn_up.weight", GgmlType::F16, FF * D), ("ffn_up.bias", GgmlType::F32, FF),
    ("ffn_down.weight", GgmlType::F16, D * FF), ("ffn_down.bias", GgmlType::F32, D),
];
/// Pesos fora das camadas: patch (os dois kernels lado a lado, [D][1536]) e bias, post_ln, merger mm.0 e mm.2.
const GSECS: usize = 8;

fn esz(t: GgmlType) -> usize { if t == GgmlType::F16 { 2 } else { 4 } }
fn offsets(secs: &[usize]) -> (Vec<usize>, usize) {
    let mut o = Vec::with_capacity(secs.len());
    let mut n = 0;
    for &b in secs { o.push(n); n += b.next_multiple_of(256); }
    (o, n)
}

struct K { gemm: Function, ln: Function, im2col: Function, rope: Function, fa: Function }

/// O encoder carregado.
pub struct Vision {
    /// As 27 camadas, `lsz` bytes cada, secoes em `loff`.
    lw: PinnedBuf, loff: Vec<usize>, lsz: usize,
    gw: PinnedBuf, goff: Vec<usize>, gsz: usize,
    pos: Vec<f32>, eps: f32,
    k: K, _m: Module, s: Stream, cs: Stream,
}

impl Vision {
    /// Carrega o mmproj (`--mmproj`), conferindo formato, tipos e formas; os pesos vao para a RAM pinned.
    pub fn load(path: &str) -> Res<Self> {
        let g = Gguf::open(path).map_err(|x| format!("{path}: {x}"))?;
        let md = g.metadata();
        let s_ = |k: &str| md.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let u = |k: &str| md.get(k).and_then(|v| v.as_u64());
        if s_("general.architecture").as_deref() != Some("clip") || s_("clip.projector_type").as_deref() != Some("qwen3vl_merger") {
            return Err(format!("{path}: nao e um mmproj qwen3vl_merger (architecture {:?}, projector {:?})", s_("general.architecture"), s_("clip.projector_type")));
        }
        for (k, want) in [("clip.vision.patch_size", 16), ("clip.vision.embedding_length", D as u64), ("clip.vision.feed_forward_length", FF as u64),
                          ("clip.vision.block_count", NLAYER as u64), ("clip.vision.attention.head_count", NH as u64),
                          ("clip.vision.projection_dim", OUT as u64), ("clip.vision.spatial_merge_size", 2)] {
            if u(k) != Some(want) { return Err(format!("{path}: {k} = {:?}, esperado {want}", u(k))); }
        }
        let arr = |k: &str| md.get(k).and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|x| x.as_f32()).collect::<Vec<_>>());
        for k in ["clip.vision.image_mean", "clip.vision.image_std"] {
            if arr(k).as_deref() != Some(&[0.5, 0.5, 0.5][..]) { return Err(format!("{path}: {k} = {:?}, esperado [0.5; 3]", arr(k))); }
        }
        if md.get("clip.use_gelu") != Some(&Value::Bool(true)) { return Err(format!("{path}: clip.use_gelu = {:?} (so GELU)", md.get("clip.use_gelu"))); }
        let eps = md.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f32()).ok_or(format!("{path}: sem layer_norm_epsilon"))?;
        if !(0.0..1e-3).contains(&eps) { return Err(format!("{path}: layer_norm_epsilon {eps}")); }
        if md.get("clip.vision.is_deepstack_layers").and_then(|v| v.as_arr()).is_some_and(|a| a.iter().any(|x| x != &Value::Bool(false))) {
            return Err(format!("{path}: camadas deepstack nao suportadas"));
        }
        for t in g.tensors() {
            let known = t.name.starts_with("v.blk.") || ["v.patch_embd.weight", "v.patch_embd.weight.1", "v.patch_embd.bias", "v.position_embd.weight",
                "v.post_ln.weight", "v.post_ln.bias", "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias"].contains(&t.name.as_str());
            if !known { return Err(format!("{path}: tensor inesperado {} (pre_ln, deepstack ou outro projetor?)", t.name)); }
        }
        let get = |name: &str, ty: GgmlType, shape: &[u64]| -> Res<&[u8]> {
            let t = g.tensor(name).ok_or(format!("{path}: {name} ausente"))?;
            if t.info.ty != ty || t.info.shape != shape { return Err(format!("{path}: {name} {:?} {:?}, esperado {ty:?} {shape:?}", t.info.ty, t.info.shape)); }
            Ok(t.data)
        };
        // camadas
        let lbytes: Vec<usize> = LSECS.iter().map(|&(_, t, n)| n * esz(t)).collect();
        let (loff, lsz) = offsets(&lbytes);
        let mut lw = PinnedBuf::new(lsz * NLAYER).map_err(e)?;
        for il in 0..NLAYER {
            let dst = &mut lw.as_mut_slice()[il * lsz..][..lsz];
            for (i, &(n, ty, cnt)) in LSECS.iter().enumerate() {
                let shape: Vec<u64> = match n {
                    "attn_qkv.weight" => vec![D as u64, 3 * D as u64], "attn_out.weight" => vec![D as u64, D as u64],
                    "ffn_up.weight" => vec![D as u64, FF as u64], "ffn_down.weight" => vec![FF as u64, D as u64],
                    _ => vec![cnt as u64],
                };
                let src = get(&format!("v.blk.{il}.{n}"), ty, &shape)?;
                dst[loff[i]..][..src.len()].copy_from_slice(src);
            }
        }
        if g.info(&format!("v.blk.{NLAYER}.ln1.weight")).is_some() { return Err(format!("{path}: mais de {NLAYER} camadas")); }
        // patch, post_ln, merger
        let (p0, p1) = (get("v.patch_embd.weight", GgmlType::F16, &[16, 16, 3, D as u64])?, get("v.patch_embd.weight.1", GgmlType::F16, &[16, 16, 3, D as u64])?);
        let mut patch = vec![0u8; D * 1536 * 2];
        for o in 0..D {
            patch[o * 3072..][..1536].copy_from_slice(&p0[o * 1536..][..1536]);
            patch[o * 3072 + 1536..][..1536].copy_from_slice(&p1[o * 1536..][..1536]);
        }
        let gs: [&[u8]; GSECS] = [&patch, get("v.patch_embd.bias", GgmlType::F32, &[D as u64])?,
            get("v.post_ln.weight", GgmlType::F32, &[D as u64])?, get("v.post_ln.bias", GgmlType::F32, &[D as u64])?,
            get("mm.0.weight", GgmlType::F16, &[4 * D as u64, 4 * D as u64])?, get("mm.0.bias", GgmlType::F32, &[4 * D as u64])?,
            get("mm.2.weight", GgmlType::F16, &[4 * D as u64, OUT as u64])?, get("mm.2.bias", GgmlType::F32, &[OUT as u64])?];
        let (goff, gsz) = offsets(&gs.iter().map(|b| b.len()).collect::<Vec<_>>());
        let mut gw = PinnedBuf::new(gsz).map_err(e)?;
        for (b, &o) in gs.iter().zip(&goff) { gw.as_mut_slice()[o..][..b.len()].copy_from_slice(b); }
        let pt = get("v.position_embd.weight", GgmlType::F32, &[D as u64, (POS_SIDE * POS_SIDE) as u64])?;
        let pos = pt.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let m = Module::load(cubin::VISION).map_err(e)?;
        let f = |n: &str| m.function(n).map_err(e);
        let k = K { gemm: f("vis_gemm")?, ln: f("vis_ln")?, im2col: f("vis_im2col")?, rope: f("vis_rope")?, fa: f("vis_fa")? };
        k.fa.set_max_dynamic_smem(4 * FA_WS).map_err(e)?;
        Ok(Self { lw, loff, lsz, gw, goff, gsz, pos, eps, k, _m: m, s: Stream::new().map_err(e)?, cs: Stream::new().map_err(e)? })
    }

    /// Bytes de RAM pinned dos pesos.
    pub fn host_bytes(&self) -> usize { self.lw.bytes + self.gw.bytes }

    /// Bytes dos temporarios do encode de `cells` celulas, na ordem em que `encode` os aloca (pesos de fora e de duas
    /// camadas, imagem, x, hb, big, q/k/v), e da saida.
    fn sizes(&self, cells: usize) -> ([usize; 10], usize) {
        let n = cells * 4;
        let qkv = NH * n.next_multiple_of(64) * 80 * 2;
        ([self.gsz, self.lsz, self.lsz, 3 * n * 256 * 4, n * D * 4, n * D * 2, n * 3 * D * 4, qkv, qkv, qkv].map(|b| b.max(256)), (cells * OUT * 4).max(256))
    }

    /// VRAM que o encode de uma imagem de `cells` celulas pede ao driver, com `lent` bytes emprestados (`Model::lend_cols`)
    /// para os temporarios.
    pub fn need(&self, cells: usize, lent: usize) -> usize {
        let (t, out) = self.sizes(cells);
        king_cuda::arena_need(&t, lent) + out.next_multiple_of(2 << 20)
    }

    /// Roda o encoder: [celulas][2048] f32 na GPU, na ordem das celulas do prompt. `free`: VRAM livre agora (o encode
    /// recusa se sobrar menos que `crate::min_free()`). `lent`: memoria emprestada (`Model::lend_cols`) que os temporarios
    /// usam antes de pedir VRAM ao driver; a saida nunca fica nela.
    pub fn encode(&self, p: &Prepared, free: usize, lent: Option<(u64, usize)>) -> Res<DevBuf> {
        let (gw, gh) = (p.w / 16, p.h / 16);
        let n = gw * gh;
        let np = n.next_multiple_of(64);
        let need = self.need(n / 4, lent.map_or(0, |l| l.1));
        if free < need + crate::min_free() {
            return Err(format!("imagem {}x{} ({} celulas): o encoder pede {} MiB de VRAM e ha {} MiB livres (minimo {} MiB; KING_IMAGE_MAX_TOKENS menor reduz)",
                               p.w, p.h, n / 4, need >> 20, free >> 20, crate::min_free() >> 20));
        }
        let (s, cs) = (&self.s, &self.cs);
        let (sz, osz) = self.sizes(n / 4);
        let out = DevBuf::new(osz).map_err(e)?;
        // os temporarios numa arena: no emprestimo primeiro, o resto em regioes que voltam ao driver no fim
        let ar = king_cuda::Arena::open();
        if let Some((base, cap)) = lent { ar.lend(base, cap); }
        let mut it = sz.into_iter();
        let mut nb = || DevBuf::new(it.next().unwrap()).map_err(e);
        let (gd, lb) = (nb()?, [nb()?, nb()?]);
        let (img, x, hb, big) = (nb()?, nb()?, nb()?, nb()?);
        let qkv = [nb()?, nb()?, nb()?];
        drop(ar);
        debug_assert_eq!(img.bytes, p.px.len() * 4);
        let (eg, ready, free_) = (Event::new().map_err(e)?, [Event::new().map_err(e)?, Event::new().map_err(e)?], [Event::new().map_err(e)?, Event::new().map_err(e)?]);
        cs.copy_htod_raw(gd.ptr, &self.gw.as_slice()[..self.gsz]).map_err(e)?;
        cs.record(&eg).map_err(e)?;
        cs.copy_htod_raw(lb[0].ptr, &self.lw.as_slice()[..self.lsz]).map_err(e)?;
        cs.record(&ready[0]).map_err(e)?;
        s.copy_htod(&img, &p.px).map_err(e)?;
        s.copy_htod(&x, &pos_embd(&self.pos, gw, gh)).map_err(e)?;
        for b in &qkv { s.memset(b, 0).map_err(e)?; }
        s.wait(&eg).map_err(e)?;
        let g = |i: usize| gd.ptr + self.goff[i] as u64;
        // patch: im2col (K = 1536, os dois kernels) e matmul com o bias, somado a posicao que ja esta em x
        // SAFETY: vis_im2col(const float*, half*, int W, int H); grid n.
        unsafe {
            let (mut a, mut b, mut w, mut h) = (img.ptr, big.ptr, p.w as i32, p.h as i32);
            s.launch(self.k.im2col, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(b), arg!(w), arg!(h)]).map_err(e)?;
        }
        self.gemm(big.ptr, g(0), g(1), x.ptr, n, D, 1536, 2)?;
        for il in 0..NLAYER {
            if il + 1 < NLAYER {
                let j = (il + 1) & 1;
                cs.wait(&free_[j]).map_err(e)?;
                cs.copy_htod_raw(lb[j].ptr, &self.lw.as_slice()[(il + 1) * self.lsz..][..self.lsz]).map_err(e)?;
                cs.record(&ready[j]).map_err(e)?;
            }
            s.wait(&ready[il & 1]).map_err(e)?;
            let w = |i: usize| lb[il & 1].ptr + self.loff[i] as u64;
            self.ln(x.ptr, w(0), w(1), hb.ptr, n)?;
            self.gemm(hb.ptr, w(2), w(3), big.ptr, n, 3 * D, D, 0)?;
            // SAFETY: vis_rope(const float*, half* Q, half* K, half* V, int NP, int gw) e vis_fa(Q, K, V, half* O, int N, int NP,
            // float); O no hb (o ln1 ja foi consumido pelo qkv).
            unsafe {
                let (mut a, mut q, mut k, mut v, mut npp, mut gww) = (big.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, np as i32, gw as i32);
                s.launch(self.k.rope, Launch { grid: (n as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(a), arg!(q), arg!(k), arg!(v), arg!(npp), arg!(gww)]).map_err(e)?;
                let (mut o, mut nn, mut sc) = (hb.ptr, n as i32, 1.0f32 / (DH as f32).sqrt());
                s.launch(self.k.fa, Launch { grid: (n.div_ceil(64) as u32, NH as u32, 1), block: (128, 1, 1), smem: 4 * FA_WS },
                         &mut [arg!(q), arg!(k), arg!(v), arg!(o), arg!(nn), arg!(npp), arg!(sc)]).map_err(e)?;
            }
            self.gemm(hb.ptr, w(4), w(5), x.ptr, n, D, D, 2)?;
            self.ln(x.ptr, w(6), w(7), hb.ptr, n)?;
            self.gemm(hb.ptr, w(8), w(9), big.ptr, n, FF, D, 1 | 4)?;
            self.gemm(big.ptr, w(10), w(11), x.ptr, n, D, FF, 2)?;
            s.record(&free_[il & 1]).map_err(e)?;
        }
        // post_ln e merger: 4 patches seguidos = uma celula [4608]
        self.ln(x.ptr, g(2), g(3), hb.ptr, n)?;
        self.gemm(hb.ptr, g(4), g(5), big.ptr, n / 4, 4 * D, 4 * D, 1 | 4)?;
        self.gemm(big.ptr, g(6), g(7), out.ptr, n / 4, OUT, 4 * D, 0)?;
        s.sync().map_err(e)?;
        cs.sync().map_err(e)?;
        Ok(out)
    }

    fn ln(&self, x: u64, w: u64, b: u64, out: u64, n: usize) -> Res<()> {
        let (mut x, mut w, mut b, mut o, mut nn, mut ep) = (x, w, b, out, n as i32, self.eps);
        // SAFETY: vis_ln(const float* X, const float* w, const float* b, half* out, int N, float eps); 8 linhas por bloco.
        unsafe { self.s.launch(self.k.ln, Launch { grid: (n.div_ceil(8) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(x), arg!(w), arg!(b), arg!(o), arg!(nn), arg!(ep)]).map_err(e) }
    }

    /// Y[n][m] = A[n] . W[m] + bias[m] (`fl` como no vis_gemm: 1 GELU, 2 soma no Y f32, 4 Y f16).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: u64, w: u64, bias: u64, y: u64, n: usize, m: usize, k: usize, fl: i32) -> Res<()> {
        assert!(k % 8 == 0);
        let (mut a, mut w, mut b, mut y, mut nn, mut mm, mut kk, mut f) = (a, w, bias, y, n as i32, m as i32, k as i32, fl);
        // SAFETY: vis_gemm(const half* A, const half* W, const float* bias, void* Y, int N, int M, int K, int fl).
        unsafe {
            self.s.launch(self.k.gemm, Launch { grid: (m.div_ceil(128) as u32, n.div_ceil(128) as u32, 1), block: (256, 1, 1), smem: 0 },
                          &mut [arg!(a), arg!(w), arg!(b), arg!(y), arg!(nn), arg!(mm), arg!(kk), arg!(f)]).map_err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O tamanho de entrada do llama.cpp: a foto de 1024x614 do teste de referencia (logs/vision_ref.log) vira 1024x608 =
    /// 32 x 19 celulas; grande demais reduz para caber no teto; pequena demais aumenta.
    #[test]
    fn smart_size_like_llama() {
        let (mn, mx) = (8 * 1024, 4096 * 1024);
        assert_eq!(smart_size(1024, 614, mn, mx), (1024, 608));
        assert_eq!(smart_size(48, 48, mn, mx), (96, 96));
        assert_eq!(smart_size(4000, 3000, mn, mx), (2336, 1760));
        assert_eq!(smart_size(16, 16, mn, mx), (96, 96));
        let (w, h) = smart_size(5000, 100, mn, 64 * 1024);
        assert!(w * h <= 64 * 1024 && w % 32 == 0 && h % 32 == 0, "{w}x{h}");
    }

    /// Resize bicubico: tamanho igual copia; uma imagem constante continua constante; o peso de cada saida soma 2^22
    /// (com o arredondamento do Pillow, +-1 por termo).
    #[test]
    fn bicubic_basics() {
        let src: Vec<u8> = (0..7 * 5 * 3).map(|i| (i * 37 % 251) as u8).collect();
        assert_eq!(resize_bicubic(&src, 7, 5, 7, 5), src);
        let flat = vec![200u8; 9 * 4 * 3];
        assert!(resize_bicubic(&flat, 9, 4, 5, 11).iter().all(|&v| v == 200));
        for (i, o) in [(10, 3), (3, 10), (1024, 608)] {
            let (b, k, ks) = bicubic_weights(i, o);
            for (xx, &(_, n)) in b.iter().enumerate() {
                let s: i64 = k[xx * ks..][..n].iter().map(|&v| v as i64).sum();
                assert!((s - (1 << PREC)).abs() <= n as i64, "{i}->{o} saida {xx}: {s}");
            }
        }
    }

    /// O encoder contra o dump do llama.cpp (`MTMD_DEBUG_EMBEDDINGS=arquivo` no llama-mtmd-cli, com `--no-mmproj-offload`:
    /// o encoder dele na GPU acumula em f16 e fica longe de ambos, pior celula ~0,95): `KING_MMPROJ` e `KING_VIS_REF`, um
    /// diretorio com `img.rgb` ([i32 w][i32 h][RGB8], a mesma imagem em PNG para o llama.cpp) e `emb.bin`
    /// ([i32 n][i32 2048][f32]). Pula sem eles. Na foto de 1024x614: cos 0,999995, pior celula 0,9976.
    #[test]
    fn encode_matches_llama() {
        let (Ok(mp), Ok(dir)) = (std::env::var("KING_MMPROJ"), std::env::var("KING_VIS_REF")) else { eprintln!("SKIP: KING_MMPROJ / KING_VIS_REF"); return };
        let dev = king_cuda::Device::new().unwrap();
        let raw = std::fs::read(format!("{dir}/img.rgb")).unwrap();
        let (w, h) = (i32::from_le_bytes(raw[..4].try_into().unwrap()) as usize, i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize);
        let t0 = std::time::Instant::now();
        let v = Vision::load(&mp).unwrap();
        eprintln!("load {:.2} s, {} MiB pinned", t0.elapsed().as_secs_f64(), v.host_bytes() >> 20);
        let p = prepare(&raw[8..], w, h, max_tokens()).unwrap();
        let mut best = f64::MAX;
        let mut out = None;
        // a segunda passada com os temporarios num emprestimo sujo (`Model::lend_cols`) e pedacos fora dele: bit a bit igual
        let lend = DevBuf::new(64 << 20).unwrap();
        v.s.memset(&lend, 0xff).unwrap();
        let mut first = None;
        for i in 0..3 {
            let t0 = std::time::Instant::now();
            let o = v.encode(&p, dev.mem_info().unwrap().0, (i == 1).then_some((lend.ptr, lend.bytes))).unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
            let g = crate::download(&v.s, &o, p.cells() * OUT).unwrap();
            match &first { None => first = Some(g), Some(f) => assert!(f == &g, "passada {i} diferente da primeira") }
            out = Some(o);
        }
        let got = crate::download(&v.s, out.as_ref().unwrap(), p.cells() * OUT).unwrap();
        let rf = std::fs::read(format!("{dir}/emb.bin")).unwrap();
        let (n, d) = (i32::from_le_bytes(rf[..4].try_into().unwrap()) as usize, i32::from_le_bytes(rf[4..8].try_into().unwrap()) as usize);
        assert_eq!((n, d), (p.cells(), OUT), "{}x{} -> {:?}", p.w, p.h, p.grid());
        let want: Vec<f32> = rf[8..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (mx, cos) = crate::compare(&got, &want);
        let worst = (0..n).map(|i| crate::compare(&got[i * d..][..d], &want[i * d..][..d]).1).fold(1.0, f64::min);
        let amax = want.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let mut cs: Vec<(f64, usize)> = (0..n).map(|i| (crate::compare(&got[i * d..][..d], &want[i * d..][..d]).1, i)).collect();
        cs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let nrm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mean_n = (0..n).map(|i| nrm(&want[i * d..][..d])).sum::<f32>() / n as f32;
        for &(c, i) in &cs[..3] { eprintln!("celula {i} ({}, {}): cos {c:.5}, |ref| {:.2}, |king| {:.2} (media {mean_n:.2})", i % p.grid().0, i / p.grid().0, nrm(&want[i * d..][..d]), nrm(&got[i * d..][..d])); }
        eprintln!("mediana {:.6}, p10 {:.6}", cs[n / 2].0, cs[n / 10].0);
        eprintln!("{}x{} ({} celulas): encode {:.1} ms; max |d| {mx:.4} (|ref| max {amax:.2}), cos {cos:.6}, pior celula {worst:.6}", p.w, p.h, n, best * 1e3);
        assert!(cos > 0.999 && worst > 0.99, "cos {cos}, pior {worst}");
    }

    /// Posicao: 48x48 e a tabela (na ordem do merge); com interpolacao os cantos sao os da tabela.
    #[test]
    fn pos_embd_corners() {
        let tab: Vec<f32> = (0..POS_SIDE * POS_SIDE * D).map(|i| (i % 9973) as f32 * 0.001).collect();
        let p = pos_embd(&tab, 48, 48);
        // celula 0 = patches (0,0), (0,1), (1,0), (1,1)
        assert_eq!(&p[D..2 * D], &tab[D..2 * D]);
        assert_eq!(&p[2 * D..3 * D], &tab[48 * D..49 * D]);
        let (gw, gh) = (64, 38);
        let p = pos_embd(&tab, gw, gh);
        let last = &tab[(48 * 48 - 1) * D..];
        // patch (gh - 1, gw - 1) = ultimo sub-patch da ultima celula
        let got = &p[(gw * gh - 1) * D..];
        assert!(got.iter().zip(last).all(|(a, b)| (a - b).abs() < 1e-4));
        assert!(p[..D].iter().zip(&tab[..D]).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
