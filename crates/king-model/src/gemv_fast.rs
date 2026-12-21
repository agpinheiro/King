//! (F3) GEMV no teto de banda (kernel em `kernels/gemv_fast.cu`) sobre pesos re-arrumados na carga.
//!
//! `repack` troca so a ordem dos bytes quantizados (mesmos bits do GGUF): a matriz vira "unidades" de uma lane
//! (1 bloco; 2 blocos no Q8_0; 4 f32), 32 unidades formam um tile, e cada pedaco de 16 B da unidade vira um plano
//! lane-major â€” toda leitura do warp e de 512 B contiguos. Ativacao em f32 na smem: mesma matematica do F2.
use king_cuda::{Function, Launch, Module, Stream, arg, cubin};
use king_quant::GgmlType;

fn bad(msg: String) -> king_cuda::Error {
    king_cuda::Error { code: -1, msg }
}

/// (elementos por unidade, bytes por unidade, bytes de cauda). Pedacos de 16 B primeiro, cauda (2/4/8 B) depois.
/// IQ3_S: o bloco de 110 B ocupa 112 (2 B de zeros no fim), sete pedacos inteiros.
fn unit(ty: GgmlType) -> Option<(usize, usize, usize)> {
    Some(match ty {
        GgmlType::F32 => (4, 16, 0),
        GgmlType::Q8_0 => (64, 68, 4),
        GgmlType::Q4K => (256, 144, 0),
        GgmlType::Q5K => (256, 176, 0),
        GgmlType::Q6K => (256, 210, 2),
        GgmlType::IQ4XS => (256, 136, 8),
        GgmlType::IQ3S => (256, 112, 0),
        _ => return None,
    })
}

pub fn supported(ty: GgmlType) -> bool { unit(ty).is_some() }

/// Linhas de `u` unidades que nao cabem nos modos de tile (uma linha = U/32 tiles, ou 32/U linhas por tile): kernel `_seg`.
fn seg(u: usize) -> bool { u % 32 != 0 && 32 % u != 0 }

/// Bytes de uma matriz `rows x cols` repacked (unidades arredondadas para tiles de 32, com zeros).
pub fn packed_len(ty: GgmlType, rows: usize, cols: usize) -> usize {
    let (uel, ub, _) = unit(ty).expect("tipo sem kernel rapido");
    (rows * (cols / uel)).div_ceil(32) * 32 * ub
}

/// Bytes do GGUF (`rows` linhas de `cols`) -> layout de tiles. Mesmos bits, ordem diferente.
pub fn repack(ty: GgmlType, src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> { repack_in(ty, src, rows, cols, false) }

/// `repack` com as unidades na ordem "L16": blocos de 16 linhas e, dentro deles, iu-major ([iu][linha]); um tile de 32
/// unidades fica sendo 2 iu das mesmas 16 linhas, e o few (mma de 16 linhas) le o estagio inteiro de um trecho contiguo
/// (gate+up de 590 para 712 GB/s). Pede `rows` multiplo de 16 e um numero par de unidades por linha.
/// Layout L16 nas matrizes do Muse e do drafter, so com `QR_L16=1`: muda a ordem da soma do GEMV do decode e o
/// `greedy_matches_golden` (no limite do ruido) deixa de passar por 0,007 de margem, entao nao e o padrao.
pub fn l16_on() -> bool { std::env::var("QR_L16").is_ok_and(|v| v == "1") }
/// `repack_l16` ou `repack` conforme `l16_on`.
pub fn repack_muse(ty: GgmlType, src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> { repack_in(ty, src, rows, cols, l16_on()) }
pub fn repack_l16(ty: GgmlType, src: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> { repack_in(ty, src, rows, cols, true) }

/// Posicao (em unidades) da unidade `iu` da linha `row` no layout L16 ou no linear.
fn upos(row: usize, iu: usize, u_row: usize, l16: bool) -> usize {
    if l16 { (row / 16) * 16 * u_row + iu * 16 + row % 16 } else { row * u_row + iu }
}

fn repack_in(ty: GgmlType, src: &[u8], rows: usize, cols: usize, l16: bool) -> Result<Vec<u8>, String> {
    let (uel, ub, tail) = unit(ty).ok_or(format!("{ty:?}: sem kernel rapido"))?;
    if l16 && (rows % 16 != 0 || (cols / uel) % 2 != 0) { return Err(format!("{ty:?}: o layout L16 pede linhas multiplo de 16 e unidades pares ({rows} x {cols})")); }
    if cols % uel != 0 { return Err(format!("{ty:?}: cols {cols} nao e multiplo de {uel}")); }
    if src.len() != rows * ty.row_bytes(cols) { return Err(format!("{ty:?}: {} bytes, esperava {}", src.len(), rows * ty.row_bytes(cols))); }
    let u_row = cols / uel; // qualquer: fora de {multiplos, divisores de 32} o kernel e o `_seg`
    let nch = (ub - tail) / 16;
    let tile = 32 * ub;
    let mut out = vec![0u8; packed_len(ty, rows, cols)];
    let mut u = vec![0u8; ub];
    let sb = ty.row_bytes(uel); // bytes de uma unidade no GGUF (= ub, menos no IQ3_S)
    for si in 0..rows * u_row {
        let i = upos(si / u_row, si % u_row, u_row, l16);
        let s = &src[si * sb..(si + 1) * sb]; // 1 unidade = sb bytes consecutivos (2 blocos Q8_0 = 68, 1 bloco nos demais)
        match ty {
            GgmlType::Q8_0 => { // [d0 q0 d1 q1] -> [q0 q1 d0 d1]
                u[..32].copy_from_slice(&s[2..34]); u[32..64].copy_from_slice(&s[36..68]);
                u[64..66].copy_from_slice(&s[0..2]); u[66..68].copy_from_slice(&s[34..36]);
            }
            GgmlType::IQ4XS => { u[..128].copy_from_slice(&s[8..]); u[128..].copy_from_slice(&s[..8]); } // cabecalho vira cauda
            GgmlType::IQ3S => { u[..108].copy_from_slice(&s[2..]); u[108..110].copy_from_slice(&s[..2]); } // d no fim, u[110..112] = 0
            _ => u.copy_from_slice(s),
        }
        let (t, lane) = (i / 32, i % 32);
        let base = t * tile;
        for k in 0..nch { out[base + k * 512 + lane * 16..][..16].copy_from_slice(&u[16 * k..16 * k + 16]); }
        if tail > 0 { out[base + nch * 512 + lane * tail..][..tail].copy_from_slice(&u[16 * nch..]); }
    }
    Ok(out)
}

/// `n` matrizes repacked por `f(i)`, concatenadas em ordem; as threads pegam faixas contiguas.
fn par_concat(n: usize, f: impl Fn(usize) -> Result<Vec<u8>, String> + Sync) -> Result<Vec<u8>, String> {
    let nt = std::thread::available_parallelism().map_or(4, |t| t.get()).min(n).max(1);
    let per = n.div_ceil(nt);
    let parts: Vec<Result<Vec<u8>, String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nt).map(|t| { let f = &f; sc.spawn(move || {
            let mut out = Vec::new();
            for i in t * per..((t + 1) * per).min(n) { out.extend(f(i)?); }
            Ok(out)
        }) }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("thread de repack morreu".into()))).collect()
    });
    let mut out = Vec::new();
    for p in parts { out.extend(p?); }
    Ok(out)
}

/// Experts gate+up de um tensor: por especialista, as `rows` linhas do gate seguidas das do up, repacked como UMA
/// matriz de `2*rows` (um lancamento calcula os dois; saida `[gate | up]` por especialista).
pub fn repack_gate_up(ty: GgmlType, gate: &[u8], up: &[u8], n_expert: usize, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let eb = rows * ty.row_bytes(cols);
    if gate.len() != n_expert * eb || up.len() != n_expert * eb { return Err("gate/up com tamanhos diferentes".into()); }
    par_concat(n_expert, |e| repack(ty, &[&gate[e * eb..(e + 1) * eb], &up[e * eb..(e + 1) * eb]].concat(), 2 * rows, cols))
}

/// Varias matrizes consecutivas (`n` especialistas / camadas), cada uma repacked.
pub fn repack_many(ty: GgmlType, src: &[u8], n: usize, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let eb = rows * ty.row_bytes(cols);
    if src.len() != n * eb { return Err(format!("{} bytes, esperava {}", src.len(), n * eb)); }
    par_concat(n, |e| repack(ty, &src[e * eb..(e + 1) * eb], rows, cols))
}

/// Blocos que um lancamento deve ter, no minimo, antes de J voltar a 16 (2 por SM da 3090).
const TARGET_BLOCKS: usize = 164;

/// Limite de smem dinamica por bloco: ~96 KiB (precisa do atributo; 1 bloco por SM), ou 48 KiB com QR_BIGSMEM=0.
/// Colunas por lancamento no `gemv_t` (QR_NT, padrao 8; kernels de 1-4 e 8).
pub fn nt_max() -> usize { std::env::var("QR_NT").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(1, 8) }
fn tname(ty: GgmlType) -> king_cuda::Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q4K => "q4_k",
        GgmlType::Q5K => "q5_k",
        GgmlType::Q6K => "q6_k",
        GgmlType::IQ4XS => "iq4_xs",
        GgmlType::IQ3S => "iq3_s",
        _ => return Err(bad(format!("gemv_fast: {ty:?} sem kernel"))),
    })
}
fn smem_limit() -> usize { if std::env::var("QR_BIGSMEM").is_ok_and(|v| v == "0") { 48 * 1024 } else { 96 * 1024 } }

/// (warps por bloco, tiles em voo por warp) - espelha `C<TY>` em gemv_fast.cu.
fn cfg(ty: GgmlType) -> (usize, usize) {
    match ty {
        GgmlType::F32 => (4, 6),
        GgmlType::Q8_0 => (4, 3),
        GgmlType::Q4K | GgmlType::IQ4XS | GgmlType::IQ3S => (4, 2),
        _ => (4, 1),
    }
}

/// smem de um lancamento com `nt` colunas de x: `nt` areas de x e o anel de tiles (mesma conta do kernel).
fn smem_nt(ty: GgmlType, cols: usize, int8: bool, nt: usize, nw: usize, p: usize) -> usize {
    let (uel, ub, _) = unit(ty).unwrap();
    let u = cols / uel;
    let xwords = if int8 { ((u * (uel + 16)).div_ceil(4) + u * (2 * (uel / 32).max(1) + 1)).div_ceil(4) * 4 }
                 else { (u * (uel + if ty == GgmlType::F32 { 0 } else { 4 }) + cols / 32).div_ceil(4) * 4 };
    xwords * 4 * nt + nw * p * 32 * ub
}

/// Floats da imagem int8 de um x de `cols` (unidades de 256) feita por `Fast::quant_x`: o que o prologo int8 do kernel
/// poe na smem (mesma conta do `smem_nt`).
pub fn xq_words(cols: usize) -> usize { let u = cols / 256; ((u * 272).div_ceil(4) + u * 17).div_ceil(4) * 4 }

/// `int8`: x quantizado em int8 por sub-bloco de 32 (como o Q8_1 do llama.cpp) + dp4a; erro ~1e-3 relativo.
/// `!int8`: x em f32, igual ao F2 a 1e-5. O F32 (roteador) e sempre f32.
/// `auto` (padrao): f32 em Q8_0 e Q6_K quando cabe na smem (medido 756/826/830 contra 654/757/719 GB/s em int8),
/// `int8` nos demais; com `auto = false` vale `int8` como esta (usado nos testes e no A/B do bench).
pub struct Fast { m: Module, pub int8: bool, pub auto: bool }

impl Fast {
    pub fn new() -> king_cuda::Result<Self> { Ok(Self { m: Module::load(cubin::GEMV_FAST)?, int8: true, auto: true }) }

    fn smem_of(&self, ty: GgmlType, rows: usize, cols: usize, int8: bool) -> usize {
        let _ = rows;
        let (nw, p) = self.wp(ty).unwrap_or_else(|| cfg(ty));
        smem_nt(ty, cols, int8, 1, nw, p)
    }

    fn use_int8(&self, ty: GgmlType, rows: usize, cols: usize) -> bool {
        if ty == GgmlType::F32 { return false; }
        if !self.auto { return self.int8; }
        let f32_ok = self.smem_of(ty, rows, cols, false) <= smem_limit();
        !(matches!(ty, GgmlType::Q8_0 | GgmlType::Q6K) && f32_ok)
    }

    fn func(&self, ty: GgmlType, int8: bool, nt: usize, sw: bool) -> king_cuda::Result<Function> { self.func_seg(ty, int8, nt, sw, false) }

    fn func_seg(&self, ty: GgmlType, int8: bool, nt: usize, sw: bool, sg: bool) -> king_cuda::Result<Function> {
        let n = match ty {
            GgmlType::F32 if sw => return Err(bad("gemv_fast: F32 sem variante swiglu".into())),
            GgmlType::F32 if nt > 1 => return self.m.function(&format!("gemv_fast_f32_n{nt}")),
            GgmlType::F32 => return self.m.function("gemv_fast_f32"),
            _ => tname(ty)?,
        };
        let sfx = if sw { "_sw" } else { "" };
        if sg {
            if nt > 1 { return Err(bad(format!("gemv_fast {ty:?}: linha fora dos tiles so com 1 coluna"))); }
            return self.m.function(&format!("gemv_fast{}_{n}{sfx}_seg", if int8 { "8" } else { "" }));
        }
        if nt > 1 { return self.m.function(&format!("gemv_fast{}_{n}{sfx}_n{nt}", if int8 { "8" } else { "" })); }
        self.m.function(&format!("gemv_fast{}_{n}{sfx}{}", if int8 { "8" } else { "" }, if sw { String::new() } else { self.wp_suffix(ty) }))
    }

    /// Varredura (W,P) so para Q8_0: `QR_WP=w,p` escolhe a variante `_w{w}p{p}` (ver SWEEP em gemv_fast.cu).
    fn wp(&self, ty: GgmlType) -> Option<(usize, usize)> {
        if ty != GgmlType::Q8_0 { return None; }
        let v = std::env::var("QR_WP").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    }
    fn wp_suffix(&self, ty: GgmlType) -> String { self.wp(ty).map_or(String::new(), |(w, p)| format!("_w{w}p{p}")) }

    /// `y[0..rows] = W x` com `w` repacked (ponteiro de dispositivo).
    pub fn gemv(&self, s: &Stream, ty: GgmlType, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.batch(s, ty, w, 0, 1, x, 0, y, rows, cols)
    }

    /// HC_UP fundido (hc_split + hc_up + hc_pre): `w` = Q6_K 8192x256 com as linhas permutadas (linha e*4+s = s*2048+e),
    /// `li` = 260 f32 crus do hc_down, `xn` = [4][2048]; escreve `a[2048]` e `inject[4]`.
    pub fn hc_up(&self, s: &Stream, w: u64, li: u64, xn: u64, a: u64, inject: u64) -> king_cuda::Result<()> {
        let (ty, rows, cols) = (GgmlType::Q6K, 8192usize, 256usize);
        let target = std::env::var("QR_TB").ok().and_then(|v| v.parse().ok()).unwrap_or(TARGET_BLOCKS);
        let jpw = std::env::var("QR_J").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| (rows / 32).div_ceil(4 * target).clamp(1, 16));
        let smem = self.smem_of(ty, rows, cols, false);
        let (mut wp, mut ids, mut x, mut xs, mut y, mut rows_, mut u_, mut j_, mut mb) = (w, 0u64, li, 0i64, 0u64, rows as i32, 1i32, jpw as i32, packed_len(ty, rows, cols) as i64);
        let (mut xn, mut a, mut inj) = (xn, a, inject);
        let cfg = Launch { grid: ((rows / 32).div_ceil(4 * jpw) as u32, 1, 1), block: (128, 1, 1), smem: smem as u32 };
        // SAFETY: assinatura de gemv_fast_q6_k_hcup em gemv_fast.cu.
        unsafe { s.launch(self.m.function("gemv_fast_q6_k_hcup")?, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(xn), arg!(a), arg!(inj)]) }
    }

    /// `hc_up` para `nt` tokens num lancamento (os pesos saem da DRAM uma vez): token t le `li + t*260`, `xn + t*8192` e
    /// escreve `a + t*2048`, `inject + t*4`; mesma conta do `hc_up` por coluna.
    pub fn hc_up_t(&self, s: &Stream, w: u64, li: u64, xn: u64, a: u64, inject: u64, nt: usize) -> king_cuda::Result<()> {
        if nt == 1 { return self.hc_up(s, w, li, xn, a, inject); }
        if !matches!(nt, 2..=4 | 8) { return Err(bad(format!("hc_up_t: nt {nt}"))); }
        let (ty, rows, cols) = (GgmlType::Q6K, 8192usize, 256usize);
        let target = std::env::var("QR_TB").ok().and_then(|v| v.parse().ok()).unwrap_or(TARGET_BLOCKS);
        let jpw = std::env::var("QR_J").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| (rows / 32).div_ceil(4 * target).clamp(1, 16));
        let (nw, p) = cfg(ty);
        let smem = smem_nt(ty, cols, false, nt, nw, p);
        let (mut wp, mut ids, mut x, mut xs, mut y, mut rows_, mut u_, mut j_, mut mb) = (w, 0u64, li, 260i64, 0u64, rows as i32, 1i32, jpw as i32, packed_len(ty, rows, cols) as i64);
        let (mut xn, mut a, mut inj) = (xn, a, inject);
        let cfg = Launch { grid: ((rows / 32).div_ceil(4 * jpw) as u32, 1, 1), block: (128, 1, 1), smem: smem as u32 };
        // SAFETY: assinatura de gemv_fast_q6_k_hcup_n* em gemv_fast.cu.
        unsafe { s.launch(self.m.function(&format!("gemv_fast_q6_k_hcup_n{nt}"))?, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(xn), arg!(a), arg!(inj)]) }
    }

    /// `nt` colunas de x (`x + t*x_stride`, f32) contra a mesma matriz: `y[t*rows + r]`. Cada coluna faz a mesma conta e no
    /// mesmo modo (f32/int8) do `gemv` de uma coluna; colunas que nao cabem juntas na smem viram varios lancamentos.
    pub fn gemv_t(&self, s: &Stream, ty: GgmlType, w: u64, x: u64, x_stride: usize, y: u64, rows: usize, cols: usize, nt: usize) -> king_cuda::Result<()> {
        self.gemv_t_sw(s, ty, w, x, x_stride, y, rows, cols, nt, false)
    }

    /// `gemv_t` com `sw`: x e a linha `[gate(cols) | up(cols)]` de cada coluna e o kernel monta `silu(gate)*up` (swiglu fundido).
    pub fn gemv_t_sw(&self, s: &Stream, ty: GgmlType, w: u64, x: u64, x_stride: usize, y: u64, rows: usize, cols: usize, nt: usize, sw: bool) -> king_cuda::Result<()> {
        let int8 = self.use_int8(ty, rows, cols);
        let (nw, p) = cfg(ty);
        let mut c0 = 0;
        while c0 < nt {
            // kernels de 1-4 e 8 colunas; QR_NT limita (padrao 8)
            let mut n = (nt - c0).min(nt_max());
            while n > 1 && (!matches!(n, 1..=4 | 8) || smem_nt(ty, cols, int8, n, nw, p) > smem_limit()) { n -= 1; }
            let (xx, yy) = (x + (c0 * x_stride * 4) as u64, y + (c0 * rows * 4) as u64);
            if n == 1 { self.batch_y_sw(s, ty, w, 0, 1, xx, 0, 1, yy, rows, cols, sw)?; } else { self.launch_cols(s, ty, w, xx, x_stride, yy, rows, cols, n, sw)?; }
            c0 += n;
        }
        Ok(())
    }

    fn launch_cols(&self, s: &Stream, ty: GgmlType, w: u64, x: u64, x_stride: usize, y: u64, rows: usize, cols: usize, nt: usize, sw: bool) -> king_cuda::Result<()> {
        let (uel, _, _) = unit(ty).ok_or_else(|| bad(format!("gemv_fast: {ty:?} sem kernel")))?;
        let u = cols / uel;
        if seg(u) { return Err(bad(format!("gemv_fast {ty:?}: {u} unidades por linha so com 1 coluna"))); }
        let rpj = if u >= 32 { 1 } else { 32 / u };
        let jobs = rows.div_ceil(rpj);
        let int8 = self.use_int8(ty, rows, cols);
        let (nw, p) = cfg(ty);
        let target = std::env::var("QR_TB").ok().and_then(|v| v.parse().ok()).unwrap_or(TARGET_BLOCKS);
        let jpw: usize = std::env::var("QR_J").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| jobs.div_ceil(nw * target).clamp(1, 16));
        let smem = smem_nt(ty, cols, int8, nt, nw, p);
        let func = self.func(ty, int8, nt, sw)?;
        if smem > 48 * 1024 { func.set_max_dynamic_smem(smem as u32)?; }
        let (mut wp, mut ids, mut x, mut y, mut j_, mut yd) = (w, 0u64, x, y, jpw as i32, 1i32);
        let (mut xs, mut rows_, mut u_, mut mb) = (x_stride as i64, rows as i32, u as i32, packed_len(ty, rows, cols) as i64);
        let cfg = Launch { grid: (jobs.div_ceil(nw * jpw) as u32, 1, 1), block: (nw as u32 * 32, 1, 1), smem: smem as u32 };
        // SAFETY: assinatura de gemv_fast_*_n*: (w, ids, x, x_stride, y, rows, U, J, mat_bytes, ydiv).
        unsafe { s.launch(func, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(yd)]) }
    }

    /// Experts do prefill agrupados: `ng` grupos de 4 colunas, o grupo g multiplica a matriz `ids[g]` pelas colunas
    /// `x + (4g + c)*x_stride` e escreve `y[(4g + c)*rows + r]` (o peso sai da DRAM uma vez para as 4). Cada coluna faz a
    /// mesma conta do `batch_y` de uma coluna (mesmo modo f32/int8). `sw` como no `batch_y_sw`.
    pub fn group4(&self, s: &Stream, ty: GgmlType, w: u64, ids: u64, ng: usize, x: u64, x_stride: usize, y: u64,
                  rows: usize, cols: usize, sw: bool) -> king_cuda::Result<()> {
        let (uel, _, _) = unit(ty).ok_or_else(|| bad(format!("gemv_fast: {ty:?} sem kernel")))?;
        let u = cols / uel;
        if seg(u) { return Err(bad(format!("gemv_fast {ty:?}: {u} unidades por linha so com 1 coluna"))); }
        let rpj = if u >= 32 { 1 } else { 32 / u };
        let jobs = rows.div_ceil(rpj);
        let int8 = self.use_int8(ty, rows, cols);
        let (nw, p) = cfg(ty);
        let smem = smem_nt(ty, cols, int8, 4, nw, p);
        if smem > smem_limit() { return Err(bad(format!("gemv_fast {ty:?} x4: smem {smem} B"))); }
        let jpw = std::env::var("QR_JG").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize);
        let func = self.func(ty, int8, 4, sw)?;
        if smem > 48 * 1024 { func.set_max_dynamic_smem(smem as u32)?; }
        let (mut wp, mut ids, mut x, mut y, mut j_, mut yd) = (w, ids, x, y, jpw as i32, 1i32);
        let (mut xs, mut rows_, mut u_, mut mb) = (x_stride as i64, rows as i32, u as i32, packed_len(ty, rows, cols) as i64);
        let cfg = Launch { grid: (jobs.div_ceil(nw * jpw) as u32, ng as u32, 1), block: (nw as u32 * 32, 1, 1), smem: smem as u32 };
        // SAFETY: assinatura de gemv_fast_*_n4: (w, ids, x, x_stride, y, rows, U, J, mat_bytes, ydiv).
        unsafe { s.launch(func, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(yd)]) }
    }

    /// `nmat` matrizes `rows x cols` num so lancamento. A matriz j e `ids[j]` (ou j se `ids == 0`), contada em
    /// matrizes repacked consecutivas a partir de `w`. `x_stride` = elementos entre os x de cada matriz (0 = o mesmo).
    /// Saida `y[j*rows + r]`.
    pub fn batch(&self, s: &Stream, ty: GgmlType, w: u64, ids: u64, nmat: usize, x: u64, x_stride: usize, y: u64,
                 rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.batch_y(s, ty, w, ids, nmat, x, x_stride, 1, y, rows, cols)
    }

    /// Como `batch`, com a matriz j lendo o x `j / ydiv` (varios experts por token: `ydiv = N_USED`).
    pub fn batch_y(&self, s: &Stream, ty: GgmlType, w: u64, ids: u64, nmat: usize, x: u64, x_stride: usize, ydiv: usize, y: u64,
                   rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.batch_y_sw(s, ty, w, ids, nmat, x, x_stride, ydiv, y, rows, cols, false)
    }

    /// `batch_y` com `sw` (ver `gemv_t_sw`): `x_stride` e o stride das linhas `[gate | up]` (2*cols).
    pub fn batch_y_sw(&self, s: &Stream, ty: GgmlType, w: u64, ids: u64, nmat: usize, x: u64, x_stride: usize, ydiv: usize, y: u64,
                      rows: usize, cols: usize, sw: bool) -> king_cuda::Result<()> {
        self.launch1(s, ty, w, ids, nmat, x, x_stride, ydiv, y, rows, cols, sw, false, false)
    }

    /// Imagens int8 de `nimg` vetores (o i-esimo em `x + i*x_stride` floats; `sw`: a linha `[gate | up]` vira
    /// silu(gate)*up) em `out + i*xq_words(cols)`, para o `gemv_xq`. Mesma quantizacao do prologo int8 dos GEMV.
    pub fn quant_x(&self, s: &Stream, x: u64, x_stride: usize, sw: bool, cols: usize, nimg: usize, out: u64) -> king_cuda::Result<()> {
        if cols % 256 != 0 { return Err(bad(format!("quant_x: cols {cols} nao e multiplo de 256"))); }
        let (mut x, mut xs, mut c, mut sw_, mut o, mut os) = (x, x_stride as i64, cols as i32, sw as i32, out, xq_words(cols) as i64);
        let cfg = Launch { grid: ((cols / 32).div_ceil(8) as u32, nimg as u32, 1), block: (256, 1, 1), smem: 0 };
        // SAFETY: assinatura de gemv_fast_xq8: (x, x_stride, cols, sw, out, out_stride).
        unsafe { s.launch(self.m.function("gemv_fast_xq8")?, cfg, &mut [arg!(x), arg!(xs), arg!(c), arg!(sw_), arg!(o), arg!(os)]) }
    }

    /// `nmat` matrizes consecutivas (como `batch`, int8) com x ja quantizado por `quant_x`: a matriz j le a imagem
    /// `xq + j*xq_words(cols)` se `per_mat`, senao todas a mesma.
    pub fn gemv_xq(&self, s: &Stream, ty: GgmlType, w: u64, nmat: usize, xq: u64, per_mat: bool, y: u64, rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.launch1(s, ty, w, 0, nmat, xq, if per_mat { xq_words(cols) } else { 0 }, 1, y, rows, cols, false, true, false)
    }

    /// `gemv_xq` ou `gemv16_xq` conforme `l16_on` (matrizes do `repack_muse`).
    pub fn gemv_muse_xq(&self, s: &Stream, ty: GgmlType, w: u64, nmat: usize, xq: u64, per_mat: bool, y: u64, rows: usize, cols: usize) -> king_cuda::Result<()> {
        if l16_on() { self.gemv16_xq(s, ty, w, nmat, xq, per_mat, y, rows, cols) } else { self.gemv_xq(s, ty, w, nmat, xq, per_mat, y, rows, cols) }
    }

    /// `gemv_xq` para matrizes em `repack_l16`.
    pub fn gemv16_xq(&self, s: &Stream, ty: GgmlType, w: u64, nmat: usize, xq: u64, per_mat: bool, y: u64, rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.launch1(s, ty, w, 0, nmat, xq, if per_mat { xq_words(cols) } else { 0 }, 1, y, rows, cols, false, true, true)
    }

    fn launch1(&self, s: &Stream, ty: GgmlType, w: u64, ids: u64, nmat: usize, x: u64, x_stride: usize, ydiv: usize, y: u64,
               rows: usize, cols: usize, sw: bool, xq: bool, l16: bool) -> king_cuda::Result<()> {
        let (uel, _, _) = unit(ty).ok_or_else(|| bad(format!("gemv_fast: {ty:?} sem kernel")))?;
        if xq && uel != 256 { return Err(bad(format!("gemv_xq {ty:?}: so unidades de 256"))); }
        if cols % uel != 0 { return Err(bad(format!("gemv_fast {ty:?}: cols {cols} nao e multiplo de {uel}"))); }
        let u = cols / uel;
        if l16 && (!xq || ids != 0 || rows % 16 != 0 || u % 2 != 0) { return Err(bad(format!("gemv16 {ty:?}: {rows}x{cols}"))); }
        let sg = seg(u) && !l16; // J = linhas por warp
        if sg && ty == GgmlType::F32 { return Err(bad(format!("gemv_fast F32: {u} unidades por linha"))); }
        let rpj = if u >= 32 || sg { 1 } else { 32 / u };
        let jobs = if l16 { rows / 16 } else { rows.div_ceil(rpj) };
        let int8 = xq || self.use_int8(ty, rows, cols);
        let (nw, p) = self.wp(ty).unwrap_or_else(|| cfg(ty));
        // J=16 e o melhor com muitas matrizes por lancamento (medido na F3: 4 e 8 perdem 5-40%), mas um unico GEMV de
        // poucas linhas (hc_down 260, roteador 256, hc_up 8192/32) vira 4-30 blocos e deixa 50-80 SMs parados (47 us
        // para 2 MiB). Entao J cai ate o grid ter ~`TARGET_BLOCKS` blocos. `QR_J` fixa J, `QR_TB` muda o alvo.
        let target = std::env::var("QR_TB").ok().and_then(|v| v.parse().ok()).unwrap_or(TARGET_BLOCKS);
        let jvar = if ids != 0 { "QR_JE" } else { "QR_J" };
        // experts (ids no dispositivo): J=4 medido (150,1 t/s; J=2/3/8/13-16 deram 145/145/148/137-146)
        let jpw = std::env::var(jvar).ok().and_then(|v| v.parse().ok())
            .unwrap_or_else(|| match (ids != 0, sg) {
                (true, _) => 4,
                // seg: J linhas por warp (~0,8 tile por linha com U=26) e cada bloco prepara o x inteiro; uma onda so
                // de ~`target` blocos paga esse prologo uma vez (Muse: 31,5 -> 35,5 t/s contra J<=16)
                (false, _) if l16 => (jobs * nmat).div_ceil(nw * target).max(1),
                (false, true) => (jobs * nmat).div_ceil(nw * target).max(1),
                (false, false) => (jobs * nmat).div_ceil(nw * target).clamp(1, 16),
            });
        let smem = smem_nt(ty, cols, int8, 1, nw, p);
        if smem > smem_limit() { return Err(bad(format!("gemv_fast {ty:?}: smem {smem} B passa de {} B", smem_limit()))); }
        let func = if l16 { self.m.function(&format!("gemv_fast8_{}_l16", tname(ty)?))? }
                   else if xq { self.m.function(&format!("gemv_fast8_{}{}_xq", tname(ty)?, if sg { "_seg" } else { "" }))? }
                   else if sg { self.func_seg(ty, int8, 1, sw, true)? } else { self.func(ty, int8, 1, sw)? };
        if smem > 48 * 1024 { func.set_max_dynamic_smem(smem as u32)?; }
        let (mut wp, mut ids, mut x, mut y) = (w, ids, x, y);
        let (mut j_, mut yd) = (jpw as i32, ydiv as i32);
        let (mut xs, mut rows_, mut u_, mut mb) = (x_stride as i64, rows as i32, u as i32, packed_len(ty, rows, cols) as i64);
        let cfg = Launch { grid: (jobs.div_ceil(nw * jpw) as u32, nmat as u32, 1), block: (nw as u32 * 32, 1, 1), smem: smem as u32 };
        if l16 {
            // SAFETY: assinatura de gemv_fast8_*_l16: (w, x, x_stride, y, rows, U, J, mat_bytes, ydiv).
            return unsafe { s.launch(func, cfg, &mut [arg!(wp), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(yd)]) };
        }
        // SAFETY: assinatura de gemv_fast_* em gemv_fast.cu: (w, ids, x, x_stride, y, rows, U, J, mat_bytes, ydiv).
        unsafe { s.launch(func, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(u_), arg!(j_), arg!(mb), arg!(yd)]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, test_model, upload};
    use crate::gemv::ty_from_gguf;
    use king_cuda::{DevBuf, Device};
    use king_gguf::Gguf;

    fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 }).collect()
    }

    fn open() -> Option<Gguf> {
        Some(Gguf::open(test_model()?).expect("gguf"))
    }

    fn rel(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    #[test]
    fn repack_is_a_permutation_without_growth() {
        for (ty, rows, cols) in [(GgmlType::Q5K, 16, 512), (GgmlType::Q8_0, 16, 128), (GgmlType::Q6K, 32, 256), (GgmlType::IQ4XS, 16, 512)] {
            let src: Vec<u8> = (0..rows * ty.row_bytes(cols)).map(|i| (i * 7 + i / 251) as u8).collect();
            let out = repack(ty, &src, rows, cols).unwrap();
            assert_eq!(out.len(), packed_len(ty, rows, cols));
            assert_eq!(out.len(), src.len(), "{ty:?}: sem padding nesses tamanhos");
            let (mut a, mut b) = (src.clone(), out.clone());
            a.sort_unstable(); b.sort_unstable();
            assert_eq!(a, b, "{ty:?}");
        }
        // IQ3_S: 110 B -> 112 por unidade, d no fim; os bytes do GGUF ficam todos, mais 2 zeros por bloco
        let (rows, cols) = (32, 512);
        let src: Vec<u8> = (0..rows * 220).map(|i| (i * 7 + i / 251) as u8 | 1).collect();
        let out = repack(GgmlType::IQ3S, &src, rows, cols).unwrap();
        assert_eq!(out.len(), packed_len(GgmlType::IQ3S, rows, cols));
        assert_eq!(out.len(), rows * 2 * 112);
        assert_eq!(out.iter().filter(|&&b| b == 0).count(), rows * 2 * 2);
        let (mut a, mut b): (Vec<u8>, Vec<u8>) = (src.clone(), out.into_iter().filter(|&b| b != 0).collect());
        a.sort_unstable(); b.sort_unstable();
        assert_eq!(a, b);
        assert!(repack(GgmlType::Q4K, &[0; 10], 1, 256).is_err());
        assert!(repack(GgmlType::F16, &[0; 8], 1, 4).is_err());
    }

    /// Roda `rows` linhas de `name` (a partir de `row0`) e compara com `dot_row` em f64 e com o F2.
    fn real(name: &str, row0: usize, rows: usize) {
        let Some(gg) = open() else { return };
        real_in(&gg, name, row0, rows)
    }
    fn real_in(gg: &Gguf, name: &str, row0: usize, rows: usize) {
        let t = gg.tensor(name).unwrap_or_else(|| panic!("{name} ausente"));
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let cols = t.info.shape[0] as usize;
        let rb = ty.row_bytes(cols);
        let bytes = &t.data[row0 * rb..(row0 + rows) * rb];
        let x = rand_vec(cols, 7);
        let _dev = Device::new().unwrap();
        let (mut f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        let packed = repack(ty, bytes, rows, cols).unwrap();
        let (dw, dx, dy) = (upload(&s, &packed).unwrap(), upload(&s, &x).unwrap(), DevBuf::new(rows * 4).unwrap());
        let want: Vec<f32> = (0..rows).map(|r| king_quant::dot_row(ty, &bytes[r * rb..(r + 1) * rb], &x).unwrap()).collect();
        for int8 in [false, true] {
            f.auto = false; f.int8 = int8;
            if let Err(e) = f.gemv(&s, ty, dw.ptr, dx.ptr, dy.ptr, rows, cols) {
                assert!(!int8, "{e}");
                eprintln!("{name}: modo f32 nao cabe na smem ({e})");
                continue;
            }
            let got = download(&s, &dy, rows).unwrap();
            let (mx, cos) = compare(&got, &want);
            let e = rel(&got, &want);
            eprintln!("{name:34} {ty:?} {rows}x{cols} int8={int8}: max-abs {mx:.3e} rel(max|ref|) {e:.2e} cos {cos:.9}");
            let tol = if int8 && ty != GgmlType::F32 { 1e-2 } else { 1e-5 };
            assert!(e <= tol, "{name}: rel {e}");
        }
    }

    #[test] fn fast_q5k() { real("blk.0.attn_qkv_gate.weight", 0, 1024); }
    /// Linhas fora dos modos de tile (`_seg`): 26 e 78 unidades (Muse Glimmer), blocos aleatorios com `d` pequeno, f32 e
    /// int8, com e sem swiglu, contra `dot_row`.
    #[test] fn seg_rows_synthetic() {
        let _dev = Device::new().unwrap();
        let (mut f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        for (ty, units, rows) in [(GgmlType::Q4K, 26, 37), (GgmlType::IQ3S, 78, 19), (GgmlType::IQ3S, 26, 11), (GgmlType::Q6K, 26, 70), (GgmlType::Q5K, 78, 5), (GgmlType::Q5K, 16, 9)] {
            let (cols, bb) = (units * 256, ty.row_bytes(256));
            let mut st = 12345u32;
            let mut src: Vec<u8> = (0..rows * units * bb).map(|_| { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st as u8 }).collect();
            let dpos: &[usize] = match ty { GgmlType::Q6K => &[208], GgmlType::IQ3S => &[0], _ => &[0, 2] };
            for b in src.chunks_exact_mut(bb) { for &o in dpos { b[o..o + 2].copy_from_slice(&0x2000u16.to_le_bytes()); } }
            let packed = repack(ty, &src, rows, cols).unwrap();
            let rb = ty.row_bytes(cols);
            for sw in [false, true] {
                let xin = rand_vec(if sw { 2 * cols } else { cols }, 3);
                let x: Vec<f32> = if sw { (0..cols).map(|i| { let g = xin[i]; g / (1.0 + (-g).exp()) * xin[cols + i] }).collect() } else { xin.clone() };
                let want: Vec<f32> = (0..rows).map(|r| king_quant::dot_row(ty, &src[r * rb..(r + 1) * rb], &x).unwrap()).collect();
                let (dw, dx, dy) = (upload(&s, &packed).unwrap(), upload(&s, &xin).unwrap(), DevBuf::new(rows * 4).unwrap());
                for int8 in [false, true] {
                    f.auto = false; f.int8 = int8;
                    if let Err(err) = f.gemv_t_sw(&s, ty, dw.ptr, dx.ptr, 0, dy.ptr, rows, cols, 1, sw) {
                        assert!(!int8, "{err}");
                        eprintln!("seg {ty:?} {rows}x{cols}: modo f32 nao cabe na smem ({err})");
                        continue;
                    }
                    let got = download(&s, &dy, rows).unwrap();
                    let e = rel(&got, &want);
                    eprintln!("seg {ty:?} {rows}x{cols} sw={sw} int8={int8}: rel {e:.2e}");
                    assert!(e <= if int8 { 1e-2 } else { 1e-5 }, "{ty:?} sw={sw} int8={int8}: rel {e}");
                    if int8 { // x pre-quantizado (quant_x + gemv_xq) = a mesma conta do prologo int8, bit a bit
                        let (dq, dz) = (DevBuf::new(xq_words(cols) * 4).unwrap(), DevBuf::new(rows * 4).unwrap());
                        f.quant_x(&s, dx.ptr, 0, sw, cols, 1, dq.ptr).unwrap();
                        f.gemv_xq(&s, ty, dw.ptr, 1, dq.ptr, false, dz.ptr, rows, cols).unwrap();
                        assert_eq!(download(&s, &dz, rows).unwrap(), got, "{ty:?} sw={sw}: xq");
                    }
                }
            }
        }
    }
    /// `repack_l16` + `gemv16_xq` (Muse): 16, 26 e 78 unidades por linha, matrizes de 1 e 3 (como o down em fatias), contra `dot_row`.
    #[test] fn l16_rows_synthetic() {
        let _dev = Device::new().unwrap();
        let (f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        for (ty, units, rows) in [(GgmlType::Q4K, 26, 48), (GgmlType::IQ3S, 78, 32), (GgmlType::IQ3S, 26, 16), (GgmlType::Q6K, 26, 80), (GgmlType::Q4K, 26, 16 * 700), (GgmlType::Q6K, 26, 16 * 900), (GgmlType::IQ3S, 26, 16 * 650), (GgmlType::Q5K, 78, 32), (GgmlType::Q5K, 16, 64), (GgmlType::IQ4XS, 26, 32)] {
            let (cols, bb, nmat) = (units * 256, ty.row_bytes(256), 3);
            let mut st = 4242u32;
            let mut src: Vec<u8> = (0..nmat * rows * units * bb).map(|_| { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st as u8 }).collect();
            let dpos: &[usize] = match ty { GgmlType::Q6K => &[208], GgmlType::IQ3S => &[0], GgmlType::IQ4XS => &[0], _ => &[0, 2] };
            for b in src.chunks_exact_mut(bb) { for &o in dpos { b[o..o + 2].copy_from_slice(&0x2000u16.to_le_bytes()); } }
            let rb = ty.row_bytes(cols);
            let mut packed = Vec::new();
            for z in 0..nmat { packed.extend(repack_l16(ty, &src[z * rows * rb..(z + 1) * rows * rb], rows, cols).unwrap()); }
            let xin = rand_vec(nmat * cols, 5);
            let (dw, dx, dq) = (upload(&s, &packed).unwrap(), upload(&s, &xin).unwrap(), DevBuf::new(nmat * xq_words(cols) * 4).unwrap());
            f.quant_x(&s, dx.ptr, cols, false, cols, nmat, dq.ptr).unwrap();
            let old: Vec<u8> = (0..nmat).flat_map(|z| repack(ty, &src[z * rows * rb..(z + 1) * rows * rb], rows, cols).unwrap()).collect();
            let dold = upload(&s, &old).unwrap();
            for n in [1, nmat] {
                let dy = DevBuf::new(n * rows * 4).unwrap();
                f.gemv16_xq(&s, ty, dw.ptr, n, dq.ptr, n > 1, dy.ptr, rows, cols).unwrap();
                let got = download(&s, &dy, n * rows).unwrap();
                // o mesmo x e os mesmos pesos no layout antigo: so a ordem da soma muda (f32)
                let dz = DevBuf::new(n * rows * 4).unwrap();
                f.gemv_xq(&s, ty, dold.ptr, n, dq.ptr, n > 1, dz.ptr, rows, cols).unwrap();
                let e0 = rel(&got, &download(&s, &dz, n * rows).unwrap());
                eprintln!("l16 {ty:?} {rows}x{cols} n {n}: contra o layout antigo rel {e0:.2e}");
                assert!(e0 <= 1e-5, "{ty:?} {rows}x{cols}: L16 difere do layout antigo, rel {e0}");
                for z in 0..n {
                    let x = &xin[z * cols..(z + 1) * cols];
                    let want: Vec<f32> = (0..rows).map(|r| king_quant::dot_row(ty, &src[(z * rows + r) * rb..(z * rows + r + 1) * rb], x).unwrap()).collect();
                    let e = rel(&got[z * rows..(z + 1) * rows], &want);
                    eprintln!("l16 {ty:?} {rows}x{cols} matriz {z}/{n}: rel {e:.2e}");
                    assert!(e <= 1e-2, "{ty:?} {rows}x{cols} matriz {z}: rel {e}");
                }
            }
        }
        assert!(repack_l16(GgmlType::Q4K, &[0; 144 * 15], 15, 256).is_err(), "linhas nao multiplo de 16");
        assert!(repack_l16(GgmlType::Q4K, &[0; 144 * 3 * 16], 16, 768).is_err(), "unidades impares");
    }
    /// IQ3_S do Muse Glimmer (`KING_MUSE_MODEL`): attn_gate (x 6656) e ffn_down (x 19968, 78 unidades por linha).
    #[test] fn fast_iq3s() {
        let Some(p) = crate::muse::test_model() else { return };
        let gg = Gguf::open(p).expect("gguf");
        real_in(&gg, "blk.4.attn_gate.weight", 0, 1024);
        real_in(&gg, "blk.0.ffn_down.weight", 3000, 512);
    }
    #[test] fn fast_q8_0_4096() { real("blk.0.ssm_out.weight", 0, 512); }
    #[test] fn fast_q8_0_2048() { real("blk.3.attn_q.weight", 0, 512); }
    #[test] fn fast_q6k() { real("output.weight", 100_000, 1024); }
    #[test] fn fast_f32() { real("blk.0.ffn_gate_inp.weight", 0, 256); }
    #[test] fn fast_q8_0_hc_down() { real("blk.0.hc_attn_down_inject.weight", 0, 260); }
    #[test] fn fast_q6k_hc_up() { real("blk.0.hc_attn_up.weight", 0, 1000); }

    /// `gemv_t` com 2..4 colunas sai bit a bit igual a `gemv` coluna a coluna (mesma conta, mesmo modo f32/int8).
    fn nt_identity(name: &str, row0: usize, rows: usize) {
        let Some(gg) = open() else { return };
        let t = gg.tensor(name).unwrap_or_else(|| panic!("{name} ausente"));
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let cols = t.info.shape[0] as usize;
        let rb = ty.row_bytes(cols);
        let packed = repack(ty, &t.data[row0 * rb..(row0 + rows) * rb], rows, cols).unwrap();
        let _dev = Device::new().unwrap();
        let (f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        let x = rand_vec(cols * 4, 11);
        let (dw, dx) = (upload(&s, &packed).unwrap(), upload(&s, &x).unwrap());
        let (d1, dn) = (DevBuf::new(rows * 4 * 4).unwrap(), DevBuf::new(rows * 4 * 4).unwrap());
        for nt in 2..=4 {
            f.gemv_t(&s, ty, dw.ptr, dx.ptr, cols, dn.ptr, rows, cols, nt).unwrap();
            let got = download(&s, &dn, rows * nt).unwrap();
            for c in 0..nt {
                f.gemv(&s, ty, dw.ptr, dx.ptr + (c * cols * 4) as u64, d1.ptr, rows, cols).unwrap();
                let want = download(&s, &d1, rows).unwrap();
                let bad = (0..rows).filter(|&r| got[c * rows + r].to_bits() != want[r].to_bits()).count();
                assert_eq!(bad, 0, "{name} {ty:?} nt={nt} coluna {c}: {bad}/{rows} linhas diferentes");
            }
        }
        eprintln!("{name:34} {ty:?} {rows}x{cols}: gemv_t == gemv (bits) para nt=2..4");
    }
    #[test] fn nt_q5k() { nt_identity("blk.0.attn_qkv_gate.weight", 0, 1024); }
    #[test] fn nt_q8_0_4096() { nt_identity("blk.0.ssm_out.weight", 0, 512); }
    #[test] fn nt_q8_0_2048() { nt_identity("blk.3.attn_q.weight", 0, 512); }
    #[test] fn nt_q6k() { nt_identity("output.weight", 100_000, 1024); }
    #[test] fn nt_f32() { nt_identity("blk.0.ffn_gate_inp.weight", 0, 256); }
    #[test] fn nt_q8_0_hc_down() { nt_identity("blk.0.hc_attn_down_inject.weight", 0, 260); }

    /// `hc_up_t` == `hc_up` coluna a coluna.
    #[test] fn nt_hc_up() {
        let Some(gg) = open() else { return };
        let t = gg.tensor("blk.0.hc_attn_up.weight").unwrap();
        let rb = GgmlType::Q6K.row_bytes(256);
        let mut perm = vec![0u8; t.data.len()];
        for s in 0..4 { for ee in 0..2048 { perm[(ee * 4 + s) * rb..][..rb].copy_from_slice(&t.data[(s * 2048 + ee) * rb..][..rb]); } }
        let packed = repack(GgmlType::Q6K, &perm, 8192, 256).unwrap();
        let _dev = Device::new().unwrap();
        let (f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        let li = rand_vec(260 * 4, 5);
        let xn = rand_vec(8192 * 4, 6);
        let (dw, dl, dx) = (upload(&s, &packed).unwrap(), upload(&s, &li).unwrap(), upload(&s, &xn).unwrap());
        let (a1, i1, an, inn) = (DevBuf::new(2048 * 4).unwrap(), DevBuf::new(16).unwrap(), DevBuf::new(2048 * 16).unwrap(), DevBuf::new(64).unwrap());
        for nt in 2..=4 {
            f.hc_up_t(&s, dw.ptr, dl.ptr, dx.ptr, an.ptr, inn.ptr, nt).unwrap();
            let (ga, gi) = (download(&s, &an, 2048 * nt).unwrap(), download(&s, &inn, 4 * nt).unwrap());
            for c in 0..nt {
                f.hc_up(&s, dw.ptr, dl.ptr + (c * 260 * 4) as u64, dx.ptr + (c * 8192 * 4) as u64, a1.ptr, i1.ptr).unwrap();
                let (wa, wi) = (download(&s, &a1, 2048).unwrap(), download(&s, &i1, 4).unwrap());
                assert!((0..2048).all(|i| ga[c * 2048 + i].to_bits() == wa[i].to_bits()), "hc_up nt={nt} coluna {c}: a");
                assert!((0..4).all(|i| gi[c * 4 + i].to_bits() == wi[i].to_bits()), "hc_up nt={nt} coluna {c}: inject");
            }
        }
    }

    /// Experts: gate+up concatenados num lancamento (IQ4_XS, x compartilhado) e down (Q4_K, x por expert).
    #[test] fn fast_experts_f32x() { experts(false); }
    #[test] fn fast_experts_int8() { experts(true); }
    fn experts(int8: bool) {
        let Some(gg) = open() else { return };
        let picked = [5usize, 100, 17, 255, 0, 33, 64, 200];
        let (gt, ut, dt) = (gg.tensor("blk.0.ffn_gate_exps.weight").unwrap(), gg.tensor("blk.0.ffn_up_exps.weight").unwrap(), gg.tensor("blk.0.ffn_down_exps.weight").unwrap());
        let (gty, dty) = (ty_from_gguf(gt.info.ty).unwrap(), ty_from_gguf(dt.info.ty).unwrap());
        let (cols, rows) = (gt.info.shape[0] as usize, gt.info.shape[1] as usize); // 2048, 512
        let eb = rows * gty.row_bytes(cols);
        let take = |t: &[u8], eb: usize| picked.iter().flat_map(|&e| t[e * eb..(e + 1) * eb].to_vec()).collect::<Vec<u8>>();
        let (g, u) = (take(gt.data, eb), take(ut.data, eb));
        let gu = repack_gate_up(gty, &g, &u, picked.len(), rows, cols).unwrap();
        let _dev = Device::new().unwrap();
        let (mut f, s) = (Fast::new().unwrap(), Stream::new().unwrap());
        f.auto = false; f.int8 = int8;
        let tol = if int8 { 1e-2 } else { 1e-5 };
        let x = rand_vec(cols, 3);
        let ids: Vec<i32> = vec![3, 0, 7, 1, 2, 6, 5, 4];
        let k = ids.len();
        let (dw, dx, di, dy) = (upload(&s, &gu).unwrap(), upload(&s, &x).unwrap(), upload(&s, &ids).unwrap(), DevBuf::new(k * 2 * rows * 4).unwrap());
        f.batch(&s, gty, dw.ptr, di.ptr, k, dx.ptr, 0, dy.ptr, 2 * rows, cols).unwrap();
        let got = download(&s, &dy, k * 2 * rows).unwrap();
        let rb = gty.row_bytes(cols);
        let mut want = Vec::new();
        for &id in &ids {
            let e = id as usize;
            for src in [&g, &u] { for r in 0..rows { want.push(king_quant::dot_row(gty, &src[e * eb + r * rb..][..rb], &x).unwrap()); } }
        }
        let e1 = rel(&got, &want);
        eprintln!("experts gate+up {gty:?} k={k} int8={int8}: rel {e1:.2e}");
        assert!(e1 <= tol);
        // down
        let (dcols, drows) = (dt.info.shape[0] as usize, dt.info.shape[1] as usize); // 512, 2048
        let deb = drows * dty.row_bytes(dcols);
        let d = take(dt.data, deb);
        let dp = repack_many(dty, &d, picked.len(), drows, dcols).unwrap();
        let h = rand_vec(dcols * k, 9);
        let (dw, dh, dy) = (upload(&s, &dp).unwrap(), upload(&s, &h).unwrap(), DevBuf::new(k * drows * 4).unwrap());
        f.batch(&s, dty, dw.ptr, di.ptr, k, dh.ptr, dcols, dy.ptr, drows, dcols).unwrap();
        let got = download(&s, &dy, k * drows).unwrap();
        let drb = dty.row_bytes(dcols);
        let mut want = Vec::new();
        for (j, &id) in ids.iter().enumerate() {
            for r in 0..drows { want.push(king_quant::dot_row(dty, &d[id as usize * deb + r * drb..][..drb], &h[j * dcols..(j + 1) * dcols]).unwrap()); }
        }
        let e2 = rel(&got, &want);
        eprintln!("experts down {dty:?} k={k} int8={int8}: rel {e2:.2e}");
        assert!(e2 <= tol);
    }
}
