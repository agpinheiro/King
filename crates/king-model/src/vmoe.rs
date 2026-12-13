//! Fase V0a (docs/fase-v/v0a-moe.md): MoE da verificacao de m = 1..8 colunas em kernels de grade cheia (`kernels/vmoe.cu`),
//! sobre os pesos no layout repacked do King (`gemv_fast::repack`). Prototipo isolado: nada aqui entra no forward ainda.
//!
//! Por camada: `gu` (uniao dos experts + x int8 + gate/up/SwiGLU) -> `dn` (down, soma entre experts em `y`) [-> `red`], e o
//! expert compartilhado em `sh_gu` -> `sh_dn`. Entradas: `ids` i32 [m][8] (slot do expert no pool, ou o id real com `estride`),
//! `wts` f32 [m][8], `x` f32 [m][2048].
use king_cuda::{Function, Launch, Module, Stream, arg, cubin};

/// Bytes do workspace entre `gu` e `dn` (espelha `struct Ws` em vmoe.cu).
pub const WS_BYTES: usize = 8 + 64 * 4 * 2 + 64 * 8 * 4 * 2;
/// Bytes por tile (32 unidades) dos formatos do MoE.
pub const TILE_IQ4XS: usize = 4352;
pub const TILE_Q4K: usize = 4608;
pub const TILE_Q80: usize = 2176;
pub const TILE_Q5K: usize = 5632;
/// Bytes de um expert repacked: gate+up (IQ4_XS, 1024 linhas x 2048) e down (Q4_K, 2048 x 512).
pub const GU_BYTES: usize = 256 * TILE_IQ4XS;
pub const DN_BYTES: usize = 128 * TILE_Q4K;
/// Bytes do `h` (silu(g)*u por expert da uniao e coluna) e do `pbuf` do modo 1.
pub const H_BYTES: usize = 64 * 8 * 512 * 4;
pub const PBUF_BYTES: usize = 8 * 8 * 2048 * 4;

/// Bytes de um expert repacked por formato (gate+up: IQ4_XS ou Q5_K; down: Q4_K ou Q5_K).
pub fn gu_bytes(q5: bool) -> usize { 256 * if q5 { TILE_Q5K } else { TILE_IQ4XS } }
pub fn dn_bytes(q5: bool) -> usize { 128 * if q5 { TILE_Q5K } else { TILE_Q4K } }
/// Contadores do kernel fundido (u32 [67], devem comecar em zero; o proprio kernel zera no fim).
pub const SYNC_BYTES: usize = 67 * 4;

pub struct Vmoe { m: Module, /// blocos da grade dos kernels de experts
    pub blocks: u32 }

impl Vmoe {
    /// `blocks`: blocos por lancamento (2 por SM na 3090 = 164).
    pub fn new(blocks: u32) -> king_cuda::Result<Self> { Ok(Self { m: Module::load(cubin::VMOE)?, blocks }) }
    fn f(&self, n: &str) -> king_cuda::Result<Function> { self.m.function(n) }

    /// gate/up + SwiGLU dos experts da uniao: `h[u][c][512]`; o bloco 0 grava `ws` e zera `y[m][2048]`. `diag` 1 = so carrega.
    #[allow(clippy::too_many_arguments)]
    pub fn gu(&self, s: &Stream, gu: u64, estride: u64, ids: u64, wts: u64, x: u64, m: usize, ws: u64, h: u64, y: u64, diag: i32) -> king_cuda::Result<()> {
        let (mut gu, mut es, mut ids, mut wts, mut x, mut m, mut ws, mut h, mut y, mut diag) = (gu, estride, ids, wts, x, m as i32, ws, h, y, diag);
        // SAFETY: vo_gu(const u8*, u64, const int*, const float*, const float*, int, Ws*, float*, float*, int).
        unsafe { s.launch(self.f("vo_gu")?, Launch { grid: (self.blocks, 1, 1), block: (256, 1, 1), smem: 0 },
            &mut [arg!(gu), arg!(es), arg!(ids), arg!(wts), arg!(x), arg!(m), arg!(ws), arg!(h), arg!(y), arg!(diag)]) }
    }
    /// down Q4_K; `mode` 0 = atomicAdd em `y`, 1 = parciais em `y` (= pbuf) e depois `red`.
    #[allow(clippy::too_many_arguments)]
    pub fn dn(&self, s: &Stream, dn: u64, estride: u64, ws: u64, h: u64, m: usize, y: u64, mode: i32, diag: i32) -> king_cuda::Result<()> {
        let (mut dn, mut es, mut ws, mut h, mut m, mut y, mut mode, mut diag) = (dn, estride, ws, h, m as i32, y, mode, diag);
        // SAFETY: vo_dn(const u8*, u64, const Ws*, const float*, int, float*, int, int).
        unsafe { s.launch(self.f("vo_dn")?, Launch { grid: (self.blocks, 1, 1), block: (256, 1, 1), smem: 0 },
            &mut [arg!(dn), arg!(es), arg!(ws), arg!(h), arg!(m), arg!(y), arg!(mode), arg!(diag)]) }
    }
    /// Kernel FUNDIDO (gate/up + down roteados + expert compartilhado num lancamento). `gq5`/`dq5`: gate/up e down em Q5_K.
    /// `h`: f32 [64][8][512]; `shh`: f32 [8][512]; `y`: roteado f32 [m][2048] (zerado no kernel); `ysh`: compartilhado f32 [m][2048];
    /// `sy`: SYNC_BYTES zerados. `pf`: linhas de 128 B de prefetch L2 por warp (0 = nenhum).
    #[allow(clippy::too_many_arguments)]
    pub fn moe(&self, s: &Stream, gq5: bool, dq5: bool, gu: u64, gst: u64, dn: u64, dst: u64, shg: u64, shd: u64, ids: u64, wts: u64, x: u64, m: usize,
               h: u64, shh: u64, y: u64, ysh: u64, sy: u64, pf: i32, diag: i32) -> king_cuda::Result<()> {
        let (mut gu, mut gst, mut dn, mut dst, mut shg, mut shd, mut ids, mut wts, mut x, mut m, mut h, mut shh, mut y, mut ysh, mut sy, mut pf, mut diag) =
            (gu, gst, dn, dst, shg, shd, ids, wts, x, m as i32, h, shh, y, ysh, sy, pf, diag);
        let name = format!("vo_moe_{}{}", gq5 as u8, dq5 as u8);
        // SAFETY: vo_moe_*(const u8*, u64, const u8*, u64, const u8*, const u8*, const int*, const float*, const float*, int, float*, float*, float*, float*, u32*, int, int).
        unsafe { s.launch(self.f(&name)?, Launch { grid: (self.blocks, 1, 1), block: (256, 1, 1), smem: 0 },
            &mut [arg!(gu), arg!(gst), arg!(dn), arg!(dst), arg!(shg), arg!(shd), arg!(ids), arg!(wts), arg!(x), arg!(m), arg!(h), arg!(shh), arg!(y), arg!(ysh), arg!(sy), arg!(pf), arg!(diag)]) }
    }
    /// modo 1: `y[c][r] = soma_k pbuf[k][c][r]`.
    pub fn red(&self, s: &Stream, pbuf: u64, y: u64, m: usize) -> king_cuda::Result<()> {
        let (mut p, mut y, mut mm) = (pbuf, y, m as i32);
        // SAFETY: vo_red(const float*, float*, int).
        unsafe { s.launch(self.f("vo_red")?, Launch { grid: ((m * 2048).div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(p), arg!(y), arg!(mm)]) }
    }
    /// shared gate+up Q8_0 (1024 linhas: gate e depois up) -> `h[m][512]`.
    pub fn sh_gu(&self, s: &Stream, w: u64, x: u64, m: usize, h: u64) -> king_cuda::Result<()> {
        let (mut w, mut x, mut m, mut h) = (w, x, m as i32, h);
        // SAFETY: vo_sh_gu(const u8*, const float*, int, float*).
        unsafe { s.launch(self.f("vo_sh_gu")?, Launch { grid: (64, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(w), arg!(x), arg!(m), arg!(h)]) }
    }
    /// shared down Q8_0 (2048 x 512) -> `y[m][2048]`.
    pub fn sh_dn(&self, s: &Stream, w: u64, h: u64, m: usize, y: u64) -> king_cuda::Result<()> {
        let (mut w, mut h, mut m, mut y) = (w, h, m as i32, y);
        // SAFETY: vo_sh_dn(const u8*, const float*, int, float*).
        unsafe { s.launch(self.f("vo_sh_dn")?, Launch { grid: (64, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(w), arg!(h), arg!(m), arg!(y)]) }
    }
}

/// Dump de roteamento (`QR_MOE_DUMP`): registros (pos, camada, ids[8], wts[8]).
pub struct Route { pub pos: u32, pub layer: u32, pub ids: [i32; 8], pub wts: [f32; 8] }

pub fn read_route(path: &str) -> Result<Vec<Route>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() % 72 != 0 { return Err(format!("{path}: {} bytes nao e multiplo de 72", b.len())); }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    Ok((0..b.len() / 72).map(|i| {
        let o = i * 72;
        let mut r = Route { pos: u(o), layer: u(o + 4), ids: [0; 8], wts: [0.0; 8] };
        for k in 0..8 { r.ids[k] = u(o + 8 + 4 * k) as i32; r.wts[k] = f32::from_bits(u(o + 40 + 4 * k)); }
        r
    }).collect())
}

/// Dump de vetores (`QR_MOE_DUMP_LAYERS`): (camada, pos, x[2048], moe[2048], shared[2048], sgate).
pub struct Vecs { pub layer: usize, pub pos: usize, pub x: Vec<f32>, pub moe: Vec<f32>, pub sh: Vec<f32>, pub sgate: f32 }

pub fn read_vecs(path: &str) -> Result<Vec<Vecs>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let rec = (2 + 3 * 2048 + 1) * 4;
    if b.len() % rec != 0 { return Err(format!("{path}: tamanho {} nao e multiplo de {rec}", b.len())); }
    let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(f.chunks_exact(rec / 4).map(|r| Vecs { layer: r[0] as usize, pos: r[1] as usize, x: r[2..2050].to_vec(), moe: r[2050..4098].to_vec(), sh: r[4098..6146].to_vec(), sgate: r[6146] }).collect())
}
