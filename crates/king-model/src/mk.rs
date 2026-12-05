//! (F4, prototipo) Megakernel de decode: lado do hospedeiro de `kernels/mk.cu`.
//!
//! Monta um token SINTETICO com a cadeia dependente real do qwen4exp (docs/qwen4exp-forward.md): por camada
//! HC_MIX -> mixer (GDN | atencao curta) -> HC_COMBINE+HC_MIX -> roteador -> top-k -> experts + compartilhado, e a cabeca
//! (Q6_K 248320x2048). Pesos aleatorios nos formatos reais, ja re-arrumados (gemv_fast::repack); K conjuntos de camada
//! distintos reciclados para 40 camadas (distancia de reuso >> L2). Cada tarefa e checada contra o CPU (`verify`).
use crate::gemv_fast::{self as ff, Fast};
use king_cuda::{DevBuf, Device, Function, Launch, Module, Stream, arg, cubin};
use king_quant::{GgmlType as T, dot_row};

pub const SLOT: usize = 9216;
pub const SMEM_MAX: usize = 101376; // 99 KiB: teto de smem dinamica por bloco no sm_86
const TAG: u64 = 1 << 62; // ponteiro de ativacao ainda relativo ao arena (resolvido em `build`)

pub const K_GEMV: i32 = 0;
pub const K_GDN: i32 = 1;
pub const K_ATTN: i32 = 2;
pub const K_TOPK: i32 = 3;
pub const P_LOAD: i32 = 0;
pub const P_HCN: i32 = 1;
pub const P_HCN_C1: i32 = 2;
pub const P_HCN_C2: i32 = 3;
pub const P_PRE: i32 = 4;
pub const P_SILU: i32 = 5;
pub const P_GDNOUT: i32 = 6;
pub const P_SWIGLU: i32 = 7;
pub const FL_EXPERT: i32 = 1;
pub const FL_STORE: i32 = 2;
pub const FL_ARGMAX: i32 = 4;
pub const FL_STORETOPK: i32 = 8;
pub const M_NODEPS: i32 = 1;
pub const M_NOPRO: i32 = 2;
pub const M_NOCOMP: i32 = 4;
pub const M_DBG: i32 = 8;
pub const M_EXPPF_OFF: i32 = 16;
pub const M_L2ONLY: i32 = 32;
pub const M_PROF: i32 = 128;
pub const M_NOSTREAM: i32 = 256;
pub const M_XOLD: i32 = 512;
pub const M_XGEN: i32 = 1024;
pub const M_TL: i32 = 2048;
pub const M_SELF: i32 = 4096;
pub const M_PSLEEP: i32 = 8192;
pub const M_XSTG: i32 = 16384;
pub const FL_XP: i32 = 16;
const XGS: usize = 24576;

/// Espelha `struct Task` de mk.cu (192 B).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Task {
    pub kind: i32, pub ty: i32, pub pro: i32, pub i8: i32,
    pub dep: [i32; 3], pub topk_task: i32,
    pub rows: i32, pub cols: i32, pub tpj: i32, pub n: i32,
    pub tpm: i32, pub nmat: i32, pub nstages: i32, pub nx: i32,
    pub flags: i32, pub rot: i32, pub need: i32, pub tb: i32,
    pub scale: f32, pub xwords: i32, pub pool_rs: i32, pub pool_eb: i32,
    pub w: u64, pub y: u64, pub p: [u64; 10],
}
const _: () = assert!(std::mem::size_of::<Task>() == 192);

/// Espelha `struct Cfg` de mk.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct Cfg {
    cw: i32, pw: i32, ns: i32, mode: i32, poll: i32, l2_ahead: i32, t_lo: i32, t_hi: i32, xbytes: i32, t_only: i32,
    epoch: u32, tasks: u64, done: u64, err: u64, best: u64, listen: u64, xg: u64, tl: u64,
}

/// Configuracao de execucao (papeis dos warps, anel, modo).
#[derive(Clone, Copy, Debug)]
pub struct Rc { pub cw: i32, pub pw: i32, pub ns: i32, pub mode: i32, pub poll: i32, pub l2_ahead: i32, pub xbytes: i32 }
impl Default for Rc {
    fn default() -> Self { Rc { cw: 8, pw: 7, ns: 8, mode: 0, poll: 0, l2_ahead: 0, xbytes: 24576 } }
}
impl Rc {
    pub fn smem(&self) -> usize { 1024 + self.xbytes as usize + self.ns as usize * SLOT }
    pub fn ok(&self) -> bool { self.cw + self.pw + 1 == 16 && self.ns % self.cw == 0 && self.cw >= 1 && self.pw >= 1 && self.ns >= 1 && self.ns <= 16 && self.smem() <= SMEM_MAX }
}

/// Faixa de estagios [s0,s1) da tarefa para o SM `sm` (espelha `stage_range` de mk.cu).
pub fn stage_range(kind: i32, nstages: i32, rot: i32, sm: i32, nsm: i32) -> (i32, i32) {
    let v = (sm - rot + nsm) % nsm;
    if kind == K_ATTN { return if v < 16 { (4 * v, 4 * v + 4) } else { (0, 0) }; }
    let (b, r) = (nstages / nsm, nstages % nsm);
    let s0 = v * b + v.min(r);
    (s0, s0 + b + (v < r) as i32)
}

// ---------------- dados aleatorios ----------------
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1) }
    pub fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545F4914F6CDD1D) }
    pub fn f(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn normal(&mut self) -> f32 { let (a, b) = (self.f().max(1e-7), self.f()); (-2.0 * a.ln()).sqrt() * (6.2831855 * b).cos() }
    fn fill(&mut self, v: &mut [u8]) { for c in v.chunks_mut(8) { let r = self.next().to_le_bytes(); c.copy_from_slice(&r[..c.len()]); } }
}

fn f16(x: f32) -> u16 { // so normais (suficiente para escalas de bloco e KV)
    let b = x.to_bits();
    let (s, e, m) = (((b >> 16) & 0x8000) as u16, ((b >> 23) & 0xff) as i32 - 112, ((b >> 13) & 0x3ff) as u16);
    if e <= 0 { s } else if e >= 31 { s | 0x7bff } else { s | ((e as u16) << 10) | m }
}
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = (((h >> 15) & 1) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    if e == 0 { return (if s == 1 { -1.0 } else { 1.0 }) * m as f32 * 5.9604645e-8; }
    f32::from_bits(s << 31 | (e + 112) << 23 | m << 13)
}

/// Bytes do GGUF (`rows` x `cols`) aleatorios, com escalas f16 validas e media ~0.
fn gen_rows(ty: T, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let rb = ty.row_bytes(cols);
    let mut v = vec![0u8; rows * rb];
    if ty == T::F32 {
        for c in v.chunks_mut(4) { c.copy_from_slice(&(rng.normal() * 0.05).to_le_bytes()); }
        return v;
    }
    rng.fill(&mut v);
    let (bb, d, dmin, doff): (usize, f32, f32, usize) = match ty {
        T::Q8_0 => (34, 0.01, 0.0, 0),
        T::Q4K => (144, 0.002, 0.015, 0),
        T::Q5K => (176, 0.002, 0.031, 0),
        T::Q6K => (210, 0.0004, 0.0, 208),
        T::IQ4XS => (136, 0.01, 0.0, 0),
        _ => unreachable!(),
    };
    for b in v.chunks_mut(bb) {
        b[doff..doff + 2].copy_from_slice(&f16(d).to_le_bytes());
        if dmin > 0.0 { b[2..4].copy_from_slice(&f16(dmin).to_le_bytes()); }
    }
    v
}

/// (elementos por unidade, bytes por tile) - espelha F<TY> / gemv_fast::unit.
fn unit_info(ty: T) -> (usize, usize) {
    match ty { T::F32 => (4, 512), T::Q8_0 => (64, 2176), T::Q4K => (256, 4608), T::Q5K => (256, 5632), T::Q6K => (256, 6720), T::IQ4XS => (256, 4352), _ => panic!("tipo {ty:?}") }
}
fn ty_id(ty: T) -> i32 { ty as u32 as i32 }

/// Palavras (f32) de um vetor x na smem: mesma conta de gemv_fast.cu / mk.cu.
pub fn xwords(ty: T, i8: bool, cols: usize) -> usize {
    let (uel, _) = unit_info(ty);
    let u = cols / uel;
    if i8 {
        let nsb = (uel / 32).max(1);
        ((u * (uel + 16)).div_ceil(4) + u * (2 * nsb + 1)).div_ceil(4) * 4
    } else {
        (u * (uel + if ty == T::F32 { 0 } else { 4 }) + cols / 32).div_ceil(4) * 4
    }
}

// ---------------- pesos ----------------
pub struct WObj {
    pub dev: DevBuf, pub ty: T, pub rows: usize, pub cols: usize, pub nmat: usize,
    pub orig: Vec<u8>,   // bytes do GGUF das primeiras linhas (todas, se nmat > 1)
    pub rms: f64,        // rms de y = W x com x ~ N(0,1) (calibra a escala)
}

fn make_w(s: &Stream, ty: T, rows: usize, cols: usize, nmat: usize, keep_rows: usize, rng: &mut Rng) -> king_cuda::Result<WObj> {
    let rb = ty.row_bytes(cols);
    let mut packed = Vec::with_capacity(nmat * ff::packed_len(ty, rows, cols));
    let mut orig = Vec::new();
    for _ in 0..nmat {
        let mut r0 = 0;
        while r0 < rows {
            let n = (rows - r0).min(4096);
            let g = gen_rows(ty, n, cols, rng);
            packed.extend(ff::repack(ty, &g, n, cols).expect("repack"));
            if nmat > 1 { orig.extend_from_slice(&g); }
            else if r0 < keep_rows { orig.extend_from_slice(&g[..g.len().min((keep_rows - r0) * rb)]); }
            r0 += n;
        }
    }
    let dev = DevBuf::new(packed.len())?;
    s.copy_htod(&dev, &packed)?;
    s.sync()?;
    let x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
    let nr = (orig.len() / rb).clamp(1, 8);
    let mut a = 0.0f64;
    for r in 0..nr { let d = dot_row(ty, &orig[r * rb..(r + 1) * rb], &x).unwrap() as f64; a += d * d; }
    Ok(WObj { dev, ty, rows, cols, nmat, orig, rms: (a / nr as f64).sqrt().max(1e-12) })
}

// ---------------- arena de ativacoes ----------------
struct Act { h: Vec<f32> }
impl Act {
    fn alloc(&mut self, n: usize) -> u64 {
        let off = self.h.len().div_ceil(64) * 64;
        self.h.resize(off + n.div_ceil(64) * 64, 0.0);
        TAG | (off as u64 * 4)
    }
    fn put(&mut self, v: &[f32]) -> u64 { let p = self.alloc(v.len()); let o = (p & !TAG) as usize / 4; self.h[o..o + v.len()].copy_from_slice(v); p }
    fn put_u16(&mut self, v: &[u16]) -> u64 {
        let p = self.alloc(v.len().div_ceil(2));
        let o = (p & !TAG) as usize / 4;
        for (i, c) in v.chunks(2).enumerate() { self.h[o + i] = f32::from_bits(c[0] as u32 | (*c.get(1).unwrap_or(&0) as u32) << 16); }
        p
    }
}

#[derive(Clone, Debug)]
pub struct Meta { pub name: String, pub layer: i32, pub wi: Option<usize>, pub bytes: u64 }

pub struct Params { pub layers: usize, pub k: usize, pub head_rows: usize, pub pool_rs: usize, pub seed: u64, pub i8_auto: bool, pub xbytes: usize }
impl Default for Params {
    fn default() -> Self { Params { layers: 40, k: 4, head_rows: 248320, pool_rs: 32, seed: 1, i8_auto: true, xbytes: 24576 } }
}

struct SetW {
    gdn: bool,
    gamma_a: u64, gamma_f: u64, gsh: u64,
    d1a: usize, upa: usize, d1f: usize, upf: usize, router: usize, shgu: usize, shdn: usize,
    // GDN
    qkv: usize, ba: usize, sout: usize, convw: u64, conv_a: u64, conv_b: u64, dt: u64, ssma: u64, ssmn: u64,
    // atencao
    aq: usize, akv: usize, ao: usize,
}

struct Out { r_mid: u64, li2: u64, f: u64, tk: u64, ydn: u64, sh: u64, gsh: u64, t_expdn: i32, t_shdn: i32, t_router: i32 }

#[derive(Default)]
struct G { name: String, wi: usize, nmat: usize, nx: usize, y: u64, pro: i32, p: [u64; 10], dep: Vec<i32>, flags: i32, topk: i32, xr: f64, out: f64, mul: f64, layer: i32 }

pub struct Mk {
    pub tasks: Vec<Task>, pub meta: Vec<Meta>, pub ws: Vec<WObj>, pub p: Params,
    pub nsm: usize, pub head_task: usize, pub act_base: u64, pub act_h: Vec<f32>,
    pub d_act: DevBuf, d_tasks: DevBuf, d_done: DevBuf, d_err: DevBuf, d_best: DevBuf, d_listen: DevBuf, d_xg: DevBuf, d_tl: DevBuf,
    _m: Module, f: Function, pub epoch: u32, pub read_bytes: u64, pub write_bytes: u64, pub w_bytes: u64,
}

struct Bd<'a> { ws: &'a [WObj], tasks: &'a mut Vec<Task>, meta: &'a mut Vec<Meta>, rot_acc: &'a mut i32, nsm: i32, xb: usize, i8_auto: bool, pool_rs: usize, act: &'a mut Act }
impl Bd<'_> {
    fn push(&mut self, mut t: Task, name: &str, wi: Option<usize>, bytes: u64, layer: i32) -> i32 {
        t.rot = *self.rot_acc % self.nsm;
        *self.rot_acc += t.nstages % self.nsm;
        t.need = if t.kind == K_TOPK { 0 } else { (0..self.nsm).filter(|&sm| { let (a, b) = stage_range(t.kind, t.nstages, t.rot, sm, self.nsm); b > a }).count() as i32 };
        self.tasks.push(t);
        self.meta.push(Meta { name: name.to_string(), layer, wi, bytes });
        self.tasks.len() as i32 - 1
    }
    fn gemv(&mut self, g: G) -> i32 {
        let w = &self.ws[g.wi];
        let (ty, rows, cols) = (w.ty, w.rows, w.cols);
        let (uel, tb) = unit_info(ty);
        let u = cols / uel;
        let tpj = if u >= 32 { u / 32 } else { 1 };
        let tpm = (rows * u).div_ceil(32);
        let pool = g.flags & FL_EXPERT != 0;
        let mut n = (SLOT / tb).max(1);
        if tpj > 1 { n = n / tpj * tpj; assert!(n >= tpj, "{}: linha nao cabe num estagio", g.name); }
        if pool { while tpm % n != 0 { n -= 1; } }
        let nmat = g.nmat.max(1);
        let nst = (nmat * tpm).div_ceil(n);
        let xw_f = xwords(ty, false, cols);
        let i8 = ty != T::F32 && !(self.i8_auto && matches!(ty, T::Q8_0 | T::Q6K) && g.nx <= 1 && xw_f * 4 + 8192 <= self.xb);
        let xw = xwords(ty, i8, cols);
        assert!(g.nx.max(1) * xw * 4 + 8192 <= self.xb, "{}: x nao cabe ({} B)", g.name, g.nx.max(1) * xw * 4);
        let scale = (g.out / (w.rms * g.xr) * if g.mul == 0.0 { 1.0 } else { g.mul }) as f32;
        let mut t = Task { kind: K_GEMV, ty: ty_id(ty), pro: g.pro, i8: i8 as i32, rows: rows as i32, cols: cols as i32, tpj: tpj as i32, n: n as i32,
            tpm: tpm as i32, nmat: nmat as i32, nstages: nst as i32, nx: g.nx.max(1) as i32, flags: g.flags, tb: tb as i32, scale,
            xwords: xw as i32, topk_task: g.topk, w: w.dev.ptr, y: g.y, p: g.p, ..Default::default() };
        if pool { t.pool_rs = self.pool_rs as i32; t.pool_eb = ff::packed_len(ty, rows, cols) as i32; }
        for (i, &d) in g.dep.iter().enumerate() { t.dep[i] = d; }
        for i in g.dep.len()..3 { t.dep[i] = -1; }
        let bytes = (nmat * tpm * tb) as u64;
        self.push(t, &g.name, Some(g.wi), bytes, g.layer)
    }
    #[allow(clippy::too_many_arguments)]
    fn special(&mut self, kind: i32, name: &str, nst: i32, dep: &[i32], w: u64, y: u64, p: [u64; 10], bytes: u64, layer: i32) -> i32 {
        let mut t = Task { kind, nstages: nst, w, y, p, topk_task: -1, ..Default::default() };
        for i in 0..3 { t.dep[i] = dep.get(i).copied().unwrap_or(-1); }
        self.push(t, name, None, bytes, layer)
    }
}

fn parr(v: &[u64]) -> [u64; 10] { let mut a = [0u64; 10]; a[..v.len()].copy_from_slice(v); a }

impl Mk {
    pub fn build(s: &Stream, p: Params) -> king_cuda::Result<Mk> {
        let dev0 = Device::new()?;
        let nsm = dev0.attr(16)? as usize;
        let mut rng = Rng::new(p.seed);
        let mut ws: Vec<WObj> = Vec::new();
        let mut act = Act { h: Vec::new() };
        let mut tasks: Vec<Task> = Vec::new();
        let mut meta: Vec<Meta> = Vec::new();
        let mut rot_acc = 0i32;
        let pool_rs = p.pool_rs;
        let gu = { ws.push(make_w(s, T::IQ4XS, 1024, 2048, pool_rs, 0, &mut rng)?); ws.len() - 1 };
        let dn = { ws.push(make_w(s, T::Q4K, 2048, 512, pool_rs, 0, &mut rng)?); ws.len() - 1 };
        // ---- conjuntos de camada ----
        let mut sets: Vec<SetW> = Vec::new();
        for si in 0..p.k {
            let gdn = si % 4 != 3;
            macro_rules! add { ($ty:expr, $r:expr, $c:expr) => {{ ws.push(make_w(s, $ty, $r, $c, 1, 64, &mut rng)?); ws.len() - 1 }}; }
            let gam = |act: &mut Act, rng: &mut Rng, n: usize| act.put(&(0..n).map(|_| 0.9 + 0.2 * rng.f()).collect::<Vec<_>>());
            let mut sw = SetW {
                gdn, gamma_a: gam(&mut act, &mut rng, 8192), gamma_f: gam(&mut act, &mut rng, 8192),
                gsh: act.put(&(0..2048).map(|_| rng.normal() * 0.05).collect::<Vec<_>>()),
                d1a: add!(T::Q8_0, 260, 8192), upa: add!(T::Q6K, 8192, 256), d1f: add!(T::Q8_0, 260, 8192), upf: add!(T::Q6K, 8192, 256),
                router: add!(T::F32, 256, 2048), shgu: add!(T::Q8_0, 1024, 2048), shdn: add!(T::Q8_0, 2048, 512),
                qkv: 0, ba: 0, sout: 0, convw: 0, conv_a: 0, conv_b: 0, dt: 0, ssma: 0, ssmn: 0, aq: 0, akv: 0, ao: 0,
            };
            if gdn {
                sw.qkv = add!(T::Q5K, 12288, 2048); sw.ba = add!(T::Q8_0, 64, 2048); sw.sout = add!(T::Q8_0, 2048, 4096);
                sw.convw = act.put(&(0..8192 * 4).map(|_| rng.normal() * 0.4).collect::<Vec<_>>());
                sw.conv_a = act.put(&(0..8192 * 3).map(|_| rng.normal() * 0.5).collect::<Vec<_>>());
                sw.conv_b = act.put(&(0..8192 * 3).map(|_| rng.normal() * 0.5).collect::<Vec<_>>());
                sw.dt = act.put(&(0..32).map(|_| rng.normal() * 0.5).collect::<Vec<_>>());
                sw.ssma = act.put(&(0..32).map(|_| -(0.01 + 3.0 * rng.f() * rng.f())).collect::<Vec<_>>());
                sw.ssmn = act.put(&(0..128).map(|_| 0.9 + 0.2 * rng.f()).collect::<Vec<_>>());
            } else {
                sw.aq = add!(T::Q8_0, 8192, 2048); sw.akv = add!(T::Q8_0, 1024, 2048); sw.ao = add!(T::Q8_0, 2048, 4096);
            }
            sets.push(sw);
        }
        let hc_d = { ws.push(make_w(s, T::Q8_0, 256, 8192, 1, 64, &mut rng)?); ws.len() - 1 };
        let hc_u = { ws.push(make_w(s, T::Q6K, 8192, 256, 1, 64, &mut rng)?); ws.len() - 1 };
        let head_w = { ws.push(make_w(s, T::Q6K, p.head_rows, 2048, 1, 2048, &mut rng)?); ws.len() - 1 };

        let mut bd = Bd { ws: &ws, tasks: &mut tasks, meta: &mut meta, rot_acc: &mut rot_acc, nsm: nsm as i32, xb: p.xbytes, i8_auto: p.i8_auto, pool_rs, act: &mut act };
        let r0 = { let e: Vec<f32> = (0..2048).map(|_| rng.normal()).collect(); let v: Vec<f32> = (0..4).flat_map(|_| e.clone()).collect(); bd.act.put(&v) };
        let mut prev: Option<Out> = None;
        let mut write_bytes = 0u64;
        for l in 0..p.layers {
            let sw = &sets[l % p.k];
            let li = l as i32;
            let nm = |s: &str| format!("L{l}.{s}");
            let li1 = bd.act.alloc(260);
            let r_in = if l == 0 { r0 } else { bd.act.alloc(8192) };
            // HC_MIX(attn): D1 (com o HC_COMBINE da camada anterior fundido) e U1
            let d1 = if let Some(pv) = &prev {
                bd.gemv(G { name: nm("hc_attn_down"), wi: sw.d1a, y: li1, pro: P_HCN_C2, flags: FL_STORE, xr: 1.0, out: 1.0, mul: 0.25, layer: li,
                    p: parr(&[pv.r_mid, sw.gamma_a, pv.ydn, pv.li2 + 256 * 4, r_in, pv.sh, pv.gsh, pv.f, pv.tk]), dep: vec![pv.t_expdn, pv.t_shdn, pv.t_router], ..Default::default() })
            } else {
                bd.gemv(G { name: nm("hc_attn_down"), wi: sw.d1a, y: li1, pro: P_HCN, xr: 1.0, out: 1.0, mul: 0.25, layer: li, p: parr(&[r0, sw.gamma_a]), ..Default::default() })
            };
            let gate1 = bd.act.alloc(8192);
            let u1 = bd.gemv(G { name: nm("hc_attn_up"), wi: sw.upa, y: gate1, pro: P_SILU, xr: 0.6, out: 1.5, layer: li, p: parr(&[li1]), dep: vec![d1], ..Default::default() });
            let pre = parr(&[r_in, sw.gamma_a, gate1]);
            let yout = bd.act.alloc(2048);
            let t_mix = if sw.gdn {
                let (qkvz, ba, o) = (bd.act.alloc(12288), bd.act.alloc(64), bd.act.alloc(4096));
                let q = bd.gemv(G { name: nm("attn_qkv_gate"), wi: sw.qkv, y: qkvz, pro: P_PRE, xr: 0.4, out: 1.0, layer: li, p: pre, dep: vec![u1], ..Default::default() });
                let b = bd.gemv(G { name: nm("ssm_beta_alpha"), wi: sw.ba, y: ba, pro: P_PRE, xr: 0.4, out: 1.0, layer: li, p: pre, dep: vec![u1], ..Default::default() });
                let sst = bd.act.put(&(0..524288).map(|_| rng.normal() * 0.1).collect::<Vec<_>>());
                let g = bd.special(K_GDN, &nm("gdn"), 256, &[q, b], sst, o, parr(&[qkvz, ba, sw.convw, sw.conv_a, sw.conv_b, sw.dt, sw.ssma]), 2 << 20, li);
                write_bytes += 2 << 20;
                bd.gemv(G { name: nm("ssm_out"), wi: sw.sout, y: yout, pro: P_GDNOUT, xr: 0.5, out: 0.5, layer: li, p: parr(&[o, qkvz + 8192 * 4, sw.ssmn]), dep: vec![g], ..Default::default() })
            } else {
                let (qa, kv, o) = (bd.act.alloc(8192), bd.act.alloc(1024), bd.act.alloc(4096));
                let q = bd.gemv(G { name: nm("attn_q"), wi: sw.aq, y: qa, pro: P_PRE, xr: 0.4, out: 1.0, layer: li, p: pre, dep: vec![u1], ..Default::default() });
                let k = bd.gemv(G { name: nm("attn_kv"), wi: sw.akv, y: kv, pro: P_PRE, xr: 0.4, out: 1.0, layer: li, p: pre, dep: vec![u1], ..Default::default() });
                let halves: Vec<u16> = (0..65536 / 2).map(|_| f16(rng.normal())).collect();
                let kvc = bd.act.put_u16(&halves);
                let a = bd.special(K_ATTN, &nm("attn"), 64, &[q, k], kvc, o, parr(&[qa, kv, kv + 512 * 4]), 65536, li);
                bd.gemv(G { name: nm("attn_out"), wi: sw.ao, y: yout, pro: P_LOAD, xr: 0.5, out: 0.5, layer: li, p: parr(&[o]), dep: vec![a], ..Default::default() })
            };
            // HC_COMBINE(attn)+HC_MIX(ffn)
            let (r_mid, li2) = (bd.act.alloc(8192), bd.act.alloc(260));
            let d2 = bd.gemv(G { name: nm("hc_ffn_down"), wi: sw.d1f, y: li2, pro: P_HCN_C1, flags: FL_STORE, xr: 1.0, out: 1.0, mul: 0.25, layer: li,
                p: parr(&[r_in, sw.gamma_f, yout, li1 + 256 * 4, r_mid]), dep: vec![t_mix], ..Default::default() });
            let gate2 = bd.act.alloc(8192);
            let u2 = bd.gemv(G { name: nm("hc_ffn_up"), wi: sw.upf, y: gate2, pro: P_SILU, xr: 0.6, out: 1.5, layer: li, p: parr(&[li2]), dep: vec![d2], ..Default::default() });
            let pre2 = parr(&[r_mid, sw.gamma_f, gate2]);
            let (f, logits, shgu, sh, expgu, ydn, tk) = (bd.act.alloc(2048), bd.act.alloc(256), bd.act.alloc(1024), bd.act.alloc(2048), bd.act.alloc(8192), bd.act.alloc(16384), bd.act.alloc(16));
            let router = bd.gemv(G { name: nm("router"), wi: sw.router, y: logits, pro: P_PRE, flags: FL_STORE, xr: 0.4, out: 2.0, layer: li,
                p: parr(&[r_mid, sw.gamma_f, gate2, 0, f]), dep: vec![u2], ..Default::default() });
            let topk = bd.special(K_TOPK, &nm("topk"), 0, &[router], 0, 0, parr(&[logits]), 0, li);
            let t_shgu = bd.gemv(G { name: nm("shexp_gate_up"), wi: sw.shgu, y: shgu, pro: P_PRE, xr: 0.4, out: 1.0, layer: li, p: pre2, dep: vec![u2], ..Default::default() });
            let t_shdn = bd.gemv(G { name: nm("shexp_down"), wi: sw.shdn, y: sh, pro: P_SWIGLU, xr: 0.5, out: 0.5, layer: li, p: parr(&[shgu]), dep: vec![t_shgu], ..Default::default() });
            let t_expgu = bd.gemv(G { name: nm("exp_gate_up"), wi: gu, nmat: 8, y: expgu, pro: P_PRE, flags: FL_EXPERT, topk, xr: 0.4, out: 1.0, layer: li, p: pre2, dep: vec![u2], ..Default::default() });
            let mut pd = parr(&[expgu]);
            pd[8] = tk;
            let t_expdn = bd.gemv(G { name: nm("exp_down"), wi: dn, nmat: 8, nx: 8, y: ydn, pro: P_SWIGLU, flags: FL_EXPERT | FL_STORETOPK, topk, xr: 0.5, out: 0.5, layer: li,
                p: pd, dep: vec![t_expgu], ..Default::default() });
            prev = Some(Out { r_mid, li2, f, tk, ydn, sh, gsh: sw.gsh, t_expdn, t_shdn, t_router: router });
        }
        // ---- cabeca ----
        let pv = prev.unwrap();
        let (lih, rfin, gateh) = (bd.act.alloc(256), bd.act.alloc(8192), bd.act.alloc(8192));
        let gh = bd.act.put(&(0..8192).map(|_| 0.9 + 0.2 * rng.f()).collect::<Vec<_>>());
        let hl = p.layers as i32;
        let d1h = bd.gemv(G { name: "head.hc_down".into(), wi: hc_d, y: lih, pro: P_HCN_C2, flags: FL_STORE, xr: 1.0, out: 1.0, mul: 0.25, layer: hl,
            p: parr(&[pv.r_mid, gh, pv.ydn, pv.li2 + 256 * 4, rfin, pv.sh, pv.gsh, pv.f, pv.tk]), dep: vec![pv.t_expdn, pv.t_shdn, pv.t_router], ..Default::default() });
        let uh = bd.gemv(G { name: "head.hc_up".into(), wi: hc_u, y: gateh, pro: P_SILU, xr: 0.6, out: 1.5, layer: hl, p: parr(&[lih]), dep: vec![d1h], ..Default::default() });
        let head_y = bd.act.alloc(p.head_rows);
        let head_task = bd.gemv(G { name: "head.output".into(), wi: head_w, y: head_y, pro: P_PRE, flags: FL_ARGMAX, xr: 0.4, out: 3.0, layer: hl, p: parr(&[rfin, gh, gateh]), dep: vec![uh], ..Default::default() }) as usize;

        // ---- dispositivo ----
        let d_act = DevBuf::new(act.h.len() * 4)?;
        s.copy_htod(&d_act, &act.h)?;
        let base = d_act.ptr;
        let fix = |v: &mut u64| if *v & TAG != 0 { *v = base + (*v & !TAG); };
        for t in tasks.iter_mut() { fix(&mut t.w); fix(&mut t.y); for q in t.p.iter_mut() { fix(q); } }
        let read_bytes: u64 = meta.iter().map(|m| m.bytes).sum();
        let w_bytes: u64 = ws.iter().map(|w| w.dev.bytes as u64).sum();
        // x montado uma vez pelo ultimo SM a terminar a dependencia (FL_XP): lista de ouvintes por tarefa
        let nt = tasks.len();
        let mut listen = vec![-1i32; nt * 4];
        for ti in 0..nt {
            let deps: Vec<i32> = tasks[ti].dep.iter().copied().filter(|&d| d >= 0).collect();
            if tasks[ti].kind != K_GEMV || deps.is_empty() || deps.iter().any(|&d| tasks[d as usize].kind == K_TOPK) { continue; }
            let slot = |l: &[i32], d: i32| (0..4).find(|&i| l[d as usize * 4 + i] < 0);
            if deps.iter().any(|&d| slot(&listen, d).is_none()) { continue; }
            for &d in &deps { let i = slot(&listen, d).unwrap(); listen[d as usize * 4 + i] = ti as i32; }
            tasks[ti].flags |= FL_XP;
        }
        let d_tasks = DevBuf::new(tasks.len() * 192)?;
        let d_listen = DevBuf::new(nt * 16)?;
        s.copy_htod(&d_listen, &listen)?;
        let d_xg = DevBuf::new(nt * XGS)?;
        let d_tl = DevBuf::new(nsm * 640 * 32 * 8)?;
        s.memset(&d_tl, 0)?;
        s.copy_htod(&d_tasks, &tasks)?;
        let d_done = DevBuf::new(tasks.len() * 128)?;
        let (d_err, d_best) = (DevBuf::new(16 + 82 * 16 * 16 * 4)?, DevBuf::new(16)?);
        s.memset(&d_done, 0)?; s.memset(&d_err, 0)?; s.memset(&d_best, 0)?;
        let m = Module::load(cubin::MK)?;
        let f = m.function("mk_run")?;
        f.set_max_dynamic_smem(SMEM_MAX as u32)?;
        s.sync()?;
        Ok(Mk { tasks, meta, ws, p, nsm, head_task, act_base: base, act_h: act.h, d_act, d_tasks, d_done, d_err, d_best, d_listen, d_xg, d_tl, _m: m, f, epoch: 0, read_bytes, write_bytes, w_bytes })
    }

    /// VRAM alocada pelo prototipo (pesos + ativacoes/estado + tarefas).
    pub fn vram_bytes(&self) -> usize { self.w_bytes as usize + self.d_act.bytes + self.d_tasks.bytes + self.d_done.bytes + self.d_listen.bytes + self.d_xg.bytes + self.d_tl.bytes }

    /// Zera contadores e restaura o estado inicial (ativacoes, GDN S, conv).
    pub fn reset(&mut self, s: &Stream) -> king_cuda::Result<()> {
        s.memset(&self.d_done, 0)?; s.memset(&self.d_err, 0)?; s.memset(&self.d_best, 0)?;
        s.copy_htod(&self.d_act, &self.act_h)?;
        self.epoch = 0;
        s.sync()
    }

    fn cfg(&self, rc: &Rc, t_lo: i32, t_hi: i32, t_only: i32) -> Cfg {
        Cfg { cw: rc.cw, pw: rc.pw, ns: rc.ns, mode: rc.mode, poll: rc.poll, l2_ahead: rc.l2_ahead, t_lo, t_hi, xbytes: rc.xbytes, t_only,
              epoch: self.epoch, tasks: self.d_tasks.ptr, done: self.d_done.ptr, err: self.d_err.ptr, best: self.d_best.ptr, listen: self.d_listen.ptr, xg: self.d_xg.ptr, tl: self.d_tl.ptr }
    }
    fn launch(&self, s: &Stream, rc: &Rc, t_lo: i32, t_hi: i32, t_only: i32) -> king_cuda::Result<()> {
        assert!(rc.ok(), "Rc invalido: {rc:?}");
        let mut c = self.cfg(rc, t_lo, t_hi, t_only);
        let l = Launch { grid: (self.nsm as u32, 1, 1), block: (512, 1, 1), smem: rc.smem() as u32 };
        // SAFETY: mk_run(Cfg) recebe a struct por valor; `c` e repr(C) e espelha Cfg de mk.cu.
        unsafe { s.launch_cooperative(self.f, l, &mut [arg!(c)]) }
    }
    /// Um token: UM lancamento.
    pub fn token(&mut self, s: &Stream, rc: &Rc) -> king_cuda::Result<()> { self.token_to(s, rc, self.tasks.len() as i32) }
    /// Igual, so as tarefas [0, t_hi) (depuracao).
    pub fn token_to(&mut self, s: &Stream, rc: &Rc, t_hi: i32) -> king_cuda::Result<()> {
        self.epoch += 1;
        self.launch(s, rc, 0, t_hi, -1)
    }
    /// Um token: um lancamento por tarefa (o top-k vai junto com os experts).
    pub fn token_per_task(&mut self, s: &Stream, rc: &Rc) -> king_cuda::Result<()> {
        self.epoch += 1;
        let rc = Rc { l2_ahead: 0, ..*rc };
        for t in 0..self.tasks.len() {
            let tk = &self.tasks[t];
            if tk.kind == K_TOPK { continue; }
            let lo = if tk.flags & FL_EXPERT != 0 { tk.topk_task } else { t as i32 };
            self.launch(s, &rc, lo, t as i32 + 1, t as i32)?;
        }
        Ok(())
    }
    /// Progresso por (bloco, warp) deixado pelo modo M_DBG: [t, q, fase, _].
    pub fn progress(&self, s: &Stream) -> king_cuda::Result<Vec<i32>> {
        let mut v = vec![0i32; self.d_err.bytes / 4];
        s.copy_dtoh(&mut v, &self.d_err)?; s.sync()?;
        Ok(v[16..].to_vec())
    }
    /// Ciclos por tarefa na SM 0 (modo M_PROF): [espera deps, prologo, estagios, cauda].
    pub fn prof(&self, s: &Stream) -> king_cuda::Result<Vec<[i32; 8]>> {
        let mut v = vec![0i32; self.d_err.bytes / 4];
        s.copy_dtoh(&mut v, &self.d_err)?; s.sync()?;
        Ok((0..self.tasks.len()).map(|t| [v[8000 + 8 * t], v[8001 + 8 * t], v[8002 + 8 * t], v[8003 + 8 * t], v[8004 + 8 * t], v[8005 + 8 * t], v[8006 + 8 * t], v[8007 + 8 * t]]).collect())
    }
    pub fn clear_tl(&self, s: &Stream) -> king_cuda::Result<()> { s.memset(&self.d_tl, 0) }
    /// Linha do tempo (M_TL): [sm][640][16] globaltimer ns do ultimo token.
    pub fn timeline(&self, s: &Stream) -> king_cuda::Result<Vec<u64>> {
        let mut v = vec![0u64; self.d_tl.bytes / 8];
        s.copy_dtoh(&mut v, &self.d_tl)?; s.sync()?;
        Ok(v)
    }
    pub fn err_code(&self, s: &Stream) -> king_cuda::Result<i32> {
        Ok(self.err_info(s)?[0])
    }
    /// [codigo, bloco, warp, info] do primeiro erro do kernel.
    pub fn err_info(&self, s: &Stream) -> king_cuda::Result<[i32; 4]> {
        let mut v = [0i32; 4];
        s.copy_dtoh(&mut v, &self.d_err)?; s.sync()?;
        Ok(v)
    }
    /// (valor, indice) do argmax da cabeca no ultimo token.
    pub fn best(&self, s: &Stream) -> king_cuda::Result<(f32, usize)> {
        let mut v = [0u64; 2];
        s.copy_dtoh(&mut v, &self.d_best)?; s.sync()?;
        let k = v[(self.epoch & 1) as usize];
        let b = (k >> 32) as u32;
        let b = b ^ if b >> 31 != 0 { 0x8000_0000 } else { 0xFFFF_FFFF };
        Ok((f32::from_bits(b), (0xFFFF_FFFFu32 - k as u32) as usize))
    }
}

// ---------------- verificacao contra o CPU ----------------
pub struct Check { pub name: String, pub err: f64, pub cos: f64, pub tol: f64 }
impl Check { pub fn ok(&self) -> bool { self.err.is_finite() && self.err <= self.tol } }

fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn cmp(got: &[f32], want: &[f32]) -> (f64, f64) { // (max|d| / rms(want), cos)
    let (mut m, mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) { let (g, w) = (g as f64, w as f64); m = m.max((g - w).abs()); ab += g * w; aa += g * g; bb += w * w; }
    let rms = (bb / want.len() as f64).sqrt().max(1e-30);
    (m / rms, if aa == 0.0 || bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt()) })
}

impl Mk {
    fn at<'a>(&self, a: &'a [f32], p: u64, n: usize) -> &'a [f32] { let o = ((p - self.act_base) / 4) as usize; &a[o..o + n] }

    /// x (nx vetores) que o prologo da tarefa deveria produzir, recalculado no CPU a partir de `a` (arena depois da execucao).
    fn cpu_x(&self, t: &Task, a: &[f32]) -> Vec<Vec<f32>> {
        let rd = |p: u64, n: usize| self.at(a, p, n);
        let cols = t.cols as usize;
        let rs = |ss: f32, n: f32| 1.0 / (ss / n + 1e-6).sqrt();
        match t.pro {
            P_LOAD => vec![rd(t.p[0], cols).to_vec()],
            P_HCN | P_HCN_C1 | P_HCN_C2 => {
                let r0 = rd(t.p[0], 8192);
                let g = rd(t.p[1], 8192);
                let mut z = vec![0f32; 2048];
                if t.pro == P_HCN_C1 { z.copy_from_slice(rd(t.p[2], 2048)); }
                if t.pro == P_HCN_C2 {
                    let sg = sig(rd(t.p[6], 2048).iter().zip(rd(t.p[7], 2048)).map(|(a, b)| a * b).sum::<f32>());
                    let tw = &rd(t.p[8], 16)[8..16];
                    let (ydn, sh) = (rd(t.p[2], 8 * 2048), rd(t.p[5], 2048));
                    for e in 0..2048 { z[e] = sg * sh[e] + (0..8).map(|j| tw[j] * ydn[j * 2048 + e]).sum::<f32>(); }
                }
                let inj = if t.pro == P_HCN { &[0f32; 4][..] } else { rd(t.p[3], 4) };
                let r: Vec<f32> = (0..8192).map(|i| if t.pro == P_HCN { r0[i] } else { r0[i] + z[i & 2047] * 2.0 * sig(inj[i >> 11]) }).collect();
                let ss: Vec<f32> = (0..4).map(|s| r[s * 2048..(s + 1) * 2048].iter().map(|v| v * v).sum()).collect();
                vec![(0..8192).map(|i| r[i] * rs(ss[i >> 11], 2048.0) * g[i]).collect()]
            }
            P_PRE => {
                let (r, g, gate) = (rd(t.p[0], 8192), rd(t.p[1], 8192), rd(t.p[2], 8192));
                let ss: Vec<f32> = (0..4).map(|s| r[s * 2048..(s + 1) * 2048].iter().map(|v| v * v).sum()).collect();
                vec![(0..2048).map(|e| 0.25 * (0..4).map(|s| { let i = s * 2048 + e; r[i] * rs(ss[s], 2048.0) * g[i] * sig(gate[i]) }).sum::<f32>()).collect()]
            }
            P_SILU => vec![rd(t.p[0], cols).iter().map(|&v| v * sig(v)).collect()],
            P_GDNOUT => {
                let (o, z, nw) = (rd(t.p[0], 4096), rd(t.p[1], 4096), rd(t.p[2], 128));
                let ss: Vec<f32> = (0..32).map(|h| o[h * 128..(h + 1) * 128].iter().map(|v| v * v).sum()).collect();
                vec![(0..4096).map(|e| o[e] * rs(ss[e >> 7], 128.0) * nw[e & 127] * sig(z[e])).collect()]
            }
            _ => (0..t.nx as usize).map(|j| { let gu = rd(t.p[0] + j as u64 * 4096, 1024); (0..512).map(|e| gu[e] * sig(gu[e]) * gu[512 + e]).collect() }).collect(),
        }
    }

    fn exp_down_of(&self, layer: i32) -> &Task {
        self.tasks.iter().zip(&self.meta).find(|(_, mm)| mm.layer == layer && mm.name.ends_with(".exp_down")).unwrap().0
    }

    /// Roda UM token (epoch 1, estado inicial) com `rc` e compara cada tarefa com o CPU e com o `gemv_fast` isolado.
    pub fn verify(&mut self, s: &Stream, rc: &Rc, max_layer: Option<usize>) -> king_cuda::Result<Vec<Check>> {
        self.reset(s)?;
        self.token(s, rc)?;
        s.sync()?;
        let e = self.err_code(s)?;
        let mut out = Vec::new();
        if e != 0 { out.push(Check { name: format!("ERR code {e}"), err: f64::INFINITY, cos: 0.0, tol: 0.0 }); return Ok(out); }
        let mut a = vec![0f32; self.act_h.len()];
        s.copy_dtoh(&mut a, &self.d_act)?; s.sync()?;
        let mut fast = Fast::new()?;
        fast.auto = false;
        let pool_rs = self.p.pool_rs;
        for (ti, t) in self.tasks.iter().enumerate() {
            let m = &self.meta[ti];
            if std::env::var("MK_TRACE").is_ok() { eprintln!("verify {ti} {}", m.name); }
            if max_layer.is_some_and(|n| m.layer as usize >= n && !m.name.starts_with("head")) { continue; }
            match t.kind {
                K_GEMV => {
                    let w = &self.ws[m.wi.unwrap()];
                    let (rows, cols, nmat) = (t.rows as usize, t.cols as usize, t.nmat as usize);
                    let xs = self.cpu_x(t, &a);
                    let xflat: Vec<f32> = xs.iter().flatten().copied().collect();
                    let dx = crate::upload(s, &xflat)?;
                    let idv: Vec<i32> = if t.flags & FL_EXPERT != 0 { self.at(&a, self.exp_down_of(m.layer).p[8], 8).iter().map(|f| f.to_bits() as i32).collect() } else { vec![] };
                    let ids: Vec<i32> = idv.iter().map(|&id| id % pool_rs as i32).collect();
                    let did = if ids.is_empty() { None } else { Some(crate::upload(s, &ids)?) };
                    let dy = DevBuf::new(nmat * rows * 4)?;
                    fast.int8 = t.i8 != 0;
                    fast.batch(s, w.ty, w.dev.ptr, did.as_ref().map_or(0, |d| d.ptr), nmat, dx.ptr, if t.nx > 1 { cols } else { 0 }, dy.ptr, rows, cols)?;
                    let want: Vec<f32> = crate::download(s, &dy, nmat * rows)?.iter().map(|v| v * t.scale).collect();
                    let got = self.at(&a, t.y, nmat * rows);
                    let (err, cos) = cmp(got, &want);
                    out.push(Check { name: format!("{} vs gemv_fast", m.name), err, cos, tol: if t.i8 != 0 { 2e-2 } else { 2e-3 } });
                    // amostra de linhas contra dequant_row + dot (x em f32; o int8 acrescenta ~1e-2)
                    let rb = w.ty.row_bytes(cols);
                    let (mut g2, mut w2) = (vec![], vec![]);
                    if nmat == 1 && !w.orig.is_empty() {
                        for r in 0..(w.orig.len() / rb).min(rows).min(16) { w2.push(dot_row(w.ty, &w.orig[r * rb..(r + 1) * rb], &xs[0]).unwrap() * t.scale); g2.push(got[r]); }
                    } else if nmat > 1 {
                        for j in 0..nmat { for r in 0..4 {
                            let off = ((idv[j] as usize % pool_rs) * rows + r) * rb;
                            w2.push(dot_row(w.ty, &w.orig[off..off + rb], &xs[if t.nx > 1 { j } else { 0 }]).unwrap() * t.scale);
                            g2.push(got[j * rows + r]);
                        } }
                    }
                    if !g2.is_empty() { let (err, cos) = cmp(&g2, &w2); out.push(Check { name: format!("{} vs dot_row", m.name), err, cos, tol: if t.i8 != 0 { 8e-2 } else { 5e-3 } }); }
                }
                K_GDN => {
                    let rd = |p: u64, n: usize| self.at(&a, p, n);
                    let h0 = |p: u64, n: usize| { let o = ((p - self.act_base) / 4) as usize; &self.act_h[o..o + n] };
                    let (qkvz, ba, cw, cin, dt, sa) = (rd(t.p[0], 12288), rd(t.p[1], 64), rd(t.p[2], 32768), h0(t.p[4], 24576), rd(t.p[5], 32), rd(t.p[6], 32));
                    let s0 = h0(t.w, 524288);
                    let conv = |ch: usize| { let z = cw[ch * 4] * cin[ch * 3] + cw[ch * 4 + 1] * cin[ch * 3 + 1] + cw[ch * 4 + 2] * cin[ch * 3 + 2] + cw[ch * 4 + 3] * qkvz[ch]; z * sig(z) };
                    let (mut o, mut sn) = (vec![0f32; 4096], vec![0f32; 524288]);
                    for hd in 0..32 {
                        let hk = hd % 16;
                        let norm = |base: usize| { let v: Vec<f32> = (0..128).map(|i| conv(base + hk * 128 + i)).collect(); let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt(); v.iter().map(|x| x * r).collect::<Vec<f32>>() };
                        let (q, k) = (norm(0), norm(2048));
                        let beta = sig(ba[hd]);
                        let x = ba[32 + hd] + dt[hd];
                        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                        let d = (sp * sa[hd]).exp();
                        for c in 0..128 {
                            let f = hd * 128 + c;
                            let v = conv(4096 + f);
                            let kv: f32 = (0..128).map(|i| s0[f * 128 + i] * k[i]).sum();
                            let delta = (v - d * kv) * beta;
                            let mut r = 0f32;
                            for i in 0..128 { let sv = d * s0[f * 128 + i] + k[i] * delta; sn[f * 128 + i] = sv; r += sv * q[i]; }
                            o[f] = r * 0.088388347;
                        }
                    }
                    let (e1, c1) = cmp(rd(t.y, 4096), &o);
                    out.push(Check { name: format!("{} o vs cpu", m.name), err: e1, cos: c1, tol: 1e-3 });
                    let (e2, c2) = cmp(rd(t.w, 524288), &sn);
                    out.push(Check { name: format!("{} S vs cpu", m.name), err: e2, cos: c2, tol: 1e-3 });
                }
                K_ATTN => {
                    let (qa, kv, kc) = (self.at(&a, t.p[0], 8192), self.at(&a, t.p[1], 1024), self.at(&a, t.w, 16384));
                    let half = |i: usize| -> f32 { let w = kc[i / 2].to_bits(); f16_to_f32(if i % 2 == 0 { w & 0xffff } else { w >> 16 } as u16) };
                    let mut o = vec![0f32; 4096];
                    for hq in 0..16 {
                        let kvh = hq >> 3;
                        let (q, gate) = (&qa[hq * 512..hq * 512 + 256], &qa[hq * 512 + 256..hq * 512 + 512]);
                        let kb = kvh * 16384; // em halves: [K 32x256 | V 32x256] por kv head
                        let mut sc: Vec<f32> = (0..32).map(|p| (0..256).map(|d| half(kb + p * 256 + d) * q[d]).sum::<f32>() * 0.0625).collect();
                        sc.push((0..256).map(|d| kv[kvh * 256 + d] * q[d]).sum::<f32>() * 0.0625);
                        let mx = sc.iter().cloned().fold(-1e30, f32::max);
                        let ex: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
                        let sm: f32 = ex.iter().sum();
                        for d in 0..256 {
                            let acc: f32 = (0..32).map(|p| ex[p] / sm * half(kb + 8192 + p * 256 + d)).sum::<f32>() + ex[32] / sm * kv[512 + kvh * 256 + d];
                            o[hq * 256 + d] = acc * sig(gate[d]);
                        }
                    }
                    let (e1, c1) = cmp(self.at(&a, t.y, 4096), &o);
                    out.push(Check { name: format!("{} o vs cpu", m.name), err: e1, cos: c1, tol: 1e-3 });
                }
                _ => {
                    let lg = self.at(&a, t.p[0], 256);
                    let mx = lg.iter().cloned().fold(-1e30, f32::max);
                    let ex: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    let mut idx: Vec<usize> = (0..256).collect();
                    idx.sort_by(|&x, &y| lg[y].total_cmp(&lg[x]).then(x.cmp(&y)));
                    let top = &idx[..8];
                    let tot: f32 = top.iter().map(|&i| ex[i] / sm).sum();
                    let got = self.at(&a, self.exp_down_of(m.layer).p[8], 16);
                    let ids_ok = (0..8).all(|j| got[j].to_bits() as usize == top[j]);
                    let want_w: Vec<f32> = top.iter().map(|&i| ex[i] / sm / tot).collect();
                    let (e, c) = cmp(&got[8..16], &want_w);
                    out.push(Check { name: format!("{} top8 ids", m.name), err: if ids_ok { 0.0 } else { 1.0 }, cos: c, tol: 0.0 });
                    out.push(Check { name: format!("{} top8 weights", m.name), err: e, cos: c, tol: 1e-4 });
                }
            }
        }
        // argmax da cabeca + sanidade numerica
        let lg = self.at(&a, self.tasks[self.head_task].y, self.p.head_rows);
        let (bi, bv) = lg.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
        let (gv, gi) = self.best(s)?;
        out.push(Check { name: format!("head argmax gpu={gi} ({gv}) cpu={bi} ({bv})"), err: if gi == bi && gv == bv { 0.0 } else { 1.0 }, cos: 1.0, tol: 0.0 });
        out.push(Check { name: "todas as ativacoes finitas".into(), err: if a.iter().all(|v| v.is_finite()) { 0.0 } else { 1.0 }, cos: 1.0, tol: 0.0 });
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_range_partitions_every_stage_once() {
        for &nsm in &[82, 7] {
            for &(n, rot) in &[(1, 0), (16, 5), (81, 80), (82, 3), (83, 40), (1000, 17), (62080, 9)] {
                let rot = rot % nsm;
                let mut seen = vec![0u8; n as usize];
                for sm in 0..nsm { let (a, b) = stage_range(K_GEMV, n, rot, sm, nsm); for g in a..b { seen[g as usize] += 1; } }
                assert!(seen.iter().all(|&c| c == 1), "n={n} rot={rot} nsm={nsm}");
            }
        }
        let mut seen = vec![0u8; 64];
        for sm in 0..82 { let (a, b) = stage_range(K_ATTN, 64, 70, sm, 82); for g in a..b { seen[g as usize] += 1; } }
        assert!(seen.iter().all(|&c| c == 1));
    }

    #[test]
    fn f16_round_trip() {
        for &x in &[0.01f32, 0.5, 1.0, -3.25, 100.0] { assert!((f16_to_f32(f16(x)) / x - 1.0).abs() < 1e-3, "{x}"); }
    }

    /// Cadeia pequena (4 camadas, cabeca de 4096 linhas) contra o CPU. Pula se a GPU estiver sem folga.
    #[test]
    fn mini_chain_matches_cpu() {
        let dev = Device::new().unwrap();
        let (free, _) = dev.mem_info().unwrap();
        if free < 1500 << 20 { eprintln!("SKIP: so {} MiB livres", free >> 20); return; }
        let s = Stream::new().unwrap();
        let mut mk = Mk::build(&s, Params { layers: 4, k: 4, head_rows: 4096, pool_rs: 16, ..Default::default() }).unwrap();
        let r = mk.verify(&s, &Rc::default(), None).unwrap();
        for c in &r { eprintln!("{:<60} err {:.2e} cos {:.6}", c.name, c.err, c.cos); }
        assert!(r.iter().all(|c| c.ok()), "falhas: {:?}", r.iter().filter(|c| !c.ok()).map(|c| &c.name).collect::<Vec<_>>());
    }
}
