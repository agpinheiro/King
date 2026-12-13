//! V0e (docs/fase-v/v0e-roteador-cabeca-ple.md): roteador, cabeca triada e PLE de m = 1..8 colunas (kernels em `kernels/v0e.cu`),
//! cada um lendo o peso uma vez para as colunas. Prototipo de medida: nada aqui entra no forward ainda (a V2 integra).
use king_cuda::{DevBuf, Function, Launch, Module, Stream, arg, cubin};

type Res<T> = king_cuda::Result<T>;

/// Colunas do kernel que atende `m` (m = 3 usa 4, 5..7 usa 8).
pub fn nc_of(m: usize) -> usize { assert!((1..=8).contains(&m)); m.next_power_of_two() }
const VH_CAP: usize = 262144;

pub struct V0e {
    m: Module,
}

impl V0e {
    pub fn new() -> Res<Self> { Ok(Self { m: Module::load(cubin::V0E)? }) }
    fn f(&self, name: String) -> Res<Function> { self.m.function(&name) }

    // ------------------------------------------------------------------------------------------ roteador
    /// Roteador de `m` colunas num lancamento: `w` = ffn_gate_inp F32 [256][2048] (layout do GGUF), `wg` = ffn_gate_inp_shexp F32 [2048],
    /// `x` = f32 [m][sx]. Saidas: `ids` int [m][8], `wts` f32 [m][8] (softmax dos 8 maiores logits), `sgate` f32 [m] (dot cru do
    /// shared gate); `lg` = scratch f32 [m][260] e `done` = u32 zerado na carga. `rpw` = linhas por warp (1, 2 ou 4).
    #[allow(clippy::too_many_arguments)]
    pub fn route(&self, s: &Stream, m: usize, rpw: usize, w: u64, wg: u64, x: u64, sx: usize, lg: u64, ids: u64, wts: u64, sgate: u64, done: u64) -> Res<()> {
        let f = self.f(format!("v0e_route_n{}_r{rpw}", nc_of(m)))?;
        let nb = 257usize.div_ceil(4 * rpw);
        let (mut w, mut wg, mut x, mut sx, mut lg, mut ids, mut wts, mut sgate, mut done) = (w, wg, x, sx as i32, lg, ids, wts, sgate, done);
        // SAFETY: assinatura de v0e_route_n*_r* em v0e.cu.
        unsafe { s.launch(f, Launch { grid: (nb as u32, 1, 1), block: (128, 1, 1), smem: 0 },
                          &mut [arg!(w), arg!(wg), arg!(x), arg!(sx), arg!(lg), arg!(ids), arg!(wts), arg!(sgate), arg!(done)]) }
    }

    /// Roteador com o x na smem: `nw` (4 ou 8) warps por bloco, uma linha por warp; mesmos argumentos e saidas de `route`.
    #[allow(clippy::too_many_arguments)]
    pub fn route_s(&self, s: &Stream, m: usize, nw: usize, w: u64, wg: u64, x: u64, sx: usize, lg: u64, ids: u64, wts: u64, sgate: u64, done: u64) -> Res<()> {
        let nc = nc_of(m);
        let f = self.f(format!("v0e_routes_n{nc}_w{nw}"))?;
        let smem = nc * 8192;
        if smem > 48 * 1024 { f.set_max_dynamic_smem(smem as u32)?; }
        let nb = 257usize.div_ceil(nw);
        let (mut w, mut wg, mut x, mut sx, mut lg, mut ids, mut wts, mut sgate, mut done) = (w, wg, x, sx as i32, lg, ids, wts, sgate, done);
        // SAFETY: assinatura de v0e_routes_n*_w* em v0e.cu.
        unsafe { s.launch(f, Launch { grid: (nb as u32, 1, 1), block: (nw as u32 * 32, 1, 1), smem: smem as u32 },
                          &mut [arg!(w), arg!(wg), arg!(x), arg!(sx), arg!(lg), arg!(ids), arg!(wts), arg!(sgate), arg!(done)]) }
    }

    // ------------------------------------------------------------------------------------------ PLE
    /// ple_key [8192][2048] e ple_value [2048][2048] (BF16, como no GGUF) aplicados as `m` colunas de `x` f32 [m][sx]:
    /// `key` f32 [m][8192], `value` f32 [m][2048]. Um lancamento, `nblk` blocos de 512 threads (82 = um por SM).
    #[allow(clippy::too_many_arguments)]
    pub fn ple(&self, s: &Stream, m: usize, nblk: usize, wk: u64, wv: u64, x: u64, sx: usize, key: u64, value: u64) -> Res<()> {
        let nc = nc_of(m);
        let f = self.f(format!("v0e_ple_n{nc}"))?;
        let smem = nc * 8192;
        if smem > 48 * 1024 { f.set_max_dynamic_smem(smem as u32)?; }
        let (mut wk, mut wv, mut x, mut sx, mut key, mut value) = (wk, wv, x, sx as i32, key, value);
        // SAFETY: assinatura de v0e_ple_n* em v0e.cu.
        unsafe { s.launch(f, Launch { grid: (nblk as u32, 1, 1), block: (512, 1, 1), smem: smem as u32 }, &mut [arg!(wk), arg!(wv), arg!(x), arg!(sx), arg!(key), arg!(value)]) }
    }

    // ------------------------------------------------------------------------------------------ cabeca
    /// Planos da triagem (4 bits + escalas, 5o bit) a partir do Q6_K repacked: o mesmo que `hs_build` do S6 (so o microbench os monta).
    pub fn hs_build(&self, s: &Stream, q6: u64, m4: u64, m1: u64, nt: usize) -> Res<()> {
        let f = self.m.function("v0e_hs_build")?;
        let (mut q, mut a, mut b, mut n) = (q6, m4, m1, nt as i32);
        // SAFETY: v0e_hs_build(const u8*, u8*, u8*, int); uma thread por unidade.
        unsafe { s.launch(f, Launch { grid: ((nt * 32).div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(q), arg!(a), arg!(b), arg!(n)]) }
    }
    pub fn head(&self, nt: usize, nsm: usize) -> Res<VHead> { VHead::new(self, nt, nsm) }
}

/// Cabeca triada greedy de `m` colunas: scratch e lancamentos. `nt` = tiles de 4 linhas do output.weight.
/// Etapas: A triagem (4 bits), B lista (S + B >= L), B2 refino de 5 bits da lista + B3 lista final, C Q6_K exato e argmax.
pub struct VHead {
    nt: usize, nb1: usize, nsm: usize,
    sb: DevBuf, g: DevBuf, cnt: DevBuf, cand: DevBuf, pub clog: DevBuf, packed: DevBuf, done: DevBuf,
    sb5: DevBuf, l2: DevBuf, cnt2: DevBuf, cand2: DevBuf,
    /// saidas: id int [8] (-1: sem candidata), logit f32 [8], tamanhos int [16]: [0..8) lista final, [8..16) lista de 4 bits
    pub id: DevBuf, pub val: DevBuf, pub n: DevBuf,
    /// x em dois termos int8 (padrao) ou um; triagem em duas passadas de 4 colunas (m = 8); refino de 5 bits
    pub two_term: bool, pub two_pass: bool, pub refine: bool,
    hscr: [Function; 4], hscr1: [Function; 4], cand_f: [Function; 4], rf: [Function; 4], rf1: [Function; 4], c2: [Function; 4], exact: [Function; 4],
}
impl VHead {
    fn new(v: &V0e, nt: usize, nsm: usize) -> Res<Self> {
        let nb1 = 2 * nsm;
        let fs = |p: &str| -> Res<[Function; 4]> { Ok([v.f(format!("{p}_n1"))?, v.f(format!("{p}_n2"))?, v.f(format!("{p}_n4"))?, v.f(format!("{p}_n8"))?]) };
        let this = Self {
            nt, nb1, nsm, sb: DevBuf::new(8 * nt * 4 * 8)?, g: DevBuf::new(8 * nb1 * 4)?, cnt: DevBuf::new(32)?, cand: DevBuf::new(8 * VH_CAP * 4)?,
            clog: DevBuf::new(8 * VH_CAP * 4)?, packed: DevBuf::new(64)?, done: DevBuf::new(16)?,
            sb5: DevBuf::new(8 * VH_CAP * 8)?, l2: DevBuf::new(32)?, cnt2: DevBuf::new(32)?, cand2: DevBuf::new(8 * VH_CAP * 4)?,
            id: DevBuf::new(32)?, val: DevBuf::new(32)?, n: DevBuf::new(64)?,
            two_term: true, two_pass: false, refine: true,
            hscr: fs("v0e_hscr")?, hscr1: fs("v0e_hscr1")?, cand_f: fs("v0e_cand")?, rf: fs("v0e_ref")?, rf1: fs("v0e_ref1")?, c2: fs("v0e_cand2")?, exact: fs("v0e_exact")?,
        };
        for (i, _) in this.hscr.iter().enumerate() {
            let nc = 1 << i;
            for f in [&this.hscr[i], &this.hscr1[i], &this.rf[i], &this.rf1[i]] { f.set_max_dynamic_smem((nc * 3 * 8 * 256) as u32)?; }
        }
        for (i, f) in this.exact.iter().enumerate() { let nc = 1 << i; f.set_max_dynamic_smem((nc * 8320) as u32)?; }
        Ok(this)
    }
    pub fn id_dev(&self) -> &DevBuf { &self.id }
    /// As etapas (`stages` = 1: so a triagem, 2: ate a lista de 4 bits, 3: ate a lista final, 4: tudo) para `m` colunas: `m4`, `m1` = planos
    /// (`hs_build`), `mw` = o Q6_K repacked, `x` = f32 [m][sx] (a entrada da cabeca, 2048). Sem `refine` o refino e o passo B3 saem e a
    /// exata le a lista de 4 bits.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, s: &Stream, m: usize, m4: u64, m1: u64, mw: u64, x: u64, sx: usize, stages: usize) -> Res<()> {
        let i = nc_of(m).trailing_zeros() as usize;
        let nc = 1usize << i;
        let nrows = self.nt * 4;
        let (mut m4, mut m1, mut mw, mut x, mut sx, mut nt, mut nrows_i) = (m4, m1, mw, x, sx as i32, self.nt as i32, nrows as i32);
        let (mut sb, mut g, mut cnt, mut packed, mut done) = (self.sb.ptr, self.g.ptr, self.cnt.ptr, self.packed.ptr, self.done.ptr);
        let (mut cand, mut clog, mut id, mut val, mut nn, mut nb1) = (self.cand.ptr, self.clog.ptr, self.id.ptr, self.val.ptr, self.n.ptr, self.nb1 as i32);
        let (mut sb5, mut l2, mut cnt2, mut cand2) = (self.sb5.ptr, self.l2.ptr, self.cnt2.ptr, self.cand2.ptr);
        let hs = if self.two_term { &self.hscr } else { &self.hscr1 };
        let rf = if self.two_term { &self.rf } else { &self.rf1 };
        // SAFETY: assinaturas de v0e_hscr*_n*, v0e_cand_n*, v0e_ref*_n*, v0e_cand2_n*, v0e_exact_n* em v0e.cu; scratch dimensionado em `new`.
        unsafe {
            if self.two_pass && nc == 8 {
                // duas passadas de 4 colunas: as colunas 4..8 usam x, SB e G deslocados (a lista e o resto veem as 8)
                s.launch(hs[2], Launch { grid: (self.nb1 as u32, 1, 1), block: (256, 1, 1), smem: (4 * 3 * 8 * 256) as u32 },
                         &mut [arg!(m4), arg!(nt), arg!(x), arg!(sx), arg!(sb), arg!(nrows_i), arg!(g), arg!(cnt), arg!(packed), arg!(done)])?;
                let (mut x4, mut sb4, mut g4) = (x + 4 * sx as u64 * 4, sb + (4 * nrows * 8) as u64, g + (4 * self.nb1 * 4) as u64);
                s.launch(hs[2], Launch { grid: (self.nb1 as u32, 1, 1), block: (256, 1, 1), smem: (4 * 3 * 8 * 256) as u32 },
                         &mut [arg!(m4), arg!(nt), arg!(x4), arg!(sx), arg!(sb4), arg!(nrows_i), arg!(g4), arg!(cnt), arg!(packed), arg!(done)])?;
            } else {
                s.launch(hs[i], Launch { grid: (self.nb1 as u32, 1, 1), block: (256, 1, 1), smem: (nc * 3 * 8 * 256) as u32 },
                         &mut [arg!(m4), arg!(nt), arg!(x), arg!(sx), arg!(sb), arg!(nrows_i), arg!(g), arg!(cnt), arg!(packed), arg!(done)])?;
            }
            if stages < 2 { return Ok(()); }
            s.launch(self.cand_f[i], Launch { grid: (self.nsm as u32 * 2, 1, 1), block: (256, 1, 1), smem: 0 },
                     &mut [arg!(sb), arg!(nrows_i), arg!(g), arg!(nb1), arg!(cnt), arg!(cand), arg!(l2), arg!(cnt2)])?;
            if stages < 3 { return Ok(()); }
            let (mut ecnt, mut ecand) = (cnt, cand);
            if self.refine {
                s.launch(rf[i], Launch { grid: (self.nsm as u32 * 2, 1, 1), block: (256, 1, 1), smem: (nc * 3 * 8 * 256) as u32 },
                         &mut [arg!(m4), arg!(m1), arg!(x), arg!(sx), arg!(sb), arg!(nrows_i), arg!(cnt), arg!(cand), arg!(sb5), arg!(l2)])?;
                s.launch(self.c2[i], Launch { grid: (self.nsm as u32 * 2, 1, 1), block: (256, 1, 1), smem: 0 },
                         &mut [arg!(cnt), arg!(cand), arg!(sb5), arg!(l2), arg!(cnt2), arg!(cand2)])?;
                ecnt = cnt2; ecand = cand2;
            }
            if stages < 4 { return Ok(()); }
            s.launch(self.exact[i], Launch { grid: (self.nsm as u32 * 2, 1, 1), block: (256, 1, 1), smem: (nc * 8320) as u32 },
                     &mut [arg!(mw), arg!(x), arg!(sx), arg!(ecnt), arg!(ecand), arg!(clog), arg!(packed), arg!(done), arg!(id), arg!(val), arg!(nn), arg!(cnt)])?;
        }
        Ok(())
    }
}
