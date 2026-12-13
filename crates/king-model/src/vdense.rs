//! V0b (docs/fase-v/v0b-densos.md): GEMV denso de m = 1..8 colunas com fusao horizontal (kernels em `kernels/vdense.cu`),
//! sobre os pesos repacked do King (`gemv_fast::repack`; nenhuma segunda copia). Prototipo de medida: nada aqui entra no forward.
use king_cuda::{DevBuf, Function, Launch, Module, Stream, arg, cubin};
use king_quant::GgmlType;

/// Warps por bloco (espelha VW em vdense.cu).
pub const VW: usize = 8;
const SMEM_MAX: usize = 99 * 1024;

/// Mesma ordem de campos que `VSeg` em vdense.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct VSeg { w: u64, x: u64, xds: u64, y: u64, ty: i32, rows: i32, u: i32, ys: i32, xs: i32, ks: i32, pad: [i32; 2] }
fn dbg_flag() -> i32 { std::env::var("VB_DBG").ok().and_then(|v| v.parse().ok()).unwrap_or(0) }

/// Uma matriz do lancamento. `x`: int8 [col][k] (passo `xs`) para os tipos quantizados, f32 [col][k] para F32/BF16;
/// `xds`: float2 (d, d*soma) por sub-bloco de 32 [col][xs/32] (so os tipos quantizados). `y[col*ys + row]`.
#[derive(Clone, Copy)]
pub struct Seg { pub w: u64, pub ty: GgmlType, pub rows: usize, pub k: usize, pub x: u64, pub xds: u64, pub xs: usize, pub y: u64, pub ys: usize }

/// (tipo id do kernel, elementos por unidade, bytes por unidade (16 B por pedaco + cauda), pedacos de 16 B, cauda, folga de ds, P do anel)
fn desc(ty: GgmlType) -> (i32, usize, usize, usize, usize) {
    match ty {
        GgmlType::F32 => (0, 4, 16, 1, 0),
        GgmlType::BF16 => (30, 8, 16, 1, 0),
        GgmlType::Q8_0 => (8, 64, 68, 4, 4),
        GgmlType::Q4K => (12, 256, 144, 9, 0),
        GgmlType::Q5K => (13, 256, 176, 11, 0),
        GgmlType::Q6K => (14, 256, 210, 13, 2),
        _ => panic!("vdense: tipo {ty:?} sem kernel"),
    }
}
fn ring_p(ty: GgmlType) -> usize { match ty { GgmlType::Q8_0 => 2, GgmlType::F32 | GgmlType::BF16 => 3, GgmlType::Q4K => 2, _ => 1 } }
fn direct(ty: GgmlType) -> bool { matches!(ty, GgmlType::F32 | GgmlType::BF16) }

/// smem de um bloco deste segmento com `nt` colunas: x (int8 com folga + escalas) e o anel de tiles.
pub fn seg_smem(ty: GgmlType, k: usize, nt: usize) -> usize {
    let (_, uel, _, nch, tl) = desc(ty);
    let u = k / uel;
    let nsb = (uel / 32).max(1);
    let colb = if direct(ty) { 0 } else { (u * (uel + 16) + 4 * u * (2 * nsb + 1)).div_ceil(16) * 16 };
    nt * colb + VW * ring_p(ty) * 32 * (nch * 16 + tl)
}

pub fn tiles_of(ty: GgmlType, rows: usize, k: usize) -> usize { let (_, uel, ..) = desc(ty); (rows * (k / uel)).div_ceil(32) }

/// Um lancamento planejado: tabela de segmentos e de blocos na GPU, ja dividida em passadas de colunas se a smem pedir.
pub struct Plan { passes: Vec<Pass>, pub nblk: usize, pub smem: usize, /// fatias de K por segmento (y recebe `ks` planos de somas parciais, plano j em `y + j*8*ys` floats)
    pub ks: Vec<usize> }
struct Pass { f: Function, segs: DevBuf, bt: DevBuf, nblk: usize, smem: usize, m: i32, col0: usize }

pub struct Vdense { m: Module }

impl Vdense {
    pub fn new() -> king_cuda::Result<Self> { Ok(Self { m: Module::load(cubin::VDENSE)? }) }

    /// Quantiza x f32 [m][k] (passo `xs`) em int8 [m][k] (passo `qs`) + float2 [m][k/32].
    pub fn quant(&self, s: &Stream, x: u64, xs: usize, xq: u64, qs: usize, xds: u64, k: usize, m: usize) -> king_cuda::Result<()> {
        let nw = m * k / 32;
        let cfg = Launch { grid: (nw.div_ceil(8) as u32, 1, 1), block: (256, 1, 1), smem: 0 };
        let (mut x, mut xs, mut xq, mut qs, mut xds, mut k, mut m) = (x, xs as i64, xq, qs as i64, xds, k as i32, m as i32);
        // SAFETY: assinatura de vd_quant em vdense.cu.
        unsafe { s.launch(self.m.function("vd_quant")?, cfg, &mut [arg!(x), arg!(xs), arg!(xq), arg!(qs), arg!(xds), arg!(k), arg!(m)]) }
    }

    /// Planeja `segs` (mesmas colunas de x) para `m` colunas com `nblk` blocos (por passada). Os blocos se repartem entre
    /// os segmentos na razao dos tiles; cada bloco recebe jobs inteiros (uma linha, ou os tiles de varias linhas curtas).
    pub fn plan(&self, segs: &[Seg], m: usize, nblk: usize) -> king_cuda::Result<Plan> {
        assert!((1..=8).contains(&m));
        // largura de passada: a maior que cabe na smem
        let mut nt = if m > 4 { 8 } else if m > 2 { 4 } else { m };
        let ksn = |s: &Seg, nt: usize| pick_ks(s.ty, s.k, nt);
        while nt > 1 && segs.iter().any(|s| seg_smem(s.ty, s.k / ksn(s, nt), nt) > SMEM_MAX) { nt /= 2; }
        let mut passes = Vec::new();
        let mut col0 = 0;
        let mut smem_max = 0;
        while col0 < m {
            let mp = (m - col0).min(nt);
            let ntk = if mp > 4 { 8 } else if mp > 2 { 4 } else { mp };
            let kss: Vec<usize> = segs.iter().map(|s| ksn(s, ntk)).collect();
            let smem = segs.iter().zip(&kss).map(|(s, &ks)| seg_smem(s.ty, s.k / ks, ntk)).max().unwrap();
            assert!(smem <= SMEM_MAX, "vdense: smem {smem}");
            let nblk = if nblk == 0 { 82 * (100 * 1024 / (smem + 1024)).clamp(1, 4) } else { nblk };
            let f = self.m.function(&format!("vd_run_n{ntk}"))?;
            if smem > 48 * 1024 { f.set_max_dynamic_smem(smem as u32)?; }
            // segmentos desta passada (x, y deslocados para a primeira coluna)
            let mut vs = Vec::new();
            for (s, &ks) in segs.iter().zip(&kss) {
                let (id, uel, ..) = desc(s.ty);
                let u = s.k / uel;
                assert!(s.k % uel == 0 && (u >= 32 && u % 32 == 0 || u < 32 && 32 % u == 0), "vdense: k {} tipo {:?}", s.k, s.ty);
                let xb = if direct(s.ty) { 4 } else { 1 };
                vs.push(VSeg { w: s.w, x: s.x + (col0 * s.xs * xb) as u64, xds: if s.xds == 0 { 0 } else { s.xds + (col0 * s.xs / 32 * 8) as u64 },
                               y: s.y + (col0 * s.ys * 4) as u64, ty: id, rows: s.rows as i32, u: u as i32, ys: s.ys as i32, xs: s.xs as i32, ks: ks as i32, pad: [dbg_flag(), 0] });
            }
            // blocos por segmento, na razao dos tiles (>= 1, <= jobs)
            let jobs_of = |s: &Seg| { let (_, uel, ..) = desc(s.ty); let u = s.k / uel; s.rows.div_ceil(if u >= 32 { 1 } else { 32 / u }) };
            // segmentos virtuais (segmento, fatia de K)
            let vi: Vec<(usize, usize)> = segs.iter().enumerate().flat_map(|(i, _)| (0..kss[i]).map(move |j| (i, j))).collect();
            let tiles: Vec<usize> = vi.iter().map(|&(i, _)| tiles_of(segs[i].ty, segs[i].rows, segs[i].k) / kss[i]).collect();
            let jobs: Vec<usize> = vi.iter().map(|&(i, _)| jobs_of(&segs[i])).collect();
            let total: usize = tiles.iter().sum();
            let mut nb: Vec<usize> = tiles.iter().zip(&jobs).map(|(&t, &j)| ((t * nblk + total / 2) / total).clamp(1, j)).collect();
            let dens = |nb: &Vec<usize>, i: usize| nb[i] as f64 / tiles[i] as f64;
            while nb.iter().sum::<usize>() > nblk.max(vi.len()) {
                let i = (0..nb.len()).filter(|&i| nb[i] > 1).max_by(|&a, &b| dens(&nb, a).partial_cmp(&dens(&nb, b)).unwrap()).unwrap();
                nb[i] -= 1;
            }
            while nb.iter().sum::<usize>() < nblk {
                let i = (0..nb.len()).filter(|&i| nb[i] < jobs[i]).min_by(|&a, &b| dens(&nb, a).partial_cmp(&dens(&nb, b)).unwrap());
                match i { Some(i) => nb[i] += 1, None => break }
            }
            let mut bt: Vec<[i32; 4]> = Vec::new();
            for (v, &(i, j)) in vi.iter().enumerate() {
                for b in 0..nb[v] {
                    let (a, e) = (jobs[v] * b / nb[v], jobs[v] * (b + 1) / nb[v]);
                    bt.push([i as i32, a as i32, (e - a) as i32, j as i32]);
                }
            }
            let nb_tot = bt.len();
            let st = Stream::new()?;
            let dsegs = crate::upload(&st, &vs)?;
            let dbt = crate::upload(&st, &bt)?;
            st.sync()?;
            smem_max = smem_max.max(smem);
            passes.push(Pass { f, segs: dsegs, bt: dbt, nblk: nb_tot, smem, m: mp as i32, col0 });
            col0 += mp;
        }
        let nb = passes[0].nblk;
        let ks = segs.iter().map(|s| ksn(s, if m > 4 { 8 } else if m > 2 { 4 } else { m })).collect();
        Ok(Plan { passes, nblk: nb, smem: smem_max, ks })
    }

    pub fn run(&self, s: &Stream, p: &Plan) -> king_cuda::Result<()> {
        for ps in &p.passes {
            let cfg = Launch { grid: (ps.nblk as u32, 1, 1), block: (32 * VW as u32, 1, 1), smem: ps.smem as u32 };
            let (mut sg, mut bt, mut m) = (ps.segs.ptr, ps.bt.ptr, ps.m);
            // SAFETY: assinatura de vd_run_n*: (const VSeg*, const int4*, int m).
            unsafe { s.launch(ps.f, cfg, &mut [arg!(sg), arg!(bt), arg!(m)])? }
        }
        Ok(())
    }
    /// lancamento vazio de grade cheia (calibracao do custo fixo)
    pub fn nop(&self, s: &Stream, y: u64, nblk: usize) -> king_cuda::Result<()> {
        let mut y = y;
        let cfg = Launch { grid: (nblk as u32, 1, 1), block: (256, 1, 1), smem: 0 };
        // SAFETY: assinatura de vd_nop.
        unsafe { s.launch(self.m.function("vd_nop")?, cfg, &mut [arg!(y)]) }
    }
    pub fn launches(p: &Plan) -> usize { p.passes.len() }
    pub fn col0(p: &Plan) -> usize { p.passes[0].col0 }
}

/// bytes de smem do x de `nt` colunas de um bloco que le `k` elementos da linha
fn x_smem(ty: GgmlType, k: usize, nt: usize) -> usize { seg_smem(ty, k, nt) - seg_smem(ty, k, 0) }
/// fatias de K: a menor potencia de 2 que deixa o x do bloco em <= XCAP (cada fatia com >= 32 unidades)
fn pick_ks(ty: GgmlType, k: usize, nt: usize) -> usize {
    let (_, uel, ..) = desc(ty);
    let mut ks = 1;
    while !direct(ty) && x_smem(ty, k / ks, nt) > XCAP && (k / uel / ks) % 64 == 0 { ks *= 2; }
    ks
}
const XCAP: usize = 24 * 1024;
