//! V0b (docs/fase-v/v0b-densos.md): GEMV denso de m = 1..8 colunas com fusao horizontal (kernels em `kernels/vdense.cu`),
//! sobre os pesos repacked do King (`gemv_fast::repack`; nenhuma segunda copia). Prototipo de medida: nada aqui entra no forward.
use king_cuda::{DevBuf, Function, Launch, Module, Stream, arg, cubin};
use king_quant::GgmlType;

/// Warps por bloco (espelha VW em vdense.cu).
pub const VW: usize = 8;
const SMEM_MAX: usize = 99 * 1024;

/// Argumentos do HC_MIX fundido (espelha `VHc` em vdense.cu). `rin`/`rout`: R f32 [m][4][2048]; combine com `y` (`ny` planos `[8][ys]`,
/// 0 = sem combine), `y2` [m][2048] vezes sigmoide(`sg` [m]) (0 = sem) e `inj_prev` [m][4]; `g`: norma F32 [8192]; `dw`/`uw`: down_inject Q8_0
/// e up Q6_K em repack. Scratch: `xn` f32 [m][8192], `xq` i8 [m][8192], `xds` float2 [m][256], `li` f32 [m][260]. Saidas: `a` f32 [m][2048],
/// `aq` i8 [m][2048] e `ads` float2 [m][64] (o layout de `quant`), `inj` f32 [m][4].
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Hc { pub rin: u64, pub rout: u64, pub y: u64, pub y2: u64, pub sg: u64, pub inj_prev: u64, pub g: u64, pub xn: u64, pub xq: u64, pub xds: u64, pub li: u64,
    pub dw: u64, pub uw: u64, pub a: u64, pub aq: u64, pub ads: u64, pub inj: u64, pub ny: i32, pub ys: i32,
    /// != 0: `uw` tem as linhas na ordem do `FHc` do decode (`fast.rs::fhc_up`: a linha `e * 4 + s` guarda a original `s * 2048 + e`),
    /// entao o HC fundido le o hc_up que ja esta na VRAM. 0: ordem plana do GGUF. A saida e a mesma bit a bit.
    pub up_perm: u64 }
/// Grade do HC fundido: 2 blocos por SM da 3090, todos co-residentes (barreira de grade); smem por bloco.
pub const HC_BLOCKS: u32 = 164;
const HC_SMEM: u32 = 4 * 6720 + 8 * 2176 + 32;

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
    let colb = if direct(ty) { k * 4 + 16 } else { (u * (uel + 16) + 4 * u * (2 * nsb + 1)).div_ceil(16) * 16 };
    nt * colb + VW * ring_p(ty) * 32 * (nch * 16 + tl)
}

/// Este segmento roda em IMMA (m >= VB_MMA_MIN, Q8_0 ou Q5_K, unidades por fatia pares)?
fn mma_ok(ty: GgmlType, k: usize, ks: usize, m: usize) -> bool {
    let min: usize = std::env::var("VB_MMA_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let (_, uel, ..) = desc(ty);
    m >= min && matches!(ty, GgmlType::Q8_0 | GgmlType::Q5K) && (k / uel / ks) % 2 == 0
}
/// smem do caminho IMMA: 8 colunas de x (colb impar em 16 B) + anel de fatias (P por warp).
pub fn seg_smem_mma(ty: GgmlType, k: usize) -> usize {
    let (_, uel, _, nch, tl) = desc(ty);
    let u = k / uel;
    let nsb = uel / 32;
    let mut colb = (u * (uel + 16) + 4 * u * (2 * nsb + 1)).div_ceil(16) * 16;
    if (colb >> 4) & 1 == 0 { colb += 16; }
    8 * colb + VW * if ty == GgmlType::Q8_0 { 2 } else { 1 } * 32 * (nch * 16 + tl)
}

pub fn tiles_of(ty: GgmlType, rows: usize, k: usize) -> usize { let (_, uel, ..) = desc(ty); (rows * (k / uel)).div_ceil(32) }

/// Um lancamento planejado: tabela de segmentos e de blocos na GPU, ja dividida em passadas de colunas se a smem pedir.
pub struct Plan { passes: Vec<Pass>, pub nblk: usize, pub smem: usize, /// fatias de K por segmento (y recebe `ks` planos de somas parciais, plano j em `y + j*8*ys` floats)
    pub ks: Vec<usize> }
struct Pass { f: Function, segs: DevBuf, bt: DevBuf, nblk: usize, smem: usize, m: i32, col0: usize, rs: usize, xmax: usize, ntk: usize, vs_h: Vec<VSeg>, bt_h: Vec<[i32; 4]> }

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
        let seg_ks = |s: &Seg, nt: usize| -> (usize, bool) {
            let k8 = pick_ks(s.ty, s.k, 8);
            if mma_ok(s.ty, s.k, k8, m) { (k8, true) } else { (pick_ks(s.ty, s.k, nt), false) }
        };
        let ssm = |s: &Seg, nt: usize| { let (ks, mm) = seg_ks(s, nt); if mm { seg_smem_mma(s.ty, s.k / ks) } else { seg_smem(s.ty, s.k / ks, nt) } };
        while nt > 1 && segs.iter().any(|s| !seg_ks(s, nt).1 && ssm(s, nt) > SMEM_MAX) { nt /= 2; }
        let mut passes = Vec::new();
        let mut col0 = 0;
        let mut smem_max = 0;
        while col0 < m {
            let mp = (m - col0).min(nt);
            let ntk = if mp > 4 { 8 } else if mp > 2 { 4 } else { mp };
            let kk: Vec<(usize, bool)> = segs.iter().map(|s| seg_ks(s, ntk)).collect();
            let kss: Vec<usize> = kk.iter().map(|x| x.0).collect();
            let parts: Vec<(usize, usize)> = segs.iter().zip(&kk).map(|(s, &(_, mm))| { let (_, _, _, nch, tl) = desc(s.ty);
                let p = if mm { if s.ty == GgmlType::Q8_0 { 2 } else { 1 } } else { ring_p(s.ty) }; let rpw = p * 32 * (nch * 16 + tl); (rpw, ssm(s, ntk) - VW * rpw) }).collect();
            let rs = parts.iter().map(|x| x.0).max().unwrap(); let xmax = parts.iter().map(|x| x.1).max().unwrap();
            let smem = VW * rs + xmax;
            assert!(smem <= SMEM_MAX, "vdense: smem {smem}");
            let nblk = if nblk == 0 { 82 * (100 * 1024 / (smem + 1024)).clamp(1, 4) } else { nblk };
            let f = self.m.function(&format!("vd_run_n{ntk}"))?;
            if smem > 48 * 1024 { f.set_max_dynamic_smem(SMEM_MAX as u32)?; }   // sempre o maximo: o atributo e da funcao, nao do plano
            // segmentos desta passada (x, y deslocados para a primeira coluna)
            let mut vs = Vec::new();
            for ((s, &ks), &(_, mm)) in segs.iter().zip(&kss).zip(&kk) {
                let (id, uel, ..) = desc(s.ty);
                let u = s.k / uel;
                assert!(s.k % uel == 0 && (u >= 32 && u % 32 == 0 || u < 32 && 32 % u == 0), "vdense: k {} tipo {:?}", s.k, s.ty);
                let xb = if direct(s.ty) { 4 } else { 1 };
                vs.push(VSeg { w: s.w, x: s.x + (col0 * s.xs * xb) as u64, xds: if s.xds == 0 { 0 } else { s.xds + (col0 * s.xs / 32 * 8) as u64 },
                               y: s.y + (col0 * s.ys * 4) as u64, ty: id, rows: s.rows as i32, u: u as i32, ys: s.ys as i32, xs: s.xs as i32, ks: ks as i32, pad: [dbg_flag() | if mm { 16 } else { 0 }, 0] });
            }
            // blocos por segmento, na razao dos tiles (>= 1, <= jobs)
            let jobs_of = |s: &Seg, mm: bool| { if mm { return s.rows.div_ceil(16); } let (_, uel, ..) = desc(s.ty); let u = s.k / uel; s.rows.div_ceil(if u >= 32 { 1 } else { 32 / u }) };
            // segmentos virtuais (segmento, fatia de K)
            let vi: Vec<(usize, usize)> = segs.iter().enumerate().flat_map(|(i, _)| (0..kss[i]).map(move |j| (i, j))).collect();
            let tiles: Vec<usize> = vi.iter().map(|&(i, _)| tiles_of(segs[i].ty, segs[i].rows, segs[i].k) / kss[i]).collect();
            let jobs: Vec<usize> = vi.iter().map(|&(i, _)| jobs_of(&segs[i], kk[i].1)).collect();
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
            passes.push(Pass { f, segs: dsegs, bt: dbt, nblk: nb_tot, smem, m: mp as i32, col0, rs, xmax, ntk, vs_h: vs, bt_h: bt });
            col0 += mp;
        }
        let nb = passes[0].nblk;
        let ks = segs.iter().map(|s| seg_ks(s, if m > 4 { 8 } else if m > 2 { 4 } else { m }).0).collect();
        Ok(Plan { passes, nblk: nb, smem: smem_max, ks })
    }

    pub fn run(&self, s: &Stream, p: &Plan) -> king_cuda::Result<()> {
        for ps in &p.passes {
            let cfg = Launch { grid: (ps.nblk as u32, 1, 1), block: (32 * VW as u32, 1, 1), smem: ps.smem as u32 };
            let (mut sg, mut bt, mut m, mut rs) = (ps.segs.ptr, ps.bt.ptr, ps.m, ps.rs as i32);
            // SAFETY: assinatura de vd_run_n*: (const VSeg*, const int4*, int m).
            unsafe { s.launch(ps.f, cfg, &mut [arg!(sg), arg!(bt), arg!(m), arg!(rs)])? }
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

    /// HC_MIX inteiro num lancamento (`vd_hc_n*`): combine da subcamada anterior + norma + quantizacao, down_inject Q8_0 [260][8192],
    /// silu, up Q6_K [8192][256], mistura e quantizacao de `a`. `bar`: 3 u32 zerados uma vez (o kernel rearma). 2 <= m <= 8.
    pub fn hc(&self, s: &Stream, m: usize, h: &Hc, bar: u64) -> king_cuda::Result<()> {
        assert!((2..=8).contains(&m));
        let f = self.m.function(&format!("vd_hc_n{}", if m > 4 { 8 } else if m > 2 { 4 } else { 2 }))?;
        let (mut h, mut m, mut bar) = (*h, m as i32, bar);
        // SAFETY: vd_hc_n*(VHc, int, unsigned*); `Hc` espelha `VHc`.
        unsafe { s.launch(f, Launch { grid: (HC_BLOCKS, 1, 1), block: (256, 1, 1), smem: HC_SMEM }, &mut [arg!(h), arg!(m), arg!(bar)]) }
    }

    // ---- colas do HC (V2opt): `r` f32 [m][4][2048]; `y` f32 em `ny` planos `[8][ys]` (0 = sem combine); saidas no layout de `quant`/`Seg` ----
    /// HC_COMBINE da subcamada anterior (`y` e, se nao 0, `sg`-sigmoide vezes `y2`, com `inj` [m][4]) e a norma por fluxo: `rout`, `xn` [m][8192].
    #[allow(clippy::too_many_arguments)]
    pub fn glue_norm(&self, s: &Stream, m: usize, rin: u64, rout: u64, y: u64, ny: usize, ys: usize, y2: u64, sg: u64, inj: u64, g: u64, xn: u64) -> king_cuda::Result<()> {
        let (mut rin, mut rout, mut y, mut ny, mut ys, mut y2, mut sg, mut inj, mut g, mut xn) = (rin, rout, y, ny as i32, ys as i32, y2, sg, inj, g, xn);
        // SAFETY: assinatura de vg_norm em vdense.cu.
        unsafe { s.launch(self.m.function("vg_norm")?, Launch { grid: (4 * m as u32, 1, 1), block: (256, 1, 1), smem: 0 },
            &mut [arg!(rin), arg!(rout), arg!(y), arg!(ny), arg!(ys), arg!(y2), arg!(sg), arg!(inj), arg!(g), arg!(xn)]) }
    }
    /// `lo` [m][256] = silu(li / 4), `inj` [m][4] = li[256..] / 4 (0: sem inject); `li` = `np` planos `[8][ys]` do down_inject.
    pub fn glue_silu(&self, s: &Stream, m: usize, li: u64, np: usize, ys: usize, lo: u64, inj: u64) -> king_cuda::Result<()> {
        let (mut li, mut np, mut ys, mut lo, mut inj) = (li, np as i32, ys as i32, lo, inj);
        // SAFETY: assinatura de vg_silu.
        unsafe { s.launch(self.m.function("vg_silu")?, Launch { grid: (m as u32, 1, 1), block: (288, 1, 1), smem: 0 }, &mut [arg!(li), arg!(np), arg!(ys), arg!(lo), arg!(inj)]) }
    }
    /// `a` [m][2048] = 1/4 soma dos fluxos de xn * sigmoide(gate) (`gate` [m][8192], um plano).
    pub fn glue_mix(&self, s: &Stream, m: usize, xn: u64, gate: u64, a: u64) -> king_cuda::Result<()> {
        let (mut xn, mut gate, mut a) = (xn, gate, a);
        // SAFETY: assinatura de vg_mix.
        unsafe { s.launch(self.m.function("vg_mix")?, Launch { grid: (8 * m as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(xn), arg!(gate), arg!(a)]) }
    }
    pub fn col0(p: &Plan) -> usize { p.passes[0].col0 }
}

/// bytes de smem do x de `nt` colunas de um bloco que le `k` elementos da linha
fn x_smem(ty: GgmlType, k: usize, nt: usize) -> usize { seg_smem(ty, k, nt) - seg_smem(ty, k, 0) }
/// fatias de K: a menor potencia de 2 que deixa o x do bloco em <= XCAP (cada fatia com >= 32 unidades)
fn pick_ks(ty: GgmlType, k: usize, nt: usize) -> usize {
    let (_, uel, ..) = desc(ty);
    if direct(ty) { return if (k / uel) % 128 == 0 { 4 } else { 1 }; }   // F32/BF16 leem x do global: fatias so para dar mais jobs aos warps
    let mut ks = 1;
    while !direct(ty) && x_smem(ty, k / ks, nt) > XCAP && (k / uel / ks) % 64 == 0 { ks *= 2; }
    ks
}
const XCAP: usize = 24 * 1024;


/// Camada inteira (varios grupos em sequencia) num lancamento so: uma grade de 1 bloco por SM, barreira de grade entre os grupos,
/// e os primeiros tiles de peso de cada grupo ja pedidos antes da barreira anterior.
pub struct LayerPlan { f: Function, segs: DevBuf, bt: DevBuf, gd: DevBuf, bar: DevBuf, ng: usize, nblk: usize, smem: usize, m: i32, rs: usize }

impl Vdense {
    /// `plans`: um `plan(.., m, nblk = NSM)` por grupo (cada um em uma passada so, mesma largura de coluna).
    pub fn layer(&self, plans: &[&Plan]) -> king_cuda::Result<LayerPlan> {
        let p0 = &plans[0].passes[0];
        let (ntk, m) = (p0.ntk, p0.m);
        let nblk = plans.iter().map(|p| p.passes[0].bt_h.len()).max().unwrap();
        let mut vs: Vec<VSeg> = vec![]; let mut bt: Vec<[i32; 4]> = vec![]; let mut gd: Vec<[i32; 2]> = vec![];
        let (mut rs, mut xmax) = (0, 0);
        for p in plans {
            assert!(p.passes.len() == 1 && p.passes[0].ntk == ntk && p.passes[0].m == m, "vdense: grupos da camada precisam de 1 passada e do mesmo m");
            let ps = &p.passes[0];
            gd.push([vs.len() as i32, bt.len() as i32]);
            vs.extend_from_slice(&ps.vs_h);
            bt.extend_from_slice(&ps.bt_h);
            for _ in ps.bt_h.len()..nblk { bt.push([0, 0, 0, 0]); }   // blocos sem trabalho (njobs = 0) para a grade ter nblk entradas por grupo
            rs = rs.max(ps.rs); xmax = xmax.max(ps.xmax);
        }
        let smem = VW * rs + xmax;
        assert!(smem <= SMEM_MAX, "vdense: smem da camada {smem}");
        let f = self.m.function(&format!("vd_layer_n{ntk}"))?;
        f.set_max_dynamic_smem(SMEM_MAX as u32)?;
        let st = Stream::new()?;
        let (dsegs, dbt, dgd) = (crate::upload(&st, &vs)?, crate::upload(&st, &bt)?, crate::upload(&st, &gd)?);
        let bar = DevBuf::new(64)?;
        st.memset(&bar, 0)?;
        st.sync()?;
        Ok(LayerPlan { f, segs: dsegs, bt: dbt, gd: dgd, bar, ng: plans.len(), nblk, smem, m, rs })
    }
    pub fn run_layer(&self, s: &Stream, l: &LayerPlan) -> king_cuda::Result<()> {
        let cfg = Launch { grid: (l.nblk as u32, 1, 1), block: (32 * VW as u32, 1, 1), smem: l.smem as u32 };
        let (mut sg, mut bt, mut gd, mut ng, mut m, mut rs, mut bar) = (l.segs.ptr, l.bt.ptr, l.gd.ptr, l.ng as i32, l.m, l.rs as i32, l.bar.ptr);
        // SAFETY: assinatura de vd_layer_n*: (segs, bt, gd, ng, m, rs, bar).
        unsafe { s.launch(l.f, cfg, &mut [arg!(sg), arg!(bt), arg!(gd), arg!(ng), arg!(m), arg!(rs), arg!(bar)]) }
    }
}
