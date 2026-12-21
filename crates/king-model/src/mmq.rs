//! MMQ do prefill: matmul quantizado com tensor cores int8 (`kernels/mmq.cu`, portado do llama.cpp, MIT).
//!
//! A ativacao [ncols][K] em f32 vira `block_q8_1_mmq` (int8 por sub-bloco de 32, como o llama.cpp) e o kernel multiplica
//! tiles de 128 linhas do peso, lido direto do layout repacked do decode (`gemv_fast::repack`), por J colunas.
//! Sem copia extra dos pesos. Saida: `dst[col*ldd + linha]`.
use king_cuda::{Function, Launch, Module, Stream, arg, cubin};
use king_quant::GgmlType;
use std::collections::HashMap;

/// Bytes de um `block_q8_1_mmq` (128 valores int8 + 4 escalas).
pub const YB: usize = 144;
const MMQ_I: usize = 128;

fn kname(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q4K => "q4_k",
        GgmlType::Q5K => "q5_k",
        GgmlType::Q6K => "q6_k",
        GgmlType::IQ4XS => "iq4_xs",
        GgmlType::IQ3S => "iq3_s",
        _ => return None,
    })
}
pub fn supported(ty: GgmlType) -> bool { kname(ty).is_some() }
/// Q4_K/Q5_K usam o layout DS4 (escala e soma por sub-bloco); os demais, D4.
pub fn ds4(ty: GgmlType) -> bool { matches!(ty, GgmlType::Q4K | GgmlType::Q5K) }
/// Larguras J instanciadas no mmq.cu (por tipo).
pub fn widths(ty: GgmlType) -> &'static [usize] {
    if matches!(ty, GgmlType::Q4K | GgmlType::IQ4XS) { &[16, 32, 64, 128] } else { &[32, 64, 128] }
}
/// (elementos por bloco ggml, elementos por unidade do repack)
fn qk(ty: GgmlType) -> (usize, usize) { if ty == GgmlType::Q8_0 { (32, 64) } else { (256, 256) } }
/// Q4_K, Q5_K e IQ3_S (`STG` do mmq.cu): mais a segunda metade do y e o estagio da unidade seguinte do peso (bytes da unidade).
fn staged(ty: GgmlType) -> Option<usize> {
    match ty { GgmlType::Q4K => Some(144), GgmlType::Q5K => Some(176), GgmlType::IQ3S => Some(112), _ => None }
}
fn smem(ty: GgmlType, j: usize) -> usize {
    let y = (j * 36).div_ceil(256) * 256;
    (j + y + MMQ_I * 76) * 4 + staged(ty).map_or(0, |u| y * 4 + MMQ_I * u)
}
/// `_h` (hc_up fundido): o gate do tile passa pela memoria compartilhada, `HC_CS` (140) floats por coluna.
fn smem_h(ty: GgmlType, j: usize) -> usize { smem(ty, j).max(j * 140 * 4) }

/// Bytes do y quantizado de `ycols` colunas de `k` valores, com a folga lida pelo ultimo tile de colunas.
pub fn y_bytes(k: usize, ycols: usize) -> usize { (k / 128 * ycols + 128) * YB }

/// Teto de tiles do `group`: sum ceil(n_e / gw) <= npair / gw + 256.
pub fn max_tiles(npair: usize, gw: usize) -> usize { npair / gw + 256 }

/// Menor J instanciado que cobre `ncols` (ou o maior).
pub fn pick_j(ty: GgmlType, ncols: usize) -> usize {
    let w = widths(ty);
    *w.iter().find(|&&j| j >= ncols).unwrap_or(w.last().unwrap())
}

/// Fatias de K: minimiza ondas por unidade de trabalho com 1 bloco por SM (`tiles` blocos sem split, `nit` iteracoes de 256,
/// `nsm` SMs do dispositivo: a ocupacao das instancias grandes e 1 bloco por SM).
pub fn pick_split(tiles: usize, nit: usize, cap: usize, nsm: usize) -> usize {
    let cost = |s: usize| (tiles * s).div_ceil(nsm.max(1)) as f64 / s as f64 + if s > 1 { 0.05 } else { 0.0 };
    (1..=nit.min(16).min(cap.max(1))).min_by(|&a, &b| cost(a).partial_cmp(&cost(b)).unwrap()).unwrap_or(1)
}

/// Colunas do `mm_few` (3 grupos de 8).
pub const FEW_MAX_COLS: usize = 24;
const FEW_NCOLS: usize = 8;
const FEW_Y_INT4: usize = 4 * 32 + 16;

fn few_tys() -> [GgmlType; 5] { [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ3S, GgmlType::IQ4XS] }
pub fn few_supported(ty: GgmlType) -> bool { few_tys().contains(&ty) }
/// (grupos de colunas, tiles de 16 linhas por bloco) do `mm_few`: 32 linhas (2 blocos por SM) com 2 grupos de colunas quando ha
/// linhas para encher a placa, menos no Q6_K (duas pecas nao cabem na SM).
fn few_cfg(ty: GgmlType, rows: usize, ncols: usize, nsm: usize) -> (usize, usize) {
    let ncg = ncols.div_ceil(FEW_NCOLS);
    (ncg, if ncg == 2 && ty != GgmlType::Q6K && rows >= nsm * 2 * 16 { 2 } else { 1 })
}
/// Unidades de 256 por estagio do anel (a linha de K tem de ser multipla): 1 no Q6_K, com 3 grupos e no tile de 32 linhas.
fn few_nu(ty: GgmlType, ncg: usize, nmt: usize) -> usize { if ty == GgmlType::Q6K || ncg > 2 || nmt > 1 { 1 } else { 2 } }
/// Pedacos de 16 B de uma unidade na smem (os do layout + 1 para a cauda), e o stride da linha do anel (impar, em pedacos).
fn few_ns(ty: GgmlType) -> usize { match ty { GgmlType::Q4K => 9, GgmlType::Q5K => 11, GgmlType::Q6K => 14, GgmlType::IQ3S => 7, _ => 9 } }
fn few_smem(ty: GgmlType, ncg: usize, nmt: usize) -> usize {
    let nchs = few_nu(ty, ncg, nmt) * few_ns(ty);
    4 * if ty == GgmlType::Q6K { 3 } else { 2 } * nmt * 16 * 16 * (nchs | 1)
}
/// Bytes do y de `mm_few` (`quant_few`): `ncols` colunas arredondadas a 8, 288 B por coluna e unidade de 256 valores.
pub fn few_y_bytes(k: usize, ncols: usize) -> usize { k / 256 * ncols.div_ceil(FEW_NCOLS) * FEW_Y_INT4 * 16 }
/// Regra para o chamador: `mm_few` em vez do `mm` (1..=24 colunas; K com pelo menos 8 unidades de 256, multiplo do estagio do
/// anel). Medido na 3090 nas formas do Muse (`mmq_few_bench`): vence o `mm` em todo o intervalo, 1,4x a 3x; 1 coluna e do GEMV.
pub fn use_few(ty: GgmlType, rows: usize, cols: usize, ncols: usize, nsm: usize) -> bool {
    if !few_supported(ty) || !(1..=FEW_MAX_COLS).contains(&ncols) { return false; }
    let (ncg, nmt) = few_cfg(ty, rows, ncols, nsm);
    cols % 256 == 0 && cols >= 8 * 256 && (cols / 256) % few_nu(ty, ncg, nmt) == 0
}

pub struct Mmq { _m: Module, f: HashMap<String, Function>, few: HashMap<String, Function>, few_quant: [Function; 2], quant: [Function; 2], reduce: Function, group: Function, gather: Function, nsm: usize,
    /// pesos em `repack_l16` (Muse e o drafter): os loaders do mmq e o `mm_few` leem as unidades nessa ordem
    pub lay16: bool }

impl Mmq {
    /// `nsm`: SMs do dispositivo (`Device::attr(ATTR_SM_COUNT)`), para o split-K.
    pub fn new(nsm: usize) -> king_cuda::Result<Self> {
        let m = Module::load(cubin::MMQ)?;
        let mut f = HashMap::new();
        for ty in [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ4XS, GgmlType::IQ3S] {
            for &j in widths(ty) {
                // Q4_K e IQ4_XS (experts) tem tambem a variante MoE `_m`
                let vs: &[&str] = match ty { GgmlType::Q4K | GgmlType::IQ4XS => &["j", "m"], GgmlType::Q6K => &["j", "h"], _ => &["j"] };
                for v in vs {
                    let n = format!("mmq_{}_{v}{j}", kname(ty).unwrap());
                    let func = m.function(&n)?;
                    func.set_max_dynamic_smem(if *v == "h" { smem_h(ty, j) } else { smem(ty, j) } as u32)?;
                    f.insert(n, func);
                }
            }
        }
        let mut few = HashMap::new();
        for ty in few_tys() {
            for (ncg, nmt) in [(1, 1), (2, 1), (3, 1), (2, 2)] {
                if ty == GgmlType::Q6K && nmt == 2 { continue; }
                let n = format!("few_{}_c{ncg}t{nmt}", kname(ty).unwrap());
                let func = m.function(&n)?;
                func.set_max_dynamic_smem(few_smem(ty, ncg, nmt) as u32)?;
                few.insert(n, func);
            }
        }
        let few_quant = [m.function("few_quant_d4")?, m.function("few_quant_ds4")?];
        Ok(Self { few, few_quant, quant: [m.function("mmq_quant_d4")?, m.function("mmq_quant_ds4")?], reduce: m.function("mmq_reduce")?, group: m.function("mmq_moe_group")?, gather: m.function("mmq_gather_y")?, f, _m: m, nsm, lay16: false })
    }

    /// Quantiza `ncols` colunas de `k` valores para `y` (layout do `ty` que vai consumir). Coluna c le `x + src*ldx`, com
    /// src = c, ou `gcol[c] >> 3` em `gather = (gcol, ngp, gw)` (gcol < 0: zeros; colunas >= *ngp*gw nao sao escritas).
    /// `sw` != 0: o valor e silu(x[i]) * x[i + sw].
    pub fn quant(&self, s: &Stream, ty: GgmlType, x: u64, ldx: usize, k: usize, ncols: usize, ycols: usize, y: u64,
                 gather: Option<(u64, u64, usize)>, sw: usize) -> king_cuda::Result<()> {
        let (gc, ng, gw) = gather.unwrap_or((0, 0, 0));
        let (mut x, mut ldx, mut gc, mut gsh, mut ng, mut gw, mut sw, mut kk, mut yc, mut y) =
            (x, ldx as i32, gc, 3i32, ng, gw as i32, sw as i32, k as i32, ycols as i32, y);
        let cfg = Launch { grid: (ncols as u32, k.div_ceil(512) as u32, 1), block: (128, 1, 1), smem: 0 };
        // SAFETY: mmq_quant_*(const float*, int, const int*, int, const int*, int, int, int, int, void*).
        unsafe { s.launch(self.quant[ds4(ty) as usize], cfg, &mut [arg!(x), arg!(ldx), arg!(gc), arg!(gsh), arg!(ng), arg!(gw), arg!(sw), arg!(kk), arg!(yc), arg!(y)]) }
    }

    /// `use_few` com os SMs deste dispositivo.
    pub fn few_ok(&self, ty: GgmlType, rows: usize, cols: usize, ncols: usize) -> bool { use_few(ty, rows, cols, ncols, self.nsm) }

    /// Quantiza `ncols` (1..=24) colunas de `k` valores para o `y` do `mm_few` (`few_y_bytes`), no layout dos fragmentos da MMA;
    /// colunas ate o multiplo de 8 saem zeradas. Coluna c le `x + c*ldx`; `sw` != 0: o valor e silu(x[i]) * x[i + sw].
    pub fn quant_few(&self, s: &Stream, ty: GgmlType, x: u64, ldx: usize, k: usize, ncols: usize, y: u64, sw: usize) -> king_cuda::Result<()> {
        assert!(few_supported(ty) && (1..=FEW_MAX_COLS).contains(&ncols) && k % 256 == 0, "quant_few: {ty:?} k {k} ncols {ncols}");
        let (mut x, mut ldx, mut sw, mut nc, mut kk, mut y) = (x, ldx as i32, sw as i32, ncols as i32, k as i32, y);
        let cfg = Launch { grid: (ncols.next_multiple_of(FEW_NCOLS) as u32, k.div_ceil(512) as u32, 1), block: (128, 1, 1), smem: 0 };
        // SAFETY: few_quant_*(const float*, int ldx, int sw, int ncols, int K, int4*).
        unsafe { s.launch(self.few_quant[ds4(ty) as usize], cfg, &mut [arg!(x), arg!(ldx), arg!(sw), arg!(nc), arg!(kk), arg!(y)]) }
    }

    /// Matmul de poucas colunas (`mul_mat_q_few` do llama.cpp): `y` de `quant_few`, `ncols` <= 24, sem split-K nem tmp.
    /// `dst[col*ldd + linha]`. K = `cols` tem de passar em `use_few` (multiplo do estagio do anel).
    #[allow(clippy::too_many_arguments)]
    pub fn mm_few(&self, s: &Stream, ty: GgmlType, w: u64, rows: usize, cols: usize, y: u64, ncols: usize, dst: u64, ldd: usize) -> king_cuda::Result<()> {
        self.mm_few_batch(s, ty, w, 0, 1, rows, cols, y, ncols, dst, ldd)
    }

    /// `nmat` matmuls numa launch (como `mm_batch`): a matriz z em `w + z*mat_bytes`, o y dela (`few_y_bytes(cols, ncols)`) logo
    /// depois do da z-1, a saida em `dst + z*ncols*ldd`.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_few_batch(&self, s: &Stream, ty: GgmlType, w: u64, mat_bytes: usize, nmat: usize, rows: usize, cols: usize, y: u64, ncols: usize,
                        dst: u64, ldd: usize) -> king_cuda::Result<()> {
        let bad = |msg: String| king_cuda::Error { code: -1, msg };
        if !few_supported(ty) || !(1..=FEW_MAX_COLS).contains(&ncols) || cols % 256 != 0 { return Err(bad(format!("mm_few: {ty:?} cols {cols} ncols {ncols}"))); }
        let (ncg, nmt) = few_cfg(ty, rows, ncols, self.nsm);
        let nu = cols / 256;
        if nu % few_nu(ty, ncg, nmt) != 0 || (nmat > 1 && mat_bytes == 0) { return Err(bad(format!("mm_few: {nu} unidades por linha, estagio de {}", few_nu(ty, ncg, nmt)))); }
        let name = format!("few_{}_c{ncg}t{nmt}", kname(ty).unwrap());
        let func = *self.few.get(&name).ok_or_else(|| bad(format!("mmq: sem {name}")))?;
        let cfg = Launch { grid: (rows.div_ceil(nmt * 16) as u32, 1, nmat as u32), block: (32, 4, 1), smem: few_smem(ty, ncg, nmt) as u32 };
        let (mut w, mut mb, mut y, mut dst, mut nu, mut rr, mut nc, mut ldd, mut lay) = (w, mat_bytes as i64, y, dst, nu as i32, rows as i32, ncols as i32, ldd as i32, self.lay16 as i32);
        // SAFETY: few_<ty>_c<ncg>t<nmt>(const char* w, long long mat_bytes, const int4* y, float* dst, int nu, int rows, int ncols, int ldd, int lay).
        unsafe { s.launch(func, cfg, &mut [arg!(w), arg!(mb), arg!(y), arg!(dst), arg!(nu), arg!(rr), arg!(nc), arg!(ldd), arg!(lay)]) }
    }

    /// `y` por coluna das colunas compactas dos pares a partir do `y` por token (`quant` de `t` colunas, `k` valores): a coluna
    /// c de `dst` (np colunas) e a coluna `gcol[c] >> 3` de `src`. Igual ao `quant` com gather, sem reler o x f32 8 vezes.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_y(&self, s: &Stream, src: u64, gcol: u64, ngp: u64, gw: usize, k: usize, t: usize, np: usize, dst: u64) -> king_cuda::Result<()> {
        let (mut src, mut gc, mut ng, mut gw, mut nkb, mut t, mut np_, mut dst) = (src, gcol, ngp, gw as i32, (k / 128) as i32, t as i32, np as i32, dst);
        let cfg = Launch { grid: ((np * (k / 128) * 9).div_ceil(256) as u32, 1, 1), block: (256, 1, 1), smem: 0 };
        // SAFETY: mmq_gather_y(const int4*, const int*, const int*, int, int, int, int, int4*).
        unsafe { s.launch(self.gather, cfg, &mut [arg!(src), arg!(gc), arg!(ng), arg!(gw), arg!(nkb), arg!(t), arg!(np_), arg!(dst)]) }
    }

    /// Lancamento cru. `w` = matriz `rows x cols` repacked (ou a primeira de varias, `mat_bytes` cada, com `moe`).
    /// `moe = Some((gid, gcl, ngp, maxt))`: tiles por expert do `group` (maxt = `max_tiles`), colunas compactas do y.
    /// `split` > 1 exige `tmp` com split*ncols*rows floats (somados no `dst` pelo `mmq_reduce`).
    /// Sem `moe` e com `mat_bytes` != 0: lote de `split` matrizes (ver `mm_batch`), sem reduce.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&self, s: &Stream, ty: GgmlType, j: usize, w: u64, mat_bytes: usize, rows: usize, cols: usize, y: u64, ncols: usize, ycols: usize,
                  dst: u64, ldd: usize, moe: Option<(u64, u64, u64, usize)>, cmap: u64, tmp: u64, split: usize, perm4: usize) -> king_cuda::Result<()> {
        self.launch_raw(s, ty, j, w, mat_bytes, rows, cols, y, ncols, ycols, dst, ldd, moe, cmap, tmp, split, perm4)?;
        if split > 1 && (moe.is_some() || mat_bytes == 0) {
            let (mut tmp, mut sp, mut nc, mut rr, mut dst, mut ldd, mut p4) = (tmp, split as i32, ncols as i32, rows as i32, dst, ldd as i32, perm4 as i32);
            let cfg = Launch { grid: (rows.div_ceil(256) as u32, ncols as u32, 1), block: (256, 1, 1), smem: 0 };
            // SAFETY: mmq_reduce(const float*, int, int, int, float*, int, int).
            unsafe { s.launch(self.reduce, cfg, &mut [arg!(tmp), arg!(sp), arg!(nc), arg!(rr), arg!(dst), arg!(ldd), arg!(p4)])? };
        }
        Ok(())
    }

    /// O `launch` sem o reduce do split-K.
    #[allow(clippy::too_many_arguments)]
    fn launch_raw(&self, s: &Stream, ty: GgmlType, j: usize, w: u64, mat_bytes: usize, rows: usize, cols: usize, y: u64, ncols: usize, ycols: usize,
                  dst: u64, ldd: usize, moe: Option<(u64, u64, u64, usize)>, cmap: u64, tmp: u64, split: usize, perm4: usize) -> king_cuda::Result<()> {
        let (qkb, uel) = qk(ty);
        let name = format!("mmq_{1}_{0}{j}", if moe.is_some() { "m" } else { "j" }, kname(ty).ok_or_else(|| king_cuda::Error { code: -1, msg: format!("mmq: {ty:?}") })?);
        let func = *self.f.get(&name).ok_or_else(|| king_cuda::Error { code: -1, msg: format!("mmq: sem {name}") })?;
        assert!(cols % 256 == 0, "mmq: K {cols} nao e multiplo de 256");
        let ni = rows.div_ceil(MMQ_I) as u32;
        let (gid, gcl, ngp, _) = moe.unwrap_or((0, 0, 0, 0));
        // MoE: tiles de linha mais internos (blocos vizinhos dividem o y do tile de colunas na L2)
        let grid = match moe { Some((.., maxt)) => (ni, maxt as u32, split as u32), None => (ncols.div_ceil(j) as u32, ni, split as u32) };
        let cfg = Launch { grid, block: (32, 8, 1), smem: smem(ty, j) as u32 };
        let (mut w, mut mb, mut y, mut dst, mut ldd, mut rows_, mut ur, mut nkb, mut nc, mut yc) =
            (w, mat_bytes as i64, y, dst, ldd as i32, rows as i32, (cols / uel) as i32 * if self.lay16 { -1 } else { 1 }, (cols / qkb) as i32, ncols as i32, ycols as i32);
        let (mut gid, mut gcl, mut ngp, mut cmap, mut tmp, mut p4) = (gid, gcl, ngp, cmap, tmp, perm4 as i32);
        // SAFETY: mmq_<ty>_j<J>(w, mat_bytes, y, dst, ldd, rows, u_row, nkb, ncols, ycols, gid, gcl, ngp, cmap, tmp, perm4).
        unsafe { s.launch(func, cfg, &mut [arg!(w), arg!(mb), arg!(y), arg!(dst), arg!(ldd), arg!(rows_), arg!(ur), arg!(nkb), arg!(nc), arg!(yc),
                                           arg!(gid), arg!(gcl), arg!(ngp), arg!(cmap), arg!(tmp), arg!(p4)]) }
    }

    /// Matmul denso: `y` ja quantizado (`ncols` colunas, `quant` com ycols = ncols). Split-K quando ha poucos tiles,
    /// limitado por `tmp = (ptr, floats)`. `perm4` != 0: linha e*4+s do peso vai para s*perm4+e (hc_up fundido).
    pub fn mm(&self, s: &Stream, ty: GgmlType, w: u64, rows: usize, cols: usize, y: u64, ncols: usize, dst: u64, ldd: usize,
              perm4: usize, tmp: (u64, usize)) -> king_cuda::Result<()> {
        let j = pick_j(ty, ncols);
        let tiles = ncols.div_ceil(j) * rows.div_ceil(MMQ_I);
        let split = match std::env::var("QR_MMQ_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(v) => v.clamp(1, cols / 256),
            None => pick_split(tiles, cols / 256, tmp.1 / (ncols * rows).max(1), self.nsm),
        };
        let split = if split > 1 && split * ncols * rows > tmp.1 { 1 } else { split };
        self.launch(s, ty, j, w, 0, rows, cols, y, ncols, ncols, dst, ldd, None, 0, tmp.0, split, perm4)
    }

    /// `nmat` matmuls densos numa launch: a matriz z (`rows x cols`) em `w + z*mat_bytes`, o y dela (de `quant` com
    /// ycols = ncols) em `y + z*ncols*cols/128*144` (os y das matrizes um atras do outro), a saida em `dst + z*ncols*ldd`.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_batch(&self, s: &Stream, ty: GgmlType, w: u64, mat_bytes: usize, nmat: usize, rows: usize, cols: usize, y: u64, ncols: usize,
                    dst: u64, ldd: usize) -> king_cuda::Result<()> {
        assert!(mat_bytes > 0 && nmat > 0);
        self.launch(s, ty, pick_j(ty, ncols), w, mat_bytes, rows, cols, y, ncols, ncols, dst, ldd, None, 0, 0, nmat, 0)
    }

    /// Como o `mm`, mas sem o reduce: com split-K as `S` parciais ficam em `tmp` ([S][ncols][rows], somar no consumidor).
    /// Devolve (onde esta o resultado, S): (`dst`, 1) sem split. `max_parts` limita S.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_parts(&self, s: &Stream, ty: GgmlType, w: u64, rows: usize, cols: usize, y: u64, ncols: usize, dst: u64, ldd: usize,
                    tmp: (u64, usize), max_parts: usize) -> king_cuda::Result<(u64, usize)> {
        let j = pick_j(ty, ncols);
        let tiles = ncols.div_ceil(j) * rows.div_ceil(MMQ_I);
        let split = pick_split(tiles, cols / 256, (tmp.1 / (ncols * rows).max(1)).min(max_parts), self.nsm);
        if split <= 1 {
            self.launch(s, ty, j, w, 0, rows, cols, y, ncols, ncols, dst, ldd, None, 0, 0, 1, 0)?;
            return Ok((dst, 1));
        }
        assert!(ldd == rows, "mm_parts: parciais com linha de {rows}, saida pedia {ldd}");
        self.launch_raw(s, ty, j, w, 0, rows, cols, y, ncols, ncols, dst, ldd, None, 0, tmp.0, split, 0)?;
        Ok((tmp.0, split))
    }

    /// hc_up com o hc_pre fundido (`mmq_*_h*`, so Q6_K): o mesmo matmul do `mm` com perm4 = rows / 4, mas em vez do gate
    /// grava a[c*lda + e] = 1/4 sum_s xn[c*ldx + s*rows/4 + e] * sigmoid(gate[s][e]) (bit a bit igual ao `hc_pre_t`).
    /// `hk` = (k [ncols][4], g [rows]) != 0: `xn` e o R e o xn sai como (R * k[c][s]) * g[s][e] (`kout` do post_norm).
    pub fn hc_fused(ty: GgmlType, rows: usize) -> bool { ty == GgmlType::Q6K && rows == 4 * 2048 }
    #[allow(clippy::too_many_arguments)]
    pub fn mm_hc(&self, s: &Stream, ty: GgmlType, w: u64, rows: usize, cols: usize, y: u64, ncols: usize, xn: u64, ldx: usize, a: u64,
                 lda: usize, hk: (u64, u64)) -> king_cuda::Result<()> {
        assert!(Self::hc_fused(ty, rows) && cols % 256 == 0, "mm_hc: {ty:?} {rows}x{cols}");
        let j = pick_j(ty, ncols);
        let name = format!("mmq_{}_h{j}", kname(ty).unwrap());
        let func = *self.f.get(&name).ok_or_else(|| king_cuda::Error { code: -1, msg: format!("mmq: sem {name}") })?;
        let (qkb, uel) = qk(ty);
        let cfg = Launch { grid: (ncols.div_ceil(j) as u32, (rows / MMQ_I) as u32, 1), block: (32, 8, 1), smem: smem_h(ty, j) as u32 };
        let (mut w, mut mb, mut y, mut dst, mut ldd, mut rows_, mut ur, mut nkb, mut nc, mut yc) =
            (w, 0i64, y, 0u64, 0i32, rows as i32, (cols / uel) as i32, (cols / qkb) as i32, ncols as i32, ncols as i32);
        let (mut gid, mut gcl, mut ngp, mut cmap, mut tmp, mut p4) = (0u64, 0u64, 0u64, 0u64, 0u64, (rows / 4) as i32);
        let (mut xn, mut ldx, mut a, mut lda, mut hk, mut hg) = (xn, ldx as i32, a, lda as i32, hk.0, hk.1);
        // SAFETY: mmq_<ty>_h<J>(w, mat_bytes, y, dst, ldd, rows, u_row, nkb, ncols, ycols, gid, gcl, ngp, cmap, tmp, perm4, xn, ldx, ha, lda, hk, hg).
        unsafe { s.launch(func, cfg, &mut [arg!(w), arg!(mb), arg!(y), arg!(dst), arg!(ldd), arg!(rows_), arg!(ur), arg!(nkb), arg!(nc), arg!(yc),
                                           arg!(gid), arg!(gcl), arg!(ngp), arg!(cmap), arg!(tmp), arg!(p4), arg!(xn), arg!(ldx), arg!(a), arg!(lda), arg!(hk), arg!(hg)]) }
    }

    /// Ordena os `npair` pares (ids de expert, 256 experts) por expert em `gcol` [npair] (colunas compactas) e monta os
    /// tiles de ate `gw` colunas de um mesmo expert: gid/gcl [max_tiles], ngp [1] = tiles.
    pub fn group(&self, s: &Stream, ids: u64, npair: usize, gw: usize, gid: u64, gcl: u64, gcol: u64, ngp: u64) -> king_cuda::Result<()> {
        assert!(gw <= 128 && npair < 1 << 23, "mmq group: gw {gw} npair {npair}");
        let (mut ids, mut np, mut gw, mut gi, mut gl, mut gc, mut ng) = (ids, npair as i32, gw as i32, gid, gcl, gcol, ngp);
        // SAFETY: mmq_moe_group(const int*, int, int, int*, int*, int*, int*), 1 bloco de 1024.
        unsafe { s.launch(self.group, Launch { grid: (1, 1, 1), block: (1024, 1, 1), smem: 0 }, &mut [arg!(ids), arg!(np), arg!(gw), arg!(gi), arg!(gl), arg!(gc), arg!(ng)]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{download, upload};
    use crate::gemv_fast::{packed_len, repack, repack_l16};
    use king_cuda::{DevBuf, Device};

    struct Rng(u32);
    impl Rng {
        fn u(&mut self) -> u32 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 17; self.0 ^= self.0 << 5; self.0 }
        fn f(&mut self) -> f32 { (self.u() as f32 / u32::MAX as f32) * 2.0 - 1.0 }
        /// half positivo em [2^-8, 2^-7)
        fn h(&mut self) -> [u8; 2] { (0x1C00u16 | (self.u() & 0x3FF) as u16).to_le_bytes() }
    }

    /// Blocos aleatorios validos: bytes quaisquer, escalas half finitas.
    fn rand_mat(ty: GgmlType, rows: usize, cols: usize, r: &mut Rng) -> Vec<u8> {
        let rb = ty.row_bytes(cols);
        let mut v: Vec<u8> = (0..rows * rb).map(|_| r.u() as u8).collect();
        let (bs, hs): (usize, &[usize]) = match ty {
            GgmlType::Q8_0 => (34, &[0]),
            GgmlType::Q4K => (144, &[0, 2]),
            GgmlType::Q5K => (176, &[0, 2]),
            GgmlType::Q6K => (210, &[208]),
            GgmlType::IQ4XS => (136, &[0]),
            GgmlType::IQ3S => (110, &[0]),
            _ => unreachable!(),
        };
        for b in v.chunks_mut(bs) { for &o in hs { b[o..o + 2].copy_from_slice(&r.h()); } }
        v
    }

    fn rel(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    /// `dst[c][r]` de referencia: dot_row em f64 sobre os blocos originais.
    fn reference(ty: GgmlType, src: &[u8], rows: usize, cols: usize, x: &[Vec<f32>]) -> Vec<f32> {
        let rb = ty.row_bytes(cols);
        let mut out = vec![0f32; x.len() * rows];
        for (c, xc) in x.iter().enumerate() { for r in 0..rows { out[c * rows + r] = king_quant::dot_row(ty, &src[r * rb..][..rb], xc).unwrap(); } }
        out
    }

    #[test]
    fn mmq_matches_reference_on_random_blocks() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mq = Mmq::new(d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize).unwrap();
        let mut r = Rng(12345);
        // linhas fora de multiplo de 128 e colunas fora de multiplo de J exercitam os limites
        // 6656 (Muse): 26 unidades por linha, linhas cruzando tiles de 32 unidades
        for (ty, cols) in [(GgmlType::Q8_0, 1024), (GgmlType::Q4K, 1024), (GgmlType::Q5K, 1024), (GgmlType::Q6K, 1024), (GgmlType::IQ4XS, 1024),
                           (GgmlType::IQ3S, 1024), (GgmlType::IQ3S, 6656), (GgmlType::Q5K, 6656)] {
            let rows = 300;
            let src = rand_mat(ty, rows, cols, &mut r);
            let w = upload(&s, &repack(ty, &src, rows, cols).unwrap()).unwrap();
            for &ncols in &[5usize, 37, 130] {
                let x: Vec<Vec<f32>> = (0..ncols).map(|_| (0..cols).map(|_| r.f()).collect()).collect();
                let want = reference(ty, &src, rows, cols, &x);
                let xb = upload(&s, &x.concat()).unwrap();
                let y = DevBuf::new(y_bytes(cols, ncols)).unwrap();
                let dst = DevBuf::new(ncols * rows * 4).unwrap();
                let tmp = DevBuf::new(4 * ncols * rows * 4).unwrap();
                mq.quant(&s, ty, xb.ptr, cols, cols, ncols, ncols, y.ptr, None, 0).unwrap();
                for (j, split) in widths(ty).iter().flat_map(|&j| [(j, 1), (j, 3)]) {
                    s.memset(&dst, 0xff).unwrap();
                    mq.launch(&s, ty, j, w.ptr, 0, rows, cols, y.ptr, ncols, ncols, dst.ptr, rows, None, 0, tmp.ptr, split, 0).unwrap();
                    let got = download(&s, &dst, ncols * rows).unwrap();
                    let e = rel(&got, &want);
                    eprintln!("{ty:?} ncols {ncols} J {j} split {split}: rel {e:.2e}");
                    assert!(e < 2e-2, "{ty:?} ncols {ncols} J {j} split {split}: rel {e}");
                }
            }
        }
    }

    /// `mm_batch` (3 matrizes numa launch, cada uma com o seu y) e `mm_parts` (parciais do split-K somadas aqui) contra a
    /// referencia; 26 unidades por linha (K = 6656, o do Muse).
    #[test]
    fn mm_batch_and_parts_match_reference() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mq = Mmq::new(d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize).unwrap();
        let mut r = Rng(777);
        let (ty, rows, cols, nc) = (GgmlType::Q4K, 300, 6656, 37);
        let srcs: Vec<Vec<u8>> = (0..3).map(|_| rand_mat(ty, rows, cols, &mut r)).collect();
        let packed: Vec<u8> = srcs.iter().flat_map(|m| repack(ty, m, rows, cols).unwrap()).collect();
        let mb = packed_len(ty, rows, cols);
        let w = upload(&s, &packed).unwrap();
        let xs: Vec<Vec<Vec<f32>>> = (0..3).map(|_| (0..nc).map(|_| (0..cols).map(|_| r.f()).collect()).collect()).collect();
        let ys = cols / 128 * nc * YB;
        let y = DevBuf::new(3 * ys + y_bytes(0, 0)).unwrap();
        for (z, x) in xs.iter().enumerate() {
            let xb = upload(&s, &x.concat()).unwrap();
            mq.quant(&s, ty, xb.ptr, cols, cols, nc, nc, y.ptr + (z * ys) as u64, None, 0).unwrap();
            s.sync().unwrap();
        }
        let dst = DevBuf::new(3 * nc * rows * 4).unwrap();
        mq.mm_batch(&s, ty, w.ptr, mb, 3, rows, cols, y.ptr, nc, dst.ptr, rows).unwrap();
        let got = download(&s, &dst, 3 * nc * rows).unwrap();
        for z in 0..3 {
            let e = rel(&got[z * nc * rows..(z + 1) * nc * rows], &reference(ty, &srcs[z], rows, cols, &xs[z]));
            eprintln!("mm_batch matriz {z}: rel {e:.2e}");
            assert!(e < 2e-2, "mm_batch {z}: rel {e}");
        }
        // mm_parts na matriz 0: soma das S parciais = referencia
        let tmp = DevBuf::new(8 * nc * rows * 4).unwrap();
        let (at, np) = mq.mm_parts(&s, ty, w.ptr, rows, cols, y.ptr, nc, dst.ptr, rows, (tmp.ptr, 8 * nc * rows), 8).unwrap();
        assert!(np > 1 && at == tmp.ptr, "37 colunas x 300 linhas deviam ir com split");
        let p = download(&s, &tmp, np * nc * rows).unwrap();
        let sum: Vec<f32> = (0..nc * rows).map(|i| (0..np).map(|k| p[k * nc * rows + i]).sum()).collect();
        let e = rel(&sum, &reference(ty, &srcs[0], rows, cols, &xs[0]));
        eprintln!("mm_parts: {np} parciais, rel {e:.2e}");
        assert!(e < 2e-2, "mm_parts: rel {e}");
    }

    /// `mm_few` (`mul_mat_q_few`) contra a referencia em f64, por tipo: 1, 2, 5, 8, 9, 16, 17 e 24 colunas, K de 4096 e 6656 (26
    /// unidades por linha) e 19968 (78), linhas fora de multiplo de 32; o tile de 32 linhas (2 grupos de colunas, linhas de sobra
    /// para a placa) e o lote de 3 matrizes numa launch.
    #[test]
    fn mm_few_matches_reference() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let nsm = d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize;
        let mq = Mmq::new(nsm).unwrap();
        let mut r = Rng(31337);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ3S, GgmlType::IQ4XS] {
            // (linhas, K, colunas): as linhas de sobra (>= nsm*32) usam o tile de 32 com 9..=16 colunas
            let mut cases = vec![(77usize, 6656usize, vec![1usize, 2, 5, 8, 9, 16, 17, 24]), (45, 4096, vec![1, 5, 16, 24]), (50, 19968, vec![2, 8, 16])];
            if ty != GgmlType::Q6K { cases.push((nsm * 32 + 19, 4096, vec![9, 16])); }
            for (rows, cols, ncs) in cases {
                let src = rand_mat(ty, rows, cols, &mut r);
                let w = upload(&s, &repack(ty, &src, rows, cols).unwrap()).unwrap();
                for nc in ncs {
                    let x: Vec<Vec<f32>> = (0..nc).map(|_| (0..cols).map(|_| r.f()).collect()).collect();
                    let want = reference(ty, &src, rows, cols, &x);
                    let xb = upload(&s, &x.concat()).unwrap();
                    let y = DevBuf::new(few_y_bytes(cols, nc)).unwrap();
                    let dst = DevBuf::new(nc * rows * 4).unwrap();
                    s.memset(&dst, 0xff).unwrap();
                    mq.quant_few(&s, ty, xb.ptr, cols, cols, nc, y.ptr, 0).unwrap();
                    mq.mm_few(&s, ty, w.ptr, rows, cols, y.ptr, nc, dst.ptr, rows).unwrap();
                    let e = rel(&download(&s, &dst, nc * rows).unwrap(), &want);
                    eprintln!("{ty:?} few {rows}x{cols} ncols {nc}: rel {e:.2e}");
                    assert!(e < 2e-2, "{ty:?} few {rows}x{cols} ncols {nc}: rel {e}");
                }
            }
            // lote de 3 matrizes (o down do Muse em 3 fatias de K), cada uma com o seu y; o swiglu na quantizacao da z = 2
            let (rows, cols, nc) = (45usize, 6656usize, 12usize);
            let srcs: Vec<Vec<u8>> = (0..3).map(|_| rand_mat(ty, rows, cols, &mut r)).collect();
            let mb = packed_len(ty, rows, cols);
            let w = upload(&s, &srcs.iter().flat_map(|m| repack(ty, m, rows, cols).unwrap()).collect::<Vec<u8>>()).unwrap();
            let ys = few_y_bytes(cols, nc);
            let y = DevBuf::new(3 * ys).unwrap();
            let mut xs = Vec::new();
            for z in 0..3 {
                // z = 2: [gate | up] de 2*cols por coluna, silu(gate) * up
                let raw: Vec<Vec<f32>> = (0..nc).map(|_| (0..if z == 2 { 2 * cols } else { cols }).map(|_| r.f()).collect()).collect();
                let xb = upload(&s, &raw.concat()).unwrap();
                mq.quant_few(&s, ty, xb.ptr, if z == 2 { 2 * cols } else { cols }, cols, nc, y.ptr + (z * ys) as u64, if z == 2 { cols } else { 0 }).unwrap();
                s.sync().unwrap();
                xs.push(if z == 2 { raw.iter().map(|c| (0..cols).map(|i| c[i] / (1.0 + (-c[i]).exp()) * c[cols + i]).collect()).collect() } else { raw });
            }
            let dst = DevBuf::new(3 * nc * rows * 4).unwrap();
            mq.mm_few_batch(&s, ty, w.ptr, mb, 3, rows, cols, y.ptr, nc, dst.ptr, rows).unwrap();
            let got = download(&s, &dst, 3 * nc * rows).unwrap();
            for z in 0..3 {
                let e = rel(&got[z * nc * rows..(z + 1) * nc * rows], &reference(ty, &srcs[z], rows, cols, &xs[z]));
                eprintln!("{ty:?} few_batch matriz {z}: rel {e:.2e}");
                assert!(e < 2e-2, "{ty:?} few_batch {z}: rel {e}");
            }
        }
    }

    /// Pesos em `repack_l16` (Muse): `mm_few` (1 e 2 tiles de linhas, lote de 2 matrizes) e `mm` do prefill contra a referencia.
    #[test]
    fn l16_few_and_mm_match_reference() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mut mq = Mmq::new(d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize).unwrap();
        mq.lay16 = true;
        let mut r = Rng(777);
        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::IQ3S, GgmlType::IQ4XS] {
            for (rows, cols, nc) in [(48usize, 6656usize, 5usize), (160, 4096, 16), (32, 19968, 9)] {
                let srcs: Vec<Vec<u8>> = (0..2).map(|_| rand_mat(ty, rows, cols, &mut r)).collect();
                let w = upload(&s, &srcs.iter().flat_map(|m| repack_l16(ty, m, rows, cols).unwrap()).collect::<Vec<u8>>()).unwrap();
                let x: Vec<Vec<f32>> = (0..nc).map(|_| (0..cols).map(|_| r.f()).collect()).collect();
                let xb = upload(&s, &x.concat()).unwrap();
                let ys = few_y_bytes(cols, nc);
                let y = DevBuf::new(2 * ys).unwrap();
                for z in 0..2 { mq.quant_few(&s, ty, xb.ptr, cols, cols, nc, y.ptr + (z * ys) as u64, 0).unwrap(); }
                let dst = DevBuf::new(2 * nc * rows * 4).unwrap();
                mq.mm_few_batch(&s, ty, w.ptr, packed_len(ty, rows, cols), 2, rows, cols, y.ptr, nc, dst.ptr, rows).unwrap();
                let got = download(&s, &dst, 2 * nc * rows).unwrap();
                for z in 0..2 {
                    let e = rel(&got[z * nc * rows..(z + 1) * nc * rows], &reference(ty, &srcs[z], rows, cols, &x));
                    eprintln!("{ty:?} L16 few {rows}x{cols} ncols {nc} z {z}: rel {e:.2e}");
                    assert!(e < 2e-2, "{ty:?} L16 few {rows}x{cols}: rel {e}");
                }
                // prefill (mmq): 1 matriz, y por `quant`
                let ncm = nc.max(8);
                let xm: Vec<Vec<f32>> = (0..ncm).map(|_| (0..cols).map(|_| r.f()).collect()).collect();
                let xmb = upload(&s, &xm.concat()).unwrap();
                let ym = DevBuf::new(y_bytes(cols, ncm)).unwrap();
                mq.quant(&s, ty, xmb.ptr, cols, cols, ncm, ncm, ym.ptr, None, 0).unwrap();
                let dm = DevBuf::new(ncm * rows * 4).unwrap();
                mq.mm(&s, ty, w.ptr, rows, cols, ym.ptr, ncm, dm.ptr, rows, 0, (0, 0)).unwrap();
                let e = rel(&download(&s, &dm, ncm * rows).unwrap(), &reference(ty, &srcs[0], rows, cols, &xm));
                eprintln!("{ty:?} L16 mm {rows}x{cols} ncols {ncm}: rel {e:.2e}");
                assert!(e < 2e-2, "{ty:?} L16 mm {rows}x{cols}: rel {e}");
            }
        }
    }

    /// `mm_hc` (hc_up com o hc_pre no fim) contra o `mm` que grava o gate (perm4) e o hc_pre na CPU, com tiles de coluna
    /// cheios e pela metade.
    #[test]
    fn mm_hc_matches_gate_then_pre() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mq = Mmq::new(d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize).unwrap();
        let mut r = Rng(4242);
        let (ty, rows, cols) = (GgmlType::Q6K, 4 * 2048, 256);
        let w = upload(&s, &repack(ty, &rand_mat(ty, rows, cols, &mut r), rows, cols).unwrap()).unwrap();
        for &nc in &[37usize, 130, 300] {
            let x: Vec<f32> = (0..nc * cols).map(|_| r.f()).collect();
            let xn: Vec<f32> = (0..nc * rows).map(|_| r.f()).collect();
            let (xb, xnb) = (upload(&s, &x).unwrap(), upload(&s, &xn).unwrap());
            let y = DevBuf::new(y_bytes(cols, nc)).unwrap();
            let (gate, a) = (DevBuf::new(nc * rows * 4).unwrap(), DevBuf::new(nc * 2048 * 4).unwrap());
            mq.quant(&s, ty, xb.ptr, cols, cols, nc, nc, y.ptr, None, 0).unwrap();
            mq.mm(&s, ty, w.ptr, rows, cols, y.ptr, nc, gate.ptr, rows, rows / 4, (0, 0)).unwrap();
            let g = download(&s, &gate, nc * rows).unwrap();
            // modo k: xn = (R * k) * gamma, com o R no lugar do xn
            let (k, gm): (Vec<f32>, Vec<f32>) = ((0..nc * 4).map(|_| 0.5 + r.f().abs()).collect(), (0..rows).map(|_| r.f()).collect());
            let (kb, gb) = (upload(&s, &k).unwrap(), upload(&s, &gm).unwrap());
            for km in [false, true] {
                s.memset(&a, 0xff).unwrap();
                mq.mm_hc(&s, ty, w.ptr, rows, cols, y.ptr, nc, xnb.ptr, rows, a.ptr, 2048, if km { (kb.ptr, gb.ptr) } else { (0, 0) }).unwrap();
                let got = download(&s, &a, nc * 2048).unwrap();
                let mut mx = 0f32;
                for c in 0..nc {
                    for e in 0..2048 {
                        let mut acc = 0f32;
                        for sx in 0..4 {
                            let i = c * rows + sx * 2048 + e;
                            let x = if km { xn[i] * k[c * 4 + sx] * gm[sx * 2048 + e] } else { xn[i] };
                            acc = x.mul_add(1.0 / (1.0 + (-g[i]).exp()), acc);
                        }
                        mx = mx.max((got[c * 2048 + e] - 0.25 * acc).abs());
                    }
                }
                eprintln!("mm_hc ncols {nc} k {km}: max|d| {mx:.2e}");
                assert!(mx < 1e-5, "mm_hc ncols {nc} k {km}: max|d| {mx}");
            }
        }
    }

    /// hc_up fundido (perm4), swiglu na quantizacao e MoE agrupado (gid/gcol/cmap) contra a referencia.
    #[test]
    fn mmq_perm_swiglu_and_groups() {
        let d = Device::new().unwrap();
        let s = Stream::new().unwrap();
        let mq = Mmq::new(d.attr(king_cuda::ATTR_SM_COUNT).unwrap() as usize).unwrap();
        let mut r = Rng(777);
        // perm4: 16 linhas permutadas como o fhc_up (linha e*4+s = original s*4+e)
        {
            let (ty, rows, cols, nc) = (GgmlType::Q6K, 16, 256, 9);
            let src = rand_mat(ty, rows, cols, &mut r);
            let rb = ty.row_bytes(cols);
            let mut perm = vec![0u8; src.len()];
            for sx in 0..4 { for e in 0..4 { perm[(e * 4 + sx) * rb..][..rb].copy_from_slice(&src[(sx * 4 + e) * rb..][..rb]); } }
            let w = upload(&s, &repack(ty, &perm, rows, cols).unwrap()).unwrap();
            let x: Vec<Vec<f32>> = (0..nc).map(|_| (0..cols).map(|_| r.f()).collect()).collect();
            let want = reference(ty, &src, rows, cols, &x);
            let xb = upload(&s, &x.concat()).unwrap();
            let y = DevBuf::new(y_bytes(cols, nc)).unwrap();
            let dst = DevBuf::new(nc * rows * 4).unwrap();
            mq.quant(&s, ty, xb.ptr, cols, cols, nc, nc, y.ptr, None, 0).unwrap();
            mq.mm(&s, ty, w.ptr, rows, cols, y.ptr, nc, dst.ptr, rows, 4, (0, 0)).unwrap();
            let e = rel(&download(&s, &dst, nc * rows).unwrap(), &want);
            assert!(e < 2e-2, "perm4: rel {e}");
        }
        // MoE: 3 experts (gate_up IQ4_XS 256x512, down Q4_K 256x256 sobre swiglu), 37 tokens x 8 slots, desequilibrados
        // (o expert 1 com mais pares que um tile de 16 ou 32; o 2 com poucos), nas larguras de tile do prefill
        {
            let (ne, nt, nu, k, ff) = (3usize, 37usize, 8usize, 512usize, 128usize); // nu = 8: o gather usa par >> 3
            let (tg, td) = (GgmlType::IQ4XS, GgmlType::Q4K);
            let gsrc: Vec<Vec<u8>> = (0..ne).map(|_| rand_mat(tg, 2 * ff, k, &mut r)).collect();
            let dsrc: Vec<Vec<u8>> = (0..ne).map(|_| rand_mat(td, 256, 256, &mut r)).collect();
            let gw_ = upload(&s, &gsrc.iter().flat_map(|m| repack(tg, m, 2 * ff, k).unwrap()).collect::<Vec<u8>>()).unwrap();
            let dw = upload(&s, &dsrc.iter().flat_map(|m| repack(td, m, 256, 256).unwrap()).collect::<Vec<u8>>()).unwrap();
            // x pequeno: com x ~ 1 o swiglu passa de 1e5 e a soma do DS4 (half) estoura, como no llama.cpp
            let x: Vec<Vec<f32>> = (0..nt).map(|_| (0..k).map(|_| 0.01 * r.f()).collect()).collect();
            let ids: Vec<i32> = (0..nt * nu).map(|_| match r.u() % 16 { 0 => 2, 1..=4 => 0, _ => 1 }).collect();
            // referencia: por par, gate_up -> swiglu (ff) zerado ate 256 -> down
            let mut want = vec![0f32; nt * nu * 256];
            for p in 0..nt * nu {
                let e = ids[p] as usize;
                let gu = reference(tg, &gsrc[e], 2 * ff, k, &[x[p / nu].clone()]);
                let mut h: Vec<f32> = (0..ff).map(|i| { let g = gu[i]; g / (1.0 + (-g).exp()) * gu[ff + i] }).collect();
                h.resize(256, 0.0);
                want[p * 256..][..256].copy_from_slice(&reference(td, &dsrc[e], 256, 256, &[h]));
            }
            let np = nt * nu;
            let idb = upload(&s, &ids).unwrap();
            let xb = upload(&s, &x.concat()).unwrap();
            for g in [16usize, 32, 64, 128] {
                let maxt = max_tiles(np, g);
                let (gid, gcl, gcol, ngp) = (DevBuf::new(maxt * 4).unwrap(), DevBuf::new(maxt * 4).unwrap(), DevBuf::new(np * 4).unwrap(), DevBuf::new(4).unwrap());
                mq.group(&s, idb.ptr, np, g, gid.ptr, gcl.ptr, gcol.ptr, ngp.ptr).unwrap();
                // tiles: um expert por tile, colunas contiguas e todos os pares cobertos uma vez
                let nt_ = download(&s, &ngp, 1).unwrap()[0].to_bits() as usize;
                let (gi, gl, gc) = (download(&s, &gid, maxt).unwrap(), download(&s, &gcl, maxt).unwrap(), download(&s, &gcol, np).unwrap());
                let mut seen = vec![0; np];
                for t in 0..nt_ {
                    let (e, c0, n) = (gi[t].to_bits() as usize, gl[t].to_bits() as usize >> 8, gl[t].to_bits() as usize & 255);
                    assert!(n >= 1 && n <= g, "tile {t}: {n} colunas");
                    for c in c0..c0 + n { let p = gc[c].to_bits() as usize; assert_eq!(ids[p] as usize, e); seen[p] += 1; }
                }
                assert!(seen.iter().all(|&v| v == 1) && nt_ <= maxt, "J {g}: pares cobertos {seen:?}");
                let y = DevBuf::new(y_bytes(k, np)).unwrap();
                mq.quant(&s, tg, xb.ptr, k, k, np, np, y.ptr, Some((gcol.ptr, 0, 0)), 0).unwrap();
                let moe = Some((gid.ptr, gcl.ptr, ngp.ptr, maxt));
                // a entrada do down precisa de K = 256: o swiglu de ff = 128 vai nas primeiras 128 posicoes, o resto e zero
                let yy = DevBuf::new(np * 2 * 256 * 4).unwrap();
                s.memset(&yy, 0).unwrap();
                mq.launch(&s, tg, g, gw_.ptr, packed_len(tg, 2 * ff, k), 2 * ff, k, y.ptr, np, np, yy.ptr, 2 * 256, moe, 0, 0, 1, 0).unwrap();
                // [gate(128) up(128) | 0...]: move up para +256 para o swiglu com sw = 256 e gate zero-pad
                let mut hv = download(&s, &yy, np * 512).unwrap();
                for c in 0..np { let up: Vec<f32> = hv[c * 512 + ff..c * 512 + 2 * ff].to_vec(); for i in 0..ff { hv[c * 512 + ff + i] = 0.0; hv[c * 512 + 256 + i] = up[i]; } }
                let hb = upload(&s, &hv).unwrap();
                let y2 = DevBuf::new(y_bytes(256, np)).unwrap();
                mq.quant(&s, td, hb.ptr, 512, 256, np, np, y2.ptr, None, 256).unwrap();
                let out = DevBuf::new(np * 256 * 4).unwrap();
                s.memset(&out, 0xff).unwrap();
                mq.launch(&s, td, g, dw.ptr, packed_len(td, 256, 256), 256, 256, y2.ptr, np, np, out.ptr, 256, moe, gcol.ptr, 0, 1, 0).unwrap();
                let e = rel(&download(&s, &out, np * 256).unwrap(), &want);
                eprintln!("moe J {g} ({nt_} tiles): rel {e:.2e}");
                assert!(e < 3e-2, "moe J {g}: rel {e}");
            }
        }
    }
}
