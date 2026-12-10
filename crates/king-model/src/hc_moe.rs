//! Hyper-connections (HC_MIX / HC_COMBINE) e as partes nao-matmul do MoE (forward.md 3.1, 3.2, 3.7).
//! Os matmuls (down/inject, up, roteador, experts) sao de outro modulo: aqui entram e saem buffers f32 na GPU.
//! Tudo f32, um stream; cada metodo e um launch.
use king_cuda::{Launch, Module, Stream, DevBuf, Function, Result, arg, cubin};

pub const N_EMBD: usize = 2048;
pub const HC: usize = 4;
pub const N_EXPERT: usize = 256;
pub const N_USED: usize = 8;
/// Linhas do GEMV do roteador fast: 256 logits + o logit do gate do shared expert (linha 256).
pub const N_ROUTER: usize = N_EXPERT + 1;
/// epsilon do RMSNorm (`attention.layer_norm_rms_epsilon`).
pub const RMS_EPS: f32 = 1e-6;
/// Piso da soma dos 8 pesos do router (`ggml_clamp(sum, 6.103515625e-5, inf)` em build_moe_ffn; = menor normal f16).
/// O GGUF nao tem `expert_weights_norm_eps`, entao vale o clamp, nao `sum + eps`. Esta fixo no kernel.
pub const MOE_SUM_CLAMP: f32 = 6.103_515_6e-5;

pub struct HcMoe {
    _m: Module,
    norm: Function, split: Function, pre: Function, post: Function, post_norm: Function, moe_pn: Function, moe_pn_t: Function, moe_pn4_t: Function,
    route: Function, swiglu: Function, swiglu_gu: Function, dot: Function, out: Function,
    norm_t: Function, split_t: Function, pre_t: Function, post_t: Function, post_norm_t: Function, route_t: Function, dot_t: Function, out_t: Function,
}

fn cfg(grid: u32, block: u32) -> Launch { Launch { grid: (grid, 1, 1), block: (block, 1, 1), smem: 0 } }

impl HcMoe {
    pub fn new() -> Result<Self> {
        let m = Module::load(cubin::HC_MOE)?;
        Ok(Self {
            norm: m.function("hc_norm")?, split: m.function("hc_split")?, pre: m.function("hc_pre")?,
            post: m.function("hc_post")?, post_norm: m.function("hc_post_norm")?, moe_pn: m.function("moe_post_norm")?, moe_pn_t: m.function("moe_post_norm_t")?, moe_pn4_t: m.function("moe_post_norm4_t")?, route: m.function("moe_route")?, swiglu: m.function("swiglu")?,
            swiglu_gu: m.function("swiglu_gu")?,
            dot: m.function("dot_f32")?, out: m.function("moe_out")?,
            norm_t: m.function("hc_norm_t")?, split_t: m.function("hc_split_t")?, pre_t: m.function("hc_pre_t")?, post_t: m.function("hc_post_t")?,
            post_norm_t: m.function("hc_post_norm_t")?, route_t: m.function("moe_route_t")?, dot_t: m.function("dot_f32_t")?, out_t: m.function("moe_out_t")?, _m: m,
        })
    }

    /// `xn[s] = rms_norm(R[s]) * gamma[s]`. `r`, `gamma`, `xn`: [4][2048] f32 (stream-major).
    pub fn hc_norm(&self, s: &Stream, r: &DevBuf, gamma: &DevBuf, xn: &DevBuf) -> Result<()> {
        let (mut r, mut g, mut x, mut eps) = (r.ptr, gamma.ptr, xn.ptr, RMS_EPS);
        unsafe { s.launch(self.norm, cfg(HC as u32, 256), &mut [arg!(r), arg!(g), arg!(x), arg!(eps)]) }
    }

    /// `li`: saida CRUA do matmul fused down+inject (260 f32, sem o 1/4). Escreve `lo = silu(li[..256]/4)` (256)
    /// e `inject = li[256..]/4` (4, cru: o 2*sigmoid esta no `hc_post`).
    pub fn hc_split(&self, s: &Stream, li: &DevBuf, lo: &DevBuf, inject: &DevBuf) -> Result<()> {
        let (mut a, mut b, mut c) = (li.ptr, lo.ptr, inject.ptr);
        unsafe { s.launch(self.split, cfg(1, 288), &mut [arg!(a), arg!(b), arg!(c)]) }
    }

    /// `a[e] = 1/4 * sum_s xn[s,e] * sigmoid(gate[s,e])`. `gate` = `W_up @ lo` ([4][2048]); `a`: [2048] (`hc_mixed`).
    pub fn hc_pre(&self, s: &Stream, xn: &DevBuf, gate: &DevBuf, a: &DevBuf) -> Result<()> {
        let (mut x, mut g, mut o) = (xn.ptr, gate.ptr, a.ptr);
        unsafe { s.launch(self.pre, cfg(N_EMBD as u32 / 256, 256), &mut [arg!(x), arg!(g), arg!(o)]) }
    }

    /// `rnew[s,e] = r[s,e] + y[e] * 2*sigmoid(inject[s])`. `rnew` pode ser o mesmo buffer de `r`.
    pub fn hc_post(&self, s: &Stream, y: &DevBuf, r: &DevBuf, inject: &DevBuf, rnew: &DevBuf) -> Result<()> {
        let (mut y, mut r, mut i, mut o) = (y.ptr, r.ptr, inject.ptr, rnew.ptr);
        unsafe { s.launch(self.post, cfg((HC * N_EMBD) as u32 / 256, 256), &mut [arg!(y), arg!(r), arg!(i), arg!(o)]) }
    }

    /// `hc_post` in-place em `r` e, em seguida, `xn = rms_norm(r) * gamma` (o `hc_norm` do proximo HC_MIX), num so kernel.
    pub fn hc_post_norm(&self, s: &Stream, y: &DevBuf, r: &DevBuf, inject: &DevBuf, gamma: &DevBuf, xn: &DevBuf) -> Result<()> {
        let (mut y, mut r, mut i, mut g, mut x, mut eps) = (y.ptr, r.ptr, inject.ptr, gamma.ptr, xn.ptr, RMS_EPS);
        unsafe { s.launch(self.post_norm, cfg(HC as u32, 256), &mut [arg!(y), arg!(r), arg!(i), arg!(g), arg!(x), arg!(eps)]) }
    }

    /// `moe_out` + `hc_post_norm` num kernel: `ffn` nunca e escrito. `sgate`: ponteiro do logit do gate do shared expert.
    pub fn moe_post_norm(&self, s: &Stream, down: &DevBuf, wts: &DevBuf, shexp: &DevBuf, sgate: u64, r: &DevBuf, inject: &DevBuf, gamma: &DevBuf, xn: &DevBuf) -> Result<()> {
        let (mut d, mut w, mut sh, mut sg, mut r, mut i, mut g, mut x, mut eps) = (down.ptr, wts.ptr, shexp.ptr, sgate, r.ptr, inject.ptr, gamma.ptr, xn.ptr, RMS_EPS);
        unsafe { s.launch(self.moe_pn, cfg(HC as u32, 256), &mut [arg!(d), arg!(w), arg!(sh), arg!(sg), arg!(r), arg!(i), arg!(g), arg!(x), arg!(eps)]) }
    }

    /// Softmax(256) -> top-8 -> pesos / max(soma, [`MOE_SUM_CLAMP`]). `ids`: 8 i32, `wts`: 8 f32, ambos em ordem de
    /// probabilidade decrescente; empate exato -> menor indice de expert (como `topk-moe.cu`).
    pub fn moe_route(&self, s: &Stream, logits: &DevBuf, ids: &DevBuf, wts: &DevBuf) -> Result<()> {
        let (mut l, mut i, mut w) = (logits.ptr, ids.ptr, wts.ptr);
        unsafe { s.launch(self.route, cfg(1, N_EXPERT as u32), &mut [arg!(l), arg!(i), arg!(w)]) }
    }

    /// `out[i] = silu(gate[i]) * up[i]` sobre `n` elementos (experts: 8*512; shared: 512).
    pub fn swiglu(&self, s: &Stream, gate: &DevBuf, up: &DevBuf, out: &DevBuf, n: usize) -> Result<()> {
        let (mut g, mut u, mut o, mut n_) = (gate.ptr, up.ptr, out.ptr, n as u32);
        unsafe { s.launch(self.swiglu, cfg((n as u32).div_ceil(256), 256), &mut [arg!(g), arg!(u), arg!(o), arg!(n_)]) }
    }

    /// `gu`: `rows` linhas `[gate(ff) | up(ff)]`; `out[j*ff + i] = silu(gate) * up` (`rows * ff` elementos).
    pub fn swiglu_gu(&self, s: &Stream, gu: u64, out: u64, ff: usize, rows: usize) -> Result<()> {
        let (mut g, mut o, mut f, mut n) = (gu, out, ff as u32, (ff * rows) as u32);
        unsafe { s.launch(self.swiglu_gu, cfg(n.div_ceil(256), 256), &mut [arg!(g), arg!(o), arg!(f), arg!(n)]) }
    }

    /// `out[0] = dot(w, x)` (gate escalar do shared expert: `w = ffn_gate_inp_shexp`, `x = f`).
    pub fn dot(&self, s: &Stream, w: &DevBuf, x: &DevBuf, out: &DevBuf, n: usize) -> Result<()> {
        let (mut w, mut x, mut o, mut n_) = (w.ptr, x.ptr, out.ptr, n as u32);
        unsafe { s.launch(self.dot, cfg(1, 256), &mut [arg!(w), arg!(x), arg!(o), arg!(n_)]) }
    }

    /// `moe[e] = sum_k wts[k]*down[k][e]` (`ffn_moe_out`) e `ffn[e] = moe[e] + sigmoid(sgate)*shexp[e]` (`ffn_out`).
    /// `down`: [8][2048] na mesma ordem de `wts`; `sgate`: 1 f32 (logit, antes do sigmoid).
    pub fn moe_out(&self, s: &Stream, down: &DevBuf, wts: &DevBuf, shexp: &DevBuf, sgate: &DevBuf,
                   moe: &DevBuf, ffn: &DevBuf) -> Result<()> {
        let (mut d, mut w, mut sh, mut sg, mut m, mut f) = (down.ptr, wts.ptr, shexp.ptr, sgate.ptr, moe.ptr, ffn.ptr);
        unsafe {
            s.launch(self.out, cfg(N_EMBD as u32 / 256, 256),
                     &mut [arg!(d), arg!(w), arg!(sh), arg!(sg), arg!(m), arg!(f)])
        }
    }

    /// `moe_out` com `sgate` como ponteiro (o logit mora no fim de `logits_r`).
    pub fn moe_out_p(&self, s: &Stream, down: &DevBuf, wts: &DevBuf, shexp: &DevBuf, sgate: u64, moe: &DevBuf, ffn: &DevBuf) -> Result<()> {
        let (mut d, mut w, mut sh, mut sg, mut m, mut f) = (down.ptr, wts.ptr, shexp.ptr, sgate, moe.ptr, ffn.ptr);
        unsafe { s.launch(self.out, cfg(N_EMBD as u32 / 256, 256), &mut [arg!(d), arg!(w), arg!(sh), arg!(sg), arg!(m), arg!(f)]) }
    }

    // ---- versoes em lote (F6b): uma coluna por gridDim.y, strides em elementos f32; a conta e a da versao de uma coluna.
    fn cfg_t(gx: u32, t: usize, block: u32) -> Launch { Launch { grid: (gx, t as u32, 1), block: (block, 1, 1), smem: 0 } }

    pub fn hc_norm_t(&self, s: &Stream, r: u64, gamma: u64, xn: u64, t: usize) -> Result<()> {
        let (mut r, mut g, mut x, mut eps, mut sr, mut sx) = (r, gamma, xn, RMS_EPS, (HC * N_EMBD) as i32, (HC * N_EMBD) as i32);
        unsafe { s.launch(self.norm_t, Self::cfg_t(HC as u32, t, 256), &mut [arg!(r), arg!(g), arg!(x), arg!(eps), arg!(sr), arg!(sx)]) }
    }
    /// `li` com stride `sl`; `lo` [t][256]; `inject` [t][4].
    pub fn hc_split_t(&self, s: &Stream, li: u64, sl: usize, lo: u64, inject: u64, t: usize) -> Result<()> {
        let (mut a, mut b, mut c, mut sl, mut so, mut si) = (li, lo, inject, sl as i32, 256i32, 4i32);
        unsafe { s.launch(self.split_t, Self::cfg_t(1, t, 288), &mut [arg!(a), arg!(b), arg!(c), arg!(sl), arg!(so), arg!(si)]) }
    }
    /// `xn` [t][8192], `gate` com stride `sg`, `a` [t][2048].
    pub fn hc_pre_t(&self, s: &Stream, xn: u64, gate: u64, sg: usize, a: u64, t: usize) -> Result<()> {
        let (mut x, mut g, mut o, mut sx, mut sg, mut sa) = (xn, gate, a, (HC * N_EMBD) as i32, sg as i32, N_EMBD as i32);
        unsafe { s.launch(self.pre_t, Self::cfg_t(N_EMBD as u32 / 256, t, 256), &mut [arg!(x), arg!(g), arg!(o), arg!(sx), arg!(sg), arg!(sa)]) }
    }
    pub fn hc_post_t(&self, s: &Stream, y: u64, r: u64, inject: u64, rnew: u64, t: usize) -> Result<()> {
        let (mut y, mut r, mut i, mut o, mut sy, mut sr, mut si) = (y, r, inject, rnew, N_EMBD as i32, (HC * N_EMBD) as i32, 4i32);
        unsafe { s.launch(self.post_t, Self::cfg_t((HC * N_EMBD) as u32 / 256, t, 256), &mut [arg!(y), arg!(r), arg!(i), arg!(o), arg!(sy), arg!(sr), arg!(si)]) }
    }
    /// `yq` != 0: xn tambem sai quantizado (block_q8_1_mmq D4, `t` colunas) para o MMQ do hc_down.
    #[allow(clippy::too_many_arguments)]
    /// `kout` != 0: grava a escala k [t][4] da norma em vez do xn (o hc_up fundido refaz o xn do R; ver `Mmq::mm_hc`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_post_norm_t(&self, s: &Stream, y: u64, r: u64, inject: u64, gamma: u64, xn: u64, yq: u64, kout: u64, t: usize) -> Result<()> {
        let (mut y, mut r, mut i, mut g, mut x, mut eps, mut yq, mut yc, mut ko) = (y, r, inject, gamma, xn, RMS_EPS, yq, t as i32, kout);
        let (mut sy, mut sr, mut si, mut sx) = (N_EMBD as i32, (HC * N_EMBD) as i32, 4i32, (HC * N_EMBD) as i32);
        unsafe { s.launch(self.post_norm_t, Self::cfg_t(HC as u32, t, 256), &mut [arg!(y), arg!(r), arg!(i), arg!(g), arg!(x), arg!(eps), arg!(sy), arg!(sr), arg!(si), arg!(sx), arg!(yq), arg!(yc), arg!(ko)]) }
    }
    /// `ssg` = stride (f32) do `sgate` entre colunas; `yq` e `kout` como no `hc_post_norm_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_post_norm_t(&self, s: &Stream, down: u64, wts: u64, shexp: u64, sgate: u64, ssg: usize, r: u64, inject: u64, gamma: u64, xn: u64, yq: u64, kout: u64, t: usize) -> Result<()> {
        let (mut d, mut w, mut sh, mut sg, mut r, mut i, mut g, mut x, mut eps, mut ko) = (down, wts, shexp, sgate, r, inject, gamma, xn, RMS_EPS, kout);
        let (mut ssg, mut sr, mut si, mut sx, mut yq, mut yc) = (ssg as i32, (HC * N_EMBD) as i32, 4i32, (HC * N_EMBD) as i32, yq, t as i32);
        let args = &mut [arg!(d), arg!(w), arg!(sh), arg!(sg), arg!(r), arg!(i), arg!(g), arg!(x), arg!(eps), arg!(ssg), arg!(sr), arg!(si), arg!(sx), arg!(yq), arg!(yc), arg!(ko)];
        // QR_PF_HCM=0: 4 blocos de 256 por token (cada um relendo o `down`); padrao: 1 bloco de 1024 (moe_post_norm4_t)
        if std::env::var("QR_PF_HCM").is_ok_and(|v| v == "0") {
            unsafe { s.launch(self.moe_pn_t, Self::cfg_t(HC as u32, t, 256), args) }
        } else {
            unsafe { s.launch(self.moe_pn4_t, Launch { grid: (t as u32, 1, 1), block: (1024, 1, 1), smem: 0 }, args) }
        }
    }
    pub fn moe_route_t(&self, s: &Stream, logits: u64, ids: u64, wts: u64, t: usize) -> Result<()> {
        let (mut l, mut i, mut w, mut sl, mut si, mut sw) = (logits, ids, wts, N_ROUTER as i32, N_USED as i32, N_USED as i32);
        unsafe { s.launch(self.route_t, Self::cfg_t(1, t, N_EXPERT as u32), &mut [arg!(l), arg!(i), arg!(w), arg!(sl), arg!(si), arg!(sw)]) }
    }
    pub fn dot_t(&self, s: &Stream, w: &DevBuf, x: u64, out: u64, n: usize, t: usize) -> Result<()> {
        let (mut w, mut x, mut o, mut n_, mut sx) = (w.ptr, x, out, n as u32, n as i32);
        unsafe { s.launch(self.dot_t, Self::cfg_t(1, t, 256), &mut [arg!(w), arg!(x), arg!(o), arg!(n_), arg!(sx)]) }
    }
    pub fn moe_out_t(&self, s: &Stream, down: u64, wts: u64, shexp: u64, sgate: u64, ssg: usize, moe: u64, ffn: u64, t: usize) -> Result<()> {
        let (mut d, mut w, mut sh, mut sg, mut m, mut f, mut ssg) = (down, wts, shexp, sgate, moe, ffn, ssg as i32);
        unsafe { s.launch(self.out_t, Self::cfg_t(N_EMBD as u32 / 256, t, 256), &mut [arg!(d), arg!(w), arg!(sh), arg!(sg), arg!(m), arg!(f), arg!(ssg)]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, golden, test_model, upload};
    use king_cuda::Device;
    use king_gguf::Gguf;
    use king_quant::{dequant_row, dot_row};

    fn report(what: &str, got: &[f32], want: &[f32], cos_min: f64) {
        let (m, c) = compare(got, want);
        eprintln!("{what:<34} cos {c:.7}  max|d| {m:.3e}");
        assert!(c >= cos_min, "{what}: cos {c} < {cos_min}");
    }

    fn g(step: &str, name: &str) -> Vec<f32> { golden(step, name).unwrap_or_else(|| panic!("falta {step}/{name}")).data }

    /// Pesos do GGUF como bytes quantizados + tipo.
    fn tensor<'a>(gg: &'a Gguf, name: &str) -> (king_quant::GgmlType, &'a [u8]) {
        let t = gg.tensor(name).unwrap_or_else(|| panic!("sem tensor {name}"));
        use king_gguf::GgmlType as G;
        let ty = match t.info.ty {
            G::F32 => king_quant::GgmlType::F32, G::Q8_0 => king_quant::GgmlType::Q8_0, G::Q6K => king_quant::GgmlType::Q6K,
            o => panic!("{name}: tipo {o:?} inesperado"),
        };
        (ty, t.data)
    }

    /// y[r] = dot(W[r], x) para as `rows` linhas de um peso quantizado [in, rows] (matmul ingenuo na CPU, f32).
    fn matvec(ty: king_quant::GgmlType, w: &[u8], rows: usize, x: &[f32]) -> Vec<f32> {
        let rb = ty.row_bytes(x.len());
        (0..rows).map(|r| dot_row(ty, &w[r * rb..(r + 1) * rb], x).unwrap()).collect()
    }

    /// HC_MIX + HC_COMBINE de um lado (attn/ffn) de uma camada, contra o golden.
    fn hc_side(step: &str, il: usize, ffn: bool) {
        let Some(_) = golden(step, "hc_init") else { eprintln!("SKIP: sem golden"); return };
        let Some(model) = test_model() else { return };
        let gg = Gguf::open(&model).unwrap();
        let _dev = Device::new().unwrap();
        let (k, sfx) = if ffn { ("ffn", "#2") } else { ("attn", "") };
        let r_in = if ffn { g(step, &format!("hc_combine-{il}")) }
                   else if il == 0 { g(step, "hc_init") } else { g(step, &format!("l_last-{}", il - 1)) };
        let (gty, gb) = tensor(&gg, &format!("blk.{il}.hc_{k}_norm.weight"));
        assert_eq!(gty, king_quant::GgmlType::F32);
        let mut gamma = vec![0f32; HC * N_EMBD];
        dequant_row(gty, gb, &mut gamma).unwrap();
        let (dty, db) = tensor(&gg, &format!("blk.{il}.hc_{k}_down_inject.weight"));
        let (uty, ub) = tensor(&gg, &format!("blk.{il}.hc_{k}_up.weight"));

        let k_ = HcMoe::new().unwrap();
        let s = Stream::new().unwrap();
        let (d_r, d_g) = (upload(&s, &r_in).unwrap(), upload(&s, &gamma).unwrap());
        let d_xn = DevBuf::new(4 * HC * N_EMBD).unwrap();
        k_.hc_norm(&s, &d_r, &d_g, &d_xn).unwrap();
        let xn = download(&s, &d_xn, HC * N_EMBD).unwrap();
        let tag = format!("{step} il{il} {k}");
        report(&format!("{tag} hc_norm"), &xn, &g(step, &format!("hc_norm-{il}{sfx}")), 0.999999);

        // matmul fused 260 linhas (CPU), depois o resto na GPU
        let li = matvec(dty, db, 260, &xn);
        let (d_li, d_lo, d_inj) = (upload(&s, &li).unwrap(), DevBuf::new(256 * 4).unwrap(), DevBuf::new(16).unwrap());
        k_.hc_split(&s, &d_li, &d_lo, &d_inj).unwrap();
        let inj = download(&s, &d_inj, 4).unwrap();
        let lo = download(&s, &d_lo, 256).unwrap();
        report(&format!("{tag} hc_inject"), &inj, &g(step, &format!("hc_inject-{il}{sfx}")), 0.999);
        let gate = matvec(uty, ub, HC * N_EMBD, &lo);
        report(&format!("{tag} hc_gate (cpu up)"), &gate, &g(step, &format!("hc_gate-{il}{sfx}")), 0.999);

        // a partir daqui, entradas do golden isolam o kernel do erro dos matmuls na CPU
        let (d_gn, d_gg) = (upload(&s, &g(step, &format!("hc_norm-{il}{sfx}"))).unwrap(),
                            upload(&s, &g(step, &format!("hc_gate-{il}{sfx}"))).unwrap());
        let d_a = DevBuf::new(N_EMBD * 4).unwrap();
        k_.hc_pre(&s, &d_gn, &d_gg, &d_a).unwrap();
        let mixed_want = g(step, &format!("hc_mixed-{il}{sfx}"));
        report(&format!("{tag} hc_mixed (golden in)"), &download(&s, &d_a, N_EMBD).unwrap(), &mixed_want, 0.999999);
        let d_gate = upload(&s, &gate).unwrap();
        k_.hc_pre(&s, &d_xn, &d_gate, &d_a).unwrap();
        report(&format!("{tag} hc_mixed (chain)"), &download(&s, &d_a, N_EMBD).unwrap(), &mixed_want, 0.999);

        // HC_COMBINE
        let y = if ffn { g(step, &format!("ffn_out-{il}")) }
                else if il % 4 == 3 { g(step, &format!("attn_output-{il}")) } else { g(step, &format!("linear_attn_out-{il}")) };
        let (d_y, d_ginj, d_rn) = (upload(&s, &y).unwrap(), upload(&s, &g(step, &format!("hc_inject-{il}{sfx}"))).unwrap(),
                                   DevBuf::new(4 * HC * N_EMBD).unwrap());
        k_.hc_post(&s, &d_y, &d_r, &d_ginj, &d_rn).unwrap();
        let want = g(step, &if ffn { format!("l_last-{il}") } else { format!("hc_combine-{il}") });
        report(&format!("{tag} hc_combine"), &download(&s, &d_rn, HC * N_EMBD).unwrap(), &want, 0.999999);
        k_.hc_post(&s, &d_y, &d_r, &d_ginj, &d_r).unwrap(); // in-place
        report(&format!("{tag} hc_combine in-place"), &download(&s, &d_r, HC * N_EMBD).unwrap(), &want, 0.999999);
    }

    #[test] fn hc_step0_l0_attn() { hc_side("step_0", 0, false) }
    #[test] fn hc_step0_l0_ffn() { hc_side("step_0", 0, true) }
    #[test] fn hc_step0_l3_attn() { hc_side("step_0", 3, false) }
    #[test] fn hc_step0_l3_ffn() { hc_side("step_0", 3, true) }
    #[test] fn hc_step1_l0_attn() { hc_side("step_1", 0, false) }
    #[test] fn hc_step1_l0_ffn() { hc_side("step_1", 0, true) }
    #[test] fn hc_step1_l3_attn() { hc_side("step_1", 3, false) }
    #[test] fn hc_step1_l3_ffn() { hc_side("step_1", 3, true) }

    /// Roteador, SwiGLU dos experts, soma ponderada e shared expert contra o golden.
    fn moe(step: &str, il: usize) {
        let Some(_) = golden(step, "hc_init") else { eprintln!("SKIP: sem golden"); return };
        let Some(model) = test_model() else { return };
        let gg = Gguf::open(&model).unwrap();
        let _dev = Device::new().unwrap();
        let k_ = HcMoe::new().unwrap();
        let s = Stream::new().unwrap();
        let tag = format!("{step} il{il}");

        let (d_l, d_ids, d_w) = (upload(&s, &g(step, &format!("ffn_moe_logits-{il}"))).unwrap(),
                                 DevBuf::new(32).unwrap(), DevBuf::new(32).unwrap());
        k_.moe_route(&s, &d_l, &d_ids, &d_w).unwrap();
        let mut ids = vec![0i32; N_USED];
        s.copy_dtoh(&mut ids, &d_ids).unwrap();
        let w = download(&s, &d_w, N_USED).unwrap();
        let gids: Vec<i32> = g(step, &format!("ffn_moe_topk-{il}")).iter().map(|&x| x as i32).collect();
        let (mut a, mut b) = (ids.clone(), gids.clone());
        a.sort(); b.sort();
        assert_eq!(a, b, "{tag}: top-8 difere ({ids:?} vs {gids:?})");
        // pesos por id do golden (a ordem dos 8 nao importa)
        let wg = g(step, &format!("ffn_moe_weights_norm-{il}"));
        let w_by_g: Vec<f32> = gids.iter().map(|id| w[ids.iter().position(|x| x == id).unwrap()]).collect();
        report(&format!("{tag} router weights (by id)"), &w_by_g, &wg, 0.999999);
        eprintln!("{tag} top-8 ids {ids:?} == golden {gids:?} (conjunto)");

        // swiglu dos experts: gate/up do golden
        let n = N_USED * 512;
        let (d_ge, d_up, d_sw) = (upload(&s, &g(step, &format!("ffn_moe_gate-{il}"))).unwrap(),
                                  upload(&s, &g(step, &format!("ffn_moe_up-{il}"))).unwrap(), DevBuf::new(n * 4).unwrap());
        k_.swiglu(&s, &d_ge, &d_up, &d_sw, n).unwrap();
        report(&format!("{tag} ffn_moe_swiglu"), &download(&s, &d_sw, n).unwrap(), &g(step, &format!("ffn_moe_swiglu-{il}")), 0.999999);

        // shared expert: swiglu, gate escalar = dot(ffn_gate_inp_shexp, f), f = entrada do ffn = hc_mixed (#2)
        let f = g(step, &format!("hc_mixed-{il}#2"));
        let (ty, wb) = tensor(&gg, &format!("blk.{il}.ffn_gate_inp_shexp.weight"));
        let mut wsh = vec![0f32; N_EMBD];
        dequant_row(ty, wb, &mut wsh).unwrap();
        let (d_wsh, d_f, d_sg) = (upload(&s, &wsh).unwrap(), upload(&s, &f).unwrap(), DevBuf::new(4).unwrap());
        k_.dot(&s, &d_wsh, &d_f, &d_sg, N_EMBD).unwrap();
        let sg = download(&s, &d_sg, 1).unwrap();
        report(&format!("{tag} shared_expert_gate"), &sg, &g(step, &format!("shared_expert_gate-{il}")), 0.999999);
        let (d_sgate, d_sup, d_ssw) = (upload(&s, &g(step, &format!("ffn_gate-{il}"))).unwrap(),
                                       upload(&s, &g(step, &format!("ffn_up-{il}"))).unwrap(), DevBuf::new(512 * 4).unwrap());
        k_.swiglu(&s, &d_sgate, &d_sup, &d_ssw, 512).unwrap();
        report(&format!("{tag} ffn_swiglu (shared)"), &download(&s, &d_ssw, 512).unwrap(), &g(step, &format!("ffn_swiglu-{il}")), 0.999999);

        // soma ponderada + shared: down golden (ordem do golden) com meus pesos reordenados
        let (d_down, d_wg2, d_sh) = (upload(&s, &g(step, &format!("ffn_moe_down-{il}"))).unwrap(),
                                     upload(&s, &w_by_g).unwrap(), upload(&s, &g(step, &format!("ffn_shexp-{il}"))).unwrap());
        let (d_moe, d_ffn) = (DevBuf::new(N_EMBD * 4).unwrap(), DevBuf::new(N_EMBD * 4).unwrap());
        k_.moe_out(&s, &d_down, &d_wg2, &d_sh, &d_sg, &d_moe, &d_ffn).unwrap();
        report(&format!("{tag} ffn_moe_out"), &download(&s, &d_moe, N_EMBD).unwrap(), &g(step, &format!("ffn_moe_out-{il}")), 0.999999);
        report(&format!("{tag} ffn_out"), &download(&s, &d_ffn, N_EMBD).unwrap(), &g(step, &format!("ffn_out-{il}")), 0.999999);
    }

    #[test] fn moe_step0_l0() { moe("step_0", 0) }
    #[test] fn moe_step0_l3() { moe("step_0", 3) }
    #[test] fn moe_step1_l0() { moe("step_1", 0) }
    #[test] fn moe_step1_l3() { moe("step_1", 3) }

    /// Empate exato: o menor indice ganha; soma abaixo do piso nao gera inf/nan.
    #[test]
    fn route_ties_lowest_index() {
        let _dev = Device::new().unwrap();
        let k_ = HcMoe::new().unwrap();
        let s = Stream::new().unwrap();
        let logits = vec![0f32; N_EXPERT]; // 256 probabilidades iguais
        let (d_l, d_ids, d_w) = (upload(&s, &logits).unwrap(), DevBuf::new(32).unwrap(), DevBuf::new(32).unwrap());
        k_.moe_route(&s, &d_l, &d_ids, &d_w).unwrap();
        let mut ids = vec![0i32; N_USED];
        s.copy_dtoh(&mut ids, &d_ids).unwrap();
        let w = download(&s, &d_w, N_USED).unwrap();
        assert_eq!(ids, (0..8).collect::<Vec<i32>>());
        assert!(w.iter().all(|&x| (x - 0.125).abs() < 1e-6));
    }
}
