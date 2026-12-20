//! GEMV direto dos bytes quantizados do GGUF (kernel em `kernels/gemv.cu`): `y[r] = dot(dequant(W[r]), x)`
//! com x e y em f32. Um warp por linha, acumulacao em f32. A ativacao nao e quantizada (llama.cpp a
//! quantiza para Q8_1 nos tipos quantizados; a diferenca esperada e ~1e-3 relativo por matmul).
use king_cuda::{DevBuf, Function, Launch, Module, Stream, arg, cubin};
pub use king_quant::GgmlType;

/// Tipo do king-gguf -> tipo do king-quant (`None` para tipos sem suporte).
pub fn ty_from_gguf(t: king_gguf::GgmlType) -> Option<GgmlType> {
    use king_gguf::GgmlType as G;
    Some(match t {
        G::F32 => GgmlType::F32,
        G::F16 => GgmlType::F16,
        G::BF16 => GgmlType::BF16,
        G::Q8_0 => GgmlType::Q8_0,
        G::Q4K => GgmlType::Q4K,
        G::Q5K => GgmlType::Q5K,
        G::Q6K => GgmlType::Q6K,
        G::IQ4XS => GgmlType::IQ4XS,
        G::IQ4NL => GgmlType::IQ4NL,
        G::IQ3S => GgmlType::IQ3S, // so o gemv_fast (Muse Glimmer)
        // tipos que so o king-convert le
        G::Q4_0 | G::Q4_1 | G::Q5_0 | G::Q5_1 | G::Q2K | G::Q3K => return None,
        G::IQ2XXS | G::IQ2XS | G::IQ2S | G::IQ3XXS | G::IQ1S | G::IQ1M | G::Unknown(_) => return None,
    })
}

fn bad(msg: String) -> king_cuda::Error {
    king_cuda::Error { code: -1, msg }
}

pub struct Gemv {
    m: Module,
    /// Opt-in (`QR_Q8_1=1`): quantiza x como o mmvq do llama.cpp (Q8_1) nos pesos quantizados. Scratch para o x quantizado.
    q8: Option<(Function, DevBuf)>,
}

impl Gemv {
    pub fn new() -> king_cuda::Result<Self> {
        let m = Module::load(cubin::GEMV)?;
        let q8 = if std::env::var("QR_Q8_1").is_ok_and(|v| v == "1") { Some((m.function("q8_1_fake")?, DevBuf::new(16384 * 4)?)) } else { None };
        Ok(Self { m, q8 })
    }

    fn func(&self, ty: GgmlType) -> king_cuda::Result<Function> {
        self.m.function(match ty {
            GgmlType::F32 => "gemv_f32",
            GgmlType::F16 => "gemv_f16",
            GgmlType::BF16 => "gemv_bf16",
            GgmlType::Q8_0 => "gemv_q8_0",
            GgmlType::Q4K => "gemv_q4_k",
            GgmlType::Q5K => "gemv_q5_k",
            GgmlType::Q6K => "gemv_q6_k",
            GgmlType::IQ4NL => "gemv_iq4_nl",
            GgmlType::IQ4XS => "gemv_iq4_xs",
            t => return Err(bad(format!("gemv: sem kernel para {}", t.name()))),
        })
    }

    /// `y[0..rows] = W x`. `w`: `rows` linhas de `cols` elementos do tipo `ty` (bytes do GGUF);
    /// `x` (cols f32) e `y` (rows f32) sao ponteiros de dispositivo.
    pub fn gemv(&self, s: &Stream, ty: GgmlType, w: &DevBuf, x: u64, y: u64, rows: usize, cols: usize) -> king_cuda::Result<()> {
        self.run(s, ty, w, 0, x, 0, y, rows, cols, 1, 1)
    }

    /// Especialistas: `w` guarda `n_expert` matrizes `rows x cols` consecutivas ([in, out, n_expert] do GGUF);
    /// `ids` (k i32 em dispositivo, cada um < n_expert) escolhe quais. `y[j*rows + r]` = linha r do
    /// especialista ids[j] vezes x_j, onde x_j = `x` (compartilhado) ou `x + j*cols` f32 se `x_per_expert`.
    pub fn gemv_experts(&self, s: &Stream, ty: GgmlType, w: &DevBuf, n_expert: usize, ids: u64, x: u64, x_per_expert: bool,
                        y: u64, rows: usize, cols: usize, k: usize) -> king_cuda::Result<()> {
        self.run(s, ty, w, ids, x, if x_per_expert { cols as i64 } else { 0 }, y, rows, cols, k, n_expert)
    }

    fn run(&self, s: &Stream, ty: GgmlType, w: &DevBuf, ids: u64, x: u64, x_stride: i64, y: u64,
           rows: usize, cols: usize, k: usize, n_expert: usize) -> king_cuda::Result<()> {
        if cols % ty.block_size() != 0 {
            return Err(bad(format!("gemv {ty:?}: cols {cols} nao e multiplo do bloco {}", ty.block_size())));
        }
        let row_bytes = ty.row_bytes(cols);
        if w.bytes < n_expert * rows * row_bytes {
            return Err(bad(format!("gemv {ty:?}: peso tem {} bytes, precisa de {}", w.bytes, n_expert * rows * row_bytes)));
        }
        let mut x = x;
        if let Some((f, scratch)) = &self.q8 {
            if !matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                let n = if x_stride != 0 { k * cols } else { cols };
                if n > 16384 { return Err(bad(format!("q8_1: {n} elementos > scratch"))); }
                let (mut src, mut dst, mut nn) = (x, scratch.ptr, n as i32);
                // SAFETY: q8_1_fake(const float*, float*, int)
                unsafe { s.launch(*f, Launch { grid: ((n / 32).div_ceil(8) as u32, 1, 1), block: (256, 1, 1), smem: 0 }, &mut [arg!(src), arg!(dst), arg!(nn)])?; }
                x = scratch.ptr;
            }
        }
        let (mut wp, mut ids, mut y) = (w.ptr, ids, y);
        let (mut xs, mut rows_, mut cols_, mut rb) = (x_stride, rows as i32, cols as i32, row_bytes as i64);
        let cfg = Launch { grid: (rows.div_ceil(4) as u32, k as u32, 1), block: (128, 1, 1), smem: 0 };
        // SAFETY: assinatura de gemv_* em gemv.cu: (w, ids, x, x_stride, y, rows, cols, row_bytes).
        unsafe {
            s.launch(self.func(ty)?, cfg, &mut [arg!(wp), arg!(ids), arg!(x), arg!(xs), arg!(y), arg!(rows_), arg!(cols_), arg!(rb)])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compare, download, golden, test_model, upload};
    use king_cuda::Device;
    use king_gguf::Gguf;

    fn rand_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) * 2.0 - 1.0 }).collect()
    }

    fn open() -> Option<Gguf> {
        Some(Gguf::open(test_model()?).expect("gguf"))
    }

    struct Ctx { g: Gemv, s: Stream, _dev: Device } // ordem = ordem de drop: o contexto morre por ultimo
    fn ctx() -> Ctx { { let d = Device::new().unwrap(); Ctx { g: Gemv::new().unwrap(), s: Stream::new().unwrap(), _dev: d } } }

    /// Maior erro absoluto relativo a max|ref|.
    fn rel(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
    }

    /// `rows` linhas a partir de `row0` do tensor 2-D `name`, contra `dot_row` em f64.
    fn real(name: &str, row0: usize, rows: usize) {
        let Some(gg) = open() else { return };
        let t = gg.tensor(name).unwrap_or_else(|| panic!("{name} ausente"));
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let cols = t.info.shape[0] as usize;
        let rb = ty.row_bytes(cols);
        let bytes = &t.data[row0 * rb..(row0 + rows) * rb];
        let x = rand_vec(cols, 7);
        let c = ctx();
        let (dw, dx, dy) = (upload(&c.s, bytes).unwrap(), upload(&c.s, &x).unwrap(), DevBuf::new(rows * 4).unwrap());
        c.g.gemv(&c.s, ty, &dw, dx.ptr, dy.ptr, rows, cols).unwrap();
        let got = download(&c.s, &dy, rows).unwrap();
        let want: Vec<f32> = (0..rows).map(|r| king_quant::dot_row(ty, &bytes[r * rb..(r + 1) * rb], &x).unwrap()).collect();
        let (mx, cos) = compare(&got, &want);
        let e = rel(&got, &want);
        eprintln!("{name:40} {ty:?} {rows}x{cols}: max-abs {mx:.3e} rel(max|ref|) {e:.2e} cos {cos:.9}");
        assert!(e <= 1e-5, "{name}: rel {e}");
    }

    #[test] fn fmt_q5k() { real("blk.0.attn_qkv_gate.weight", 0, 512); }
    #[test] fn fmt_q8_0() { real("blk.0.ssm_out.weight", 0, 512); }
    #[test] fn fmt_q6k() { real("output.weight", 100_000, 512); }
    #[test] fn fmt_bf16() { real("blk.3.indexer.q_proj.weight", 0, 256); }
    #[test] fn fmt_f32() { real("blk.0.ffn_gate_inp.weight", 0, 256); }
    #[test] fn fmt_f16() { real("blk.1.ple_conv1d.weight", 0, 64); }
    #[test] fn fmt_iq4nl() { real("per_layer_token_embd.weight", 5, 64); }

    /// Tensor de especialistas: sobe os `picked` (nessa ordem) e roda com `ids` posicoes nessa lista.
    fn experts(name: &str, picked: &[usize], ids: &[i32], per_expert_x: bool) {
        let Some(gg) = open() else { return };
        let t = gg.tensor(name).unwrap();
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let (cols, rows) = (t.info.shape[0] as usize, t.info.shape[1] as usize);
        let eb = rows * ty.row_bytes(cols);
        let mut bytes = Vec::new();
        for &e in picked { bytes.extend_from_slice(&t.data[e * eb..(e + 1) * eb]); }
        let k = ids.len();
        let x = rand_vec(cols * if per_expert_x { k } else { 1 }, 11);
        let c = ctx();
        let (dw, dx, di, dy) = (upload(&c.s, &bytes).unwrap(), upload(&c.s, &x).unwrap(), upload(&c.s, ids).unwrap(), DevBuf::new(k * rows * 4).unwrap());
        c.g.gemv_experts(&c.s, ty, &dw, picked.len(), di.ptr, dx.ptr, per_expert_x, dy.ptr, rows, cols, k).unwrap();
        let got = download(&c.s, &dy, k * rows).unwrap();
        let rb = ty.row_bytes(cols);
        let mut want = Vec::new();
        for (j, &id) in ids.iter().enumerate() {
            let xj = if per_expert_x { &x[j * cols..(j + 1) * cols] } else { &x[..] };
            let m = &bytes[id as usize * eb..];
            for r in 0..rows { want.push(king_quant::dot_row(ty, &m[r * rb..(r + 1) * rb], xj).unwrap()); }
        }
        let (mx, cos) = compare(&got, &want);
        let e = rel(&got, &want);
        eprintln!("{name:40} {ty:?} k={k} {rows}x{cols}: max-abs {mx:.3e} rel {e:.2e} cos {cos:.9}");
        assert!(e <= 1e-5, "{name}: rel {e}");
    }

    #[test] fn experts_iq4xs_shared_x() { experts("blk.0.ffn_gate_exps.weight", &[255, 0, 17], &[2, 0, 1, 2], false); }
    #[test] fn experts_q4k_x_per_expert() { experts("blk.0.ffn_down_exps.weight", &[3, 200, 9], &[1, 2, 0, 1], true); }

    #[test]
    fn bad_shapes_are_errors() {
        let c = ctx();
        let w = DevBuf::new(1024).unwrap();
        assert!(c.g.gemv(&c.s, GgmlType::Q4K, &w, w.ptr, w.ptr, 1, 100).is_err()); // cols nao multiplo de 256
        assert!(c.g.gemv(&c.s, GgmlType::Q4K, &w, w.ptr, w.ptr, 100, 256).is_err()); // peso pequeno
    }

    // ---- golden (step_0, 1 token) ----

    fn g(name: &str) -> Option<Vec<f32>> {
        let a = golden("step_0", name);
        if a.is_none() { eprintln!("SKIP: sem golden {name}"); }
        a.map(|a| a.data)
    }

    /// Roda `ty`/`bytes` (rows x x.len()) e compara com `want`.
    fn vs_golden(label: &str, ty: GgmlType, bytes: &[u8], x: &[f32], want: &[f32]) {
        let rows = want.len();
        let c = ctx();
        let (dw, dx, dy) = (upload(&c.s, bytes).unwrap(), upload(&c.s, x).unwrap(), DevBuf::new(rows * 4).unwrap());
        c.g.gemv(&c.s, ty, &dw, dx.ptr, dy.ptr, rows, x.len()).unwrap();
        let got = download(&c.s, &dy, rows).unwrap();
        let (mx, cos) = compare(&got, want);
        eprintln!("GOLDEN {label:28} {ty:?} {rows}: cos {cos:.9} max-abs {mx:.3e} rel(max|ref|) {:.2e}", rel(&got, want));
        assert!(cos > 0.9999, "{label}: cos {cos}");
    }

    #[test]
    fn golden_qkvz_and_router() {
        let Some(gg) = open() else { return };
        let (Some(x), Some(want)) = (g("hc_mixed-0"), g("linear_attn_qkvz-0")) else { return };
        let t = gg.tensor("blk.0.attn_qkv_gate.weight").unwrap();
        assert_eq!(x.len(), 2048);
        vs_golden("linear_attn_qkvz-0", ty_from_gguf(t.info.ty).unwrap(), t.data, &x, &want);
        // router: entrada = mix do ramo FFN (segunda emissao de hc_mixed)
        let (Some(f), Some(want)) = (g("hc_mixed-0#2"), g("ffn_moe_logits-0")) else { return };
        let t = gg.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        vs_golden("ffn_moe_logits-0", ty_from_gguf(t.info.ty).unwrap(), t.data, &f, &want);
    }

    #[test]
    fn golden_experts() {
        let Some(gg) = open() else { return };
        let (Some(f), Some(topk), Some(gate), Some(up), Some(down)) =
            (g("hc_mixed-0#2"), g("ffn_moe_topk-0"), g("ffn_moe_gate-0"), g("ffn_moe_up-0"), g("ffn_moe_down-0")) else { return };
        let ids: Vec<i32> = topk.iter().map(|&v| v as i32).collect();
        let k = ids.len();
        eprintln!("topk {ids:?}");
        let pack = |name: &str| {
            let t = gg.tensor(name).unwrap();
            let ty = ty_from_gguf(t.info.ty).unwrap();
            let (cols, rows) = (t.info.shape[0] as usize, t.info.shape[1] as usize);
            let eb = rows * ty.row_bytes(cols);
            let mut b = Vec::new();
            for &e in &ids { b.extend_from_slice(&t.data[e as usize * eb..(e as usize + 1) * eb]); }
            (ty, rows, cols, b)
        };
        let local: Vec<i32> = (0..k as i32).collect(); // ids remapeados para a posicao em `pack`
        let c = ctx();
        let di = upload(&c.s, &local).unwrap();
        let df = upload(&c.s, &f).unwrap();
        let mut ys = Vec::new();
        for (name, want) in [("blk.0.ffn_gate_exps.weight", &gate), ("blk.0.ffn_up_exps.weight", &up)] {
            let (ty, rows, cols, b) = pack(name);
            let (dw, dy) = (upload(&c.s, &b).unwrap(), DevBuf::new(k * rows * 4).unwrap());
            c.g.gemv_experts(&c.s, ty, &dw, k, di.ptr, df.ptr, false, dy.ptr, rows, cols, k).unwrap();
            let got = download(&c.s, &dy, k * rows).unwrap();
            let (mx, cos) = compare(&got, want);
            eprintln!("GOLDEN {name:28} {ty:?} k={k}: cos {cos:.9} max-abs {mx:.3e} rel {:.2e}", rel(&got, want));
            assert!(cos > 0.9999);
            ys.push(got);
        }
        // down: x_j = silu(gate_j) * up_j (do proprio golden, para isolar o gemv)
        let h: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        let (ty, rows, cols, b) = pack("blk.0.ffn_down_exps.weight");
        let (dw, dh, dy) = (upload(&c.s, &b).unwrap(), upload(&c.s, &h).unwrap(), DevBuf::new(k * rows * 4).unwrap());
        c.g.gemv_experts(&c.s, ty, &dw, k, di.ptr, dh.ptr, true, dy.ptr, rows, cols, k).unwrap();
        let got = download(&c.s, &dy, k * rows).unwrap();
        let (mx, cos) = compare(&got, &down);
        eprintln!("GOLDEN {:28} {ty:?} k={k}: cos {cos:.9} max-abs {mx:.3e} rel {:.2e}", "ffn_moe_down-0", rel(&got, &down));
        assert!(cos > 0.9999);
    }

    #[test]
    fn golden_output_head() {
        let Some(gg) = open() else { return };
        let (Some(x), Some(want)) = (g("result_norm"), g("result_output")) else { return };
        let t = gg.tensor("output.weight").unwrap();
        let ty = ty_from_gguf(t.info.ty).unwrap();
        let used = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok()).unwrap_or(u32::MAX);
        if used <= 22600 {
            vs_golden("result_output (full head)", ty, t.data, &x, &want);
        } else {
            eprintln!("GPU em {used} MiB: so um slice do output head");
            let n = 20_000;
            let rb = ty.row_bytes(x.len());
            vs_golden("result_output[..20000]", ty, &t.data[..n * rb], &x, &want[..n]);
        }
    }
}
