//! Forward do qwen4exp. Base comum: referencia (`golden`), comparacao e upload de pesos.
pub mod npy;
pub mod gemv;
pub mod gdn;
pub mod attn;
pub mod hc_moe;
pub mod ple;
pub mod forward;
pub mod gemv_fast;
pub mod mk;
pub mod mmq;

use king_cuda::{DevBuf, Stream};

/// Modelo usado em todos os testes.
pub const MODEL: &str = "E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
/// Dump do llama.cpp (tools/golden): prompt de 55 tokens, KV f16, passos `step_prompt`, `step_0`, `step_1`.
pub const GOLDEN: &str = "E:/DEV/King/golden/ref64";

/// Tensor da referencia, ex. `golden("step_0", "hc_mixed-0")`. `None` se o dump nao existe (teste pula).
pub fn golden(step: &str, name: &str) -> Option<npy::Array> {
    let p = format!("{GOLDEN}/{step}/{name}.npy");
    std::path::Path::new(&p).exists().then(|| npy::read(&p).unwrap_or_else(|e| panic!("{p}: {e}")))
}

/// (erro absoluto maximo, cosseno) entre duas sequencias do mesmo tamanho.
pub fn compare(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len(), "tamanhos diferentes");
    let (mut m, mut ab, mut aa, mut bb) = (0f32, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        m = m.max((x - y).abs());
        ab += x as f64 * y as f64; aa += x as f64 * x as f64; bb += y as f64 * y as f64;
    }
    let cos = if aa == 0.0 && bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt()) };
    (m, cos)
}

/// Copia bytes (peso quantizado como esta no GGUF, ou ativacao) para a GPU.
pub fn upload<T: Copy>(s: &Stream, data: &[T]) -> king_cuda::Result<DevBuf> {
    let b = DevBuf::new(std::mem::size_of_val(data).max(1))?;
    s.copy_htod(&b, data)?;
    Ok(b)
}

/// Le `n` f32 de volta da GPU (sincroniza o stream).
pub fn download(s: &Stream, b: &DevBuf, n: usize) -> king_cuda::Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    s.copy_dtoh(&mut v, b)?;
    s.sync()?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compare_basics() {
        let (m, c) = super::compare(&[1.0, 2.0], &[1.0, 2.5]);
        assert_eq!(m, 0.5);
        assert!(c > 0.99 && c < 1.0);
        assert_eq!(super::compare(&[0.0], &[0.0]).1, 1.0);
    }

    #[test]
    fn golden_is_readable() {
        let Some(a) = super::golden("step_0", "result_output") else { eprintln!("SKIP: sem golden"); return };
        assert_eq!(a.shape, vec![248320]);
        assert!(a.data.iter().all(|x| x.is_finite()));
    }
}
