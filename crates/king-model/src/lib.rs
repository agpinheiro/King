//! Forward do qwen4exp. Base comum: referencia (`golden`), comparacao e upload de pesos.
pub mod npy;
pub mod gemv;
pub mod gdn;
pub mod attn;
pub mod hc_moe;
pub mod ple;
pub mod forward;
pub mod gemv_fast;
pub mod vdense;
pub mod mmq;
pub mod vmoe;
pub mod sampler;
pub mod spec;
pub mod dflash;
pub mod spec_df;
pub mod vision;
pub mod v0e;
pub mod muse;
pub mod muse_df;
pub mod muse_spec;

use king_cuda::{DevBuf, Stream};

/// Folga minima de VRAM, em bytes: `KING_MIN_FREE_MIB` (padrao 1536). Abaixo dela o WDDM pagina VRAM para a RAM e o
/// Windows engasga; vale para o King Engine, o DFlash2 e o pre-voo / encolhimento do `king-server`. Lida uma vez.
pub fn min_free() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("KING_MIN_FREE_MIB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1536) << 20)
}

/// Primeiro shard do GGUF para testes e exemplos, de `KING_MODEL`. `None` (com o motivo no stderr) se a variavel nao
/// esta definida ou o arquivo nao existe: o teste pula.
pub fn test_model() -> Option<String> {
    match std::env::var("KING_MODEL") {
        Ok(p) if std::path::Path::new(&p).exists() => Some(p),
        Ok(p) => { eprintln!("SKIP: KING_MODEL={p} nao existe"); None }
        Err(_) => { eprintln!("SKIP: KING_MODEL nao definido (caminho do primeiro shard do GGUF)"); None }
    }
}

/// Um dump do llama.cpp (tools/golden) sob `KING_GOLDEN`, o diretorio com `ref64`, `dec160`, `dec8`... `None` se a variavel
/// nao esta definida ou o dump nao existe: o teste pula.
pub fn golden_dir(name: &str) -> Option<String> {
    let Ok(root) = std::env::var("KING_GOLDEN") else { eprintln!("SKIP: KING_GOLDEN nao definido (diretorio dos dumps do tools/golden)"); return None };
    let d = format!("{root}/{name}");
    std::path::Path::new(&d).is_dir().then_some(d)
}

/// Tensor da referencia `ref64` (prompt de 55 tokens, KV f16, passos `step_prompt`, `step_0`, `step_1`), ex.
/// `golden("step_0", "hc_mixed-0")`. `None` se o dump nao existe (teste pula).
pub fn golden(step: &str, name: &str) -> Option<npy::Array> {
    let p = format!("{}/{step}/{name}.npy", golden_dir("ref64")?);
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
