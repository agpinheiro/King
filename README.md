# King

Runner Rust + CUDA para Qwen4-35B-A3B numa RTX 3090 (o nome vem do King de One Punch Man e do
seu "King Engine"). Binário: `king` (`cargo run --release --example king`). Motor de decode:
**King Engine** = S6, intermediário local (`QR_MK=2`); o CUDA graph segue padrão.
Plano em `PLAN.md`, regras em `CLAUDE.md`, forward em `docs/qwen4exp-forward.md`.

| caminho | o que é |
|---|---|
| `crates/king-gguf` | leitura do GGUF (2 shards, mmap), hparams do `qwen4exp` |
| `crates/king-quant` | dequant de referência na CPU (IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32) |
| `crates/king-tok` | tokenizer BPE a partir do GGUF |
| `crates/king-cuda` | contexto CUDA, `build.rs` que compila `kernels/*.cu` em cubin `sm_86` |
| `tools/bwtest` | régua de banda (884 GB/s) e custo de sincronização |
| `tools/golden` | dump de tensores intermediários do llama.cpp (referência) |
