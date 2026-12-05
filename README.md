# QwenRunner

Runner Rust + CUDA para Qwen4-35B-A3B numa RTX 3090. Plano em `PLAN.md`, regras em `CLAUDE.md`,
forward em `docs/qwen4exp-forward.md`.

| caminho | o que é |
|---|---|
| `crates/qr-gguf` | leitura do GGUF (2 shards, mmap), hparams do `qwen4exp` |
| `crates/qr-quant` | dequant de referência na CPU (IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32) |
| `crates/qr-tok` | tokenizer BPE a partir do GGUF |
| `crates/qr-cuda` | contexto CUDA, `build.rs` que compila `kernels/*.cu` em cubin `sm_86` |
| `tools/bwtest` | régua de banda (884 GB/s) e custo de sincronização |
| `tools/golden` | dump de tensores intermediários do llama.cpp (referência) |
