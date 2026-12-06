# King

Runner Rust + CUDA para Qwen4-35B-A3B (`qwen4exp`) numa RTX 3090, batch 1. Binário `king`;
motor **King Engine** = S6 (`kernels/s6.cu`, `forward/fast/s6.rs`), o padrão; `QR_MK=0` usa o CUDA graph
(`forward/fast.rs`), que também é a volta automática numa GPU com menos de 65 SMs (`s6::NSM_MIN`; o King Engine usa
um bloco por SM do dispositivo, `QR_S6_NSM=n` força n). Variáveis de
ambiente mantêm o prefixo `QR_`. Plano e metas em
`PLAN.md`; o forward passo a passo em `docs/qwen4exp-forward.md`.

Requisitos: overhead baixíssimo e **≥840 GB/s efetivos no decode** (95% do teto real de 884 GB/s
medido em `tools/bwtest`, não dos 936 nominais).

## Estilo

Segue `E:\DEV\ponytail\AGENTS.md`: a menor mudança completa, sem abstração antes da hora, um teste
pequeno para toda lógica não trivial. Um crate só até doer. Nunca cortar validação de formato do
GGUF nem checagem de erro CUDA.

## Máquina e build

- RTX 3090 (sm_86, 82 SMs, L2 6 MiB), Windows 11, WDDM. Desktop ocupa ~1,6 GiB de VRAM.
- nvcc: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe` (o 12.8 também
  está no PATH — use o 13.2 explícito). Precisa do ambiente do MSVC
  (`...\VC\Auxiliary\Build\vcvars64.bat`) e de `-std=c++17 -Xcompiler /Zc:preprocessor` quando
  incluir headers do CCCL (cooperative_groups etc.).
- Rust stable 1.100, MSVC.
- Linux: testar no WSL2 (Ubuntu 22.04, gcc 11, CUDA 13.2 em `/usr/local/cuda`, rustup no usuário). Clonar para o disco
  do Linux (`git clone -b <branch> /mnt/e/DEV/King ~/King`; compilar em `/mnt/e` é lento) e o modelo em `~/models` (o
  mmap via `/mnt/e` custa ~1 ms por página fria). A GPU e a VRAM são as mesmas do Windows: o mesmo lock
  (`KING_GPU_LOCK=/mnt/e/DEV/King/logs/gpu.lock tools/gpulock.sh ...`) e as mesmas regras abaixo.
- Modelo: `E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (+ `-00002`, a tabela PLE).
- Referência: llama.cpp em `E:\DEV\turboquant\llama.cpp`, `build/bin/Release/`.

## Regras de execução (a máquina já travou por VRAM)

- O `llama-server` do usuário (`E:\DEV\turboquant\server-qwen4-35b3.bat`) costuma estar no ar
  ocupando ~22 GiB. **Teste que carrega o modelo exige pará-lo — pergunte antes.**
- `nvidia-smi` antes de carregar; deixe ≥1,5 GiB livres. O modo de falha não é OOM: o WDDM pagina
  VRAM para a RAM e a máquina engasga sem erro nenhum.
- Microbenchmarks que rodam ao lado do server: buffer ≤ 640 MiB.
- Nenhum kernel pode passar de ~2 s (TDR do Windows reseta o driver): prefill em chunks.
- Saída de testes longos para arquivo em `logs/`; conferir o tamanho depois.
