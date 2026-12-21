**English** · [Português](README.pt-BR.md)

<div align="center">

<img src="docs/king-engine.gif" alt="King Engine" width="498">

# King

**Qwen4-35B-A3B decode at ~197 tokens/s on a single RTX 3090; with speculative decoding, 190–255 t/s writing
code and ~475 t/s editing.**
**Muse Glimmer 1.5 30B (dense): 47.5 t/s decode and up to 218 t/s with speculative decoding, ahead of llama.cpp on the
same card ([numbers](#muse-glimmer-numbers)).**
A runner of its own in Rust + CUDA, with no C++ runtime in the middle and no binding crate.

</div>

The name comes from King in *One Punch Man*: the "King Engine" is the sound his heart makes, which
everyone mistakes for power. Here the engine is real.

King runs exactly two models: **Qwen4-35B-A3B** (the main one; the numbers are for it, except where the Muse Glimmer is named) and
**[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)** (dense, server only). It is not a generic GGUF runner: any other
architecture is refused at load (see [Usage](#usage)).

## Quick start

### With the installer (easiest)

You need an RTX 3090 (24 GB), the NVIDIA driver 580 or newer, 32 GB of RAM and ~33 GB of disk for the models. No CUDA
Toolkit, Rust or compiler.

**1. Install.** The installer checks the driver, downloads the latest [release](https://github.com/agpinheiro/King/releases)
and verifies its SHA256. With `-Models` / `--models` it also downloads the model and the drafter (33 GB; needs `hf`:
`pip install -U huggingface_hub`).

```powershell
# Windows (PowerShell): installs to %LOCALAPPDATA%\King, with the models
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1))) -Models
# another folder
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1))) -Dir D:\King -Models
```

```sh
# Linux or WSL2 (glibc 2.35+, e.g. Ubuntu 22.04): installs to ~/king, with the models
curl -fsSL https://raw.githubusercontent.com/agpinheiro/King/main/install.sh | sh -s -- --models
```

**2. Start.** `king.bat` in the install folder (Windows; a double-click works) or `~/king/king.sh` (Linux). Startup
takes ~2 min.

**3. Use.** Open `http://127.0.0.1:8090/`. Claude Code and OpenAI clients point at the same address (see
[Server](#server)).

Already have the model? Install without `-Models` / `--models` and set `KING_MODEL` (and, for speculative decoding,
`KING_SPEC=1` and `KING_DFLASH2`) in the `.env` of the install folder. The installer writes `.env` only on the first
install: running it again updates the binaries and keeps your settings.

### From source

**Requirements**

| | |
|---|---|
| GPU | RTX 3090 (24 GB, `sm_86`). The King Engine needs ≥ 65 SMs and speculative decoding needs the 3090's 82 |
| Driver | Recent NVIDIA, with CUDA 13 support |
| [CUDA Toolkit 13.2](https://developer.nvidia.com/cuda-downloads) | `build.rs` calls `nvcc` |
| [Rust stable](https://rustup.rs) | via rustup |
| C++ compiler | Windows: [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (MSVC); Linux: `gcc` |
| RAM | 32 GB (the model's PLE table, 10.7 GiB, stays on the host) |
| Disk | ~33 GB for the models (+17.6 GB with the Muse Glimmer) |

**Models** (Hugging Face):

- [unsloth/Qwen4-35B-A3B-GGUF, `UD-IQ4_XS` folder](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS):
  both shards, 32 GB. It is the only supported Qwen4 file (see [Usage](#usage)).
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the drafter, 754 MB.
  Optional, for speculative decoding. The weights declare no license; King does not redistribute them.
- [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF): `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (15.7 GB) and its drafter
  `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB). Only for the second model, the
  [Muse Glimmer](#muse-glimmer-15-30b); the installer does not download them.

**Steps**

```sh
git clone https://github.com/agpinheiro/King && cd King

# models (pip install -U huggingface_hub)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# configuration: copy the example and adjust it in .env
#   KING_MODEL=models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#   KING_CTX (32768 in the example; with KV q4_0 much more fits, see Long context)
#   for speculative: KING_SPEC=1 and KING_DFLASH2=models/Qwen4-35B-A3B-Dflash2
cp .env.example .env

# the first build takes ~10 min (CUDA kernels)
cargo build --release -p king-server
target/release/king-server
```

The web UI opens at `http://127.0.0.1:8090/`, and the API speaks OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`),
so Claude Code and OpenAI clients point straight at it (see [Server](#server)). Startup takes ~2 min (the
PLE table goes into the page cache) and it refuses to load without 1.5 GiB of free VRAM (`KING_MIN_FREE_MIB` changes that headroom).

## Numbers

Batch 1, greedy decode, 300 tokens, model `Qwen4-35B-A3B-UD-IQ4_XS` (2,640 MiB of weights read per
token), RTX 3090 with the Windows desktop on the same card.

| engine | ms/token | t/s | effective bandwidth |
|---|---|---|---|
| llama.cpp (`llama-server`, no MTP) | ~9.0 | ~110 | ~37 % |
| llama.cpp + MTP n=2 | — | 121–143 | — |
| King, CUDA graph (`QR_MK=0`) | 6.52 | 153 | 48 % |
| **King Engine** (default) | **5.09** | **197** | **62 %** |

Side by side in the same session (2026-12-05, ctx 4096, 300 tokens, t/s; llama.cpp with KV q4_0 and the average
of two runs, King with KV f16):

| prompt | llama.cpp | llama.cpp + MTP n=2 | draft acceptance | **King Engine** |
|---|---|---|---|---|
| prose | 107.0 | 120.7 | 52 % | **181.2** |
| code | 106.5 | 136.2 | 62 % | **195.2** |
| list | 107.0 | 143.3 | 70 % | **195.2** |

Bandwidth is measured against the card's real read ceiling, **884 GB/s** (`tools/bwtest`), and not against
the nominal 936 GB/s.

Long context (median ms/token, King Engine × graph):

| context | 4k | 8k | 11k | 15.6k | 31k |
|---|---|---|---|---|---|
| King Engine | 5.56 | 6.23 | 6.01 | 6.22 | 7.3–7.5 |
| graph | 10.57 | 14.65 | 17.72 | — | — |

Batched prefill (int8 MMQ and tensor-core flash-attention ported from llama.cpp, chunked GDN ported from QEngine;
t/s, KV q4_0, 2026-12-13, `king --pfbench`, average of two runs; details in [`docs/prefill-chunks.md`](docs/prefill-chunks.md)
and [`docs/fase-v/p-prefill.md`](docs/fase-v/p-prefill.md)):

| prompt | King, block 4096 | King, block 2048 | King, block 1024 | King on 2026-12-08 (block 2048) | llama.cpp (`llama-bench -lm none`, 2026-12-06) |
|---|---|---|---|---|---|
| 512 | 3837 | 3816 | 3837 | 3643 | 3958 |
| 4096 | **5460** | 5344 | 4865 | 4658 | 3927 |
| 16k | **5324** | 5142 | 4663 | 4452 | — |
| 32k | **5153** | 4942 | 4503 | 4193 | 3391 |
| session: 16k in the cache + 8k new | **5021** | 4899 | 4445 | 4124 | — |

`king-server` uses the 4096 block when VRAM allows, lending the workspace the King Engine's per-column copies if
needed, and otherwise falls to 2048 or 1024 (see [Long context](#long-context)). With DFlash2 loaded, a 29k prompt goes in
at ~5,000 t/s.

A 96k-token prompt goes in in 70 s, and the recall of the first page stays correct. With `king-server` at
ctx 262144 (KV q4_0, everything on), 249,334 tokens of *War and Peace* go in in 166.6 s (1497 t/s), decode at that
depth does 121 t/s (8.2 ms/token), and the answer gets right where the narrative begins (Saint Petersburg, the soirée of
Anna Pavlovna Scherer), ~249k tokens back.

Quality: PPL (ctx 4096) of 4.4626 on the King Engine int8 and 4.4818 on the graph. Against llama.cpp, the
mean KLD is 0.009, the same floor llama.cpp has between its own batched run and batch 1.

### Speculative decoding

King verifies up to 8 draft tokens in a single call and accepts the longest prefix equal to what the normal step would
give. Up to 4 columns (3 from 8k of context, 2 from 16k) the verification runs in the King Engine and the output is the same,
token by token, in greedy and in sampling (same seed). Wider verifications run outside it, on multi-column kernels in one
CUDA graph per width ([`docs/fase-v/`](docs/fase-v/)): faster, but with int8 arithmetic of their own, so the token can change
on a near-tie of the argmax (`QR_VERIFY_EXACT=1` keeps everything identical to the normal step). There are two drafters:
context search (lookup, host only) and the [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter
(5 layers in int8 and a short-list head, ~1.0 ms per draft; [details](docs/dflash2-aceitacao.md)). At each
step the policy chooses the source, the size of the DFlash2 draft (3, 5 or 7 tokens, by recent acceptance) and
how many tokens to verify (0 to 7) by the drafter's confidence in each token. It applies at any position, with KV f16 or q4_0.

`king --spec` (2026-12-13, KV q4_0, ctx 32768, greedy, 800 tokens, average of two runs; the text leaves the normal step's
at a near-tie, between tokens 32 and 292):

| prompt | context | normal step | speculative |
|---|---|---|---|
| new code (Python) | 3.3k | 178.7 t/s | **251.8 t/s** (1.41×) |
| new code (Rust) | 11.6k | 171.5 t/s | 192.6 t/s (1.12×) |
| short chat | 26 tokens | 197.4 t/s¹ | **218.6 t/s** (1.11×) |

¹ one run; in the other the normal step had a stall (77.8 t/s).

Real session on `king-server` (2026-12-07, KV q4_0, ctx 131072, T 0.8, reasoning off, the context growing from one
request to the next):

| request | context | tokens generated | t/s | where it comes from |
|---|---|---|---|---|
| new code | 2.5k | 8,107 | **243** | DFlash2 accepts 91 %, 3.55 tokens per verification |
| new code | 10.6k | 6,755 | **231** | DFlash2 accepts 92 %, 3.52 tokens per verification |
| edit | 17k | 6,844 | **304** | lookup: 6.7 tokens per verification |
| text | 24k | 760 | 160 | DFlash2 accepts 70 %; ties with the normal step |
| short chat | < 2.4k | 2,407 | 199 | almost all below position 2048, where there was no speculation with q4_0 yet (now there is: table above) |

Test prompts at ~29k of context (`tools/spec/srv.sh`, 1500 tokens, greedy, 2026-12-13; the normal step does ~177 t/s there):

| task | t/s |
|---|---|
| edit a file that is in the context | **475** (340–360 on 2026-12-08) |
| new code, reasoning off / high | **253** / 231 (224 / 218) |
| explanation, reasoning off / high | 192 / 210 (192 / 212) |

On code DFlash2 gets almost every draft right; with drafts of up to 7 tokens, what limits it now is the cost of
verification. Cost of a verification of T columns, in ms (`king --vcheck`, KV q4_0; * = outside the King Engine):

| | T = 1 | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|---|
| deep context (29k), 2026-12-13 | 5.41 | 9.00 | 11.15* | 11.09* | 15.39* | **13.32*** |
| deep context, 2026-12-08 (all in the King Engine) | 5.40 | 8.94 | 10.75 | 12.50 | 16.11 | 19.34 |
| short context, 2026-12-13 | 4.84 | 8.63 | 9.58 | 10.79 | 14.46* | **13.29*** |
| short context, 2026-12-08 (all in the King Engine) | 4.80 | 8.01 | 9.34 | 10.45 | 13.20 | 15.56 |

Outside the King Engine, the argmax swaps on 2–3 % of the positions against the normal step with short context and on
4–6 % at 29k, mostly on near-ties; with a logit gap of 0.5 or more, under 1 % and ~2 %.

The history of the phases and profiles is in [`docs/mtp-plan.md`](docs/mtp-plan.md). The studies of the competitors are in
[`docs/qengine-estudo.md`](docs/qengine-estudo.md) and [`docs/llamampere-estudo.md`](docs/llamampere-estudo.md).

### Muse Glimmer numbers

The second model, [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) (dense, `UD-IQ4_XS`, ~14.3 GiB of weights read per
token), on `king-server`: RTX 3090, batch 1, greedy, December 2026, against llama.cpp on the same card.

| | King | llama.cpp |
|---|---:|---:|
| decode, short context | **47.5 t/s** (21.1 ms/token, ~82 % of 884 GB/s) | 43.9 t/s (~76 %) |
| prefill 512 / 4096 / 12000 tokens | 1528 / 1460 / 1392 t/s | 1514 / 1448 / 1404 t/s |
| DFlash2 speculative: code / chat / prose / JSON | **131 / 80 / 63 / 218 t/s** | 119 / 71 / 57 / 154 t/s |

Prefill is a tie (both run int8 MMQ on the tensor cores). In decode and speculative decoding the gain comes from the
16-row weight layout, from running the verification and the drafter in CUDA graphs and, in speculative decoding, from the
adaptive draft (verify only as many drafts as the drafter's confidence pays for) ([`docs/muse-glimmer.md`](docs/muse-glimmer.md)).

## The King Engine

> Intermediate data stays close to whoever will consume it.

In a batch 1 decode the GPU spends more time waiting between kernels than reading weights. One token of this
model has about 400 dependent boundaries (norm, router, top-k, experts, HC mixing...). Even the cheapest
barrier costs ~0.63 µs, and after each one the memory takes ~1 µs to fill
up again. A kernel graph, however fused, stalls around 85 %.

The King Engine (`kernels/s6.cu`, `forward/fast/s6.rs`) runs **one launch per token**:

- **64 owner SMs + the auxiliary ones** (18 on the 3090; all the leftover SMs on another card). Whoever produces a row of the output is whoever consumes the corresponding
  column in the next step, on the same SM, so the intermediate never leaves the chip.
- **Reductions in L2:** `red.global.add` plus a counter, instead of a grid barrier.
- **Lookahead with `cp.async`** into shared memory and compact top-k of the experts.
- The experts' *down* projection is read **by columns, in place**, from the row layout.
  Copying everything would cost 6.4 GiB; only the Q8_0 columns are copied (560 MiB).
- The input vector becomes int8 on the Q8_0 rows and the product uses `dp4a` (default; `QR_S6_X8R=0` goes back to f32).
- Above 2048 positions attention becomes flash-decoding per kv head: 32 SMs per head, partials
  (m, z, o) in L2.
- **Triaged head** (`kernels/head4.cuh`, `forward/fast/s6/head.rs`): instead of reading the 398 MiB of the Q6_K `output.weight`
  per token, a dedicated cooperative kernel, launched right after the token, sweeps a 4-bit plane taken from the
  Q6_K codes themselves (290 MiB) and computes for each row the approximate logit and a provable error bound. Only the
  rows whose bound still reaches the k'-th best are re-evaluated, exact, on the Q6_K (on average ~6 per token in greedy).
  The result is the same, bit-exact: the argmax is that of the full head, and in sampling with `top_k` ≤ 256 (k' = top_k + 1,
  with a 5th bit of 62 MiB to tighten the bound) the re-evaluated logits are identical and the ones outside are worth −inf, so
  the draw gives the same token for the same seed. Without `top_k` (top-p only) or with `repeat_penalty` the step uses the full
  head. The head drops from ~560 to ~390 µs per token (`QR_S6_PROF=1`); in the bench, median of 4.75 ms against 4.89 and
  p95 of 5.06 against 5.6–6.7; on the server, ~203 t/s against ~198 at temp 0 and ~199 against ~196 with top-k 40
  (2026-12-06, same session). It costs 337 MiB of VRAM; `QR_HEAD=full` turns it off.

The bottleneck today is per-warp compute latency, not bandwidth.

## Usage

Requirements: RTX 3090 (`sm_86`; the RTX 5090, `sm_120`, compiles and loads, but was not measured), CUDA 13.2, Rust stable and
Windows 11 with MSVC or Linux with gcc. `build.rs` calls `nvcc` and generates the cubins. The King Engine is the default and uses one cooperative
block per device SM, with a minimum of 65 SMs; on a card with fewer, `king` warns and runs the CUDA graph.

### Download

| file | where | size | |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and `-00002-of-00002.gguf` | [unsloth/Qwen4-35B-A3B-GGUF, `UD-IQ4_XS` folder](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) | 32 GB | required |
| `config.json` and `model.safetensors` of DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 754 MB | optional, for speculative decoding |
| `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 15.7 GB | only for the Muse Glimmer |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 1.9 GB | optional, the Muse Glimmer's drafter |

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) (`pip install -U huggingface_hub`):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir E:/models
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir E:/models/Qwen4-35B-A3B-Dflash2
# Muse Glimmer (optional)
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --local-dir E:/models
```

Then point `KING_MODEL` at the first shard and `KING_DFLASH2` at the DFlash2 folder (`.env`, see
[Server](#server)). The DFlash2 weights declare no license: King does not redistribute them, each person downloads from the
original repository.

**Supported models: exactly two**, picked by the GGUF's `general.architecture`; any other is refused at load.

- **Qwen4-35B-A3B** (`qwen4exp`, the main one): `king`, `king-server` and `king-convert`. Details below.
- **Muse Glimmer 1.5 30B** (`muse-glimmer`, dense): only `king-server` (no images), with Unsloth's
  `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` and the `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` drafter. The load accepts the
  types its GEMV knows and checks shapes and types of every tensor, but was only tested with these two files. See
  [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b).

**Qwen4: only Unsloth's `Qwen4-35B-A3B-UD-IQ4_XS`**, the two shards of the
[`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) folder of
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (32 GB in total:
`-00001-of-00002.gguf`, 20.5 GB, with the weights; `-00002-of-00002.gguf`, 11.5 GB, with the PLE table, which stays on the host).
King is not a generic GGUF runner:

- **King Engine (the default, the numbers above):** it is written for the type layout of this file, tensor by tensor
  (`output.weight` and `hc_up` in Q6_K, `attn_qkv_gate` in Q5_K, q/k/v and `ssm_beta_alpha` in Q8_0, experts gate/up in
  IQ4_XS and down in Q4_K...). With any other quantization, including another "IQ4_XS" or the `UD-Q4_K_XL`, which pick
  other types per layer, the King Engine refuses on the first token with `S6: <tensor> <type>, expected <type>`.
- **CUDA graph (`QR_MK=0`, ~25 % slower):** accepts the types `king-quant` knows (F32, F16, BF16, Q8_0,
  Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS), but was only tested with this file. Q2_K/Q3_K, IQ1/IQ2/IQ3, Q4_0/Q5_0 and MXFP4
  do not run on any path.
- **Other quantizations: convert them with `king-convert`.** It takes any `qwen4exp` GGUF (F32/F16/BF16, Q4_0–Q8_0,
  Q2_K–Q6_K, IQ1–IQ4; not MXFP4) and writes exactly the types the King Engine expects, bit-exact with llama.cpp's
  quantizer: `king-convert IN-00001-of-00002.gguf OUT-00001-of-00002.gguf`. The PLE shard, when identical, becomes a hard
  link. The output always has this file's size (20.5 GB + PLE) and at most the source's quality. Tested from `UD-Q4_K_M`
  (PPL 4.53, the same as `UD-IQ4_XS`) and `UD-Q2_K_XL`; it ships in the release packages. Details and `--imatrix` in
  [`docs/convert.md`](docs/convert.md).

- **Windows:** CUDA 13.2 in the default path and the MSVC build tools (`build.rs` finds `cl.exe` through `vswhere`).
- **Linux** (tested on WSL2, Ubuntu 22.04): NVIDIA driver, `gcc`, CUDA 13.2 in `/usr/local/cuda` (or `QR_NVCC`
  pointing at `nvcc`) and Rust via rustup (`curl -sSf https://sh.rustup.rs | sh -s -- -y`). The link uses the
  toolkit's `libcuda.so` from `lib64/stubs`; at run time the driver's `libcuda.so.1` comes in. The same commands
  below work on both.

```sh
cargo build --release --example king
K=target/release/examples/king

# generate from a prompt (the file may have literal special tokens, such as <|im_start|>)
$K --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --prompt prompt.txt -n 128 --ctx 4096

# with KING_MODEL set, --model can be left out
export KING_MODEL=/path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# decode bench (King Engine; with QR_MK=0, the CUDA graph)
$K --bench 300 --ctx 4096 --prompt prompt.txt

# perplexity over a text file
$K --ppl text.txt --ctx 4096
$K --vcheck 2,3,4,6,8 -n 240 --ctx 4096              # verification of T columns against T = 1: equal bits and V(T)
$K --spec --prompt prompt.txt -n 400 --kv q4_0 --ctx 32768   # speculative decoding (lookup) against greedy T = 1
```

| variable | effect |
|---|---|
| `QR_MK=0` | runs the CUDA graph instead of the King Engine, which is the default |
| `QR_GDN16=1` | GDN state S in f16 in memory (the arithmetic stays in f32): 60 MiB less read and written per token, state snapshot halved, decode +0.5 %; PPL, golden and `--vcheck`/`--spec` (bit-exact) within f32 noise; the `king-server` cache comes out the same as a cold prefill |
| `QR_S6_NSM=n` | the King Engine uses only n SMs (65 ≤ n ≤ the device's): tests the layout of smaller cards |
| `QR_S6_X8R=0` | turns off the int8 input vector on the Q8_0 rows (`dp4a`), on by default |
| `QR_HEAD=full` | turns off the triaged head (gives back 337 MiB of VRAM); the result is the same, only slower |
| `QR_HEAD_Q6=host` | with triage, the Q6_K `output.weight` stays in pinned RAM and the re-evaluation reads it over PCIe (398 MiB less VRAM; the steps with the full head get much slower) |
| `QR_KV=q4_0` | KV cache in q4_0 with Hadamard rotation (the same as `--kv q4_0`) |
| `QR_PREFILL=0` / `QR_MMQ=0` | token-by-token prefill / batched prefill without MMQ |
| `QR_PREFILL_T=n` | columns per prefill block (default 1024, maximum 4096; `king-server` raises it to 4096 or 2048 if the VRAM allows): less VRAM, slower prefill; pins the block |
| `KING_PF_LEND=0` | king-server: without VRAM for the 2048 block, does not lend the workspace the King Engine's per-column copies (~560 MiB that only decode reads; with the loan, prompts of 2048 tokens or more go in blocks of 2048 and the copies come back from a pinned-RAM mirror, ~25 ms per request) |
| `QR_PF_LEND=n` | `king`: blocks above n columns use this loan (prompts of 2048 tokens or more; below that the block stays at n) |
| `QR_PF_GDN=0` / `QR_PF_HCE=0` / `QR_PF_HCQ=0` | prefill with the GDN recurrence token by token / without the `hc_pre` fused into `hc_up` / without the `xn` already quantized for `hc_down` |
| `QR_PF_HCM=0` / `QR_PF_GQ=0` | prefill with the old 4-block `moe_post_norm` / with the old per-pair quantization of the MoE input (both bit-exact with the default) |
| `QR_VRAM=1` | prints at load the VRAM requested and used per part (weights, KV, King Engine, workspace) |
| `QR_PLE_WARM=1` / `0` | always / never brings the whole PLE table (10.7 GiB) into the page cache in a thread at load; without the variable, only with available RAM ≥ 2× the table |
| `QR_PLE_PRE=1` | the King Engine goes back to building `ple_embd` on the host before the launch (instead of the 16 raw rows with the kernel already running), for A/B |
| `QR_CUDA_ARCHS` | compiled architectures, default `86,120` (3090 and 5090); `86` compiles in half the time |
| `QR_S6_VER=0` | turns off the verification of T columns (speculative decoding): without the per-column regions (~60 MiB less) |
| `QR_S6_FMAD=1` | (build) compiles `s6.cu` with nvcc's FMA contraction; the default is `-fmad=false`, with the arithmetic's FMAs written by hand, so each column comes out bit-exact with the T = 1 step |
| `QR_VREJ=1` / `QR_VDUMP=1` / `QR_S6_PROF_VER=1` | `king --vcheck`: rejects the last draft of each block (tests the rollback) / dumps the accumulators / verification profile |
| `KING_MODEL` | first shard of the GGUF; default of `--model` in `king`, in `king-server` and in `gemv_bench`, and the tests' model |
| `KING_GOLDEN` | directory of the `tools/golden` dumps (`ref64`, `dec160`, `dec8`, `ref600`) and of the tokenizer vocab (`tok/`), used by the tests |
| `KING_GPU_LOCK` | path of the lock of the scripts in `tools/` (default `logs/gpu.lock` at the repo root) |
| `KING_DFLASH2` | folder (or `model.safetensors`) of the DFlash2 drafter weights; turns on the block drafter (`dflash::Config::from_env`). The weights declare no license: they stay out of the repo |
| `KING_DFLASH2_W=int8` / `bf16` | drafter weights: int8 per group of 128 columns, quantized at load (default, 269 MiB) or bf16 (521 MiB) |
| `KING_DFLASH2_SEL=1` / `0` | DFlash2 selector (lattice over the 16 candidates per slot, +242.5 MiB of codebooks) or just the head's top-1 per slot |
| `KING_SPEC=1` | king-server: speculative decoding (lookup and, with `KING_DFLASH2`, DFlash2). Off by default. Applies at any position, with KV f16 or q4_0 (the default). A block that would cross position 2048 becomes a T = 1 step |
| `KING_SPEC_SRC=both` / `lookup` / `dflash` | draft sources of `king --spec` and of king-server (default `both`; without DFlash2 loaded, `both` = lookup) |
| `KING_SPEC_DMIN=6` | minimum lookup match for it to be preferred over DFlash2 |
| `KING_SPEC_V="v1,v2,v3,v4,v6,v8"` | measured cost of a verification of T = 1, 2, 3, 4, 6 and 8 columns (ms), for the policy to choose k |
| `KING_SPEC_CONF=0` | old DFlash2 k rule (mean acceptance per position), without the drafter's per-token confidence |
| `KING_SPEC_DFORCE=1` | DFlash2 on every step without a long lookup, without the policy (only for measuring; in reasoning it falls below the normal step) |
| `KING_DFLASH2_HEAD=full` | full DFlash2 head (whole Q6_K, 404 MiB) instead of the short list of 49,422 tokens (94 MiB, 0.17 ms) |
| `KING_SPEC_DK=7` | largest DFlash2 draft (the policy chooses 3, 5 or 7 up to this ceiling; `3` reproduces the previous rule) |
| `KING_MIN_FREE_MIB=1536` | minimum VRAM headroom: preflight, server shrinking and DFlash2. With 1024, ctx 256000 keeps DFlash2, blocks of 1024 and the snapshot on the GPU; below ~1 GiB the WDDM pages VRAM out to RAM and Windows chokes |
| `KING_CACHE_EVERY=4096` / `KING_CACHE_MIB=2048` | `king-server`: snapshot of the recurrent state every N prefill tokens, up to this much pinned RAM (~33 MiB each with `QR_GDN16=1`, ~63 without); `KING_CACHE_MIB=0` turns it off |
| `KING_DFLASH2_HOT=8192` | how many context tokens go into the short list of the DFlash2 head (0 turns it off) |
| `QR_VERIFY_EXACT=1` | forces the verification with the T = 1 step's arithmetic (flag 128), in the King Engine: tokens identical to without speculation |
| `QR_VPATH=1` / `0` / `2` | verification outside the King Engine (`forward/fast/verify.rs`): `1` (default) where it is faster (T ≥ 5; T = 4 from 8k of context, T = 3 from 16k), `0` always in the King Engine, `2` always outside (for measuring) |
| `QR_VEPS=0.5` | `king --vcheck`: logit difference below which an argmax swap counts as a near-tie |

Without `KING_MODEL` (or with the file missing) the tests that need the model print `SKIP: ...` and pass; the same
goes for `KING_GOLDEN` in the ones that compare with llama.cpp. `king` and `king-server` require `--model` or `KING_MODEL`.

The model is the GGUF in two shards: the second holds the PLE table, read from disk via mmap with prefetch. In the King Engine the
host only computes the hash before the launch; the kernel does the dequant of the 16 raw rows (1152 B) that the host puts in
pinned memory. With spare RAM, the whole table goes into the page cache in a thread at load (~25 s on a cold
SATA SSD, ~1 s if it is already there), and from then on the rows are copied while layer 0 runs (the kernel waits for them at the
PLE layer) and no token pays a page fault. Before that the copy comes before the launch.
Before loading, `king` checks the free VRAM and refuses to start without 1.5 GiB of headroom. It does not shrink the prefill block like the
server: above ~300k of `--ctx`, a prompt that fills the context leaves less than 1.5 GiB free in blocks of 1024; use
`QR_PREFILL_T=128` (the King Engine refuses to start from ~370k).

## Server

```sh
cargo build --release -p king-server
target/release/king-server --ctx 32768 --port 8090
curl localhost:8090/v1/chat/completions -d '{"messages":[{"role":"user","content":"oi"}],"stream":true}'
```

`/v1/chat/completions` (OpenAI) and `/v1/messages` (Anthropic), stream and non-stream, plus `/health`, `/props` and `/v1/models`.
At `http://127.0.0.1:8090/` sits llama.cpp's web UI (build b12994, named King Engine and with a voice conversation mode by `tools/ui-king.patch`), embedded in the binary (2.7 MB
gzipped): chat, reasoning with the effort menu (Off, Low, High, XHigh; `/props` advertises the levels in
`chat_template_caps` and the UI sends `reasoning_effort`), live speed, prompt progress and the button to skip
reasoning (`/v1/chat/completions/control`). With `--mmproj` the UI accepts attaching images (see [Images](#images)), with `--stt`/`--tts` it hears and speaks (see [Voice](#voice)); left out: video, server tools, resumable streams, `/slots` and the "continue" of a response. To swap the UI for a new build:
`tools/ui-refresh.sh` (see THIRD_PARTY.md).
MCP servers in the UI: with `--ui-mcp-proxy` (or `KING_MCP_PROXY=1`) `/props` advertises `cors_proxy_enabled` and the UI lets
you add them; the calls go through `/cors-proxy?url=...` (HTTP and SSE; WebSocket does not go through the proxy), as in
llama-server. It is an open proxy for whoever reaches the port: with `KING_HOST=0.0.0.0`, the whole local network.
One model, batch 1, requests queued; decode goes through the King Engine, as in `king` (`QR_MK=0` swaps in the graph).
Flags: `--model`, `--ctx` (32768; up to ~345k, see [Long context](#long-context)), `--kv q4_0|f16` (q4_0; f16 at ctx 32768 leaves only ~1.4 GiB of VRAM free), `--host` (127.0.0.1), `--port` (8090), `--alias` (`king`, the name
in `/v1/models`), `--reasoning off|low|high|xhigh` (reasoning effort when the request names none; default
`high`), `--temp T` (temperature when the request names none; 0 = greedy; default 0.8), `--think-budget N` (ceiling of reasoning tokens when the request does not bring a smaller one; without it: only the automatic one
below), `--ui-mcp-proxy` (off), `--mmproj GGUF` (without: text only), `--stt DIR` and `--tts DIR` (voice, see [Voice](#voice)).
All of this can also come from a `.env` in the folder the server runs from (or `--env FILE`): `KING_MODEL`, `KING_CTX`,
`KING_KV`, `KING_HOST`, `KING_PORT`, `KING_ALIAS`, `KING_REASONING`, `KING_TEMP`, `KING_THINK_BUDGET`, `KING_MCP_PROXY`, `KING_MMPROJ`, `KING_STT`, `KING_TTS`, `KING_TTS_VOICE`, `KING_TTS_LANG`, `KING_VOICE_THREADS`, `KING_CACHE_*` and any `QR_*`. Template in `.env.example`;
priority: flag > environment variable > file.

- Reasoning comes out in `reasoning_content` (OpenAI) or in a `thinking` block (Anthropic). Effort via `reasoning_effort`
  (`off`, `low`, `high`, `xhigh`; default `high`) or `chat_template_kwargs.enable_thinking: false`; on Anthropic,
  `thinking.type` `enabled`/`adaptive` turns it on and its absence turns it off.
- Reasoning closes (the server swaps the next token for `</think>`) at the smallest of `thinking_budget_tokens`
  (Anthropic: `thinking.budget_tokens`), `--think-budget` and 3/4 of what is left to generate (`max_tokens`, or the rest of the
  context). The last quarter is left for the answer: at `xhigh` the model sometimes reasons endlessly (redoes the whole
  file, tries to prove what can't be done by hand) and, without the cut, it spent the whole limit and answered empty. No repetition
  loop showed up in 30 generations of up to 32k tokens (6 hard prompts × greedy, default and the recommended sampling).
- Tools: `tools`/`tool_calls` and `tool_use`/`tool_result`, in the GGUF template's format; `role: "system"` in the middle
  of the messages is accepted.
- Special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`...) only come out of the template's structure. The text
  of the messages (content, results and tool definitions, arguments, history reasoning) is always text:
  an `<|im_start|>` inside a file that was read reaches the model as text, and it can quote it in an `old_string`.
  Without these texts in the content the prompt ids are those of before, one by one.
- <a id="images"></a>Images, with `--mmproj` (the `mmproj-Qwen4-35B-A3B-F16.gguf`, the same one as llama.cpp): `image_url`
  parts (OpenAI) or `image` blocks (Anthropic, also inside `tool_result`) in `data:`/base64; PNG, JPEG, WebP,
  GIF and BMP. Remote URLs are refused (the server fetches nothing from the network). The encoder (27-layer ViT, `vision.rs` and
  `kernels/vision.cu`) runs on the GPU with the weights in pinned RAM (847 MiB) going to VRAM layer by layer: ~0.2 GiB of
  VRAM only during the encode, ~130-430 ms per image; the output matches llama.cpp's on the CPU (cos 0.99999). Each 32x32
  px becomes one prompt cell (a 1024x614 photo gives 608); `KING_IMAGE_MAX_TOKENS` (4096) is the ceiling of cells per
  image, which shrinks the larger ones. The positions follow Qwen-VL's M-RoPE. The prompt cache works with images: the same
  image at the same position (checked by the pixels) does not run the encoder again. KV q4_0 weighs more on images than on
  text (the next-token distributions drift further from llama.cpp's); `--kv f16` gives more faithful answers
  when the context allows.
- <a id="voice"></a>Voice, on the CPU through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), in a build with
  `cargo build --release -p king-server --features voz` (it downloads the sherpa-onnx 1.13.8 libraries and copies the
  DLLs next to the binary). `--stt DIR`: [Parakeet TDT 0.6B v3 int8](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)
  (`sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`, 25 European languages, detected by itself), behind
  `/v1/audio/transcriptions` (multipart WAV, as OpenAI) and `input_audio` parts (WAV) in the chat, which become text;
  the same file is transcribed once. `--tts DIR`, behind `/v1/audio/speech` (`{input, voice, speed, response_format: wav|pcm}`,
  24 kHz, one speech at a time; `pcm` streams the audio as it is made, `X-Sample-Rate` in the header), one of two:
  [Libra-TTS](https://github.com/ekambrar100/Libra-TTS) (a folder with `onnx/talker.onnx`; the default and the better
  voice) or [Kokoro multi-lang v1.0](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) (`kokoro-multi-lang-v1_0`,
  the fp32 model is preferred, the int8 one is 4x slower on this CPU). Libra: the ONNX conversion of the Freegma voice
  worker, with the talker's weights in 8-bit blocks (`python tools/libra-n8.py SRC DST`, ~790 MB); voices `nina`
  (default), `sofia`, `aliya`, `maya`, `omar`, `jon`, `bob`, `sam`; intonation with `style` (`calm`, `cheerful`,
  `warm`, `serious`, `whispering`... 12 of them) or the free-text `instructions` ("calm and steady, quickly"), which
  become the instruction turn the model was trained with; its own `pace` (`slow`, `fast`) changes little (~10-15 %), so
  `speed` (0.25-4) is a pitch-keeping time stretch (WSOLA, streamed) of its output; silence at the edges is cut to
  60 ms before and 0.15 s after the voice, since the UI asks for one sentence at a time. In Portuguese the text is
  spelled out first (`src/extenso.rs`): numbers with the gender of the next word, decimals and thousands, money, %,
  times, dates, phones, units and the common abbreviations, which the model reads badly as written. Its three models (talker, predictor and
  decoder) run on the ONNX Runtime that sherpa-onnx brings, the decoder in a thread beside the generation, so audio
  comes out in ~640 ms pieces. Kokoro: voices `pf_dora` (default), `pm_alex`, `pm_santa`. `KING_TTS_VOICE` picks the
  default voice, `KING_TTS_LANG` the language (`pt-br`). `KING_VOICE_THREADS` (4) CPU threads each.
  `/props.king_voice` says what is on, with the voices and styles. On a Ryzen 7 5700X3D: 3.8 s of speech transcribed in ~200 ms;
  Libra makes 10 s of speech in ~5.8 s, the first piece in ~0.6 s (Kokoro: 5 s in ~1.1 s, all at once); ~1.4 GB of
  models in RAM with Libra (~1 GB with Kokoro), and decode does not change while they run (~190-200 t/s either way).
  With both, the UI shows a voice conversation button on an empty message: hands-free, the turn ends after 0.8 s
  of silence, reasoning is off while it is open, the reply is spoken sentence by sentence as it streams, and speaking
  over it stops it (and the speech the server is still making); at the top, the voice, the intonation and the speed
  (0.8-1.6x), kept in the browser. ~2.5 s from the end of a question to the first word of
  a short answer. The microphone needs
  `localhost` or HTTPS: from another machine on plain HTTP the browser refuses it.
- Sampling: `temperature` (0 = GPU argmax, identical to `king --prompt`), `top_k`, `top_p`, `min_p`, `seed`,
  `repeat_penalty`, `stop`/`stop_sequences`, `max_tokens`. llama-server defaults (0.8 / 40 / 0.95 / 0.05).
  The draw runs on the GPU in place of the argmax, in the same step (~0.05 ms/token; the host receives only the id), with the same token
  that host sampling would give for the same seed; with more than 8192 candidates without top-k or min-p (rare: high T and a
  flat distribution) the logits come to the host in that step. `KING_SAMPLE=host` forces the old path, for comparison.
  Temp 0 and `top_k` ≤ 256 without `repeat_penalty` use the [triaged head](#the-king-engine) (the same token); top-p only, or
  with a penalty, the full head.
- One-slot cache: if the prompt starts with the whole previous one (the conversation grew), only the suffix goes through prefill;
  `cached_tokens` (OpenAI) / `cache_read_input_tokens` (Anthropic) say how much came from the cache. The recurrent state only
  exists at the saved points: the end of the last prompt and a snapshot every `KING_CACHE_EVERY` prefill tokens (4096) in
  pinned RAM, up to `KING_CACHE_MIB` (2048; beyond that the ones closest to their neighbor go out). A prompt that changes in the middle
  (edited message, regenerate, tool result erased by the client) goes back to the snapshot before the change; the KV is not
  copied, so two conversations that alternate only share the common prefix.
- Also accepted, from llama-server's format: `n_predict` (0 = only processes the prompt), `max_tokens: -1` (no limit),
  `thinking_budget_tokens`, `return_progress` (`prompt_progress` at each prefill block, of 1024 or 2048 tokens or fewer, see [Long context](#long-context)) and
  `timings_per_token`; the samplers King does not have (`dry_*`, `xtc_*`, `typ_p`, `samplers`, ...) are ignored.
- Speculative (`KING_SPEC=1`): the step verifies [last, d1 .. dk] in one King Engine call and accepts the longest prefix
  equal to what T = 1 would give (each column draws with the uniform that T = 1 would use and the penalty over the history
  with the drafts). From T = 5 columns (T = 4 from 8k of context, T = 3 from 16k) the verification runs outside the King
  Engine, on multi-column kernels (`QR_VPATH`): its int8 arithmetic is not the T = 1 step's, so the token may differ from the one
  without speculation, mostly on near-ties of the argmax (measured: swaps with a logit gap of 0.5 or more on under 1 % of
  the positions with short context and ~2 % at 29k); `QR_VERIFY_EXACT=1` keeps greedy and
  sampling identical to T = 1. Stopping in the middle of the block (stop, `stop`, `max_tokens`,
  reasoning budget) closes the verification at the stop token. With KV q4_0 it only applies above position 2048.
- The policy chooses, at each step, among lookup, DFlash2 and T = 1 by the cost measured online (V(1) and V(T)). For
  DFlash2 it chooses k from 0 to 3 by the top-1 probability of each drafted token, with the acceptance per band
  calibrated during use; when the draft is not paying off, the drafter runs only every 8 steps. A
  `especulativo:` line per request in the log brings the acceptance per source and the estimated V(1)/V(4), and the `prompt` line shows the
  sampling parameters received.
- With `KING_DFLASH2` the drafter loads at startup (the log shows ~180 MiB: int8 weights, hook ring and the short-list
  head) and only stays if 1.5 GiB remain free; on the 3090 with the desktop, ctx 131072 + DFlash2 leaves ~2 GiB free. If the draw of a column falls
  on the host (too many candidates), that token comes from the host draw over the full head: same law, not necessarily
  the same bit.
- `"king_debug": true` returns the rendered prompt and the generated ids. `python tools/server-check.py` checks everything through the API.

### Long context

```sh
target/release/king-server --ctx 262144 --port 8090
```

With KV q4_0 each position costs ~6.3 KiB (KV of 10 layers, 5760 B, plus the QSA indexer, 640 B). On the 3090 with the Windows
desktop (~1.6 GiB occupied), measured on 2026-12-06:

| `--ctx` | what stays on | free VRAM after load | during the largest prefill |
|---|---|---|---|
| 32768 (default) | everything | 3096 MiB | ~2.7 GiB |
| 262144 | everything | 2193 MiB | 1825 MiB |
| 300000 | everything | 1907 MiB | ~1.5 GiB |
| 330000 | snapshot in RAM, prefill in blocks of 512 | 1824 MiB | ~1.6 GiB |
| 345000 | snapshot in RAM, prefill in blocks of 256 | 1676 MiB | ~1.5 GiB |

After loading, the server checks whether the largest prefill still leaves the minimum headroom free (`KING_MIN_FREE_MIB`, 1536 by
default). If it does not, it drops what costs the least
speed, in this order, and says in the log what it dropped and how much it freed:

1. **state snapshot in pinned RAM** (63 MiB; `QR_SNAP_HOST=1` forces it): the request that reuses the cache pays
   ~3 ms more to bring the state back (7k tokens in cache: 66 ms against 63 ms), and decode does not change;
2. **smaller prefill block** (`QR_PREFILL_T`, 1024 → 512 → 256 → 128): the workspace drops from ~370 to ~90 MiB, but the
   prefill gets slower. At 32k tokens: 3432 t/s at 1024, 3046 at 512 (−11 %), 2370 at 256 (−31 %), 1719 at 128 (−50 %).

The reverse also holds: if after everything is loaded (snapshot and DFlash2 included) the 4096-column block still leaves
1.5 GiB free, prefill goes up to it (1266 MiB of workspace, +934 MiB over the 1024); otherwise it tries the 2048 one (644 MiB,
+311 MiB, ~+7 % of prefill at 4k–32k). The 4096 gives another 1–4 % over the 2048 (4k +1 %, 16k +3.7 %, 32k +4.3 %).
At ctx 131072 with DFlash2 it stays at 1024. `QR_PREFILL_T` pins the block.

If it does not fit even with both, it does not go up and says which `--ctx` fits (356000 no longer fits); above ~356k the preflight refuses
before loading.

The table above is without the triaged head, which takes 337 MiB more. With it (the default), at 262144 1741 MiB remain
after loading and the server already starts with the snapshot in RAM; the context ceiling drops by about ~50k. To give the space back:
`QR_HEAD_Q6=host` takes the Q6_K `output.weight` out of VRAM (398 MiB; at 262144, 2218 MiB remain, more than without triage) and
keeps the speed in greedy (~203 t/s) and with top-k (~189 t/s, −5 %), but a step with the full head (top-p only, or
`repeat_penalty`) reads the 398 MiB over PCIe and drops to ~27 t/s; `QR_HEAD=full` goes back to the head of before.
Decode is the same at any `--ctx`: 121 t/s at 249k tokens of depth (against ~190 with the empty context).

What freed the space (against the previous version, which stopped at ~216k): the weights go into 32 MiB arenas instead of one
`cuMemAlloc` per tensor (the driver rounds each one up to 2 MiB: ~1 GiB wasted across ~700 tensors); the `token_embd` table
(350 MiB) stays on the host, and the King Engine and prefill copy only the rows of the tokens that arrive (the table only goes up to the GPU
with `QR_MK=0`, or with `QR_TBL=1`); and the slow head's HC, which the King Engine does not use, is dropped after loading.
`QR_VRAM=1` prints at load how much each part requested and used.

## Muse Glimmer 1.5 30B

The second model, next to Qwen4 (which stays the default and is unchanged): the dense
[Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`UD-IQ4_XS`, 52 layers, sliding window
of 2048 in 3 of every 4 layers) and its DFlash2 drafter. The server picks the path from `general.architecture`:

```sh
target/release/king-server --model models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
    --draft models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ctx 131072
```

(or `KING_MODEL` and `KING_DRAFT` in the `.env`; `KING_SPEC_K` = longest draft, 15 by default, cut per round by the drafter's confidence, `QR_MUSE_KCUT=0` turns the cut off; no images.) Only
`king-server` runs it: the `king` CLI (generate, bench, `--ppl`), `king-convert` and the installer's `-Models` / `--models` are for
Qwen4 only. The files are in [Download](#download).

Numbers against llama.cpp in [Muse Glimmer numbers](#muse-glimmer-numbers).

The weights use a 16-row layout (`QR_L16=0` goes back to the linear one), the verification of up to 16 tokens and the
drafter each run in a CUDA graph. Everything, with the measurements and what did not pay off, is in
[`docs/muse-glimmer.md`](docs/muse-glimmer.md).

## Structure

| path | what it is |
|---|---|
| `crates/king-gguf` | GGUF reading (2 shards, mmap) and `qwen4exp` hparams |
| `crates/king-quant` | reference dequant on the CPU (IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32) |
| `crates/king-tok` | BPE tokenizer from the GGUF and chat format |
| `crates/king-cuda` | own FFI for the driver API (`nvcuda.dll` / `libcuda.so`) and `build.rs` that compiles `kernels/*.cu` |
| `crates/king-model` | forward: CUDA graph (`forward/fast.rs`) and King Engine (`forward/fast/s6.rs`); DFlash2 drafter (`dflash/`, [docs](docs/dflash2-aceitacao.md#11-implementacao-no-king)); Muse Glimmer (`muse*.rs`) |
| `crates/king-server` | HTTP server (OpenAI and Anthropic) |
| `tools/bwtest` | measures bandwidth (884 GB/s) and synchronization cost |
| `tools/golden` | dump of llama.cpp's intermediate tensors, used as reference |

The plan and the history of measurements are in [`PLAN.md`](PLAN.md). The step-by-step forward is in
[`docs/qwen4exp-forward.md`](docs/qwen4exp-forward.md) and the bandwidth study in
[`docs/banda-possibilidades.md`](docs/banda-possibilidades.md).

## RTX 5090

Today King compiles for the 5090 (`sm_120` in the fatbin, `QR_CUDA_ARCHS`) and should load and run, but
**has never been run on a 5090**. What is missing for it to deliver what it can:

1. **Run and measure before changing anything.** With no change at all: `cargo test --release`, `king --ppl`
   (compare with the 3090), `king --bench 300 --ctx 4096` and `tools/bwtest` to find the card's real read
   ceiling (on the 3090 it is 884 of the nominal 936 GB/s). This confirms the `sm_120` kernels
   are correct and gives the baseline.
2. **King Engine for 170 SMs (done, still to be measured).** The number of SMs is a run-time parameter
   (`Cfg.nsm` = the device's SMs; `QR_S6_NSM=n` uses fewer). The 64 owners are fixed: each one's slice
   comes from the model (residual 2048 = 64 × 32, 16 heads × 4, 8 experts × 8 SMs), so
   flash-decoding keeps 32 SMs per kv head. The other `nsm − 64` are auxiliary: the
   shared expert on up to 16 of them and the router and the head split across all of them. On the 5090 that is 106
   auxiliaries, which only speed up router and head; using the whole card on the critical path calls for
   smaller owner slices (128 owners), a second step after the first measurement. Identical output
   for any `nsm` (the reductions are fixed-point per row); on the 3090, from 65 to 82.
3. **MMQ split-K (done).** `mmq.rs` uses the device's number of SMs.
4. ~~**Linux.**~~ Done: King compiles and runs on Linux (`libcuda.so`, `nvcc` with `gcc`,
   `madvise` on the PLE prefetch), tested on WSL2 with greedy output and PPL identical to Windows'
   (see [Usage](#usage)). On WSL2 decode is ~7 % and prefill ~3 % slower, a cost of WSL.
5. **Tune the memory.** It is 32 GB instead of 24: the maximum context goes up on its own (the free-VRAM
   computation is done at load), but it is worth revisiting the size of the prefill block (`QR_PREFILL_T`).

Estimate, **not measured**: decode reads ~2.77 GB per token. With ~1.79 TB/s nominal the ceiling is ~650
t/s; with the same efficiency the King Engine has on the 3090 (62 % of the real ceiling), something between 350 and 400
t/s. Only steps 1 and 2 give the real number.

## Status

- [x] Parity with llama.cpp (PPL and KLD)
- [x] CUDA graph, one per token
- [x] King Engine, context > 2048
- [x] q4_0 KV cache with Hadamard rotation (`--kv q4_0`): context from ~63k (f16) to ~300k with everything on (~345k
  dropping the snapshot and shrinking the prefill block, see [Long context](#long-context)), PPL +0.16 % (ctx 1k) /
  +0.59 % (ctx 4k), 1–2 % slower
- [x] Kernels for the RTX 5090 too (sm_120); the King Engine uses all the card's SMs, not measured there (see [RTX 5090](#rtx-5090))
- [x] QSA indexer in the King Engine (sparse attention above 2048 tokens; `QR_QSA=0` turns it off)
- [x] Batched prefill with MMQ and tensor-core flash-attention: ties with llama.cpp at 4k and passes it at 32k
- [x] Prefill with chunked GDN (tensor cores), HC fused into the MMQ and block of up to 2048: +22 % at 4k–32k (4.2–4.7k t/s)
- [x] OpenAI/Anthropic server with prompt cache (`king-server`)
- [x] King Engine as the default (the CUDA graph stays as an alternative, `QR_MK=0`)
- [x] Speculative decoding: bit-exact verification of up to 8 columns in one call, GDN/KV/QSA rollback, in-context
  lookup and native DFlash2 drafter, with a per-step policy (`KING_SPEC=1`)
- [x] Policy by drafter confidence (+7 to +13 % on new text), short-list DFlash2 head (−0.6 ms per
  draft) and speculative sampling identical to T = 1 with the same seed
- [x] Speculation below position 2048 with KV q4_0 (short chat from 1.02–1.09× to 1.12–1.35× over T = 1)
- [x] DFlash2 drafts of 3, 5 or 7 tokens by recent acceptance (+1 to +6 % on code, +4 to +7 % on new text)
- [x] Prefill with block 4096 and faster indexer, attention and experts: 5.2–5.5k t/s at 4k–32k (+17 to +23 %)
- [x] Verification of 3 to 8 columns outside the King Engine (multi-column kernels, one CUDA graph per width): V(8) from
  19.3 to 13.3 ms at 29k; editing +35 %, new code +13 % ([`docs/fase-v/`](docs/fase-v/))
- [x] Muse Glimmer 1.5 30B (dense) with its DFlash2 drafter: ahead of llama.cpp in decode (+8 %) and speculative, tied in prefill ([above](#muse-glimmer-15-30b))
- [ ] Faster prefill: QEngine reaches ~10k t/s (experts, dense q8_0/q5_K and attention are the rest;
  [`docs/prefill-chunks.md`](docs/prefill-chunks.md))
- [ ] Cheaper verification: V(8) at 13.3 ms; the fused MoE (4.5 ms) and ~1 ms of kernel transitions are the rest
  ([`docs/fase-v/v2-integracao.md`](docs/fase-v/v2-integracao.md))

The model's own MTP head is not used: in phases 0 and 0b of the plan verification was still too expensive for it to
pay off. The drafters are lookup and DFlash2; the measurements are in [`docs/mtp-plan.md`](docs/mtp-plan.md).

## License

MIT — see [`LICENSE`](LICENSE). `kernels/mmq.cu` is derived from ggml/llama.cpp (MIT); the notice is in
[`THIRD_PARTY.md`](THIRD_PARTY.md).
