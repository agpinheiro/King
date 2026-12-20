# Third-party code

## llama.cpp / ggml

`crates/king-cuda/kernels/mmq.cu` is ported from llama.cpp (`ggml/src/ggml-cuda/`: `mmq.cuh`,
`mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `mma.cuh`, `vecdotq.cuh`, `quantize.cu`; upstream commit 8b8de44c2).
The same file also holds a port of `mmq-few.cu` (`mul_mat_q_few`, the few-column int8 MMA kernel and `quantize_mmq_few_q8_1`;
NVIDIA path only), whose cp.async ring copies each 16 byte piece of a unit from King's repacked layout.
The tile loaders were changed to read King's repacked weight layout; the int8 tensor-core math, the shared-memory
tile layouts and the activation quantization are those of llama.cpp.

`pf_fa` in `crates/king-cuda/kernels/prefill.cu` (prefill flash-attention) follows the structure of llama.cpp's
`fattn-mma-f16.cuh` (`mma.sync` m16n8k16 f16 with f32 accumulation, `ldmatrix` loads of K and transposed V, online
softmax with P repacked from the S accumulators into A fragments). It was rewritten for King's case (D = 256, GQA 8,
one warp per token pair, f16 or Hadamard-rotated q4_0 KV, QSA cell lists), under the same license.

`crates/king-server/ui/` is the built web UI of llama.cpp ("Llama Chat", `ui/apps/chat`, a SvelteKit app; build
`b12994`, taken from `build/ui/apps/chat/dist/`), gzip-compressed and embedded in `king-server`. It is built with
`VITE_PUBLIC_APP_NAME="King Engine"` and `tools/ui-king.patch` applied (the search page title and the voice conversation
mode); otherwise it is unmodified, except that `index.html` no longer links the Apple splash screens, the touch icon and the PWA manifest, which were left out
together with the PWA icons and the UI's service workers (`king-server` serves its own no-op worker at
`service-worker.js` and at the older `sw.js`). To refresh it, build the UI in llama.cpp and run
`tools/ui-refresh.sh <llama.cpp>/build/ui/apps/chat/dist`: it replaces `crates/king-server/ui/` (`gzip -9 -n`, the same
files left out, the same lines stripped from `index.html`), and `crates/king-server/build.rs` generates the asset table
from whatever is there.

`crates/king-quant/src/quantize.rs` (the quantizers of `king-convert`: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL, F16,
BF16, with and without an importance matrix) the Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K dequantizers in
`crates/king-quant/src/lib.rs` and the IQ1/IQ2/IQ3 dequantizers in `crates/king-quant/src/iq.rs` are ported line by line from `ggml/src/ggml-quants.c` and `ggml/src/ggml-impl.h`
of the llama.cpp build in use (`make_qx_quants`, `make_qkx2_quants`, `make_qkx3_quants`, `make_qp_quants`,
`quantize_row_*_ref`/`_impl`, `quantize_row_iq4_nl_impl`, the fp16/bf16 conversions, `dequantize_row_*`); the grids in `crates/king-quant/src/iq_grids.rs` are the tables of
`ggml/src/ggml-common.h`, generated from it by
`tools/quantgold/mkgrids.py`. The imatrix reader in
`crates/king-quant/src/bin/king-convert/imatrix.rs` reads the formats of llama.cpp's `tools/imatrix` and
`tools/quantize`. `tools/quantgold/` links llama.cpp's `ggml-base` to check that they agree bit for bit.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## sherpa-onnx

With the `voz` feature, `king-server` links [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 1.13.8 (Apache-2.0)
through its Rust crate, which downloads the prebuilt libraries (sherpa-onnx, ONNX Runtime, espeak-ng inside) and
copies the DLLs next to the binary. The models (Parakeet TDT, Kokoro) are not in the repository: each keeps its own
license, from where it is downloaded.

## Libra-TTS and ort

With `--tts` on a Libra-TTS folder, `king-server` runs [Libra-TTS](https://github.com/ekambrar100/Libra-TTS) (Ekam,
Apache-2.0) through [ort](https://github.com/pykeio/ort) 2.0.0-rc.15 (MIT OR Apache-2.0), loading the ONNX Runtime
that sherpa-onnx brings. `crates/king-server/src/libra.rs` follows the Libra package (`prompt.py`, `sampling.py`,
`frontend.py`, `api.py`) by way of the Freegma voice worker; the model folder (the ONNX conversion, with the talker
requantized by `tools/libra-n8.py`) is not in the repository.

## QEngine

`crates/king-cuda/kernels/gdn_chunk.cu` (chunked Gated DeltaNet for the prefill) is ported from QEngine
(`src/kernels/dn_chunk.cu`: `dn_chunk_prep_kernel`, non-fused path, and `dn_chunk_scan_kernel`; commit 7058ef917).
The math (WY/UT form in chunks of 64, `mma.sync` m16n8k16 f16 with f32 accumulation, blockwise triangular inverse,
state kept in the scan's accumulators) is QEngine's; the input/output layouts, the scaling of q and the single state
slot were changed for King. The copyright and permission notice is kept in the file.

```
MIT License

Copyright (c) 2026 Krzysztof Jagus

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
