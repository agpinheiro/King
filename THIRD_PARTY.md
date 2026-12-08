# Third-party code

## llama.cpp / ggml

`crates/king-cuda/kernels/mmq.cu` is ported from llama.cpp (`ggml/src/ggml-cuda/`: `mmq.cuh`,
`mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `mma.cuh`, `vecdotq.cuh`, `quantize.cu`; upstream commit 8b8de44c2).
The tile loaders were changed to read King's repacked weight layout; the int8 tensor-core math, the shared-memory
tile layouts and the activation quantization are those of llama.cpp.

`pf_fa` in `crates/king-cuda/kernels/prefill.cu` (prefill flash-attention) follows the structure of llama.cpp's
`fattn-mma-f16.cuh` (`mma.sync` m16n8k16 f16 with f32 accumulation, `ldmatrix` loads of K and transposed V, online
softmax with P repacked from the S accumulators into A fragments). It was rewritten for King's case (D = 256, GQA 8,
one warp per token pair, f16 or Hadamard-rotated q4_0 KV, QSA cell lists), under the same license.

`crates/king-server/ui/` is the built web UI of llama.cpp ("Llama Chat", `ui/apps/chat`, a SvelteKit app; build
`b12994`, taken from `build/ui/apps/chat/dist/`), gzip-compressed and embedded in `king-server`. It is unmodified except
that `index.html` no longer links the Apple splash screens, the touch icon and the PWA manifest, which were left out
together with the PWA icons and the UI's service workers (`king-server` serves its own no-op worker at
`service-worker.js` and at the older `sw.js`). To refresh it, build the UI in llama.cpp and run
`tools/ui-refresh.sh <llama.cpp>/build/ui/apps/chat/dist`: it replaces `crates/king-server/ui/` (`gzip -9 -n`, the same
files left out, the same lines stripped from `index.html`), and `crates/king-server/build.rs` generates the asset table
from whatever is there.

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
