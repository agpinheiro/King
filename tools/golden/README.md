# golden - reference tensors from llama.cpp (phase F1)

`golden.exe` links an existing llama.cpp build (`<llama.cpp>\build`, public C API only; the path is in `build.bat`) and
dumps intermediate tensors / logits / greedy ids. Nothing in llama.cpp is modified or rebuilt.

## Build / run

```
build.bat                                   :: vcvars64 + cl, output golden.exe (gitignored)
set PATH=<llama.cpp>\build\bin\Release;%PATH%
set KING_MODEL=<first GGUF shard>               :: default for -m
golden.exe --help
```

(`build.bat` prints a harmless "vswhere.exe not recognized" line from vcvars.)

**Stop the llama-server first** (it holds ~22 GiB). `n_gpu_layers = 99`, no fitting: the C API has no
fitter (`-fit` lives in `common/fit.cpp`, only the CLI tools call it), so 99 already means "fail instead of
spill". The one intended host-resident thing is the PLE table (lazy rows, see forward.md section 8), same as llama-server.
Check `nvidia-smi` for >= 1.5 GiB free after load; the model needs ~17-18 GiB + KV(4096, f16) + compute.

```
:: (a) dump: prompt batch + decode steps 0 and 1, 64-token prompt
golden.exe dump -f prompt64.txt -o ..\..\golden\ref64 -n 4 --dump-steps prompt,0,1 > ..\..\logs\golden-dump.log 2>&1
:: (b) 1000 greedy tokens
golden.exe greedy -f prompt.txt -o ..\..\golden\greedy1000 -n 1000 > ..\..\logs\golden-greedy.log 2>&1
:: reproducibility gate: run (a) twice into two dirs, then
python -I compare.py ref64\step_prompt ref64b\step_prompt --cos-min 1.0     (and fc /b for bit-exactness)
```

Options: `-m`, `-f`, `-o`, `-c` (4096), `-n`, `--dump-steps`, `--kv f16|q8_0|q4_0`, `--ubatch` (2048; prompt must fit one
batch), `--threads`, `--stop-eog`, `--only a,b,...` (dump just those tensor names, e.g. `l_out-31,result_output`:
long prompts would write tens of GiB otherwise). Flash attention on, 1 sequence, argmax with lowest-id tie-break.
The prompt is tokenized with `add_special = true, parse_special = true` (put chat-template tokens such as `<|im_start|>` literally in the file).

## Outputs

`dump`: `<out>/step_prompt/`, `<out>/step_0/`, `<out>/step_1/` ... one `<tensor>-<layer>.npy` per named graph tensor
(`hc_mixed-12.npy`; no-layer tensors have no suffix; a name emitted twice in one step gets `#2`), plus
`_logits.npy` (full logits of the last position, f32 [n_vocab]). `<out>/meta.json`: prompt ids, generated ids,
per-step top-20 `[id, logit]`, list of dumped steps.
npy dtype is native (f32 `<f4`, f16 `<f2`, i32 `<i4`, i64; bf16 widened to f32; quantized tensors skipped, count logged).
**Shape = ggml `ne` reversed** (`[n_tokens, hc, n_embd]` for a `[n_embd, hc, n_tokens]` tensor), leading 1s dropped; non-contiguous
views are copied row by row (so `hc_inject`, a view, comes out dense).
`greedy`: `<out>/greedy.json` with ids and top-5 per step.

Step convention: step `prompt` = the prompt batch (only the last token's logits are computed, so the last layer's
post-attention tensors have 1 row: llama.cpp crops rows before the final layer). Decode step `k` feeds generated token `g_k` and
produces `g_(k+1)`; `-n N` yields N generated ids and N-1 decode steps (`g_0` comes from the prompt step's logits).

Expected size of (a): not measured (not run). Estimate ~1-2 GiB: prompt step ~0.8-1.2 GiB (64 tokens x ~40 named tensors/layer x 41 layers,
dominated by the 4-stream residual [2048,4,64] f32 = 2 MiB tensors and GDN qkv), each decode step ~100-250 MiB (SSM states, indexer/KV cache views
dominate). The tool logs `N tensors, X MiB` per step; run `--dump-steps 0` first if disk matters.

## Tensor names (qwen4exp, from `src/models/qwen4exp.cpp` `cb(...)`; suffix `-<il>`)

Global: `model.input_embed`, `hc_init`, `ple_embd`, `h_nextn`, `result_norm`, `result_output` (logits), plus
`l_last-<il>` (layer output, [n_embd, hc, T]) and `layer_inp`.

Every layer, twice (attn side and ffn side share names; duplicates get `#2`, the first is the attn mix, the second the ffn mix):
`hc_norm` (grouped rmsnorm*gamma, [8192,T]), `hc_inject` (4 weights), `hc_gate`, `hc_mixed` (the block input after the stream mean),
`hc_combine` (residual after block: attn then ffn; the last `hc_combine` per layer == `l_last`).

GDN layer (30 of 40): `linear_attn_qkvz`/`linear_attn_qkv_mixed`, `z`, `beta_alpha`, `beta`, `alpha`, `beta_sigmoid`,
`a_softplus`, `gate`, `state_predelta`, `conv_state_at`, `conv_output_raw`, `conv_output_silu`, `q_conv`, `k_conv`, `v_conv`,
`q_conv_predelta`, `k_conv_predelta`, `v_conv_predelta`, `final_output`, `linear_attn_out`.

Attention layer (every 4th, plus the MTP blk 40 in its own graph): indexer `indexer_k_raw`, `indexer_pool_k_new`, `indexer_k`,
`indexer_q`, `indexer_score`, `indexer_top_k`, `indexer_sel` (the f16 mask; fused path), `kq_mask_qsa`, `kqv_out`; then
`Qcur_full`, `Qcur_reshaped`, `Qcur_normed`, `Kcur`, `Vcur`, `Kcur_normed`, `gate_reshaped`, `Qcur`, `Kcur`, `Vcur` (post-rope; names repeat),
`attn_pregate`, `gate_sigmoid`, `attn_gated`, `attn_output`.

PLE layer (il=1): `ple_gate`, `ple_gated_value`, `ple_conv_out` (input `ple_embd`).

MoE FFN (every layer): `ffn_moe_logits`, `ffn_moe_probs`, `ffn_moe_topk` (i32 expert ids, UNORDERED within the 8), `ffn_moe_weights`,
`ffn_moe_weights_norm`/`_scaled` as applicable, `ffn_moe_gate_up`, `ffn_moe_silu`/`ffn_moe_swiglu`, `ffn_moe_down`, `ffn_moe_weighted`,
`ffn_moe_out`, `ffn_shexp`, `shared_expert_gate(_sigmoid)`, `ffn_shexp_gated`, `ffn_out`. Which of the optional names appear is
whatever `build_moe_ffn` emits for this config; list them with `dir step_0 /b`.

## Fusion findings

* There is **no env var or API switch** to turn off the fused graph ops. `fused_dsv4_hc_pre/comb/post` and `fused_top_k_mask` are set
  `true` in `llama_context` (llama-context.cpp:309-315) and only turned off by a device-mismatch probe. They are single ggml nodes
  (`ggml_dsv4_hc_pre_gated`, `ggml_dsv4_hc_post`, `ggml_top_k_mask`), so their *output* is still visible under the same name
  (`hc_mixed`, `hc_combine`, `indexer_sel`), but the interior (`xn*sigmoid(gate)` before the stream mean; the `2*sigmoid(inject)` weights;
  the pre-mask scores) is not. `hc_norm`, `hc_gate`, `hc_inject` are still dumped. The unfused reference is therefore the same maths as the
  fused one; validate the fused semantic by comparing `hc_mixed`/`hc_combine`, not by trying to unfuse.
* CUDA op fusion (rms_norm+mul, topk_moe, mul_mat+bias etc.) lives in ggml-cuda and works on consecutive nodes inside one scheduler
  range. The sched calls the eval callback per node and cuts a range at every node that asks for data. `golden` asks only during dump
  steps, and only for **named** nodes, so ranges are split at every `cb()` name: fusions that straddle two named nodes are disabled in
  dump steps (e.g. the topk_moe chain, since `ffn_moe_probs`, `ffn_moe_topk`, `ffn_moe_weights` are all named; rmsnorm+mul where the norm output
  is named). Anonymous-only chains can still fuse. Outside dump steps nothing is split (callback returns false), so decode/greedy runs use
  the production kernels. Numerically the fused and unfused CUDA kernels agree to f32 rounding, but not bit-for-bit: the dump is bit-reproducible
  against itself (same flags), not necessarily against a `greedy` run. For KV-quantized runs (`--kv q4_0`) a fwht node is added before FA.
* The `GGML_CUDA_GRAPH_OPT`, `GGML_CUDA_GRAPH_CHUNK_SIZE` env vars only affect CUDA-graph chunking/stream concurrency (default off / 512).
  Leave unset for the dump gate.

## Numerical caveats for comparing

* **mmvq quantizes the activation to Q8_1** (per 32-block, f16 scale) for every quantized-weight matvec/matmul (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0);
  a runner doing f32 x dequant differs by ~1e-3 relative per matmul, and the error accumulates over 40 layers. Expect cos ~0.9999 early,
  maybe 0.999 deep; compare per layer, and use a Q8_1-emulating runner path when a tight match is needed. F32/BF16 weights (router, indexer q/k) are exact.
* **Flash attention mask is f16** (`indexer_sel`, `kq_mask_qsa`: 0 / -inf) and FA accumulates K/V in f16 (f32 accumulate in the kernel);
  with `--kv f16` the cache itself is f16, so Kcur/Vcur are rounded to f16 before use. Compare the attention output (`attn_pregate`) not the cache.
* MoE top-8 is returned unordered and ties are decided by the kernel; compare expert ids as sets, then weights by expert id. The indexer `indexer_top_k` is likewise unordered.
* `ffn_moe_*` tensors for a 64-token prompt are [.., 8, T] shaped; mind the reversed-ne shape convention above.
* GDN `state_predelta`/`conv_state_at` are cache reads (state before this token).
* Greedy 1000 tokens: llama.cpp uses the production (unsplit) kernels; the runner will diverge at near-ties, which is the F2 gate's "explained divergence".

## Not verified

Everything about `golden.exe` with the real model is unrun (GPU was occupied by llama-server): tensor counts, sizes, whether every cb name above
is really emitted, whether the callback sees view nodes (`hc_inject`) as expected. Only build, `--help`, missing-model and bad-GGUF paths were exercised.

## dflash mode (Muse Glimmer 1.5 + DFlash2 drafter, phase F4)

Server-equivalent speculative loop through the public C API (same order as `tools/server` + `common/speculative.cpp`
`draft_dflash2`: target decode -> inject features of every batch row into the drafter KV -> noise block
`[id_last, MASK x n_max]` at positions pos0.. -> `seq_rm(ctx_dft, pos0, end)` -> verify batch on the target -> inject all
verified rows -> `seq_rm` of the rejected rows on both contexts). Greedy, `p_min = 0`, host feature path (the server's device
path copies the same tensors). Also runs plain greedy first and records whether both sequences agree.

```
set PATH=<llama.cpp>\build\bin\Release;%PATH%
golden.exe dflash -m Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf --draft dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf ^
   -f muse64.txt -o ..\..\golden\muse-df -n 64 --n-max 15 > ..\..\logs\golden-dflash.log 2>&1
```

(`--draft` defaults to `$KING_DRAFT`; `--stop-eog` stops at an end-of-generation id, default keeps going like the other modes.)
Output `<out>/`:

* `meta.json`: `prompt_ids` (with BOS), `n_prompt`, `mask_token_id`, `target_layers`, per round `{pos0, id_last, draft[15], p[15]
  (softmax at the walk's argmax, temp 1), pred_idx[15] (argmax index into the 16 candidates per step), n_accepted, emitted}`,
  `generated_spec`, `generated_greedy`, `spec_equals_greedy`, `first_mismatch`.
* `round_0/feats.npy` f32 [n_prompt][5][6656]: the target's `t_layer_inp[lid]` for lid 2,14,26,38,50, i.e. the residual stream
  entering layer lid = cb `l_out`, il = lid-1 (1, 13, 25, 37, 49) of `muse-glimmer.cpp` (`res->t_layer_inp[il] = inpL`, line 81;
  `inpL` is the previous layer's `l_out`). Concatenated in `target_layers` order = the `fc` input (33280).
* `round_0/inject/` (prompt injection), `round_0/block/` (first noise-block decode), `round_1/inject/` (injection of the 16 rows of
  the first verify batch) and `round_1/block/`: every named graph tensor of the drafter (`<name>-<il>.npy`, f32, shape = ne reversed;
  duplicate names get `#n`; ggml auto names `node_N`, `(view)` names and the KV cache views are skipped).
  inject: `inp_g_embeddings`, `Kcur_injected-il`, `Vcur_injected-il` (post k-norm and RoPE; `inp_target_features` is a graph input
  leaf, the eval callback never sees it: use `feats.npy`). block: `inp_noise_embd`, `noise_norm-il`, `attn_conv_in-il`, `Qcur/Kcur/Vcur-il`
  (post norm and RoPE), `kqv_out-il` (attention output BEFORE `wo`; the post-`wo` tensor is anonymous, see `attn_conv_out-il`),
  `attn_conv_out-il`, `ffn_inp-il`, `ffn_norm-il`, `ffn_conv_in-il`, `ffn_up/gate/swiglu/out-il`, `ffn_conv_out-il`, `l_out-il`,
  `result_norm`, `result_output` (f32 [16][202048]), `dflash2_lattice` ([16][6656]; row 0 zero, row i = 16 candidate ids as f32, then
  the 16x16 scores of the walk, zero padded).
* Dumped decodes split the graph at every named node, so they are not bit-identical to the unsplit production kernels.
