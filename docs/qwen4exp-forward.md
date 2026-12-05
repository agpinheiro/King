# qwen4exp (Qwen4-35B-A3B) - single-token decode forward pass, as implemented in llama.cpp

Reference build: `E:\DEV\turboquant\llama.cpp` (arch `LLM_ARCH_QWEN4EXP`, "qwen4exp").
Model: `E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (+ shard 2 = `per_layer_token_embd` only).
Citations: `Q4E` = `llama.cpp/src/models/qwen4exp.cpp`. All other paths are relative to `llama.cpp/`.
Everything below was read from code or from the GGUF; items I could not settle are in section 9.

Conventions: GGUF/ggml shapes are written `[ne0, ne1, ...]`, ne0 = contiguous = the INPUT dim of a matmul
(`attn_q [2048, 8192]` = 2048 in, 8192 out).
RMSNorm(x, w) = x / sqrt(mean(x^2) + eps) * w, eps = `attention.layer_norm_rms_epsilon` = 1e-6 (Q4E:29; build_norm llama-graph.cpp:2026-2060).
All gammas are used AS STORED (no `1+w`; the converter already folded it - Q4E:374 comment; measured: hc norms mean 0.94, q_norm mean 1.30).
Activations are F32 between ops.

---------------------------------------------------------------------------------------------------

## 0. Topology in one paragraph

41 blocks in the GGUF: 40 trunk layers (blk.0..39) + 1 MTP block (blk.40) (`block_count=41`, `nextn_predict_layers=1`; trunk = `n_layer()`=40, Q4E:168).
The residual stream is NOT a vector but `hc=4` parallel streams `[n_embd=2048, 4]` ("hyper-connections"). There is no per-layer input norm and no
final output_norm: each sub-block (token mixer, MoE FFN, and the output head) is preceded by an "HC mixer" that RMS-norms each stream, gates it, and averages the 4 streams into one 2048-vector.
Token mixers: 30 gated-delta-net (GDN) layers + 10 full-attention layers (every 4th: il = 3,7,...,39) using a block-sparse "QSA" indexer.
FFN: every layer is MoE (256 experts, top-8, softmax router) + 1 sigmoid-gated shared expert.
One layer (il=1) additionally has the "PLE" n-gram hash-embedding module injected into the 4 streams before its HC mixer.

Layer index sets (GGUF `qwen4exp.attention.recurrent_layers`, Q4E:152; fallback rule `(il+1) % 4 != 0`):
- GDN (recurrent): il in {0,1,2, 4,5,6, 8,9,10, ..., 36,37,38} (30 layers).
- Full attention: il in {3,7,11,15,19,23,27,31,35,39} (10 layers) and the MTP block il=40.
- PLE: il = 1 only (`qwen4exp.ple.layers=[1]`, must be a GDN layer, Q4E:161-166).

---------------------------------------------------------------------------------------------------

## 1. hparams (GGUF metadata; "d" = default because key absent)

```
general.architecture                 = qwen4exp
qwen4exp.block_count                 = 41            (40 trunk + 1 nextn)
qwen4exp.context_length              = 1048576
qwen4exp.embedding_length            = 2048   (n_embd)
qwen4exp.attention.head_count        = 16
qwen4exp.attention.head_count_kv     = 2
qwen4exp.attention.key_length        = 256   value_length = 256
qwen4exp.attention.layer_norm_rms_epsilon = 1e-6
qwen4exp.rope.dimension_count        = 64    (n_rot; rotary applied to first 64 of 256 dims)
qwen4exp.rope.dimension_sections     = [11,11,10,0]   (IMROPE)
qwen4exp.rope.freq_base              = 1.0e7
(rope scaling keys absent -> no YaRN, freq_scale=1, ext_factor=0, attn_factor=1)
qwen4exp.expert_count                = 256   expert_used_count = 8
qwen4exp.expert_feed_forward_length  = 512   expert_shared_feed_forward_length = 512
(expert_weights_scale absent -> 0.0 -> NO extra scaling of router weights, llama-graph.cpp:2531; expert_weights_norm_eps absent -> clamp)
qwen4exp.nextn_predict_layers        = 1
qwen4exp.full_attention_interval     = 4
qwen4exp.attention.recurrent_layers  = [T,T,T,F] x10 , F        (len 41; index 40 = False)
qwen4exp.ssm.conv_kernel             = 4
qwen4exp.ssm.state_size              = 128   (head_k_dim = head_v_dim)
qwen4exp.ssm.group_count             = 16    (num_k_heads)
qwen4exp.ssm.time_step_rank          = 32    (num_v_heads)
qwen4exp.ssm.inner_size              = 4096  (= 32*128 = value_dim)
qwen4exp.hyper_connection.count      = 4     (hc)
qwen4exp.hyper_connection.low_rank   = 256   (hc_lr)
qwen4exp.attention.indexer.head_count  = 4
qwen4exp.attention.indexer.key_length  = 128
qwen4exp.attention.indexer.top_k       = 2048
qwen4exp.attention.compress_ratios   = 4 at il = 3,7,...,39 and 40, else 0     (kpool = 4; top_k % kpool == 0 required, Q4E:76)
qwen4exp.ple.layers                  = [1]
qwen4exp.ple.ngram_size              = 3
qwen4exp.ple.heads_per_ngram         = 8     -> ple_n_heads = (3-1)*8 = 16
qwen4exp.ple.conv_kernel             = 4
qwen4exp.ple.eos_token_id            = 248044          (== tokenizer padding id, NOT tokenizer eos 248046)
qwen4exp.ple.image_token_id          = 248056
qwen4exp.embedding_length_per_layer_input = 128        (ple_head_dim)
qwen4exp.ple.layer_multipliers       = [23703573157769, 20109073645365, 8052911324071]
qwen4exp.ple.head_offsets            = [0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
qwen4exp.ple.head_vocab_sizes        = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
vocab = 248320 ; tokenizer.ggml.model=gpt2, pre=qwen4 ; eos_token_id=248046 ; add_bos=False
no logit soft-cap, no embedding scale (build_inp_embd tok_scale=1.0), no attention soft-cap, no attention temperature.
```
Loader: Q4E:26-173. Derived: key_dim = 128*16 = 2048, value_dim = 128*32 = 4096, conv_dim = 2*2048+4096 = 8192, n_ff_exp = n_ff_shexp = 512, hc_dim = 8192.

---------------------------------------------------------------------------------------------------

## 2. Tensors (GGUF name, shape [in,out], dtype in this IQ4_XS file)

Global:
```
token_embd.weight           [2048, 248320]  Q5_K
output.weight               [2048, 248320]  Q6_K      (untied; fallback to token_embd otherwise, Q4E:194-197)
output_hc_norm.weight       [8192]          F32  (loaded as [2048,4])   = hc_head_norm
output_hc_down.weight       [8192, 256]     Q8_0                         = hc_head_down
output_hc_up.weight         [256, 8192]     Q8_0                         = hc_head_up
per_layer_token_embd.weight [128, 160003584] IQ4_NL  (shard 2; needed rows < 160003086; padded; no .scale tensor present)
```
Per layer il (all 41 blocks unless noted):
```
hc_attn_norm.weight          [8192] F32 (->[2048,4])      hc_ffn_norm.weight  [8192] F32 (->[2048,4])
hc_attn_down_inject.weight   [8192, 260] Q8_0  (output rows 0..255 = "down", rows 256..259 = "inject");  hc_ffn_down_inject.weight same
hc_attn_up.weight            [256, 8192]  Q6_K;   hc_ffn_up.weight [256, 8192] Q6_K
ffn_gate_inp.weight          [2048, 256]  F32   (router)
ffn_gate_exps.weight         [2048, 512, 256] IQ4_XS      ffn_up_exps.weight [2048,512,256] IQ4_XS
ffn_down_exps.weight         [512, 2048, 256] Q4_K        (separate gate/up; no merged gate_up in this file)
ffn_gate_shexp.weight        [2048, 512] Q8_0   ffn_up_shexp [2048,512] Q8_0   ffn_down_shexp [512,2048] Q8_0
ffn_gate_inp_shexp.weight    [2048] F32         (1-D vector, scalar gate)
```
GDN layers (30):
```
attn_qkv_gate.weight  [2048, 12288] Q5_K   (merged output rows [qkv(8192) | z(4096)]; Q4E:281)
ssm_conv1d.weight     [4, 8192] F32        (w[k, channel])
ssm_dt.bias           [32] F32      ssm_a [32] F32 (no ".weight"; negative = -exp(A_log), range -237..-0.005)
ssm_beta_alpha.weight [2048, 64] Q8_0      (output rows 0..31 = beta, 32..63 = alpha)
ssm_norm.weight       [128] F32
ssm_out.weight        [4096, 2048] Q8_0
```
Attention layers (10 trunk + blk.40; blk.40 is Q5_K for all matmuls):
```
attn_q.weight [2048, 8192] Q8_0 (8192 = 16 heads * (256 q + 256 gate), per-head interleaved)   attn_k [2048,512]  attn_v [2048,512]  attn_output [4096,2048]
attn_q_norm.weight [256] F32   attn_k_norm.weight [256] F32
indexer.q_proj.weight [2048, 512] BF16 (4 heads*128)   indexer.k_proj.weight [2048,128] BF16
indexer.q_norm.weight [128] F32   indexer.k_norm.weight [128] F32
```
PLE (blk.1 only):
```
ple_key.weight [2048, 8192] BF16    ple_value.weight [2048, 2048] BF16
ple_norm_key / ple_norm_query / ple_norm_conv .weight [8192] F32 (each used as [2048,4])
ple_conv1d.weight [4, 8192] F16     (loaded as [4,1,8192])
```
MTP block blk.40 extra (Q5_K except norms F32):
```
nextn.eh_proj.weight [4096, 2048]  nextn.enorm.weight [2048]  nextn.hnorm.weight [8192]->[2048,4]
nextn.hc_head_norm.weight [8192]->[2048,4]  nextn.hc_head_down.weight [8192,256]  nextn.hc_head_up.weight [256,8192]
```
Loader: Q4E:175-335. llama.cpp CUDA quantizes activations to Q8_1 for quantized-weight matmuls (relevant for bit matching, section 9).

---------------------------------------------------------------------------------------------------

## 3. Forward pass in execution order (one token, position `pos`)

Residual `R` has shape `[2048, 4]` (stream-major in memory: `R[s*2048 + e]`).

```
e   = dequant(token_embd[token])                       # [2048]   (Q4E:485, scale 1)
R   = broadcast e to 4 streams                         # Q4E:500  ("hc_init")
ple_emb = build_inp_ple()                              # [2048], before the layer loop (Q4E:480); see 4
for il in 0..39:
    if il == 1: R = PLE(R, ple_emb)                    # Q4E:514-516
    (a, inj_a) = HC_MIX(R, hc_attn_*)                  # a: [2048]  inj_a: [4]
    y = GDN(a, il)  if recurrent[il] else ATTN(a, il)  # [2048]
    R = HC_COMBINE(R, y, inj_a)
    (f, inj_f) = HC_MIX(R, hc_ffn_*)
    z = MOE_FFN(f, il)                                 # routed + shared
    R = HC_COMBINE(R, z, inj_f)
h_nextn = R flattened [8192]                            # kept for MTP (Q4E:566)
(c, _) = HC_MIX(R, output_hc_norm, output_hc_down, output_hc_up, no inject)   # Q4E:577
logits = output.weight @ c                              # [248320], no softcap/scale (Q4E:585)
```

### 3.1 HC_MIX (Q4E:361-428)
```
xn[s,:] = rms_norm(R[s,:]) * g[s,:]          # per stream over 2048; g = hc_*_norm viewed [4][2048]
xflat   = xn.reshape(8192)                   # stream-major
li      = (W_down_inject @ xflat) * (1/hc)   # [260]; head: li = (W_down @ xflat)*(1/4) [256], no inject
lo      = silu(li[0:256]);   inj_raw = li[256:260]
gate    = W_up @ lo                          # [8192] -> [4 streams][2048]
a[e]    = (1/4) * sum_s  xn[s,e] * sigmoid(gate[s,e])     # fused op dsv4_hc_pre_gated (ggml-cuda/dsv4-hc.cu:103-146)
return a, inj_raw
```
`a` is built from the normed/gated streams `xn`, not from R; there is no further norm before the token mixer or the MoE. The 1/hc scale applies to the whole 260-row product before the split (Q4E:386).

### 3.2 HC_COMBINE (Q4E:430-458)
```
w[s]       = 2 * sigmoid(inj_raw[s])          # [4]
R_new[s,:] = R[s,:] + y[:] * w[s]             # residual is the UN-normed R; y broadcast to all streams
```
(fused op dsv4_hc_post, comb=nullptr: dsv4-hc.cu:149-200; the 2*sigmoid is fused into the kernel, dsv4-hc.cu:189-190.)
Zero inject => w=1 => plain residual add. The attn-side inject comes from the HC_MIX before the mixer; the FFN-side inject from the HC_MIX run on R after the attention combine.

### 3.3 GDN layer (Q4E:1095-1225), decode (1 token)
State per layer: conv `[3 cols, 8192 ch]` (F32) and SSM `S[128(i), 128(col), 32 heads]` (F32).
```
qkvz   = attn_qkv_gate @ a          # [12288]; qkv = qkvz[0:8192], z = qkvz[8192:12288]   (Q4E:689-699)
ba     = ssm_beta_alpha @ a         # [64];   beta_raw = ba[0:32], alpha = ba[32:64]       (Q4E:1122-1128)
beta   = sigmoid(beta_raw)                                          # [32]
g      = softplus(alpha + ssm_dt.bias) * ssm_a                      # [32], <= 0 ; softplus(x)=log(1+exp(x))   (Q4E:1142-1147)
x_in   = concat(conv_state[3 cols], qkv)        # 4 columns per channel, oldest..newest
conv_state_new = last 3 columns of x_in         # stores PRE-conv qkv   (Q4E:1412-1414)
c[ch]  = silu( sum_{k=0..3} ssm_conv1d[k,ch] * x_in[ch, k] )        # k=3 multiplies the current token   (ggml_ssm_conv)
q = c[0:2048]->[16,128]   k = c[2048:4096]->[16,128]   v = c[4096:8192]->[32,128]      (Q4E:1178-1194)
q = q / sqrt(sum(q_h^2) + 1e-6) per head (128); same for k       # build_gdn_l2_norm, models.h:14-18
# gated delta rule per v-head h (0..31); the q/k head used is hk = h % 16   (gated_delta_net.cu: iq1 = h_idx % neqk1; NOT h/2)
d   = exp(g[h])
kv  = S_h^T k_hk                        # kv[col] = sum_i S[i,col]*k[i]   (old S)
delta[col] = (v_h[col] - d*kv[col]) * beta[h]
S_h = d*S_h + outer(k_hk, delta)        # S[i,col] = d*S[i,col] + k[i]*delta[col]
o_h[col] = (sum_i S_h[i,col]*q_hk[i]) / sqrt(128)                    # scale = 1/sqrt(S_v), gated_delta_net.cu:435
o_h = rms_norm(o_h over 128, ssm_norm) * sigmoid(z_h)                # z_h = z[h*128:(h+1)*128]; SIGMOID gate, not silu (Q4E:714-724)
y   = ssm_out @ concat_h(o_h)            # [4096] -> [2048]
```
Kernel reference: ggml/src/ggml-cuda/gated_delta_net.cu:166-215 (non-KDA branch, scalar g per head). Memory layout of S in the kernel: element (i,col) at `col*128 + i`.

### 3.4 Full attention layer (Q4E:1018-1093)
```
Qf   = attn_q @ a               # [8192] viewed [16 heads][512] ; per head: q = [0:256], gate = [256:512]  (Q4E:1037-1059)
q    = rms_norm(q_h, attn_q_norm)       per head, 256 dims        (Q4E:1042)
k    = attn_k @ a -> [2,256]; k = rms_norm(k_h, attn_k_norm) per kv head   (Q4E:1051-1052)
v    = attn_v @ a -> [2,256]    (no norm)
q,k  = IMROPE(q,k,pos)          # 3.4.1 ; v untouched
write (k, v) into this layer's KV cache at the token's cell
kq_scale = 1/sqrt(256) = 0.0625          (f_attention_scale=0 -> default, Q4E:1072)
for head h in 0..15, kv head = h / 8 :   # contiguous GQA groups
    s_j = kq_scale * q_h . K[kvh, j] for j in SELECTED cells (3.5, includes the token itself), softmax over j, o_h = sum_j p_j V[kvh,j]
o   = o * sigmoid(gate)                 # elementwise over 4096 (Q4E:1083-1086)
y   = attn_output @ o                   # [4096] -> [2048]
```
No sinks, no biases, no softcap, no sliding window.

#### 3.4.1 RoPE (IMROPE), n_rot = 64, base 1e7
`build_rope` -> `ggml_rope_multi` type IMROPE (llama-model.cpp:3987-3989; llama-graph.cpp:1860-1876). Position input is `[4*n_tokens]`; text tokens are expanded to `[p,p,p,0]` (llama-graph.cpp:281-298). With sections [11,11,10,0] only components t/h/w are ever selected for the 32 pairs (rope.cu:203-228), so for text every pair uses theta from `pos`.
```
for pair p in 0..31:   theta_p = pos * 1e7^(-2p/64)         (theta_scale = base^(-2/n_dims), rope.cu:294)
   (x[p], x[p+32]) -> (x[p]*cos - x[p+32]*sin,  x[p]*sin + x[p+32]*cos)     # NEOX-style pairing, rope.cu:312-319
dims 64..255 of each head unchanged.
```
The same op (same base/type/n_rot=64) is used for indexer q and pooled keys on 128-dim vectors (rotates dims 0..63 only) (Q4E:862,876).

### 3.5 QSA (indexer) - block-sparse selection (Q4E:821-956), on EVERY attention layer incl. blk.40
Pools of kpool=4 cells in cache order from the sequence start ("by_order"). Token with 0-based rank r:
- visible complete pools: nv = floor((r+1)/4) (pool j = ranks 4j..4j+3); tail = ranks r-k for k < (r+1) mod 4 (llama-memory-hybrid-idx.cpp:924-928, 975-1000). Complete pools + tail = all cells 0..r.
- selected cells = cells of the top `min(n_pool, 2048/4 = 512)` pools by score, plus the tail. The selection REPLACES the kq mask (-inf elsewhere, 0 selected). So while nv <= 512 (~2048 tokens) attention is exactly dense causal; beyond that it is sparse.
```
k_raw[t]  = index_k_proj @ a_t                       # [128]; cached in row [k_raw | pooled]; NO norm, NO rope on the raw key
pooled[j] = rope( rms_norm( mean_{m in pool j} k_raw[m], index_k_norm ), pos = position of the FIRST member of pool j )   # computed when the pool completes, cached (Q4E:849-871)
q_i[h]    = rope( rms_norm( (index_q_proj @ a).view(4,128)[h], index_q_norm ), pos_current )          # Q4E:873-877
score[j]  = (1/sqrt(128)) * sum_{h<4} max(0, q_i[h] . pooled[j])  + mask[j]  (mask -inf for non-visible pools)   # head weights all 1/sqrt(128), Q4E:881; CPU ref ggml-cpu/ops.cpp:12719-12790
top       = top_k(score, min(n_pool,512))             # unordered; non-visible (-inf) picks are discarded (Q4E:935-947)
```
Attention is permutation invariant over the selected set. When KV is quantized, q/k/v are Hadamard-rotated on this path too (Q4E:970-977).

### 3.6 KV cache contents per token (per attention layer)
- K `[2 kv heads, 256]` post-norm, post-RoPE; V `[2,256]` (f16 default): 1024 elements/token/layer; 10 trunk layers => 10240 el/token (20 KiB f16). blk.40 has its own KV in the separate MTP context.
- Indexer cache row per token per attention layer: `2*128` floats `[k_raw | pooled]` (pooled slot lives in the last member's row of a complete pool; llama-memory-hybrid-idx.cpp:55,872).
- Each cell also stores its token id (`ext.tok`), used by the PLE hash.
- Quantized KV only: q/k rotated by Hadamard n_rot_k=256, v by n_rot_v=64, output un-rotated by the V rotation (llama-kv-cache.cpp:311-345; Q4E:1011-1013). Orthogonal, so mathematically neutral; skip with an f16/f32 KV reference.

### 3.7 MoE FFN (Q4E:1227-1281; build_moe_ffn llama-graph.cpp:2409-2790)
```
logits  = ffn_gate_inp @ f                      # [256], F32 weight
p       = softmax(logits)                       # over all 256; no bias, no group routing
idx     = top8(p)                               # selection on p itself
wts     = p[idx];  wts = wts / max(sum(wts), 6.1035e-5)     # norm_w = true; expert_weights_scale = 0 -> no extra scale
for e in idx:  d_e = ffn_down_exps[e] @ ( silu(ffn_gate_exps[e] @ f) * (ffn_up_exps[e] @ f) ) ; acc += wts[e]*d_e
shared: sh = ffn_down_shexp @ ( silu(ffn_gate_shexp @ f) * (ffn_up_shexp @ f) )
        sg = sigmoid(dot(ffn_gate_inp_shexp, f))        # scalar per token
out     = acc + sg * sh
```
No swiglu clamp (default 0), no biases.

---------------------------------------------------------------------------------------------------

## 4. PLE / n-gram hash embedding (input stage)

Host-side hash: `llm_graph_input_qwen4exp_ple::set_input` (Q4E:1311-1382); gather: `build_inp_ple` (Q4E:1419-1440).
```
ctx[0] = token_t
for s in 1..2:  tok = token at position t-s of the SAME sequence (from KV cell ext.tok; includes tokens of the current ubatch);
                missing predecessor counts as EOS;
                cut = cut || missing || tok == 248044;   ctx[s] = cut ? 248044 : tok
   (an EOS in the window replaces itself and everything older by EOS; the current token being EOS does not cut)
for n in 2..3:                                  # bigram, trigram
    mixed = ctx[0]*M[0]; for j in 1..n-1: mixed ^= ctx[j]*M[j]          # uint64; M = layer_multipliers; max product 248320*2.37e13 < 2^64, no wraparound
    for g in 0..7:  h = (n-2)*8 + g ;  row[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h]
emb = concat_{h=0..15} dequant(per_layer_token_embd[row[h]])            # each row 128 floats (IQ4_NL) -> [2048], head 0 first
```
Heads 0..7 are bigram heads (token, prev), heads 8..15 trigram heads (token, prev, prev2); the 8 heads of a gram share `mixed` but use different prime moduli/offsets. Image/embedding-input tokens hash as id 248056 (image_token_id; EOS if absent). One sequence per token required.

Injection (only layer il=1, before its hc_attn mixer; Q4E:1442-1514). `R` = `[2048,4]`:
```
key   = ple_key @ emb  -> [8192] viewed [4][2048]      value = ple_value @ emb -> [2048]
key   = rms_norm_per_stream(key)   * ple_norm_key
query = rms_norm_per_stream(R)     * ple_norm_query
s[st] = sum_e key[st,e]*query[st,e] / sqrt(2048)                       # [4]
gate[st] = sigmoid( sign(s) * sqrt(max(|s|, 1e-6)) )
gated[st,:] = value[:] * gate[st]                                      # value broadcast to 4 streams
nrm   = rms_norm_per_stream(gated) * ple_norm_conv                     # [4][2048] = 8192 channels
conv[c,t] = sum_{k=0..3} ple_conv1d[k,c] * nrm[c, t-(3-k)*3]           # depthwise causal, kernel 4, DILATION 3 (= ngram_size); history of 9 previous nrm vectors per sequence (zero at start)
conv  = silu(conv)
R_new = R + gated + conv                                                # Q4E:1513
```
The conv history stores the normed `nrm` (pre-conv). Only layer 1 has PLE.

---------------------------------------------------------------------------------------------------

## 5. Output
`c = HC_MIX(R, output_hc_norm, output_hc_down(256 rows), output_hc_up)` (formula 3.1 without inject; this IS the final norm - no output_norm tensor); `logits = output.weight @ c` (248320). No scaling/soft-capping. (Q4E:576-587)

---------------------------------------------------------------------------------------------------

## 6. MTP block (blk.40, "nextn"), `graph_mtp` Q4E:590-679

Inputs per MTP step at position P: (a) `h` = trunk `h_nextn` of position P-1, i.e. the 4-stream residual after layer 39 BEFORE the output mixer, flat 8192 (Q4E:566); (b) the token id x_P at position P. It predicts the token at P+1.
```
hn  = rms_norm_per_stream(h.view[4][2048]) * nextn.hnorm          # [4][2048]
en  = rms_norm(tok_embd[x_P]) * nextn.enorm  (2048) -> repeated to 4 streams
R   = eh_proj @ concat(en ; hn)   per stream   # feature concat [en(2048) ; hn(2048)] = 4096 -> 2048 (e first) (Q4E:645-650)
# one ordinary layer il=40: HC_MIX(attn) -> full ATTN with QSA (own KV + indexer cache) -> HC_COMBINE -> HC_MIX(ffn) -> MoE(+shared) -> HC_COMBINE   (no PLE, no GDN)
h_nextn_mtp = R flattened [8192]          # becomes `h` of the next draft step     (Q4E:663-667)
c = HC_MIX(R, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)
logits = output.weight @ c    (shares trunk output matrix and token_embd)
```
Driver (common/speculative.cpp:2075-2300): MTP runs in a separate context holding only blk.40 (llama-model.cpp:3461-3466: attn KV + indexer cache for il>=40, no recurrent state). `process()` (catch-up) feeds every target token x_{p+1} paired with the target's h_p (shifted by one; first token of a batch uses stashed `pending_h`) so the MTP KV covers all positions. `draft()` starts from (`id_last` at `pos0`, `pending_h`), samples a draft token from MTP logits, then feeds (drafted token, MTP's own h_nextn) to the next step. Verification decodes the drafted tokens as a batch on the target (GDN state replay/rollback, `rs_replay`).

---------------------------------------------------------------------------------------------------

## 7. State per sequence
- GDN layers (30): conv `[3,8192]` F32 + SSM `[128,128,32]` F32 (524288 floats = 2 MiB) each.
- PLE (il=1): conv history `[9, 8192]` F32 (`ple_conv_state`, llama-hparams.cpp:~283).
- Attention layers (10 + MTP's 1): K/V cache + indexer cache + token ids.

---------------------------------------------------------------------------------------------------

## 8. Distinct GPU ops per token (fusion guide). `fused_dsv4_hc_pre/post = true`, `fused_top_k_mask = true` (llama-context.cpp:309-315)

HC_MIX (x2 per layer, +1 head): rms_norm*gamma -> mul_mat Q8_0 [8192->260] -> scale(1/4) -> silu(256 rows) -> mul_mat Q6_K [256->8192] -> dsv4_hc_pre_gated (sigmoid*xn, mean over 4); inject = view of the 4 rows.
HC_COMBINE: sigmoid*2 + dsv4_hc_post (one kernel; reads R, y, inj; writes R').

GDN layer: mul_mat Q5_K [2048->12288] ; mul_mat Q8_0 [2048->64] ; sigmoid(beta) ; add(dt)+softplus+mul(ssm_a) ; conv-state gather + concat ; ssm_conv(+silu) ; q,k L2 norm (rms_norm+scale x2) ; gated_delta_net ; cpy new SSM state ; cpy new conv state ; rms_norm*mul(ssm_norm) ; sigmoid(z)*mul ; mul_mat Q8_0 [4096->2048].

Attention layer: indexer: mul_mat BF16 k_proj [2048->128], concat+cpy into idx cache, gather rows of new pool, sum+scale+rms_norm*mul+rope, scatter into cache, gather pooled keys, mul_mat BF16 q_proj [2048->512], rms_norm*mul, rope, lightning_indexer (lightning-indexer.cu), top_k (top-k.cu), top_k_mask (top-k-mask.cu) -> kq mask ; mul_mat Q8_0 wq/wk/wv, rms_norm*mul on q and k, rope (k fused with set_rows into the cache), [fwht Hadamard on q/k/v if KV quantized, fwht.cu], cpy v, flash_attn_ext (GQA 16/2, d=256, f16 mask), sigmoid(gate)*mul, mul_mat Q8_0 wo.

MoE FFN: mul_mat F32 router ; topk_moe fused (softmax + top-8 + normalize, topk-moe.cu) ; mul_mat_id gate IQ4_XS ; mul_mat_id up IQ4_XS ; swiglu ; mul_mat_id down Q4_K ; mul by weights + sum over 8 (moe-weighted-reduction.cu) ; shared expert: 2 mul_mat Q8_0 + swiglu + mul_mat Q8_0 ; mul_mat F32 [2048->1] + sigmoid + mul ; add.

PLE layer (il=1) extra: mul_mat BF16 [2048->8192], mul_mat BF16 [2048->2048], 3 grouped rms_norm*mul, mul+sum_rows+scale, abs/clamp/sqrt/sgn/sigmoid, repeat+mul, conv-state concat + im2col + mul_mat + permute, silu, adds.

Output: head HC_MIX, mul_mat Q6_K [2048->248320].

Runs on CPU / host during decode:
- PLE hash + row indices (`set_input`, host: ggml has no int64/xor) and `get_rows` on `per_layer_token_embd` (160M rows, ~10.9 GB IQ4_NL, lazily read / prefetched with `llama_prefetch_rows`; input-layer tensor, so the gather runs on the CPU backend and the 2048-float result is copied H2D). A reimplementation can keep the table in host RAM/mmap, dequantise 16 rows (4 IQ4_NL blocks of 32 each) on CPU, upload 8 KiB.
- QSA bookkeeping inputs built on host each step: `pool_cells`, `pool_idxs`, `pool_mask`, `tail_idxs`, `new_pool_idxs/rep/pos`, `k_idxs` (llama-memory-hybrid-idx.cpp:750-1010). They define cell order and pool membership.
- Token-embedding `get_rows` is pinned to the start of the graph in a host buffer (llama-graph.cpp:2848-2858); where it physically runs depends on offload settings (not verified).

---------------------------------------------------------------------------------------------------

## 9. Open questions / not determined with certainty

1. No qwen4exp converter in this repo (`convert_hf_to_gguf.py` has none), so HF-side weight mapping (V/K head interleave, `1+w` folding, `ssm_a=-exp(A_log)`) is inferred from graph, comments and tensor statistics. The GDN q/k head map `hk = h % 16` is what the CUDA kernel does; an HF `repeat_interleave` reference would use `h/2`, so the converter must have permuted: follow llama.cpp.
2. Only the CUDA non-KDA branch of gated_delta_net was read; CPU kernels not checked (equal by construction).
3. Tie-breaking in MoE top-8 (topk_moe.cu) and in the indexer `top_k` (unordered) is unspecified; ties only matter at exactly equal scores.
4. Precision: llama.cpp quantizes activations to Q8_1 for quantized matmuls and uses F16 flash-attention (f16 mask); bit-exact comparison needs the same, otherwise compare with tolerance (cosine / argmax agreement per layer on `l_last`).
5. I did not read topk_moe.cu to confirm the fused kernel uses the same 6.1035e-5 clamp as the graph-level fallback (llama-graph.cpp:2530-2540).
6. `swiglu_clamp_exp`, `expert_weights_scale`, `f_attention_scale` assumed 0/default because the keys are absent in the GGUF; I did not trace every loader that could set them for this arch.
7. Where `token_embd` get_rows runs (CPU vs GPU) depends on `-ngl`/offload config; not verified.
8. QSA pool membership relies on "cache order" cell ranks (`kpool_rank`); for an append-only single sequence this equals the position index. After context shift / speculative rollback (`seq_rm`) pools are re-derived; I did not trace `kpool_build_state` nor the exact re-pool moment (`is_new`/generation). For append-only decode: pool j is pooled when its 4th token is processed.
9. Pooled-key rope position = position of the pool's FIRST member (llama-memory-hybrid-idx.cpp:883-890) while q uses the current position; the y/x components for text are assumed equal to pos (not verified; irrelevant with sections [11,11,10,0] only if all three equal pos).
10. MTP (h, token) alignment inferred from `process()`/`draft()` comments ("pair (h_p, x_{p+1}) at MTP pos p+1"); MTP KV position bookkeeping across rejected drafts not traced.
11. `ple.eos_token_id=248044` equals the tokenizer padding id (metadata only).
12. Native `context_length` is 1,048,576 with no rope-scaling keys: nothing beyond base 1e7 needed.
