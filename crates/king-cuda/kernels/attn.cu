// Full-attention layer, decode de 1 token (qwen4exp): 16 heads q, 2 heads kv, head dim 256.
// F2 = correto antes de rapido. KV cache f16, layout [kv_head][cell][256].
#include <cuda_fp16.h>

#define HD 256
#define NH 16
#define NKV 2
#define NROT 64

// Soma de bloco (256 threads); `sm` com >= 8 floats. Devolve a soma a todas as threads.
__device__ float block_sum(float v, float* sm) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; i++) t += sm[i];
    return t;
}

// Um bloco por cabeca: [0,16) q, [16,18) k, [18,20) v. 256 threads.
// qfull: [16][512] (por cabeca: q[0:256] | gate[256:512]); kraw/vraw: [2][256].
// IMROPE de texto (t=h=w=pos): par p em 0..31 gira (x[p], x[p+32]) com theta = pos * base^(-p/32).
__device__ void attn_prep_b(const float* qfull, const float* kraw, const float* vraw,
                                     const float* qw, const float* kw, unsigned pos, float base, float eps,
                                     __half* kc, __half* vc, unsigned max_ctx,
                                     float* q_normed, float* q_rope, float* k_normed, const unsigned* posp) {
    __shared__ float sm[8], y[HD];
    if (posp) pos = *posp;                     // posicao vinda de um escalar de dispositivo (CUDA graph)
    int b = blockIdx.x, t = threadIdx.x;
    if (b >= NH + NKV) {                       // V: so grava no cache
        int h = b - NH - NKV;
        vc[((size_t)h * max_ctx + pos) * HD + t] = __float2half(vraw[h * HD + t]);
        return;
    }
    bool isq = b < NH;
    const float* x = isq ? qfull + b * 2 * HD : kraw + (b - NH) * HD;
    const float* w = isq ? qw : kw;
    float v = x[t];
    float ss = block_sum(v * v, sm);
    y[t] = v * rsqrtf(ss / HD + eps) * w[t];
    __syncthreads();
    float* nrm = isq ? q_normed + b * HD : k_normed + (b - NH) * HD;
    nrm[t] = y[t];
    float o = y[t];
    if (t < NROT / 2) {
        float th = (float)pos * powf(base, -(float)t / (NROT / 2));
        float s, c;
        sincosf(th, &s, &c);
        o = y[t] * c - y[t + NROT / 2] * s;
    } else if (t < NROT) {
        int p = t - NROT / 2;
        float th = (float)pos * powf(base, -(float)p / (NROT / 2));
        float s, c;
        sincosf(th, &s, &c);
        o = y[p] * s + y[t] * c;
    }
    if (isq) q_rope[b * HD + t] = o;
    else kc[((size_t)(b - NH) * max_ctx + pos) * HD + t] = __float2half(o);
}

// Atencao causal densa de 1 token sobre n celulas. Um bloco por cabeca q, 256 threads.
// smem dinamico: n floats (scores). pregate/gated: [16][256].
__device__ void attn_decode_b(const float* q, const float* qfull, const __half* kc, const __half* vc,
                                       unsigned max_ctx, unsigned n, float scale,
                                       float* pregate, float* gated, int emu, const unsigned* posp) {
    extern __shared__ float sc[];
    if (posp) n = *posp + 1;                   // idem; smem dinamica tem que cobrir o maximo (12288 celulas)
    __shared__ float sm[8], qs[HD];
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __half* K = kc + (size_t)(h / (NH / NKV)) * max_ctx * HD;
    const __half* V = vc + (size_t)(h / (NH / NKV)) * max_ctx * HD;
    // emu (QR_Q8_1=1): o llama.cpp na 3090 usa o kernel MMA f16: Q em f16, P = exp(S - (max + 3*ln2)) em f16 no P*V,
    // soma das linhas em f32 sobre o P sem arredondar.
    qs[t] = emu ? __half2float(__float2half(q[h * HD + t])) : q[h * HD + t];
    __syncthreads();
    for (unsigned j = warp; j < n; j += 8) {   // um warp por chave
        float a = 0.f;
        for (int d = lane; d < HD; d += 32) a += qs[d] * __half2float(K[(size_t)j * HD + d]);
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (unsigned j = t; j < n; j += 256) m = fmaxf(m, sc[j]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    m = sm[0];
    for (int i = 1; i < 8; i++) m = fmaxf(m, sm[i]);
    __syncthreads();
    float s = 0.f;
    for (unsigned j = t; j < n; j += 256) { float e = emu ? expf(sc[j] - (m + 3.0f * 0.6931f)) : __expf(sc[j] - m); sc[j] = e; s += e; }
    s = block_sum(s, sm);
    __syncthreads();
    float acc = 0.f;
    for (unsigned j = 0; j < n; j++) acc += (emu ? __half2float(__float2half(sc[j])) : sc[j]) * __half2float(V[(size_t)j * HD + t]);
    acc /= s;
    float g = qfull[h * 2 * HD + HD + t];
    pregate[h * HD + t] = acc;
    gated[h * HD + t] = acc / (1.f + __expf(-g));
}

extern "C" __global__ void attn_prep(const float* qfull, const float* kraw, const float* vraw,
                                     const float* qw, const float* kw, unsigned pos, float base, float eps,
                                     __half* kc, __half* vc, unsigned max_ctx,
                                     float* q_normed, float* q_rope, float* k_normed, const unsigned* posp) {
    attn_prep_b(qfull, kraw, vraw, qw, kw, pos, base, eps, kc, vc, max_ctx, q_normed, q_rope, k_normed, posp); }
extern "C" __global__ void attn_decode(const float* q, const float* qfull, const __half* kc, const __half* vc,
                                       unsigned max_ctx, unsigned n, float scale,
                                       float* pregate, float* gated, int emu, const unsigned* posp) {
    attn_decode_b(q, qfull, kc, vc, max_ctx, n, scale, pregate, gated, emu, posp); }
// Token t = gridDim.y: qkv com stride 9216 (q 8192 | k 512 | v 512), posicao em posp[t], saidas por token.
extern "C" __global__ void attn_prep_t(const float* qkv, const float* qw, const float* kw, float base, float eps,
                                       __half* kc, __half* vc, unsigned max_ctx,
                                       float* q_normed, float* q_rope, float* k_normed, const unsigned* posp) {
    const size_t b = blockIdx.y; const float* x = qkv + b * 9216;
    attn_prep_b(x, x + 8192, x + 8704, qw, kw, 0, base, eps, kc, vc, max_ctx, q_normed + b * 4096, q_rope + b * 4096, k_normed + b * 512, posp + b); }
extern "C" __global__ void attn_decode_t(const float* q, const float* qkv, const __half* kc, const __half* vc,
                                         unsigned max_ctx, float scale, float* pregate, float* gated, int emu, const unsigned* posp) {
    const size_t b = blockIdx.y;
    attn_decode_b(q + b * 4096, qkv + b * 9216, kc, vc, max_ctx, 0, scale, pregate + b * 4096, gated + b * 4096, emu, posp + b); }
