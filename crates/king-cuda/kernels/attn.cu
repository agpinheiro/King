// Full-attention layer, decode de 1 token (qwen4exp): 16 heads q, 2 heads kv, head dim 256.
// F2 = correto antes de rapido. KV cache f16, layout [kv_head][cell][256], ou q4_0 (kvq4.cuh) com kvm != 0:
// kvm = 1 q4_0, 3 q4_0 com rotacao de Hadamard (q e K por 256, V por blocos de 64, saida desfeita com a de 64).
#include <cuda_fp16.h>
#include "kvq4.cuh"

#define HD 256
#define NH 16
#define NKV 2
#define NROT 64

// Imagens (M-RoPE): o texto depois delas gira na posicao `celula - g_rdel` (o host grava, Model::rope_sync); as colunas
// do prefill com imagem trazem (t, y, x) proprias em `r4`. O par p gira com a componente p % 3 (IMROPE [11, 11, 10]).
__device__ unsigned g_rdel;
__device__ __forceinline__ float rope_pos(unsigned pos, const unsigned* r4, int p) { return r4 ? (float)r4[p % 3] : (float)(pos - g_rdel); }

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
                                     float* q_normed, float* q_rope, float* k_normed, const unsigned* posp, int kvm, const unsigned* r4) {
    __shared__ float sm[8], y[HD], z[HD];
    if (posp) pos = *posp;                     // posicao vinda de um escalar de dispositivo (CUDA graph)
    int b = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (b >= NH + NKV) {                       // V: so grava no cache
        int h = b - NH - NKV;
        if (!kvm) { vc[((size_t)h * max_ctx + pos) * HD + t] = __float2half(vraw[h * HD + t]); return; }
        if (warp < 4) {                        // q4_0: um warp por bloco de rotacao de 64 (2 blocos q4_0)
            float v[2] = {vraw[h * HD + warp * 64 + 2 * lane], vraw[h * HD + warp * 64 + 2 * lane + 1]};
            if (kvm & 2) fwht_warp<2>(v, lane);
            q4_warp<2>(v, lane, kv_nib(vc, max_ctx, h, pos) + 32 * warp, kv_sc(vc, max_ctx, h, pos) + 2 * warp);
        }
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
        float th = rope_pos(pos, r4, t) * powf(base, -(float)t / (NROT / 2));
        float s, c;
        sincosf(th, &s, &c);
        o = y[t] * c - y[t + NROT / 2] * s;
    } else if (t < NROT) {
        int p = t - NROT / 2;
        float th = rope_pos(pos, r4, p) * powf(base, -(float)p / (NROT / 2));
        float s, c;
        sincosf(th, &s, &c);
        o = y[p] * s + y[t] * c;
    }
    if (!kvm) {
        if (isq) q_rope[b * HD + t] = o;
        else kc[((size_t)(b - NH) * max_ctx + pos) * HD + t] = __float2half(o);
        return;
    }
    z[t] = o;                                  // q4_0: q e K rodados por Hadamard 256 (warp 0), K quantizado no cache
    __syncthreads();
    if (warp == 0) {
        float r[8];
        for (int i = 0; i < 8; i++) r[i] = z[lane * 8 + i];
        if (kvm & 2) fwht_warp<8>(r, lane);
        if (isq) for (int i = 0; i < 8; i++) q_rope[b * HD + lane * 8 + i] = r[i];
        else q4_warp<8>(r, lane, kv_nib(kc, max_ctx, b - NH, pos), kv_sc(kc, max_ctx, b - NH, pos));
    }
}

// Atencao causal densa de 1 token sobre n celulas. Um bloco por cabeca q, 256 threads.
// smem dinamico: n floats (scores). pregate/gated: [16][256].
__device__ void attn_decode_b(const float* q, const float* qfull, const __half* kc, const __half* vc,
                                       unsigned max_ctx, unsigned n, float scale,
                                       float* pregate, float* gated, int emu, const unsigned* posp, int kvm) {
    extern __shared__ float sc[];
    if (posp) n = *posp + 1;                   // idem; smem dinamica tem que cobrir o maximo (attn::MAX_CELLS)
    __shared__ float sm[8], qs[HD];
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __half* K = kc + (size_t)(h / (NH / NKV)) * max_ctx * HD;
    const __half* V = vc + (size_t)(h / (NH / NKV)) * max_ctx * HD;
    // emu (QR_Q8_1=1): o llama.cpp na 3090 usa o kernel MMA f16: Q em f16, P = exp(S - (max + 3*ln2)) em f16 no P*V,
    // soma das linhas em f32 sobre o P sem arredondar.
    qs[t] = emu ? __half2float(__float2half(q[h * HD + t])) : q[h * HD + t];
    __syncthreads();
    const int kvh = h / (NH / NKV);
    if (!kvm) for (unsigned j = warp; j < n; j += 8) {   // um warp por chave
        float a = 0.f;
        for (int d = lane; d < HD; d += 32) a += qs[d] * __half2float(K[(size_t)j * HD + d]);
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sc[j] = a * scale;
    } else {                                   // q4_0: a lane le os bytes [4 lane, 4 lane + 4) = elementos qo + i e qo + 16 + i
        const int qo = 32 * (lane >> 2) + 4 * (lane & 3);
        float q8[8];
        for (int i = 0; i < 4; i++) { q8[i] = qs[qo + i]; q8[4 + i] = qs[qo + 16 + i]; }
        for (unsigned j = warp; j < n; j += 8) {
            const unsigned w = ((const unsigned*)kv_nib((void*)kc, max_ctx, kvh, j))[lane];
            float a = 0.f;
            for (int i = 0; i < 4; i++) a += q4n(w, 8 * i) * q8[i] + q4n(w, 8 * i + 4) * q8[4 + i];
            a *= __half2float(kv_sc((void*)kc, max_ctx, kvh, j)[lane >> 2]);
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) sc[j] = a * scale;
        }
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
    if (!kvm) for (unsigned j = 0; j < n; j++) acc += (emu ? __half2float(__float2half(sc[j])) : sc[j]) * __half2float(V[(size_t)j * HD + t]);
    else for (unsigned j = 0; j < n; j++)
        acc += (emu ? __half2float(__float2half(sc[j])) : sc[j]) * __half2float(kv_sc((void*)vc, max_ctx, kvh, j)[t >> 5])
               * q4n(kv_nib((void*)vc, max_ctx, kvh, j)[16 * (t >> 5) + (t & 15)], t & 16 ? 4 : 0);
    acc /= s;
    if (kvm & 2) {                             // desfaz a rotacao de V (blocos de 64) antes do gate
        __syncthreads();
        qs[t] = acc;
        __syncthreads();
        if (warp < 4) { float v[2] = {qs[warp * 64 + 2 * lane], qs[warp * 64 + 2 * lane + 1]}; fwht_warp<2>(v, lane); qs[warp * 64 + 2 * lane] = v[0]; qs[warp * 64 + 2 * lane + 1] = v[1]; }
        __syncthreads();
        acc = qs[t];
    }
    float g = qfull[h * 2 * HD + HD + t];
    pregate[h * HD + t] = acc;
    gated[h * HD + t] = acc / (1.f + __expf(-g));
}

extern "C" __global__ void attn_prep(const float* qfull, const float* kraw, const float* vraw,
                                     const float* qw, const float* kw, unsigned pos, float base, float eps,
                                     __half* kc, __half* vc, unsigned max_ctx,
                                     float* q_normed, float* q_rope, float* k_normed, const unsigned* posp, int kvm) {
    attn_prep_b(qfull, kraw, vraw, qw, kw, pos, base, eps, kc, vc, max_ctx, q_normed, q_rope, k_normed, posp, kvm, nullptr); }
extern "C" __global__ void attn_decode(const float* q, const float* qfull, const __half* kc, const __half* vc,
                                       unsigned max_ctx, unsigned n, float scale,
                                       float* pregate, float* gated, int emu, const unsigned* posp, int kvm) {
    attn_decode_b(q, qfull, kc, vc, max_ctx, n, scale, pregate, gated, emu, posp, kvm); }
// Token t = gridDim.y: qkv com stride 9216 (q 8192 | k 512 | v 512), posicao em posp[t], saidas por token.
// rp: (t, y, x, -) do rope por token ([T][4]) ou nulo (posp - g_rdel).
extern "C" __global__ void attn_prep_t(const float* qkv, const float* qw, const float* kw, float base, float eps,
                                       __half* kc, __half* vc, unsigned max_ctx,
                                       float* q_normed, float* q_rope, float* k_normed, const unsigned* posp, int kvm, const unsigned* rp) {
    const size_t b = blockIdx.y; const float* x = qkv + b * 9216;
    attn_prep_b(x, x + 8192, x + 8704, qw, kw, 0, base, eps, kc, vc, max_ctx, q_normed + b * 4096, q_rope + b * 4096, k_normed + b * 512, posp + b, kvm,
                rp ? rp + 4 * b : nullptr); }
extern "C" __global__ void attn_decode_t(const float* q, const float* qkv, const __half* kc, const __half* vc,
                                         unsigned max_ctx, float scale, float* pregate, float* gated, int emu, const unsigned* posp, int kvm) {
    const size_t b = blockIdx.y;
    attn_decode_b(q + b * 4096, qkv + b * 9216, kc, vc, max_ctx, 0, scale, pregate + b * 4096, gated + b * 4096, emu, posp + b, kvm); }
