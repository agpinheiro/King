// Muse Glimmer 1.5 (muse-glimmer, llama.cpp src/models/muse-glimmer.cpp): kernels do decode de 1 token (F2).
// Formas fixas: n_embd 6656, 32 heads q, 2 heads kv (GQA 16), head 128. KV f16, layout [kv_head][cell][128];
// camada SWA = anel de `cells` = janela (a celula de pos e pos % cells), global = cells >= contexto.
// Posicao e token vem de escalares do dispositivo (o decode inteiro e gravado num CUDA graph).
#include <cuda_fp16.h>
#include <math.h>
#include "xq8.cuh"

#define NE 6656
#define HD 128
#define NH 32
#define NKV 2
#define GQA (NH / NKV)
#define ACH 64  // chaves por bloco na atencao (split-K)

// Soma de bloco; `sm` com blockDim/32 floats. Devolve a soma a todas as threads.
__device__ float bsum(float v, float* sm) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += sm[i];
    return t;
}

#define PER ((NE + 1023) / 1024)  // elementos por thread nos kernels de 1 bloco de 1024

__constant__ float IQ4NL[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

// x = rms_norm(token_embd[*tokp]) sem peso (embd_norm). token_embd IQ4_XS: 26 blocos de 136 B por linha.
// 1 bloco de 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) muse_embed(const unsigned char* tbl, const int* tokp, float eps, float* x) {
    __shared__ float sm[32];
    const unsigned char* row = tbl + (size_t)(*tokp) * (NE / 256) * 136;
    float v[PER], ss = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        v[k] = 0.f;
        if (e < NE) {
            const unsigned char* b = row + (e / 256) * 136;
            const int i = e % 256, ib = i / 32, j = i % 32;
            const float d = __half2float(*(const __half*)b);
            const unsigned sh = *(const unsigned short*)(b + 2);
            const int ls = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
            const unsigned char q = b[8 + 16 * ib + (j % 16)];
            v[k] = d * (float)(ls - 32) * IQ4NL[j < 16 ? (q & 0xF) : (q >> 4)];
        }
        ss += v[k] * v[k];
    }
    const float r = rsqrtf(bsum(ss, sm) / NE + eps);
#pragma unroll
    for (int k = 0; k < PER; k++) { const int e = threadIdx.x + 1024 * k; if (e < NE) x[e] = v[k] * r; }
}

// Saida de norma (out[e] e a imagem int8 xq dos GEMV `_xq`): o warp tem o sub-bloco de 32 de e = threadIdx.x + 1024*k
// (NE = 6,5*1024: em k = 6 os warps 16-31 ficam inteiros de fora).
__device__ __forceinline__ void put_out(const float* v, float* out, float* xq) {
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        if (e < NE) { out[e] = v[k]; xq8_put(v[k], e / 32, NE / 256, xq); }
    }
}

// out = rms_norm(x) * w (+ imagem xq). 1 bloco de 1024.
extern "C" __global__ void __launch_bounds__(1024) muse_norm(const float* x, const float* w, float eps, float* out, float* xq) {
    __shared__ float sm[32];
    float v[PER], wv[PER], ss = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        v[k] = e < NE ? x[e] : 0.f; wv[k] = e < NE ? w[e] : 0.f; ss += v[k] * v[k];
    }
    const float r = rsqrtf(bsum(ss, sm) / NE + eps);
#pragma unroll
    for (int k = 0; k < PER; k++) v[k] = v[k] * r * wv[k];
    put_out(v, out, xq);
}

// Fim de um sub-bloco: x += rms_norm(a, eps_post) * w_post; out = rms_norm(x, eps) * w_next (norma do proximo) e a
// imagem xq de out. a = soma de `na` <= 3 parciais a[i*NE + e], em ordem (o down do FFN vem em 3 fatias de K).
// 1 bloco de 1024; todas as leituras saem juntas no inicio (uma volta de L2 so, nao uma por fase).
extern "C" __global__ void __launch_bounds__(1024) muse_post(const float* a, int na, const float* wp, float eps_post, float* x,
                                                             const float* wn, float eps, float* out, float* xq) {
    __shared__ float sm[32];
    float v[PER], xv[PER], wpv[PER], wnv[PER], ss = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        const bool in = e < NE;
        v[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 3; i++) if (in && i < na) v[k] += a[i * NE + e];
        xv[k] = in ? x[e] : 0.f; wpv[k] = in ? wp[e] : 0.f; wnv[k] = in ? wn[e] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < PER; k++) ss += v[k] * v[k];
    const float r = rsqrtf(bsum(ss, sm) / NE + eps_post);
    ss = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        v[k] = v[k] * r * wpv[k] + xv[k];
        if (e < NE) x[e] = v[k];
        ss += v[k] * v[k];
    }
    const float r2 = rsqrtf(bsum(ss, sm) / NE + eps);
#pragma unroll
    for (int k = 0; k < PER; k++) v[k] = v[k] * r2 * wnv[k];
    put_out(v, out, xq);
}

// qkv = [q 4096 | k 256 | v 256] (saida do GEMV fundido). Blocos [0,32) q, [32,34) k, [34,36) v; 128 threads.
// q e k: rms_norm por cabeca com o peso (o de q carrega o qk_scale_factor), RoPE NORM (pares vizinhos, como o ggml
// rope_norm: theta = pos * (base^(-2/128))^i) so se `rope`; q vai para qo, k e v para a celula pos % cells.
extern "C" __global__ void __launch_bounds__(HD) muse_qkv(const float* qkv, const float* qw, const float* kw, const unsigned* posp,
                                                         int rope, float base, float eps, __half* kc, __half* vc, unsigned cells, float* qo) {
    __shared__ float sm[4];
    const int b = blockIdx.x, t = threadIdx.x;
    const unsigned pos = *posp, cell = pos % cells;
    if (b >= NH + NKV) {
        const int h = b - NH - NKV;
        vc[((size_t)h * cells + cell) * HD + t] = __float2half(qkv[NH * HD + NKV * HD + h * HD + t]);
        return;
    }
    const bool isq = b < NH;
    const float x = isq ? qkv[b * HD + t] : qkv[NH * HD + (b - NH) * HD + t];
    float y = x * rsqrtf(bsum(x * x, sm) / HD + eps) * (isq ? qw[t] : kw[t]);
    if (rope) {
        const float theta = (float)pos * powf(powf(base, -2.0f / HD), (float)(t / 2));
        const float c = cosf(theta), s = sinf(theta);
        const float p = __shfl_xor_sync(0xffffffffu, y, 1);
        y = (t & 1) ? p * s + y * c : y * c - p * s;
    }
    if (isq) qo[b * HD + t] = y;
    else kc[((size_t)(b - NH) * cells + cell) * HD + t] = __float2half(y);
}

// Atencao de 1 token, parte 1 (split-K): bloco (kv head, fatia de ACH celulas), 256 threads, as 16 cabecas q do grupo.
// Celulas validas: [0, min(pos + 1, cells)) (no anel SWA com cells = janela, exatamente as da janela; a ordem nao importa).
// Parciais por (kvh, fatia, cabeca): maximo m, soma l e acumulador sem normalizar [128]. Fatias alem do fim saem logo.
extern "C" __global__ void __launch_bounds__(256) muse_attn(const float* q, const __half* kc, const __half* vc, const unsigned* posp,
                                                           unsigned cells, float scale, float* wm, float* wl, float* wacc) {
    __shared__ __align__(16) float qs[GQA][HD];
    __shared__ __align__(16) __half ks[ACH][HD], vs[ACH][HD];
    __shared__ float sc[GQA][ACH], mx[GQA], sum[GQA];
    const unsigned n = min(*posp + 1, cells);
    const int kvh = blockIdx.x, sp = blockIdx.y, nsp = gridDim.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned j0 = sp * ACH;
    if (j0 >= n) return;
    const int nj = (int)min((unsigned)ACH, n - j0);
    const __half* K = kc + ((size_t)kvh * cells + j0) * HD;
    const __half* V = vc + ((size_t)kvh * cells + j0) * HD;
    {  // q, K e V da fatia para a smem com todas as leituras em voo juntas (um laco por chave esperava a memoria a cada uma)
        constexpr int QR = GQA * HD / 4 / 256, KR = ACH * HD / 8 / 256;
        float4 qr[QR]; uint4 kr[KR], vr[KR];
        const int lim = nj * HD / 8;
#pragma unroll
        for (int r = 0; r < QR; r++) qr[r] = ((const float4*)(q + kvh * GQA * HD))[t + 256 * r];
#pragma unroll
        for (int r = 0; r < KR; r++) {
            const int i = t + 256 * r;
            if (i < lim) { kr[r] = ((const uint4*)K)[i]; vr[r] = ((const uint4*)V)[i]; }
        }
#pragma unroll
        for (int r = 0; r < QR; r++) ((float4*)qs)[t + 256 * r] = qr[r];
#pragma unroll
        for (int r = 0; r < KR; r++) {
            const int i = t + 256 * r;
            if (i < lim) { ((uint4*)ks)[i] = kr[r]; ((uint4*)vs)[i] = vr[r]; }
        }
    }
    __syncthreads();
    for (int j = warp; j < nj; j += 8) {  // um warp por chave; a lane cobre 4 dimensoes
        const uint2 kw = *(const uint2*)(&ks[j][4 * lane]);
        const float2 k01 = __half22float2(*(const __half2*)&kw.x), k23 = __half22float2(*(const __half2*)&kw.y);
#pragma unroll
        for (int h = 0; h < GQA; h++) {
            const float4 qv = *(const float4*)&qs[h][4 * lane];
            float a = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) sc[h][j] = a * scale;
        }
    }
    __syncthreads();
    for (int h = warp; h < GQA; h += 8) {  // um warp por cabeca: maximo, exp e soma da fatia
        float m = -INFINITY;
        for (int j = lane; j < nj; j += 32) m = fmaxf(m, sc[h][j]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.f;
        for (int j = lane; j < nj; j += 32) { const float e = __expf(sc[h][j] - m); sc[h][j] = e; s += e; }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) { mx[h] = m; sum[h] = s; }
    }
    __syncthreads();
    const int d = t & (HD - 1), h0 = (t >> 7) * (GQA / 2);  // thread: dimensao d de 8 cabecas
    float acc[GQA / 2];
#pragma unroll
    for (int k = 0; k < GQA / 2; k++) acc[k] = 0.f;
    for (int j = 0; j < nj; j++) {
        const float v = __half2float(vs[j][d]);
#pragma unroll
        for (int k = 0; k < GQA / 2; k++) acc[k] += sc[h0 + k][j] * v;
    }
    const size_t base = ((size_t)kvh * nsp + sp) * GQA;
#pragma unroll
    for (int k = 0; k < GQA / 2; k++) wacc[(base + h0 + k) * HD + d] = acc[k];
    if (t < GQA) { wm[base + t] = mx[t]; wl[base + t] = sum[t]; }
}

// Parte 2: junta as fatias de cada cabeca q e aplica o gate: out = attn * sigmoid(gate), e a imagem xq de out (o warp
// w da cabeca h tem o sub-bloco 4h + w). Um bloco por cabeca, 128 threads. `pre` (pode ser nulo): a saida antes do gate.
extern "C" __global__ void __launch_bounds__(HD) muse_attn_out(const float* wm, const float* wl, const float* wacc, const unsigned* posp,
                                                               unsigned cells, int nsp, const float* gate, float* out, float* pre, float* xq) {
    const unsigned n = min(*posp + 1, cells);
    const int h = blockIdx.x, kvh = h / GQA, hl = h % GQA, d = threadIdx.x;
    const int ns = (int)((n + ACH - 1) / ACH);
    float m = -INFINITY;
    for (int sp = 0; sp < ns; sp++) m = fmaxf(m, wm[((size_t)kvh * nsp + sp) * GQA + hl]);
    float l = 0.f, a = 0.f;
    for (int sp = 0; sp < ns; sp++) {
        const size_t i = ((size_t)kvh * nsp + sp) * GQA + hl;
        const float f = __expf(wm[i] - m);
        l += wl[i] * f;
        a += wacc[i * HD + d] * f;
    }
    const float o = a / l, g = gate[h * HD + d];
    if (pre) pre[h * HD + d] = o;
    const float y = o / (1.f + __expf(-g));
    out[h * HD + d] = y;
    xq8_put(y, (h * HD + d) / 32, NH * HD / 256, xq);
}

// Logits: x = cap * tanh(x * scale / cap) (logit_scale e o softcap final). cap <= 0: so a escala.
extern "C" __global__ void muse_softcap(float* x, int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] * scale;
    x[i] = cap > 0.f ? cap * tanhf(v * (1.f / cap)) : v;
}
