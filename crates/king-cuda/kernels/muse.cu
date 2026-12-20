// Muse Glimmer 1.5 (muse-glimmer, llama.cpp src/models/muse-glimmer.cpp): kernels do decode de 1 token (F2) e do
// prefill em chunks (F3: os kernels por token com grid de T blocos, a atencao `muse_fa` com tensor cores).
// Formas fixas: n_embd 6656, 32 heads q, 2 heads kv (GQA 16), head 128. KV f16, layout [kv_head][cell][128];
// camada SWA = anel de `cells` = janela (a celula de pos e pos % cells), global = cells >= contexto.
// No decode posicao e token vem de escalares do dispositivo (o decode inteiro e gravado num CUDA graph).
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

// x = rms_norm(token_embd[tokp[b]]) sem peso (embd_norm), b = bloco (token). token_embd IQ4_XS: 26 blocos de 136 B
// por linha. Blocos de 1024 threads, um por token.
extern "C" __global__ void __launch_bounds__(1024) muse_embed(const unsigned char* tbl, const int* tokp, float eps, float* x) {
    __shared__ float sm[32];
    const unsigned char* row = tbl + (size_t)tokp[blockIdx.x] * (NE / 256) * 136;
    x += (size_t)blockIdx.x * NE;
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

// Saida de norma (out[e] e, se xq, a imagem int8 dos GEMV `_xq`): o warp tem o sub-bloco de 32 de e = threadIdx.x +
// 1024*k (NE = 6,5*1024: em k = 6 os warps 16-31 ficam inteiros de fora).
__device__ __forceinline__ void put_out(const float* v, float* out, float* xq) {
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = threadIdx.x + 1024 * k;
        if (e < NE) { out[e] = v[k]; if (xq) xq8_put(v[k], e / 32, NE / 256, xq); }
    }
}

// out = rms_norm(x) * w (+ imagem xq, so com 1 bloco). Blocos de 1024, um por token (linhas de NE).
extern "C" __global__ void __launch_bounds__(1024) muse_norm(const float* x, const float* w, float eps, float* out, float* xq) {
    __shared__ float sm[32];
    x += (size_t)blockIdx.x * NE; out += (size_t)blockIdx.x * NE;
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
// imagem xq de out (so com 1 bloco). a = soma de `na` <= 8 parciais a[i*ast + e], em ordem (o down do FFN vem em 3
// fatias de K; no prefill, as parciais do split-K do mmq). Um bloco por token (linhas de NE), 832 threads = 26 warps:
// a thread tem 8 elementos seguidos (2 float4), o warp w a unidade de 256 (NE = 26 * 256), a lane l o sub-bloco l / 4
// de 32: o maximo e a soma da imagem int8 saem com 2 shuffles (a mesma conta do xq8_put, so por 4 lanes) e a thread
// grava os 8 bytes de uma vez. Todas as leituras saem juntas no inicio (uma volta de L2 so, nao uma por fase).
#define PT 832
// Soma de quadrados de bloco na MESMA ordem do `bsum` de 1024 threads (a thread virtual vt soma os e = vt + 1024 k em
// ordem com fma, butterfly no warp, soma sequencial dos 32 warps): bit a bit igual ao laco antigo de 1024 threads, e os
// logits nao mudam (uma reordenacao de 1 ulp ja bastava para mexer nos empates dos testes). Cada thread entrega seus 8
// valores em `big` [NE]; as 832 threads fazem as 1024 virtuais (as threads < 192 fazem tambem a vt + 832).
__device__ float ss_1024(const float* v, float* big, float* sm) {
    const int t = threadIdx.x, lane = t & 31;
    *(float4*)(big + 8 * t) = *(const float4*)v; *(float4*)(big + 8 * t + 4) = *(const float4*)(v + 4);
    __syncthreads();
    float p = 0.f, q = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int e = t + 1024 * k;
        if (e < NE) p = fmaf(big[e], big[e], p);
        if (t < 192 && e + PT < NE) q = fmaf(big[e + PT], big[e + PT], q);
    }
    for (int o = 16; o; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
    if (t < 192) for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (lane == 0) { sm[t >> 5] = p; if (t < 192) sm[26 + (t >> 5)] = q; }
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) r += sm[i];
    return r;
}
extern "C" __global__ void __launch_bounds__(PT) muse_post(const float* a, int na, int ast, const float* wp, float eps_post, float* x,
                                                           const float* wn, float eps, float* out, float* xq) {
    __shared__ __align__(16) float big[NE];
    __shared__ float sm[2][32];
    const int e0 = threadIdx.x * 8;
    a += (size_t)blockIdx.x * NE + e0; x += (size_t)blockIdx.x * NE + e0; out += (size_t)blockIdx.x * NE + e0;
    float v[8], xv[8], wpv[8], wnv[8];
    {
        float4 t0 = make_float4(0.f, 0.f, 0.f, 0.f), t1 = t0;
#pragma unroll
        for (int i = 0; i < 8; i++) if (i < na) {
            const float4* p = (const float4*)(a + (size_t)i * ast);
            const float4 u = p[0], w = p[1];
            t0.x += u.x; t0.y += u.y; t0.z += u.z; t0.w += u.w; t1.x += w.x; t1.y += w.y; t1.z += w.z; t1.w += w.w;
        }
        *(float4*)v = t0; *(float4*)(v + 4) = t1;
        *(float4*)xv = *(const float4*)x; *(float4*)(xv + 4) = *(const float4*)(x + 4);
        *(float4*)wpv = *(const float4*)(wp + e0); *(float4*)(wpv + 4) = *(const float4*)(wp + e0 + 4);
        *(float4*)wnv = *(const float4*)(wn + e0); *(float4*)(wnv + 4) = *(const float4*)(wn + e0 + 4);
    }
    const float r = rsqrtf(ss_1024(v, big, sm[0]) / NE + eps_post);
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = v[k] * r * wpv[k] + xv[k];
    *(float4*)x = *(float4*)v; *(float4*)(x + 4) = *(float4*)(v + 4);
    const float r2 = rsqrtf(ss_1024(v, big, sm[1]) / NE + eps);
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = v[k] * r2 * wnv[k]; am = fmaxf(am, fabsf(v[k])); }
    *(float4*)out = *(float4*)v; *(float4*)(out + 4) = *(float4*)(v + 4);
    if (xq) {  // imagem int8 (mesma conta e layout do xq8_put): sub-bloco de 32 = 4 lanes seguidas
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const float d = am / 127.f, inv = d ? 1.f / d : 0.f;
        int qs = 0;
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int q = (int)roundf(v[k] * inv);
            qs += q;
            (k < 4 ? lo : hi) |= (unsigned)(q & 0xFF) << (8 * (k & 3));
        }
        qs += __shfl_xor_sync(0xffffffffu, qs, 1);
        qs += __shfl_xor_sync(0xffffffffu, qs, 2);
        const int u = threadIdx.x >> 5, l = threadIdx.x & 31;
        *(uint2*)((signed char*)xq + u * 272 + 8 * l) = make_uint2(lo, hi);
        if ((l & 3) == 0) {
            float* xsum = xq + (26 * 272 + 3) / 4;
            xsum[u * 17 + 2 * (l >> 2)] = d; xsum[u * 17 + 2 * (l >> 2) + 1] = d * (float)qs;
        }
    }
}

// qkv = [q 4096 | k 256 | v 256] (saida do GEMV fundido). Blocos [0,32) q, [32,34) k, [34,36) v; 128 threads.
// q e k: rms_norm por cabeca com o peso (o de q carrega o qk_scale_factor), RoPE NORM (pares vizinhos, como o ggml
// rope_norm: theta = pos * (base^(-2/128))^i) so se `rope`; q vai para qo, k e v para a celula pos % cells.
// Decode: posp (escalar do dispositivo), grid.y = 1. Prefill (posp nulo): token y = blockIdx.y na posicao p0 + y, linhas
// de QKV no qkv e de 4096 no qo, k e v na celula y de kc/vc com `cells` = T (o scratch do chunk). qkv = soma de `np`
// parciais qkv[i*pst + ...] (split-K do mmq; decode: np = 1). p0p (prefill): p0 lido do dispositivo (o graph do verify).
__device__ __forceinline__ float psum(const float* a, int np, size_t pst, size_t i) {
    float v = a[i];
    for (int k = 1; k < np; k++) v += a[k * pst + i];
    return v;
}
extern "C" __global__ void __launch_bounds__(HD) muse_qkv(const float* qkv, int np, unsigned pst, const float* qw, const float* kw, const unsigned* posp,
                                                         unsigned p0, const unsigned* p0p, int rope, float base, float eps, __half* kc, __half* vc,
                                                         unsigned cells, float* qo) {
    __shared__ float sm[4];
    const int b = blockIdx.x, t = threadIdx.x, ty = blockIdx.y;
    const unsigned pos = posp ? *posp : (p0p ? *p0p : p0) + ty, cell = posp ? pos % cells : ty;
    qkv += (size_t)ty * (NH + 2 * NKV) * HD; qo += (size_t)ty * NH * HD;
    if (b >= NH + NKV) {
        const int h = b - NH - NKV;
        vc[((size_t)h * cells + cell) * HD + t] = __float2half(psum(qkv, np, pst, NH * HD + NKV * HD + h * HD + t));
        return;
    }
    const bool isq = b < NH;
    const float x = psum(qkv, np, pst, isq ? b * HD + t : NH * HD + (b - NH) * HD + t);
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
// Pontuacao: a thread t faz o produto interno inteiro da chave t % 64 com 4 cabecas (t / 64 * 4 ..), sem shuffle, na mesma
// ordem de soma do warp antigo (32 parciais de 4 dimensoes, depois a arvore do butterfly xor 16, 8, 4, 2, 1): bit a bit
// igual. As linhas de K na smem tem passo de 132 halves (264 B: as 16 threads de meio warp leem uint2 sem conflito).
extern "C" __global__ void __launch_bounds__(256) muse_attn(const float* q, const __half* kc, const __half* vc, const unsigned* posp,
                                                           unsigned cells, float scale, float* wm, float* wl, float* wacc) {
    __shared__ __align__(16) float qs[GQA][HD];
    __shared__ __align__(16) __half ks[ACH][HD + 4], vs[ACH][HD];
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
            if (i < lim) { *(uint2*)&ks[i / 16][8 * (i % 16)] = make_uint2(kr[r].x, kr[r].y), *(uint2*)&ks[i / 16][8 * (i % 16) + 4] = make_uint2(kr[r].z, kr[r].w); ((uint4*)vs)[i] = vr[r]; }
        }
    }
    __syncthreads();
    {
        const int j = t & (ACH - 1), h0 = (t / ACH) * (GQA / 4);
        if (j < nj) {
#pragma unroll 1
            for (int h = 0; h < GQA / 4; h++) {
                float p[32];
#pragma unroll
                for (int l = 0; l < 32; l++) {
                    const uint2 kw = *(const uint2*)&ks[j][4 * l];
                    const float2 k01 = __half22float2(*(const __half2*)&kw.x), k23 = __half22float2(*(const __half2*)&kw.y);
                    const float4 qv = *(const float4*)&qs[h0 + h][4 * l];
                    p[l] = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
                }
#pragma unroll
                for (int o = 16; o; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; l++) p[l] += p[l + o];
                sc[h0 + h][j] = p[0] * scale;
            }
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

// ---------------------------------------------------------------- prefill: atencao de T tokens com tensor cores (mma f16)
// No estilo do pf_fa do prefill.cu (fattn-mma-f16 do llama.cpp, MIT; ver THIRD_PARTY.md): um warp por (cabeca kv, token),
// as 16 linhas da mma m16n8k16 sao as 16 cabecas q do grupo (GQA 16). O bloco tem FB_W tokens seguidos da mesma cabeca kv
// e carrega junto (cp.async) cada tile de FB_TC chaves de K e V em f16, que todos os warps usam; S = Q K^T e O += P V em
// registradores, softmax online. Chave na posicao kp: kp < p0 vem do cache (celula kp % cells, antes do chunk entrar
// nele), kp >= p0 do scratch do chunk kf/vf [NKV][T][128] (do muse_qkv). Vale para o token em p se p - cells < kp <= p
// (SWA: cells = janela; global: cells >= contexto). Saida: out = o * sigmoid(gate), pre (se nao nulo) = o; [T][4096].
// gate = soma de `gn` parciais gate[i*gst + ...] (split-K do mmq).
// grid (NKV, ceil(T / FB_W), nsplit), FB_W * 32 threads. nsplit > 1 (poucos tokens: o verify tem 8 blocos para 82 SMs): o
// bloco z faz a fatia z dos tiles de chaves e grava o parcial (o normalizado, m, l) em po [z][T][NH][128] / pml
// [z][T][NH][2]; o `muse_fa_merge` junta e aplica o gate (fatia sem chave: l = 0). p0p nao nulo: p0 lido dele (o graph do verify).
#define FB_W 4
#define FB_TC 16
#define FB_KS 136  // stride (halves) das linhas de K/V: 272 B, ldmatrix sem conflito de banco
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ unsigned h2u(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const unsigned*)&h; }
__device__ __forceinline__ void cp16(void* s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}

extern "C" __global__ void __launch_bounds__(FB_W * 32) muse_fa(const float* q, const __half* kf, const __half* vf, int T, const __half* kc,
                                                               const __half* vc, unsigned cells, int p0, const int* p0p, float scale, const float* gate,
                                                               int gn, unsigned gst, float* out, float* pre, int nsplit, float* po,
                                                               float* pml) {
    if (p0p) p0 = *p0p;   // o graph do verify: p0 no dispositivo
    __shared__ __align__(16) __half Ks[FB_TC * FB_KS], Vs[FB_TC * FB_KS];
    const int kvh = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int tb0 = blockIdx.y * FB_W, t = tb0 + w, tl = min(tb0 + FB_W, T) - 1;
    const bool live = t < T;
    const int p = p0 + min(t, tl), win = (int)min(cells, 0x7fffffffu);
    const int hi = p0 + tl, lo = max(0, p0 + tb0 - win + 1);   // chaves do bloco: as de todos os seus tokens
    unsigned qa[8][4];
    {
        const float* q0 = q + (size_t)min(t, tl) * NH * HD + (kvh * GQA + g) * HD + 2 * c;
        const float* q1 = q0 + 8 * HD;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const float2 a0 = *(const float2*)(q0 + 16 * ks), a1 = *(const float2*)(q1 + 16 * ks);
            const float2 a2 = *(const float2*)(q0 + 16 * ks + 8), a3 = *(const float2*)(q1 + 16 * ks + 8);
            qa[ks][0] = h2u(a0.x * scale, a0.y * scale); qa[ks][1] = h2u(a1.x * scale, a1.y * scale);
            qa[ks][2] = h2u(a2.x * scale, a2.y * scale); qa[ks][3] = h2u(a3.x * scale, a3.y * scale);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int lr = lane & 7, lj = lane >> 3;   // ldmatrix: linha e matriz que esta lane enderessa
    const int ntile = (hi - lo) / FB_TC + 1, z = blockIdx.z;
    const int c0b = lo + FB_TC * (int)((long long)ntile * z / nsplit), c0e = lo + FB_TC * (int)((long long)ntile * (z + 1) / nsplit);
    for (int c0 = c0b; c0 < c0e; c0 += FB_TC) {
        // tile: 16 linhas x (K, V) x 16 pedacos de 16 B; chaves alem de hi repetem hi (valores validos, mascarados)
#pragma unroll
        for (int it = 0; it < 2 * FB_TC * 16 / (FB_W * 32); it++) {
            const int i = threadIdx.x + FB_W * 32 * it, kv = i >> 8, r = (i >> 4) & 15, ch = i & 15;
            const int kp = min(c0 + r, hi);
            const __half* src = kp < p0 ? (kv ? vc : kc) + ((size_t)kvh * cells + (unsigned)kp % cells) * HD
                                        : (kv ? vf : kf) + ((size_t)kvh * T + (kp - p0)) * HD;
            cp16((kv ? Vs : Ks) + r * FB_KS + ch * 8, src + ch * 8);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if (live && c0 <= p && c0 + FB_TC - 1 > p - win) {
            float s[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                unsigned kb[4];
                ldsm4(kb, Ks + ((lj >> 1) * 8 + lr) * FB_KS + 16 * ks + (lj & 1) * 8);
                mma_f16(s[0], qa[ks], kb[0], kb[1]);
                mma_f16(s[1], qa[ks], kb[2], kb[3]);
            }
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int kp = c0 + nt * 8 + 2 * c + (e & 1);
                    if (kp > p || kp <= p - win) s[nt][e] = -INFINITY;
                    mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
                }
            float corr[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
                const float mn = fmaxf(m[r], mx[r]);
                corr[r] = __expf(m[r] - mn);
                m[r] = mn;
            }
            float ls[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < 2; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) { s[nt][e] = __expf(s[nt][e] - m[e >> 1]); ls[e >> 1] += s[nt][e]; }
            l[0] = l[0] * corr[0] + ls[0]; l[1] = l[1] * corr[1] + ls[1];
#pragma unroll
            for (int i = 0; i < 16; i++) { o[i][0] *= corr[0]; o[i][1] *= corr[0]; o[i][2] *= corr[1]; o[i][3] *= corr[1]; }
            const unsigned pa[4] = {h2u(s[0][0], s[0][1]), h2u(s[0][2], s[0][3]), h2u(s[1][0], s[1][1]), h2u(s[1][2], s[1][3])};
#pragma unroll
            for (int n0 = 0; n0 < 8; n0++) {
                unsigned vb[4];
                ldsm4t(vb, Vs + ((lj & 1) * 8 + lr) * FB_KS + 16 * n0 + (lj >> 1) * 8);
                mma_f16(o[2 * n0], pa, vb[0], vb[1]);
                mma_f16(o[2 * n0 + 1], pa, vb[2], vb[3]);
            }
        }
        __syncthreads();   // tile consumido por todos antes do proximo
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1); l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
        if (nsplit > 1) {   // parcial: sem chave visivel na fatia, l = 0 e m = -inf
            const size_t hrow = ((size_t)z * T + t) * NH + kvh * GQA + g + 8 * r;
            if (c == 0) *(float2*)(pml + 2 * hrow) = make_float2(m[r], l[r]);
            const float il = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) *(float2*)(po + hrow * HD + 8 * i + 2 * c) = make_float2(o[i][2 * r] * il, o[i][2 * r + 1] * il);
        }
        l[r] = 1.f / l[r];
    }
    if (nsplit > 1) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const size_t row = (size_t)t * NH * HD + (kvh * GQA + g + 8 * r) * HD + 2 * c;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const size_t k = row + 8 * i;
            float2 gv = *(const float2*)(gate + k);
            for (int z = 1; z < gn; z++) { const float2 u = *(const float2*)(gate + (size_t)z * gst + k); gv.x += u.x; gv.y += u.y; }
            const float a0 = o[i][2 * r] * l[r], a1 = o[i][2 * r + 1] * l[r];
            if (pre) *(float2*)(pre + k) = make_float2(a0, a1);
            *(float2*)(out + k) = make_float2(a0 / (1.f + __expf(-gv.x)), a1 / (1.f + __expf(-gv.y)));
        }
    }
}

// Junta os nsplit parciais do muse_fa: o = sum w_z l_z o_z / sum w_z l_z, w_z = exp(m_z - max m), depois o gate como no
// muse_fa. grid (T, NH), 128 threads (uma dimensao cada).
extern "C" __global__ void __launch_bounds__(HD) muse_fa_merge(const float* po, const float* pml, int nsplit, int T, const float* gate, int gn,
                                                              unsigned gst, float* out, float* pre) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int z = 0; z < nsplit; z++) {
        const float2 ml = *(const float2*)(pml + 2 * (((size_t)z * T + t) * NH + h));
        if (ml.y > 0.f) M = fmaxf(M, ml.x);
    }
    float num = 0.f, den = 0.f;
    for (int z = 0; z < nsplit; z++) {
        const size_t hrow = ((size_t)z * T + t) * NH + h;
        const float2 ml = *(const float2*)(pml + 2 * hrow);
        if (ml.y > 0.f) { const float w = __expf(ml.x - M) * ml.y; num += w * po[hrow * HD + d]; den += w; }
    }
    const size_t k = ((size_t)t * NH + h) * HD + d;
    float gv = 0.f;
    for (int z = 0; z < gn; z++) gv += gate[(size_t)z * gst + k];
    const float a = num / den;
    if (pre) pre[k] = a;
    out[k] = a / (1.f + __expf(-gv));
}

// K/V do chunk (scratch [NKV][T][128]) para o cache: token y na celula (p0 + y) % cells. grid (T, NKV), 32 threads (16
// pedacos de 16 B de K, 16 de V). Depois do muse_fa (num anel SWA o chunk sobrescreve celulas que ele ainda le).
// tab (o commit do verify, todas as camadas numa launch): camada z = blockIdx.z com {kc, vc, cells} = tab[3z..3z+3) e o
// scratch dela em kf/vf + z*NKV*T*128.
extern "C" __global__ void __launch_bounds__(32) muse_kv_put(const __half* kf, const __half* vf, int T, unsigned p0, __half* kc, __half* vc,
                                                             unsigned cells, const unsigned long long* tab) {
    if (tab) {
        const int z = blockIdx.z;
        kc = (__half*)tab[3 * z]; vc = (__half*)tab[3 * z + 1]; cells = (unsigned)tab[3 * z + 2];
        kf += (size_t)z * NKV * T * HD; vf += (size_t)z * NKV * T * HD;
    }
    const int y = blockIdx.x, h = blockIdx.y, ch = threadIdx.x & 15;
    const bool v = threadIdx.x >= 16;
    const uint4* src = (const uint4*)((v ? vf : kf) + ((size_t)h * T + y) * HD) + ch;
    uint4* dst = (uint4*)((v ? vc : kc) + ((size_t)h * cells + (p0 + y) % cells) * HD) + ch;
    *dst = *src;
}

// ---------------------------------------------------------------- verificacao especulativa (F4)
// Copia as T linhas de x [T][NE] para a fatia j de feats [T][nf][NE] (as features que o drafter le). Grid T.
extern "C" __global__ void muse_feat(const float* x, int j, int nf, float* feats) {
    const float4* s = (const float4*)(x + (size_t)blockIdx.x * NE);
    float4* d = (float4*)(feats + ((size_t)blockIdx.x * nf + j) * NE);
    for (int i = threadIdx.x; i < NE / 4; i += blockDim.x) d[i] = s[i];
}

// argmax de cada linha de x [rows][n] (bloco = linha; empate -> menor indice, como o argmax_f32).
extern "C" __global__ void __launch_bounds__(1024) muse_argmax_rows(const float* x, int n, int* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    x += (size_t)blockIdx.x * n;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > bv || (x[i] == bv && i < bi)) { bv = x[i]; bi = i; }
    for (int pass = 0; pass < 2; pass++) {
        for (int m = 16; m; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (pass) break;
        if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x >= 32) return;
        const bool in = threadIdx.x < (blockDim.x >> 5);
        bv = in ? sv[threadIdx.x] : -INFINITY; bi = in ? si[threadIdx.x] : 0x7fffffff;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
}
