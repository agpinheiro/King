// V0c: atencao QSA de m colunas (verificacao) a ctx grande, KV q4_0 lido uma vez para as colunas (L2 compartilha entre os
// blocos das colunas). Microbench com dados sinteticos no layout do King (kvq4.cuh); nenhum modelo carregado.
//
// Cadeia por camada de atencao (4 kernels de grade cheia, um CUDA graph de 10 camadas):
//   ix_scores  pontua os pools (PK f16 [pool][128], lido uma vez para as m colunas, tensor core m16n8k16) -> SC [m][pool]
//   ix_select  top-512 por coluna (radix de 3 passos na smem, empate -> menor indice) -> sel [m][516] (512 pools + a cauda)
//   attn_part  flash-decoding por (coluna, cabeca kv, fatia): K^T e P*V em tensor core, K/V q4_0 por cp.async em 4 estagios
//   attn_comb  junta as fatias, desfaz a rotacao de 64 do V e aplica o gate
// Uso: attn_m [ctx=29000] [m=8] [sigma=0.3] [S=16] [camadas=10] [iters=20] [check=1]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <set>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "kvq4.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

#define FINF __int_as_float(0x7f800000)
#define MAXCTX 32768
#define NVMAX (MAXCTX / 4)
#define IXK 512
#define SELN 516            // 512 pools escolhidos + a cauda + 3 de enchimento (multiplo de 4)
#define NTILE (SELN / 4)    // 129 tiles de 4 pools = 16 celulas
#define GP 264              // floats por parcial: m, l, -, ..., o[256] a partir de 8
#define NST 3
#define ROWB 144            // linha na smem: 128 B de nibbles + 16 B de escalas
#define STB (2 * 16 * ROWB) // bytes por estagio (K e V, 16 celulas)
#define ATTN_SCALE 0.0625f
#define LOG2E 1.4426950408889634f

__device__ __forceinline__ void mma16816(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(unsigned*)&h; }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// (nib | 0x6400) = 1024 + nib em f16; menos 1032 = nib - 8, exato
__device__ __forceinline__ unsigned nib2h(unsigned x) {
    __half2 h = __hsub2(*(__half2*)&x, __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408)));
    return *(unsigned*)&h;
}
__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) { __half2 r = __hmul2(*(__half2*)&a, *(__half2*)&b); return *(unsigned*)&r; }

// ---------------------------------------------------------------- 1. scores do indexer
// grade ceil(nvtot / 64), bloco 128: um warp por tile de 16 pools. A = PK [16 pools x 16 dims], B = q [16 dims x 8 (coluna, cabeca)].
// Permutacao das dims no k: no passo s a lane t ve as dims 32 t + 4 s + {0..3} (as mesmas em A e B), entao A sai de 4 uint4 por linha.
template <int NTL>
__global__ void __launch_bounds__(128) ix_scores(const __half* __restrict__ PK, const float* __restrict__ QI, int m, int nvtot, float* __restrict__ SC, unsigned* __restrict__ gmax) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * 4 + warp;
    if (tile * 16 >= nvtot) return;
    unsigned bq[NTL][16];
#pragma unroll
    for (int ni = 0; ni < NTL; ni++) {
        const int nn = 8 * ni + g, col = nn >> 2, hd = nn & 3;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (col < m) f = *(const float4*)(QI + (size_t)(col * 4 + hd) * 128 + 32 * t + 4 * s);
            bq[ni][2 * s] = pack2(f.x, f.y); bq[ni][2 * s + 1] = pack2(f.z, f.w);
        }
    }
    const int p0 = tile * 16 + g, p1 = p0 + 8;
    uint4 x0[4], x1[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        x0[i] = __ldcg((const uint4*)(PK + (size_t)min(p0, nvtot - 1) * 128 + 32 * t) + i);
        x1[i] = __ldcg((const uint4*)(PK + (size_t)min(p1, nvtot - 1) * 128 + 32 * t) + i);
    }
    const unsigned* w0 = (const unsigned*)x0; const unsigned* w1 = (const unsigned*)x1;
    float c[NTL][4];
#pragma unroll
    for (int ni = 0; ni < NTL; ni++) c[ni][0] = c[ni][1] = c[ni][2] = c[ni][3] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; s++)
#pragma unroll
        for (int ni = 0; ni < NTL; ni++) mma16816(c[ni], w0[2 * s], w1[2 * s], w0[2 * s + 1], w1[2 * s + 1], bq[ni][2 * s], bq[ni][2 * s + 1]);
#pragma unroll
    for (int ni = 0; ni < NTL; ni++) {
        float v0 = fmaxf(c[ni][0], 0.f) + fmaxf(c[ni][1], 0.f), v1 = fmaxf(c[ni][2], 0.f) + fmaxf(c[ni][3], 0.f);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        const int col = 2 * ni + (t >> 1);
        float mx = fmaxf(p0 < nvtot ? v0 : 0.f, p1 < nvtot ? v1 : 0.f);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        if ((t & 1) == 0 && g == 0 && col < m) atomicMax(&gmax[col], __float_as_uint(mx * 0.08838834764831845f));
        if ((t & 1) == 0 && col < m) {
            if (p0 < nvtot) SC[(size_t)col * NVMAX + p0] = v0 * 0.08838834764831845f;
            if (p1 < nvtot) SC[(size_t)col * NVMAX + p1] = v1 * 0.08838834764831845f;
        }
    }
}

// ---------------------------------------------------------------- 2. top-512 por coluna
// Um bloco de 1024 por coluna. Chaves = score quantizado linearmente em 22 bits (0 .. maximo da coluna, achado no ix_scores), radix de
// 11 + 11 bits. Empate no limiar (1 parte em 4 M do maximo): os de menor indice. sel[col][0..511] = pools, [512] = o pool da cauda
// (celulas 4 nv .. pos), o resto -1. Zera o gmax da coluna para a chamada seguinte.
__global__ void __launch_bounds__(1024) ix_select(const float* __restrict__ SC, unsigned* __restrict__ gmax, int P0, int* __restrict__ sel) {
    __shared__ unsigned keys[NVMAX], hist[2048];
    __shared__ int wtot[32], misc[4];
    const int col = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nv = (P0 + col + 1) >> 2;
    const float gm = __uint_as_float(gmax[col]), scl = gm > 0.f ? 4194303.f / gm : 0.f;
    for (int i = tid; i < nv; i += 1024) keys[i] = min((unsigned)(SC[(size_t)col * NVMAX + i] * scl), 4194303u);
    unsigned prefix = 0, pmask = 0; int need = IXK;
#pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
        const int sh = pass ? 0 : 11;
        for (int i = tid; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < nv; i += 1024) { const unsigned k = keys[i]; if ((k & pmask) == prefix) atomicAdd(&hist[(k >> sh) & 2047], 1u); }
        __syncthreads();
        const unsigned a = hist[2 * tid], b = hist[2 * tid + 1], s2 = a + b;
        unsigned x = s2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned y = __shfl_down_sync(0xffffffffu, x, o); if (lane + o < 32) x += y; }
        if (lane == 0) wtot[wid] = x;
        __syncthreads();
        unsigned hi = 0;
        for (int w = wid + 1; w < 32; w++) hi += wtot[w];
        const unsigned above = hi + (x - s2);   // soma dos bins das threads acima
        if (above < (unsigned)need && above + b >= (unsigned)need) { misc[0] = 2 * tid + 1; misc[1] = need - above; }
        if (above + b < (unsigned)need && above + b + a >= (unsigned)need) { misc[0] = 2 * tid; misc[1] = need - (above + b); }
        __syncthreads();
        prefix |= (unsigned)misc[0] << sh; pmask |= 2047u << sh; need = misc[1];
        __syncthreads();
    }
    if (tid == 0) { misc[2] = 0; gmax[col] = 0u; }
    __syncthreads();
    int* out = sel + (size_t)col * SELN;
    for (int i = tid; i < nv; i += 1024) if (keys[i] > prefix) out[atomicAdd(&misc[2], 1)] = i;
    __syncthreads();
    const int ngt = misc[2];
    int running = 0;
    for (int base = 0; base < nv; base += 1024) {
        const int i = base + tid; const bool f = i < nv && keys[i] == prefix;
        const unsigned mk = __ballot_sync(0xffffffffu, f);
        if (lane == 0) wtot[wid] = __popc(mk);
        __syncthreads();
        int off = 0, tot = 0;
        for (int w = 0; w < 32; w++) { if (w < wid) off += wtot[w]; tot += wtot[w]; }
        const int rank = running + off + __popc(mk & ((1u << lane) - 1u));
        if (f && rank < need) out[ngt + rank] = i;
        running += tot;
        __syncthreads();
    }
    if (tid == 0) { out[IXK] = nv; out[IXK + 1] = out[IXK + 2] = out[IXK + 3] = -1; }
}

// ---------------------------------------------------------------- 3. parciais da atencao
// grade (fatias S, 2 cabecas kv, m colunas), bloco 256 = 4 grupos de celulas x 2 warps. Cada grupo faz os tiles (de 16 celulas) it = g
// (mod 4) da fatia, com cp.async em NST estagios proprios (barreira so do grupo), e os dois warps do grupo fazem os mesmos scores e o
// mesmo softmax e dividem as dims do P*V (16 dos 32 n-tiles cada). No fim os 4 grupos juntam (m, l, o) pela smem.
// Scores: A = q [16 linhas, 8 usadas (as 8 cabecas q do grupo) x 16 dims], B = K^T [16 dims x 8 celulas], por bloco q4_0 de 32 dims:
// dois passos (nibbles baixos = dims 0..15, altos = 16..31) numa acumulacao so, e a escala da celula multiplica depois.
// P*V: A = P [16 x 16 celulas], B = V [16 celulas x 8 dims]; a coluna n da lane g e a dim 32 g + ni (o bloco q4_0 g inteiro vem num
// uint4), o n-tile ni do warp w usa o nibble w do byte ni.
#define NCG 4
#define PSTB (NST * STB)
__global__ void __launch_bounds__(256) attn_part(const __half* __restrict__ Q16, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
                                                const int* __restrict__ sel, int P0, int S, float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char sm[];
    int* pl = (int*)(sm + NCG * PSTB);
    const int s = blockIdx.x, kvh = blockIdx.y, col = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, w = warp & 1, cg = warp >> 1, gi = tid & 63, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int pos = P0 + col;
    const int t0 = s * NTILE / S, t1 = (s + 1) * NTILE / S, nt = t1 - t0;
    unsigned char* gsm = sm + cg * PSTB;
    for (int i = tid; i < 4 * nt; i += 256) pl[i] = sel[(size_t)col * SELN + 4 * t0 + i];
    __syncthreads();
    const int ntg = (nt - cg + NCG - 1) / NCG;   // tiles do grupo
    auto issue = [&](int k) {
        const int it = cg + NCG * k;
        if (it < nt) {
            unsigned char* st = gsm + (k % NST) * STB;
            for (int i = gi; i < 288; i += 64) {
                const int tn = i >= 144, ii = i - 144 * tn, r = ii / 9, kk = ii % 9;
                const int pool = pl[4 * it + (r >> 2)], cell = pool >= 0 ? 4 * pool + (r & 3) : 0;
                const unsigned char* base = tn ? Vc : Kc;
                const void* src = kk < 8 ? (const void*)(kv_nib((void*)base, MAXCTX, kvh, cell) + 16 * kk) : (const void*)kv_sc((void*)base, MAXCTX, kvh, cell);
                cp16(st + tn * (16 * ROWB) + r * ROWB + 16 * kk, src);
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < NST - 1; i++) issue(i);
    unsigned qa[16][2];
    {
        const __half* qrow = Q16 + ((size_t)col * 16 + kvh * 8 + g) * 256;
#pragma unroll
        for (int st = 0; st < 16; st++) { const uint2 u = *(const uint2*)(qrow + 32 * (st >> 1) + 16 * (st & 1) + 4 * t); qa[st][0] = u.x; qa[st][1] = u.y; }
    }
    float oacc[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) oacc[i][0] = oacc[i][1] = oacc[i][2] = oacc[i][3] = 0.f;
    float mrow = -FINF, lrow = 0.f;
#pragma unroll 1
    for (int k = 0; k < ntg; k++) {
        const int it = cg + NCG * k;
        cp_wait<NST - 2>();
        asm volatile("bar.sync %0, 64;" :: "r"(1 + cg) : "memory");
        issue(k + NST - 1);
        const unsigned char* Ks = gsm + (k % NST) * STB;
        const unsigned char* Vs = Ks + 16 * ROWB;
        float sv[2][2];
#pragma unroll
        for (int ns = 0; ns < 2; ns++) {
            const unsigned char* krow = Ks + (8 * ns + g) * ROWB;
            const uint4 d0a = *(const uint4*)(Ks + (8 * ns + 2 * t) * ROWB + 128), d1a = *(const uint4*)(Ks + (8 * ns + 2 * t + 1) * ROWB + 128);
            const unsigned dw0[4] = {d0a.x, d0a.y, d0a.z, d0a.w}, dw1[4] = {d1a.x, d1a.y, d1a.z, d1a.w};
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int b = 0; b < 8; b++) {
                const unsigned wd = *(const unsigned*)(krow + 16 * b + 4 * t);
                const unsigned r01 = __byte_perm(wd, 0, 0x4140), r23 = __byte_perm(wd, 0, 0x4342);
                float tc[4] = {0.f, 0.f, 0.f, 0.f};
                mma16816(tc, qa[2 * b][0], 0, qa[2 * b][1], 0, nib2h((r01 & 0x000F000Fu) | 0x64006400u), nib2h((r23 & 0x000F000Fu) | 0x64006400u));
                mma16816(tc, qa[2 * b + 1][0], 0, qa[2 * b + 1][1], 0, nib2h(((r01 >> 4) & 0x000F000Fu) | 0x64006400u), nib2h(((r23 >> 4) & 0x000F000Fu) | 0x64006400u));
                const float e0 = __half2float(__ushort_as_half((unsigned short)(dw0[b >> 1] >> (16 * (b & 1)))));
                const float e1 = __half2float(__ushort_as_half((unsigned short)(dw1[b >> 1] >> (16 * (b & 1)))));
                s0 = fmaf(tc[0], e0, s0); s1 = fmaf(tc[1], e1, s1);
            }
            const int ci = 8 * ns + 2 * t;
            { const int pool = pl[4 * it + (ci >> 2)], cell = 4 * pool + (ci & 3);  sv[ns][0] = (pool >= 0 && cell <= pos) ? s0 * (ATTN_SCALE * LOG2E) : -FINF; }
            { const int pool = pl[4 * it + ((ci + 1) >> 2)], cell = 4 * pool + ((ci + 1) & 3); sv[ns][1] = (pool >= 0 && cell <= pos) ? s1 * (ATTN_SCALE * LOG2E) : -FINF; }
        }
        float tm = fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[1][0], sv[1][1]));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1)); tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
        const float mn = fmaxf(mrow, tm);
        float alpha = 1.f, p00 = 0.f, p01 = 0.f, p10 = 0.f, p11 = 0.f;
        if (mn != -FINF) { alpha = exp2f(mrow - mn); p00 = exp2f(sv[0][0] - mn); p01 = exp2f(sv[0][1] - mn); p10 = exp2f(sv[1][0] - mn); p11 = exp2f(sv[1][1] - mn); }
        lrow = lrow * alpha + ((p00 + p01) + (p10 + p11));
        mrow = mn;
        const unsigned pa0 = pack2(p00, p01), pa2 = pack2(p10, p11);
        // V: as 4 celulas da lane (2t, 2t + 1, 8 + 2t, 9 + 2t), o bloco q4_0 g inteiro
        uint4 vw[4]; unsigned vd[4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const int c = (kk < 2 ? 2 * t + kk : 8 + 2 * t + kk - 2);
            vw[kk] = *(const uint4*)(Vs + c * ROWB + 16 * g);
            vd[kk] = (unsigned)__half_as_ushort(*(const __half*)(Vs + c * ROWB + 128 + 2 * g));
        }
        const unsigned dp0 = vd[0] | (vd[1] << 16), dp1 = vd[2] | (vd[3] << 16);
        const unsigned* vwp = (const unsigned*)vw;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const int sh = 8 * (i & 3) + 4 * w, wi = i >> 2;
            const unsigned xa = (vwp[0 * 4 + wi] >> sh) & 15u, xb = (vwp[1 * 4 + wi] >> sh) & 15u, xc = (vwp[2 * 4 + wi] >> sh) & 15u, xd = (vwp[3 * 4 + wi] >> sh) & 15u;
            const unsigned b0 = hmul2u(nib2h((xa | (xb << 16)) | 0x64006400u), dp0), b1 = hmul2u(nib2h((xc | (xd << 16)) | 0x64006400u), dp1);
            oacc[i][0] *= alpha; oacc[i][1] *= alpha;
            mma16816(oacc[i], pa0, 0, pa2, 0, b0, b1);
        }
    }
    lrow += __shfl_xor_sync(0xffffffffu, lrow, 1); lrow += __shfl_xor_sync(0xffffffffu, lrow, 2);
    // juncao dos 4 grupos pela smem (a area dos estagios: nenhum cp.async pendente com dados uteis)
    cp_wait<0>();
    __syncthreads();
    float* mg = (float*)sm;            // [cg][g][2]
    float* og = (float*)sm + 64;       // [cg][g][256]
    if (w == 0 && t == 0) { mg[(cg * 8 + g) * 2] = mrow; mg[(cg * 8 + g) * 2 + 1] = lrow; }
#pragma unroll
    for (int q = 0; q < 4; q++) {
        *(float4*)(og + (cg * 8 + g) * 256 + 64 * t + 16 * w + 4 * q) = make_float4(oacc[4 * q][0], oacc[4 * q + 1][0], oacc[4 * q + 2][0], oacc[4 * q + 3][0]);
        *(float4*)(og + (cg * 8 + g) * 256 + 64 * t + 32 + 16 * w + 4 * q) = make_float4(oacc[4 * q][1], oacc[4 * q + 1][1], oacc[4 * q + 2][1], oacc[4 * q + 3][1]);
    }
    __syncthreads();
    float* P0p = part + ((size_t)(col * 2 + kvh) * S + s) * 8 * GP;
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float M = -FINF; for (int c = 0; c < NCG; c++) M = fmaxf(M, mg[(c * 8 + r) * 2]);
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int c = 0; c < NCG; c++) { const float f = M == -FINF ? 0.f : exp2f(mg[(c * 8 + r) * 2] - M); L += f * mg[(c * 8 + r) * 2 + 1]; O += f * og[(c * 8 + r) * 256 + tid]; }
        P0p[(size_t)r * GP + 8 + tid] = O;
        if (tid == 0) { P0p[(size_t)r * GP] = M; P0p[(size_t)r * GP + 1] = L; }
    }
}

// ---------------------------------------------------------------- 4. juncao + rotacao do V desfeita + gate
__device__ __forceinline__ void finish(float o, const float* gate, float* out, float* sm) {
    const int d = threadIdx.x, lane = d & 31, wid = d >> 5;
    __syncthreads();
    sm[d] = o;
    __syncthreads();
    if (wid < 4) {   // 4 blocos de rotacao de 64
        float v[2] = {sm[wid * 64 + 2 * lane], sm[wid * 64 + 2 * lane + 1]};
        fwht_warp<2>(v, lane);
        out[wid * 64 + 2 * lane] = v[0] / (1.f + __expf(-gate[wid * 64 + 2 * lane]));
        out[wid * 64 + 2 * lane + 1] = v[1] / (1.f + __expf(-gate[wid * 64 + 2 * lane + 1]));
    }
}
template <int S>
__global__ void __launch_bounds__(256) attn_comb(const float* __restrict__ part, const float* __restrict__ G, float* __restrict__ out) {
    __shared__ float sm[256];
    const int qh = blockIdx.x, col = blockIdx.y, kvh = qh >> 3, g = qh & 7, d = threadIdx.x;
    const float* P = part + (((size_t)(col * 2 + kvh) * S) * 8 + g) * GP;
    float ms[S], ls[S], os[S];
#pragma unroll
    for (int s = 0; s < S; s++) { const float* Ps = P + (size_t)s * 8 * GP; ms[s] = Ps[0]; ls[s] = Ps[1]; os[s] = Ps[8 + d]; }
    float M = -FINF;
#pragma unroll
    for (int s = 0; s < S; s++) M = fmaxf(M, ms[s]);
    float L = 0.f, O = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) { const float f = exp2f(ms[s] - M); L += f * ls[s]; O += f * os[s]; }
    finish(O / L, G + ((size_t)col * 16 + qh) * 256, out + ((size_t)col * 16 + qh) * 256, sm);
}

// referencia (f32, lenta): mesmas celulas (a lista sel), mesma dequantizacao, soma em f32
__global__ void __launch_bounds__(256) attn_ref(const __half* __restrict__ Q16, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
                                                const int* __restrict__ sel, int P0, const float* __restrict__ G, float* __restrict__ out) {
    __shared__ float sc[SELN * 4], sm[256], red[8];
    const int qh = blockIdx.x, col = blockIdx.y, kvh = qh >> 3, d = threadIdx.x, lane = d & 31, wid = d >> 5, pos = P0 + col;
    __shared__ float qs[256];
    qs[d] = __half2float(Q16[((size_t)col * 16 + qh) * 256 + d]);
    __syncthreads();
    for (int e = wid; e < SELN * 4; e += 8) {
        const int pool = sel[(size_t)col * SELN + (e >> 2)], cell = 4 * pool + (e & 3);
        float a = -FINF;
        if (pool >= 0 && cell <= pos) {
            a = 0.f;
            const unsigned char* nb = kv_nib((void*)Kc, MAXCTX, kvh, cell); const __half* sb = kv_sc((void*)Kc, MAXCTX, kvh, cell);
            for (int j = lane; j < 256; j += 32) {
                const unsigned byte = nb[16 * (j >> 5) + (j & 15)]; const int nib = (j & 16) ? byte >> 4 : byte & 15;
                a += qs[j] * (float)(nib - 8) * __half2float(sb[j >> 5]);
            }
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            a *= ATTN_SCALE;
        }
        if (lane == 0) sc[e] = a;
    }
    __syncthreads();
    float mx = -FINF; for (int e = 0; e < SELN * 4; e++) mx = fmaxf(mx, sc[e]);
    float Z = 0.f, acc = 0.f;
    for (int e = 0; e < SELN * 4; e++) {
        const float p = __expf(sc[e] - mx); if (p == 0.f) continue;
        const int pool = sel[(size_t)col * SELN + (e >> 2)], cell = 4 * pool + (e & 3);
        const unsigned char* nb = kv_nib((void*)Vc, MAXCTX, kvh, cell); const __half* sb = kv_sc((void*)Vc, MAXCTX, kvh, cell);
        const unsigned byte = nb[16 * (d >> 5) + (d & 15)]; const int nib = (d & 16) ? byte >> 4 : byte & 15;
        Z += p; acc += p * (float)(nib - 8) * __half2float(sb[d >> 5]);
    }
    finish(acc / Z, G + ((size_t)col * 16 + qh) * 256, out + ((size_t)col * 16 + qh) * 256, sm);
}

// ---------------------------------------------------------------- dados sinteticos
__device__ __forceinline__ unsigned hash32(unsigned x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__global__ void fill_kv(unsigned char* kv, unsigned seed) {   // nibbles aleatorios; escalas f16 em [0,01, 0,05]
    const size_t nb = (size_t)2 * MAXCTX * KV_NIB, ns = (size_t)2 * MAXCTX * KV_NSC;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nb / 4 + ns; i += (size_t)gridDim.x * blockDim.x) {
        if (i < nb / 4) ((unsigned*)kv)[i] = hash32((unsigned)i * 2654435761u + seed);
        else { const size_t j = i - nb / 4; ((__half*)(kv + nb))[j] = __float2half(0.01f + 0.04f * (hash32((unsigned)j + seed * 7u) & 0xffff) / 65535.f); }
    }
}
__device__ float gauss(unsigned h) { float s = 0.f; for (int i = 0; i < 4; i++) { s += (hash32(h + i * 0x9e3779b9u) & 0xffff) / 65535.f; } return (s - 2.f) * 1.7320508f; }
__global__ void fill_f16(__half* p, size_t n, unsigned seed, float sc) { for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = __float2half(sc * gauss((unsigned)i * 2246822519u + seed)); }
// q do indexer da coluna j = base + sigma * ruido_j (sigma = 0: colunas identicas; grande: independentes)
__global__ void fill_qi(float* qi, int m, unsigned seed, float sigma) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m * 512; i += gridDim.x * blockDim.x) {
        const int j = i / 512, k = i % 512;
        qi[i] = gauss(k * 2246822519u + seed) + sigma * gauss(i * 3266489917u + seed + 77u);
    }
}
__global__ void fill_f32(float* p, size_t n, unsigned seed, float sc) { for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = sc * gauss((unsigned)i * 2246822519u + seed); }
__global__ void empty_k() {}

struct Layer { unsigned char *K, *V; __half* PK; float *QI, *G, *out, *SC; __half* Q16; int* sel; unsigned* gmax; };

int main(int argc, char** argv) {
    const int ctx = argc > 1 ? atoi(argv[1]) : 29000, m = argc > 2 ? atoi(argv[2]) : 8;
    const float sigma = argc > 3 ? (float)atof(argv[3]) : 0.3f;
    int S = argc > 4 ? atoi(argv[4]) : 16;
    const int NL = argc > 5 ? atoi(argv[5]) : 10, iters = argc > 6 ? atoi(argv[6]) : 20, check = argc > 7 ? atoi(argv[7]) : 1;
    const int P0 = ctx, nvtot = (P0 + m) / 4;           // as colunas ficam nas posicoes P0 .. P0 + m - 1
    if ((P0 + 1) / 4 <= IXK) { printf("ctx %d: nv <= 512, o caminho e denso (nao medido aqui)\n", ctx); return 1; }
    if (P0 + m > MAXCTX) { printf("ctx + m > %d\n", MAXCTX); return 1; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    const size_t kvb = (size_t)2 * MAXCTX * (KV_NIB + 2 * KV_NSC);
    const size_t need = (size_t)NL * (2 * kvb + (size_t)nvtot * 256 + (size_t)m * NVMAX * 4 + 1000000) + ((size_t)64 << 20);
    printf("GPU livre %.0f MiB, uso previsto %.0f MiB\n", fr / 1048576., need / 1048576.);
    if (need > (640ull << 20) || fr < need + (1536ull << 20)) { printf("memoria: acima do limite de 640 MiB do microbench ou VRAM livre curta\n"); return 1; }
    std::vector<Layer> L(NL);
    for (int l = 0; l < NL; l++) {
        Layer& y = L[l];
        CK(cudaMalloc(&y.K, kvb)); CK(cudaMalloc(&y.V, kvb));
        CK(cudaMalloc(&y.PK, (size_t)nvtot * 256)); CK(cudaMalloc(&y.QI, m * 512 * 4)); CK(cudaMalloc(&y.G, m * 4096 * 4)); CK(cudaMalloc(&y.out, m * 4096 * 4));
        CK(cudaMalloc(&y.SC, (size_t)m * NVMAX * 4)); CK(cudaMalloc(&y.Q16, m * 4096 * 2)); CK(cudaMalloc(&y.sel, (size_t)m * SELN * 4)); CK(cudaMalloc(&y.gmax, 64)); CK(cudaMemset(y.gmax, 0, 64));
        fill_kv<<<2048, 256>>>(y.K, 11 + l); fill_kv<<<2048, 256>>>(y.V, 5000 + l);
        fill_f16<<<512, 256>>>(y.PK, (size_t)nvtot * 128, 77 + l, 1.f); fill_qi<<<16, 256>>>(y.QI, m, 99 + l, sigma);
        fill_f32<<<64, 256>>>(y.G, (size_t)m * 4096, 31 + l, 1.f); fill_f16<<<64, 256>>>(y.Q16, (size_t)m * 4096, 55 + l, 6.f);
        CK(cudaMemset(y.sel, 0xff, (size_t)m * SELN * 4)); CK(cudaMemset(y.SC, 0, (size_t)m * NVMAX * 4));
    }
    float* part; CK(cudaMalloc(&part, (size_t)m * 2 * 64 * 8 * GP * 4));
    CK(cudaDeviceSynchronize());
    const int smem = NCG * PSTB + 4 * 80 * 4;
    CK(cudaFuncSetAttribute(attn_part, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const int NTLm = (m * 4 + 7) / 8;
    auto launch = [&](int which, const Layer& y, cudaStream_t st) {
        const int gs = (nvtot + 63) / 64;
        if (which == 0) { if (NTLm == 1) ix_scores<1><<<gs, 128, 0, st>>>(y.PK, y.QI, m, nvtot, y.SC, y.gmax); else if (NTLm == 2) ix_scores<2><<<gs, 128, 0, st>>>(y.PK, y.QI, m, nvtot, y.SC, y.gmax);
                          else if (NTLm == 3) ix_scores<3><<<gs, 128, 0, st>>>(y.PK, y.QI, m, nvtot, y.SC, y.gmax); else ix_scores<4><<<gs, 128, 0, st>>>(y.PK, y.QI, m, nvtot, y.SC, y.gmax); }
        if (which == 1) ix_select<<<m, 1024, 0, st>>>(y.SC, y.gmax, P0, y.sel);
        if (which == 2) attn_part<<<dim3(S, 2, m), 256, smem, st>>>(y.Q16, y.K, y.V, y.sel, P0, S, part);
        if (which == 3) { dim3 gg(16, m);
            switch (S) { case 4: attn_comb<4><<<gg, 256, 0, st>>>(part, y.G, y.out); break; case 8: attn_comb<8><<<gg, 256, 0, st>>>(part, y.G, y.out); break;
                case 12: attn_comb<12><<<gg, 256, 0, st>>>(part, y.G, y.out); break; case 16: attn_comb<16><<<gg, 256, 0, st>>>(part, y.G, y.out); break;
                case 24: attn_comb<24><<<gg, 256, 0, st>>>(part, y.G, y.out); break; case 32: attn_comb<32><<<gg, 256, 0, st>>>(part, y.G, y.out); break;
                default: printf("S sem template\n"); exit(1); } }
    };
    cudaStream_t st; CK(cudaStreamCreate(&st));
    // ---- verificacao
    for (int which = 0; which < 4; which++) launch(which, L[0], st);
    CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
    std::vector<int> sel((size_t)m * SELN); CK(cudaMemcpy(sel.data(), L[0].sel, sel.size() * 4, cudaMemcpyDeviceToHost));
    if (check) { std::vector<float> pp((size_t)m * 2 * 64 * 8 * GP); CK(cudaMemcpy(pp.data(), part, pp.size() * 4, cudaMemcpyDeviceToHost));
        for (int g_ = 0; g_ < 8; g_++) for (int s_ = 0; s_ < S; s_++) { const float* P = &pp[(((size_t)0 * S + s_) * 8 + g_) * GP]; int nn = 0; for (int d = 0; d < 256; d++) nn += !(fabsf(P[8 + d]) < 1e30f);
            if (nn || !(fabsf(P[0])<1e30f) || !(fabsf(P[1])<1e30f)) printf("  part g%d s%d: m %.3f l %.3f o0 %.4f o255 %.4f nan/inf %d\n", g_, s_, P[0], P[1], P[8], P[263], nn); if (g_ != 1) break; } }
    {   // union e sobreposicao
        std::set<int> un; size_t bad = 0;
        for (int j = 0; j < m; j++) { std::set<int> mine; for (int e = 0; e < IXK; e++) { const int p = sel[(size_t)j * SELN + e]; if (p < 0 || p >= nvtot) bad++; else { un.insert(p); mine.insert(p); } if (mine.size() != (size_t)e + 1) { bad++; break; } } }
        const double ucells = (un.size() + m) * 4.0;
        printf("selecao: ctx %d m %d sigma %.2f: uniao %zu pools (%.2fx de uma coluna), invalidos/duplicados %zu\n", ctx, m, sigma, un.size(), un.size() / 512.0, bad);
        if (check) {   // top-512 exato na CPU contra a GPU
            std::vector<__half> pk((size_t)nvtot * 128); std::vector<float> qi(m * 512);
            CK(cudaMemcpy(pk.data(), L[0].PK, pk.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(qi.data(), L[0].QI, m * 512 * 4, cudaMemcpyDeviceToHost));
            double minov = 1.0;
            for (int j = 0; j < m; j++) {
                const int nv = (P0 + j + 1) >> 2; std::vector<std::pair<float, int>> sc(nv);
                for (int p = 0; p < nv; p++) { float tot = 0; for (int h = 0; h < 4; h++) { float a = 0; for (int d = 0; d < 128; d++) a += __half2float(__float2half(qi[j * 512 + h * 128 + d])) * __half2float(pk[(size_t)p * 128 + d]); tot += std::max(a, 0.f); } sc[p] = {tot * 0.08838834764831845f, p}; }
                std::partial_sort(sc.begin(), sc.begin() + IXK, sc.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                std::set<int> ref; for (int e = 0; e < IXK; e++) ref.insert(sc[e].second);
                int hit = 0; for (int e = 0; e < IXK; e++) hit += ref.count(sel[(size_t)j * SELN + e]);
                minov = std::min(minov, hit / 512.0);
                if (sel[(size_t)j * SELN + IXK] != nv) printf("cauda errada col %d\n", j);
            }
            printf("select vs CPU: menor interseccao %.4f (f16/ordem de soma mudam so os empates quase exatos)\n", minov);
            float *o2; CK(cudaMalloc(&o2, m * 4096 * 4));
            attn_ref<<<dim3(16, m), 256, 0, st>>>(L[0].Q16, L[0].K, L[0].V, L[0].sel, P0, L[0].G, o2);
            CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
            std::vector<float> a(m * 4096), b(m * 4096);
            CK(cudaMemcpy(a.data(), L[0].out, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost));
            double me = 0, rn = 0, rd = 0; for (size_t i = 0; i < a.size(); i++) { me = std::max(me, (double)fabsf(a[i] - b[i])); rn += (a[i] - b[i]) * (double)(a[i] - b[i]); rd += (double)b[i] * b[i]; }
            for (int i : {0,1,2,3,100,255,256,1000}) printf("  out[%d] gpu %.5f ref %.5f\n", i, a[i], b[i]);
            printf("attn vs referencia f32: erro max %.3e, erro relativo (norma) %.3e (|ref| max %.3f)\n", me, sqrt(rn / rd), *std::max_element(b.begin(), b.end(), [](float x, float y) { return fabsf(x) < fabsf(y); }));
            cudaFree(o2);
        }
        // piso de bytes
        const double kvb_ = (un.size() + m) * 4.0 * 576.0, pkb = (double)nvtot * 256.0, bw = 884e9;
        printf("piso: PK %.2f MiB + KV da uniao %.2f MiB = %.2f MiB -> %.2f us a 884 GB/s (uma coluna so: KV %.2f MiB)\n", pkb / 1048576, kvb_ / 1048576, (pkb + kvb_) / 1048576, (pkb + kvb_) / bw * 1e6, 2052 * 576.0 / 1048576);
        (void)ucells;
    }
    // ---- tempo: grafo de NL camadas por kernel e da cadeia
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timeg = [&](int mask, int nl_launch_empty) {
        cudaGraph_t gr; cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; l++) for (int w = 0; w < 4; w++) if (mask >> w & 1) launch(w, L[l], st);
        for (int i = 0; i < nl_launch_empty; i++) empty_k<<<1, 32, 0, st>>>();
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0)); 
        for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        for (int i = 0; i < iters; i++) { cudaEventRecord(e0, st); CK(cudaGraphLaunch(ex, st)); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms); }
        std::sort(ts.begin(), ts.end());
        cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
        return ts[ts.size() / 2] * 1000.0 / NL;   // us por camada, mediana
    };
    const double t0 = timeg(1, 0), t1 = timeg(2, 0), t2 = timeg(4, 0), t3 = timeg(8, 0), tall = timeg(15, 0);
    // custo de um no vazio num grafo em cadeia (o fixo por kernel)
    cudaGraph_t gr; cudaGraphExec_t ex; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 400; i++) empty_k<<<1, 32, 0, st>>>();
    CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0));
    for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ex, st));
    CK(cudaStreamSynchronize(st)); cudaEventRecord(e0, st); for (int i = 0; i < 10; i++) CK(cudaGraphLaunch(ex, st)); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1); const double node = ms * 1000.0 / 10 / 400;
    printf("TABELA ctx=%d m=%d sigma=%.2f S=%d | scores %.1f  select %.1f  part %.1f  comb %.1f  | soma %.1f  cadeia %.1f us/camada | no vazio %.2f us | passo (10 camadas) %.3f ms\n",
           ctx, m, sigma, S, t0, t1, t2, t3, t0 + t1 + t2 + t3, tall, node, tall * 10 / 1000.0);
    return 0;
}
