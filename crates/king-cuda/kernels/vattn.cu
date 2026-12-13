// Atencao QSA de T colunas da verificacao fora do S6 (V0c, tools/vbench/v0c/attn_m.cu; docs/fase-v/v2-integracao.md): KV q4_0 com a
// rotacao do King (kvq4.cuh), K^T e P*V em tensor core, K/V por cp.async, flash-decoding por (fatia, cabeca kv, coluna).
// A selecao e a do prefill (pf_ix_select, exata): v2a_sel so a reescreve como lista de pools. A posicao vem do dispositivo (CUDA graph).
#include <cuda_fp16.h>
#include "kvq4.cuh"
#define FINF __int_as_float(0x7f800000)
#define IXK 512
#define SELN 516            // 512 pools escolhidos + a cauda + 3 de enchimento (multiplo de 4)
#define NTILE (SELN / 4)
#define CLMAX_V 2052        // = CLMAX do prefill.cu (4 IXK + 4)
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
extern "C" __global__ void __launch_bounds__(256) attn_part(const __half* __restrict__ Q16, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
                                                const int* __restrict__ sel, const unsigned* __restrict__ posp, unsigned max_ctx, int S, float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char sm[];
    int* pl = (int*)(sm + NCG * PSTB);
    const int s = blockIdx.x, kvh = blockIdx.y, col = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, w = warp & 1, cg = warp >> 1, gi = tid & 63, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int pos = (int)posp[col];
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
                const void* src = kk < 8 ? (const void*)(kv_nib((void*)base, max_ctx, kvh, cell) + 16 * kk) : (const void*)kv_sc((void*)base, max_ctx, kvh, cell);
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
__device__ __forceinline__ void attn_comb_body(const float* __restrict__ part, const float* __restrict__ qkv, float* __restrict__ out) {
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
    finish(O / L, qkv + (size_t)col * 9216 + qh * 512 + 256, out + ((size_t)col * 16 + qh) * 256, sm);
}


extern "C" __global__ void __launch_bounds__(256) attn_comb16(const float* __restrict__ part, const float* __restrict__ qkv, float* __restrict__ out) { attn_comb_body<16>(part, qkv, out); }

// q_rope f32 [t][4096] (ja rotacionada pelo attn_prep_t) -> f16 [t][4096]. grid t, 256 threads.
extern "C" __global__ void v2a_q16(const float* q, __half* q16) {
    for (int i = threadIdx.x; i < 4096; i += 256) q16[(size_t)blockIdx.x * 4096 + i] = __float2half(q[(size_t)blockIdx.x * 4096 + i]);
}
// lista de celulas do pf_ix_select (cl [t][CLMAX]: IXK pools de 4 celulas em ordem de indice e a cauda; ncl = -1: densa, celulas 0..pos)
// -> lista de pools sel [t][SELN] (-1 = vazio). grid t, 256 threads.
extern "C" __global__ void v2a_sel(const int* cl, const int* ncl, const unsigned* posp, int* sel) {
    const int t = blockIdx.x, n = ncl[t];
    int* o = sel + (size_t)t * SELN;
    const int p = (int)posp[t] + 1;
    for (int i = threadIdx.x; i < SELN; i += 256) {
        int v = -1;
        if (n < 0) { if (4 * i < p) v = i; }
        else if (i < IXK) v = cl[(size_t)t * CLMAX_V + 4 * i] >> 2;
        else if (i == IXK && n > 4 * IXK) v = cl[(size_t)t * CLMAX_V + 4 * IXK] >> 2;
        o[i] = v;
    }
}
