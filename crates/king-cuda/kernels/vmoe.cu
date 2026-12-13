// Fase V0a: MoE da verificacao de m = 1..8 colunas, em kernels de grade cheia (docs/fase-v/v0a-moe.md).
//
// Le o layout repacked que o King ja tem na VRAM (gemv_fast.rs::repack: unidade = 1 bloco, 32 unidades = 1 tile, cada pedaco
// de 16 B da unidade e um plano lane-major, tile[k * 512 + lane * 16]). Nenhuma segunda copia dos pesos.
//
// Desenho (so as ideias do estudo seppia; codigo proprio):
//  - a UNIAO dos experts das m colunas e deduplicada dentro do kernel (cada bloco refaz, e um trabalho minusculo), com a mascara
//    das colunas que usam cada expert; o peso de um expert e lido da DRAM uma vez, qualquer que seja o numero de colunas;
//  - o trabalho e (expert da uniao, tile): cada warp pega uma faixa contigua de tiles de TODA a grade (nuniq * 128 tiles),
//    sem dono fixo por expert, e o resto da divisao tambem e repartido;
//  - em cada warp a lane l e a dona da unidade l do tile, entao os 16 B que ela consome sao os 16 B que ela mesma le: carga
//    coalescida (512 B contiguos por instrucao) direto para registradores, com o tile seguinte em voo durante a conta;
//  - x de cada coluna em int8 por bloco de 32 (escala = amax / 127), quantizado no proprio kernel; dp4a por coluna da mascara;
//  - gate + up + SwiGLU no mesmo warp (tile do gate e tile do up das mesmas linhas); h em f32 na global;
//  - down: h * peso de roteamento quantizado por warp na smem, dot por coluna, soma entre experts por atomicAdd em y
//    (mode 0) ou escrita parcial + kernel de reducao (mode 1).
// Formatos: gate/up IQ4_XS, down Q4_K (os do modelo); expert compartilhado Q8_0 (vo_sh_gu / vo_sh_dn).
#include <stdint.h>
#include <cuda_fp16.h>
#include "gemv_fast.cuh"   // u32, hlo/hhi, scale_min

#define MAXU 64
#define XKB 272            // bytes entre blocos de 256 elementos de x na smem (256 + 16: sem conflito de banco entre as 8 lanes kb)
#define NEXP_TILES 128     // tiles (de gate+up, ou de down) por expert
#define TIQ4 4352          // bytes de um tile IQ4_XS (32 unidades de 136 B)
#define TQ4K 4608          // bytes de um tile Q4_K (32 unidades de 144 B)
#define TQ80 2176          // bytes de um tile Q8_0 (32 unidades de 68 B)
#define DPA(a, b, c) __dp4a((int)(a), (int)(b), (int)(c))

struct Ws {                // workspace global entre os kernels de uma camada
    int nu, pad;
    int uni[MAXU];         // slot (indice no pool) do expert da uniao
    int mask[MAXU];        // colunas que o usam
    float wt[MAXU][8];     // peso de roteamento do expert u na coluna c
    int kmap[MAXU][8];     // posicao do expert u no top-8 da coluna c
};

__device__ __forceinline__ uint4 ldw(const uint4* p) { return __ldcs(p); }

// ---------------------------------------------------------------------------------------------------- tabela IQ4 com sinal
#define KS4(a, b, c, d) ((u32)((a) & 0xff) | ((u32)((b) & 0xff) << 8) | ((u32)((c) & 0xff) << 16) | ((u32)((d) & 0xff) << 24))
// 8 nibbles (4 bytes) -> (valores dos nibbles baixos, valores dos altos) como 4 int8 com sinal cada
template <bool PM = false> __device__ __forceinline__ uint2 iq4s(u32 q4) {
    const u32 t0 = KS4(-127, -104, -83, -65), t1 = KS4(-49, -35, -22, -10), t2 = KS4(1, 13, 25, 38), t3 = KS4(53, 69, 89, 113);
    u32 tmp[2];
    const u32 sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 low = __byte_perm(t0, t1, q4 >> (16 * i)), high = __byte_perm(t2, t3, q4 >> (16 * i));
        tmp[i] = __byte_perm(low, high, sel >> (16 * i));
    }
    // PM: sem o destrocar final: (lo0,hi0,lo1,hi1) e (lo2,hi2,lo3,hi3); o x e permutado igual em quant_x<_, true>
    if (PM) return make_uint2(tmp[0], tmp[1]);
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// ------------------------------------------------------------------------------------------------ x em int8 (smem)
// x f32 [n_cols][ld] -> xq int8 [c][kb][XKB] + xs f32 [c][kb * 9 + ib]; K = 2048 (8 blocos de 256): thread t pega 8 floats.
// Chamado por todas as threads do bloco (256).
template <bool XM = false, bool PM = false> __device__ __forceinline__ void quant_x(const float* __restrict__ x, int m, signed char* xq, float* xs, int t, float* xm = nullptr) {
    float4 f[8][2];
#pragma unroll
    for (int c = 0; c < 8; c++) if (c < m) { const float4* p = (const float4*)(x + c * 2048 + t * 8); f[c][0] = p[0]; f[c][1] = p[1]; }
#pragma unroll
    for (int c = 0; c < 8; c++) if (c < m) {
        float a = fmaxf(fmaxf(fmaxf(fabsf(f[c][0].x), fabsf(f[c][0].y)), fmaxf(fabsf(f[c][0].z), fabsf(f[c][0].w))),
                        fmaxf(fmaxf(fabsf(f[c][1].x), fabsf(f[c][1].y)), fmaxf(fabsf(f[c][1].z), fabsf(f[c][1].w))));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        const float inv = a > 0.f ? 127.f / a : 0.f;
        u32 w0 = 0, w1 = 0; int sum = 0;
        const float v[8] = {f[c][0].x, f[c][0].y, f[c][0].z, f[c][0].w, f[c][1].x, f[c][1].y, f[c][1].z, f[c][1].w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q0 = __float2int_rn(v[i] * inv), q1 = __float2int_rn(v[4 + i] * inv); sum += q0 + q1;
            w0 |= ((u32)q0 & 0xffu) << (8 * i); w1 |= ((u32)q1 & 0xffu) << (8 * i);
        }
        const int kb = t >> 5, ib = (t >> 2) & 7;
        if (PM) {   // palavra j = 2w: (x[4w],x[16+4w],x[4w+1],x[17+4w]); j = 2w+1: (x[4w+2],x[18+4w],x[4w+3],x[19+4w]); w = t & 3
            const int q = t & 3, s1 = (t & ~3) + (q >> 1), s2 = s1 + 2;
            const u32 a0 = __shfl_sync(0xffffffffu, w0, s1), a1 = __shfl_sync(0xffffffffu, w1, s1);
            const u32 b0 = __shfl_sync(0xffffffffu, w0, s2), b1 = __shfl_sync(0xffffffffu, w1, s2);
            const u32 lo4 = (q & 1) ? a1 : a0, hi4 = (q & 1) ? b1 : b0;
            w0 = __byte_perm(lo4, hi4, 0x5140); w1 = __byte_perm(lo4, hi4, 0x7362);
        }
        *(uint2*)(xq + c * 8 * XKB + kb * XKB + ib * 32 + (t & 3) * 8) = make_uint2(w0, w1);
        if (XM) { sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2); }
        if ((t & 3) == 0) { xs[c * 72 + kb * 9 + ib] = a * (1.f / 127.f); if (XM) xm[c * 72 + kb * 9 + ib] = a * (1.f / 127.f) * (float)sum; }
    }
}

// ------------------------------------------------------------------------------------------------ uniao dos experts (smem)
struct SU { int id[64]; int rank[64]; int uni[MAXU]; int mask[MAXU]; float wt[MAXU][8]; int kmap[MAXU][8]; int nu, c0, c1; };

// ids int [m][8], wts f32 [m][8]; threads 0..63 trabalham; o resto so participa das barreiras
template <class S, bool KM = true> __device__ void build_union(S& su, const int* __restrict__ ids, const float* __restrict__ wts, int m, int t) {
    if (t < 64) { su.id[t] = (t >> 3) < m ? ids[t] : -1; su.mask[t] = 0; }
    __syncthreads();
    bool leader = false; int id = -1;
    if (t < 64) { id = su.id[t]; leader = id >= 0; for (int j = 0; j < t; j++) leader = leader && su.id[j] != id; }
    unsigned b = 0;
    if (t < 64) b = __ballot_sync(0xffffffffu, leader);
    if (t == 31) su.c0 = __popc(b);
    if (t == 63) su.c1 = __popc(b);
    __syncthreads();
    if (t < 64 && leader) { const int r = __popc(b & ((1u << (t & 31)) - 1u)) + (t >= 32 ? su.c0 : 0); su.rank[t] = r; su.uni[r] = id; }
    __syncthreads();
    if (t < 64 && id >= 0) {
        int j = 0; while (su.id[j] != id) j++;           // primeira ocorrencia = o lider
        const int r = su.rank[j], c = t >> 3;
        atomicOr(&su.mask[r], 1 << c);
        su.wt[r][c] = wts[t]; if constexpr (KM) su.kmap[r][c] = t & 7;
    }
    __syncthreads();
    if (t == 0) su.nu = su.c0 + su.c1;
    __syncthreads();
}

// faixa contigua de itens deste warp (resto repartido: nenhum warp tem mais de 1 item a mais que outro)
__device__ __forceinline__ void my_range(int n, int gw, int nw, int& s, int& cnt) {
    const int b = n / nw, r = n - b * nw;
    s = gw * b + (gw < r ? gw : r); cnt = b + (gw < r ? 1 : 0);
}

// ================================================================================================================ gate/up
struct UI4 { uint4 q[8]; uint2 t; };   // uma unidade IQ4_XS (136 B): 8 planos de 16 B + 8 B de cauda (d, scales_h, scales_l)
__device__ __forceinline__ void ld_iq4(UI4& u, const unsigned char* tile, int lane) {
    const uint4* p = (const uint4*)tile + lane;
#pragma unroll
    for (int k = 0; k < 8; k++) u.q[k] = ldw(p + 32 * k);
    u.t = __ldcs((const uint2*)(tile + 4096) + lane);
}

// acumula na lane (sem somar entre lanes) a conta da unidade contra as colunas da mascara
template <bool PM = false, class T> __device__ __forceinline__ void dot_iq4(float (&acc)[8], const T& u, const signed char* xq, const float* xs, int kb, unsigned mask, int diag) {
    const float d = hlo(u.t.x); const u32 sh = u.t.x >> 16, sl = u.t.y;
    if (diag == 1) { u32 z = u.t.x ^ u.t.y; for (int k = 0; k < 8; k++) z ^= u.q[k].x ^ u.q[k].y ^ u.q[k].z ^ u.q[k].w; acc[0] += (float)z; return; }
#pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        const int ls = (int)((sl >> (4 * ib)) & 0xfu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        const float sc = d * (float)(ls - 32);
        const uint4 pl = u.q[ib];
        const uint2 v0 = iq4s<PM>(pl.x), v1 = iq4s<PM>(pl.y), v2 = iq4s<PM>(pl.z), v3 = iq4s<PM>(pl.w);
#pragma unroll
        for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
            if (diag == 3) { acc[c] += (float)(v0.x ^ v1.x ^ v2.x ^ v3.x ^ v0.y ^ v1.y ^ v2.y ^ v3.y); continue; }
            const uint4* xp = (const uint4*)(xq + c * 8 * XKB + kb * XKB + ib * 32);
            const uint4 x0 = diag == 2 ? make_uint4(c, ib, 3, 4) : xp[0], x1 = diag == 2 ? make_uint4(5, kb, 7, 8) : xp[1];
            int a = 0;
            if (PM) {
                a = DPA(v0.x, x0.x, a); a = DPA(v0.y, x0.y, a); a = DPA(v1.x, x0.z, a); a = DPA(v1.y, x0.w, a);
                a = DPA(v2.x, x1.x, a); a = DPA(v2.y, x1.y, a); a = DPA(v3.x, x1.z, a); a = DPA(v3.y, x1.w, a);
            } else {
                a = DPA(v0.x, x0.x, a); a = DPA(v1.x, x0.y, a); a = DPA(v2.x, x0.z, a); a = DPA(v3.x, x0.w, a);
                a = DPA(v0.y, x1.x, a); a = DPA(v1.y, x1.y, a); a = DPA(v2.y, x1.z, a); a = DPA(v3.y, x1.w, a);
            }
            acc[c] += sc * xs[c * 72 + kb * 9 + ib] * (float)a;
        }
    }
}

// gu: pool de experts (cada um 256 tiles de 4352 B: 128 de gate, 128 de up), x f32 [m][2048]; h f32 [MAXU][8][512] (silu(g) * u);
// o bloco 0 grava o workspace e zera y. grade = (blocos, 1, 1), 256 threads.
extern "C" __global__ void __launch_bounds__(256, 2)
vo_gu(const unsigned char* __restrict__ gu, unsigned long long estride, const int* __restrict__ ids, const float* __restrict__ wts,
      const float* __restrict__ x, int m, Ws* ws, float* __restrict__ h, float* __restrict__ y, int diag) {
    __shared__ SU su;
    __shared__ __align__(16) signed char xq[8 * 8 * XKB];
    __shared__ float xs[8 * 72];
    const int t = threadIdx.x, lane = t & 31, wib = t >> 5, wpb = blockDim.x >> 5;
    build_union(su, ids, wts, m, t);
    const int nu = su.nu, nitems = nu * NEXP_TILES;
    int s0, cnt; my_range(nitems, blockIdx.x * wpb + wib, gridDim.x * wpb, s0, cnt);
    const int row = lane >> 3, kb = lane & 7;
    UI4 cur, nxt;
    if (cnt > 0) { const int u = s0 / NEXP_TILES, p = s0 - u * NEXP_TILES; ld_iq4(cur, gu + (unsigned long long)su.uni[u] * estride + (unsigned long long)p * TIQ4, lane); }
    if (blockIdx.x == 0) {
        if (t < nu) { ws->uni[t] = su.uni[t]; ws->mask[t] = su.mask[t]; for (int c = 0; c < 8; c++) { ws->wt[t][c] = su.wt[t][c]; ws->kmap[t][c] = su.kmap[t][c]; } }
        if (t == 0) ws->nu = nu;
        for (int i = t; i < m * 2048; i += 256) y[i] = 0.f;
    }
    quant_x<false, true>(x, m, xq, xs, t);
    __syncthreads();
    for (int it = s0; it < s0 + cnt; it++) {
        const int u = it / NEXP_TILES, p = it - u * NEXP_TILES;
        const unsigned char* base = gu + (unsigned long long)su.uni[u] * estride;
        const unsigned mask = (unsigned)su.mask[u];
        ld_iq4(nxt, base + (unsigned long long)(NEXP_TILES + p) * TIQ4, lane);
        float ag[8], au[8];
#pragma unroll
        for (int c = 0; c < 8; c++) { ag[c] = 0.f; au[c] = 0.f; }
        dot_iq4<true>(ag, cur, xq, xs, kb, mask, diag);
        if (it + 1 < s0 + cnt) { const int u2 = (it + 1) / NEXP_TILES, p2 = it + 1 - u2 * NEXP_TILES; ld_iq4(cur, gu + (unsigned long long)su.uni[u2] * estride + (unsigned long long)p2 * TIQ4, lane); }
        dot_iq4<true>(au, nxt, xq, xs, kb, mask, diag);
#pragma unroll
        for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
            float g = ag[c], v = au[c];
            g += __shfl_xor_sync(0xffffffffu, g, 1); v += __shfl_xor_sync(0xffffffffu, v, 1);
            g += __shfl_xor_sync(0xffffffffu, g, 2); v += __shfl_xor_sync(0xffffffffu, v, 2);
            g += __shfl_xor_sync(0xffffffffu, g, 4); v += __shfl_xor_sync(0xffffffffu, v, 4);
            if (kb == 0) h[(u * 8 + c) * 512 + p * 4 + row] = g / (1.f + __expf(-g)) * v;
        }
    }
}

// ================================================================================================================== down
struct UQ4 { uint4 q[9]; };   // uma unidade Q4_K (144 B): cabecalho (d, dmin, 12 B de escalas) + 8 planos de qs
template <class T> __device__ __forceinline__ void ld_q4k(T& u, const unsigned char* tile, int lane) {
    const uint4* p = (const uint4*)tile + lane;
#pragma unroll
    for (int k = 0; k < 9; k++) u.q[k] = ldw(p + 32 * k);
}
#define XQW (2 * XKB)      // bytes de x int8 por coluna no quantizador do down (K = 512)

// h f32 [512] * wt -> int8 por bloco de 32 em xq/xs/xm da coluna c (smem do warp); lane = bloco * 2 + meia
__device__ __forceinline__ void quant_h(const float* __restrict__ hp, float wt, signed char* xq, float* xs, float* xm, int lane) {
    const float4* p = (const float4*)(hp + (lane >> 1) * 32 + (lane & 1) * 16);
    float4 f0 = __ldcg(p), f1 = __ldcg(p + 1), f2 = __ldcg(p + 2), f3 = __ldcg(p + 3);
    float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) { v[i] *= wt; a = fmaxf(a, fabsf(v[i])); }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    const float inv = a > 0.f ? 127.f / a : 0.f;
    u32 w[4]; int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w[i] = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { const int q = __float2int_rn(v[4 * i + j] * inv); sum += q; w[i] |= ((u32)q & 0xffu) << (8 * j); }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const int bl = lane >> 1, kb = bl >> 3, ib = bl & 7;
    *(uint4*)(xq + kb * XKB + ib * 32 + (lane & 1) * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    if ((lane & 1) == 0) { const float sc = a * (1.f / 127.f); xs[kb * 9 + ib] = sc; xm[kb * 9 + ib] = sc * (float)sum; }
}

// conta da unidade K-quant (Q4_K: planos 0 = cabecalho, 1..8 = qs; Q5_K: 0 = cabecalho, 1..2 = qh, 3..10 = qs) contra as colunas da mascara.
// xq/xs/xm: base das colunas, com os passos xqc (bytes) e xsc (floats) por coluna; kb = bloco de 256 da unidade na linha.
template <int F5, class T> __device__ __forceinline__ void dot_kq(float (&acc)[8], const T& u, const signed char* xq, const float* xs, const float* xm, int kb, unsigned mask, int xqc, int xsc, int diag) {
    const float d = hlo(u.q[0].x), dm = hhi(u.q[0].x);
    if (diag == 1) { u32 z = 0; for (int k = 0; k < (F5 ? 11 : 9); k++) z ^= u.q[k].x ^ u.q[k].y ^ u.q[k].z ^ u.q[k].w; acc[0] += (float)z; return; }
    const u32 hw[3] = {u.q[0].y, u.q[0].z, u.q[0].w};
    const u32 M = 0x0F0F0F0Fu;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        float s0, m0, s1, m1;
        scale_min(2 * g, hw, s0, m0); scale_min(2 * g + 1, hw, s1, m1);
        const float ds0 = d * s0, ds1 = d * s1, dm0 = dm * m0, dm1 = dm * m1;
        const uint4 A = u.q[(F5 ? 3 : 1) + 2 * g], B = u.q[(F5 ? 4 : 2) + 2 * g];
        u32 lw[8], hh[8];
        const u32 a8[8] = {A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w};
#pragma unroll
        for (int w = 0; w < 8; w++) {
            lw[w] = a8[w] & M; hh[w] = (a8[w] >> 4) & M;
            if (F5) {
                const u32 hq = w < 4 ? ((const u32*)&u.q[1])[w] : ((const u32*)&u.q[2])[w - 4];
                lw[w] |= ((hq >> (2 * g)) & 0x01010101u) << 4; hh[w] |= ((hq >> (2 * g + 1)) & 0x01010101u) << 4;
            }
        }
#pragma unroll
        for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
            const signed char* xb = xq + c * xqc + kb * XKB;
            if (diag == 3) { acc[c] += (float)(lw[0] ^ lw[1] ^ lw[2] ^ lw[3] ^ lw[4] ^ lw[5] ^ lw[6] ^ lw[7] ^ hh[0] ^ hh[7]); continue; }
            const uint4 l0 = *(const uint4*)(xb + 2 * g * 32), l1 = *(const uint4*)(xb + 2 * g * 32 + 16);
            const uint4 h0 = *(const uint4*)(xb + (2 * g + 1) * 32), h1 = *(const uint4*)(xb + (2 * g + 1) * 32 + 16);
            int lo = 0, hi = 0;
            lo = DPA(lw[0], l0.x, lo); lo = DPA(lw[1], l0.y, lo); lo = DPA(lw[2], l0.z, lo); lo = DPA(lw[3], l0.w, lo);
            lo = DPA(lw[4], l1.x, lo); lo = DPA(lw[5], l1.y, lo); lo = DPA(lw[6], l1.z, lo); lo = DPA(lw[7], l1.w, lo);
            hi = DPA(hh[0], h0.x, hi); hi = DPA(hh[1], h0.y, hi); hi = DPA(hh[2], h0.z, hi); hi = DPA(hh[3], h0.w, hi);
            hi = DPA(hh[4], h1.x, hi); hi = DPA(hh[5], h1.y, hi); hi = DPA(hh[6], h1.z, hi); hi = DPA(hh[7], h1.w, hi);
            const float* xsc_ = xs + c * xsc + kb * 9; const float* xmc = xm + c * xsc + kb * 9;
            acc[c] += ds0 * xsc_[2 * g] * (float)lo + ds1 * xsc_[2 * g + 1] * (float)hi - dm0 * xmc[2 * g] - dm1 * xmc[2 * g + 1];
        }
    }
}

// dn: pool de experts down Q4_K (128 tiles de 16 linhas, 4608 B), h do vo_gu; y f32 [m][2048] (mode 0: atomicAdd) ou
// pbuf f32 [8][m][2048] (mode 1: escrita parcial por posicao no top-8). 256 threads, smem por warp.
extern "C" __global__ void __launch_bounds__(256, 2)
vo_dn(const unsigned char* __restrict__ dn, unsigned long long estride, const Ws* __restrict__ ws, const float* __restrict__ h, int m,
      float* __restrict__ y, int mode, int diag) {
    __shared__ __align__(16) signed char sxq[8][8 * XQW];
    __shared__ float sxs[8][8 * 18], sxm[8][8 * 18];
    __shared__ int suni[MAXU], smask[MAXU];
    const int t = threadIdx.x, lane = t & 31, wib = t >> 5, wpb = blockDim.x >> 5;
    const int nu = ws->nu, nitems = nu * NEXP_TILES;
    if (t < nu) { suni[t] = ws->uni[t]; smask[t] = ws->mask[t]; }
    __syncthreads();
    int s0, cnt; my_range(nitems, blockIdx.x * wpb + wib, gridDim.x * wpb, s0, cnt);
    signed char* xq = sxq[wib]; float* xs = sxs[wib]; float* xm = sxm[wib];
    const int row = lane >> 1, kb = lane & 1;
    UQ4 cur, nxt;
    if (cnt > 0) { const int u = s0 / NEXP_TILES, p = s0 - u * NEXP_TILES; ld_q4k(cur, dn + (unsigned long long)suni[u] * estride + (unsigned long long)p * TQ4K, lane); }
    int qu = -1;
    for (int it = s0; it < s0 + cnt; it++) {
        const int u = it / NEXP_TILES, p = it - u * NEXP_TILES;
        if (it + 1 < s0 + cnt) { const int u2 = (it + 1) / NEXP_TILES, p2 = it + 1 - u2 * NEXP_TILES; ld_q4k(nxt, dn + (unsigned long long)suni[u2] * estride + (unsigned long long)p2 * TQ4K, lane); }
        const unsigned mask = (unsigned)smask[u];
        if (u != qu) {
            __syncwarp();
#pragma unroll
            for (int c = 0; c < 8; c++) if (mask & (1u << c)) quant_h(h + (u * 8 + c) * 512, ws->wt[u][c], xq + c * XQW, xs + c * 18, xm + c * 18, lane);
            __syncwarp();
            qu = u;
        }
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; c++) acc[c] = 0.f;
        dot_kq<0>(acc, cur, xq, xs, xm, kb, mask, XQW, 18, diag);
#pragma unroll
        for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
            const float v = acc[c] + __shfl_xor_sync(0xffffffffu, acc[c], 1);
            if (kb == 0) {
                const int r = p * 16 + row;
                if (mode == 0) atomicAdd(&y[c * 2048 + r], v);
                else y[(ws->kmap[u][c] * m + c) * 2048 + r] = v;
            }
        }
        if (it + 1 < s0 + cnt) cur = nxt;
    }
}

// mode 1: y[c][r] = soma das 8 posicoes do top-8 (as nao escritas por coluna ficam de fora: a mascara da coluna tem 8 experts)
extern "C" __global__ void vo_red(const float* __restrict__ pbuf, float* __restrict__ y, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * 2048) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) s += pbuf[k * m * 2048 + i];
    y[i] = s;
}

// ===================================================================================================== expert compartilhado Q8_0
struct UQ8 { uint4 q[4]; u32 d; };    // unidade Q8_0 (2 blocos de 32): 64 B de quants + 2 escalas f16
__device__ __forceinline__ void ld_q80(UQ8& u, const unsigned char* tile, int lane) {
    const uint4* p = (const uint4*)tile + lane;
#pragma unroll
    for (int k = 0; k < 4; k++) u.q[k] = ldw(p + 32 * k);
    u.d = __ldcs((const u32*)(tile + 2048) + lane);
}
// unidade `ul` da linha (elementos 64 ul ..): bloco de 256 kb = ul >> 2, sub-blocos 2 (ul & 3) e +1; xq/xs com os passos xqc / xsc por coluna
template <bool PM = false> __device__ __forceinline__ void dot_q80(float (&acc)[8], const UQ8& u, const signed char* xq, const float* xs, int xqc, int xsc, int ul, int m) {
    const int kb = ul >> 2, ib0 = 2 * (ul & 3);
#pragma unroll
    for (int b = 0; b < 2; b++) {
        const float d = b ? hhi(u.d) : hlo(u.d);
        uint4 q0 = u.q[2 * b], q1 = u.q[2 * b + 1];
        if (PM) {   // pesos na ordem do x permutado (A0,B0,A1,B1 | A2,B2,A3,B3)
            const uint4 a = q0, b2 = q1;
            q0 = make_uint4(__byte_perm(a.x, b2.x, 0x5140), __byte_perm(a.x, b2.x, 0x7362), __byte_perm(a.y, b2.y, 0x5140), __byte_perm(a.y, b2.y, 0x7362));
            q1 = make_uint4(__byte_perm(a.z, b2.z, 0x5140), __byte_perm(a.z, b2.z, 0x7362), __byte_perm(a.w, b2.w, 0x5140), __byte_perm(a.w, b2.w, 0x7362));
        }
#pragma unroll
        for (int c = 0; c < 8; c++) if (c < m) {
            const uint4* xp = (const uint4*)(xq + c * xqc + kb * XKB + (ib0 + b) * 32);
            const uint4 x0 = xp[0], x1 = xp[1];
            int a = 0;
            a = DPA(q0.x, x0.x, a); a = DPA(q0.y, x0.y, a); a = DPA(q0.z, x0.z, a); a = DPA(q0.w, x0.w, a);
            a = DPA(q1.x, x1.x, a); a = DPA(q1.y, x1.y, a); a = DPA(q1.z, x1.z, a); a = DPA(q1.w, x1.w, a);
            acc[c] += d * xs[c * xsc + kb * 9 + ib0 + b] * (float)a;
        }
    }
}

// shared gate+up: matriz de 1024 linhas (512 gate, 512 up) = 1024 tiles de 1 linha; um warp por linha de h (tile r e tile 512 + r);
// h f32 [8][512]. x f32 [m][2048]. grade = 512 / (wpb) blocos.
extern "C" __global__ void __launch_bounds__(256, 2)
vo_sh_gu(const unsigned char* __restrict__ w, const float* __restrict__ x, int m, float* __restrict__ h) {
    __shared__ __align__(16) signed char xq[8 * 8 * XKB];
    __shared__ float xs[8 * 72];
    const int t = threadIdx.x, lane = t & 31, r = blockIdx.x * (blockDim.x >> 5) + (t >> 5);
    UQ8 g, u;
    ld_q80(g, w + (unsigned long long)r * TQ80, lane); ld_q80(u, w + (unsigned long long)(512 + r) * TQ80, lane);
    quant_x(x, m, xq, xs, t);
    __syncthreads();
    float ag[8], au[8];
#pragma unroll
    for (int c = 0; c < 8; c++) { ag[c] = 0.f; au[c] = 0.f; }
    dot_q80(ag, g, xq, xs, 8 * XKB, 72, lane, m);
    dot_q80(au, u, xq, xs, 8 * XKB, 72, lane, m);
#pragma unroll
    for (int c = 0; c < 8; c++) if (c < m) {
        float a = ag[c], b = au[c];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
        if (lane == 0) h[c * 512 + r] = a / (1.f + __expf(-a)) * b;
    }
}

// shared down: 2048 linhas x 512, tiles de 4 linhas (8 unidades por linha); h f32 [m][512]; y f32 [m][2048] (escrita direta)
extern "C" __global__ void __launch_bounds__(256, 2)
vo_sh_dn(const unsigned char* __restrict__ w, const float* __restrict__ h, int m, float* __restrict__ y) {
    __shared__ __align__(16) signed char sxq[8][8 * XQW];
    __shared__ float sxs[8][8 * 18], sxm[8][8 * 18];
    const int t = threadIdx.x, lane = t & 31, wib = t >> 5, tile = blockIdx.x * (blockDim.x >> 5) + wib;
    UQ8 u;
    ld_q80(u, w + (unsigned long long)tile * TQ80, lane);
#pragma unroll
    for (int c = 0; c < 8; c++) if (c < m) quant_h(h + c * 512, 1.f, sxq[wib] + c * XQW, sxs[wib] + c * 18, sxm[wib] + c * 18, lane);
    __syncwarp();
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; c++) acc[c] = 0.f;
    dot_q80(acc, u, sxq[wib], sxs[wib], XQW, 18, lane & 7, m);
#pragma unroll
    for (int c = 0; c < 8; c++) if (c < m) {
        float a = acc[c];
        a += __shfl_xor_sync(0xffffffffu, a, 1); a += __shfl_xor_sync(0xffffffffu, a, 2); a += __shfl_xor_sync(0xffffffffu, a, 4);
        if ((lane & 7) == 0) y[c * 2048 + tile * 4 + (lane >> 3)] = a;
    }
}


// ====================================================================================================================== fundido
// UM lancamento por camada: gate/up + SwiGLU roteados, down roteado, gate/up e down do expert compartilhado. Persistente (2 blocos por
// SM, todos residentes). Lista de rodadas de 8 itens (1 item por warp), na ordem
//   S0 gate/up roteado (nu * 128 pares de tiles) | S1 gate/up compartilhado (512 pares de linhas) | S2 down roteado (nu * 128 tiles)
//   | S3 down compartilhado (512 tiles de 4 linhas); itens grandes primeiro, o ultimo e o menor (cauda curta).
// O bloco b faz as rodadas b, b + nb, ...; as 8 rodadas de um bloco sao do mesmo tipo (smem do x do gate/up e do h do down numa
// uniao, com __syncthreads na troca). Dependencias por contadores globais em `sy`: sy[u] = pares gate/up prontos do expert u (128),
// sy[64] = y zerado, sy[65] = pares do compartilhado (512), sy[66] = blocos terminados (o ultimo zera tudo).
#define TQ5K 5632
struct SMF {
    int uni[MAXU]; int mask[MAXU]; float wt[MAXU][8]; u32 bm[8]; int pre[8]; int rk[256]; int nu, last;
    union __align__(16) {
        struct { signed char xq[8 * 8 * XKB]; float xs[8 * 72]; float xm[8 * 72]; } g;
        struct { signed char xq[8 * 8 * XQW]; float xs[8 * 8 * 18]; float xm[8 * 8 * 18]; } d;   // h do down quantizado UMA vez por bloco: a coluna c pelo warp c
    } a;
};
template <int NP> struct TileT { uint4 q[NP]; uint2 t; };

__device__ __forceinline__ u32 ld_acq32(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// com saida por tempo (~0,3 s): um bug de dependencia vira resultado errado, nao um travamento do driver (TDR)
__device__ __forceinline__ void wait_ge(const u32* p, u32 v) { const long long t0 = clock64(); while (ld_acq32(p) < v) { __nanosleep(16); if (clock64() - t0 > 500000000ll) break; } }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

template <int NPL, int TL, class T> __device__ __forceinline__ void ld_t(T& u, const unsigned char* tile, int lane) {
    const uint4* p = (const uint4*)tile + lane;
#pragma unroll
    for (int k = 0; k < NPL; k++) u.q[k] = ldw(p + 32 * k);
    if (TL == 8) u.t = __ldcs((const uint2*)(tile + NPL * 512) + lane);
    if (TL == 4) u.t.x = __ldcs((const u32*)(tile + NPL * 512) + lane);
}
template <class T> __device__ __forceinline__ UQ8 as_q8(const T& t) { UQ8 u; for (int k = 0; k < 4; k++) u.q[k] = t.q[k]; u.d = t.t.x; return u; }

// uniao por mapa de bits dos 256 experts (ids reais, < 256): 4 barreiras, sem laco sobre os ids
__device__ void build_union2(SMF& su, const int* __restrict__ ids, const float* __restrict__ wts, int m, int t) {
    if (t < 8) su.bm[t] = 0;
    if (t < 64) su.mask[t] = 0;
    __syncthreads();
    int id = -1;
    if (t < 64 && (t >> 3) < m) { id = ids[t]; atomicOr(&su.bm[id >> 5], 1u << (id & 31)); }
    __syncthreads();
    if (t < 32) {
        const int c = t < 8 ? __popc(su.bm[t]) : 0;
        int inc = c;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (t >= o) inc += v; }
        if (t < 8) su.pre[t] = inc - c;
        if (t == 7) su.nu = inc;
    }
    __syncthreads();
    { const u32 word = su.bm[t >> 5]; if ((word >> (t & 31)) & 1u) { const int r = su.pre[t >> 5] + __popc(word & ((1u << (t & 31)) - 1u)); su.rk[t] = r; su.uni[r] = t; } }
    __syncthreads();
    if (id >= 0) { const int r = su.rk[id]; atomicOr(&su.mask[r], 1 << (t >> 3)); su.wt[r][t >> 3] = wts[t]; }
    __syncthreads();
}

template <int GF, int DF>
__device__ __forceinline__ void moe_fused(const unsigned char* __restrict__ gu, unsigned long long gst, const unsigned char* __restrict__ dn, unsigned long long dst,
        const unsigned char* __restrict__ shg, const unsigned char* __restrict__ shd, const int* __restrict__ ids, const float* __restrict__ wts,
        const float* __restrict__ x, int m, float* h, float* shh, float* y, float* ysh, u32* sy, int pf, int diag) {
    constexpr int NP = (GF || DF) ? 11 : 9;
    constexpr int TGU = GF ? TQ5K : TIQ4, TDN = DF ? TQ5K : TQ4K;
    __shared__ SMF sm;
    const int t = threadIdx.x, lane = t & 31, wib = t >> 5, nb = gridDim.x;
    build_union2(sm, ids, wts, m, t);
    const int sg = pf >> 8; pf &= 255;
    const int nu = sm.nu, nr0 = nu * 16, R = 2 * nr0 + 128;
    auto kindof = [&](int r) { return r < nr0 ? 0 : r < nr0 + 64 ? 1 : r < 2 * nr0 + 64 ? 2 : 3; };
    auto firstp = [&](int r, int& kind) -> const unsigned char* {
        kind = kindof(r);
        const int i = (kind == 0 ? r : kind == 1 ? r - nr0 : kind == 2 ? r - nr0 - 64 : r - 2 * nr0 - 64) * 8 + wib;
        if (kind == 0) return gu + (unsigned long long)sm.uni[i >> 7] * gst + (unsigned long long)(i & 127) * TGU;
        if (kind == 1) return shg + (unsigned long long)i * TQ80;
        if (kind == 2) return dn + (unsigned long long)sm.uni[i >> 7] * dst + (unsigned long long)(i & 127) * TDN;
        return shd + (unsigned long long)i * TQ80;
    };
    TileT<NP> cur, nxt;
    auto ld_first = [&](TileT<NP>& tl, int r) {
        int kind; const unsigned char* p = firstp(r, kind);
        if (kind == 0) ld_t<GF ? 11 : 8, GF ? 0 : 8>(tl, p, lane);
        else if (kind == 2) ld_t<DF ? 11 : 9, 0>(tl, p, lane);
        else ld_t<4, 4>(tl, p, lane);
    };
    if ((int)blockIdx.x < R) ld_first(cur, blockIdx.x);
    if (blockIdx.x == 0) {
        for (int i = t; i < m * 2048; i += 256) y[i] = 0.f;
        __syncthreads();
        if (t == 0) { __threadfence(); atomicAdd(&sy[64], 1u); }
    }
    quant_x<GF == 1, GF == 0>(x, m, sm.a.g.xq, sm.a.g.xs, t, sm.a.g.xm);
    __syncthreads();
    const int row = lane >> 3, kb8 = lane & 7;
    signed char* wxq = sm.a.d.xq; float* wxs = sm.a.d.xs; float* wxm = sm.a.d.xm;
    bool dnph = false; int qu = -1;
    for (int r = blockIdx.x; r < R; r += nb) {
        const int rn = r + nb; const bool hn = rn < R;
        const int kind = kindof(r);
        const int i = (kind == 0 ? r : kind == 1 ? r - nr0 : kind == 2 ? r - nr0 - 64 : r - 2 * nr0 - 64) * 8 + wib;
        if (pf && r + 2 * nb < R && lane < pf) { int kk; pf_l2(firstp(r + 2 * nb, kk) + lane * 128); }
        if (kind >= 2 && !dnph) { __syncthreads(); dnph = true; qu = -1; }
        if (kind == 0) {
            const int u = i >> 7, p = i & 127; const unsigned mask = (unsigned)sm.mask[u];
            const unsigned char* base = gu + (unsigned long long)sm.uni[u] * gst;
            ld_t<GF ? 11 : 8, GF ? 0 : 8>(nxt, base + (unsigned long long)(128 + p) * TGU, lane);
            float ag[8], au[8];
#pragma unroll
            for (int c = 0; c < 8; c++) { ag[c] = 0.f; au[c] = 0.f; }
            if (GF) dot_kq<1>(ag, cur, sm.a.g.xq, sm.a.g.xs, sm.a.g.xm, kb8, mask, 8 * XKB, 72, diag); else dot_iq4<true>(ag, cur, sm.a.g.xq, sm.a.g.xs, kb8, mask, diag);
            if (hn) ld_first(cur, rn);
            if (GF) dot_kq<1>(au, nxt, sm.a.g.xq, sm.a.g.xs, sm.a.g.xm, kb8, mask, 8 * XKB, 72, diag); else dot_iq4<true>(au, nxt, sm.a.g.xq, sm.a.g.xs, kb8, mask, diag);
#pragma unroll
            for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
                float g = ag[c], v = au[c];
                g += __shfl_xor_sync(0xffffffffu, g, 1); v += __shfl_xor_sync(0xffffffffu, v, 1);
                g += __shfl_xor_sync(0xffffffffu, g, 2); v += __shfl_xor_sync(0xffffffffu, v, 2);
                g += __shfl_xor_sync(0xffffffffu, g, 4); v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (kb8 == 0) h[(u * 8 + c) * 512 + p * 4 + row] = g / (1.f + __expf(-g)) * v;
            }
            if (sg == 0) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(&sy[u], 1u); }
            else if (sg == 1) { __syncthreads(); if (t == 0) { __threadfence(); atomicAdd(&sy[u], 8u); } }
        } else if (kind == 1) {
            ld_t<4, 4>(nxt, shg + (unsigned long long)(512 + i) * TQ80, lane);
            float ag[8], au[8];
#pragma unroll
            for (int c = 0; c < 8; c++) { ag[c] = 0.f; au[c] = 0.f; }
            dot_q80<GF == 0>(ag, as_q8(cur), sm.a.g.xq, sm.a.g.xs, 8 * XKB, 72, lane, m);
            if (hn) ld_first(cur, rn);
            dot_q80<GF == 0>(au, as_q8(nxt), sm.a.g.xq, sm.a.g.xs, 8 * XKB, 72, lane, m);
#pragma unroll
            for (int c = 0; c < 8; c++) if (c < m) {
                float a = ag[c], b = au[c];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
                if (lane == 0) shh[c * 512 + i] = a / (1.f + __expf(-a)) * b;
            }
            if (sg == 0) { __threadfence(); __syncwarp(); if (lane == 0) atomicAdd(&sy[65], 1u); }
            else if (sg == 1) { __syncthreads(); if (t == 0) { __threadfence(); atomicAdd(&sy[65], 8u); } }
        } else if (kind == 2) {
            if (hn) ld_first(nxt, rn);
            const int u = i >> 7, p = i & 127; const unsigned mask = (unsigned)sm.mask[u];
            if (sg != 2) { wait_ge(&sy[u], 128u); wait_ge(&sy[64], 1u); }
            if (u != qu) {   // as rodadas do bloco sao do mesmo expert: o warp c quantiza a coluna c, os 8 warps usam
                __syncthreads();
                if (diag != 4 && (mask & (1u << wib))) quant_h(h + (u * 8 + wib) * 512, sm.wt[u][wib], wxq + wib * XQW, wxs + wib * 18, wxm + wib * 18, lane);
                __syncthreads(); qu = u;
            }
            float acc[8];
#pragma unroll
            for (int c = 0; c < 8; c++) acc[c] = 0.f;
            const int kb = lane & 1, rw = lane >> 1;
            dot_kq<DF>(acc, cur, wxq, wxs, wxm, kb, mask, XQW, 18, diag);
#pragma unroll
            for (int c = 0; c < 8; c++) if (mask & (1u << c)) {
                const float v = acc[c] + __shfl_xor_sync(0xffffffffu, acc[c], 1);
                if (kb == 0) atomicAdd(&y[c * 2048 + p * 16 + rw], v);
            }
            if (hn) cur = nxt;
        } else {
            if (hn) ld_first(nxt, rn);
            if (sg != 2) wait_ge(&sy[65], 512u);
            if (qu != -2) {
                __syncthreads();
                if (wib < m) quant_h(shh + wib * 512, 1.f, wxq + wib * XQW, wxs + wib * 18, wxm + wib * 18, lane);
                __syncthreads(); qu = -2;
            }
            float acc[8];
#pragma unroll
            for (int c = 0; c < 8; c++) acc[c] = 0.f;
            dot_q80(acc, as_q8(cur), wxq, wxs, XQW, 18, lane & 7, m);
#pragma unroll
            for (int c = 0; c < 8; c++) if (c < m) {
                float a = acc[c];
                a += __shfl_xor_sync(0xffffffffu, a, 1); a += __shfl_xor_sync(0xffffffffu, a, 2); a += __shfl_xor_sync(0xffffffffu, a, 4);
                if ((lane & 7) == 0) ysh[c * 2048 + i * 4 + (lane >> 3)] = a;
            }
            if (hn) cur = nxt;
        }
    }
    __syncthreads();
    if (t == 0) { __threadfence(); sm.last = atomicAdd(&sy[66], 1u) == gridDim.x - 1; }
    __syncthreads();
    if (sm.last) { for (int j = t; j < 67; j += 256) sy[j] = 0; }
}

#define VO_MOE(NAME, GF, DF) extern "C" __global__ void __launch_bounds__(256, 2) NAME(const unsigned char* __restrict__ gu, unsigned long long gst, \
    const unsigned char* __restrict__ dn, unsigned long long dst, const unsigned char* __restrict__ shg, const unsigned char* __restrict__ shd, \
    const int* __restrict__ ids, const float* __restrict__ wts, const float* __restrict__ x, int m, float* h, float* shh, float* y, float* ysh, u32* sy, int pf, int diag) \
    { moe_fused<GF, DF>(gu, gst, dn, dst, shg, shd, ids, wts, x, m, h, shh, y, ysh, sy, pf, diag); }
VO_MOE(vo_moe_00, 0, 0)
VO_MOE(vo_moe_10, 1, 0)
VO_MOE(vo_moe_01, 0, 1)
VO_MOE(vo_moe_11, 1, 1)
