// V0e (docs/fase-v/v0e-roteador-cabeca-ple.md): as tres pecas de poucas colunas do caminho de verificacao fora do S6, cada uma
// lendo cada byte do peso UMA vez para as NC colunas (NC = 1, 2, 4, 8; m = 3 usa NC 4, m = 5..7 usa NC 8):
//  1. roteador: GEMV F32 das 256 linhas + o gate escalar do shared expert (a 257a linha), top-8 e pesos normalizados por
//     coluna, em UM lancamento (o ultimo bloco a terminar faz o top-8);
//  2. cabeca triada: a triagem do head4.cuh (planos de 4 bits do Q6_K, cota rigorosa) feita com x int8 e dp4a para as NC colunas
//     de uma vez, e a reavaliacao EXATA (a mesma unit_dot<14> do T = 1, x f32) so das linhas que a cota nao descarta;
//     greedy (k' = 1). Tres lancamentos: v0e_hscr (triagem), v0e_cand (lista), v0e_exact (Q6_K exato + argmax);
//  3. PLE: ple_key + ple_value (BF16) como um GEMV de NC colunas num lancamento so.
// KING_FMA: os FMA da conta exata sao os escritos a mao, iguais aos do s6.cu (a reavaliacao sai nos mesmos bits do T = 1).
#define KING_FMA
#include "gemv_fast.cuh"

typedef unsigned long long u64;
#define N_EMBD 2048
#define FULL 0xffffffffu

// ================================================================================================= roteador
// Linhas 0..255 = ffn_gate_inp (F32 [256][2048], o layout do GGUF e do prefill); a linha 256 = ffn_gate_inp_shexp [2048].
// lg [NC][260] f32: scratch dos logits; done: contador (zerado na carga, o ultimo bloco o devolve a 0 no fim).
// Saida: ids [NC][8] int, wts [NC][8] f32 (softmax dos 8 logits, a conta do s6: exp(l - l0) / soma, empate -> menor indice),
// sgate [NC] f32 (o produto escalar cru do shared gate; a sigmoide fica com o consumidor, como no T = 1).
__device__ __forceinline__ void v0e_topk8(const float* yp, int* ids, float* vals, int lane) {
    u32 k[8];
    const float4 r0 = __ldcg((const float4*)(yp + lane * 8)), r1 = __ldcg((const float4*)(yp + lane * 8 + 4));
    const float v[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) { const u32 u = __float_as_uint(v[i]); k[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#pragma unroll
    for (int rr = 0; rr < 8; rr++) {
        u32 bk = k[0]; int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; i++) { const bool g = k[i] > bk; bk = g ? k[i] : bk; bi = g ? i : bi; }
        const u32 mk = __reduce_max_sync(FULL, bk);
        const u32 cand = bk == mk ? (u32)(lane * 8 + bi) : 0xffffffffu;
        const u32 mi = __reduce_min_sync(FULL, cand);
        if (lane == 0) { ids[rr] = (int)(mi & 255); vals[rr] = __uint_as_float((mk & 0x80000000u) ? (mk & 0x7fffffffu) : ~mk); }
#pragma unroll
        for (int i = 0; i < 8; i++) k[i] = (cand == mi && i == bi) ? 0u : k[i];
    }
}

// RPW linhas por warp, 4 warps por bloco: ceil(257 / (4 RPW)) blocos. O warp le a linha com float4 por lane (a lane l: floats
// (32 i + l) * 4 .. +3), o x vem do L1 / L2 (um float4 por coluna), soma por lane e arvore de shuffles.
template <int NC, int RPW>
__device__ __forceinline__ void v0e_route_body(const float* __restrict__ W, const float* __restrict__ wg, const float* __restrict__ x, int sx,
                                               float* lg, int* ids, float* wts, float* sgate, u32* done) {
    __shared__ int s_last;
    __shared__ int s_id[8][8];
    __shared__ float s_v[8][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 4 + wid) * RPW;
    float acc[RPW][NC];
#pragma unroll
    for (int q = 0; q < RPW; q++)
#pragma unroll
        for (int j = 0; j < NC; j++) acc[q][j] = 0.f;
    const float* wr[RPW];
#pragma unroll
    for (int q = 0; q < RPW; q++) { const int r = r0 + q; wr[q] = r < 256 ? W + (size_t)r * N_EMBD : (r == 256 ? wg : nullptr); }
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const int e = (i * 32 + lane) * 4;
        float4 xv[NC];
#pragma unroll
        for (int j = 0; j < NC; j++) xv[j] = __ldg((const float4*)(x + (size_t)j * sx + e));
#pragma unroll
        for (int q = 0; q < RPW; q++) {
            if (!wr[q]) continue;
            const float4 w = __ldg((const float4*)(wr[q] + e));
#pragma unroll
            for (int j = 0; j < NC; j++) acc[q][j] = __fmaf_rn(w.w, xv[j].w, __fmaf_rn(w.z, xv[j].z, __fmaf_rn(w.y, xv[j].y, __fmaf_rn(w.x, xv[j].x, acc[q][j]))));
        }
    }
#pragma unroll
    for (int q = 0; q < RPW; q++)
#pragma unroll
        for (int j = 0; j < NC; j++)
            for (int o = 16; o; o >>= 1) acc[q][j] += __shfl_xor_sync(FULL, acc[q][j], o);
    if (lane < NC) {
#pragma unroll
        for (int q = 0; q < RPW; q++) {
            const int r = r0 + q;
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < NC; j++) if (lane == j) v = acc[q][j];
            if (r < 256) __stcg(lg + lane * 260 + r, v); else if (r == 256) __stcg(sgate + lane, v);
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int c = wid; c < NC; c += 4) {
        v0e_topk8(lg + c * 260, s_id[c], s_v[c], lane);
        __syncwarp();
        if (lane < 8) {
            const float e = __expf(s_v[c][lane] - s_v[c][0]);
            float z = e;
            for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o);
            ids[c * 8 + lane] = s_id[c][lane];
            wts[c * 8 + lane] = e / z;
        }
        __syncwarp();
    }
    if (threadIdx.x == 0) *done = 0;
}
// Variante com o x na smem (NC x 2048 f32, carregado uma vez por bloco) e NW warps por bloco, uma linha por warp: o x deixa de passar
// pelo L1 a cada linha, e o top-8 das colunas se reparte entre os NW warps.
template <int NC, int NW>
__device__ __forceinline__ void v0e_routes_body(const float* __restrict__ W, const float* __restrict__ wg, const float* __restrict__ x, int sx,
                                                float* lg, int* ids, float* wts, float* sgate, u32* done) {
    extern __shared__ __align__(16) float4 rx[];   // [NC][512]
    __shared__ int s_last;
    __shared__ int s_id[8][8];
    __shared__ float s_v[8][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < NC * 512; i += NW * 32) rx[i] = __ldg((const float4*)(x + (size_t)(i >> 9) * sx) + (i & 511));
    __syncthreads();
    const int r = blockIdx.x * NW + wid;
    const float* wr = r < 256 ? W + (size_t)r * N_EMBD : (r == 256 ? wg : nullptr);
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) acc[j] = 0.f;
    if (wr) {
        float4 w[16];
#pragma unroll
        for (int i = 0; i < 16; i++) w[i] = __ldg((const float4*)wr + i * 32 + lane);
#pragma unroll
        for (int i = 0; i < 16; i++)
#pragma unroll
            for (int j = 0; j < NC; j++) {
                const float4 xv = rx[j * 512 + i * 32 + lane];
                acc[j] = __fmaf_rn(w[i].w, xv.w, __fmaf_rn(w[i].z, xv.z, __fmaf_rn(w[i].y, xv.y, __fmaf_rn(w[i].x, xv.x, acc[j]))));
            }
    }
#pragma unroll
    for (int j = 0; j < NC; j++)
        for (int o = 16; o; o >>= 1) acc[j] += __shfl_xor_sync(FULL, acc[j], o);
    if (lane < NC) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < NC; j++) if (lane == j) v = acc[j];
        if (r < 256) __stcg(lg + lane * 260 + r, v); else if (r == 256) __stcg(sgate + lane, v);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int c = wid; c < NC; c += NW) {
        v0e_topk8(lg + c * 260, s_id[c], s_v[c], lane);
        __syncwarp();
        if (lane < 8) {
            const float e = __expf(s_v[c][lane] - s_v[c][0]);
            float z = e;
            for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o);
            ids[c * 8 + lane] = s_id[c][lane];
            wts[c * 8 + lane] = e / z;
        }
        __syncwarp();
    }
    if (threadIdx.x == 0) *done = 0;
}
#define ROUTES(NC, NW) extern "C" __global__ void __launch_bounds__(NW * 32) v0e_routes_n##NC##_w##NW(const float* W, const float* wg, const float* x, int sx, float* lg, int* ids, float* wts, float* sgate, u32* done) \
    { v0e_routes_body<NC, NW>(W, wg, x, sx, lg, ids, wts, sgate, done); }
ROUTES(1, 4) ROUTES(2, 4) ROUTES(4, 4) ROUTES(8, 4) ROUTES(1, 8) ROUTES(2, 8) ROUTES(4, 8) ROUTES(8, 8) ROUTES(1, 16) ROUTES(2, 16) ROUTES(4, 16) ROUTES(8, 16)
#define ROUTE(NC, RPW) extern "C" __global__ void __launch_bounds__(128) v0e_route_n##NC##_r##RPW(const float* W, const float* wg, const float* x, int sx, float* lg, int* ids, float* wts, float* sgate, u32* done) \
    { v0e_route_body<NC, RPW>(W, wg, x, sx, lg, ids, wts, sgate, done); }
ROUTE(1, 1) ROUTE(2, 1) ROUTE(4, 1) ROUTE(8, 1) ROUTE(1, 2) ROUTE(2, 2) ROUTE(4, 2) ROUTE(8, 2) ROUTE(1, 4) ROUTE(2, 4) ROUTE(4, 4) ROUTE(8, 4)

// ================================================================================================= cabeca
enum { TS4 = 9 * 512 + 64, TB1 = 2 * 512, T14 = 6720, VH_CAP = 262144 };
#define HS_SL (1.f + 1.f / 512.f)
#define HS_EPS 1e-4f

__device__ __forceinline__ u32 hs_key(float v) { const u32 u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float hs_unkey(u32 k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
__device__ __forceinline__ u32 hs_spread(u32 b) { return (b * 0x00204081u) & 0x01010101u; }

// Planos da triagem (cola do hs_build de head4.cuh: mesmos bytes; so o microbench os monta, o S6 ja os tem no LP).
extern "C" __global__ void v0e_hs_build(const u8* q6, u8* m4, u8* m1, int nt) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= nt * 32) return;
    const int t = gi >> 5, l = gi & 31;
    const u8* tp = q6 + (size_t)t * T14;
    u32 c[52];
    for (int i = 0; i < 13; i++) { const uint4 v = ((const uint4*)(tp + i * 512))[l]; c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
    const unsigned short dd = ((const unsigned short*)(tp + 13 * 512))[l];
    const u32* ql = c; const u32* qh = c + 32;
    u32 o[32], bt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = 0; n < 2; n++)
        for (int cc = 0; cc < 2; cc++)
            for (int w = 0; w < 4; w++) {
                const u32 A = ql[(4 * n + cc) * 4 + w], Bq = ql[(4 * n + 2 + cc) * 4 + w], h = qh[(2 * n + cc) * 4 + w];
                u32 q[4];
                q[0] = (A & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
                q[1] = (Bq & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
                q[2] = ((A >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
                q[3] = ((Bq >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
                const int g = (n * 2 + cc) * 4 + w;
                u32 k[4];
                for (int kq = 0; kq < 4; kq++) {
                    k[kq] = (q[kq] >> 2) & 0x0F0F0F0Fu;
                    const u32 v = (q[kq] >> 1) & 0x01010101u;
                    bt[g >> 1] |= ((v | (v >> 7) | (v >> 14) | (v >> 21)) & 15u) << ((g & 1) * 16 + 4 * kq);
                }
                o[2 * g] = k[0] | (k[2] << 4); o[2 * g + 1] = k[1] | (k[3] << 4);
            }
    u8* sp = m4 + (size_t)t * TS4;
    for (int i = 0; i < 8; i++) ((uint4*)(sp + i * 512))[l] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    ((uint4*)(sp + 8 * 512))[l] = make_uint4(c[48], c[49], c[50], c[51]);
    ((unsigned short*)(sp + 9 * 512))[l] = dd;
    for (int i = 0; i < 2; i++) ((uint4*)(m1 + (size_t)t * TB1 + i * 512))[l] = make_uint4(bt[4 * i], bt[4 * i + 1], bt[4 * i + 2], bt[4 * i + 3]);
}

// ---- A: triagem. Uma lane = uma unidade (linha r = lane >> 3 do tile, unidade u = lane & 7), um warp = um tile de 4 linhas.
// x das NC colunas quantizado em int8 por grupo de 16 elementos (o grupo da escala sc do Q6_K) na smem:
//   xq (termo grosso), xq2 (residuo, em 1/254 de xd), cf [NC][8 unidades][16 grupos de 16 B, na posicao g ^ u]; cf = float4 {xd / 2, bx, -61 Ix, -61 Ix2}.
// Para um grupo g (16 elementos, k = os nibbles do plano de 4 bits, nivel 4 k + 1,5 - 32): sum nivel * x ~ d sc xd (4 Ik - 30,5 Ix)
// com Ik = sum k xq e Ix = sum xq (exatos em int); S = soma sobre os grupos de d sc (xd / 2) (8 Ik - 61 Ix).
// Cota rigorosa do desvio |logit - S| <= sum_g |d sc| (1,5 |x|_1 + 245 xd): 1,5 = erro do plano de 4 bits (head4.cuh) e
// 245 xd >= 16 * 30,5 * xd / 2 = o erro de quantizar x (|x - xq xd| <= xd / 2, |nivel| <= 30,5). Folga de f32: HS_SL / HS_EPS.
// SB [NC][nrows] float2 (S, B); G [NC][gridDim.x] = o maior S - B do bloco; zera os contadores da lista e do argmax.
template <int NC, bool T2>
__device__ __forceinline__ void v0e_xprep(const float* __restrict__ x, int sx, u8* xq, u8* cf, u8* xq2, int tid) {
    for (int i = tid; i < NC * 128; i += 256) {
        const int j = i >> 7, gg = i & 127;
        const float4* src = (const float4*)(x + (size_t)j * sx + gg * 16);
        const float4 a[4] = {__ldg(src), __ldg(src + 1), __ldg(src + 2), __ldg(src + 3)};
        const float* f = (const float*)a;
        float am = 0.f, xl = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) { am = fmaxf(am, fabsf(f[e])); xl += fabsf(f[e]); }
        const float xd = am * (1.f / 127.f), inv = am > 0.f ? 127.f / am : 0.f, inv2 = inv * 254.f;
        int ix = 0, ix2 = 0; u32 w[4], w2[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int q[4], q2[4];
#pragma unroll
            for (int b = 0; b < 4; b++) {
                q[b] = __float2int_rn(f[4 * e + b] * inv); ix += q[b];
                q2[b] = max(-127, min(127, __float2int_rn((f[4 * e + b] - (float)q[b] * xd) * inv2))); ix2 += q2[b];
            }
            w[e] = (u32)(q[0] & 255) | ((u32)(q[1] & 255) << 8) | ((u32)(q[2] & 255) << 16) | ((u32)(q[3] & 255) << 24);
            w2[e] = (u32)(q2[0] & 255) | ((u32)(q2[1] & 255) << 8) | ((u32)(q2[2] & 255) << 16) | ((u32)(q2[3] & 255) << 24);
        }
        const int uu = gg >> 4, o = (j * 8 + uu) * 256 + ((gg & 15) ^ uu) * 16;
        *(uint4*)(xq + o) = make_uint4(w[0], w[1], w[2], w[3]);
        *(uint4*)(xq2 + o) = make_uint4(w2[0], w2[1], w2[2], w2[3]);
        *(float4*)(cf + o) = make_float4(0.5f * xd, 1.5f * xl + (T2 ? 1.f : 245.f) * xd, __int_as_float(-61 * ix), __int_as_float(-61 * ix2));
    }
}
template <int NC, bool T2>
__device__ __forceinline__ void v0e_hscr_body(const u8* __restrict__ m4, int nt, const float* __restrict__ x, int sx, float2* SB, int nrows, float* G,
                                              u32* cnt, u64* packed, u32* done) {
    extern __shared__ __align__(16) u8 smem[];
    u8* xq = smem; u8* cf = smem + NC * 8 * 256; u8* xq2 = smem + NC * 8 * 512;   // 256 B por (coluna, unidade), grupo g16 na posicao g16 ^ u (sem conflito de banco)
    __shared__ float s_wm[8][8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, u = lane & 7, r = lane >> 3;
    if (blockIdx.x == 0 && tid < 8) { cnt[tid] = 0; packed[tid] = 0; if (tid == 0) *done = 0; }
    v0e_xprep<NC, T2>(x, sx, xq, cf, xq2, tid);
    __syncthreads();
    float wm = __int_as_float(0xff800000);
    const int nw = gridDim.x * 8;
    for (int t = blockIdx.x * 8 + wid; t < nt; t += nw) {
        const u8* tp = m4 + (size_t)t * TS4;
        u32 h[32], sc[4];
#pragma unroll
        for (int i = 0; i < 8; i++) { const uint4 v = __ldcs((const uint4*)(tp + i * 512) + lane); h[4 * i] = v.x; h[4 * i + 1] = v.y; h[4 * i + 2] = v.z; h[4 * i + 3] = v.w; }
        { const uint4 v = __ldcs((const uint4*)(tp + 8 * 512) + lane); sc[0] = v.x; sc[1] = v.y; sc[2] = v.z; sc[3] = v.w; }
        const float d = hlo(__ldcs((const unsigned short*)(tp + 9 * 512) + lane));
        float S[NC], B[NC];
#pragma unroll
        for (int j = 0; j < NC; j++) { S[j] = 0.f; B[j] = 0.f; }
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
            for (int cc = 0; cc < 2; cc++) {
                u32 P[4], Q[4];
#pragma unroll
                for (int w = 0; w < 4; w++) { P[w] = h[16 * n + 8 * cc + 2 * w]; Q[w] = h[16 * n + 8 * cc + 2 * w + 1]; }
#pragma unroll
                for (int kq = 0; kq < 4; kq++) {
                    const int g16 = 8 * n + 2 * kq + cc;
                    const float dsc = d * (float)sbyte(sc, g16), adsc = fabsf(dsc);
                    u32 k[4];
#pragma unroll
                    for (int w = 0; w < 4; w++) k[w] = (((kq & 1) ? Q[w] : P[w]) >> ((kq & 2) ? 4 : 0)) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int j = 0; j < NC; j++) {
                        const int o = (j * 8 + u) * 256 + (g16 ^ u) * 16;
                        const uint4 xv = *(const uint4*)(xq + o);
                        uint4 xv2 = make_uint4(0, 0, 0, 0);
                        if constexpr (T2) xv2 = *(const uint4*)(xq2 + o);
                        const float4 c = *(const float4*)(cf + o);
                        int ik = dp4a_us(k[0], (int)xv.x, 0);
                        ik = dp4a_us(k[1], (int)xv.y, ik); ik = dp4a_us(k[2], (int)xv.z, ik); ik = dp4a_us(k[3], (int)xv.w, ik);
                        const int v2 = ik * 8 + __float_as_int(c.z);
                        float v3 = (float)v2;
                        if constexpr (T2) {
                            int ik2 = dp4a_us(k[0], (int)xv2.x, 0);
                            ik2 = dp4a_us(k[1], (int)xv2.y, ik2); ik2 = dp4a_us(k[2], (int)xv2.z, ik2); ik2 = dp4a_us(k[3], (int)xv2.w, ik2);
                            v3 = __fmaf_rn((float)(ik2 * 8 + __float_as_int(c.w)), 1.f / 254.f, v3);
                        }
                        S[j] = __fmaf_rn(v3, dsc * c.x, S[j]);
                        B[j] = __fmaf_rn(adsc, c.y, B[j]);
                    }
                }
            }
        float s, b;
        if constexpr (NC == 8) {   // reduce-scatter nas 8 lanes da linha: a lane u termina com a coluna u (14 shuffles)
            float s4[4], b4[4], s2[2], b2[2];
            const bool h2 = u & 4, h1 = u & 2, h0 = u & 1;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                s4[i] = (h2 ? S[i + 4] : S[i]) + __shfl_xor_sync(FULL, h2 ? S[i] : S[i + 4], 4);
                b4[i] = (h2 ? B[i + 4] : B[i]) + __shfl_xor_sync(FULL, h2 ? B[i] : B[i + 4], 4);
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                s2[i] = (h1 ? s4[i + 2] : s4[i]) + __shfl_xor_sync(FULL, h1 ? s4[i] : s4[i + 2], 2);
                b2[i] = (h1 ? b4[i + 2] : b4[i]) + __shfl_xor_sync(FULL, h1 ? b4[i] : b4[i + 2], 2);
            }
            s = (h0 ? s2[1] : s2[0]) + __shfl_xor_sync(FULL, h0 ? s2[0] : s2[1], 1);
            b = (h0 ? b2[1] : b2[0]) + __shfl_xor_sync(FULL, h0 ? b2[0] : b2[1], 1);
        } else {
            s = 0.f; b = 0.f;
#pragma unroll
            for (int j = 0; j < NC; j++) {
                float sj = S[j], bj = B[j];
                for (int o = 4; o; o >>= 1) { sj += __shfl_xor_sync(FULL, sj, o); bj += __shfl_xor_sync(FULL, bj, o); }
                if (u == j) { s = sj; b = bj; }
            }
        }
        if (u < NC) {
            b = b * HS_SL + HS_EPS;
            SB[(size_t)u * nrows + t * 4 + r] = make_float2(s, b);
            wm = fmaxf(wm, s - b);
        }
    }
    for (int o = 8; o < 32; o <<= 1) wm = fmaxf(wm, __shfl_xor_sync(FULL, wm, o));
    if (lane < 8) s_wm[wid][lane] = wm;
    __syncthreads();
    if (tid < NC) {
        float m = s_wm[0][tid];
#pragma unroll
        for (int w = 1; w < 8; w++) m = fmaxf(m, s_wm[w][tid]);
        G[tid * gridDim.x + blockIdx.x] = m;
    }
}
#define HSCR(NC) extern "C" __global__ void __launch_bounds__(256, 2) v0e_hscr_n##NC(const u8* m4, int nt, const float* x, int sx, float2* SB, int nrows, float* G, u32* cnt, u64* packed, u32* done) \
    { v0e_hscr_body<NC, true>(m4, nt, x, sx, SB, nrows, G, cnt, packed, done); } \
    extern "C" __global__ void __launch_bounds__(256, 2) v0e_hscr1_n##NC(const u8* m4, int nt, const float* x, int sx, float2* SB, int nrows, float* G, u32* cnt, u64* packed, u32* done) \
    { v0e_hscr_body<NC, false>(m4, nt, x, sx, SB, nrows, G, cnt, packed, done); }
HSCR(1) HSCR(2) HSCR(4) HSCR(8)

// ---- B: lista. L[col] = max sobre os blocos de (S - B); entram as linhas com S + B >= L (o argmax exato esta entre elas:
// logit(argmax) >= logit(linha do maior S - B) >= L e hi(argmax) >= logit(argmax)).
template <int NC>
__device__ __forceinline__ void v0e_cand_body(const float2* __restrict__ SB, int nrows, const float* __restrict__ G, int nb1, u32* cnt, int* cand, u32* l2, u32* cnt2) {
    __shared__ float s_L[8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (blockIdx.x == 0 && tid < 8) { l2[tid] = 0; cnt2[tid] = 0; }
    if (wid < NC) {
        float m = __int_as_float(0xff800000);
        for (int i = lane; i < nb1; i += 32) m = fmaxf(m, __ldcg(G + wid * nb1 + i));
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
        if (lane == 0) s_L[wid] = m;
    }
    __syncthreads();
    float L[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) L[j] = s_L[j];
    for (int row = blockIdx.x * 256 + tid; row < nrows; row += gridDim.x * 256) {
        float2 sb[NC];
#pragma unroll
        for (int j = 0; j < NC; j++) sb[j] = __ldcg(SB + (size_t)j * nrows + row);
#pragma unroll
        for (int j = 0; j < NC; j++)
            if (sb[j].x + sb[j].y >= L[j]) { const u32 slot = atomicAdd(cnt + j, 1u); if (slot < VH_CAP) cand[j * VH_CAP + slot] = row; }
    }
}
#define HCAND(NC) extern "C" __global__ void __launch_bounds__(256) v0e_cand_n##NC(const float2* SB, int nrows, const float* G, int nb1, u32* cnt, int* cand, u32* l2, u32* cnt2) \
    { v0e_cand_body<NC>(SB, nrows, G, nb1, cnt, cand, l2, cnt2); }
HCAND(1) HCAND(2) HCAND(4) HCAND(8)

// ---- B2: refino de 5 bits das linhas da lista (o passo B do S6). O 5o bit b de cada peso (plano m1) refina o nivel: 4 k + 1,5 - 32 +
// (2 b - 1) (erro <= 0,5 em vez de 1,5), entao S5 = S + sum_g d sc xd (2 Ib - Ix [+ (2 Ib2 - Ix2) / 254]) com Ib = sum b xq (dp4a dos bits
// espalhados em bytes) e a cota cai para B5 = sum_g |d sc| (0,5 |x|_1 + K xd) (K = 1 com dois termos, 245 com um). Le so m1 (32 B por unidade)
// e a escala / d do plano m4: ~280 B por linha, contra 1680 B do Q6_K. L2 [col] = max (S5 - B5) (chave ordenada, atomicMax) sobre a lista.
template <int NC, bool T2>
__device__ __forceinline__ void v0e_ref_body(const u8* __restrict__ m4, const u8* __restrict__ m1, const float* __restrict__ x, int sx, const float2* __restrict__ SB,
                                             int nrows, const u32* cnt, const int* cand, float2* SB5, u32* l2) {
    extern __shared__ __align__(16) u8 smem[];
    u8* xq = smem; u8* cf = smem + NC * 8 * 256; u8* xq2 = smem + NC * 8 * 512;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, u = lane & 7, r = lane >> 3;
    v0e_xprep<NC, T2>(x, sx, xq, cf, xq2, tid);
    int nj[NC], N = 0;
#pragma unroll
    for (int j = 0; j < NC; j++) { nj[j] = (int)min(__ldcg(cnt + j), (u32)VH_CAP); N += nj[j]; }
    __syncthreads();
    const int nwp = gridDim.x * 8;
    for (int base = (blockIdx.x * 8 + wid) * 4; base < N; base += nwp * 4) {
        const int idx = base + r;
        const bool ok = idx < N;
        int col = 0, rem = idx;
#pragma unroll
        for (int j = 0; j < NC - 1; j++) if (col == j && rem >= nj[j]) { rem -= nj[j]; col++; }
        const int row = ok ? __ldcg(cand + col * VH_CAP + rem) : 0;
        const int t = row >> 2, l = (row & 3) * 8 + u;
        const uint4 b0 = __ldcs((const uint4*)(m1 + (size_t)t * TB1) + l), b1 = __ldcs((const uint4*)(m1 + (size_t)t * TB1 + 512) + l);
        const u32 bt[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const uint4 scv = __ldcs((const uint4*)(m4 + (size_t)t * TS4 + 8 * 512) + l);
        const u32 sc[4] = {scv.x, scv.y, scv.z, scv.w};
        const float d = hlo(__ldcs((const unsigned short*)(m4 + (size_t)t * TS4 + 9 * 512) + l));
        float corr = 0.f, bnd = 0.f;
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
            for (int cc = 0; cc < 2; cc++)
#pragma unroll
                for (int kq = 0; kq < 4; kq++) {
                    const int g16 = 8 * n + 2 * kq + cc;
                    const float dsc = d * (float)sbyte(sc, g16);
                    const int o = (col * 8 + u) * 256 + (g16 ^ u) * 16;
                    const uint4 xv = *(const uint4*)(xq + o);
                    const float4 c = *(const float4*)(cf + o);
                    const u32 xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    u32 sp[4];
#pragma unroll
                    for (int w = 0; w < 4; w++) sp[w] = hs_spread((bt[(n * 2 + cc) * 2 + (w >> 1)] >> ((w & 1) * 16 + 4 * kq)) & 15u);
                    int ib = 0;
#pragma unroll
                    for (int w = 0; w < 4; w++) ib = dp4a_us(sp[w], (int)xw[w], ib);
                    float dl = (float)(2 * ib - (-__float_as_int(c.z)) / 61);   // 2 Ib - Ix (c.z = -61 Ix)
                    if constexpr (T2) {
                        const uint4 xv2 = *(const uint4*)(xq2 + o);
                        const u32 xw2[4] = {xv2.x, xv2.y, xv2.z, xv2.w};
                        int ib2 = 0;
#pragma unroll
                        for (int w = 0; w < 4; w++) ib2 = dp4a_us(sp[w], (int)xw2[w], ib2);
                        dl = __fmaf_rn((float)(2 * ib2 - (-__float_as_int(c.w)) / 61), 1.f / 254.f, dl);
                    }
                    corr = __fmaf_rn(dl, dsc * (2.f * c.x), corr);
                    bnd = __fmaf_rn(fabsf(dsc), c.y * (1.f / 3.f) + c.x * ((T2 ? 4.f : 4.f * 245.f) / 3.f), bnd);
                }
        for (int o = 4; o; o >>= 1) { corr += __shfl_xor_sync(FULL, corr, o); bnd += __shfl_xor_sync(FULL, bnd, o); }
        if (ok && u == 0) {
            const float2 sb = __ldcg(SB + (size_t)col * nrows + row);
            const float s5 = sb.x + corr, b5 = bnd * HS_SL + HS_EPS;
            SB5[col * VH_CAP + rem] = make_float2(s5, b5);
            atomicMax(l2 + col, hs_key(s5 - b5));
        }
    }
}
#define HREF(NC) extern "C" __global__ void __launch_bounds__(256) v0e_ref_n##NC(const u8* m4, const u8* m1, const float* x, int sx, const float2* SB, int nrows, const u32* cnt, const int* cand, float2* SB5, u32* l2) \
    { v0e_ref_body<NC, true>(m4, m1, x, sx, SB, nrows, cnt, cand, SB5, l2); } \
    extern "C" __global__ void __launch_bounds__(256) v0e_ref1_n##NC(const u8* m4, const u8* m1, const float* x, int sx, const float2* SB, int nrows, const u32* cnt, const int* cand, float2* SB5, u32* l2) \
    { v0e_ref_body<NC, false>(m4, m1, x, sx, SB, nrows, cnt, cand, SB5, l2); }
HREF(1) HREF(2) HREF(4) HREF(8)

// ---- B3: a lista final = as da lista de 4 bits com S5 + B5 >= L2 (o argmax esta entre elas, como no passo B).
template <int NC>
__device__ __forceinline__ void v0e_cand2_body(const u32* cnt, const int* cand, const float2* SB5, const u32* l2, u32* cnt2, int* cand2) {
    int nj[NC], N = 0;
#pragma unroll
    for (int j = 0; j < NC; j++) { nj[j] = (int)min(__ldcg(cnt + j), (u32)VH_CAP); N += nj[j]; }
    float L[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) L[j] = hs_unkey(__ldcg(l2 + j));
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < N; idx += gridDim.x * 256) {
        int col = 0, rem = idx;
#pragma unroll
        for (int j = 0; j < NC - 1; j++) if (col == j && rem >= nj[j]) { rem -= nj[j]; col++; }
        float Lc = L[0];
#pragma unroll
        for (int j = 1; j < NC; j++) if (col == j) Lc = L[j];
        const float2 sb = __ldcg(SB5 + col * VH_CAP + rem);
        if (sb.x + sb.y >= Lc) { const u32 slot = atomicAdd(cnt2 + col, 1u); cand2[col * VH_CAP + slot] = __ldcg(cand + col * VH_CAP + rem); }
    }
}
#define HC2(NC) extern "C" __global__ void __launch_bounds__(256) v0e_cand2_n##NC(const u32* cnt, const int* cand, const float2* SB5, const u32* l2, u32* cnt2, int* cand2) \
    { v0e_cand2_body<NC>(cnt, cand, SB5, l2, cnt2, cand2); }
HC2(1) HC2(2) HC2(4) HC2(8)

// ---- C: Q6_K exato das linhas da lista (a q6_row do head4.cuh: 8 lanes por linha, mesma unit_dot<14> e mesma dobra 4, 2, 1)
// e o argmax por coluna (atomicMax de (chave do logit, ~linha): empate -> menor indice). O ultimo bloco devolve id, logit e a
// contagem da lista por coluna (contagem > VH_CAP: a lista estourou, o chamador usa a cabeca cheia). clog [NC][VH_CAP]: o
// logit exato de cada candidata (o resto do vocabulario nao tem valor: e -inf para quem quiser o vetor inteiro).
__device__ __forceinline__ float v0e_q6_row(const u8* mw, int row, int lane, const float* x64) {
    const int u = lane & 7, l = (row & 3) * 8 + u;
    const u8* tp = mw + (size_t)(row >> 2) * T14;
    u32 c[52];
#pragma unroll
    for (int i = 0; i < 13; i++) { const uint4 v = __ldcs((const uint4*)(tp + i * 512) + l); c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
    const u32 t0 = __ldcs((const unsigned short*)(tp + 13 * 512) + l);
    float acc = 0.f;
    acc += unit_dot<14>(c, t0, 0, x64 + u * 260, x64);
    for (int o = 4; o; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
    return acc;
}
template <int NC>
__device__ __forceinline__ void v0e_exact_body(const u8* __restrict__ mw, const float* __restrict__ x, int sx, const u32* cnt, const int* cand, float* clog, u64* packed,
                                               u32* done, int* outid, float* outv, int* outn, const u32* cnt1) {
    extern __shared__ __align__(16) float xs[];   // [NC][8 x 260]
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, u = lane & 7, r = lane >> 3;
    for (int i = tid; i < NC * N_EMBD; i += 256) { const int j = i >> 11, e = i & 2047; xs[j * 2080 + (e >> 8) * 260 + (e & 255)] = __ldg(x + (size_t)j * sx + e); }
    int nj[NC], N = 0;
#pragma unroll
    for (int j = 0; j < NC; j++) { nj[j] = (int)min(__ldcg(cnt + j), (u32)VH_CAP); N += nj[j]; }
    __syncthreads();
    const int nwp = gridDim.x * 8;
    for (int base = (blockIdx.x * 8 + wid) * 4; base < N; base += nwp * 4) {
        const int idx = base + r;
        const bool ok = idx < N;
        int col = 0, rem = idx;
#pragma unroll
        for (int j = 0; j < NC - 1; j++) if (col == j && rem >= nj[j]) { rem -= nj[j]; col++; }
        const int row = ok ? __ldcg(cand + col * VH_CAP + rem) : 0;
        const float v = v0e_q6_row(mw, row, lane, xs + col * 2080);
        if (ok && u == 0) {
            clog[col * VH_CAP + rem] = v;
            atomicMax(packed + col, ((u64)hs_key(v) << 32) | (u64)(0xFFFFFFFFu - (u32)row));
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < NC) {
        const u64 p = __ldcg(packed + tid);
        outid[tid] = p ? (int)(0xFFFFFFFFu - (u32)p) : -1;
        outv[tid] = p ? hs_unkey((u32)(p >> 32)) : __int_as_float(0xff800000);
        outn[tid] = (int)__ldcg(cnt + tid); outn[8 + tid] = (int)__ldcg(cnt1 + tid);
    }
    if (tid == 0) *done = 0;
}
#define HEX(NC) extern "C" __global__ void __launch_bounds__(256) v0e_exact_n##NC(const u8* mw, const float* x, int sx, const u32* cnt, const int* cand, float* clog, u64* packed, u32* done, int* outid, float* outv, int* outn, const u32* cnt1) \
    { v0e_exact_body<NC>(mw, x, sx, cnt, cand, clog, packed, done, outid, outv, outn, cnt1); }
HEX(1) HEX(2) HEX(4) HEX(8)

// ================================================================================================= PLE
// key = ple_key [8192][2048] BF16 e value = ple_value [2048][2048] BF16 aplicados as NC colunas de emb (f32 [NC][sx]): um warp
// le DUAS linhas por vez (8 uint4 por linha e lane: 512 B contiguos por instrucao) e usa o mesmo x da smem nas duas.
// x na smem no layout [col][chunk c][metade][lane] de float4 (a lane l do chunk c le os floats c 256 + 8 l .. +7 em duas
// leituras de 16 B contiguas entre as lanes).
__device__ __forceinline__ void bf8(const uint4 w, float* f) {
    f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xffff0000u); f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xffff0000u);
    f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xffff0000u); f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xffff0000u);
}
template <int NC>
__device__ __forceinline__ void v0e_ple_body(const uint4* __restrict__ Wk, const uint4* __restrict__ Wv, const float* __restrict__ x, int sx, float* key, float* value) {
    extern __shared__ __align__(16) float4 px[];   // [NC][512]
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int i = tid; i < NC * 512; i += 512) {
        const int j = i >> 9, q = i & 511, e = q * 4, c = e >> 8, off = e & 255;
        px[j * 512 + c * 64 + ((off & 7) >> 2) * 32 + (off >> 3)] = __ldg((const float4*)(x + (size_t)j * sx) + q);
    }
    __syncthreads();
    for (int pr = blockIdx.x * 16 + wid; pr < 5120; pr += gridDim.x * 16) {
        const int r0 = 2 * pr;
        const uint4* W0 = r0 < 8192 ? Wk + (size_t)r0 * 256 : Wv + (size_t)(r0 - 8192) * 256;
        uint4 w0[8], w1[8];
#pragma unroll
        for (int c = 0; c < 8; c++) { w0[c] = __ldcs(W0 + c * 32 + lane); w1[c] = __ldcs(W0 + 256 + c * 32 + lane); }
        float a0[NC], a1[NC];
#pragma unroll
        for (int j = 0; j < NC; j++) { a0[j] = 0.f; a1[j] = 0.f; }
#pragma unroll
        for (int c = 0; c < 8; c++) {
            float f0[8], f1[8];
            bf8(w0[c], f0); bf8(w1[c], f1);
#pragma unroll
            for (int j = 0; j < NC; j++) {
                const float4 xa = px[j * 512 + c * 64 + lane], xb = px[j * 512 + c * 64 + 32 + lane];
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int e = 0; e < 8; e++) { a0[j] = __fmaf_rn(f0[e], xv[e], a0[j]); a1[j] = __fmaf_rn(f1[e], xv[e], a1[j]); }
            }
        }
#pragma unroll
        for (int j = 0; j < NC; j++)
            for (int o = 16; o; o >>= 1) { a0[j] += __shfl_xor_sync(FULL, a0[j], o); a1[j] += __shfl_xor_sync(FULL, a1[j], o); }
        if (lane < NC) {
            float v0 = 0.f, v1 = 0.f;
#pragma unroll
            for (int j = 0; j < NC; j++) if (lane == j) { v0 = a0[j]; v1 = a1[j]; }
            if (r0 < 8192) { key[(size_t)lane * 8192 + r0] = v0; key[(size_t)lane * 8192 + r0 + 1] = v1; }
            else { value[(size_t)lane * 2048 + r0 - 8192] = v0; value[(size_t)lane * 2048 + r0 - 8191] = v1; }
        }
    }
}
#define PLE(NC) extern "C" __global__ void __launch_bounds__(512, 1) v0e_ple_n##NC(const uint4* Wk, const uint4* Wv, const float* x, int sx, float* key, float* value) \
    { v0e_ple_body<NC>(Wk, Wv, x, sx, key, value); }
PLE(1) PLE(2) PLE(4) PLE(8)
