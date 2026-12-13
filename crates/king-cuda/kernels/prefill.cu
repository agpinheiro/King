// Prefill em lote (forward/fast/prefill.rs): o que o caminho de 1 token nao tem em versao de T tokens.
//  - indexer QSA (a mesma conta do s6.cu: ix_row, ix_norm_rope, ix_pool, ix_scores, ix_select) para T posicoes
//    consecutivas: k_raw, pools que fecham no lote, anel, scores e a selecao top-512 por token;
//  - atencao causal de T tokens, um bloco por (cabeca kv, token) com as 8 cabecas q do grupo lendo o mesmo tile de K/V,
//    sobre as celulas 0..pos (densa) ou sobre a lista da selecao. KV f16 ou q4_0 (kvq4.cuh), com a rotacao de V desfeita.
#include <cuda_fp16.h>
#include "kvq4.cuh"

typedef unsigned int u32;
typedef unsigned char u8;

#define HD 256
#define NKV 2
#define GQ 8            // cabecas q por cabeca kv
#define IXR 640
#define IXK 512
#define CLMAX (4 * IXK + 4)   // celulas por token na lista: 512 pools x 4 + cauda (<= 3)

__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float h2f(float v) { return __half2float(__float2half(v)); }
__device__ __forceinline__ float bf(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hlo(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xffffu))); }
__device__ __forceinline__ float hhi(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }
__device__ __forceinline__ float4 ld4(const float* p) { return *(const float4*)p; }

// ---------------------------------------------------------------- indexer (copias de s6.cu)
__device__ __forceinline__ float ix_row(const u8* rw, const float* x, int lane) {
    float acc = 0.f;
    for (int k = 0; k < 8; k += 4) {
        uint4 v4[4];
#pragma unroll
        for (int j = 0; j < 4; j++) v4[j] = __ldcs((const uint4*)(rw + (k + j) * 512) + lane);
#pragma unroll
        for (int j = 0; j < 4; j++) { const uint4 v = v4[j]; const float4 a = ld4(x + (k + j) * 256 + lane * 8), b = ld4(x + (k + j) * 256 + lane * 8 + 4);
            acc += bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w + bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w; }
    }
    return wsum(acc);
}
// r4: (t, y, x) do rope (imagens, M-RoPE: o par p gira com a componente p % 3) ou nulo (p0)
__device__ __forceinline__ void ix_norm_rope(float v[4], const float* w, int p0, int lane, const unsigned* r4) {
    const float r = rsqrtf(wsum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) * (1.f / 128.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] *= r * __ldcg(w + lane + 32 * i);
    float sn, cs; sincosf((r4 ? (float)r4[lane % 3] : (float)p0) * powf(1e7f, -(float)lane * (1.f / 32.f)), &sn, &cs);
    const float a = v[0], b = v[1]; v[0] = a * cs - b * sn; v[1] = a * sn + b * cs;
}

// IX[t][640] = linhas BF16 (q_proj 512 ; k_proj 128) . a[t]. grid (40, T), 512 threads: 16 linhas por bloco, uma por warp.
extern "C" __global__ void __launch_bounds__(512) pf_ix_proj(const u8* W, const float* a, float* IX) {
    __shared__ __align__(16) float x[2048];
    const int t = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 16 + wid;
    for (int i = threadIdx.x; i < 2048; i += 512) x[i] = a[(size_t)t * 2048 + i];
    __syncthreads();
    const float v = ix_row(W + (size_t)row * 4096, x, lane);
    if (lane == 0) IX[(size_t)t * IXR + row] = v;
}

// q normado/rodado das 4 cabecas (qi [T][512]) e k_raw arredondado a f16 (kr [T][128]). grid T, 160 threads.
// rp: posicoes do rope [T][4] (com imagens) ou nulo (posp).
// np planos de somas parciais (GEMV da V0b com K dividido: plano j em IX + j * ps; np = 1 no prefill) somados em ordem.
extern "C" __global__ void pf_ix_qk(const float* IX, const float* nw, const unsigned* posp, float* qi, float* kr, const unsigned* rp, int np, int ps) {
    const int t = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, pos = (int)posp[t];
    const float* ix = IX + (size_t)t * IXR;
    auto ld = [&](int i) { float a = ix[i]; for (int j = 1; j < np; j++) a += ix[(size_t)j * ps + i]; return a; };
    if (wid < 4) { float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = ld(wid * 128 + lane + 32 * i);
        ix_norm_rope(v, nw, pos, lane, rp ? rp + 4 * t : nullptr);
#pragma unroll
        for (int i = 0; i < 4; i++) qi[(size_t)t * 512 + wid * 128 + lane + 32 * i] = v[i]; }
    else for (int i = 0; i < 4; i++) kr[(size_t)t * 128 + lane + 32 * i] = h2f(ld(512 + lane + 32 * i));
}

// Pools que fecham no lote (posicoes pos0..pos0+T-1 com pos & 3 == 3): um warp por pool; membros anteriores a pos0 vem
// do anel (estado de antes do lote). grid npool, 32 threads; o pool k fecha na posicao pf + 4k.
// rp: posicoes do rope da celula pos0 em diante (rp[4 (c - pos0)], c >= pos0 - 3) ou nulo (a celula).
__device__ __forceinline__ void ix_pool_body(const float* kr, const float* nw, float* ring, int pos0, int pos, const unsigned* rp) {
    const int lane = threadIdx.x;
    __half* PK = (__half*)(ring + 512);
    const float* r[4];
#pragma unroll
    for (int m = 0; m < 4; m++) { const int p = pos - 3 + m; r[m] = p >= pos0 ? kr + (size_t)(p - pos0) * 128 : ring + (p & 3) * 128; }
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { const int d = lane + 32 * i; v[i] = (((r[0][d] + r[1][d]) + r[2][d]) + r[3][d]) * 0.25f; }
    ix_norm_rope(v, nw + 128, pos - 3, lane, rp ? rp + 4 * (pos - 3 - pos0) : nullptr);
    for (int i = 0; i < 4; i++) PK[(size_t)(pos >> 2) * 128 + lane + 32 * i] = __float2half(v[i]);
}
extern "C" __global__ void pf_ix_pool(const float* kr, const float* nw, float* ring, int pos0, int pf, const unsigned* rp) {
    ix_pool_body(kr, nw, ring, pos0, pf + 4 * blockIdx.x, rp);
}
// Com a posicao no dispositivo (posp[0] = pos0; a verificacao fora do S6 roda num CUDA graph): grade fixa de ceil(t / 4) blocos, os
// que passam dos pools que fecham em pos0 .. pos0 + t - 1 saem sem fazer nada.
extern "C" __global__ void pf_ix_pool_d(const float* kr, const float* nw, float* ring, const unsigned* posp, int t, const unsigned* rp) {
    const int pos0 = (int)posp[0], pos = pos0 + ((3 - (pos0 & 3)) & 3) + 4 * blockIdx.x;
    if (pos < pos0 + t) ix_pool_body(kr, nw, ring, pos0, pos, rp);
}

// Anel depois do lote: as ultimas min(4, T) posicoes. grid nr, 128 threads.
extern "C" __global__ void pf_ix_ring(const float* kr, float* ring, int pos0, int t0) {
    const int p = pos0 + t0 + blockIdx.x;
    ring[(p & 3) * 128 + threadIdx.x] = kr[(size_t)(t0 + blockIdx.x) * 128 + threadIdx.x];
}
extern "C" __global__ void pf_ix_ring_d(const float* kr, float* ring, const unsigned* posp, int t0) {
    const int p = (int)posp[0] + t0 + blockIdx.x;
    ring[(p & 3) * 128 + threadIdx.x] = kr[(size_t)(t0 + blockIdx.x) * 128 + threadIdx.x];
}

// SC[t][j] (chave u32) para j < nv(t) = (pos + 1) >> 2, so dos tokens com nv > IXK. grid (ceil(maxnv / 64), T), 256 threads
// (8 warps, 8 pools por warp). Mesma ordem de soma do ix_scores.
extern "C" __global__ void pf_ix_score(const float* qi, const float* ring, const unsigned* posp, u32* SC, int scs) {
    const int t = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nv = ((int)posp[t] + 1) >> 2;
    if (nv <= IXK) return;
    const __half* PK = (const __half*)(ring + 512);
    float q[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++) { const float4 v = ld4(qi + (size_t)t * 512 + h * 128 + 4 * lane); q[h][0] = v.x; q[h][1] = v.y; q[h][2] = v.z; q[h][3] = v.w; }
    for (int jj = 0; jj < 8; jj++) {
        const int j = blockIdx.x * 64 + wid * 8 + jj;
        if (j >= nv) break;
        const uint2 u = __ldcg((const uint2*)(PK + (size_t)j * 128) + lane);
        const float k[4] = {hlo(u.x), hhi(u.x), hlo(u.y), hhi(u.y)};
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) sc += fmaxf(wsum(k[0] * q[h][0] + k[1] * q[h][1] + k[2] * q[h][2] + k[3] * q[h][3]), 0.f);
        if (lane == 0) SC[(size_t)t * scs + j] = __float_as_uint(sc * 0.08838834764831845f) & 0x7fffffffu;
    }
}

// O mesmo pf_ix_score com uma lane por pool em vez de um warp por pool: a soma de 128 termos por cabeca (4 termos por lane,
// depois a arvore de xor 16, 8, 4, 2, 1 do wsum) sai dos registradores, sem os 20 shuffles por par (pool, token), e cada
// pool e lido uma vez para IXG tokens. Mesmas somas na mesma ordem: as chaves saem bit a bit iguais (teste no prefill.rs).
// grid (ceil(maxnv / 128), ceil(tg / IXG)), 128 threads; qi, posp e SC apontam o primeiro token do grupo (tg tokens).
#define IXG 8
extern "C" __global__ void __launch_bounds__(128) pf_ix_score_t(const float* qi, const float* ring, const unsigned* posp, u32* SC, int scs, int tg) {
    __shared__ __align__(16) float qs[IXG * 512];
    const int j = blockIdx.x * 128 + threadIdx.x, t0 = blockIdx.y * IXG, ng = min(IXG, tg - t0);
    for (int i = threadIdx.x; i < ng * 128; i += 128) ((float4*)qs)[i] = ((const float4*)(qi + (size_t)t0 * 512))[i];
    __syncthreads();
    if (j >= (((int)posp[t0 + ng - 1] + 1) >> 2)) return;
    const uint4* kp = (const uint4*)((const __half*)(ring + 512) + (size_t)j * 128);
    float k[128];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint4 u = __ldcg(kp + i);
        k[8 * i] = hlo(u.x); k[8 * i + 1] = hhi(u.x); k[8 * i + 2] = hlo(u.y); k[8 * i + 3] = hhi(u.y);
        k[8 * i + 4] = hlo(u.z); k[8 * i + 5] = hhi(u.z); k[8 * i + 6] = hlo(u.w); k[8 * i + 7] = hhi(u.w);
    }
    for (int g = 0; g < ng; g++) {
        const int nv = ((int)posp[t0 + g] + 1) >> 2;
        if (nv <= IXK || j >= nv) continue;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float p[32];
#pragma unroll
            for (int l = 0; l < 32; l++) {
                const float4 q = *(const float4*)(qs + g * 512 + h * 128 + 4 * l);
                p[l] = k[4 * l] * q.x + k[4 * l + 1] * q.y + k[4 * l + 2] * q.z + k[4 * l + 3] * q.w;
            }
#pragma unroll
            for (int l = 0; l < 16; l++) p[l] += p[l + 16];
#pragma unroll
            for (int l = 0; l < 8; l++) p[l] += p[l + 8];
#pragma unroll
            for (int l = 0; l < 4; l++) p[l] += p[l + 4];
            p[0] += p[2]; p[1] += p[3];
            p[0] += p[1];
            sc += fmaxf(p[0], 0.f);
        }
        SC[(size_t)(t0 + g) * scs + j] = __float_as_uint(sc * 0.08838834764831845f) & 0x7fffffffu;
    }
}

#define NT 512
#define NWP 16
__device__ __forceinline__ int blk_scan_ex(int v, bool up, int* tmp, int wid, int lane) {
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = up ? __shfl_down_sync(0xffffffffu, x, o) : __shfl_up_sync(0xffffffffu, x, o); if (up ? lane + o < 32 : lane >= o) x += y; }
    if (lane == (up ? 0 : 31)) tmp[wid] = x;
    __syncthreads();
    int o2 = 0;
    for (int w = 0; w < NWP; w++) if (up ? w > wid : w < wid) o2 += tmp[w];
    __syncthreads();
    return x - v + o2;
}
// Selecao do ix_select (radix select top-IXK, empate -> menor indice), mas a lista inteira: pools em ordem de indice (4
// celulas cada) e depois a cauda 4 nv .. pos. ncl[t] = tamanho, ou -1 (densa: nv <= IXK). grid T, 512 threads.
extern "C" __global__ void __launch_bounds__(NT) pf_ix_select(const u32* SCall, int scs, const unsigned* posp, int* clall, int* ncl) {
    __shared__ u32 hist[2048];
    __shared__ int tmp[NWP + 2];
    const int t = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n = (int)posp[t] + 1, nv = n >> 2;
    if (nv <= IXK) { if (tid == 0) ncl[t] = -1; return; }
    const u32* SC = SCall + (size_t)t * scs;
    int* cl = clall + (size_t)t * CLMAX;
    u32 pre = 0u, pm = 0u; int need = IXK;
    for (int ps = 0; ps < 3; ps++) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0; const u32 nb = ps == 2 ? 1024u : 2048u;
        for (int i = tid; i < 2048; i += NT) hist[i] = 0u;
        __syncthreads();
        for (int j = tid; j < nv; j += NT) { const u32 k = __ldcg(SC + j); if ((k & pm) == pre) atomicAdd(hist + ((k >> sh) & (nb - 1)), 1u); }
        __syncthreads();
        u32 b4[4]; int loc = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) { b4[i] = hist[4 * tid + i]; loc += (int)b4[i]; }
        const int above = blk_scan_ex(loc, true, tmp, wid, lane);
        if (above < need && above + loc >= need) { int a = above;
            for (int i = 3; i >= 0; i--) { if (a + (int)b4[i] >= need) { tmp[NWP] = 4 * tid + i; tmp[NWP + 1] = need - a; break; } a += (int)b4[i]; } }
        __syncthreads();
        pre |= (u32)tmp[NWP] << sh; pm |= (nb - 1) << sh; need = tmp[NWP + 1];
        __syncthreads();
    }
    const int cp = (nv + NT - 1) / NT, a0 = min(nv, tid * cp), a1 = min(nv, a0 + cp);
    int gt = 0, eq = 0;
    for (int j = a0; j < a1; j++) { const u32 k = __ldcg(SC + j); gt += k > pre; eq += k == pre; }
    const int eqb = blk_scan_ex(eq, false, tmp, wid, lane), te = max(0, min(eq, need - eqb));
    int r = blk_scan_ex(gt + te, false, tmp, wid, lane);
    for (int j = a0, e = 0; j < a1; j++) {
        const u32 k = __ldcg(SC + j);
        bool s = k > pre;
        if (k == pre) { s = e < te; e++; }
        if (s) {
#pragma unroll
            for (int m = 0; m < 4; m++) cl[4 * r + m] = 4 * j + m;
            r++;
        }
    }
    if (tid < n - 4 * nv) cl[4 * IXK + tid] = 4 * nv + tid;
    if (tid == 0) ncl[t] = 4 * IXK + (n - 4 * nv);
}

// ---------------------------------------------------------------- atencao de T tokens
// grid (NKV, T), 256 threads (8 warps = as 8 cabecas q da cabeca kv). Tiles de 32 celulas de K e V em f32 na smem (stride
// 257, sem conflito de banco), softmax online por warp. q: q_rope [T][16][256]; qkv [T][9216] (gate = q|gate de cada cabeca);
// ncl[t] < 0: celulas 0..pos; senao cl[t][0..ncl). smem dinamica: PF_ATTN_SMEM.
#define TC 32
#define KS 257
extern "C" __global__ void __launch_bounds__(256) pf_attn(const float* q, const float* qkv, const void* kc, const void* vc, unsigned max_ctx,
                                                          const unsigned* posp, const int* clall, const int* ncl, float scale, int kvm,
                                                          float* pregate, float* gated) {
    extern __shared__ float smf[];
    float* Kt = smf;                    // [TC][KS]
    float* Vt = smf + TC * KS;          // [TC][KS]
    float* qs = smf + 2 * TC * KS;      // [8][256]
    __shared__ int cell[TC];
    const int kvh = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, h = kvh * GQ + w;
    const int nc = ncl ? ncl[t] : -1;
    const int n = nc < 0 ? (int)posp[t] + 1 : nc;
    const int* cl = clall ? clall + (size_t)t * CLMAX : nullptr;
    for (int d = lane; d < HD; d += 32) qs[w * HD + d] = q[(size_t)t * 4096 + h * HD + d];
    const __half* K16 = (const __half*)kc + (size_t)kvh * max_ctx * HD;
    const __half* V16 = (const __half*)vc + (size_t)kvh * max_ctx * HD;
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int c0 = 0; c0 < n; c0 += TC) {
        const int nt = min(TC, n - c0);
        __syncthreads();   // tile anterior consumido
        if (tid < TC) cell[tid] = tid < nt ? (nc < 0 ? c0 + tid : cl[c0 + tid]) : 0;
        __syncthreads();
        if (!kvm) {
            for (int i = tid; i < TC * HD / 2; i += 256) {
                const int c = i >> 7, d = (i & 127) * 2;
                if (c < nt) {
                    const size_t off = (size_t)cell[c] * HD + d;
                    const float2 k2 = __half22float2(*(const __half2*)(K16 + off)), v2 = __half22float2(*(const __half2*)(V16 + off));
                    Kt[c * KS + d] = k2.x; Kt[c * KS + d + 1] = k2.y; Vt[c * KS + d] = v2.x; Vt[c * KS + d + 1] = v2.y;
                }
            }
        } else {
            // q4_0: 128 B de nibbles por celula (byte j do bloco b: elementos 32 b + j e 32 b + j + 16), 8 escalas
            for (int i = tid; i < TC * 128; i += 256) {
                const int c = i >> 7, by = i & 127, b = by >> 4, j = by & 15;
                if (c < nt) {
                    const unsigned cc = (unsigned)cell[c];
                    const unsigned kb = kv_nib((void*)kc, max_ctx, kvh, cc)[by], vb = kv_nib((void*)vc, max_ctx, kvh, cc)[by];
                    const float kd = __half2float(kv_sc((void*)kc, max_ctx, kvh, cc)[b]), vd = __half2float(kv_sc((void*)vc, max_ctx, kvh, cc)[b]);
                    Kt[c * KS + 32 * b + j] = (float)((int)(kb & 15u) - 8) * kd; Kt[c * KS + 32 * b + j + 16] = (float)((int)(kb >> 4) - 8) * kd;
                    Vt[c * KS + 32 * b + j] = (float)((int)(vb & 15u) - 8) * vd; Vt[c * KS + 32 * b + j + 16] = (float)((int)(vb >> 4) - 8) * vd;
                }
            }
        }
        __syncthreads();
        float s = -INFINITY;
        if (lane < nt) {
            const float* kr = Kt + lane * KS; const float* qq = qs + w * HD;
            float a = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; d++) a += qq[d] * kr[d];
            s = a * scale;
        }
        float mt = s;
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float mn = fmaxf(m, mt), corr = __expf(m - mn);   // m = -inf no 1o tile: corr = 0
        const float p = lane < nt ? __expf(s - mn) : 0.f;
        l = l * corr + wsum(p);
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] *= corr;
        for (int c = 0; c < nt; c++) {
            const float pc = __shfl_sync(0xffffffffu, p, c);
            const float* vr = Vt + c * KS + lane;
#pragma unroll
            for (int i = 0; i < 8; i++) acc[i] += pc * vr[32 * i];
        }
        m = mn;
    }
    const float il = 1.f / l;
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] *= il;
    if (kvm & 2) {   // desfaz a rotacao de V (blocos de 64): a lane l precisa dos elementos 2 l, 2 l + 1 de cada bloco
        __syncwarp();
        float* o = qs + w * HD;
#pragma unroll
        for (int i = 0; i < 8; i++) o[lane + 32 * i] = acc[i];
        __syncwarp();
        for (int b = 0; b < 4; b++) {
            float v[2] = {o[b * 64 + 2 * lane], o[b * 64 + 2 * lane + 1]};
            fwht_warp<2>(v, lane);
            __syncwarp();
            o[b * 64 + 2 * lane] = v[0]; o[b * 64 + 2 * lane + 1] = v[1];
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = o[lane + 32 * i];
    }
    const float* g = qkv + (size_t)t * 9216 + h * 2 * HD + HD;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int d = lane + 32 * i;
        pregate[(size_t)t * 4096 + h * HD + d] = acc[i];
        gated[(size_t)t * 4096 + h * HD + d] = acc[i] / (1.f + __expf(-g[d]));
    }
}

// ---------------------------------------------------------------- atencao de T tokens com tensor cores (mma f16)
// Flash-attention com mma.sync m16n8k16 (f16, acumulo f32), no estilo do fattn-mma-f16 do llama.cpp (MIT; ver
// THIRD_PARTY.md), reduzido a este caso: D = 256, GQA 8, um warp por par de tokens. As 16 linhas da mma sao as 8 cabecas q
// da cabeca kv para 2 tokens consecutivos (densa causal: os dois leem as celulas 0..pos+1, com mascara) ou para 1 token
// repetido (lista da selecao QSA, ou par misto). Tiles de 16 celulas de K e V em f16 na smem do warp (q4_0 dequantizado na
// carga), S = Q K^T e O += P V em registradores, softmax online. Mesmas entradas e saidas do pf_attn.
// grid (NKV, ceil(ceil(T / 2) / FA_WARPS)), FA_WARPS * 32 threads, smem dinamica FA_WARPS * FA_WSMEM.
#define FA_WARPS 1
#define FA_TC 16
#define FA_KS 264                          // stride (halves) das linhas de K/V; 528 B: ldmatrix sem conflito de banco
#define FA_WSMEM (2 * FA_TC * FA_KS * 2)   // K e V de um warp; tambem cabe a saida [16][264] f32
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

// Dois valores (nibbles em x, bits 0-3 e 16-19; o resto zero) como half2 (n - 8) * d: 0x6400 | n = 1024 + n em f16, menos
// 1032 sai n - 8 exato, e o produto em f16 e o arredondamento do produto exato, o mesmo da conta em f32 seguida de cvt.
__device__ __forceinline__ unsigned q4h2(unsigned x, __half2 d2) {
    const unsigned m = x | 0x64006400u;
    const __half2 v = __hmul2(__hsub2(*(const __half2*)&m, __float2half2_rn(1032.f)), d2);
    return *(const unsigned*)&v;
}

// Tile de FA_TC celulas de K e V em f16 na smem do warp: a linha r e a celula `myc` da lane r. q4_0 dequantizado na carga
// (slow: a conta antiga em f32, `kvm` bit 8, para comparar).
template <bool Q4>
__device__ __forceinline__ void fa_tile(const void* kc, const void* vc, unsigned max_ctx, int kvh, int myc, __half* Ks, __half* Vs, bool slow) {
    const int lane = threadIdx.x & 31;
    if (!Q4) {
        const __half* K16 = (const __half*)kc + (size_t)kvh * max_ctx * HD;
        const __half* V16 = (const __half*)vc + (size_t)kvh * max_ctx * HD;
#pragma unroll 4
        for (int r = 0; r < FA_TC; r++) {
            const size_t off = (size_t)__shfl_sync(0xffffffffu, myc, r) * HD + lane * 8;
            cp16(Ks + r * FA_KS + lane * 8, K16 + off);
            cp16(Vs + r * FA_KS + lane * 8, V16 + off);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
    } else {
        // q4_0: unidade = (celula, bloco de 32): 16 B de nibbles + escala -> 32 halves
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int u = lane + 32 * it, r = u >> 3, b = u & 7;
            const unsigned cc = (unsigned)__shfl_sync(0xffffffffu, myc, r);
#pragma unroll
            for (int kv = 0; kv < 2; kv++) {
                void* base = (void*)(kv ? vc : kc);
                const uint4 nb = *(const uint4*)(kv_nib(base, max_ctx, kvh, cc) + 16 * b);
                const __half dh = kv_sc(base, max_ctx, kvh, cc)[b];
                const unsigned w4[4] = {nb.x, nb.y, nb.z, nb.w};
                unsigned lo[8], hi[8];
                if (slow) {
                    const float d = __half2float(dh);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        lo[2 * i] = h2u(q4n(w4[i], 0) * d, q4n(w4[i], 8) * d); lo[2 * i + 1] = h2u(q4n(w4[i], 16) * d, q4n(w4[i], 24) * d);
                        hi[2 * i] = h2u(q4n(w4[i], 4) * d, q4n(w4[i], 12) * d); hi[2 * i + 1] = h2u(q4n(w4[i], 20) * d, q4n(w4[i], 28) * d);
                    }
                } else {
                    const __half2 d2 = __half2half2(dh);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const unsigned a = __byte_perm(w4[i], 0u, 0x4140), c = __byte_perm(w4[i], 0u, 0x4342);   // [b0 0 b1 0], [b2 0 b3 0]
                        lo[2 * i] = q4h2(a & 0x000F000Fu, d2); lo[2 * i + 1] = q4h2(c & 0x000F000Fu, d2);
                        hi[2 * i] = q4h2((a >> 4) & 0x000F000Fu, d2); hi[2 * i + 1] = q4h2((c >> 4) & 0x000F000Fu, d2);
                    }
                }
                uint4* dst = (uint4*)((kv ? Vs : Ks) + r * FA_KS + 32 * b);
                dst[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]); dst[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
                dst[2] = make_uint4(hi[0], hi[1], hi[2], hi[3]); dst[3] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
            }
        }
    }
}

// Saida ja normalizada na smem do warp, [nr linhas][FA_KS] f32 (linha r = cabeca kvh * GQ + (r & 7) do token r < 8 ? ta : tb):
// rotacao de V desfeita e gate, uma linha por vez.
__device__ __forceinline__ void fa_out(float* os, int nr, int ta, int tb, int kvh, bool vrot, const float* qkv, float* pregate, float* gated) {
    const int lane = threadIdx.x & 31;
    for (int r = 0; r < nr; r++) {
        float* orow = os + r * FA_KS;
        if (vrot) {
            for (int b = 0; b < 4; b++) {
                float v[2] = {orow[b * 64 + 2 * lane], orow[b * 64 + 2 * lane + 1]};
                fwht_warp<2>(v, lane);
                orow[b * 64 + 2 * lane] = v[0]; orow[b * 64 + 2 * lane + 1] = v[1];
            }
            __syncwarp();
        }
        const int t = r < 8 ? ta : tb, h = kvh * GQ + (r & 7);
        const float* gp = qkv + (size_t)t * 9216 + h * 2 * HD + HD;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int d = lane + 32 * i;
            const float a = orow[d];
            pregate[(size_t)t * 4096 + h * HD + d] = a;
            gated[(size_t)t * 4096 + h * HD + d] = a / (1.f + __expf(-gp[d]));
        }
    }
}

// Um par (ta, tb) (tb == ta: um token so). n celulas; coluna ci vale para a linha de ta se ci <= la, de tb se ci <= lb;
// celula da coluna = cl ? cl[ci] : ci.
template <bool Q4>
__device__ __forceinline__ void fa_pair(const float* q, const float* qkv, const void* kc, const void* vc, unsigned max_ctx, int kvh,
                                        int ta, int tb, int n, int la, int lb, const int* cl, float scale, bool vrot, bool slow,
                                        __half* Ks, float* pregate, float* gated) {
    __half* Vs = Ks + FA_TC * FA_KS;
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    unsigned qa[16][4];
    {
        const float* q0 = q + (size_t)ta * 4096 + (kvh * GQ + g) * HD + 2 * c;
        const float* q1 = q + (size_t)tb * 4096 + (kvh * GQ + g) * HD + 2 * c;
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            const float2 a0 = *(const float2*)(q0 + 16 * ks), a1 = *(const float2*)(q1 + 16 * ks);
            const float2 a2 = *(const float2*)(q0 + 16 * ks + 8), a3 = *(const float2*)(q1 + 16 * ks + 8);
            qa[ks][0] = h2u(a0.x * scale, a0.y * scale); qa[ks][1] = h2u(a1.x * scale, a1.y * scale);
            qa[ks][2] = h2u(a2.x * scale, a2.y * scale); qa[ks][3] = h2u(a3.x * scale, a3.y * scale);
        }
    }
    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int lr = lane & 7, lj = lane >> 3;   // ldmatrix: linha e matriz que esta lane enderessa
    for (int c0 = 0; c0 < n; c0 += FA_TC) {
        // celula de cada linha do tile (colunas alem de n leem a celula 0: valores validos, mascarados abaixo)
        const int myc = lane < FA_TC && c0 + lane < n ? (cl ? cl[c0 + lane] : c0 + lane) : 0;
        __syncwarp();   // tile anterior consumido
        fa_tile<Q4>(kc, vc, max_ctx, kvh, myc, Ks, Vs, slow);
        __syncwarp();
        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            unsigned kb[4];
            ldsm4(kb, Ks + ((lj >> 1) * 8 + lr) * FA_KS + 16 * ks + (lj & 1) * 8);
            mma_f16(s[0], qa[ks], kb[0], kb[1]);
            mma_f16(s[1], qa[ks], kb[2], kb[3]);
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int ci = c0 + nt * 8 + 2 * c + (e & 1);
                if (ci > (e < 2 ? la : lb)) s[nt][e] = -INFINITY;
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
        for (int i = 0; i < 32; i++) { o[i][0] *= corr[0]; o[i][1] *= corr[0]; o[i][2] *= corr[1]; o[i][3] *= corr[1]; }
        const unsigned pa[4] = {h2u(s[0][0], s[0][1]), h2u(s[0][2], s[0][3]), h2u(s[1][0], s[1][1]), h2u(s[1][2], s[1][3])};
#pragma unroll
        for (int n0 = 0; n0 < 16; n0++) {
            unsigned vb[4];
            ldsm4t(vb, Vs + ((lj & 1) * 8 + lr) * FA_KS + 16 * n0 + (lj >> 1) * 8);
            mma_f16(o[2 * n0], pa, vb[0], vb[1]);
            mma_f16(o[2 * n0 + 1], pa, vb[2], vb[3]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) { l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1); l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2); l[r] = 1.f / l[r]; }
    // saida [16 linhas][FA_KS] f32 na smem do warp, depois uma linha por vez (rotacao de V desfeita, gate)
    __syncwarp();
    float* os = (float*)Ks;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        *(float2*)(os + g * FA_KS + 8 * i + 2 * c) = make_float2(o[i][0] * l[0], o[i][1] * l[0]);
        *(float2*)(os + (g + 8) * FA_KS + 8 * i + 2 * c) = make_float2(o[i][2] * l[1], o[i][3] * l[1]);
    }
    __syncwarp();
    fa_out(os, ta == tb ? 8 : 16, ta, tb, kvh, vrot, qkv, pregate, gated);
}

// Pares de b16 de um fragmento 8x8 (linha g, colunas 2c e 2c + 1) -> os mesmos da transposta.
__device__ __forceinline__ unsigned movt(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

// Um token so (lista da selecao QSA, par misto ou token impar no fim): a conta transposta, sem as 8 linhas repetidas do
// fa_pair. S^T [16 celulas][8 cabecas] = K Q^T e O^T [256][8] += V^T P^T, com P^T levado de acumulador a operando B por
// movmatrix: 32 mma por tile em vez de 64. n celulas; coluna ci vale se ci <= la; celula = cl ? cl[ci] : ci.
template <bool Q4>
__device__ __forceinline__ void fa_one(const float* q, const float* qkv, const void* kc, const void* vc, unsigned max_ctx, int kvh,
                                       int t, int n, int la, const int* cl, float scale, bool vrot, bool slow, __half* Ks, float* pregate, float* gated) {
    __half* Vs = Ks + FA_TC * FA_KS;
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    // Q^T como operando B (k = dimensao, n = cabeca g): os mesmos halves do qa do fa_pair
    unsigned qb[16][2];
    {
        const float* q0 = q + (size_t)t * 4096 + (kvh * GQ + g) * HD + 2 * c;
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            const float2 a0 = *(const float2*)(q0 + 16 * ks), a2 = *(const float2*)(q0 + 16 * ks + 8);
            qb[ks][0] = h2u(a0.x * scale, a0.y * scale); qb[ks][1] = h2u(a2.x * scale, a2.y * scale);
        }
    }
    // o[mt]: O^T nas dimensoes 16 mt + g (0, 1) e 16 mt + g + 8 (2, 3), cabecas 2c (0, 2) e 2c + 1 (1, 3)
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};   // cabecas 2c e 2c + 1 (l parcial: so as celulas desta lane)
    const int lr = lane & 7, lj = lane >> 3;
    for (int c0 = 0; c0 < n; c0 += FA_TC) {
        const int myc = lane < FA_TC && c0 + lane < n ? (cl ? cl[c0 + lane] : c0 + lane) : 0;
        __syncwarp();
        fa_tile<Q4>(kc, vc, max_ctx, kvh, myc, Ks, Vs, slow);
        __syncwarp();
        float s[4] = {};   // S^T: celulas c0 + g (0, 1) e c0 + g + 8 (2, 3), cabecas 2c (0, 2) e 2c + 1 (1, 3)
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            unsigned ka[4];
            ldsm4(ka, Ks + ((lj & 1) * 8 + lr) * FA_KS + 16 * ks + (lj >> 1) * 8);
            mma_f16(s, ka, qb[ks][0], qb[ks][1]);
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 4; e++) {
            if (c0 + g + (e >> 1) * 8 > la) s[e] = -INFINITY;
            mx[e & 1] = fmaxf(mx[e & 1], s[e]);
        }
        float corr[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 4));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 8));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 16));
            const float mn = fmaxf(m[r], mx[r]);
            corr[r] = __expf(m[r] - mn);
            m[r] = mn;
        }
        float ls[2] = {0.f, 0.f};
#pragma unroll
        for (int e = 0; e < 4; e++) { s[e] = __expf(s[e] - m[e & 1]); ls[e & 1] += s[e]; }
        l[0] = l[0] * corr[0] + ls[0]; l[1] = l[1] * corr[1] + ls[1];
#pragma unroll
        for (int i = 0; i < 16; i++) { o[i][0] *= corr[0]; o[i][1] *= corr[1]; o[i][2] *= corr[0]; o[i][3] *= corr[1]; }
        // P^T como operando B (k = celula, n = cabeca g): transpostas das matrizes 8x8 das celulas 0-7 e 8-15
        const unsigned pb0 = movt(h2u(s[0], s[1])), pb1 = movt(h2u(s[2], s[3]));
#pragma unroll
        for (int mt = 0; mt < 16; mt++) {
            unsigned va[4];
            ldsm4t(va, Vs + ((lj >> 1) * 8 + lr) * FA_KS + 16 * mt + (lj & 1) * 8);
            mma_f16(o[mt], va, pb0, pb1);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 4); l[r] += __shfl_xor_sync(0xffffffffu, l[r], 8);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 16); l[r] = 1.f / l[r];
    }
    __syncwarp();
    float* os = (float*)Ks;
#pragma unroll
    for (int mt = 0; mt < 16; mt++) {
        os[(2 * c) * FA_KS + 16 * mt + g] = o[mt][0] * l[0]; os[(2 * c + 1) * FA_KS + 16 * mt + g] = o[mt][1] * l[1];
        os[(2 * c) * FA_KS + 16 * mt + g + 8] = o[mt][2] * l[0]; os[(2 * c + 1) * FA_KS + 16 * mt + g + 8] = o[mt][3] * l[1];
    }
    __syncwarp();
    fa_out(os, 8, t, t, kvh, vrot, qkv, pregate, gated);
}

extern "C" __global__ void __launch_bounds__(FA_WARPS * 32) pf_fa(const float* q, const float* qkv, const void* kc, const void* vc, unsigned max_ctx,
                                                                 const unsigned* posp, const int* clall, const int* ncl, float scale, int kvm,
                                                                 float* pregate, float* gated, int T) {
    extern __shared__ __align__(16) unsigned char fsm[];
    const int kvh = blockIdx.x, w = threadIdx.x >> 5, t0 = 2 * (blockIdx.y * FA_WARPS + w);
    if (t0 >= T) return;
    __half* Ks = (__half*)(fsm + w * FA_WSMEM);
    const int t1 = t0 + 1 < T ? t0 + 1 : -1;
    const int n0 = ncl ? ncl[t0] : -1, n1 = t1 >= 0 && ncl ? ncl[t1] : -1;
    const bool q4 = kvm & 1, vrot = kvm & 2, pair1 = kvm & 4, slow = kvm & 8;   // pair1: token so pelo fa_pair (as 8 linhas repetidas)
    auto run = [&](int ta, int tb, int n, int la, int lb, const int* cl) {
        if (ta == tb && !pair1) {
            if (q4) fa_one<true>(q, qkv, kc, vc, max_ctx, kvh, ta, n, la, cl, scale, vrot, slow, Ks, pregate, gated);
            else fa_one<false>(q, qkv, kc, vc, max_ctx, kvh, ta, n, la, cl, scale, vrot, slow, Ks, pregate, gated);
        } else if (q4) fa_pair<true>(q, qkv, kc, vc, max_ctx, kvh, ta, tb, n, la, lb, cl, scale, vrot, slow, Ks, pregate, gated);
        else fa_pair<false>(q, qkv, kc, vc, max_ctx, kvh, ta, tb, n, la, lb, cl, scale, vrot, slow, Ks, pregate, gated);
    };
    auto one = [&](int t, int nc) {
        if (nc < 0) { const int p = (int)posp[t]; run(t, t, p + 1, p, p, nullptr); }
        else run(t, t, nc, nc - 1, nc - 1, clall + (size_t)t * CLMAX);
    };
    if (t1 >= 0 && n0 < 0 && n1 < 0) { const int p0 = (int)posp[t0], p1 = (int)posp[t1]; run(t0, t1, max(p0, p1) + 1, p0, p1, nullptr); }
    else { one(t0, n0); if (t1 >= 0) one(t1, n1); }
}

// ---------------------------------------------------------------- experts agrupados por expert
// Os npair = 8 T pares (token, expert) em grupos de ate 4 do mesmo expert (Fast::group4 le o peso uma vez por grupo):
// gid[g] = expert do grupo, gcol[4 g + c] = par da coluna c (-1 = coluna vazia), *ngp = numero de grupos. 1 bloco.
extern "C" __global__ void __launch_bounds__(1024) pf_moe_group(const int* ids, int npair, int* gid, int* gcol, int* ngp) {
    __shared__ int cnt[256], off[256], fill[256];
    const int tid = threadIdx.x;
    if (tid < 256) { cnt[tid] = 0; fill[tid] = 0; }
    __syncthreads();
    for (int p = tid; p < npair; p += 1024) atomicAdd(cnt + ids[p], 1);
    __syncthreads();
    if (tid == 0) { int g = 0; for (int e = 0; e < 256; e++) { off[e] = g; g += (cnt[e] + 3) >> 2; } *ngp = g; }
    __syncthreads();
    if (tid < 256) {
        const int n = cnt[tid], g0 = off[tid];
        for (int k = 0; k < (n + 3) >> 2; k++) gid[g0 + k] = tid;
        for (int c = n; c < ((n + 3) & ~3); c++) gcol[4 * g0 + c] = -1;
    }
    for (int p = tid; p < npair; p += 1024) { const int ex = ids[p]; gcol[4 * off[ex] + atomicAdd(fill + ex, 1)] = p; }
}
// X[c] = a[token do par gcol[c]] (2048 f32; 0 na coluna vazia). grid 4 ng, 256 threads.
extern "C" __global__ void pf_moe_gather(const float* a, const int* gcol, float* X) {
    const int c = blockIdx.x, p = gcol[c];
    float4* xo = (float4*)(X + (size_t)c * 2048);
    const float4* xi = (const float4*)(a + (size_t)(p < 0 ? 0 : p >> 3) * 2048);
    for (int i = threadIdx.x; i < 512; i += 256) xo[i] = p < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : xi[i];
}
// ed[par] = Y[c] (2048 f32) para as colunas cheias. grid 4 ng, 256 threads.
extern "C" __global__ void pf_moe_scatter(const float* Y, const int* gcol, float* ed) {
    const int c = blockIdx.x, p = gcol[c];
    if (p < 0) return;
    const float4* yi = (const float4*)(Y + (size_t)c * 2048);
    float4* eo = (float4*)(ed + (size_t)p * 2048);
    for (int i = threadIdx.x; i < 512; i += 256) eo[i] = yi[i];
}

// Roteador do prefill: Y[n*ldy + m] = sum_k W[m][k] X[n*ldx + k] em f32 (W F32 repacked = linha a linha). Tiles 64x64,
// BK = 16, 256 threads com 4x4 saidas (linhas ty + 16i, colunas tx + 16j). Soma em k na ordem, por thread.
// Exige K % 16 == 0 e ldx % 4 == 0. grid (ceil(M/64), ceil(N/64)). pf_sgemm_bf16: o mesmo com W em BF16 (PLE, indexer;
// ldw = elementos por linha de W).
template <bool BF>
__device__ __forceinline__ float4 ldw4(const void* W, long long i) {
    if (BF) { const uint2 u = *(const uint2*)((const unsigned short*)W + i); return make_float4(bf(u.x & 0xffffu), bf(u.x >> 16), bf(u.y & 0xffffu), bf(u.y >> 16)); }
    return *(const float4*)((const float*)W + i);
}
template <bool BF>
__device__ __forceinline__ void sgemm_nt(const void* __restrict__ W, int ldw, int M, const float* __restrict__ X, int ldx, int N, int K,
                                         float* __restrict__ Y, int ldy) {
    __shared__ float As[16][64 + 4], Bs[16][64 + 4];
    const int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64, tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        const float4 a = m0 + lr < M ? ldw4<BF>(W, (long long)(m0 + lr) * ldw + k0 + lc) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 b = n0 + lr < N ? *(const float4*)(X + (long long)(n0 + lr) * ldx + k0 + lc) : make_float4(0.f, 0.f, 0.f, 0.f);
        As[lc][lr] = a.x; As[lc + 1][lr] = a.y; As[lc + 2][lr] = a.z; As[lc + 3][lr] = a.w;
        Bs[lc][lr] = b.x; Bs[lc + 1][lr] = b.y; Bs[lc + 2][lr] = b.z; Bs[lc + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float av[4], bv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { av[i] = As[kk][ty + 16 * i]; bv[i] = Bs[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (m < M && n < N) Y[(long long)n * ldy + m] = acc[i][j];
        }
}
extern "C" __global__ void __launch_bounds__(256) pf_sgemm_nt(const float* __restrict__ W, int M, const float* __restrict__ X, int ldx, int N, int K,
                                                              float* __restrict__ Y, int ldy) {
    sgemm_nt<false>(W, K, M, X, ldx, N, K, Y, ldy); }
extern "C" __global__ void __launch_bounds__(256) pf_sgemm_bf16(const unsigned short* __restrict__ W, int ldw, int M, const float* __restrict__ X, int ldx,
                                                                int N, int K, float* __restrict__ Y, int ldy) {
    sgemm_nt<true>(W, ldw, M, X, ldx, N, K, Y, ldy); }

// Imagens: as colunas [0, n) do R (R_LEN = 4 x 2048 por coluna) recebem as linhas de `emb` ([n][2048] f32, a saida do
// projetor da visao) nos 4 fluxos do HC, como o embedding de um token. grid n, 256 threads.
extern "C" __global__ void pf_vis_put(float* R, const float* emb) {
    const size_t c = blockIdx.x;
    for (int d = threadIdx.x; d < 2048; d += 256) { const float v = emb[c * 2048 + d];
#pragma unroll
        for (int s = 0; s < 4; s++) R[c * 8192 + s * 2048 + d] = v; }
}
