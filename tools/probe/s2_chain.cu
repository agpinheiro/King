// S2 (gate 2): a esteira do S1 com dependencias REAIS entre os 403 niveis.
//  x do nivel l+1 = cola(y do nivel l) (2 leituras dependentes por elemento + nao-linearidade + quantizacao int8 por sub-bloco),
//  montado em smem por cada SM depois de uma barreira de grade (red.release + poll ld.acquire da thread 0, como no mk4).
//  Ordem LATE (A2): o lookahead sai DEPOIS do arrive. Lookahead = o primeiro lote (<= 16 chunks de 512 B) do PROXIMO item
//  do warp na ordem da esteira, de qualquer nivel adiante (ate `lookn` segmentos), guardado em registradores: o warp que
//  nao tem trabalho no nivel pequeno ja tem em voo o tile dele do nivel seguinte. Experts so depois do top-k do router.
//  Corretude: y de todos os niveis bit a bit igual ao de um driver de referencia (um lancamento por nivel).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include "gemv_fast.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64;
typedef unsigned short u16;

#define NSM 82
#define NWARP 16
#ifndef WPS
#define WPS 16  // warps por SM que fazem streaming (os demais so montam x); S3: a fila de DRAM cresce com a demanda excedente
#endif
#define NW_ALL (NSM * WPS)
#define NLAY 40
#define SPL 13
#define NLV 10
#define NGL (NLAY * NLV + 3)
#define XAREA 36864
#define HDRB 4096
#define SMEM (HDRB + XAREA + 24576)
#define TIMEOUT_CYC 700000000ll
#ifndef LDW
#define LDW __ldcs
#endif
enum { K_GEMV = 0, K_STATE = 1 };
enum { M_NOBAR = 1, M_NOX = 2, M_EARLY = 4, M_TL = 8, M_NOPOST = 16, M_NOTOPK = 32, M_XNOLOAD = 64, M_XNOQ = 128, M_TKNOLOAD = 256 };

struct Seg { u32 woff, groups, eb, rows, yoff, xoff; u16 U, xw; u8 ty, i8, kind, lgU, lgtpm, base, wr, lvl; u32 cols; };  // 40 B
static_assert(sizeof(Seg) == 40, "Seg");
struct Lv { u32 soff, sn; u8 s0, ns, dL, pad; };  // fonte do x do nivel: y[slot(L - dL)] + soff, sn valores
struct Hdr { Seg tmpl[3][SPL]; Lv lv[3][NLV]; u16 rtab[(NLAY + 1) * SPL]; u64 lbase[NLAY + 1]; u64 pool[2]; u64 ybase; u32 yl, pad; };
static_assert(sizeof(Hdr) <= HDRB - 64, "Hdr");
struct Cfg { const Hdr* hdr; u64* tl; u32* ctr; int* err; int mode, lv0, lv1, lookn; };
struct LK { uint4 R[16]; u32 ta[4], tb[4]; int q; };  // q = indice do segmento (L*SPL + j) do lote guardado, -1 = vazio

__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }

template <int TY> struct TP { enum { V = TY == 0 ? 16 : TY == 8 ? 4 : TY == 23 ? 2 : 1 }; };  // tiles por lote

template <int TY>
__device__ __forceinline__ void load_batch(LK& K, const Seg* S, const u8* wb, u32 t, u32 t1, int lane, int layer) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, TB = 32 * (NCH * 16 + TL), TPB = TP<TY>::V;
    const u32 eb = S->eb, lgtpm = S->lgtpm;
#pragma unroll
    for (int b = 0; b < TPB; b++) {
        const u32 tt = t + b;
        if (tt < t1) {
            const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
            const u8* tp = wb + (u64)lt * TB + (eb ? (u64)((layer * 8 + j) & 63) * eb : 0);
#pragma unroll
            for (int k = 0; k < NCH; k++) K.R[b * NCH + k] = LDW((const uint4*)tp + k * 32 + lane);
            const u8* tq = tp + NCH * 512;
            if (TL == 2) K.ta[b] = LDW((const unsigned short*)tq + lane);
            if (TL == 4) K.ta[b] = LDW((const u32*)tq + lane);
            if (TL == 8) { const uint2 v = LDW((const uint2*)tq + lane); K.ta[b] = v.x; K.tb[b] = v.y; }
        }
    }
}

template <int TY, bool I8>
__device__ __forceinline__ void seg_run(LK& K, bool pre, const Seg* S, const u8* wb, u32 g0, u32 g1, const float* xa, float* y, int lane, int layer) {
    typedef F<TY> Fm;
    constexpr int NCH = Fm::NCH, NW = NCH * 4, TPB = TP<TY>::V;
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    const int U = S->U, lgU = S->lgU, tpj = U >= 32 ? U >> 5 : 1, span = U >= 32 ? 32 : U;
    const u32 eb = S->eb, rows = S->rows, lgtpm = S->lgtpm;
    const u32 t0 = g0 * tpj, t1 = g1 * tpj;
    float acc = 0.f;
    for (u32 t = t0; t < t1; t += TPB) {
        if (!(pre && t == t0)) load_batch<TY>(K, S, wb, t, t1, lane, layer);
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            const u32 tt = t + b;
            if (tt >= t1) break;
            u32 c[NW];
#pragma unroll
            for (int k = 0; k < NCH; k++) { const uint4 v = K.R[b * NCH + k]; c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w; }
            const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
            const int it = lt & (tpj - 1);
            const int uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
            const float* xv = xa + (S->xoff >> 2) + (size_t)j * S->xw;
            if (I8) {
                const float* xsum = xv + (U * (Fm::UEL + XPAD) + 3) / 4;
                acc += unit_dot8<TY>(c, K.ta[b], K.tb[b], (const int*)((const char*)xv + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
            } else {
                const float* xsum = xv + U * (Fm::UEL + Fm::PAD);
                acc += unit_dot<TY>(c, K.ta[b], K.tb[b], xv + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
            }
            if (it == tpj - 1) {
                for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                const u32 row = U >= 32 ? lt / tpj : (lt << (5 - lgU)) + (lane >> lgU);
                if ((lane & (span - 1)) == 0 && row < rows) y[(size_t)j * rows + row] = acc;
                acc = 0.f;
            }
        }
    }
}

__device__ __forceinline__ void load_state(LK& K, const u8* wb, u32 t, u32 g1, int lane) {
#pragma unroll
    for (int b = 0; b < 8; b++) if (t + b < g1) K.R[b] = LDW((const uint4*)(wb + (u64)(t + b) * 512) + lane);
}
__device__ __forceinline__ void state_run(LK& K, bool pre, const Seg* S, u8* wb, u32 g0, u32 g1, int lane) {
    for (u32 t = g0; t < g1; t += 8) {
        if (!(pre && t == g0)) load_state(K, wb, t, g1, lane);
#pragma unroll
        for (int b = 0; b < 8; b++) {
            if (t + b >= g1) break;
            float4 v = make_float4(__uint_as_float(K.R[b].x), __uint_as_float(K.R[b].y), __uint_as_float(K.R[b].z), __uint_as_float(K.R[b].w));
            v.x = v.x * 0.5f + 0.25f; v.y = v.y * 0.5f + 0.25f; v.z = v.z * 0.5f + 0.25f; v.w = v.w * 0.5f + 0.25f;
            if (S->wr) *((float4*)(wb + (u64)(t + b) * 512) + lane) = v;
        }
    }
}

__device__ __forceinline__ float glue(float a, float b) {
    float t = a + 0.5f * b;
    if (!(fabsf(t) <= 1e30f)) t = 0.25f;
    return t * rsqrtf(1.f + t * t);
}

// x de um segmento em smem, a partir de src[0..sn): todos os threads do bloco, 8 sub-blocos de 32 em voo por warp
__device__ __forceinline__ void xbuild(const Seg* S, const float* src, u32 sn, float* xa, int wid, int lane, int mode) {
    constexpr int SBU = 8;
    const int ty = S->ty, cols = S->cols, U = S->U, nx = S->xw ? 8 : 1, nsb = cols >> 5, nsbt = nx * nsb;
    const int uel = ty == 0 ? 4 : ty == 8 ? 64 : 256, lguel = ty == 0 ? 2 : ty == 8 ? 6 : 8, pad = ty == 0 ? 0 : 4;
    const int nsbu = uel >= 32 ? uel >> 5 : 1, ds = 2 * nsbu + 1;
    const bool i8 = S->i8, kq = ty == 12 || ty == 13;
    const int lgc = 31 - __clz(cols);
    for (int s0 = wid; s0 < nsbt; s0 += NWARP * SBU) {
        float a[SBU], b[SBU];
#pragma unroll
        for (int u = 0; u < SBU; u++) {
            const int sbi = s0 + u * NWARP;
            a[u] = 0.f; b[u] = 0.f;
            if (sbi < nsbt) {
                const int jx = sbi / nsb, sb = sbi - jx * nsb, e = sb * 32 + lane;
                const u32 i0 = (u32)(((u64)((e + jx * 37) & (cols - 1)) * sn) >> lgc);
                if (mode & M_XNOLOAD) { a[u] = (float)i0 * 1e-3f; b[u] = 0.5f; } else { a[u] = __ldcg(src + i0); b[u] = __ldcg(src + (sn - 1 - i0)); }
            }
        }
#pragma unroll
        for (int u = 0; u < SBU; u++) {
            const int sbi = s0 + u * NWARP;
            if (sbi >= nsbt) break;
            const int jx = sbi / nsb, sb = sbi - jx * nsb, e = sb * 32 + lane;
            float* xv = xa + (S->xoff >> 2) + (size_t)jx * S->xw;
            const float v = glue(a[u], b[u]);
            if (mode & M_XNOQ) { xv[(e & 8191)] = v; } else if (i8) {
                const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v))));
                const float d = am / 127.f, id = d ? 1.f / d : 0.f;
                const int q = (int)roundf(v * id);
                const int qs = __reduce_add_sync(0xffffffffu, q);
                ((signed char*)xv)[(e >> lguel) * (uel + 16) + (e & (uel - 1))] = (signed char)q;
                if (lane == 0) { float* xsum = xv + (U * (uel + 16) + 3) / 4; const int uq = e >> lguel, ib = (e & (uel - 1)) >> 5; xsum[uq * ds + 2 * ib] = d; xsum[uq * ds + 2 * ib + 1] = d * (float)qs; }
            } else {
                xv[(e >> lguel) * (uel + pad) + (e & (uel - 1))] = v;
                if (kq) { float s = v; for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o); if (lane == 0) xv[U * (uel + pad) + sb] = s; }
            }
        }
    }
}

__device__ __forceinline__ void seg_of(const Hdr* H, int q, int& L, int& j, const Seg*& S) {
    L = q / SPL; j = q - L * SPL;
    S = &H->tmpl[L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0)][j];
}
__device__ __forceinline__ u8* seg_base(const Hdr* H, const Seg* S, int L) { return (u8*)(S->base == 0 ? H->lbase[L] : H->pool[S->base - 1]) + S->woff; }

// procura o proximo item nao vazio do warp em [q0, q1) e emite o primeiro lote; idsL = camada com top-k pronto
__device__ __forceinline__ void look(LK& K, const Hdr* H, u32 g, int q0, int q1, int idsL, int lane) {
    for (int q = q0; q < q1; q++) {
        int L, j; const Seg* S; seg_of(H, q, L, j, S);
        const u32 G = S->groups, r = H->rtab[q];
        const u32 g0 = (g * G + r) / NW_ALL, g1 = ((g + 1) * G + r) / NW_ALL;
        if (g0 == g1) continue;
        if (S->base && L != idsL) return;  // expert sem top-k: o warp tem trabalho aqui e nao pode guardar outro lote por cima
        const u8* wb = seg_base(H, S, L);
        if (S->kind == K_STATE) load_state(K, wb, g0, g1, lane);
        else {
            const int U = S->U, tpj = U >= 32 ? U >> 5 : 1; const u32 t0 = g0 * tpj, t1 = g1 * tpj;
            switch (S->ty) {
            case 0: load_batch<0>(K, S, wb, t0, t1, lane, L); break;
            case 8: load_batch<8>(K, S, wb, t0, t1, lane, L); break;
            case 12: load_batch<12>(K, S, wb, t0, t1, lane, L); break;
            case 13: load_batch<13>(K, S, wb, t0, t1, lane, L); break;
            case 14: load_batch<14>(K, S, wb, t0, t1, lane, L); break;
            case 23: load_batch<23>(K, S, wb, t0, t1, lane, L); break;
            }
        }
        K.q = q;
        return;
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) s2_run(Cfg C) {
    extern __shared__ __align__(16) u8 smem[];
    Hdr* H = (Hdr*)smem;
    int* ids = (int*)(smem + HDRB - 64);
    float* xa = (float*)(smem + HDRB);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, mode = C.mode;
    for (int i = tid; i < (HDRB - 64) / 4; i += 512) ((u32*)H)[i] = ((const u32*)C.hdr)[i];
    __syncthreads();
    const u32 g = wid * NSM + sm;
    const float* ybase = (const float*)H->ybase; const u32 yl = H->yl;
    auto lv_of = [&](int gl, int& L, int& lvl, int& type) { L = gl >= NLAY * NLV ? NLAY : gl / NLV; lvl = gl - L * NLV; type = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); };
    auto build_x = [&](int gl) {  // x de todos os segmentos do nivel gl
        int L, lvl, type; lv_of(gl, L, lvl, type);
        const Lv V = H->lv[type][lvl];
        if (!V.sn) return;
        const float* src = ybase + (size_t)(L + 1 - V.dL) * yl + V.soff;
        for (int j = V.s0; j < V.s0 + V.ns; j++) { const Seg* S = &H->tmpl[type][j]; if (S->kind == K_GEMV) xbuild(S, src, V.sn, xa, wid, lane, mode); }
    };
    if (!(mode & M_NOX)) build_x(C.lv0);
    __syncthreads();
    LK K; K.q = -1;
    int idsL = -1;
    const int qend = C.lv1 >= NGL ? NLAY * SPL + 3 : 0x7fffffff;  // limite do lookahead: fim do programa (o intervalo parcial nao usa lookahead)
    const int lookn = C.lv1 - C.lv0 < NGL ? 0 : C.lookn;
    const bool tl = (mode & M_TL) && tid == 0;
    u64* tlp = C.tl + (size_t)sm * NGL * 6;
    for (int gl = C.lv0; gl < C.lv1; gl++) {
        int L, lvl, type; lv_of(gl, L, lvl, type);
        const Lv V = H->lv[type][lvl];
        for (int j = V.s0; j < V.s0 + V.ns; j++) {
            const Seg* S = &H->tmpl[type][j];
            const int q = L * SPL + j;
            const u32 G = S->groups, r = H->rtab[q];
            const u32 g0 = (g * G + r) / NW_ALL, g1 = ((g + 1) * G + r) / NW_ALL;
            if (g0 == g1 || wid >= WPS) continue;
            const bool pre = K.q == q;
            if (!pre && K.q >= 0) { atomicCAS(C.err, 0, 5000 + gl); return; }  // invariante: o lote guardado e sempre o do proximo item
            u8* wb = seg_base(H, S, L);
            float* y = (float*)ybase + (size_t)(L + 1) * yl + S->yoff;
            if (S->kind == K_STATE) state_run(K, pre, S, wb, g0, g1, lane);
            else switch (S->ty * 2 + S->i8) {
                case 0: seg_run<0, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 16: seg_run<8, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 17: seg_run<8, true>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 24: seg_run<12, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 25: seg_run<12, true>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 26: seg_run<13, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 27: seg_run<13, true>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 28: seg_run<14, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 29: seg_run<14, true>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 46: seg_run<23, false>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
                case 47: seg_run<23, true>(K, pre, S, wb, g0, g1, xa, y, lane, L); break;
            }
            if (pre) K.q = -1;
        }
        if (gl == C.lv1 - 1) { if (tl) tlp[gl * 6] = gt(); break; }
        const int qn = L * SPL + V.s0 + V.ns;  // primeiro segmento do nivel seguinte
        if ((mode & M_EARLY) && K.q < 0 && lookn && wid < WPS) look(K, H, g, qn, min(qn + lookn, qend), idsL, lane);
        __syncthreads();  // o bloco terminou o nivel gl
        if (tl) tlp[gl * 6] = gt();
        if (tid == 0 && !(mode & M_NOBAR)) red_rel(C.ctr);
        if (tl) tlp[gl * 6 + 1] = gt();
        if (!(mode & M_EARLY) && K.q < 0 && lookn && wid < WPS) look(K, H, g, qn, min(qn + lookn, qend), idsL, lane);  // LATE
        if (tid == 0 && !(mode & M_NOBAR)) {
            const u32 target = (u32)(gl - C.lv0 + 1) * NSM;
            const long long t0 = clock64();
            while ((int)(ld_acq(C.ctr) - target) < 0) {
                if (*(volatile int*)C.err) break;
                if (clock64() - t0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1000 + gl); break; }
            }
        }
        if (tl) tlp[gl * 6 + 2] = gt();
        __syncthreads();
        if (*(volatile int*)C.err) return;
        if (lvl == 7 && type != 2) {  // top-8 dos 256 logits do router (custo real; os ponteiros dos experts ficam liberados)
            if (wid == 0 && !(mode & M_NOTOPK)) {
                const float* yp = ybase + (size_t)(L + 1) * yl + H->tmpl[type][8].yoff;
                float v[8]; int bi[8];
#pragma unroll
                for (int i = 0; i < 8; i++) { v[i] = (mode & M_TKNOLOAD) ? (float)((lane * 8 + i) * 37 % 101) : __ldcg(yp + lane * 8 + i); bi[i] = lane * 8 + i; if (!(fabsf(v[i]) <= 1e30f)) v[i] = -1e30f; }
                for (int rr = 0; rr < 8; rr++) {
                    float bv = v[0]; int bx = bi[0], bk = 0;
#pragma unroll
                    for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bx = bi[i]; bk = i; }
                    float mv = bv; int mi = bx;
                    for (int o = 16; o; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, mv, o); const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
                        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                    }
                    if (lane == 0) ids[rr] = mi;
                    if (mi == bx && bv == mv) {
#pragma unroll
                        for (int i = 0; i < 8; i++) if (i == bk) v[i] = -3e38f;
                    }
                }
            }
            __syncthreads();
            idsL = L;
        }
        if (!(mode & M_NOPOST) && K.q < 0 && lookn && wid < WPS) look(K, H, g, qn, min(qn + lookn, qend), idsL, lane);  // apos a barreira: cobre a montagem do x
        if (tl) tlp[gl * 6 + 3] = gt();
        if (!(mode & M_NOX)) build_x(gl + 1);
        if (tl) tlp[gl * 6 + 4] = gt();
        __syncthreads();
        if (tl) tlp[gl * 6 + 5] = gt();
    }
}

__global__ void fillpool(u8* p, u64 n, u32 seed) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n / 4; i += (u64)gridDim.x * blockDim.x) {
        u32 h = ((u32)i + seed) * 2654435761u ^ (u32)(i >> 32); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        ((u32*)p)[i] = h;
    }
}

// ---------------------------------------------------------------- host
struct FI { int uel, nch, tl, pad; };
static FI fi(int ty) { switch (ty) { case 0: return {4, 1, 0, 0}; case 8: return {64, 4, 4, 4}; case 12: return {256, 9, 0, 4}; case 13: return {256, 11, 0, 4}; case 14: return {256, 13, 2, 4}; default: return {256, 8, 8, 4}; } }
static int tile_bytes(int ty) { FI f = fi(ty); return 32 * (f.nch * 16 + f.tl); }
static int xwords(int ty, bool i8, int cols) {
    FI f = fi(ty); int U = cols / f.uel, nsb = f.uel / 32 > 0 ? f.uel / 32 : 1, ds = 2 * nsb + 1;
    return i8 ? ((U * (f.uel + 16) + 3) / 4 + U * ds + 3) / 4 * 4 : (U * (f.uel + f.pad) + cols / 32 + 3) / 4 * 4;
}
static int lg2(u32 v) { int l = 0; while ((1u << l) < v) l++; return l; }
struct Def { const char* name; int kind, ty, rows, cols, nmat, base, nx, wr; u64 sbytes; int lvl; };
enum { XM_I8 = 0, XM_MK = 1, XM_F32 = 2 };

int main(int argc, char** argv) {
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    if (nsm != NSM) { printf("compilado para %d SMs, ha %d\n", NSM, nsm); return 2; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("# S2: esteira com dependencias reais (403 niveis); %d SMs; livre %.2f GiB\n", nsm, fr / 1073741824.0);
    const Def gdn[SPL] = {
        {"hc_attn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0, 0}, {"hc_attn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 1},
        {"attn_qkv_gate", K_GEMV, 13, 12288, 2048, 1, 0, 1, 0, 0, 2}, {"ssm_beta_alpha", K_GEMV, 8, 64, 2048, 1, 0, 1, 0, 0, 2},
        {"gdn_state", K_STATE, 0, 0, 0, 1, 0, 1, 1, 2u << 20, 3}, {"ssm_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0, 4},
        {"hc_ffn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0, 5}, {"hc_ffn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 6},
        {"router", K_GEMV, 0, 256, 2048, 1, 0, 1, 0, 0, 7}, {"shexp_gate_up", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0, 7},
        {"exp_gate_up", K_GEMV, 23, 1024, 2048, 8, 1, 1, 0, 0, 8}, {"shexp_down", K_GEMV, 8, 2048, 512, 1, 0, 1, 0, 0, 9},
        {"exp_down", K_GEMV, 12, 2048, 512, 8, 2, 8, 0, 0, 9} };
    Def att[SPL]; memcpy(att, gdn, sizeof gdn);
    att[2] = {"attn_q", K_GEMV, 8, 8192, 2048, 1, 0, 1, 0, 0, 2}; att[3] = {"attn_kv", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0, 2};
    att[4] = {"attn_kvcache", K_STATE, 0, 0, 0, 1, 0, 1, 0, 65536, 3}; att[5] = {"attn_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0, 4};
    const Def head[3] = { {"head.hc_down", K_GEMV, 8, 256, 8192, 1, 0, 1, 0, 0, 0}, {"head.hc_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 1}, {"head.output", K_GEMV, 14, 248320, 2048, 1, 0, 1, 0, 0, 2} };
    const Def* defs[3] = {gdn, att, head}; const int nd[3] = {SPL, SPL, 3}; const int nlv[3] = {NLV, NLV, 3};
    const char* lvname[NLV] = {"hc_down", "hc_up", "qkv+ba", "estado", "ssm_out", "hc_down2", "hc_up2", "router+shgu", "exp_gate_up", "shdn+exp_dn"};

    u64 blob[3] = {0, 0, 0}, segb[3][SPL], woff[3][SPL]; u32 yl = 0, yoff[3][SPL], yrows[SPL];
    for (int j = 0; j < SPL; j++) { yrows[j] = 0; for (int t = 0; t < 2; t++) if (defs[t][j].kind == K_GEMV) yrows[j] = std::max(yrows[j], (u32)(defs[t][j].rows * defs[t][j].nmat)); }
    for (int t = 0; t < 3; t++) { u32 yo = 0; for (int j = 0; j < nd[t]; j++) {
        const Def& d = defs[t][j];
        u64 b = d.kind == K_STATE ? d.sbytes : (u64)d.rows * (d.cols / fi(d.ty).uel) / 32 * tile_bytes(d.ty);
        segb[t][j] = b; woff[t][j] = d.base ? 0 : blob[t]; if (!d.base) blob[t] += (b + 4095) & ~4095ull;
        yoff[t][j] = yo; yo += t < 2 ? yrows[j] : d.rows;
        if (t < 2) yl = std::max(yl, yo); } }
    const u64 eb[2] = {segb[0][10], segb[0][12]};
    u64 total = 3 * blob[0] + blob[1] + blob[2] + 64 * (eb[0] + eb[1]);
    const u64 ywords = (u64)(NLAY + 1) * yl + 248320 + 8192 + 256, ybytes = ywords * 4;
    if (fr < total + ybytes + (1700ull << 20)) { printf("memoria livre insuficiente\n"); return 2; }
    u8 *dset[4], *dhead, *dpool[2]; float* dy;
    for (int s = 0; s < 4; s++) { u64 n = blob[s == 3 ? 1 : 0]; CK(cudaMalloc(&dset[s], n)); fillpool<<<1024, 256>>>(dset[s], n, 1000 * (s + 1)); }
    CK(cudaMalloc(&dhead, blob[2])); fillpool<<<1024, 256>>>(dhead, blob[2], 7777);
    for (int p = 0; p < 2; p++) { CK(cudaMalloc(&dpool[p], 64 * eb[p])); fillpool<<<1024, 256>>>(dpool[p], 64 * eb[p], 31 + p); }
    CK(cudaMalloc(&dy, ybytes));
    Hdr* dh; u64* dtl; u32* dctr; int* derr;
    CK(cudaMalloc(&dh, HDRB)); CK(cudaMalloc(&dtl, (size_t)NSM * NGL * 6 * 8)); CK(cudaMalloc(&dctr, 4)); CK(cudaMalloc(&derr, 4));
    CK(cudaFuncSetAttribute(s2_run, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    std::vector<float> y0(yl); for (u32 i = 0; i < yl; i++) y0[i] = sinf(0.37f * i) * 0.8f + 0.1f;
    CK(cudaDeviceSynchronize());

    Hdr H; double rd_bytes = 0, wr_bytes = 0; double lvbytes[3][NLV];
    auto build = [&](int xm) {
        memset(&H, 0, sizeof H); rd_bytes = wr_bytes = 0;
        for (int L = 0; L < NLAY; L++) H.lbase[L] = (u64)dset[L & 3];
        H.lbase[NLAY] = (u64)dhead; H.pool[0] = (u64)dpool[0]; H.pool[1] = (u64)dpool[1]; H.ybase = (u64)dy; H.yl = yl;
        for (int t = 0; t < 3; t++) {
            u32 xo[NLV] = {0};
            for (int l = 0; l < NLV; l++) lvbytes[t][l] = 0;
            for (int j = 0; j < nd[t]; j++) {
                const Def& d = defs[t][j]; Seg& S = H.tmpl[t][j];
                S.woff = (u32)woff[t][j]; S.kind = d.kind; S.base = d.base; S.wr = d.wr; S.yoff = yoff[t][j]; S.rows = d.rows; S.lvl = d.lvl; S.cols = d.cols;
                Lv& V = H.lv[t][d.lvl]; if (!V.ns) V.s0 = j; V.ns++;
                lvbytes[t][d.lvl] += (double)segb[t][j] * d.nmat * (d.wr ? 2 : 1);
                if (d.kind == K_STATE) { S.groups = (u32)(d.sbytes / 512); continue; }
                FI f = fi(d.ty); int U = d.cols / f.uel, tpj = U >= 32 ? U / 32 : 1; u32 tpm = (u32)((u64)d.rows * U / 32);
                int xwf = xwords(d.ty, false, d.cols);
                bool i8 = d.ty != 0 && (xm == XM_I8 || (xm == XM_MK && !((d.ty == 8 || d.ty == 14) && d.nx <= 1 && xwf * 4 + 8192 <= 24576)));
                int xw = xwords(d.ty, i8, d.cols);
                S.ty = d.ty; S.i8 = i8; S.U = U; S.lgU = lg2(U); S.lgtpm = lg2(tpm); S.groups = d.nmat * tpm / tpj; S.eb = d.base ? (u32)eb[d.base - 1] : 0;
                S.xoff = xo[d.lvl]; S.xw = d.nx > 1 ? xw : 0; xo[d.lvl] += d.nx * xw * 4;
                if (xo[d.lvl] > XAREA) { printf("x nao cabe: %s\n", d.name); exit(1); }
            }
            // fonte do x de cada nivel: y do nivel anterior (o nivel de estado nao tem y: usa-se o anterior a ele)
            auto span = [&](int tt, int l, u32& off, u32& n) { const Lv& P = H.lv[tt][l]; off = yoff[tt][P.s0]; const Def& dl = defs[tt][P.s0 + P.ns - 1]; n = yoff[tt][P.s0 + P.ns - 1] + dl.rows * dl.nmat - off; };
            for (int l = 0; l < nlv[t]; l++) {
                Lv& V = H.lv[t][l];
                if (defs[t][V.s0].kind == K_STATE) { V.sn = 0; continue; }
                if (l == 0) { span(0, NLV - 1, V.soff, V.sn); V.dL = 1; }
                else { int p = l - 1; if (defs[t][H.lv[t][p].s0].kind == K_STATE) p--; span(t, p, V.soff, V.sn); V.dL = 0; }
            }
        }
        std::vector<double> pb(NW_ALL, 0.0);
        for (int L = 0; L <= NLAY; L++) { int t = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); for (int j = 0; j < nd[t]; j++) {
            const Seg& S = H.tmpl[t][j]; double gb = (double)segb[t][j] * defs[t][j].nmat / S.groups; if (S.wr) gb *= 2;
            rd_bytes += (double)segb[t][j] * defs[t][j].nmat; if (S.wr) wr_bytes += (double)segb[t][j];
            int best = 0; double bestv = 1e300;
            for (int k = 0; k < 41; k++) {
                u32 r = (u32)((u64)k * NW_ALL / 41); double mx = 0, mn = 1e300;
                for (u32 g = 0; g < NW_ALL; g++) { u32 c = ((g + 1) * S.groups + r) / NW_ALL - (g * S.groups + r) / NW_ALL; double v = pb[g] + c * gb; mx = std::max(mx, v); mn = std::min(mn, v); }
                if (mx - mn < bestv) { bestv = mx - mn; best = r; }
            }
            H.rtab[L * SPL + j] = (u16)best;
            for (u32 g = 0; g < NW_ALL; g++) pb[g] += (((g + 1) * S.groups + best) / NW_ALL - (g * S.groups + best) / NW_ALL) * gb;
        } }
        CK(cudaMemcpy(dh, &H, sizeof H, cudaMemcpyHostToDevice));
    };
    auto yreset = [&]() { CK(cudaMemset(dy, 0xFF, ybytes)); CK(cudaMemcpy(dy, y0.data(), (size_t)yl * 4, cudaMemcpyHostToDevice)); };
    cudaEvent_t ea, eb2; cudaEventCreate(&ea); cudaEventCreate(&eb2);
    auto one = [&](int mode, int lv0, int lv1, int lookn) -> double {
        Cfg C; C.hdr = dh; C.tl = dtl; C.ctr = dctr; C.err = derr; C.mode = mode; C.lv0 = lv0; C.lv1 = lv1; C.lookn = lookn;
        CK(cudaMemset(dctr, 0, 4));
        void* args[] = {&C};
        cudaEventRecord(ea);
        CK(cudaLaunchCooperativeKernel((void*)s2_run, dim3(NSM), dim3(512), args, SMEM, 0));
        cudaEventRecord(eb2); CK(cudaEventSynchronize(eb2));
        float ms; cudaEventElapsedTime(&ms, ea, eb2);
        int he; CK(cudaMemcpy(&he, derr, 4, cudaMemcpyDeviceToHost));
        if (he) { printf("TIMEOUT/erro %d (modo %d)\n", he, mode); CK(cudaMemset(derr, 0, 4)); return -1; }
        return ms;
    };
    CK(cudaMemset(derr, 0, 4));
    std::vector<u32> yref;
    auto snapshot = [&](std::vector<u32>& v) { v.resize(ywords); CK(cudaMemcpy(v.data(), dy, ybytes, cudaMemcpyDeviceToHost)); };
    printf("# WPS = %d warps de streaming por SM\n", WPS);
    printf("%-44s %9s %9s %8s %8s  %s\n", "variante", "ms(best)", "ms(med)", "GB/s", "%884", "y vs referencia");
    auto row = [&](const std::string& nm, int mode, int lookn, bool check) {
        std::vector<double> ts; std::string chk = "-";
        for (int r = 0; r < 9; r++) {
            if (check && r == 0) yreset();
            double t = one(mode, 0, NGL, lookn); if (t < 0) return;
            if (check && r == 0) { std::vector<u32> v; snapshot(v); size_t d = 0, unw = 0; for (size_t i = 0; i < ywords; i++) { if (v[i] != yref[i]) d++; if (v[i] == 0xFFFFFFFFu) unw++; }
                char b[96]; snprintf(b, 96, "%zu divergentes", d); chk = b; }
            ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        double by = rd_bytes + wr_bytes, b = ts[0], m = ts[ts.size() / 2];
        printf("%-44s %9.3f %9.3f %8.1f %7.1f%%  %s\n", nm.c_str(), b, m, by / (b * 1e-3) / 1e9, by / (b * 1e-3) / 884e9 * 100, chk.c_str()); fflush(stdout);
    };
    const char* xmn[3] = {"x int8", "x regra mk.rs", "x f32"};
    const bool quick = argc > 1 && !strcmp(argv[1], "quick"), tlonly = argc > 1 && !strcmp(argv[1], "tl");
    for (int xm = 0; xm < 3 && !tlonly; xm++) {
        build(xm);
        // referencia: um lancamento por nivel (a ordem entre niveis e garantida pelo stream)
        yreset();
        for (int l = 0; l < NGL; l++) if (one(0, l, l + 1, 0) < 0) return 1;
        snapshot(yref);
        size_t unw = 0; for (size_t i = (size_t)yl; i < ywords; i++) if (yref[i] == 0xFFFFFFFFu) unw++;
        printf("# --- %s: %.1f MiB lidos + %.1f MiB escritos por token (minimo a 884 GB/s: %.3f ms); referencia: %zu palavras de y nao escritas (lacunas do layout)\n", xmn[xm], rd_bytes / 1048576, wr_bytes / 1048576, (rd_bytes + wr_bytes) / 884e9 * 1e3, unw);
        row("barreira + x, lookahead LATE (6 seg)", 0, 6, true);
        row("  lookahead 13 seg", 0, 13, true);
        row("  lookahead 3 seg", 0, 3, true);
        row("  sem o lookahead pos-barreira", M_NOPOST, 6, true);
        row("  lookahead ANTES do arrive (EARLY)", M_EARLY, 6, true);
        row("  sem lookahead", 0, 0, true);
        row("[piso] sem poll da barreira (incorreto)", M_NOBAR, 6, false);
        row("[piso] sem montar x (incorreto)", M_NOX, 6, false);
        row("[piso] sem poll e sem x (incorreto)", M_NOBAR | M_NOX | M_NOTOPK, 6, false);
        if (quick) break;
    }
    // ---- linha do tempo por tipo de nivel (x int8), todos os SMs
    build(0);
    auto timeline = [&](const char* nm, int mode, int lookn) {
      one(mode | M_TL, 0, NGL, lookn); double t = one(mode | M_TL, 0, NGL, lookn);
      std::vector<u64> tl((size_t)NSM * NGL * 6); CK(cudaMemcpy(tl.data(), dtl, tl.size() * 8, cudaMemcpyDeviceToHost));
      auto T = [&](int sm, int gl, int k) { return (double)tl[((size_t)sm * NGL + gl) * 6 + k] * 1e-3; };
      // por nivel: inicio = max_sm s5[gl-1]; conta = media_sm(s0) - inicio; skew = max_sm(s0) - media; arrive = media(s1-s0);
      // mec = min_sm(s2) - max_sm(s0) (do ultimo bloco pronto ate o primeiro poll passar); psp = max(s2)-min(s2); pre = s3-s2; x = s4-s3; sy = max_sm(s5) - media(s4)
      double a[NLV][8] = {{0}}; int cnt[NLV] = {0};
      for (int gl = 1; gl < NLAY * NLV; gl++) { int lvl = gl % NLV; double st = 0, m0 = 0, x0 = 0, ar = 0, n2 = 1e300, x2 = 0, pre = 0, xb = 0, m4 = 0, x5 = 0;
          for (int s = 0; s < NSM; s++) { st = std::max(st, T(s, gl - 1, 5)); m0 += T(s, gl, 0) / NSM; x0 = std::max(x0, T(s, gl, 0)); ar += (T(s, gl, 1) - T(s, gl, 0)) / NSM; n2 = std::min(n2, T(s, gl, 2)); x2 = std::max(x2, T(s, gl, 2));
              pre += (T(s, gl, 3) - T(s, gl, 2)) / NSM; xb += (T(s, gl, 4) - T(s, gl, 3)) / NSM; m4 += T(s, gl, 4) / NSM; x5 = std::max(x5, T(s, gl, 5)); }
          double v[8] = {m0 - st, x0 - m0, ar, n2 - x0, x2 - n2, pre, xb, x5 - m4};
          for (int k = 0; k < 8; k++) a[lvl][k] += v[k]; cnt[lvl]++; }
      printf("# linha do tempo: %s (lancamento %.3f ms); us, media por nivel sobre as camadas, todos os SMs\n", nm, t);
      printf("# %-12s %7s %7s | %7s %7s %7s %7s %7s %7s %7s %7s | %7s\n", "nivel", "MiB", "a 884", "conta", "skew", "arrive", "mec", "pollsp", "pre-x", "x", "sync", "total");
      double sum[9] = {0};
      for (int l = 0; l < NLV; l++) { double mib = (3 * lvbytes[0][l] + lvbytes[1][l]) / 4 / 1048576, ideal = mib * 1048576 / 884e9 * 1e6, tot = 0;
          printf("# %-12s %7.2f %7.2f |", lvname[l], mib, ideal); sum[8] += ideal;
          for (int k = 0; k < 8; k++) { double v = a[l][k] / cnt[l]; if (k != 2) tot += v; sum[k] += v; printf(" %7.2f", v); }
          printf(" | %7.2f\n", tot); }
      printf("# %-12s %7s %7.2f |", "soma/camada", "", sum[8]); double tot = 0; for (int k = 0; k < 8; k++) { printf(" %7.2f", sum[k]); if (k != 2) tot += sum[k]; } printf(" | %7.2f\n", tot);
    };
    timeline("LATE 6 seg", 0, 6);
    timeline("sem lookahead", 0, 0);
    timeline("sem lookahead, top-k sem loads", M_TKNOLOAD, 0);
    timeline("sem lookahead, sem top-k", M_NOTOPK, 0);
    return 0;
}
