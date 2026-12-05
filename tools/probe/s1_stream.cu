// S1: motor de streaming ("esteira") para a cadeia real de 403 niveis por token, SEM sincronizacao entre niveis (gate 1).
//  - tamanhos e formatos reais por nivel (tabela do mk.rs::Mk::build): 40 camadas x 13 matrizes/segmentos + cabeca;
//  - conta real: unit_dot / unit_dot8 de gemv_fast.cuh sobre tiles lane-major, x em smem, y gravado na memoria global;
//  - 1 bloco por SM, 16 warps, todos leem pesos direto em registradores (ld.global.nc), sem anel;
//  - a fatia de cada warp em cada segmento sai de cut(g) = (g*G + r)/NW: r (por segmento, escolhido no host) roda os
//    grupos fracionarios entre os warps, de modo que o prefixo de BYTES de cada warp fique balanceado em todo o token:
//    nenhum warp fica ocioso num nivel pequeno, ele simplesmente segue para o trabalho dele no nivel seguinte.
// Variantes: MAP (como g se mapeia em SM/warp e se ha rotacao), modo de x (int8/f32), NOCOMP (so transporte), NODRAM (so conta).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include "gemv_fast.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64;
typedef unsigned short u16;

#define NSM 82
#define NWARP 16
#define NW_ALL (NSM * NWARP)
#define NLAY 40
#define SPL 13                      // segmentos por camada
#define XAREA 36864                 // bytes de x na smem
#define HDRB 4096
#define SMEM (HDRB + XAREA + 24576)  // > 50 KiB: um bloco por SM
#ifndef LDW
#define LDW __ldcs
#endif
enum { K_GEMV = 0, K_STATE = 1 };
enum { M_MAPSM = 1, M_NOROT = 2, M_NOCOMP = 4, M_NODRAM = 8, M_TL = 16 };

struct Seg { u32 woff, groups, eb, rows, yoff, xoff; u16 U, xw; u8 ty, i8, kind, lgU, lgtpm, base, wr, pad[5]; };  // 40 B
static_assert(sizeof(Seg) == 40, "Seg");
struct Hdr { Seg tmpl[3][SPL]; u16 rtab[(NLAY + 1) * SPL]; u64 lbase[NLAY + 1]; u64 pool[2]; u64 ybase; u32 yl, pad; };
static_assert(sizeof(Hdr) <= HDRB, "Hdr");
struct Cfg { const Hdr* hdr; u64* tl; u64* tlw; u32* sink; int mode, ntok; };

__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }

template <int TY, bool I8>
__device__ __forceinline__ void seg_run(const Seg* S, const u8* wb, u32 g0, u32 g1, const float* xa, float* y, int lane, int layer, int mode, u32& sink) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL);
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    constexpr int TPB = TY == 0 ? 16 : TY == 8 ? 4 : TY == 23 ? 2 : 1;  // tiles carregados juntos (<= 68 registradores)
    const int U = S->U, lgU = S->lgU, tpj = U >= 32 ? U >> 5 : 1, span = U >= 32 ? 32 : U;
    const u32 eb = S->eb, rows = S->rows, lgtpm = S->lgtpm;
    const u32 t0 = g0 * tpj, t1 = g1 * tpj;
    const bool nodram = mode & M_NODRAM, nocomp = mode & M_NOCOMP;
    float acc = 0.f;
    for (u32 t = t0; t < t1; t += TPB) {
        u32 c[TPB][NW], ta[TPB], tb[TPB];
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            const u32 tt = t + b;
            ta[b] = 0; tb[b] = 0;
#pragma unroll
            for (int k = 0; k < NW; k++) c[b][k] = 0;
            if (tt < t1) {
                const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
                u64 off = (u64)lt * TB + (eb ? (u64)((layer * 8 + j) & 63) * eb : 0);
                if (nodram) off = (off & 0xFFFFFull) / 512 * 512;
                const u8* tp = wb + off;
#pragma unroll
                for (int k = 0; k < NCH; k++) { const uint4 v = LDW((const uint4*)tp + k * 32 + lane); c[b][4 * k] = v.x; c[b][4 * k + 1] = v.y; c[b][4 * k + 2] = v.z; c[b][4 * k + 3] = v.w; }
                const u8* tq = tp + NCH * 512;
                if (TL == 2) ta[b] = LDW((const unsigned short*)tq + lane);
                if (TL == 4) ta[b] = LDW((const u32*)tq + lane);
                if (TL == 8) { const uint2 v = LDW((const uint2*)tq + lane); ta[b] = v.x; tb[b] = v.y; }
            }
        }
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            const u32 tt = t + b;
            if (tt >= t1) break;
            if (nocomp) {
#pragma unroll
                for (int k = 0; k < NW; k++) sink ^= c[b][k];
                sink ^= ta[b] ^ tb[b];
                continue;
            }
            const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
            const int it = lt & (tpj - 1);
            const int uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
            const float* xv = xa + (S->xoff >> 2) + (size_t)j * S->xw;
            if (I8) {
                const float* xsum = xv + (U * (Fm::UEL + XPAD) + 3) / 4;
                acc += unit_dot8<TY>(c[b], ta[b], tb[b], (const int*)((const char*)xv + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
            } else {
                const float* xsum = xv + U * (Fm::UEL + Fm::PAD);
                acc += unit_dot<TY>(c[b], ta[b], tb[b], xv + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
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

// estado (GDN S / cache KV): le chunks de 512 B, faz uma conta trivial e (wr) grava de volta
__device__ __forceinline__ void state_run(const Seg* S, u8* wb, u32 g0, u32 g1, int lane, int mode, u32& sink) {
    for (u32 t = g0; t < g1; t += 8) {
        float4 r[8];
#pragma unroll
        for (int b = 0; b < 8; b++) { r[b] = make_float4(0.f, 0.f, 0.f, 0.f); if (t + b < g1) r[b] = LDW((const float4*)(wb + (u64)(t + b) * 512) + lane); }
#pragma unroll
        for (int b = 0; b < 8; b++) {
            if (t + b >= g1) break;
            float4 v = r[b];
            v.x = v.x * 0.5f + 0.25f; v.y = v.y * 0.5f + 0.25f; v.z = v.z * 0.5f + 0.25f; v.w = v.w * 0.5f + 0.25f;
            sink ^= __float_as_uint(v.x);
            if (S->wr) *((float4*)(wb + (u64)(t + b) * 512) + lane) = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) s1_run(Cfg C) {
    extern __shared__ __align__(16) u8 smem[];
    Hdr* H = (Hdr*)smem;
    float* xa = (float*)(smem + HDRB);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, mode = C.mode;
    for (int i = tid; i < HDRB / 4; i += 512) ((u32*)H)[i] = ((const u32*)C.hdr)[i];
    for (int i = tid; i < XAREA / 4; i += 512) {  // x sintetico: floats em [-1,1); a visao int8 le os mesmos bytes
        u32 h = (u32)i * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        xa[i] = ((int)(h >> 9) - 4194304) * (1.f / 4194304.f);
    }
    __syncthreads();
    const u32 g = (mode & M_MAPSM) ? sm * NWARP + wid : wid * NSM + sm;
    u32 sink = 0;
    for (int tok = 0; tok < C.ntok; tok++) {
        for (int L = 0; L <= NLAY; L++) {
            const int type = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0), ns = L == NLAY ? 3 : SPL;
            if ((mode & M_TL) && tid == 0 && tok == 0) C.tl[sm * 64 + L] = gt();
            for (int j = 0; j < ns; j++) {
                const Seg* S = &H->tmpl[type][j];
                const u32 G = S->groups, r = (mode & M_NOROT) ? 0 : H->rtab[L * SPL + j];
                const u32 g0 = (g * G + r) / NW_ALL, g1 = ((g + 1) * G + r) / NW_ALL;
                if (g0 == g1) continue;
                u8* wb = (u8*)(S->base == 0 ? H->lbase[L] : H->pool[S->base - 1]) + S->woff;
                float* y = (float*)H->ybase + (size_t)L * H->yl + S->yoff;
                if (S->kind == K_STATE) { state_run(S, wb, g0, g1, lane, mode, sink); continue; }
                switch (S->ty * 2 + S->i8) {
                case 0: seg_run<0, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 16: seg_run<8, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 17: seg_run<8, true>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 24: seg_run<12, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 25: seg_run<12, true>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 26: seg_run<13, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 27: seg_run<13, true>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 28: seg_run<14, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 29: seg_run<14, true>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 46: seg_run<23, false>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                case 47: seg_run<23, true>(S, wb, g0, g1, xa, y, lane, L, mode, sink); break;
                }
            }
        }
        if ((mode & M_TL) && lane == 0 && tok == 0) { if (tid == 0) C.tl[sm * 64 + NLAY + 1] = gt(); C.tlw[sm * NWARP + wid] = gt(); }
    }
    if (lane == 0) C.sink[sm * NWARP + wid] = sink;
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
struct Def { const char* name; int kind, ty, rows, cols, nmat, base, nx, wr; u64 sbytes; };
enum { XM_I8 = 0, XM_MK = 1, XM_F32 = 2 };

int main(int argc, char** argv) {
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    if (nsm != NSM) { printf("compilado para %d SMs, ha %d\n", NSM, nsm); return 2; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("# S1: esteira sem sync; %d SMs; livre %.2f GiB\n", nsm, fr / 1073741824.0);
    const Def gdn[SPL] = {
        {"hc_attn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0}, {"hc_attn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0},
        {"attn_qkv_gate", K_GEMV, 13, 12288, 2048, 1, 0, 1, 0, 0}, {"ssm_beta_alpha", K_GEMV, 8, 64, 2048, 1, 0, 1, 0, 0},
        {"gdn_state", K_STATE, 0, 0, 0, 1, 0, 1, 1, 2u << 20}, {"ssm_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0},
        {"hc_ffn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0}, {"hc_ffn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0},
        {"router", K_GEMV, 0, 256, 2048, 1, 0, 1, 0, 0}, {"shexp_gate_up", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0},
        {"exp_gate_up", K_GEMV, 23, 1024, 2048, 8, 1, 1, 0, 0}, {"shexp_down", K_GEMV, 8, 2048, 512, 1, 0, 1, 0, 0},
        {"exp_down", K_GEMV, 12, 2048, 512, 8, 2, 8, 0, 0} };
    Def att[SPL]; memcpy(att, gdn, sizeof gdn);
    att[2] = {"attn_q", K_GEMV, 8, 8192, 2048, 1, 0, 1, 0, 0}; att[3] = {"attn_kv", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0};
    att[4] = {"attn_kvcache", K_STATE, 0, 0, 0, 1, 0, 1, 0, 65536}; att[5] = {"attn_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0};
    const Def head[3] = { {"head.hc_down", K_GEMV, 8, 256, 8192, 1, 0, 1, 0, 0}, {"head.hc_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0}, {"head.output", K_GEMV, 14, 248320, 2048, 1, 0, 1, 0, 0} };
    const Def* defs[3] = {gdn, att, head}; const int nd[3] = {SPL, SPL, 3};

    // ---- memoria: 4 conjuntos de camada (3 gdn + 1 attn), cabeca, pools de experts (64 de cada)
    u64 blob[3] = {0, 0, 0}, segb[3][SPL], woff[3][SPL]; u32 yl = 0, yoff[3][SPL];
    for (int t = 0; t < 3; t++) { u32 yo = 0; for (int j = 0; j < nd[t]; j++) {
        const Def& d = defs[t][j];
        u64 b = d.kind == K_STATE ? d.sbytes : (u64)d.rows * (d.cols / fi(d.ty).uel) / 32 * tile_bytes(d.ty);
        segb[t][j] = b; woff[t][j] = d.base ? 0 : blob[t]; if (!d.base) blob[t] += (b + 4095) & ~4095ull;
        yoff[t][j] = yo; if (d.kind == K_GEMV) yo += d.rows * d.nmat;
        if (t < 2) yl = std::max(yl, yo); } }
    const u64 eb[2] = {segb[0][10], segb[0][12]};
    u64 total = 3 * blob[0] + blob[1] + blob[2] + 64 * (eb[0] + eb[1]);
    const u64 ybytes = ((u64)(NLAY + 1) * yl + 248320 + 8192 + 256) * 4;
    printf("# pesos sinteticos: %.1f MiB (camada gdn %.2f, attn %.2f, cabeca %.1f, pools %.1f); y %.1f MiB\n", total / 1048576.0, blob[0] / 1048576.0, blob[1] / 1048576.0, blob[2] / 1048576.0, 64 * (eb[0] + eb[1]) / 1048576.0, ybytes / 1048576.0);
    if (fr < total + ybytes + (1700ull << 20)) { printf("memoria livre insuficiente\n"); return 2; }
    u8 *dset[4], *dhead, *dpool[2]; float* dy;
    for (int s = 0; s < 4; s++) { u64 n = blob[s == 3 ? 1 : 0]; CK(cudaMalloc(&dset[s], n)); fillpool<<<1024, 256>>>(dset[s], n, 1000 * (s + 1)); }
    CK(cudaMalloc(&dhead, blob[2])); fillpool<<<1024, 256>>>(dhead, blob[2], 7777);
    for (int p = 0; p < 2; p++) { CK(cudaMalloc(&dpool[p], 64 * eb[p])); fillpool<<<1024, 256>>>(dpool[p], 64 * eb[p], 31 + p); }
    CK(cudaMalloc(&dy, ybytes));
    Hdr* dh; u64 *dtl, *dtlw; u32* dsink;
    CK(cudaMalloc(&dh, HDRB)); CK(cudaMalloc(&dtl, NSM * 64 * 8)); CK(cudaMalloc(&dtlw, NW_ALL * 8)); CK(cudaMalloc(&dsink, NW_ALL * 4));
    CK(cudaFuncSetAttribute(s1_run, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    CK(cudaDeviceSynchronize());

    // ---- cabecalho por modo de x; devolve bytes por token (leitura, escrita)
    Hdr H; double rd_bytes = 0, wr_bytes = 0;
    auto build = [&](int xm, int rot) {
        memset(&H, 0, sizeof H); rd_bytes = wr_bytes = 0;
        for (int L = 0; L < NLAY; L++) H.lbase[L] = (u64)dset[L & 3];
        H.lbase[NLAY] = (u64)dhead; H.pool[0] = (u64)dpool[0]; H.pool[1] = (u64)dpool[1]; H.ybase = (u64)dy; H.yl = yl;
        for (int t = 0; t < 3; t++) for (int j = 0; j < nd[t]; j++) {
            const Def& d = defs[t][j]; Seg& S = H.tmpl[t][j];
            S.woff = (u32)woff[t][j]; S.kind = d.kind; S.base = d.base; S.wr = d.wr; S.yoff = yoff[t][j]; S.rows = d.rows;
            if (d.kind == K_STATE) { S.groups = (u32)(d.sbytes / 512); continue; }
            FI f = fi(d.ty); int U = d.cols / f.uel, tpj = U >= 32 ? U / 32 : 1; u32 tpm = (u32)((u64)d.rows * U / 32);
            int xwf = xwords(d.ty, false, d.cols);
            bool i8 = d.ty != 0 && (xm == XM_I8 || (xm == XM_MK && !((d.ty == 8 || d.ty == 14) && d.nx <= 1 && xwf * 4 + 8192 <= 24576)));
            int xw = xwords(d.ty, i8, d.cols);
            if (d.nx * xw * 4 > XAREA) { printf("x nao cabe: %s\n", d.name); exit(1); }
            S.ty = d.ty; S.i8 = i8; S.U = U; S.lgU = lg2(U); S.lgtpm = lg2(tpm); S.groups = d.nmat * tpm / tpj; S.eb = d.base ? (u32)eb[d.base - 1] : 0;
            S.xoff = 0; S.xw = d.nx > 1 ? xw : 0;
            if (d.base && (1u << S.lgtpm) != tpm) { printf("tpm nao e potencia de 2\n"); exit(1); }
        }
        // rotacao por segmento: minimiza o desbalanceamento do prefixo de bytes por warp
        std::vector<double> pb(NW_ALL, 0.0); double worst = 0;
        for (int L = 0; L <= NLAY; L++) { int t = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); for (int j = 0; j < nd[t]; j++) {
            const Seg& S = H.tmpl[t][j]; double gb = (double)segb[t][j] * defs[t][j].nmat / S.groups; if (defs[t][j].kind == K_STATE && S.wr) gb *= 2;
            rd_bytes += (double)segb[t][j] * defs[t][j].nmat; if (S.wr) wr_bytes += (double)segb[t][j];
            int best = 0; double bestv = 1e300;
            for (int k = 0; k < (rot ? 41 : 1); k++) {
                u32 r = (u32)((u64)k * NW_ALL / 41); double mx = 0, mn = 1e300;
                for (u32 g = 0; g < NW_ALL; g++) { u32 c = ((g + 1) * S.groups + r) / NW_ALL - (g * S.groups + r) / NW_ALL; double v = pb[g] + c * gb; mx = std::max(mx, v); mn = std::min(mn, v); }
                if (mx - mn < bestv) { bestv = mx - mn; best = r; }
            }
            H.rtab[L * SPL + j] = (u16)best;
            for (u32 g = 0; g < NW_ALL; g++) pb[g] += (((g + 1) * S.groups + best) / NW_ALL - (g * S.groups + best) / NW_ALL) * gb;
            worst = std::max(worst, bestv);
        } }
        double mx = *std::max_element(pb.begin(), pb.end()), mn = *std::min_element(pb.begin(), pb.end());
        CK(cudaMemcpy(dh, &H, sizeof H, cudaMemcpyHostToDevice));
        return std::make_pair(worst, mx - mn);
    };

    auto launch = [&](int mode, int ntok, int reps, double& best, double& med) {
        Cfg C; C.hdr = dh; C.tl = dtl; C.tlw = dtlw; C.sink = dsink; C.mode = mode; C.ntok = ntok;
        std::vector<double> ts; cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int r = 0; r < reps; r++) {
            void* args[] = {&C};
            cudaEventRecord(a);
            CK(cudaLaunchCooperativeKernel((void*)s1_run, dim3(NSM), dim3(512), args, SMEM, 0));
            cudaEventRecord(b); CK(cudaEventSynchronize(b));
            float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms / ntok);
        }
        std::sort(ts.begin(), ts.end()); best = ts[0]; med = ts[ts.size() / 2];
    };
    std::vector<u32> yref;
    auto ycheck = [&](const char* nm) {
        std::vector<u32> yh(ybytes / 4); CK(cudaMemcpy(yh.data(), dy, ybytes, cudaMemcpyDeviceToHost));
        size_t unw = 0, diff = 0;
        // posicoes validas: todas as camadas ate yl do tipo, e a cabeca
        for (int L = 0; L <= NLAY; L++) { int t = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); u32 n = 0; for (int j = 0; j < nd[t]; j++) if (defs[t][j].kind == K_GEMV) n += defs[t][j].rows * defs[t][j].nmat;
            for (u32 i = 0; i < n; i++) { u32 v = yh[(size_t)L * yl + i]; if (v == 0xFFFFFFFFu) unw++; if (!yref.empty() && v != yref[(size_t)L * yl + i]) diff++; } }
        if (yref.empty()) yref = yh;
        printf("# corretude %-18s: nao escritos %zu, divergentes da referencia (bit a bit) %zu\n", nm, unw, diff);
    };
    const char* xmn[3] = {"x int8", "x regra mk.rs", "x f32"};
    const char* which = argc > 1 ? argv[1] : "all";
    printf("%-34s %9s %9s %8s %8s %8s\n", "variante", "ms(best)", "ms(med)", "GB/s", "%884", "%884med");
    auto row = [&](const std::string& nm, int mode, int ntok, bool check) {
        if (check) CK(cudaMemset(dy, 0xFF, ybytes));
        double b, m; launch(mode, ntok, 9, b, m);
        double by = rd_bytes + wr_bytes;
        printf("%-34s %9.3f %9.3f %8.1f %7.1f%% %7.1f%%\n", nm.c_str(), b, m, by / (b * 1e-3) / 1e9, by / (b * 1e-3) / 884e9 * 100, by / (m * 1e-3) / 884e9 * 100); fflush(stdout);
        if (check) ycheck(nm.c_str());
    };
    for (int xm = 0; xm < 3; xm++) {
        auto bal = build(xm, 1);
        printf("# --- %s: %.1f MiB lidos + %.1f MiB escritos por token (minimo a 884 GB/s: %.3f ms); desbalanceamento de prefixo max %.1f KB, final %.1f KB\n", xmn[xm], rd_bytes / 1048576, wr_bytes / 1048576, (rd_bytes + wr_bytes) / 884e9 * 1e3, bal.first / 1024, bal.second / 1024);
        yref.clear();
        row(std::string("esteira (rot, g=wid*NSM+sm)"), 0, 1, true);
        row(std::string("  idem, 4 tokens/lancamento"), 0, 4, false);
        row(std::string("sem rotacao (g=wid*NSM+sm)"), M_NOROT, 1, true);
        row(std::string("sem rotacao, g=sm*16+wid"), M_NOROT | M_MAPSM, 1, true);
        row(std::string("rot, g=sm*16+wid"), M_MAPSM, 1, true);
        row(std::string("so transporte (NOCOMP)"), M_NOCOMP, 1, false);
        row(std::string("so conta (NODRAM, 1 MiB)"), M_NODRAM, 1, false);
        if (!strcmp(which, "quick")) break;
    }
    // ---- linha do tempo (x int8, esteira)
    build(0, 1);
    { double b, m; launch(M_TL, 1, 3, b, m);
      std::vector<u64> tl(NSM * 64), tw(NW_ALL); CK(cudaMemcpy(tl.data(), dtl, NSM * 64 * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(tw.data(), dtlw, NW_ALL * 8, cudaMemcpyDeviceToHost));
      u64 t0 = ~0ull; for (int s = 0; s < NSM; s++) t0 = std::min(t0, tl[s * 64]);
      u64 st_mx = 0; for (int s = 0; s < NSM; s++) st_mx = std::max(st_mx, tl[s * 64] - t0);
      u64 e_mn = ~0ull, e_mx = 0; for (u32 g = 0; g < NW_ALL; g++) { e_mn = std::min(e_mn, tw[g] - t0); e_mx = std::max(e_mx, tw[g] - t0); }
      printf("# linha do tempo (us): inicio dos SMs espalhado em %.1f; fim dos warps entre %.1f e %.1f (lancamento %.1f)\n", st_mx / 1e3, e_mn / 1e3, e_mx / 1e3, b * 1e3);
      printf("# warp 0 do SM 0, inicio de cada camada (us):");
      for (int L = 0; L <= NLAY + 1; L += 4) printf(" %d:%.0f", L, (tl[L] - t0) / 1e3);
      printf("\n"); }
    return 0;
}
