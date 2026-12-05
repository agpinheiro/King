// S4: motor desacoplado. Por SM: NL warps carregadores (no joelho da DRAM, S3) enchem um anel de 64 KB em smem com
//  cp.async; NC warps consumidores fazem a conta (dequant + dot real) a partir do anel; 1 warp mestre faz a sincronia.
//  A cadeia e a real (403 niveis, tamanhos/formatos do Mk::build). Dependencias reais:
//   - x do nivel l+1 = cola(y do nivel l), montado UMA vez: cada SM monta 1/82 dos sub-blocos numa imagem global
//     (depois da barreira 1 = y do nivel completo), barreira 2, e cada mestre copia a imagem para a smem do seu SM;
//   - top-8 do router escolhe de verdade os experts (o carregador so busca os experts depois do top-k da camada);
//   - o nivel de estado depende do x (32 valores do y anterior) e alimenta o nivel seguinte pelo seu y.
//  O carregador nunca espera a sincronia (so anel cheio ou experts sem top-k); o consumidor espera x e dado.
//  Corretude: y bit a bit igual ao de uma referencia com um lancamento por nivel.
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
#ifndef NL
#define NL 4            // carregadores por SM
#endif
#define MW NL           // warp mestre
#define NC (15 - NL)    // consumidores
#ifndef LB
#define LB 8            // chunks de 512 B em voo por carregador antes de esperar
#endif
#ifndef EARLY
#define EARLY 0         // 1: o item sai do anel quando o tile esta em registradores (o anel vira so pre-carga); 0 = S4 (os 11 itens em curso seguram o anel)
#endif
#define FREE 0xFFFFFFFFu  // fp[c] de um consumidor que nao segura nada no anel
#ifndef XLOC
#define XLOC 0          // niveis com ate XLOC sub-blocos de x: montagem local em cada SM
#endif
#define NLAY 40
#define SPL 13
#ifndef FUSE
#define FUSE 9          // sincronias de x por camada: 10 = S4; 9 = exp_gate_up usa o x do router (mesmo f no forward);
#endif                  //  7 = teto emulado da fusao split-K (ssm_out e os down usam o x do nivel, sem parciais nem desbalanceamento)
#define NLV FUSE
#define RLV (FUSE == 7 ? 6 : 7)   // nivel do router
#define NGL (NLAY * NLV + 3)
#define NQ (NLAY * SPL + 3)
#define XAREA (FUSE == 7 ? 22528 : 20480)
#define HDRB 4096
#define CTLB 256
#define RING 65536
#define RMASK (RING - 1)
#define TLB ((NGL * 24 + 63) & ~63)       // carimbos do mestre em smem (u32 ns), despejados no fim
#define SMEM (HDRB + XAREA + RING + TLB)
static_assert(SMEM <= 101376, "smem");
#define TIMEOUT_CYC 700000000ll
enum { K_GEMV = 0, K_STATE = 1 };
enum { M_NOSYNC = 1, M_ST = 4, M_TL = 8, M_NOSEL = 16, M_NOLOAD = 32, M_NOCOMP = 64, M_LSYNC = 128, M_NOB2 = 256, M_NOX = 512 };  // pisos (incorretos): M_NOB2 pula a barreira 2; M_NOX pula montagem + barreira 2 + copia (sobra 1 barreira por nivel);  // M_LSYNC: carregadores nao passam do nivel liberado (motor sincrono por nivel, sem pre-carga)
//  // M_TL: carimbos do mestre; M_ST: tempos de espera (perturba)

struct Seg { u32 woff, groups, eb, rows, yoff, xoff, cols, gb; u16 U, xw; u8 ty, i8, kind, lgU, lgtpm, base, wr, lvl; u32 pad; };
static_assert(sizeof(Seg) == 48, "Seg");
struct Lv { u32 soff, sn; u16 xb, nsb; u8 s0, ns, dL, pad; };  // fonte do x do nivel: y[slot(L - dL)] + soff, sn valores; xb = chunks de 512 B do x, nsb = sub-blocos de 32 do nivel
struct Hdr { Seg tmpl[3][SPL]; Lv lv[3][NLV]; u16 rtab[NQ + 1]; u64 lbase[NLAY + 1]; u64 pool[2]; u64 ybase; u64 ximg; u32 yl, pad; };
static_assert(sizeof(Hdr) <= HDRB - CTLB, "Hdr");
// je = epoca da copia do x em curso (gl + 1); jdone[c] = ultima epoca que o consumidor c copiou
struct Ctl { volatile u32 lp[4 + NL]; volatile u32 fp[12]; volatile u32 cq[12]; volatile int xlv, idsL, dead; u32 claim; volatile u32 fpos; volatile u32 je; volatile u32 jdone[12]; int ids[8]; };
static_assert(sizeof(Ctl) <= CTLB, "Ctl");
struct Cfg { const Hdr* hdr; u32* tl; u64* st; u32* ctr; int* err; int mode, lv0, lv1, sleep; };

#define VOL(x) (x)
__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// espera ocupada com sono curto; aborta o bloco (dead) por erro global ou timeout. `acc` (ns) so e medido com M_TL.
#define WAIT(cond, code, acc) do { if (!(cond)) { const long long c0_ = clock64(); const u64 t0_ = st ? gt() : 0; int it_ = 0; \
    while (!(cond)) { if (VOL(ctl->dead)) return; if ((++it_ & 1023) == 0 && clock64() - c0_ > TIMEOUT_CYC) { atomicCAS(C.err, 0, code); if (lane == 0) VOL(ctl->dead) = 1; return; } \
        if (C.sleep) __nanosleep(C.sleep); } \
    if (st) acc += gt() - t0_; } } while (0)

__device__ __forceinline__ void seg_of(const Hdr* H, int q, int& L, int& j, const Seg*& S) {
    L = q / SPL; j = q - L * SPL;
    S = &H->tmpl[L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0)][j];
}
__device__ __forceinline__ u8* seg_base(const Hdr* H, const Seg* S, int L) { return (u8*)(S->base == 0 ? H->lbase[L] : H->pool[S->base - 1]) + S->woff; }
__device__ __forceinline__ void slice(const Hdr* H, const Seg* S, int q, int sm, u32& g0, u32& n) {
    const u32 G = S->groups, r = H->rtab[q];
    g0 = ((u32)sm * G + r) / NSM; n = ((u32)(sm + 1) * G + r) / NSM - g0;
}

// ---- carregador: um grupo (tpj tiles) para o anel
template <int TY>
__device__ __forceinline__ void load_grp(u8* ring, u32 p, const Seg* S, const u8* wb, u32 grp, int lane, const int* ids) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, TB = 32 * (NCH * 16 + TL);
    const int U = S->U, tpj = U >= 32 ? U >> 5 : 1;
    const u32 eb = S->eb, lgtpm = S->lgtpm;
    int cnt = 0;
    for (int it = 0; it < tpj; it++) {
        const u32 tt = grp * tpj + it;
        const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
        const u8* tp = wb + (u64)lt * TB + (eb ? (u64)(ids[j] & 63) * eb : 0);
        const u32 pt = p + it * TB;
#pragma unroll
        for (int k = 0; k < NCH; k++) cp16(ring + ((pt + k * 512 + lane * 16) & RMASK), tp + k * 512 + lane * 16);
        const u8* tq = tp + NCH * 512; const u32 pq = pt + NCH * 512;
        if (TL == 2) { const unsigned short v = __ldcs((const unsigned short*)tq + lane); *(unsigned short*)(ring + ((pq + lane * 2) & RMASK)) = v; }
        if (TL == 4) cp4(ring + ((pq + lane * 4) & RMASK), tq + lane * 4);
        if (TL == 8) cp8(ring + ((pq + lane * 8) & RMASK), tq + lane * 8);
        cnt += NCH;
        if (cnt >= LB) { cp_wait(); cnt = 0; }
    }
    if (cnt) cp_wait();
}
__device__ __forceinline__ void load_state(u8* ring, u32 p, const u8* wb, u32 grp, int lane) {
#pragma unroll
    for (int b = 0; b < 8; b++) cp16(ring + ((p + b * 512 + lane * 16) & RMASK), wb + (u64)grp * 4096 + b * 512 + lane * 16);
    cp_wait();
}

// ---- consumidor: um grupo a partir do anel
template <int TY, bool I8>
__device__ __forceinline__ void grp_run(const u8* ring, u32 p, const Seg* S, u32 grp, const float* xa, float* y, int lane, volatile u32* fpp) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL);
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    const int U = S->U, lgU = S->lgU, tpj = U >= 32 ? U >> 5 : 1, span = U >= 32 ? 32 : U;
    const u32 eb = S->eb, rows = S->rows, lgtpm = S->lgtpm;
    float acc = 0.f;
    for (int it = 0; it < tpj; it++) {
        const u32 tt = grp * tpj + it, pt = p + it * TB;
        u32 c[NW];
#pragma unroll
        for (int k = 0; k < NCH; k++) { const uint4 v = *(const uint4*)(ring + ((pt + k * 512 + lane * 16) & RMASK)); c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w; }
        u32 ta = 0, tb = 0; const u32 pq = pt + NCH * 512;
        if (TL == 2) ta = *(const unsigned short*)(ring + ((pq + lane * 2) & RMASK));
        if (TL == 4) ta = *(const u32*)(ring + ((pq + lane * 4) & RMASK));
        if (TL == 8) { const uint2 v = *(const uint2*)(ring + ((pq + lane * 8) & RMASK)); ta = v.x; tb = v.y; }
        if (EARLY && lane == 0) *fpp = it == tpj - 1 ? FREE : pt + TB;
        const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
        const int uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
        const float* xv = xa + (S->xoff >> 2) + (size_t)j * S->xw;
        if (I8) {
            const float* xsum = xv + (U * (Fm::UEL + XPAD) + 3) / 4;
            acc += unit_dot8<TY>(c, ta, tb, (const int*)((const char*)xv + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
        } else {
            const float* xsum = xv + U * (Fm::UEL + Fm::PAD);
            acc += unit_dot<TY>(c, ta, tb, xv + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
        }
        if (it == tpj - 1) {
            for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            const u32 row = U >= 32 ? lt / tpj : (lt << (5 - lgU)) + (lane >> lgU);
            if ((lane & (span - 1)) == 0 && row < rows) y[(size_t)j * rows + row] = acc;
        }
    }
}
// estado: v' = v/2 + (x[lane]/4 + 1/8), regravado no lugar (wr); y[grupo] = soma do componente x de v'
__device__ __forceinline__ void state_run(const u8* ring, u32 p, const Seg* S, u8* wb, u32 grp, const float* xa, float* y, int lane) {
    const float add = xa[lane] * 0.25f + 0.125f;
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < 8; b++) {
        const uint4 r = *(const uint4*)(ring + ((p + b * 512 + lane * 16) & RMASK));
        float4 v = make_float4(__uint_as_float(r.x), __uint_as_float(r.y), __uint_as_float(r.z), __uint_as_float(r.w));
        v.x = v.x * 0.5f + add; v.y = v.y * 0.5f + add; v.z = v.z * 0.5f + add; v.w = v.w * 0.5f + add;
        if (S->wr) *((float4*)(wb + (u64)grp * 4096 + b * 512) + lane) = v;
        acc += v.x;
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[grp] = acc;
}

__device__ __forceinline__ float glue(float a, float b) {
    float t = a + 0.5f * b;
    if (!(fabsf(t) <= 1e30f)) t = 0.25f;
    return t * rsqrtf(1.f + t * t);
}

__device__ __forceinline__ void lv_of(int gl, int& L, int& lvl, int& type) { L = gl >= NLAY * NLV ? NLAY : gl / NLV; lvl = gl - L * NLV; type = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); }
// um sub-bloco (32 elementos) do x de um segmento, gravado na imagem global; os dois loads do y vem prontos (a, b)
__device__ __forceinline__ u32 xsrc_i0(const Seg* S, u32 sn, int sbi, int lane) {
    const int cols = S->cols, nsb = cols >> 5, lgc = 31 - __clz(cols);
    const int jx = sbi / nsb, sb = sbi - jx * nsb, e = sb * 32 + lane;
    return (u32)(((u64)((e + jx * 37) & (cols - 1)) * sn) >> lgc);
}
__device__ __forceinline__ void xbuild_one(const Seg* S, float a, float b, float* xi, int sbi, int lane) {
    const int ty = S->ty, cols = S->cols, U = S->U, nsb = cols >> 5;
    const int uel = ty == 0 ? 4 : ty == 8 ? 64 : 256, lguel = ty == 0 ? 2 : ty == 8 ? 6 : 8, pad = ty == 0 ? 0 : 4;
    const int nsbu = uel >= 32 ? uel >> 5 : 1, ds = 2 * nsbu + 1;
    const bool i8 = S->i8, kq = ty == 12 || ty == 13;
    const int jx = sbi / nsb, sb = sbi - jx * nsb, e = sb * 32 + lane;
    float* xv = xi + (S->xoff >> 2) + (size_t)jx * S->xw;
    const float v = glue(a, b);
    if (i8) {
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
// a parte deste SM da imagem do x do nivel: sub-blocos de indice global sm, sm + 82, ... (ate 4), loads em lote
__device__ __forceinline__ void xbuild_share(const Hdr* H, float* xi, int gl, int first, int stride, int lane) {
    int L, lvl, type; lv_of(gl, L, lvl, type);
    const Lv V = H->lv[type][lvl];
  for (int base = first; base < (int)V.nsb; base += 4 * stride) {
    const float* src = (const float*)H->ybase + (size_t)(L + 1 - V.dL) * H->yl + V.soff;
    const Seg* Sp[4]; int sb[4]; float a[4], b[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
        Sp[u] = nullptr; sb[u] = 0; a[u] = 0.f; b[u] = 0.f;
        int gsb = base + u * stride;
        if (gsb < (int)V.nsb) {
            for (int j = V.s0; j < V.s0 + V.ns; j++) {
                const Seg* S = &H->tmpl[type][j];
                const int nsbt = (S->xw ? 8 : 1) * (S->cols >> 5);
                if (gsb < nsbt) { Sp[u] = S; sb[u] = gsb; break; }
                gsb -= nsbt;
            }
            const u32 i0 = xsrc_i0(Sp[u], V.sn, sb[u], lane);
            a[u] = __ldcg(src + i0); b[u] = __ldcg(src + (V.sn - 1 - i0));
        }
    }
#pragma unroll
    for (int u = 0; u < 4; u++) if (Sp[u]) xbuild_one(Sp[u], a[u], b[u], xi, sb[u], lane);
  }
}
// copia da imagem do x para a smem: o ajudante h (0..NC = mestre) copia os chunks h, h + (NC+1), ...
__device__ __forceinline__ void xcopy_part(const Hdr* H, float* xa, int gl, int h, int lane) {
    int L, lvl, type; lv_of(gl, L, lvl, type);
    const int xb = H->lv[type][lvl].xb;
    const u8* xi = (const u8*)H->ximg;
    uint4 r[4];
#pragma unroll
    for (int b = 0; b < 4; b++) { const int ch = h + b * (NC + 1); if (ch < xb) r[b] = __ldcg((const uint4*)(xi + ch * 512) + lane); }
#pragma unroll
    for (int b = 0; b < 4; b++) { const int ch = h + b * (NC + 1); if (ch < xb) *((uint4*)((u8*)xa + ch * 512) + lane) = r[b]; }
}

__device__ __forceinline__ void topk8(const float* yp, int* ids, int lane) {
    float v[8]; int bi[8];
    const float4 r0 = __ldcg((const float4*)(yp + lane * 8)), r1 = __ldcg((const float4*)(yp + lane * 8 + 4));  // os dois loads saem antes do primeiro uso (8 loads escalares em serie custavam 5,8 us)
    v[0] = r0.x; v[1] = r0.y; v[2] = r0.z; v[3] = r0.w; v[4] = r1.x; v[5] = r1.y; v[6] = r1.z; v[7] = r1.w;
#pragma unroll
    for (int i = 0; i < 8; i++) { bi[i] = lane * 8 + i; if (!(fabsf(v[i]) <= 1e30f)) v[i] = -1e30f; }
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


__device__ __forceinline__ void loader(const Cfg& C, const Hdr* H, Ctl* ctl, u8* ring, int i, int lane, int sm, int qb, int qe, bool st) {
    u32 k0 = 0, p0 = 0, minfp = 0; u64 w_space = 0, w_ids = 0;
    for (int q = qb; q < qe; q++) {
        int L, j; const Seg* S; seg_of(H, q, L, j, S);
        u32 g0, n; slice(H, S, q, sm, g0, n);
        if (!n) continue;
        const u32 gb = S->gb;
        const u8* wb = seg_base(H, S, L);
        for (u32 k = k0 + (i + NL - k0 % NL) % NL; k < k0 + n; k += NL) {
            const u32 grp = g0 + (k - k0), p = p0 + (k - k0) * gb;
            if ((int)(p + gb - minfp) > RING) {
                auto upd = [&]() { u32 m = EARLY ? VOL(ctl->fpos) : VOL(ctl->fp[0]); for (int c = EARLY ? 0 : 1; c < NC; c++) { const u32 v = VOL(ctl->fp[c]); if (!(EARLY && v == FREE) && (int)(v - m) < 0) m = v; } minfp = m; return (int)(p + gb - m) <= RING; };
                WAIT(upd(), 2000 + i, w_space);
            }
            if (S->base) WAIT(VOL(ctl->idsL) >= L, 3000 + i, w_ids);
            if (C.mode & M_LSYNC) WAIT(VOL(ctl->xlv) >= L * NLV + S->lvl, 2500 + i, w_space);
            if (C.mode & M_NOLOAD) {}
            else if (S->kind == K_STATE) load_state(ring, p, wb, grp, lane);
            else switch (S->ty) {
                case 0: load_grp<0>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 8: load_grp<8>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 12: load_grp<12>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 13: load_grp<13>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 14: load_grp<14>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 23: load_grp<23>(ring, p, S, wb, grp, lane, ctl->ids); break;
            }
            if (lane == 0) VOL(ctl->lp[i]) = k + NL;
        }
        k0 += n; p0 += n * gb;
    }
    if (st && lane == 0) { atomicAdd(&C.st[sm * 4 + 0], w_space); atomicAdd(&C.st[sm * 4 + 1], w_ids); }
}

__device__ __forceinline__ void consumer(const Cfg& C, const Hdr* H, Ctl* ctl, const u8* ring, float* xa, int c, int lane, int sm, int qb, int qe, bool st) {
    u32 k0 = 0, p0 = 0, g0 = 0, n = 0; u64 w_x = 0, w_d = 0;
    const float* ybase = (const float*)H->ybase; const u32 yl = H->yl;
    int q = qb - 1, L = 0, j = 0; const Seg* S = nullptr;
    u32 mydone = 0, pend = 0;
    auto help = [&]() { const u32 e = VOL(ctl->je); if (e != mydone) { const int kd = e >> 30, g = (int)(e & 0x3fffffffu) - 1;
            if (kd == 2) xbuild_share(H, xa, g, c, NC + 1, lane); else if (kd == 1) xbuild_share(H, (float*)H->ximg, g, sm + (c + 1) * NSM, 1 << 20, lane); else xcopy_part(H, xa, g, c, lane); mydone = e; if (lane == 0) VOL(ctl->jdone[c]) = e; } };
    for (;;) {
        if (EARLY && lane == 0) VOL(ctl->fp[c]) = pend;
        u32 k = 0; if (lane == 0) k = atomicAdd(&ctl->claim, 1u);
        k = __shfl_sync(0xffffffffu, k, 0);
        while (k >= k0 + n) {  // avanca ate o segmento do item k
            k0 += n; if (S) p0 += n * S->gb;
            if (++q >= qe) break;
            seg_of(H, q, L, j, S); slice(H, S, q, sm, g0, n);
        }
        if (q >= qe) break;
        const u32 gb = S->gb, grp = g0 + (k - k0), p = p0 + (k - k0) * gb;
        const int gl = L * NLV + S->lvl;
        if (lane == 0) { VOL(ctl->fp[c]) = p; VOL(ctl->cq[c]) = k; if (EARLY && (int)(p + gb - VOL(ctl->fpos)) > 0) VOL(ctl->fpos) = p + gb; }
        pend = p + gb;
        if (VOL(ctl->xlv) < gl) {
            const long long c0 = clock64(); const u64 t0 = st ? gt() : 0; int it = 0;
            while (VOL(ctl->xlv) < gl) {
                if (VOL(ctl->dead)) return;
                if ((++it & 1023) == 0 && clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 4000 + c); if (lane == 0) VOL(ctl->dead) = 1; return; }
                help();
            }
            if (st) w_x += gt() - t0;
        }
        WAIT((int)(VOL(ctl->lp[k % NL]) - k) > 0, 5000 + c, w_d);
        u8* wb = seg_base(H, S, L);
        float* y = (float*)ybase + (size_t)(L + 1) * yl + S->yoff;
        if (C.mode & M_NOCOMP) {}
        else if (S->kind == K_STATE) state_run(ring, p, S, wb, grp, xa, y, lane);
        else switch (S->ty * 2 + S->i8) {
            case 0: grp_run<0, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 16: grp_run<8, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 17: grp_run<8, true>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 24: grp_run<12, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 25: grp_run<12, true>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 26: grp_run<13, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 27: grp_run<13, true>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 28: grp_run<14, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 29: grp_run<14, true>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 46: grp_run<23, false>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
            case 47: grp_run<23, true>(ring, p, S, grp, xa, y, lane, &ctl->fp[c]); break;
        }
        if (EARLY && lane == 0) VOL(ctl->fp[c]) = FREE;
    }
    if (lane == 0) { VOL(ctl->fp[c]) = EARLY ? FREE : p0; VOL(ctl->cq[c]) = 0xFFFFFFFFu; }
    {   // fica ajudando nas copias do x ate o ultimo nivel do lancamento ser liberado
        const long long c0 = clock64(); int it = 0;
        while (VOL(ctl->xlv) < C.lv1 - 1) {
            if (VOL(ctl->dead)) return;
            if ((++it & 1023) == 0 && clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 4500 + c); if (lane == 0) VOL(ctl->dead) = 1; return; }
            help();
        }
    }
    if (st && lane == 0) { atomicAdd(&C.st[sm * 4 + 2], w_x); atomicAdd(&C.st[sm * 4 + 3], w_d); }
}

// mestre: barreira 1 (y do nivel completo) -> parte da imagem do x -> barreira 2 -> copia para smem -> libera o nivel
__device__ __forceinline__ void master(const Cfg& C, const Hdr* H, Ctl* ctl, float* xa, u32* tls, int lane, int sm, int qb, bool tl, bool st) {
    const float* ybase = (const float*)H->ybase; const u32 yl = H->yl;
    u64 dummy = 0;
    auto poll = [&](u32* ctr, u32 target) -> bool {
        const long long c0 = clock64();
        while ((int)(ld_acq(ctr) - target) < 0) {
            if (*(volatile int*)C.err) return false;
            if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1000); return false; }
        }
        return true;
    };
    auto cmin = [&]() { u32 m = VOL(ctl->cq[0]); for (int c = 1; c < NC; c++) { const u32 v = VOL(ctl->cq[c]); if (v < m) m = v; } return m; };
    auto copyx = [&](int gl, bool loc) -> bool {  // todos os consumidores estao parados esperando este x: cada um copia (ou monta) a sua parte
        const u32 ep = ((u32)gl + 1) | (loc ? 0x80000000u : 0u);
        if (lane == 0) VOL(ctl->je) = ep;
        __syncwarp();
        if (loc) xbuild_share(H, xa, gl, NC, NC + 1, lane); else xcopy_part(H, xa, gl, NC, lane);
        const int need = NC;
        const long long c0 = clock64();
        for (;;) {
            bool ok = true; for (int c = 0; c < need; c++) ok = ok && VOL(ctl->jdone[c]) == ep;
            if (ok) return true;
            if (VOL(ctl->dead)) return false;
            if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 8000); return false; }
        }
    };
    auto buildx = [&](int gl, int mine) -> bool {  // a parte do SM na imagem global: o mestre faz o sub-bloco sm, o consumidor c faz o sm + (c + 1) * 82
        if (mine <= 0) return true;
        const u32 ep = ((u32)gl + 1) | 0x40000000u;
        if (mine > 1) { if (lane == 0) VOL(ctl->je) = ep; __syncwarp(); }
        xbuild_share(H, (float*)H->ximg, gl, sm, 1 << 20, lane);
        const int need = mine - 1;
        const long long c0 = clock64();
        for (;;) {
            bool ok = true; for (int c = 0; c < need; c++) ok = ok && VOL(ctl->jdone[c]) == ep;
            if (ok) return true;
            if (VOL(ctl->dead)) return false;
            if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 8100); return false; }
        }
    };
#define DIE() do { if (lane == 0) VOL(ctl->dead) = 1; return; } while (0)
#define STAMP(k) do { if (tl && lane == 0) tls[gl * 6 + (k)] = (u32)gt(); } while (0)
    int L0, lvl0, type0; lv_of(C.lv0, L0, lvl0, type0);
    const int e0 = L0 + (lvl0 > RLV ? 1 : 0);
    if (lvl0 > RLV && type0 != 2 && !(C.mode & M_NOSEL)) {  // lancamento parcial que comeca nos experts: top-k do y ja completo
        topk8(ybase + (size_t)(L0 + 1) * yl + H->tmpl[type0][8].yoff, ctl->ids, lane);
        if (lane == 0) VOL(ctl->idsL) = L0;
    }
    u32 K = 0, nb2 = 0;  // itens do SM ate o fim do nivel corrente; barreiras 2 ja feitas
    int q = qb;
    for (int gl = C.lv0; gl < C.lv1; gl++) {
        int L, lvl, type; lv_of(gl, L, lvl, type);
        const Lv V = H->lv[type][lvl];
        if (gl > C.lv0) {
            WAIT(cmin() >= K, 6000, dummy);
            STAMP(0);
            if (lane == 0) red_rel(C.ctr);
            if (!poll(C.ctr, (u32)(gl - C.lv0) * NSM)) DIE();
        }
        STAMP(1);
        const bool loc = (int)V.nsb <= XLOC;  // x pequeno: cada SM monta o seu direto na smem, sem imagem global nem barreira 2
        if (C.mode & M_NOX) { STAMP(2); }
        else if (!loc) {
            if (!buildx(gl, (int)V.nsb > sm ? ((int)V.nsb - sm + NSM - 1) / NSM : 0)) DIE();
            STAMP(2);
            if (!(C.mode & M_NOB2)) { if (lane == 0) red_rel(C.ctr + 16); if (!poll(C.ctr + 16, (++nb2) * NSM)) DIE(); }
        } else STAMP(2);
        STAMP(3);
        if (!(C.mode & M_NOX) && !copyx(gl, loc)) DIE();
        if (lane == 0) VOL(ctl->xlv) = gl;
        STAMP(4);
        if (tl && lane == 0 && !(lvl == RLV && type != 2)) { u32 m = VOL(ctl->lp[0]); for (int i = 1; i < NL; i++) { const u32 v = VOL(ctl->lp[i]); if (v < m) m = v; } tls[gl * 6 + 5] = ((m > K ? m - K : 0) * H->tmpl[type][V.s0].gb) >> 10; }
        // itens do nivel (e o evento do router, no meio do nivel 7)
        for (int j = V.s0; j < V.s0 + V.ns; j++, q++) {
            const Seg* S = &H->tmpl[type][j];
            u32 g0, n; slice(H, S, q, sm, g0, n);
            K += n;
            if (lvl == RLV && type != 2 && j == 8 && !(C.mode & M_NOSEL)) {
                const u64 d0 = tl ? gt() : 0;
                WAIT(cmin() >= K, 7000, dummy);
                const u64 d1 = tl ? gt() : 0;
                if (lane == 0) red_rel(C.ctr + 32);
                if (!poll(C.ctr + 32, (u32)(L - e0 + 1) * NSM)) DIE();
                const u64 d2 = tl ? gt() : 0;
                topk8(ybase + (size_t)(L + 1) * yl + S->yoff, ctl->ids, lane);
                if (lane == 0) VOL(ctl->idsL) = L;
                if (tl && lane == 0) { atomicAdd(&C.st[sm * 4 + 0], d1 - d0); atomicAdd(&C.st[sm * 4 + 1], d2 - d1); atomicAdd(&C.st[sm * 4 + 2], gt() - d2); }
                STAMP(5);
            }
        }
    }
    if (tl) for (int i = lane; i < NGL * 6; i += 32) C.tl[(size_t)sm * NGL * 6 + i] = tls[i];
}

extern "C" __global__ void __launch_bounds__(512, 1) s4_run(Cfg C) {
    extern __shared__ __align__(16) u8 smem[];
    Hdr* H = (Hdr*)smem;
    Ctl* ctl = (Ctl*)(smem + HDRB - CTLB);
    float* xa = (float*)(smem + HDRB);
    u8* ring = smem + HDRB + XAREA;
    u32* tls = (u32*)(smem + HDRB + XAREA + RING);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x;
    for (int i = tid; i < (HDRB - CTLB) / 4; i += 512) ((u32*)H)[i] = ((const u32*)C.hdr)[i];
    if (tid < CTLB / 4) ((u32*)ctl)[tid] = 0;
    __syncthreads();
    if (tid == 0) { ctl->xlv = (C.mode & M_NOSYNC) ? 0x7fffffff : C.lv0 - 1; ctl->idsL = (C.mode & (M_NOSYNC | M_NOSEL)) ? 0x7fffffff : -1; for (int i = 0; i < 8; i++) ctl->ids[i] = i * 5; }
    __syncthreads();
    int L0, lvl0, t0, L1, lvl1, t1; lv_of(C.lv0, L0, lvl0, t0); lv_of(C.lv1 - 1, L1, lvl1, t1);
    const int qb = L0 * SPL + H->lv[t0][lvl0].s0, qe = L1 * SPL + H->lv[t1][lvl1].s0 + H->lv[t1][lvl1].ns;
    const bool tl = (C.mode & M_TL) != 0, st = (C.mode & M_ST) != 0;
    if (wid < NL) loader(C, H, ctl, ring, wid, lane, sm, qb, qe, st);
    else if (wid == MW) { if (!(C.mode & M_NOSYNC)) master(C, H, ctl, xa, tls, lane, sm, qb, tl, st); }
    else consumer(C, H, ctl, ring, xa, wid - MW - 1, lane, sm, qb, qe, st);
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
enum { XM_I8 = 0, XM_MK = 1 };

int main(int argc, char** argv) {
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    if (nsm != NSM) { printf("compilado para %d SMs, ha %d\n", NSM, nsm); return 2; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("# S5 (FUSE=%d: %d niveis/token): motor desacoplado do S4 (anel de %d KB em smem, %d carregadores + 1 mestre + %d consumidores por SM, lote %d chunks); livre %.2f GiB\n", FUSE, NGL, RING / 1024, NL, NC, LB, fr / 1073741824.0);
    Def gdn[SPL] = {
        {"hc_attn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0, 0}, {"hc_attn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 1},
        {"attn_qkv_gate", K_GEMV, 13, 12288, 2048, 1, 0, 1, 0, 0, 2}, {"ssm_beta_alpha", K_GEMV, 8, 64, 2048, 1, 0, 1, 0, 0, 2},
        {"gdn_state", K_STATE, 0, 512, 32, 1, 0, 1, 1, 2u << 20, 3}, {"ssm_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0, 4},
        {"hc_ffn_down", K_GEMV, 8, 260, 8192, 1, 0, 1, 0, 0, 5}, {"hc_ffn_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 6},
        {"router", K_GEMV, 0, 256, 2048, 1, 0, 1, 0, 0, 7}, {"shexp_gate_up", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0, 7},
        {"exp_gate_up", K_GEMV, 23, 1024, 2048, 8, 1, 1, 0, 0, 8}, {"shexp_down", K_GEMV, 8, 2048, 512, 1, 0, 1, 0, 0, 9},
        {"exp_down", K_GEMV, 12, 2048, 512, 8, 2, 8, 0, 0, 9} };
    Def att[SPL]; memcpy(att, gdn, sizeof gdn);
    att[2] = {"attn_q", K_GEMV, 8, 8192, 2048, 1, 0, 1, 0, 0, 2}; att[3] = {"attn_kv", K_GEMV, 8, 1024, 2048, 1, 0, 1, 0, 0, 2};
    att[4] = {"attn_kvcache", K_STATE, 0, 16, 32, 1, 0, 1, 0, 65536, 3}; att[5] = {"attn_out", K_GEMV, 8, 2048, 4096, 1, 0, 1, 0, 0, 4};
    const Def head[3] = { {"head.hc_down", K_GEMV, 8, 256, 8192, 1, 0, 1, 0, 0, 0}, {"head.hc_up", K_GEMV, 14, 8192, 256, 1, 0, 1, 0, 0, 1}, {"head.output", K_GEMV, 14, 248320, 2048, 1, 0, 1, 0, 0, 2} };
    const Def* defs[3] = {gdn, att, head}; const int nd[3] = {SPL, SPL, 3}; const int nlv[3] = {NLV, NLV, 3};
#if FUSE == 10
    const int lmap[SPL] = {0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9, 9};
    const char* lvname[NLV] = {"hc_down", "hc_up", "qkv+ba", "estado", "ssm_out", "hc_down2", "hc_up2", "router+shgu", "exp_gate_up", "shdn+exp_dn"};
#elif FUSE == 9
    const int lmap[SPL] = {0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8};
    const char* lvname[NLV] = {"hc_down", "hc_up", "qkv+ba", "estado", "ssm_out", "hc_down2", "hc_up2", "rt+shgu+expgu", "shdn+exp_dn"};
#else
    const int lmap[SPL] = {0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6};
    const char* lvname[NLV] = {"hc_down", "hc_up", "qkv+ba", "estado+ssmout", "hc_down2", "hc_up2", "moe"};
#endif
    for (int j = 0; j < SPL; j++) { gdn[j].lvl = lmap[j]; att[j].lvl = lmap[j]; }

    u64 blob[3] = {0, 0, 0}, segb[3][SPL], woff[3][SPL]; u32 yl = 0, yoff[3][SPL], yrows[SPL];
    for (int j = 0; j < SPL; j++) { yrows[j] = 0; for (int t = 0; t < 2; t++) yrows[j] = std::max(yrows[j], (u32)(defs[t][j].rows * defs[t][j].nmat)); }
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
    u8 *dset[4], *dhead, *dpool[2]; float* dy; float* dximg;
    for (int s = 0; s < 4; s++) { u64 n = blob[s == 3 ? 1 : 0]; CK(cudaMalloc(&dset[s], n)); fillpool<<<1024, 256>>>(dset[s], n, 1000 * (s + 1)); }
    CK(cudaMalloc(&dhead, blob[2])); fillpool<<<1024, 256>>>(dhead, blob[2], 7777);
    for (int p = 0; p < 2; p++) { CK(cudaMalloc(&dpool[p], 64 * eb[p])); fillpool<<<1024, 256>>>(dpool[p], 64 * eb[p], 31 + p); }
    CK(cudaMalloc(&dy, ybytes)); CK(cudaMalloc(&dximg, XAREA + 8192)); CK(cudaMemset(dximg, 0, XAREA + 8192));
    Hdr* dh; u32* dtl; u64* dst; u32* dctr; int* derr;
    CK(cudaMalloc(&dh, HDRB)); CK(cudaMalloc(&dtl, (size_t)NSM * NGL * 6 * 4)); CK(cudaMalloc(&dst, NSM * 4 * 8)); CK(cudaMalloc(&dctr, 256)); CK(cudaMalloc(&derr, 4));
    CK(cudaFuncSetAttribute(s4_run, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    std::vector<float> y0(yl); for (u32 i = 0; i < yl; i++) y0[i] = sinf(0.37f * i) * 0.8f + 0.1f;
    // estado inicial sao (floats), restaurado antes de cada execucao conferida
    std::vector<float> st0((2u << 20) / 4); for (size_t i = 0; i < st0.size(); i++) st0[i] = cosf(0.011f * i) * 0.7f;
    auto streset = [&]() { for (int s = 0; s < 3; s++) CK(cudaMemcpy(dset[s] + woff[0][4], st0.data(), 2u << 20, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dset[3] + woff[1][4], st0.data(), 65536, cudaMemcpyHostToDevice)); };
    CK(cudaDeviceSynchronize());

    Hdr H; double rd_bytes = 0, wr_bytes = 0; double lvbytes[3][NLV];
    auto build = [&](int xm) {
        memset(&H, 0, sizeof H); rd_bytes = wr_bytes = 0;
        for (int L = 0; L < NLAY; L++) H.lbase[L] = (u64)dset[L & 3];
        H.lbase[NLAY] = (u64)dhead; H.pool[0] = (u64)dpool[0]; H.pool[1] = (u64)dpool[1]; H.ybase = (u64)dy; H.ximg = (u64)dximg; H.yl = yl;
        for (int t = 0; t < 3; t++) {
            u32 xo[NLV] = {0};
            for (int l = 0; l < NLV; l++) lvbytes[t][l] = 0;
            for (int j = 0; j < nd[t]; j++) {
                const Def& d = defs[t][j]; Seg& S = H.tmpl[t][j];
                S.woff = (u32)woff[t][j]; S.kind = d.kind; S.base = d.base; S.wr = d.wr; S.yoff = yoff[t][j]; S.rows = d.rows; S.lvl = d.lvl; S.cols = d.cols;
                Lv& V = H.lv[t][d.lvl]; if (!V.ns) V.s0 = j; V.ns++;
                lvbytes[t][d.lvl] += (double)segb[t][j] * d.nmat * (d.wr ? 2 : 1);
                if (d.kind == K_STATE) { S.groups = (u32)(d.sbytes / 4096); S.gb = 4096; S.ty = 0; S.i8 = 0; S.U = 8; S.lgU = 3; S.xoff = 0; S.xw = 0; xo[d.lvl] += xwords(0, false, 32) * 4; continue; }
                FI f = fi(d.ty); int U = d.cols / f.uel, tpj = U >= 32 ? U / 32 : 1; u32 tpm = (u32)((u64)d.rows * U / 32);
                int xwf = xwords(d.ty, false, d.cols);
                bool i8 = d.ty != 0 && (xm == XM_I8 || (xm == XM_MK && !((d.ty == 8 || d.ty == 14) && d.nx <= 1 && xwf * 4 + 8192 <= 24576)));
                int xw = xwords(d.ty, i8, d.cols);
                S.ty = d.ty; S.i8 = i8; S.U = U; S.lgU = lg2(U); S.lgtpm = lg2(tpm); S.groups = d.nmat * tpm / tpj; S.eb = d.base ? (u32)eb[d.base - 1] : 0; S.gb = tpj * tile_bytes(d.ty);
                S.xoff = xo[d.lvl]; S.xw = d.nx > 1 ? xw : 0; xo[d.lvl] += d.nx * xw * 4;
                if (xo[d.lvl] > XAREA) { printf("x nao cabe: %s (%u)\n", d.name, xo[d.lvl]); exit(1); }
            }
            // fonte do x de cada nivel: y do nivel anterior; depois do estado: y do nivel anterior ao estado + y do estado
            auto span = [&](int tt, int l0, int l1, u32& off, u32& n) { const Lv& P = H.lv[tt][l0]; const Lv& Q = H.lv[tt][l1]; off = yoff[tt][P.s0]; const Def& dl = defs[tt][Q.s0 + Q.ns - 1]; n = yoff[tt][Q.s0 + Q.ns - 1] + dl.rows * dl.nmat - off; };
            for (int l = 0; l < nlv[t]; l++) {
                Lv& V = H.lv[t][l]; V.xb = (u16)((xo[l] + 511) / 512); V.nsb = 0; for (int j = V.s0; j < V.s0 + V.ns; j++) V.nsb += (u16)(defs[t][j].nx * (defs[t][j].cols / 32));
                if (l == 0) { span(0, NLV - 1, NLV - 1, V.soff, V.sn); V.dL = 1; }
                else if (defs[t][H.lv[t][l - 1].s0].kind == K_STATE) { span(t, l - 2, l - 1, V.soff, V.sn); V.dL = 0; }
                else { span(t, l - 1, l - 1, V.soff, V.sn); V.dL = 0; }
            }
        }
        std::vector<double> pb(NSM, 0.0); double imb = 0;
        for (int L = 0; L <= NLAY; L++) { int t = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); for (int j = 0; j < nd[t]; j++) {
            const Seg& S = H.tmpl[t][j]; double gb = (double)segb[t][j] * defs[t][j].nmat / S.groups; if (S.wr) gb *= 2;
            rd_bytes += (double)segb[t][j] * defs[t][j].nmat; if (S.wr) wr_bytes += (double)segb[t][j];
            int best = 0; double bestv = 1e300;
            for (int r = 0; r < NSM; r++) {
                double mx = 0, mn = 1e300;
                for (u32 g = 0; g < NSM; g++) { u32 c = ((g + 1) * S.groups + r) / NSM - (g * S.groups + r) / NSM; double v = pb[g] + c * gb; mx = std::max(mx, v); mn = std::min(mn, v); }
                if (mx - mn < bestv) { bestv = mx - mn; best = r; }
            }
            H.rtab[L * SPL + j] = (u16)best; imb = std::max(imb, bestv);
            for (u32 g = 0; g < NSM; g++) pb[g] += (((g + 1) * S.groups + best) / NSM - (g * S.groups + best) / NSM) * gb;
        } }
        CK(cudaMemcpy(dh, &H, sizeof H, cudaMemcpyHostToDevice));
        return imb;
    };
    auto yreset = [&]() { CK(cudaMemset(dy, 0xFF, ybytes)); CK(cudaMemcpy(dy, y0.data(), (size_t)yl * 4, cudaMemcpyHostToDevice)); streset(); };
    cudaEvent_t ea, eb2; cudaEventCreate(&ea); cudaEventCreate(&eb2);
    int sleepns = 0;
    auto one = [&](int mode, int lv0, int lv1) -> double {
        Cfg C; C.hdr = dh; C.tl = dtl; C.st = dst; C.ctr = dctr; C.err = derr; C.mode = mode; C.lv0 = lv0; C.lv1 = lv1; C.sleep = sleepns;
        CK(cudaMemset(dctr, 0, 256)); if (mode & (M_ST | M_TL)) CK(cudaMemset(dst, 0, NSM * 4 * 8));
        void* args[] = {&C};
        cudaEventRecord(ea);
        CK(cudaLaunchCooperativeKernel((void*)s4_run, dim3(NSM), dim3(512), args, SMEM, 0));
        cudaEventRecord(eb2); CK(cudaEventSynchronize(eb2));
        float ms; cudaEventElapsedTime(&ms, ea, eb2);
        int he; CK(cudaMemcpy(&he, derr, 4, cudaMemcpyDeviceToHost));
        if (he) { printf("TIMEOUT/erro %d (modo %d, niveis %d..%d)\n", he, mode, lv0, lv1); CK(cudaMemset(derr, 0, 4)); return -1; }
        return ms;
    };
    CK(cudaMemset(derr, 0, 4));
    std::vector<u32> yref;
    auto snapshot = [&](std::vector<u32>& v) { v.resize(ywords); CK(cudaMemcpy(v.data(), dy, ybytes, cudaMemcpyDeviceToHost)); };
    printf("%-44s %9s %9s %8s %8s  %s\n", "variante", "ms(best)", "ms(med)", "GB/s", "%884", "y vs referencia");
    auto row = [&](const std::string& nm, int mode, bool check) {
        std::vector<double> ts; std::string chk = "-";
        for (int r = 0; r < 9; r++) {
            if (check && r == 0) yreset();
            double t = one(mode, 0, NGL); if (t < 0) return;
            if (check && r == 0) { std::vector<u32> v; snapshot(v); size_t d = 0; for (size_t i = 0; i < ywords; i++) if (v[i] != yref[i]) d++;
                char b[96]; snprintf(b, 96, "%zu divergentes", d); chk = b; }
            ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        double by = rd_bytes + wr_bytes, b = ts[0], m = ts[ts.size() / 2];
        printf("%-44s %9.3f %9.3f %8.1f %7.1f%%  %s\n", nm.c_str(), b, m, by / (b * 1e-3) / 1e9, by / (b * 1e-3) / 884e9 * 100, chk.c_str()); fflush(stdout);
    };
    auto timeline = [&](const char* nm, int mode) {
      one(mode | M_TL, 0, NGL); double t = one(mode | M_TL, 0, NGL); if (t < 0) return;
      std::vector<u32> tl((size_t)NSM * NGL * 6); CK(cudaMemcpy(tl.data(), dtl, tl.size() * 4, cudaMemcpyDeviceToHost)); const u32 tb = tl[1];
      std::vector<u64> st(NSM * 4); CK(cudaMemcpy(st.data(), dst, NSM * 32, cudaMemcpyDeviceToHost));
      auto T = [&](int sm, int gl, int k) { return (double)(int)(tl[((size_t)sm * NGL + gl) * 6 + k] - tb) * 1e-3; };
      // por nivel gl (fronteira gl-1 -> gl): conta = media_sm(s0[gl]) - max_sm(s4[gl-1]) (consumidores no nivel gl-1); skew = max(s0)-media(s0);
      // b1 = media(s1) - max(s0); xm = media(s2-s1); b2 = media(s3) - media(s2); cp = media(s4-s3); fim = max(s4) - media(s4)
      double a[NLV][7] = {{0}}; int cnt[NLV] = {0}; double tk = 0; int ntk = 0;
      for (int gl = 2; gl < NLAY * NLV; gl++) { int lvl = (gl - 1) % NLV; double st4 = 0, m0 = 0, x0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, x4 = 0, bx = 0;
          for (int s = 0; s < NSM; s++) { st4 = std::max(st4, T(s, gl - 1, 4)); m0 += T(s, gl, 0) / NSM; x0 = std::max(x0, T(s, gl, 0)); m1 += T(s, gl, 1) / NSM; m2 += T(s, gl, 2) / NSM; m3 += T(s, gl, 3) / NSM; m4 += T(s, gl, 4) / NSM; x4 = std::max(x4, T(s, gl, 4));
              bx += (T(s, gl, 2) - T(s, gl, 1)) / NSM; }
          double v[7] = {m0 - st4, x0 - m0, m1 - x0, bx, m3 - m2, m4 - m3, x4 - m4};
          for (int k = 0; k < 7; k++) a[lvl][k] += v[k]; cnt[lvl]++;
          if (gl % NLV == RLV) { double mx = 0; for (int s = 0; s < NSM; s++) mx = std::max(mx, T(s, gl, 5) - T(s, gl, 4)); tk += mx; ntk++; } }
      printf("# linha do tempo: %s (lancamento %.3f ms = %.1f%% de 884); us por nivel, media sobre as camadas\n", nm, t, (rd_bytes + wr_bytes) / (t * 1e-3) / 884e9 * 100);
      printf("# %-12s %7s %7s | %7s %7s %7s %7s %7s %7s %7s | %7s\n", "nivel", "MiB", "a 884", "conta", "skew", "barr1", "x-mont", "barr2", "copia", "fim", "total");
      double sum[8] = {0};
      for (int l = 0; l < NLV; l++) { double mib = (3 * lvbytes[0][l] + lvbytes[1][l]) / 4 / 1048576, ideal = mib * 1048576 / 884e9 * 1e6, tot = 0;
          printf("# %-12s %7.2f %7.2f |", lvname[l], mib, ideal); sum[7] += ideal;
          for (int k = 0; k < 7; k++) { double v = a[l][k] / cnt[l]; tot += v; sum[k] += v; printf(" %7.2f", v); }
          printf(" | %7.2f\n", tot); }
      printf("# %-12s %7s %7.2f |", "soma/camada", "", sum[7]); double tot = 0; for (int k = 0; k < 7; k++) { printf(" %7.2f", sum[k]); tot += sum[k]; } printf(" | %7.2f\n", tot);
      double s4[4] = {0}; for (int s = 0; s < NSM; s++) for (int k = 0; k < 4; k++) s4[k] += (double)st[s * 4 + k] * 1e-3 / NSM;
      printf("# evento do top-k (us, media dos SMs e camadas): router consumido %.2f, barreira %.2f, top-k (leitura dos 256 logits + selecao) %.2f\n", s4[0] / NLAY, s4[1] / NLAY, s4[2] / NLAY);
      printf("# KB ja no anel na liberacao do nivel (media dos SMs e camadas):");
      for (int l = 0; l < NLV; l++) if (l != RLV) { double v = 0; int c = 0; for (int L = 1; L < NLAY; L++) for (int s = 0; s < NSM; s++) { v += tl[((size_t)s * NGL + L * NLV + l) * 6 + 5]; c++; } printf(" %s %.1f", lvname[l], v / c); }
      printf("\n");
      printf("# top-k pronto %.2f us depois do x do nivel 7 (max dos SMs, media das camadas)\n", tk / ntk);
      one(mode | M_ST, 0, NGL); CK(cudaMemcpy(st.data(), dst, NSM * 32, cudaMemcpyDeviceToHost));
      for (int k = 0; k < 4; k++) s4[k] = 0; for (int s = 0; s < NSM; s++) for (int k = 0; k < 4; k++) s4[k] += (double)st[s * 4 + k] * 1e-3 / NSM;
      printf("# esperas por camada (us, media dos SMs): carregador por anel cheio %.2f, por top-k %.2f (soma dos %d, /%d = tempo de DRAM parada); consumidor por x %.2f, por dado %.2f (media por warp)\n",
             s4[0] / NLAY / NL * NL, s4[1] / NLAY, NL, NL, s4[2] / NLAY / NC, s4[3] / NLAY / NC);
    };
    const char* xmn[2] = {"x int8", "x regra mk.rs"};
    const bool quick = argc > 1 && !strcmp(argv[1], "quick");
    for (int a = 1; a < argc; a++) if (!strncmp(argv[a], "sleep=", 6)) sleepns = atoi(argv[a] + 6);
    printf("# sono na espera ocupada: %d ns\n", sleepns);
    for (int xm = 0; xm < 2; xm++) {
        double imb = build(xm);
        yreset();
        for (int l = 0; l < NGL; l++) if (one(0, l, l + 1) < 0) return 1;
        snapshot(yref);
        size_t unw = 0; for (size_t i = (size_t)yl; i < ywords; i++) if (yref[i] == 0xFFFFFFFFu) unw++;
        printf("# --- %s: %.1f MiB lidos + %.1f MiB escritos por token (minimo a 884 GB/s: %.3f ms); desbalanceamento max entre SMs %.1f KB; referencia: %zu palavras de y nao escritas (lacunas do layout)\n",
               xmn[xm], rd_bytes / 1048576, wr_bytes / 1048576, (rd_bytes + wr_bytes) / 884e9 * 1e3, imb / 1024, unw);
        row("FIFO + dependencias reais", 0, true);
        row("[piso] experts estaticos (incorreto)", M_NOSEL, false);
        row("[piso] sem sincronia (incorreto)", M_NOSYNC, false);
        row("[piso] sem sincronia, so conta (sem DRAM)", M_NOSYNC | M_NOLOAD, false);
        row("[piso] sem sincronia, so transporte", M_NOSYNC | M_NOCOMP, false);
        row("[piso] sincronia, so conta (sem DRAM)", M_NOLOAD | M_NOSEL, false);
        row("[piso] sem barreira 2 (incorreto)", M_NOB2, false);
        row("[piso] sem barreira 2, experts estaticos", M_NOB2 | M_NOSEL, false);
        row("[piso] 1 barreira por nivel, sem x", M_NOX, false);
        row("[piso] 1 barreira por nivel, sem x, experts estaticos", M_NOX | M_NOSEL, false);
        row("sincrono por nivel + x distribuido (sem pre-carga)", M_LSYNC, true);
        if (xm == 0) timeline("FIFO + dependencias reais", 0);
        if (quick) break;
    }
    return 0;
}
