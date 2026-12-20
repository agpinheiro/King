// (F3/F4) Codigo de dispositivo compartilhado: formatos repacked, produtos parciais por unidade e primitivas cp.async.
// Usado por gemv_fast.cu (um kernel por lancamento) e mk.cu (megakernel).
#pragma once
// (F3) GEMV no teto de banda, sobre pesos RE-ARRUMADOS (gemv_fast.rs::repack).
//
// Layout: a matriz vira uma sequencia de "unidades" (1 bloco quantizado, ou 2 blocos Q8_0, ou 4 f32), uma por lane.
// 32 unidades consecutivas formam um "tile"; dentro do tile cada pedaco de 16 B da unidade e um plano
// lane-major (tile[k*32 + lane] como uint4) -> toda instrucao de load do warp le 512 B contiguos, 16 B por lane,
// sem desperdicio de setor. Os bits quantizados sao os mesmos do GGUF; so a ordem dos bytes muda.
// Ativacao: x em f32 na memoria compartilhada (sem quantizar x -> mesma matematica do F2).
// Conversao byte->float sem I2F: PRMT monta 0x4B0000bb = 2^23 + bb, e o vies sai com um FADD.
#include <stdint.h>
#include <cuda_fp16.h>
#include "iq3s_grid.cuh"

typedef unsigned int u32;
typedef unsigned char u8;

#ifndef WARPS
#define WARPS 8  // warps por bloco
#endif

// Por tipo (ids ggml): unidade de UEL elementos, NCH pedacos de 16 B, TL bytes de cauda (plano de 2/4/8 B por lane),
// PAD floats de folga por unidade na smem (evita conflito de banco: lanes vizinhas leem unidades a 256 floats).
template <int TY> struct F;
template <> struct F<0>  { enum { UEL = 4,   NCH = 1,  TL = 0, PAD = 0 }; };
template <> struct F<8>  { enum { UEL = 64,  NCH = 4,  TL = 4, PAD = 4 }; };
template <> struct F<12> { enum { UEL = 256, NCH = 9,  TL = 0, PAD = 4 }; };
template <> struct F<13> { enum { UEL = 256, NCH = 11, TL = 0, PAD = 4 }; };
template <> struct F<14> { enum { UEL = 256, NCH = 13, TL = 2, PAD = 4 }; };
template <> struct F<23> { enum { UEL = 256, NCH = 8,  TL = 8, PAD = 4 }; };
// IQ3_S: bloco de 110 B guardado em 112 (qs 64 | qh 8 | signs 32 | scales 4 | d 2 | 2 de zeros), 7 pedacos, sem cauda
template <> struct F<21> { enum { UEL = 256, NCH = 7,  TL = 0, PAD = 4 }; };

__device__ __forceinline__ float hlo(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xffffu))); }
__device__ __forceinline__ float hhi(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }

#define B0 8388608.f  // 2^23
// byte k de w (sem sinal) como float, mais 2^23
__device__ __forceinline__ float ub(u32 w, int k) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | k)); }
// 4 bytes de w contra 4 floats de x; `bias` = 2^23 + deslocamento dos bytes
// KING_FMA (s6.cu, compilado com -fmad=false): os FMA escritos a mao, iguais em toda instancia do King Engine; sem ele a
// expressao de sempre, que o nvcc contrai como quiser (gemv_fast.cu, prefill).
#ifdef KING_FMA
#define FMA __fmaf_rn
__device__ __forceinline__ float dot4(u32 w, float4 x, float bias) {
    return FMA(ub(w, 3) - bias, x.w, FMA(ub(w, 2) - bias, x.z, FMA(ub(w, 1) - bias, x.y, (ub(w, 0) - bias) * x.x)));
}
// acc + dot4: a soma fora da cadeia de FMA (a cadeia de 4 de cada dot4 e independente das outras: ILP nos lacos de 8 / 16;
// com o acumulador dentro dela o laco virava uma cadeia serial de 32 FMA e o T = 1 perdia ~2 %)
__device__ __forceinline__ float dot4a(u32 w, float4 x, float bias, float acc) { return acc + dot4(w, x, bias); }
#else
__device__ __forceinline__ float dot4(u32 w, float4 x, float bias) {
    return (ub(w, 0) - bias) * x.x + (ub(w, 1) - bias) * x.y + (ub(w, 2) - bias) * x.z + (ub(w, 3) - bias) * x.w;
}
__device__ __forceinline__ float dot4a(u32 w, float4 x, float bias, float acc) { return acc + dot4(w, x, bias); }
#endif
__device__ __forceinline__ float4 ld4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ int sbyte(const u32* w, int i) { return (int)(signed char)((w[i >> 2] >> ((i & 3) * 8)) & 0xffu); }

// tabela IQ4 com +128 em cada valor (bytes sem sinal): kvalues = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
#define KB(a, b, c, d) ((u32)((a) + 128) | ((u32)((b) + 128) << 8) | ((u32)((c) + 128) << 16) | ((u32)((d) + 128) << 24))
// get_int_from_table_16 do llama.cpp (vecdotq.cuh): x = valores dos nibbles baixos, y = dos altos
__device__ __forceinline__ uint2 iq4_lut(u32 q4) {
    const u32 t0 = KB(-127, -104, -83, -65), t1 = KB(-49, -35, -22, -10), t2 = KB(1, 13, 25, 38), t3 = KB(53, 69, 89, 113);
    u32 tmp[2];
    const u32 sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 low = __byte_perm(t0, t1, q4 >> (16 * i)), high = __byte_perm(t2, t3, q4 >> (16 * i));
        tmp[i] = __byte_perm(low, high, sel >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// ggml get_scale_min_k4 sobre os 12 bytes de escalas (3 words)
__device__ __forceinline__ void scale_min(int j, const u32* hw, float& d, float& m) {
    auto b = [&](int i) { return (hw[i >> 2] >> ((i & 3) * 8)) & 0xffu; };
    if (j < 4) { d = (float)(b(j) & 63); m = (float)(b(j + 4) & 63); }
    else { d = (float)((b(j + 4) & 0xF) | ((b(j - 4) >> 6) << 4)); m = (float)((b(j + 4) >> 4) | ((b(j) >> 6) << 4)); }
}

// ---- produto parcial de uma unidade. c = NCH*4 words; t0/t1 = cauda; xu = x da unidade (smem); xsum = somas de 32 em x ----

template <int TY> __device__ __forceinline__ float unit_dot(const u32* c, u32 t0, u32 t1, const float* xu, const float* xsum);

template <> __device__ __forceinline__ float unit_dot<0>(const u32* c, u32, u32, const float* xu, const float*) {
    float4 x = ld4(xu);
#ifdef KING_FMA
    return FMA(__uint_as_float(c[3]), x.w, FMA(__uint_as_float(c[2]), x.z, FMA(__uint_as_float(c[1]), x.y, __uint_as_float(c[0]) * x.x)));
#else
    return __uint_as_float(c[0]) * x.x + __uint_as_float(c[1]) * x.y + __uint_as_float(c[2]) * x.z + __uint_as_float(c[3]) * x.w;
#endif
}

template <> __device__ __forceinline__ float unit_dot<8>(const u32* c, u32 t0, u32, const float* xu, const float*) {
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) a = dot4a(c[b * 8 + i] ^ 0x80808080u, ld4(xu + b * 32 + i * 4), B0 + 128.f, a);
#ifdef KING_FMA
        acc = FMA(b ? hhi(t0) : hlo(t0), a, acc);
#else
        acc += (b ? hhi(t0) : hlo(t0)) * a;
#endif
    }
    return acc;
}

template <bool Q5> __device__ __forceinline__ float dot_q45(const u32* c, const float* xu, const float* xsum) {
    const float d = hlo(c[0]), mn = hhi(c[0]);
    const u32* ql = c + (Q5 ? 12 : 4);
    float acc = 0.f;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        float s1, m1, s2, m2;
        scale_min(2 * g, c + 1, s1, m1);
        scale_min(2 * g + 1, c + 1, s2, m2);
        float a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int w = 0; w < 4; w++) {
                u32 q = ql[(2 * g + h) * 4 + w];
                u32 lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
                if (Q5) {  // quinto bit: qh[l] bit 2g -> elemento baixo, 2g+1 -> alto
                    u32 b = c[4 + h * 4 + w];
                    lo |= ((b >> (2 * g)) & 0x01010101u) << 4;
                    hi |= ((b >> (2 * g + 1)) & 0x01010101u) << 4;
                }
                a1 = dot4a(lo, ld4(xu + 64 * g + 16 * h + 4 * w), B0, a1);
                a2 = dot4a(hi, ld4(xu + 64 * g + 32 + 16 * h + 4 * w), B0, a2);
            }
        acc += d * s1 * a1 - mn * m1 * xsum[2 * g];
        acc += d * s2 * a2 - mn * m2 * xsum[2 * g + 1];
    }
    return acc;
}
template <> __device__ __forceinline__ float unit_dot<12>(const u32* c, u32, u32, const float* xu, const float* xs) { return dot_q45<false>(c, xu, xs); }
template <> __device__ __forceinline__ float unit_dot<13>(const u32* c, u32, u32, const float* xu, const float* xs) { return dot_q45<true>(c, xu, xs); }

template <> __device__ __forceinline__ float unit_dot<14>(const u32* c, u32 t0, u32, const float* xu, const float*) {
    const float d = hlo(t0);
    const u32* ql = c; const u32* qh = c + 32; const u32* sc = c + 48;
    float acc = 0.f;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < 4; w++) {
                u32 A = ql[(4 * n + cc) * 4 + w], Bq = ql[(4 * n + 2 + cc) * 4 + w], h = qh[(2 * n + cc) * 4 + w];
                u32 q[4];
                q[0] = (A & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
                q[1] = (Bq & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
                q[2] = ((A >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
                q[3] = ((Bq >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
#pragma unroll
                for (int k = 0; k < 4; k++) a[k] = dot4a(q[k], ld4(xu + 128 * n + 32 * k + 16 * cc + 4 * w), B0 + 32.f, a[k]);
            }
#pragma unroll
#ifdef KING_FMA
            for (int k = 0; k < 4; k++) acc = FMA(d * (float)sbyte(sc, 8 * n + cc + 2 * k), a[k], acc);
#else
            for (int k = 0; k < 4; k++) acc += d * (float)sbyte(sc, 8 * n + cc + 2 * k) * a[k];
#endif
        }
    return acc;
}

template <> __device__ __forceinline__ float unit_dot<23>(const u32* c, u32 t0, u32 t1, const float* xu, const float*) {
    const float d = hlo(t0);
    const u32 sh = t0 >> 16;
    float acc = 0.f;
#pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int ls = (int)(((t1 >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            uint2 v = iq4_lut(c[ib * 4 + w]);
            a += dot4(v.x, ld4(xu + ib * 32 + 4 * w), B0 + 128.f) + dot4(v.y, ld4(xu + ib * 32 + 16 + 4 * w), B0 + 128.f);
        }
        acc += d * (float)(ls - 32) * a;
    }
    return acc;
}

// IQ3_S (unidade em 28 words: qs c[0..16], qh c[16..18], signs c[18..26], scales c[26], d = lo16(c[27])).
// Grupo g de 32 elementos: 4 pares de indices de 9 bits (8 do qs + 1 do qh) na iq3s_grid, 4 bytes de sinal, escala
// d * (1 + 2 * nibble g). Pesos como int8 com sinal: grid ^ m - m, m = 0xff nos bytes negativos (vecdotq.cuh).
__device__ __forceinline__ void iq3s_pair(const u32* c, int g, int l, u32 qh, u32& v0, u32& v1) {
    const u32 q = c[2 * g + (l >> 1)] >> (16 * (l & 1));
    const u32 g0 = iq3s_grid[(q & 0xffu) | ((qh << (8 - 2 * l)) & 256u)];
    const u32 g1 = iq3s_grid[((q >> 8) & 0xffu) | ((qh << (7 - 2 * l)) & 256u)];
    const u32 sb = (c[18 + g] >> (8 * l)) & 0xffu;
    const u32 m0 = __vcmpne4(((sb & 0xFu) * 0x01010101u) & 0x08040201u, 0u), m1 = __vcmpne4(((sb >> 4) * 0x01010101u) & 0x08040201u, 0u);
    v0 = __vsub4(g0 ^ m0, m0);
    v1 = __vsub4(g1 ^ m1, m1);
}

template <> __device__ __forceinline__ float unit_dot<21>(const u32* c, u32, u32, const float* xu, const float*) {
    const float d = hlo(c[27]);
    float acc = 0.f;
#pragma unroll
    for (int g = 0; g < 8; g++) {
        const u32 qh = (c[16 + (g >> 2)] >> (8 * (g & 3))) & 0xffu;
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            u32 v0, v1;
            iq3s_pair(c, g, l, qh, v0, v1);
            a = dot4a(v0 ^ 0x80808080u, ld4(xu + 32 * g + 8 * l), B0 + 128.f, a);
            a = dot4a(v1 ^ 0x80808080u, ld4(xu + 32 * g + 8 * l + 4), B0 + 128.f, a);
        }
        acc += d * (float)(1 + 2 * (int)((c[26] >> (4 * g)) & 0xFu)) * a;
    }
    return acc;
}

// ---- variante int8: x quantizado por sub-bloco de 32 (como o Q8_1 do llama.cpp), produtos inteiros com dp4a ----
// xw = int8 da unidade (words de 4 elementos); ds[2*ib] = d_x do sub-bloco ib, ds[2*ib+1] = d_x * soma(q_x).

__device__ __forceinline__ int4 ldi4(const int* p) { return *(const int4*)p; }
// bytes sem sinal (pesos) x bytes com sinal (x)
__device__ __forceinline__ int dp4a_us(u32 a, int b, int c) { int r; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
#define DP(c, xv, s) __dp4a((int)(c), (xv), (s))

template <int TY> __device__ __forceinline__ float unit_dot8(const u32* c, u32 t0, u32 t1, const int* xw, const float* ds);

template <> __device__ __forceinline__ float unit_dot8<8>(const u32* c, u32 t0, u32, const int* xw, const float* ds) {
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int4 v = ldi4(xw + b * 8 + i * 4);
            s = DP(c[b * 8 + i * 4], v.x, s); s = DP(c[b * 8 + i * 4 + 1], v.y, s);
            s = DP(c[b * 8 + i * 4 + 2], v.z, s); s = DP(c[b * 8 + i * 4 + 3], v.w, s);
        }
#ifdef KING_FMA
        acc = FMA((b ? hhi(t0) : hlo(t0)) * ds[2 * b], (float)s, acc);
#else
        acc += (b ? hhi(t0) : hlo(t0)) * ds[2 * b] * (float)s;
#endif
    }
    return acc;
}

template <bool Q5> __device__ __forceinline__ float dot8_q45(const u32* c, const int* xw, const float* ds) {
    const float d = hlo(c[0]), mn = hhi(c[0]);
    const u32* ql = c + (Q5 ? 12 : 4);
    float acc = 0.f;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        float s1, m1, s2, m2;
        scale_min(2 * g, c + 1, s1, m1);
        scale_min(2 * g + 1, c + 1, s2, m2);
        int i1 = 0, i2 = 0;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int4 xl = ldi4(xw + 16 * g + 4 * h), xh = ldi4(xw + 16 * g + 8 + 4 * h);
            const int* pl = (const int*)&xl; const int* ph = (const int*)&xh;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                u32 q = ql[(2 * g + h) * 4 + w];
                u32 lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
                if (Q5) {
                    u32 b = c[4 + h * 4 + w];
                    lo |= ((b >> (2 * g)) & 0x01010101u) << 4;
                    hi |= ((b >> (2 * g + 1)) & 0x01010101u) << 4;
                }
                i1 = dp4a_us(lo, pl[w], i1);
                i2 = dp4a_us(hi, ph[w], i2);
            }
        }
#ifdef KING_FMA
        acc += FMA(d * s1 * ds[4 * g], (float)i1, -(mn * m1 * ds[4 * g + 1]));
        acc += FMA(d * s2 * ds[4 * g + 2], (float)i2, -(mn * m2 * ds[4 * g + 3]));
#else
        acc += d * s1 * ds[4 * g] * (float)i1 - mn * m1 * ds[4 * g + 1];
        acc += d * s2 * ds[4 * g + 2] * (float)i2 - mn * m2 * ds[4 * g + 3];
#endif
    }
    return acc;
}
template <> __device__ __forceinline__ float unit_dot8<12>(const u32* c, u32, u32, const int* xw, const float* ds) { return dot8_q45<false>(c, xw, ds); }
template <> __device__ __forceinline__ float unit_dot8<13>(const u32* c, u32, u32, const int* xw, const float* ds) { return dot8_q45<true>(c, xw, ds); }

template <> __device__ __forceinline__ float unit_dot8<14>(const u32* c, u32 t0, u32, const int* xw, const float* ds) {
    const float d = hlo(t0);
    const u32* ql = c; const u32* qh = c + 32; const u32* sc = c + 48;
    float acc = 0.f;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
            int a[4] = {0, 0, 0, 0};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int4 xv = ldi4(xw + 32 * n + 8 * k + 4 * cc);
                const int* px = (const int*)&xv;
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    u32 A = ql[(4 * n + (k & 1 ? 2 : 0) + cc) * 4 + w], h = qh[(2 * n + cc) * 4 + w];
                    u32 q = (k < 2 ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu)) | (((h >> (2 * k)) & 0x03030303u) << 4);
                    a[k] = __dp4a((int)__vsubss4(q, 0x20202020u), px[w], a[k]);
                }
            }
#pragma unroll
#ifdef KING_FMA
            for (int k = 0; k < 4; k++) acc = FMA(d * (float)sbyte(sc, 8 * n + cc + 2 * k) * ds[2 * (4 * n + k)], (float)a[k], acc);
#else
            for (int k = 0; k < 4; k++) acc += d * (float)sbyte(sc, 8 * n + cc + 2 * k) * ds[2 * (4 * n + k)] * (float)a[k];
#endif
        }
    return acc;
}

template <> __device__ __forceinline__ float unit_dot8<23>(const u32* c, u32 t0, u32 t1, const int* xw, const float* ds) {
    const float d = hlo(t0);
    const u32 sh = t0 >> 16;
    float acc = 0.f;
#pragma unroll
    for (int ib = 0; ib < 8; ib++) {
        int ls = (int)(((t1 >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
        int4 xl = ldi4(xw + ib * 8), xh = ldi4(xw + ib * 8 + 4);
        const int* pl = (const int*)&xl; const int* ph = (const int*)&xh;
        int s = 0;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            uint2 v = iq4_lut(c[ib * 4 + w]);  // bytes com +128
            s = __dp4a((int)(v.x ^ 0x80808080u), pl[w], s);
            s = __dp4a((int)(v.y ^ 0x80808080u), ph[w], s);
        }
#ifdef KING_FMA
        acc = FMA(d * (float)(ls - 32) * ds[2 * ib], (float)s, acc);
#else
        acc += d * (float)(ls - 32) * ds[2 * ib] * (float)s;
#endif
    }
    return acc;
}

template <> __device__ __forceinline__ float unit_dot8<21>(const u32* c, u32, u32, const int* xw, const float* ds) {
    const float d = hlo(c[27]);
    float acc = 0.f;
#pragma unroll
    for (int g = 0; g < 8; g++) {
        const u32 qh = (c[16 + (g >> 2)] >> (8 * (g & 3))) & 0xffu;
        int4 xl = ldi4(xw + g * 8), xh = ldi4(xw + g * 8 + 4);
        const int px[8] = {xl.x, xl.y, xl.z, xl.w, xh.x, xh.y, xh.z, xh.w};
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            u32 v0, v1;
            iq3s_pair(c, g, l, qh, v0, v1);
            s = __dp4a((int)v0, px[2 * l], s);
            s = __dp4a((int)v1, px[2 * l + 1], s);
        }
        acc += d * (float)(1 + 2 * (int)((c[26] >> (4 * g)) & 0xFu)) * ds[2 * g] * (float)s;
    }
    return acc;
}
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp8(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp4(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
