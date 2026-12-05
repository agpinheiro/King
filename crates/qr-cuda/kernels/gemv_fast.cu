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

__device__ __forceinline__ float hlo(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xffffu))); }
__device__ __forceinline__ float hhi(u32 w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }

#define B0 8388608.f  // 2^23
// byte k de w (sem sinal) como float, mais 2^23
__device__ __forceinline__ float ub(u32 w, int k) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | k)); }
// 4 bytes de w contra 4 floats de x; `bias` = 2^23 + deslocamento dos bytes
__device__ __forceinline__ float dot4(u32 w, float4 x, float bias) {
    return (ub(w, 0) - bias) * x.x + (ub(w, 1) - bias) * x.y + (ub(w, 2) - bias) * x.z + (ub(w, 3) - bias) * x.w;
}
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
    return __uint_as_float(c[0]) * x.x + __uint_as_float(c[1]) * x.y + __uint_as_float(c[2]) * x.z + __uint_as_float(c[3]) * x.w;
}

template <> __device__ __forceinline__ float unit_dot<8>(const u32* c, u32 t0, u32, const float* xu, const float*) {
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) a += dot4(c[b * 8 + i] ^ 0x80808080u, ld4(xu + b * 32 + i * 4), B0 + 128.f);
        acc += (b ? hhi(t0) : hlo(t0)) * a;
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
                a1 += dot4(lo, ld4(xu + 64 * g + 16 * h + 4 * w), B0);
                a2 += dot4(hi, ld4(xu + 64 * g + 32 + 16 * h + 4 * w), B0);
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
                for (int k = 0; k < 4; k++) a[k] += dot4(q[k], ld4(xu + 128 * n + 32 * k + 16 * cc + 4 * w), B0 + 32.f);
            }
#pragma unroll
            for (int k = 0; k < 4; k++) acc += d * (float)sbyte(sc, 8 * n + cc + 2 * k) * a[k];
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
        acc += (b ? hhi(t0) : hlo(t0)) * ds[2 * b] * (float)s;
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
        acc += d * s1 * ds[4 * g] * (float)i1 - mn * m1 * ds[4 * g + 1];
        acc += d * s2 * ds[4 * g + 2] * (float)i2 - mn * m2 * ds[4 * g + 3];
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
            for (int k = 0; k < 4; k++) acc += d * (float)sbyte(sc, 8 * n + cc + 2 * k) * ds[2 * (4 * n + k)] * (float)a[k];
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
        acc += d * (float)(ls - 32) * ds[2 * ib] * (float)s;
    }
    return acc;
}

// Warps por bloco W e profundidade P do anel de prefetch (tiles em voo por warp, em smem). A smem do bloco =
// x (xwords) + W*P*TILE_BYTES e fica abaixo de 48 KiB (sem atributo de smem dinamica). Espelhado em gemv_fast.rs::cfg.
template <int TY> struct C;
template <> struct C<0>  { enum { W = 4, P = 6 }; };
template <> struct C<8>  { enum { W = 4, P = 3 }; };
template <> struct C<12> { enum { W = 4, P = 2 }; };
template <> struct C<13> { enum { W = 4, P = 1 }; };
template <> struct C<14> { enum { W = 4, P = 1 }; };
template <> struct C<23> { enum { W = 4, P = 2 }; };

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp8(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp4(void* dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(smem_u32(dst)), "l"(src)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// grid = (ceil(njobs/(W*J)), nmat), block = W*32. Smem: [x | anel de W*P tiles].
// Um warp cuida de J "jobs" consecutivos; job: U >= 32 -> uma linha (U/32 tiles); U < 32 -> 32/U linhas (um tile),
// U lanes por linha. Cada warp puxa seus tiles com cp.async para o proprio trecho do anel, P na frente da conta:
// a memoria nunca espera a conta, e os registradores so guardam o tile em uso.
// Matriz do bloco y = ids ? ids[y] : y, em w + m*mat_bytes. x = x + y*x_stride (0 = compartilhado). y[blockIdx.y*rows + r].
template <int TY, bool I8, int WO = 0, int PO = 0>
__device__ __forceinline__ void body(const u8* __restrict__ w, const int* __restrict__ ids, const float* __restrict__ x,
                                     long long x_stride, float* __restrict__ y, int rows, int U, int J, long long mat_bytes) {
    typedef F<TY> Fm;
    constexpr int W = WO ? WO : C<TY>::W, P = PO ? PO : C<TY>::P;
    constexpr int TL = Fm::TL, NW = Fm::NCH * 4;
    constexpr int TILE_BYTES = 32 * (Fm::NCH * 16 + TL);
    constexpr bool KQ = TY == 12 || TY == 13;
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;               // bytes de folga por unidade
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;  // sub-blocos por unidade
    constexpr int DS = 2 * NSB + 1;                           // floats de (d, d*soma) por unidade (+1: sem conflito de banco)
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cols = U * Fm::UEL;
    const int xwords = I8 ? ((U * (Fm::UEL + XPAD) + 3) / 4 + U * DS + 3) / 4 * 4 : (U * (Fm::UEL + Fm::PAD) + cols / 32 + 3) / 4 * 4;
    u8* ring = (u8*)(xs + xwords) + (long long)warp * P * TILE_BYTES;
    const int m = ids ? ids[blockIdx.y] : blockIdx.y;
    const u8* wm = w + (long long)m * mat_bytes;
    const int tpj = U >= 32 ? U / 32 : 1, rpj = U >= 32 ? 1 : 32 / U;
    const int jobs = (rows + rpj - 1) / rpj;
    const int job0 = (blockIdx.x * W + warp) * J;
    const int S = min(J, jobs - job0) * tpj;  // tiles deste warp; <= 0: sem trabalho
    const long long tile0 = (long long)job0 * tpj;

    auto issue = [&](int s) {  // tile s -> slot s % P; sempre fecha um grupo (contagem uniforme)
        if (s < S) {
            const u8* tb = wm + (tile0 + s) * TILE_BYTES;
            u8* sl = ring + (s % P) * TILE_BYTES;
#pragma unroll
            for (int k = 0; k < Fm::NCH; k++) cp16(sl + k * 512 + lane * 16, tb + k * 512 + lane * 16);
            if (TL == 2) { if (!(lane & 1)) cp4(sl + Fm::NCH * 512 + lane * 2, tb + Fm::NCH * 512 + lane * 2); }  // 4 B cobrem 2 lanes
            if (TL == 4) cp4(sl + Fm::NCH * 512 + lane * 4, tb + Fm::NCH * 512 + lane * 4);
            if (TL == 8) cp8(sl + Fm::NCH * 512 + lane * 8, tb + Fm::NCH * 512 + lane * 8);
        }
        cp_commit();
    };
#pragma unroll
    for (int p = 0; p < P; p++) issue(p);  // os pesos saem antes de x ser preparado

    // x -> smem com folga por unidade. f32: nos K-quants tambem as somas de cada sub-bloco de 32 (termo `min`).
    // int8: quantiza cada sub-bloco de 32 (d = amax/127) e guarda d e d*soma(q) (xsum).
    const float* xg = x + (long long)blockIdx.y * x_stride;
    float* xsum = I8 ? xs + (U * (Fm::UEL + XPAD) + 3) / 4 : xs + U * (Fm::UEL + Fm::PAD);
    // SBU sub-blocos em voo por warp, com as cadeias de shuffle (amax, soma) intercaladas: uma volta por sub-bloco
    // esperava ~300 ns de L2 mais ~350 ciclos de reducao, e o prologo de um x de 8192 elementos passava de 20 us.
    constexpr int SBU = 8;
    const int nsb = cols / 32;
    for (int sb0 = warp; sb0 < nsb; sb0 += SBU * W) {
        float vv[SBU];
#pragma unroll
        for (int j = 0; j < SBU; j++) { int sb = sb0 + j * W; vv[j] = sb < nsb ? xg[sb * 32 + lane] : 0.f; }
        if (I8) {
            float am[SBU]; int q[SBU], qs[SBU];
#pragma unroll
            for (int j = 0; j < SBU; j++) am[j] = fabsf(vv[j]);
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < SBU; j++) am[j] = fmaxf(am[j], __shfl_xor_sync(0xffffffffu, am[j], o));
#pragma unroll
            for (int j = 0; j < SBU; j++) { float d = am[j] / 127.f; q[j] = (int)roundf(vv[j] * (d ? 1.f / d : 0.f)); qs[j] = q[j]; am[j] = d; }
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < SBU; j++) qs[j] += __shfl_xor_sync(0xffffffffu, qs[j], o);
#pragma unroll
            for (int j = 0; j < SBU; j++) {
                const int sb = sb0 + j * W, e = sb * 32 + lane;
                if (sb < nsb) {
                    ((signed char*)xs)[(e / Fm::UEL) * (Fm::UEL + XPAD) + e % Fm::UEL] = (signed char)q[j];
                    if (lane == 0) { int u = sb / NSB, ib = sb % NSB; xsum[u * DS + 2 * ib] = am[j]; xsum[u * DS + 2 * ib + 1] = am[j] * (float)qs[j]; }
                }
            }
        } else {
            float sm[SBU];
#pragma unroll
            for (int j = 0; j < SBU; j++) sm[j] = vv[j];
            if (KQ) {
#pragma unroll
                for (int o = 16; o; o >>= 1)
#pragma unroll
                    for (int j = 0; j < SBU; j++) sm[j] += __shfl_xor_sync(0xffffffffu, sm[j], o);
            }
#pragma unroll
            for (int j = 0; j < SBU; j++) {
                const int sb = sb0 + j * W, e = sb * 32 + lane;
                if (sb < nsb) {
                    xs[(e / Fm::UEL) * (Fm::UEL + Fm::PAD) + e % Fm::UEL] = vv[j];
                    if (KQ && lane == 0) xsum[sb] = sm[j];
                }
            }
        }
    }
    __syncthreads();
    if (S <= 0) return;

    float acc = 0.f;
    const int span = U >= 32 ? 32 : U;
    for (int s = 0; s < S; s++) {
        cp_wait<P - 1>();  // restam P-1 grupos em voo: o tile s ja chegou
        __syncwarp();
        const u8* sl = ring + (s % P) * TILE_BYTES;
        u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
        for (int k = 0; k < Fm::NCH; k++) {
            uint4 v = *((const uint4*)sl + k * 32 + lane);
            c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
        }
        const u8* tp = sl + Fm::NCH * 512;
        if (TL == 2) t0 = ((const unsigned short*)tp)[lane];
        if (TL == 4) t0 = ((const u32*)tp)[lane];
        if (TL == 8) { uint2 v = ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
        __syncwarp();  // todas as lanes leram o slot: pode reusar
        issue(s + P);
        int it = s % tpj;
        int uu = U >= 32 ? it * 32 + lane : lane % U;
        if (I8) acc += unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xs + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
        else acc += unit_dot<TY>(c, t0, t1, xs + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
        if (it == tpj - 1) {
            for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            int job = job0 + s / tpj;
            int row = job * rpj + (U >= 32 ? 0 : lane / U);
            if (lane % span == 0 && row < rows) y[(long long)blockIdx.y * rows + row] = acc;
            acc = 0.f;
        }
    }
}

#define GEMV(NAME, TY, I8, SUF)                                                                                          \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME(                                    \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes) { \
        body<TY, I8>(w, ids, x, x_stride, y, rows, U, J, mat_bytes);                                                     \
    }
GEMV(f32, 0, false, )
GEMV(q8_0, 8, false, )
GEMV(q4_k, 12, false, )
GEMV(q5_k, 13, false, )
GEMV(q6_k, 14, false, )
GEMV(iq4_xs, 23, false, )
GEMV(q8_0, 8, true, 8)
GEMV(q4_k, 12, true, 8)
GEMV(q5_k, 13, true, 8)
GEMV(q6_k, 14, true, 8)
GEMV(iq4_xs, 23, true, 8)

// Variantes (W,P) so para varredura de configuracao (QR_WP=w,p no Rust).
#define GEMVWP(NAME, TY, I8, SUF, WO, PO)                                                                                    extern "C" __global__ void __launch_bounds__(WO * 32) gemv_fast##SUF##_##NAME##_w##WO##p##PO(                                const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes) {         body<TY, I8, WO, PO>(w, ids, x, x_stride, y, rows, U, J, mat_bytes);                                                 }
#define SWEEP(NAME, TY, I8, SUF)     GEMVWP(NAME, TY, I8, SUF, 2, 3) GEMVWP(NAME, TY, I8, SUF, 2, 6) GEMVWP(NAME, TY, I8, SUF, 3, 4) GEMVWP(NAME, TY, I8, SUF, 4, 2)     GEMVWP(NAME, TY, I8, SUF, 4, 3) GEMVWP(NAME, TY, I8, SUF, 6, 2) GEMVWP(NAME, TY, I8, SUF, 8, 1) GEMVWP(NAME, TY, I8, SUF, 8, 2)     GEMVWP(NAME, TY, I8, SUF, 4, 1) GEMVWP(NAME, TY, I8, SUF, 2, 2)
SWEEP(q8_0, 8, false, )
SWEEP(q8_0, 8, true, 8)
