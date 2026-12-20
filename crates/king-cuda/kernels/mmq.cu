// MMQ: matmul quantizado com tensor cores int8 (mma.sync) para o prefill em lote.
//
// Portado do llama.cpp (ggml/src/ggml-cuda: mmq.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh, mma.cuh, vecdotq.cuh,
// quantize.cu), caminho Turing/Ampere. Copyright (c) 2023-2026 The ggml authors. Licenca MIT (ver THIRD_PARTY.md).
//
// O que mudou em relacao ao original:
// - so os tipos do King (Q8_0, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS) e so o caminho MMA (sm_80+; I = 128, 8 warps, ITER_K = 256);
// - os loaders de tile leem o layout repacked do King (gemv_fast.rs::repack: unidades de 1 bloco, ou 2 no Q8_0, em
//   tiles de 32 unidades com cada pedaco de 16 B num plano lane-major) em vez dos blocos do GGUF. Mesmos bits;
//   so o endereco de cada int muda (`kaddr`). A conversao para int8 + escalas na smem e a do llama.cpp;
// - split-K simples (parciais + `mmq_reduce`) no lugar do stream-k;
// - MoE por grupos de J colunas de um mesmo expert (`mmq_moe_group`, gid/gcol) no lugar do mm_ids_helper;
// - a ativacao e quantizada para block_q8_1_mmq pelo `quantize_mmq_q8_1` do llama.cpp, com gather/swiglu opcionais.
#include <stdint.h>
#include <cuda_fp16.h>
#include "iq3s_grid.cuh"

#define WARP 32
#define NWARPS 8
#define MMQ_I 128
#define MMQ_ITER_K 256
#define MMQ_TILE_NE_K 32
#define QI8_0 8
#define QI8_1 8
#define QI6_K 32
#define QK8_1_MMQ 128
#define MMQ_TILE_Y_K (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)  // 36 ints por coluna e por 128 valores
#define SRAM_STRIDE 76  // layouts Q8_0, Q8_1 e Q6_K do llama.cpp: todos 76 ints por linha

struct block_q8_1_mmq {
    union { float d4[4]; half2 ds4[4]; };
    int8_t qs[QK8_1_MMQ];
};
static_assert(sizeof(block_q8_1_mmq) == 144, "block_q8_1_mmq");

// ------------------------------------------------------------------------------------------ layout do King
// Por tipo (ids ggml): QK = elementos por bloco ggml, BPU = blocos por unidade, UB = bytes por unidade,
// NCH = pedacos de 16 B, TL = bytes de cauda por lane (ver gemv_fast.rs::unit / repack).
template <int TY> struct KL;
template <> struct KL<8>  { enum { QK = 32,  BPU = 2, UB = 68,  NCH = 4,  TL = 4 }; };  // [q0 q1 | d0 d1]
template <> struct KL<12> { enum { QK = 256, BPU = 1, UB = 144, NCH = 9,  TL = 0 }; };  // bloco do ggml
template <> struct KL<13> { enum { QK = 256, BPU = 1, UB = 176, NCH = 11, TL = 0 }; };  // bloco do ggml
template <> struct KL<14> { enum { QK = 256, BPU = 1, UB = 210, NCH = 13, TL = 2 }; };  // bloco do ggml (d na cauda)
template <> struct KL<21> { enum { QK = 256, BPU = 1, UB = 112, NCH = 7,  TL = 0 }; };  // [qs qh signs scales d 0 0]
template <> struct KL<23> { enum { QK = 256, BPU = 1, UB = 136, NCH = 8,  TL = 8 }; };  // [qs | d sh sl]

// Byte `o` da unidade `u` (contada desde `w`) no layout do King. `o` nunca cruza um pedaco de 16 B nas leituras abaixo.
template <int TY> static __device__ __forceinline__ const char* kaddr(const char* w, long long u, int o) {
    const char* t = w + (u >> 5) * (32 * KL<TY>::UB);
    const int lane = (int)(u & 31);
    return o < KL<TY>::NCH * 16 ? t + (o >> 4) * 512 + lane * 16 + (o & 15)
                                : t + KL<TY>::NCH * 512 + lane * KL<TY>::TL + (o - KL<TY>::NCH * 16);
}
template <int TY> static __device__ __forceinline__ int kint(const char* w, long long u, int o) {
    return *(const int*)kaddr<TY>(w, u, o);
}
template <int TY> static __device__ __forceinline__ float khalf(const char* w, long long u, int o) {
    return __half2float(*(const half*)kaddr<TY>(w, u, o));
}

// ------------------------------------------------------------------------------------------ mma.cuh (Turing/Ampere)
template <int I_, int J_> struct tile {
    static constexpr int I = I_, J = J_, ne = I * J / 32;
    int x[ne] = {0};
    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 8) return threadIdx.x / 4;
        else return ((l / 2) * 8) + (threadIdx.x / 4);  // 16x8
    }
    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 8 && J == 4) return threadIdx.x % 4;
        else if constexpr (I == 8 && J == 8) return (l * 4) + (threadIdx.x % 4);
        else return ((threadIdx.x % 4) * 2) + (l % 2);  // 16x8
    }
};
template <int I, int J> static __device__ __forceinline__ void load_generic(tile<I, J>& t, const int* __restrict__ xs0, const int stride) {
#pragma unroll
    for (int l = 0; l < t.ne; ++l) t.x[l] = xs0[t.get_i(l) * stride + t.get_j(l)];
}
static __device__ __forceinline__ void load_ldmatrix(tile<16, 4>& t, const int* __restrict__ xs0, const int stride) {
    int* xi = t.x;
    const int* xs = xs0 + (threadIdx.x % 16) * stride;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(xi[0]), "=r"(xi[1]) : "l"(xs));
}
static __device__ __forceinline__ void load_ldmatrix(tile<16, 8>& t, const int* __restrict__ xs0, const int stride) {
    int* xi = t.x;
    const int* xs = xs0 + (threadIdx.x % 16) * stride + (threadIdx.x / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3]) : "l"(xs));
}
static __device__ __forceinline__ void mma(tile<16, 8>& D, const tile<16, 4>& A, const tile<8, 4>& B) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3]) : "r"(A.x[0]), "r"(A.x[1]), "r"(B.x[0]));
}
static __device__ __forceinline__ void mma(tile<16, 8>& D, const tile<16, 8>& A, const tile<8, 8>& B) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
}

// ------------------------------------------------------------------------------------------ vecdotq.cuh
static __device__ __align__(16) const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static __device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*)table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

static __device__ __forceinline__ int unpack_scales_q45_K(const int* scales, const int ksc) {
    return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |
           ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);
}

// ------------------------------------------------------------------------------------------ loaders (mmq-load-tiles.cuh)
// Linha `i` do tile (0..127, presa em i_max) = linha row0 + i da matriz; kb0 = primeiro bloco ggml da iteracao.
#define ROWU(i) ((long long)(row0 + (i)) * u_row)

static __device__ __forceinline__ void load_tiles_q8_0(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_tile + 2 * MMQ_TILE_NE_K);
    const int txi = threadIdx.x, kbx = txi / QI8_0, kqsx = txi % QI8_0;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int b0 = kb0 + kbx, b1 = kb0 + kbx + MMQ_TILE_NE_K / QI8_0;
        x_qs[i * SRAM_STRIDE + 0 + txi] = kint<8>(w, ROWU(i) + (b0 >> 1), 32 * (b0 & 1) + 4 * kqsx);
        x_qs[i * SRAM_STRIDE + MMQ_TILE_NE_K + txi] = kint<8>(w, ROWU(i) + (b1 >> 1), 32 * (b1 & 1) + 4 * kqsx);
    }
    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;  // 8
    constexpr int rows_per_warp = WARP / blocks_per_tile_x_row;      // 4
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min(i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / blocks_per_tile_x_row, i_max);
        const int b = kb0 + kbxd;
        x_df[i * SRAM_STRIDE + kbxd] = khalf<8>(w, ROWU(i) + (b >> 1), 64 + 2 * (b & 1));
    }
}

// Q4_K/Q5_K: escalas d*sc e -dmin*m por sub-bloco de 32 como half2 (layout Q8_1 do llama.cpp).
template <int TY> static __device__ __forceinline__ void load_dm_q45_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    half2* x_dm = (half2*)(x_tile + 2 * MMQ_TILE_NE_K);
    constexpr int rows_per_warp = WARP / 2;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min((i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / 2) % MMQ_I, i_max);
        const long long u = ROWU(i) + kb0;
        const int scales[3] = {kint<TY>(w, u, 4), kint<TY>(w, u, 8), kint<TY>(w, u, 12)};
        const int ksc = threadIdx.x % 2;
        const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
        const int m32 = unpack_scales_q45_K(scales, ksc + 2);
        const uint8_t* sc8 = (const uint8_t*)&sc32;
        const uint8_t* m8 = (const uint8_t*)&m32;
        const half2 dm = *(const half2*)kaddr<TY>(w, u, 0) * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < (int)sizeof(int); ++l) x_dm[i * SRAM_STRIDE + sizeof(int) * ksc + l] = dm * make_half2(sc8[l], m8[l]);
    }
}

static __device__ __forceinline__ void load_tiles_q4_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int qs0 = kint<12>(w, ROWU(i) + kb0, 16 + 4 * txi);
        x_qs[i * SRAM_STRIDE + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * SRAM_STRIDE + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }
    load_dm_q45_K<12>(w, x_tile, row0, i_max, u_row, kb0);
}

static __device__ __forceinline__ void load_tiles_q5_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const long long u = ROWU(i) + kb0;
        const int ky = 2 * txi;
        const int ql = kint<13>(w, u, 48 + 4 * txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh = kint<13>(w, u, 16 + 4 * (txi % 8));
        const int qh0 = ((qh >> (2 * (txi / 8) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / 8) + 1)) << 4) & 0x10101010;
        const int kq0 = ky - ky % 16 + txi % 8 + 0;
        const int kq1 = ky - ky % 16 + txi % 8 + 8;
        x_qs[i * SRAM_STRIDE + kq0] = ql0 | qh0;
        x_qs[i * SRAM_STRIDE + kq1] = ql1 | qh1;
    }
    load_dm_q45_K<13>(w, x_tile, row0, i_max, u_row, kb0);
}

static __device__ __forceinline__ void load_tiles_q6_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);
    int* x_sc = (int*)(x_df + MMQ_TILE_NE_K / QI6_K);
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const long long u = ROWU(i) + kb0;
        const int ql = kint<14>(w, u, 4 * txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh = kint<14>(w, u, 128 + 4 * ((QI6_K / 4) * (txi / (QI6_K / 2)) + txi % (QI6_K / 4)));
        const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
        const int qh1 = (qh >> ((txi & 0x08) >> 2)) & 0x30303030;
        const int kq0 = 2 * txi - txi % (QI6_K / 2) + 0;
        const int kq1 = 2 * txi - txi % (QI6_K / 2) + QI6_K / 2;
        x_qs[i * SRAM_STRIDE + kq0] = __vsub4(ql0 | qh0, 0x20202020);
        x_qs[i * SRAM_STRIDE + kq1] = __vsub4(ql1 | qh1, 0x20202020);
    }
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * WARP) {
        const int i = min((i0 + (int)threadIdx.y * WARP + (int)threadIdx.x) % MMQ_I, i_max);
        x_df[i * SRAM_STRIDE] = khalf<14>(w, ROWU(i) + kb0, 208);
    }
    constexpr int rows_per_warp = WARP / 4;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min((i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / (MMQ_TILE_NE_K / 8)) % MMQ_I, i_max);
        x_sc[i * SRAM_STRIDE + threadIdx.x % 4] = kint<14>(w, ROWU(i) + kb0, 192 + 4 * (threadIdx.x % (MMQ_TILE_NE_K / 8)));
    }
}

static __device__ __forceinline__ void load_tiles_iq3_s(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    constexpr int threads_per_row = 8, nrows = WARP / threads_per_row;  // (MMQ_ITER_K / (4 * QR3_S)) / 2
    const int kqsx = threadIdx.x % threads_per_row;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * nrows) {
        const int i = min(i0 + (int)threadIdx.y * nrows + (int)threadIdx.x / threads_per_row, i_max);
        const long long u = ROWU(i) + kb0;
        const int2 qs_packed = make_int2(kint<21>(w, u, 8 * kqsx), kint<21>(w, u, 8 * kqsx + 4));
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = *(const uint8_t*)kaddr<21>(w, u, 64 + kqsx);
        const int signs_packed_32 = kint<21>(w, u, 72 + 4 * kqsx);
        const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int2 grid_pos = make_int2(iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)],
                                            iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)]);
            const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);
            x_qs[i * SRAM_STRIDE + 8 * kqsx + (2 * l + 0)] = __vsub4(grid_pos.x ^ signs0, signs0);
            x_qs[i * SRAM_STRIDE + 8 * kqsx + (2 * l + 1)] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        const int ls = 1 + 2 * ((*(const uint8_t*)kaddr<21>(w, u, 104 + kqsx / 2) >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
        x_df[i * SRAM_STRIDE + kqsx] = ls * khalf<21>(w, u, 108);
    }
}

static __device__ __forceinline__ void load_tiles_iq4_xs(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    const int kqsx = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int aux_q4 = kint<23>(w, ROWU(i) + kb0, 4 * kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;
        x_qs[i * SRAM_STRIDE + k0 + 0] = v.x;
        x_qs[i * SRAM_STRIDE + k0 + 4] = v.y;
    }
    constexpr int rows_per_warp = WARP / 8;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min(i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / (MMQ_TILE_NE_K / 4), i_max);
        const long long u = ROWU(i) + kb0;
        const float d = khalf<23>(w, u, 128);
        const int sh = *(const unsigned short*)kaddr<23>(w, u, 130);
        const int sl = *(const unsigned char*)kaddr<23>(w, u, 132 + (threadIdx.x % 8) / 2);
        const int ls = ((sl >> (4 * (threadIdx.x % 2))) & 0x0F) | (((sh >> (2 * (threadIdx.x % 8))) & 0x03) << 4);
        x_df[i * SRAM_STRIDE + threadIdx.x % 8] = d * (ls - 32);
    }
}

// ------------------------------------------------------------------------------------------ vec_dot (mmq-vec-dot.cuh)
template <int J> static constexpr __device__ int rows_per_warp() { return J >= 48 && J % 16 == 0 ? 32 : 16; }

template <int J, bool DS4>
static __device__ __forceinline__ void vec_dot_q8_0_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00, const int jmax) {
    typedef tile<16, 8> tile_A;
    typedef tile<8, 8> tile_B;
    typedef tile<16, 8> tile_C;
    constexpr int ntx = rows_per_warp<J>() / tile_C::I;
    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);
    const int* x_qs = x;
    const float* x_df = (const float*)x_qs + 2 * MMQ_TILE_NE_K;
    const int* y_qs = y + 4;
    const float* y_df = (const float*)y;
    const half2* y_ds = (const half2*)y;
    tile_A A[ntx][MMQ_TILE_NE_K / QI8_0];
    float dA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_0];
    const int i0 = (threadIdx.y / ntx) * rows_per_warp<J>();
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            load_ldmatrix(A[n][k01 / QI8_0], x_qs + (i0 + n * tile_A::I) * SRAM_STRIDE + k0, SRAM_STRIDE);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;
                dA[n][l][k01 / QI8_0] = x_df[i * SRAM_STRIDE + k0 / QI8_0];
            }
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        if (j0 >= jmax) break;  // colunas alem das do tile: sem mma
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne / 2];
            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = DS4 ? __low2float(y_ds[j * MMQ_TILE_Y_K + k01 / QI8_1]) : y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01 / QI8_0], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) sum[(j0 / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA[n][l / 2][k01 / QI8_0] * dB[l % 2];
            }
        }
    }
}

template <int J>
static __device__ __forceinline__ void vec_dot_q8_1_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00, const int jmax) {
    typedef tile<16, 8> tile_A;
    typedef tile<8, 8> tile_B;
    typedef tile<16, 8> tile_C;
    constexpr int ntx = rows_per_warp<J>() / tile_C::I;
    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);
    const int* x_qs = x;
    const half2* x_dm = (const half2*)x_qs + 2 * MMQ_TILE_NE_K;
    const int* y_qs = y + 4;
    const half2* y_dm = (const half2*)y;
    tile_A A[ntx][MMQ_TILE_NE_K / QI8_1];
    float2 dmA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_1];
    const int i0 = (threadIdx.y / ntx) * rows_per_warp<J>();
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            const int k0 = k00 + k01;
            load_ldmatrix(A[n][k01 / QI8_1], x_qs + (i0 + n * tile_A::I) * SRAM_STRIDE + k0, SRAM_STRIDE);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
                const int k0 = k00 + k01;
                dmA[n][l][k01 / QI8_1] = __half22float2(x_dm[i * SRAM_STRIDE + k0 / QI8_1]);
            }
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        if (j0 >= jmax) break;  // colunas alem das do tile: sem mma
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_1) {
            tile_B B;
            float2 dsB[tile_C::ne / 2];
            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dsB[l] = __half22float2(y_dm[j * MMQ_TILE_Y_K + k01 / QI8_1]);
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma(C, A[n][k01 / QI8_1], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += dmA[n][l / 2][k01 / QI8_1].x * dsB[l % 2].x * C.x[l];
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] += dmA[n][l / 2][k01 / QI8_1].y * dsB[l % 2].y;
                }
            }
        }
    }
}

template <int J>
static __device__ __forceinline__ void vec_dot_q6_K_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00, const int jmax) {
    typedef tile<16, 4> tile_A;
    typedef tile<8, 4> tile_B;
    typedef tile<16, 8> tile_C;
    constexpr int ntx = rows_per_warp<J>() / tile_C::I;
    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);
    const int* x_qs = x;
    const float* x_df = (const float*)x_qs + MMQ_TILE_NE_K * 2;
    const int* x_sc = (const int*)x_df + MMQ_TILE_NE_K / QI6_K;
    const int* y_qs = y + 4;
    const float* y_df = (const float*)y;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_A::I);
    tile_A A[ntx][8];
    int scA[ntx][tile_C::ne / 2][8];
    float dA[ntx][tile_C::ne / 2];
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;
            load_ldmatrix(A[n][k01 / 4 + 0], x_qs + (i0 + n * tile_A::I) * SRAM_STRIDE + (k0 + 0), SRAM_STRIDE);
            load_ldmatrix(A[n][k01 / 4 + 1], x_qs + (i0 + n * tile_A::I) * SRAM_STRIDE + (k0 + tile_A::J), SRAM_STRIDE);
        }
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
            const int k0 = k00 + k01;
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);
                const int sc_packed = x_sc[i * SRAM_STRIDE + k0 / 16];
                const int8_t* sc = (const int8_t*)&sc_packed;
#pragma unroll
                for (int ksc = 0; ksc < (int)sizeof(int); ++ksc) scA[n][l][k01 / 4 + ksc] = sc[ksc];
            }
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);
            dA[n][l] = x_df[i * SRAM_STRIDE];
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        if (j0 >= jmax) break;
        float tmp[ntx][tile_C::ne] = {{0.0f}};
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne / 2];
            load_generic(B[0], y_qs + j0 * MMQ_TILE_Y_K + 0 + k01, MMQ_TILE_Y_K);
            load_generic(B[1], y_qs + j0 * MMQ_TILE_Y_K + tile_B::J + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01 / 4 + 0], B[0]);
                mma(C[1], A[n][k01 / 4 + 1], B[1]);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l)
                    tmp[n][l] += (C[0].x[l] * scA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * scA[n][l / 2][k01 / 4 + 1]) * dB[l % 2];
            }
        }
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) sum[(j0 / tile_C::J + n) * tile_C::ne + l] += tmp[n][l] * dA[n][l / 2];
        }
    }
}

// ------------------------------------------------------------------------------------------ kernel (mmq.cuh)
template <int TY> struct T_;
template <> struct T_<8>  { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q8_0(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<23> { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_iq4_xs(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<21> { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_iq3_s(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<12> { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q4_K(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_1_q8_1_mma<J>(x, y, s, k, jm); } };
template <> struct T_<13> { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q5_K(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_1_q8_1_mma<J>(x, y, s, k, jm); } };
template <> struct T_<14> { template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q6_K(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q6_K_q8_1_mma<J>(x, y, s, k, jm); } };

// write_back_mma: a coluna j vai para dst[ids[j]*ldd + linha] (ids[j] < 0: pula); perm4 != 0 desfaz a permutacao do
// hc_up fundido (linha e*4+s do peso = linha s*perm4+e da saida).
template <int J>
static __device__ __forceinline__ void write_back(const float* __restrict__ sum, const int* __restrict__ ids, float* __restrict__ dst,
                                                  const int ldd, const int row0, const int i_max, const int j_sup, const int perm4) {
    typedef tile<16, 8> tile_C;
    constexpr int ntx = rows_per_warp<J>() / tile_C::I;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
        if (j0 >= j_sup) break;
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
                if (j >= j_sup) continue;
                const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                if (i > i_max) continue;
                const int col = ids[j];
                if (col < 0) continue;
                int r = row0 + i;
                if (perm4) r = (r & 3) * perm4 + (r >> 2);
                dst[(long long)col * ldd + r] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
            }
        }
    }
}

// hc_up com o hc_pre fundido (o `mmq_*_h*`; perm4 do hc_up fundido, 4 streams de 2048): em vez de gravar o gate
// [col][s*2048 + e], a[col][e] = 1/4 sum_s xn[col][s*2048 + e] * sigmoid(gate[s][e]) (dsv4_hc_pre_gated), na ordem
// s = 0..3 com fma como o hc_pre_t (bit a bit igual). O tile de 128 linhas cobre 32 valores de e nos 4 streams: o gate
// passa pela memoria compartilhada (gs[j][s][e], HC_CS floats por coluna; s de 34 em 34 e colunas de 140 em 140 deixam
// a gravacao do fragmento C e a leitura por e sem conflito de banco) e cada warp faz colunas inteiras com lane = e: o xn
// e o `ha` andam em linhas de 128 B em vez de pedacos de 8 B espalhados. hk != 0: o xn nao foi gravado (`kout` do
// hc_post_norm) e `xn` aponta para o R: xn = (R * hk[col][s]) * hg[s][e], a conta do post_norm.
#define HC_CS 140
template <int J>
static __device__ __forceinline__ void write_back_hc(const float* __restrict__ sum, float* __restrict__ gs, const float* __restrict__ xn, const int ldx,
                                                     float* __restrict__ ha, const int lda, const int row0, const int col_low, const int j_sup,
                                                     const float* __restrict__ hk, const float* __restrict__ hg) {
    typedef tile<16, 8> tile_C;
    constexpr int ntx = rows_per_warp<J>() / tile_C::I;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
                const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                gs[j * HC_CS + (i & 3) * 34 + (i >> 2)] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
            }
        }
    }
    __syncthreads();
    const int e = row0 / 4 + threadIdx.x;
    constexpr int U = 4;  // colunas em voo por warp
    for (int j0 = threadIdx.y * U; j0 < j_sup; j0 += NWARPS * U) {
        float x[U][4];
#pragma unroll
        for (int u = 0; u < U; u++)
#pragma unroll
            for (int s = 0; s < 4; s++) x[u][s] = j0 + u < j_sup ? xn[(long long)(col_low + j0 + u) * ldx + s * 2048 + e] : 0.0f;
        if (hk) {
#pragma unroll
            for (int u = 0; u < U; u++)
#pragma unroll
                for (int s = 0; s < 4; s++) x[u][s] = j0 + u < j_sup ? x[u][s] * hk[(col_low + j0 + u) * 4 + s] * hg[s * 2048 + e] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (j0 + u >= j_sup) break;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; s++) acc = __fmaf_rn(x[u][s], 1.0f / (1.0f + expf(-gs[(j0 + u) * HC_CS + s * 34 + threadIdx.x])), acc);
            ha[(long long)(col_low + j0 + u) * lda + e] = 0.25f * acc;
        }
    }
}

// grid (tiles de coluna, tiles de 128 linhas, split K); com gid, (tiles de linha, tiles de coluna, split K). y = [K/128][ycols][block_q8_1_mmq].
// gid != 0 (MoE): o tile de coluna jt usa a matriz gid[jt] (w + gid*mat_bytes) e as colunas compactas
// gcl[jt] >> 8 .. + (gcl[jt] & 255) do y (as do expert; o resto do tile le colunas vizinhas e nao e escrito);
// tiles >= *ngp saem logo.
// cmap != 0: coluna compacta c -> coluna de saida cmap[c] (< 0 pula). Com gridDim.z > 1 cada fatia de K escreve
// tmp[z][col][rows] (sem cmap/perm4) e `mmq_reduce` soma.
template <int TY, int J, bool MOE, bool HCE = false>
static __device__ __forceinline__ void mmq_body(const char* __restrict__ w, long long mat_bytes, const int* __restrict__ y, float* __restrict__ dst,
        int ldd, int rows, int u_row, int nkb, int ncols, int ycols, const int* __restrict__ gid, const int* __restrict__ gcl, const int* __restrict__ ngp,
        const int* __restrict__ cmap, float* __restrict__ tmp, int perm4,
        const float* __restrict__ xn = nullptr, int ldx = 0, float* __restrict__ ha = nullptr, int lda = 0,
        const float* __restrict__ hk = nullptr, const float* __restrict__ hg = nullptr) {
    constexpr int QK = KL<TY>::QK;
    extern __shared__ int data_mul_mat_q[];
    int* ids = data_mul_mat_q;
    int* tile_y = data_mul_mat_q + J;
    constexpr int YPAD = (J * MMQ_TILE_Y_K + NWARPS * WARP - 1) / (NWARPS * WARP) * (NWARPS * WARP);
    int* tile_x = tile_y + YPAD;
    // MoE: tiles de linha mais internos (blocos vizinhos dividem o y do grupo na L2)
    // denso com mat_bytes != 0: lote de gridDim.z matrizes (a z em w + z*mat_bytes, o y dela logo depois do y da z-1, saida em
    // dst + z*ncols*ldd), K inteiro em cada; senao gridDim.z = fatias de K (split-K, parciais em tmp)
    const bool BAT = !MOE && mat_bytes != 0;
    const int jt = MOE ? blockIdx.y : blockIdx.x, it = MOE ? blockIdx.x : blockIdx.y, z = BAT ? 0 : blockIdx.z, S = BAT ? 1 : gridDim.z;
    if (BAT) {
        w += (long long)blockIdx.z * mat_bytes;
        y += (long long)blockIdx.z * (nkb * QK / QK8_1_MMQ) * ycols * (int)(sizeof(block_q8_1_mmq) / sizeof(int));
        dst += (long long)blockIdx.z * ncols * ldd;
    }
    int col_low = jt * J, j_sup = min(J, ncols - col_low);
    if (MOE) {
        if (jt >= *ngp) return;
        w += (long long)gid[jt] * mat_bytes;
        col_low = gcl[jt] >> 8;
        j_sup = gcl[jt] & 255;
    }
    const int tid = threadIdx.y * WARP + threadIdx.x;
    for (int j = tid; j < J; j += NWARPS * WARP) ids[j] = j >= j_sup ? -1 : (S > 1 || !cmap) ? col_low + j : cmap[col_low + j];
    __syncthreads();
    const int row0 = it * MMQ_I, i_max = rows - row0 - 1;
    constexpr int blocks_per_iter = MMQ_ITER_K / QK;
    const int nit = nkb / blocks_per_iter;
    const int k0 = (int)((long long)z * nit / S), k1 = (int)((long long)(z + 1) * nit / S);
    float sum[J * MMQ_I / (NWARPS * WARP)] = {0.0f};
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    const int* yb = y + col_low * sz;
    const int yl = min(J, (j_sup + 15) & ~15) * MMQ_TILE_Y_K;  // ints do y lidos: colunas do tile, de 16 em 16
    for (int kit = k0; kit < k1; ++kit) {
        const int kb0 = kit * blocks_per_iter;
        T_<TY>::template load<J>(w, tile_x, row0, i_max, u_row, kb0);
        {
            const int* by0 = yb + (long long)ycols * (kb0 * QK / QK8_1_MMQ) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += NWARPS * WARP) {
                const int l = l0 + tid;
                if (MOE ? l < yl : l0 + NWARPS * WARP <= J * MMQ_TILE_Y_K || l < J * MMQ_TILE_Y_K) tile_y[l] = by0[l];
            }
        }
        __syncthreads();
        T_<TY>::template dot<J>(tile_x, tile_y, sum, 0, MOE ? j_sup : J);  // denso: J constante, sem o teste no laco
        __syncthreads();
        {
            const int* by0 = yb + (long long)ycols * ((kb0 * QK / QK8_1_MMQ) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += NWARPS * WARP) {
                const int l = l0 + tid;
                if (MOE ? l < yl : l0 + NWARPS * WARP <= J * MMQ_TILE_Y_K || l < J * MMQ_TILE_Y_K) tile_y[l] = by0[l];
            }
        }
        __syncthreads();
        T_<TY>::template dot<J>(tile_x, tile_y, sum, MMQ_TILE_NE_K, MOE ? j_sup : J);
        __syncthreads();
    }
    if constexpr (HCE) write_back_hc<J>(sum, (float*)data_mul_mat_q, xn, ldx, ha, lda, row0, col_low, j_sup, hk, hg);
    else if (S > 1) write_back<J>(sum, ids, tmp + (long long)z * ncols * rows, rows, row0, i_max, j_sup, 0);
    else write_back<J>(sum, ids, dst, ldd, row0, i_max, j_sup, perm4);
}

#define MMQ_ARGS const char* w, long long mat_bytes, const int* y, float* dst, int ldd, int rows, int u_row, int nkb, int ncols, \
    int ycols, const int* gid, const int* gcl, const int* ngp, const int* cmap, float* tmp, int perm4
#define MMQ_PASS w, mat_bytes, y, dst, ldd, rows, u_row, nkb, ncols, ycols, gid, gcl, ngp, cmap, tmp, perm4
#define MMQ_K(NAME, TY, J) \
    extern "C" __global__ void __launch_bounds__(NWARPS * WARP, 1) mmq_##NAME##_j##J(MMQ_ARGS) { mmq_body<TY, J, false>(MMQ_PASS); }
// _m: variante MoE (tiles por expert do mmq_moe_group; mma e y so nas colunas do tile)
#define MMQ_KM(NAME, TY, J) MMQ_K(NAME, TY, J) \
    extern "C" __global__ void __launch_bounds__(NWARPS * WARP, 1) mmq_##NAME##_m##J(MMQ_ARGS) { mmq_body<TY, J, true>(MMQ_PASS); }
// _h: hc_up com o hc_pre fundido (write_back_hc; sem split K, linhas multiplas de 128)
#define MMQ_KH(NAME, TY, J)     extern "C" __global__ void __launch_bounds__(NWARPS * WARP, 1) mmq_##NAME##_h##J(MMQ_ARGS, const float* xn, int ldx, float* ha, int lda, const float* hk, const float* hg) {         mmq_body<TY, J, false, true>(MMQ_PASS, xn, ldx, ha, lda, hk, hg); }
MMQ_K(q8_0, 8, 32) MMQ_K(q8_0, 8, 64) MMQ_K(q8_0, 8, 128)
MMQ_K(q5_k, 13, 32) MMQ_K(q5_k, 13, 64) MMQ_K(q5_k, 13, 128)
MMQ_K(q6_k, 14, 32) MMQ_K(q6_k, 14, 64) MMQ_K(q6_k, 14, 128)
MMQ_KH(q6_k, 14, 32) MMQ_KH(q6_k, 14, 64) MMQ_KH(q6_k, 14, 128)
MMQ_K(iq3_s, 21, 32) MMQ_K(iq3_s, 21, 64) MMQ_K(iq3_s, 21, 128)
MMQ_KM(iq4_xs, 23, 16) MMQ_KM(iq4_xs, 23, 32) MMQ_KM(iq4_xs, 23, 64) MMQ_KM(iq4_xs, 23, 128)
MMQ_KM(q4_k, 12, 16) MMQ_KM(q4_k, 12, 32) MMQ_KM(q4_k, 12, 64) MMQ_KM(q4_k, 12, 128)

// dst[col*ldd + perm(r)] = soma das S fatias tmp[z][col][r]. grid (ceil(rows/256), ncols).
extern "C" __global__ void mmq_reduce(const float* __restrict__ tmp, int S, int ncols, int rows, float* __restrict__ dst, int ldd, int perm4) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, c = blockIdx.y;
    if (r >= rows) return;
    float s = 0.0f;
    for (int z = 0; z < S; z++) s += tmp[((long long)z * ncols + c) * rows + r];
    const int rr = perm4 ? (r & 3) * perm4 + (r >> 2) : r;
    dst[(long long)c * ldd + rr] = s;
}

// ------------------------------------------------------------------------------------------ quantize.cu
static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// quantize_mmq_q8_1 (layouts D4 e DS4). Coluna c (blockIdx.x) le a linha x + src*ldx, src = c (gcol == 0) ou
// gcol[c] >> gshift (gcol[c] < 0: zeros). sw != 0: valor = silu(x[k]) * x[k + sw] (swiglu de [gate | up]).
// ngp != 0: colunas c >= *ngp * gw saem logo. Saida y[(k/128)*ycols + c]. grid (ncols, ceil(K/512)), 128 threads.
template <bool DS4>
static __device__ __forceinline__ void quant_body(const float* __restrict__ x, int ldx, const int* __restrict__ gcol, int gshift,
        const int* __restrict__ ngp, int gw, int sw, int K, int ycols, void* __restrict__ vy) {
    const int c = blockIdx.x;
    if (ngp && c >= *ngp * gw) return;
    const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= K) return;
    long long src = c;
    bool zero = false;
    if (gcol) { const int p = gcol[c]; zero = p < 0; src = zero ? 0 : (p >> gshift); }
    const float* xr = x + src * ldx;
    float4 xi;
    if (zero) xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    else if (sw) {
        const float4 g = *(const float4*)(xr + i0), u = *(const float4*)(xr + sw + i0);
        xi = make_float4(silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w);
    } else xi = *(const float4*)(xr + i0);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32 / 8; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP));
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    float sum = 0.0f;
    if (DS4) {
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = 32 / 8; offset > 0; offset >>= 1) sum_q += __shfl_xor_sync(0xffffffff, sum_q, offset, WARP);
        sum = d * float(sum_q);
    }
    block_q8_1_mmq* y = (block_q8_1_mmq*)vy;
    const long long ib = (long long)(i0 / QK8_1_MMQ) * ycols + c;
    const int iqs = i0 % QK8_1_MMQ;
    char4* yqs4 = (char4*)y[ib].qs;
    yqs4[iqs / 4] = q;
    if (iqs % 32 == 0) {
        if (DS4) y[ib].ds4[iqs / 32] = make_half2(d, sum);
        else y[ib].d4[iqs / 32] = d;
    }
}
#define QARGS const float* x, int ldx, const int* gcol, int gshift, const int* ngp, int gw, int sw, int K, int ycols, void* vy
extern "C" __global__ void __launch_bounds__(128) mmq_quant_d4(QARGS) { quant_body<false>(x, ldx, gcol, gshift, ngp, gw, sw, K, ycols, vy); }
extern "C" __global__ void __launch_bounds__(128) mmq_quant_ds4(QARGS) { quant_body<true>(x, ldx, gcol, gshift, ngp, gw, sw, K, ycols, vy); }

// y quantizado por token ([K/128][T][144 B]) -> y das colunas compactas dos pares: dst[kb][c] = src[kb][gcol[c] >> 3], o mesmo
// resultado do quant com gather (que relia o x f32 8 vezes, um por par) copiando blocos de 144 B. Colunas c >= *ngp * gw
// ou >= np nao sao escritas (como no quant); gcol[c] < 0 zera o bloco. Um thread por pedaco de 16 B; thread = (kb, c, pedaco).
extern "C" __global__ void __launch_bounds__(256) mmq_gather_y(const int4* __restrict__ src, const int* __restrict__ gcol, const int* __restrict__ ngp,
        int gw, int nkb, int T, int np, int4* __restrict__ dst) {
    const long long idx = (long long)blockIdx.x * 256 + threadIdx.x;
    const int q = (int)(idx % 9);
    const long long r = idx / 9;
    const int c = (int)(r % np), kb = (int)(r / np);
    if (kb >= nkb || c >= *ngp * gw) return;
    const int p = gcol[c];
    dst[(r) * 9 + q] = p < 0 ? make_int4(0, 0, 0, 0) : src[((long long)kb * T + (p >> 3)) * 9 + q];
}

// ------------------------------------------------------------------------------------------ MoE: tiles por expert
// Os npair pares (token*8 + slot, ids[p] = expert) ordenados por expert em gcol (colunas compactas, sem enchimento) e
// os tiles de ate gw colunas de um mesmo expert: gid[g] = expert, gcl[g] = coluna inicial << 8 | colunas, *ngp = tiles
// (<= npair/gw + 256). A ordem dentro de um expert depende dos atomicos; cada coluna e calculada sozinha, entao o
// resultado nao muda. 1 bloco de 1024.
extern "C" __global__ void __launch_bounds__(1024) mmq_moe_group(const int* ids, int npair, int gw, int* gid, int* gcl, int* gcol, int* ngp) {
    __shared__ int cnt[256], off[256], toff[256], fill[256];
    const int tid = threadIdx.x;
    if (tid < 256) { cnt[tid] = 0; fill[tid] = 0; }
    __syncthreads();
    for (int p = tid; p < npair; p += 1024) atomicAdd(cnt + ids[p], 1);
    __syncthreads();
    if (tid == 0) { int c = 0, g = 0; for (int e = 0; e < 256; e++) { off[e] = c; toff[e] = g; c += cnt[e]; g += (cnt[e] + gw - 1) / gw; } *ngp = g; }
    __syncthreads();
    if (tid < 256) {
        const int n = cnt[tid];
        for (int k = 0; k * gw < n; k++) { gid[toff[tid] + k] = tid; gcl[toff[tid] + k] = (off[tid] + k * gw) << 8 | min(gw, n - k * gw); }
    }
    for (int p = tid; p < npair; p += 1024) { const int ex = ids[p]; gcol[off[ex] + atomicAdd(fill + ex, 1)] = p; }
}
