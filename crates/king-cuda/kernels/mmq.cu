// MMQ: matmul quantizado com tensor cores int8 (mma.sync) para o prefill em lote.
//
// Portado do llama.cpp (ggml/src/ggml-cuda: mmq.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh, mma.cuh, vecdotq.cuh,
// quantize.cu, mmq-few.cu), caminho Turing/Ampere. Copyright (c) 2023-2026 The ggml authors. Licenca MIT (ver THIRD_PARTY.md).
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
// ST: `w` e o estagio da smem (uma linha de NCH*16 B por linha do tile, `u` = a linha do tile), so os tipos sem cauda.
template <int TY, bool ST = false> static __device__ __forceinline__ const char* kaddr(const char* w, long long u, int o) {
    if (ST) return w + u * (KL<TY>::NCH * 16) + o;
    const char* t = w + (u >> 5) * (32 * KL<TY>::UB);
    const int lane = (int)(u & 31);
    return o < KL<TY>::NCH * 16 ? t + (o >> 4) * 512 + lane * 16 + (o & 15)
                                : t + KL<TY>::NCH * 512 + lane * KL<TY>::TL + (o - KL<TY>::NCH * 16);
}
template <int TY, bool ST = false> static __device__ __forceinline__ int kint(const char* w, long long u, int o) {
    return *(const int*)kaddr<TY, ST>(w, u, o);
}
template <int TY, bool ST = false> static __device__ __forceinline__ float khalf(const char* w, long long u, int o) {
    return __half2float(*(const half*)kaddr<TY, ST>(w, u, o));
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
// u_row < 0: matriz em L16 (`repack_l16`, nu = -u_row): blocos de 16 linhas com as unidades iu-major, a unidade (linha r, iu) em
// (r / 16) * 16 * nu + iu * 16 + r % 16.
#define UPOS(i, X) (u_row < 0 ? (long long)((row0 + (i)) >> 4) * 16 * (-u_row) + (long long)(X) * 16 + ((row0 + (i)) & 15) \
                              : (long long)(row0 + (i)) * u_row + (X))
// ST (estagiado): a unidade da linha i ja esta na smem (`w` = o estagio, ver `stage_fill`); senao e a unidade kb0 da linha i na memoria
#define RU(i) (ST ? (long long)(i) : UPOS(i, kb0))

static __device__ __forceinline__ void load_tiles_q8_0(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_tile + 2 * MMQ_TILE_NE_K);
    const int txi = threadIdx.x, kbx = txi / QI8_0, kqsx = txi % QI8_0;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int b0 = kb0 + kbx, b1 = kb0 + kbx + MMQ_TILE_NE_K / QI8_0;
        x_qs[i * SRAM_STRIDE + 0 + txi] = kint<8>(w, UPOS(i, (b0 >> 1)), 32 * (b0 & 1) + 4 * kqsx);
        x_qs[i * SRAM_STRIDE + MMQ_TILE_NE_K + txi] = kint<8>(w, UPOS(i, (b1 >> 1)), 32 * (b1 & 1) + 4 * kqsx);
    }
    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;  // 8
    constexpr int rows_per_warp = WARP / blocks_per_tile_x_row;      // 4
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min(i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / blocks_per_tile_x_row, i_max);
        const int b = kb0 + kbxd;
        x_df[i * SRAM_STRIDE + kbxd] = khalf<8>(w, UPOS(i, (b >> 1)), 64 + 2 * (b & 1));
    }
}

// Q4_K/Q5_K: escalas d*sc e -dmin*m por sub-bloco de 32 como half2 (layout Q8_1 do llama.cpp).
template <int TY, bool ST> static __device__ __forceinline__ void load_dm_q45_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    half2* x_dm = (half2*)(x_tile + 2 * MMQ_TILE_NE_K);
    constexpr int rows_per_warp = WARP / 2;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min((i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / 2) % MMQ_I, i_max);
        const long long u = RU(i);
        const int scales[3] = {kint<TY, ST>(w, u, 4), kint<TY, ST>(w, u, 8), kint<TY, ST>(w, u, 12)};
        const int ksc = threadIdx.x % 2;
        const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
        const int m32 = unpack_scales_q45_K(scales, ksc + 2);
        const uint8_t* sc8 = (const uint8_t*)&sc32;
        const uint8_t* m8 = (const uint8_t*)&m32;
        const half2 dm = *(const half2*)kaddr<TY, ST>(w, u, 0) * make_half2(1.0f, -1.0f);
#pragma unroll
        for (int l = 0; l < (int)sizeof(int); ++l) x_dm[i * SRAM_STRIDE + sizeof(int) * ksc + l] = dm * make_half2(sc8[l], m8[l]);
    }
}

template <bool ST> static __device__ __forceinline__ void load_tiles_q4_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int qs0 = kint<12, ST>(w, RU(i), 16 + 4 * txi);
        x_qs[i * SRAM_STRIDE + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i * SRAM_STRIDE + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }
    load_dm_q45_K<12, ST>(w, x_tile, row0, i_max, u_row, kb0);
}

template <bool ST> static __device__ __forceinline__ void load_tiles_q5_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const long long u = RU(i);
        const int ky = 2 * txi;
        const int ql = kint<13, ST>(w, u, 48 + 4 * txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh = kint<13, ST>(w, u, 16 + 4 * (txi % 8));
        const int qh0 = ((qh >> (2 * (txi / 8) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / 8) + 1)) << 4) & 0x10101010;
        const int kq0 = ky - ky % 16 + txi % 8 + 0;
        const int kq1 = ky - ky % 16 + txi % 8 + 8;
        x_qs[i * SRAM_STRIDE + kq0] = ql0 | qh0;
        x_qs[i * SRAM_STRIDE + kq1] = ql1 | qh1;
    }
    load_dm_q45_K<13, ST>(w, x_tile, row0, i_max, u_row, kb0);
}

static __device__ __forceinline__ void load_tiles_q6_K(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + 2 * MMQ_TILE_NE_K);
    int* x_sc = (int*)(x_df + MMQ_TILE_NE_K / QI6_K);
    const int txi = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const long long u = UPOS(i, kb0);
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
        x_df[i * SRAM_STRIDE] = khalf<14>(w, UPOS(i, kb0), 208);
    }
    constexpr int rows_per_warp = WARP / 4;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min((i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / (MMQ_TILE_NE_K / 8)) % MMQ_I, i_max);
        x_sc[i * SRAM_STRIDE + threadIdx.x % 4] = kint<14>(w, UPOS(i, kb0), 192 + 4 * (threadIdx.x % (MMQ_TILE_NE_K / 8)));
    }
}

template <bool ST> static __device__ __forceinline__ void load_tiles_iq3_s(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    constexpr int threads_per_row = 8, nrows = WARP / threads_per_row;  // (MMQ_ITER_K / (4 * QR3_S)) / 2
    const int kqsx = threadIdx.x % threads_per_row;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * nrows) {
        const int i = min(i0 + (int)threadIdx.y * nrows + (int)threadIdx.x / threads_per_row, i_max);
        const long long u = RU(i);
        const int2 qs_packed = make_int2(kint<21, ST>(w, u, 8 * kqsx), kint<21, ST>(w, u, 8 * kqsx + 4));
        const uint8_t* qs = (const uint8_t*)&qs_packed;
        const int qh = *(const uint8_t*)kaddr<21, ST>(w, u, 64 + kqsx);
        const int signs_packed_32 = kint<21, ST>(w, u, 72 + 4 * kqsx);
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
        const int ls = 1 + 2 * ((*(const uint8_t*)kaddr<21, ST>(w, u, 104 + kqsx / 2) >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
        x_df[i * SRAM_STRIDE + kqsx] = ls * khalf<21, ST>(w, u, 108);
    }
}

static __device__ __forceinline__ void load_tiles_iq4_xs(const char* w, int* x_tile, int row0, int i_max, int u_row, int kb0) {
    int* x_qs = x_tile;
    float* x_df = (float*)(x_qs + MMQ_TILE_NE_K * 2);
    const int kqsx = threadIdx.x;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS) {
        const int i = min(i0 + (int)threadIdx.y, i_max);
        const int aux_q4 = kint<23>(w, UPOS(i, kb0), 4 * kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;
        x_qs[i * SRAM_STRIDE + k0 + 0] = v.x;
        x_qs[i * SRAM_STRIDE + k0 + 4] = v.y;
    }
    constexpr int rows_per_warp = WARP / 8;
#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += NWARPS * rows_per_warp) {
        const int i = min(i0 + (int)threadIdx.y * rows_per_warp + (int)threadIdx.x / (MMQ_TILE_NE_K / 4), i_max);
        const long long u = UPOS(i, kb0);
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
template <> struct T_<8>  { static constexpr bool STG = false;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q8_0(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<23> { static constexpr bool STG = false;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_iq4_xs(w, t, r, im, ur, kb); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<21> { static constexpr bool STG = true;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_iq3_s<false>(w, t, r, im, ur, kb); }
                            static __device__ __forceinline__ void loadS(const char* g, int* t, int im) { load_tiles_iq3_s<true>(g, t, 0, im, 0, 0); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_0_q8_1_mma<J, false>(x, y, s, k, jm); } };
template <> struct T_<12> { static constexpr bool STG = true;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q4_K<false>(w, t, r, im, ur, kb); }
                            static __device__ __forceinline__ void loadS(const char* g, int* t, int im) { load_tiles_q4_K<true>(g, t, 0, im, 0, 0); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_1_q8_1_mma<J>(x, y, s, k, jm); } };
template <> struct T_<13> { static constexpr bool STG = true;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q5_K<false>(w, t, r, im, ur, kb); }
                            static __device__ __forceinline__ void loadS(const char* g, int* t, int im) { load_tiles_q5_K<true>(g, t, 0, im, 0, 0); }
                            template <int J> static __device__ __forceinline__ void dot(const int* x, const int* y, float* s, int k, int jm) { vec_dot_q8_1_q8_1_mma<J>(x, y, s, k, jm); } };
template <> struct T_<14> { static constexpr bool STG = false;
                            template <int J> static __device__ __forceinline__ void load(const char* w, int* t, int r, int im, int ur, int kb) { load_tiles_q6_K(w, t, r, im, ur, kb); }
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

static __device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
static __device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// A unidade kb0 das 128 linhas do tile (clampadas em i_max) para o estagio: linha i em stg + i * NCH * 16, os pedacos de 16 B do layout.
template <int TY> static __device__ __forceinline__ void stage_fill(const char* w, char* stg, int row0, int i_max, int u_row, int kb0) {
    constexpr int NCH = KL<TY>::NCH, N = MMQ_I * NCH;
    const int tid = threadIdx.y * WARP + threadIdx.x;
#pragma unroll
    for (int c0 = 0; c0 < N; c0 += NWARPS * WARP) {
        const int c = c0 + tid;
        if (c < N) cp_async16(stg + c * 16, kaddr<TY>(w, UPOS(min(c / NCH, i_max), kb0), (c % NCH) * 16));
    }
}

// O laco de K de um tile estagiado: iteracoes [k0, k1) de 256 valores, sum += w[linhas row0..] * y. Cada iteracao: a unidade do peso
// (cp.async para `stg`) e as duas metades do y (tile_y, tile_y2) chegam enquanto os mma da anterior rodam; so a conversao do
// estagio para o tile_x fica exposta. `yb` = y na primeira coluna do tile.
template <int TY, int J, bool MOE>
static __device__ __forceinline__ void stg_loop(const char* __restrict__ w, const int* __restrict__ yb, int ycols, int* tile_y, int* tile_y2, int* tile_x,
        char* stg, float* sum, int row0, int i_max, int u_row, int k0, int k1, int j_sup, int yl) {
    constexpr int QK = KL<TY>::QK, blocks_per_iter = MMQ_ITER_K / QK, sz = sizeof(block_q8_1_mmq) / sizeof(int);
    const int tid = threadIdx.y * WARP + threadIdx.x;
    // metade h (0/1) do y da iteracao kb0 -> buf (16 B por cp.async)
    auto ycp = [&](int* buf, int h, int kb0) {
        const int* by0 = yb + (long long)ycols * ((kb0 * QK / QK8_1_MMQ) * sz + h * sz);
#pragma unroll
        for (int l0 = 0; l0 < J * MMQ_TILE_Y_K / 4; l0 += NWARPS * WARP) {
            const int l = l0 + tid;
            if (l < J * MMQ_TILE_Y_K / 4 && (!MOE || 4 * l < yl)) cp_async16(buf + 4 * l, by0 + 4 * l);
        }
    };
    if (k0 < k1) { stage_fill<TY>(w, stg, row0, i_max, u_row, k0 * blocks_per_iter); ycp(tile_y, 0, k0 * blocks_per_iter); }
    for (int kit = k0; kit < k1; ++kit) {
        const int kb0 = kit * blocks_per_iter, kbn = kb0 + blocks_per_iter;
        cp_async_wait_all();
        __syncthreads();  // unidade kit e y da metade 0 no smem; os mma da iteracao anterior acabaram
        ycp(tile_y2, 1, kb0);
        T_<TY>::loadS(stg, tile_x, i_max);
        __syncthreads();  // tile_x pronto, estagio livre
        if (kit + 1 < k1) stage_fill<TY>(w, stg, row0, i_max, u_row, kbn);
        T_<TY>::template dot<J>(tile_x, tile_y, sum, 0, MOE ? j_sup : J);
        cp_async_wait_all();
        __syncthreads();  // tile_y livre; y da metade 1 e a unidade seguinte chegaram
        if (kit + 1 < k1) ycp(tile_y, 0, kbn);
        T_<TY>::template dot<J>(tile_x, tile_y2, sum, MMQ_TILE_NE_K, MOE ? j_sup : J);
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
    // STG (Q4_K, Q5_K, IQ3_S): a unidade seguinte do peso (cp.async para o estagio `stg`) e as duas metades do y (tile_y, tile_y2)
    // chegam enquanto os mma da atual rodam; so a conversao do estagio para o tile_x fica exposta.
    constexpr bool STG = T_<TY>::STG;
    int* tile_y2 = tile_y + YPAD;
    int* tile_x = STG ? tile_y2 + YPAD : tile_y + YPAD;
    char* stg = (char*)(tile_x + MMQ_I * SRAM_STRIDE);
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
    if constexpr (STG) {
        stg_loop<TY, J, MOE>(w, yb, ycols, tile_y, tile_y2, tile_x, stg, sum, row0, i_max, u_row, k0, k1, j_sup, yl);
    } else {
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

// ------------------------------------------------------------------------------------------ mmq-few.cu
// mul_mat_q_few do llama.cpp (ggml/src/ggml-cuda/mmq-few.cu, caminho NVIDIA, MIT): 1..24 colunas, int8 MMA, tile de 16 linhas
// do peso (32 no "tall"), 4 warps dividindo K em unidades de 256 e um anel de cp.async por warp. Diferencas para o original:
// - o peso e o layout repacked do King: os 16 B de uma unidade ficam espalhados pelos planos do tile (`kaddr`), entao cada
//   pedaco de 16 B vem do seu endereco e a unidade chega na smem contigua, alinhada a 16 B (acaba o caso "unaligned"). A cauda
//   (Q6_K: o `d`, 2 B; IQ4_XS: d/escalas, 8 B) sai por cp.async de 4/8 B no pedaco extra NS-1 da unidade;
// - sem MUL_MAT_ID, NVFP4, WMMA, PDL; so o Q4_K, Q5_K, Q6_K, IQ3_S e IQ4_XS; K inteiro por launch, lote de matrizes em z.
// - o y vem do `mmq_few_quant` (a `quantize_mmq_few_q8_1`): int8 por sub-bloco de 32 no layout dos fragmentos da MMA.
#define FEW_NROWS 16
#define FEW_NWARPS 4
#define FEW_NCOLS 8
#define FEW_Y_INT4 (4 * WARP + 16)  // int4 por unidade de 256 e grupo de 8 colunas

template <int TY> struct FewL {
    enum { NCH = KL<TY>::NCH, TL = KL<TY>::TL, NS = KL<TY>::NCH + (KL<TY>::TL > 0 ? 1 : 0), DS4 = TY == 12 || TY == 13 };
};
// unidades por estagio do anel: 1 no Q6_K, com 3 grupos de colunas (registros) e no tile de 32 linhas, senao 2
template <int TY, int NCG, int NMT> struct FewC {
    enum { NU = (TY == 14 || NCG > 2 || NMT > 1) ? 1 : 2, NSTAGES = TY == 14 ? 3 : 2, NCHS = NU * FewL<TY>::NS,
           STRIDE = 16 * (NCHS | 1),  // numero impar de pedacos de 16 B por linha: sem conflito de banco no ldmatrix das lanes
           STAGE = NMT * FEW_NROWS * STRIDE, SMEM = FEW_NWARPS * NSTAGES * STAGE };
};

static __device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
// pesos do few: L2::256B pede ao L2 setores de 256 B (verify de 16: -1 ms de 32; 128B e 64B rendem igual; no GEMV do decode, nada)
static __device__ __forceinline__ void cp_async16w(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
template <int N> static __device__ __forceinline__ void cp_async_ca(unsigned dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(dst), "l"(src), "n"(N));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> static __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

struct few_y { int4 qs[4]; int4 ds[4]; };

static __device__ __forceinline__ void few_load_y(few_y& yf, const int4* y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) yf.qs[j] = y[j * WARP + threadIdx.x];
#pragma unroll
    for (int j = 0; j < 4; ++j) yf.ds[j] = y[4 * WARP + 4 * (threadIdx.x % 4) + j];
}
static __device__ __forceinline__ int2 few_b(const few_y& yf, const int s) {
    const int4 q = yf.qs[s / 2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}
template <bool DS4> static __device__ __forceinline__ float2 few_d(const few_y& yf, const int s) {
    if constexpr (!DS4) {
        const float* d = (const float*)&yf.ds[s / 2];
        return make_float2(d[2 * (s % 2) + 0], d[2 * (s % 2) + 1]);
    } else {
        const half2* ds = (const half2*)&yf.ds[s / 2];
        return make_float2(__low2float(ds[2 * (s % 2) + 0]), __low2float(ds[2 * (s % 2) + 1]));
    }
}
static __device__ __forceinline__ float2 few_sum(const few_y& yf, const int s) {
    const half2* ds = (const half2*)&yf.ds[s / 2];
    return make_float2(__high2float(ds[2 * (s % 2) + 0]), __high2float(ds[2 * (s % 2) + 1]));
}

// C = A(16x32) B(32x8): lo/hi = linhas g e g+8 (k = 4t.. e 16+4t..); C[0..1] linha g colunas 2t, 2t+1; C[2..3] linha g+8.
static __device__ __forceinline__ void few_mma(int (&C)[4], const int (&lo)[2], const int (&hi)[2], const int2 b) {
    C[0] = C[1] = C[2] = C[3] = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3]) : "r"(lo[0]), "r"(lo[1]), "r"(hi[0]), "r"(hi[1]), "r"(b.x), "r"(b.y));
}
static __device__ __forceinline__ void few_mma_k16(int (&C)[4], const int (&a)[2], const int b) {
    C[0] = C[1] = C[2] = C[3] = 0;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
}

// float(v) exato para |v| < 2^22 sem I2F (na sm_86, 16 por ciclo por SM, na fila do LDS): um IADD e um FADD. O C da mma
// (|C| <= 32*127*127) e as escalas cabem. No few a 16 colunas: gate+up de 583 para 591 GB/s.
static __device__ __forceinline__ float i2f_small(const int v) { return __int_as_float(v + 0x4B400000) - 12582912.0f; }

// sum_d += d * (C * ls) do sub-bloco s para todos os grupos de colunas; ls = escalas das duas linhas
template <bool DS4, int NCG>
static __device__ __forceinline__ void few_mma_add(const int (&lo)[2], const int (&hi)[2], const int (&ls)[2], const few_y (&yf)[NCG], const int s, float (&sum_d)[NCG][4]) {
#pragma unroll
    for (int c = 0; c < NCG; ++c) {
        int C[4];
        few_mma(C, lo, hi, few_b(yf[c], s));
        const float2 d = few_d<DS4>(yf[c], s);
        const float l0 = i2f_small(ls[0]), l1 = i2f_small(ls[1]);
        sum_d[c][0] += (d.x * l0) * i2f_small(C[0]);
        sum_d[c][1] += (d.y * l0) * i2f_small(C[1]);
        sum_d[c][2] += (d.x * l1) * i2f_small(C[2]);
        sum_d[c][3] += (d.y * l1) * i2f_small(C[3]);
    }
}
// escala por 16 valores (Q6_K): um mma k=16 por metade do sub-bloco; os bytes 0 e 1 de sc[r] sao as escalas das metades
template <int NCG>
static __device__ __forceinline__ void few_mma_k16_add(const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const few_y (&yf)[NCG], const int s, float (&sum_d)[NCG][4]) {
    const int sc_lo[2] = {(int8_t)sc[0], (int8_t)sc[1]};
    const int sc_hi[2] = {(int8_t)(sc[0] >> 8), (int8_t)(sc[1] >> 8)};
#pragma unroll
    for (int c = 0; c < NCG; ++c) {
        const int2 b = few_b(yf[c], s);
        int Cl[4], Ch[4];
        few_mma_k16(Cl, lo, b.x);
        few_mma_k16(Ch, hi, b.y);
        const float2 d = few_d<false>(yf[c], s);
        sum_d[c][0] += d.x * float(Cl[0] * sc_lo[0] + Ch[0] * sc_hi[0]);
        sum_d[c][1] += d.y * float(Cl[1] * sc_lo[0] + Ch[1] * sc_hi[0]);
        sum_d[c][2] += d.x * float(Cl[2] * sc_lo[1] + Ch[2] * sc_hi[1]);
        sum_d[c][3] += d.y * float(Cl[3] * sc_lo[1] + Ch[3] * sc_hi[1]);
    }
}
template <int NCG>
static __device__ __forceinline__ void few_add_scaled(float (&sum)[NCG][4], const float (&d)[2], const float (&sum_d)[NCG][4]) {
#pragma unroll
    for (int c = 0; c < NCG; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l) sum[c][l] += d[l / 2] * sum_d[c][l];
}

// vec_dot: uma unidade de 256 valores das 16 linhas do warp; x[0], x[1] = a unidade (na smem, 16 B alinhada) das linhas g e g+8
// da lane (g, t). A lane decodifica os valores [4t, 4t+4) e [16+4t, 16+4t+4) de cada sub-bloco (seus fragmentos A).
template <int TY, int NCG>
static __device__ __forceinline__ void few_dot_q45_K(const char* const (&x)[2], const few_y (&yf)[NCG], float (&sum)[NCG][4]) {
    const int t = threadIdx.x % 4;
    int qs[2][4][2];
    [[maybe_unused]] int qh[2][2];  // Q5_K: o bit s e o bit alto do sub-bloco s
    int sc[2][2], mn[2][2];
    float d[2], dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int* qp = (const int*)(x[r] + (TY == 13 ? 48 : 16));
#pragma unroll
        for (int j = 0; j < 4; ++j) { qs[r][j][0] = qp[8 * j + t]; qs[r][j][1] = qp[8 * j + 4 + t]; }
        if constexpr (TY == 13) { qh[r][0] = ((const int*)(x[r] + 16))[t]; qh[r][1] = ((const int*)(x[r] + 16))[4 + t]; }
        const int4 hdr = *(const int4*)x[r];  // dm e os 12 bytes de escalas
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(*(const half2*)x[r]);
        d[r] = dm.x;
        dmin[r] = dm.y;
    }
    float sum_d[NCG][4] = {{0.0f}}, sum_m[NCG][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j = s / 2, shift = 4 * (s % 2);
        int lo[2], hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (TY == 13) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int ls[2] = {(sc[0][s / 4] >> (8 * (s % 4))) & 0xFF, (sc[1][s / 4] >> (8 * (s % 4))) & 0xFF};
        const float m0 = i2f_small((mn[0][s / 4] >> (8 * (s % 4))) & 0xFF);
        const float m1 = i2f_small((mn[1][s / 4] >> (8 * (s % 4))) & 0xFF);
        few_mma_add<true>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            const float2 sm = few_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < NCG; ++c)
#pragma unroll
        for (int l = 0; l < 4; ++l) sum[c][l] += d[l / 2] * sum_d[c][l] - dmin[l / 2] * sum_m[c][l];
}

// Q6_K: escala por 16 valores. par = bit r: a unidade da linha r tem lane impar no tile (o `d` esta na meia palavra alta).
template <int NCG>
static __device__ __forceinline__ void few_dot_q6_K(const char* const (&x)[2], const unsigned par, const few_y (&yf)[NCG], float (&sum)[NCG][4]) {
    const int t = threadIdx.x % 4;
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) d[r] = __half2float(*(const half*)(x[r] + 208 + 2 * ((par >> r) & 1)));
    float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2], qh[2][2], sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = ((const int*)(x[r] + 64 * n + 32 * k))[t];
                ql[r][k][1] = ((const int*)(x[r] + 64 * n + 32 * k + 16))[t];
            }
            qh[r][0] = ((const int*)(x[r] + 128 + 32 * n))[t];
            qh[r][1] = ((const int*)(x[r] + 128 + 32 * n + 16))[t];
            sc[r][0] = ((const int*)(x[r] + 192 + 8 * n))[0];
            sc[r][1] = ((const int*)(x[r] + 192 + 8 * n))[1];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4 * n + j;
            int lo[2], hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4 * (j / 2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2 * j)) & 0x03030303) << 4), 0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4 * (j / 2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2 * j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_s[2] = {sc[0][j / 2] >> (16 * (j % 2)), sc[1][j / 2] >> (16 * (j % 2))};  // escalas 2s e 2s+1
            few_mma_k16_add(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    few_add_scaled(sum, d, sum_d);
}

template <int NCG>
static __device__ __forceinline__ void few_dot_iq4_xs(const char* const (&x)[2], const few_y (&yf)[NCG], float (&sum)[NCG][4]) {
    const int t = threadIdx.x % 4;
    float d[2];
    int scales_h[2], scales_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {  // cauda na smem: [d | scales_h | scales_l]
        d[r] = __half2float(*(const half*)(x[r] + 128));
        scales_h[r] = *(const unsigned short*)(x[r] + 130);
        scales_l[r] = *(const int*)(x[r] + 132);
    }
    float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2], hi[2], ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int2 v = get_int_from_table_16(((const int*)(x[r] + 16 * s))[t], kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            ls[r] = (((scales_l[r] >> (4 * s)) & 0x0F) | (((scales_h[r] >> (2 * s)) & 0x03) << 4)) - 32;
        }
        few_mma_add<false>(lo, hi, ls, yf, s, sum_d);
    }
    few_add_scaled(sum, d, sum_d);
}

template <int NCG>
static __device__ __forceinline__ void few_dot_iq3_s(const char* const (&x)[2], const few_y (&yf)[NCG], float (&sum)[NCG][4]) {
    const int t = threadIdx.x % 4;
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) d[r] = __half2float(*(const half*)(x[r] + 108));
    float sum_d[NCG][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2], hi[2], ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint8_t* qs = (const uint8_t*)x[r];
            const int qh = qs[64 + s];
            // os valores [4k, 4k+4) de um sub-bloco vem da entrada k da grade; sinais nos bits 4*(k%2) do byte k/2
            const int k_lo = t, k_hi = 4 + t;
            const int grid_lo = iq3s_grid[qs[8 * s + k_lo] | (((qh >> k_lo) & 1) << 8)];
            const int grid_hi = iq3s_grid[qs[8 * s + k_hi] | (((qh >> k_hi) & 1) << 8)];
            const int sign_lo = (qs[72 + 4 * s + k_lo / 2] >> (4 * (k_lo % 2))) & 0x0F;
            const int sign_hi = (qs[72 + 4 * s + k_hi / 2] >> (4 * (k_hi % 2))) & 0x0F;
            const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
            const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 1 + 2 * ((qs[104 + s / 2] >> (4 * (s % 2))) & 0x0F);
        }
        few_mma_add<false>(lo, hi, ls, yf, s, sum_d);
    }
    few_add_scaled(sum, d, sum_d);
}

template <int TY, int NCG>
static __device__ __forceinline__ void few_dot(const char* const (&x)[2], const unsigned par, const few_y (&yf)[NCG], float (&sum)[NCG][4]) {
    if constexpr (TY == 12 || TY == 13) few_dot_q45_K<TY, NCG>(x, yf, sum);
    else if constexpr (TY == 14) few_dot_q6_K<NCG>(x, par, yf, sum);
    else if constexpr (TY == 21) few_dot_iq3_s<NCG>(x, yf, sum);
    else few_dot_iq4_xs<NCG>(x, yf, sum);
}

// grid (ceil(rows / (NMT*16)), 1, nmat), bloco (32, 4). Matriz z em w + z*mat_bytes, o y dela (nunits*NCG*FEW_Y_INT4 int4) logo
// depois do da z-1, saida em dst + z*ncols*ldd. rows = linhas, nu = unidades de 256 por linha (u_row), multiplo das do estagio.
template <int TY, int NCG, int NMT>
static __device__ __forceinline__ void few_body(const char* __restrict__ w, long long mat_bytes, const int4* __restrict__ y, float* __restrict__ dst,
                                                const int nu, const int rows, const int ncols, const int ldd, const int lay) {
    typedef FewC<TY, NCG, NMT> C;
    typedef FewL<TY> L;
    constexpr int NU = C::NU, NSTAGES = C::NSTAGES, NCHS = C::NCHS, STRIDE = C::STRIDE, STAGE = C::STAGE;
    constexpr int NCOPIES = NMT * FEW_NROWS * NCHS;
    extern __shared__ __align__(16) char data_few[];
    char* ring = data_few + threadIdx.y * NSTAGES * STAGE;
    w += (long long)blockIdx.z * mat_bytes;
    y += (long long)blockIdx.z * nu * NCG * FEW_Y_INT4;
    dst += (long long)blockIdx.z * ncols * ldd;
    const int row0 = blockIdx.x * NMT * FEW_NROWS;
    const int iu_begin = NU * threadIdx.y, iu_step = NU * FEW_NWARPS;

    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned dst_stage = (unsigned)__cvta_generic_to_shared(ring + stage * STAGE);
#pragma unroll
        for (int c0 = 0; c0 < NCOPIES; c0 += WARP) {
            const int c = c0 + threadIdx.x;
            if (NCOPIES % WARP == 0 || c < NCOPIES) {
                const int i = c / NCHS, rem = c % NCHS, k = rem / L::NS, ic = rem % L::NS;
                const int r = min(row0 + i, rows - 1);
                const long long u = lay ? (long long)(r >> 4) * 16 * nu + (long long)(iu0 + k) * 16 + (r & 15) : (long long)r * nu + iu0 + k;
                const char* t = w + (u >> 5) * (32 * KL<TY>::UB);
                const int lane = (int)(u & 31);
                const unsigned d = dst_stage + i * STRIDE + k * 16 * L::NS + 16 * ic;
                if (ic < L::NCH) cp_async16w(d, t + ic * 512 + lane * 16);
                else if constexpr (L::TL == 2) cp_async_ca<4>(d, t + L::NCH * 512 + (lane >> 1) * 4);  // Q6_K: a palavra com o d
                else if constexpr (L::TL == 8) cp_async_ca<8>(d, t + L::NCH * 512 + lane * 8);
            }
        }
    };

#pragma unroll
    for (int stage = 0; stage < NSTAGES - 1; ++stage) {
        const int iu0 = iu_begin + stage * iu_step;
        if (iu0 < nu) load_stage(stage, iu0);
        cp_async_commit();
    }
    auto load_y = [&](few_y (&yf)[NCG], const int iu) {
#pragma unroll
        for (int c = 0; c < NCG; ++c) few_load_y(yf[c], y + ((long long)iu * NCG + c) * FEW_Y_INT4);
    };
    // os fragmentos seguintes do y vem logo depois dos MMA que usam os atuais (antes e mais lento)
    few_y yf[NU][NCG];
    if (iu_begin < nu) {
#pragma unroll
        for (int k = 0; k < NU; ++k) load_y(yf[k], iu_begin + k);
    }
    float sum[NMT][NCG][4] = {{{0.0f}}};
    for (int iter = 0, iu0 = iu_begin; iu0 < nu; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (NSTAGES - 1) * iu_step;
        if (iu_load < nu) load_stage((iter + NSTAGES - 1) % NSTAGES, iu_load);
        cp_async_commit();
        const bool has_next = iu0 + iu_step < nu;
        cp_async_wait<NSTAGES - 1>();
        __syncwarp();
        const char* xs = ring + (iter % NSTAGES) * STAGE;
#pragma unroll
        for (int k = 0; k < NU; ++k) {
#pragma unroll
            for (int m = 0; m < NMT; ++m) {
                const char* const xr[2] = {xs + (FEW_NROWS * m + threadIdx.x / 4 + 0) * STRIDE + k * 16 * L::NS,
                                           xs + (FEW_NROWS * m + threadIdx.x / 4 + 8) * STRIDE + k * 16 * L::NS};
                unsigned par = 0;
                if constexpr (TY == 14) {  // paridade da lane da unidade (u & 1) das linhas g e g+8 (as lidas, presas na ultima linha)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const unsigned ro = (unsigned)min(row0 + FEW_NROWS * m + (int)threadIdx.x / 4 + 8 * r, rows - 1);
                        par |= ((lay ? (unsigned)(ro & 15) : ro * (unsigned)nu + (unsigned)(iu0 + k)) & 1u) << r;  // L16: u = ... + iu * 16 + ro % 16
                    }
                }
                few_dot<TY, NCG>(xr, par, yf[k], sum[m]);
            }
            if (has_next) load_y(yf[k], iu0 + iu_step + k);
        }
        __syncwarp();  // o estagio e sobrescrito na proxima iteracao
    }
    cp_async_wait<0>();

    // soma das 4 warps (uma so matriz plana de acumuladores) na warp 0; reusa a smem do anel
    constexpr int NSUM = NMT * NCG * 4;
    float* sum_flat = &sum[0][0][0];
    float* buf_sum = (float*)data_few;
    __syncthreads();
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < NSUM; ++i) buf_sum[((threadIdx.y - 1) * NSUM + i) * WARP + threadIdx.x] = sum_flat[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int wv = 0; wv < FEW_NWARPS - 1; ++wv)
#pragma unroll
        for (int i = 0; i < NSUM; ++i) sum_flat[i] += buf_sum[(wv * NSUM + i) * WARP + threadIdx.x];
#pragma unroll
    for (int m = 0; m < NMT; ++m)
#pragma unroll
        for (int c = 0; c < NCG; ++c)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + FEW_NROWS * m + (l / 2) * 8 + (int)threadIdx.x / 4;
                const int j = c * FEW_NCOLS + (threadIdx.x % 4) * 2 + (l % 2);
                if (i < rows && j < ncols) dst[(long long)j * ldd + i] = sum[m][c][l];
            }
}

#define FEW_K(NAME, TY, NCG, NMT) \
    extern "C" __global__ void __launch_bounds__(FEW_NWARPS * WARP, 1) few_##NAME##_c##NCG##t##NMT( \
        const char* w, long long mat_bytes, const int4* y, float* dst, int nu, int rows, int ncols, int ldd, int lay) { \
        few_body<TY, NCG, NMT>(w, mat_bytes, y, dst, nu, rows, ncols, ldd, lay); }
#define FEW_KT(NAME, TY) FEW_K(NAME, TY, 1, 1) FEW_K(NAME, TY, 2, 1) FEW_K(NAME, TY, 3, 1) FEW_K(NAME, TY, 2, 2)
FEW_KT(q4_k, 12) FEW_KT(q5_k, 13) FEW_KT(iq3_s, 21) FEW_KT(iq4_xs, 23)
FEW_K(q6_k, 14, 1, 1) FEW_K(q6_k, 14, 2, 1) FEW_K(q6_k, 14, 3, 1)  // Q6_K: sem tall (duas pecas de 32 linhas nao cabem na SM)

// quantize_mmq_few_q8_1 (D4 e DS4): cada thread quantiza 4 valores de uma coluna; coluna c = blockIdx.x (< ncols arredondado a 8,
// as de fora saem zeradas), valores [i0, i0+4) com i0 = (128*blockIdx.y + tid)*4. sw != 0: valor = silu(x[k]) * x[k + sw].
// Saida y[(unidade*NCG + c/8)*FEW_Y_INT4]: qs int4[4][32] ([j][lane] = fragmentos B dos sub-blocos 2j e 2j+1 da lane (g, t): os
// valores [4t, 4t+4) e [16+4t, ..) da coluna g), depois ds int4[4][4] ([t][j] = d, ou (d, soma) em half2 no DS4, das colunas 2t e
// 2t+1 do sub-bloco 2j e depois 2j+1). grid (ncols arredondado a 8, ceil(K/512)), 128 threads.
template <bool DS4>
static __device__ __forceinline__ void few_quant_body(const float* __restrict__ x, int ldx, int sw, int ncols, int K, int4* __restrict__ vy) {
    const int c = blockIdx.x;
    const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= K) return;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c < ncols) {
        const float* xr = x + (long long)c * ldx;
        if (sw) {
            const float4 g = *(const float4*)(xr + i0), u = *(const float4*)(xr + sw + i0);
            xi = make_float4(silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w);
        } else xi = *(const float4*)(xr + i0);
    }
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset, WARP));
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    float sum = 0.0f;
    if (DS4) {
        int sq = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, offset, WARP);
        sum = d * float(sq);
    }
    const int iu = i0 % 256, s = iu / 32, k = iu % 32, g = c % FEW_NCOLS;
    int4* yg = vy + ((long long)(i0 / 256) * (gridDim.x / FEW_NCOLS) + c / FEW_NCOLS) * FEW_Y_INT4;
    ((int*)(yg + (s / 2) * WARP + 4 * g + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int*)&q;
    if (k == 0) {
        int4* ds = yg + 4 * WARP + 4 * (g / 2) + s / 2;
        if (DS4) ((half2*)ds)[2 * (s % 2) + g % 2] = make_half2(d, sum);
        else ((float*)ds)[2 * (s % 2) + g % 2] = d;
    }
}
extern "C" __global__ void __launch_bounds__(128) few_quant_d4(const float* x, int ldx, int sw, int ncols, int K, int4* vy) { few_quant_body<false>(x, ldx, sw, ncols, K, vy); }
extern "C" __global__ void __launch_bounds__(128) few_quant_ds4(const float* x, int ldx, int sw, int ncols, int K, int4* vy) { few_quant_body<true>(x, ldx, sw, ncols, K, vy); }
