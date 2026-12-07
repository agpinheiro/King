// Cabeca do drafter DFlash2 (crates/king-model/src/dflash/target.rs::LocalTarget): top-16 + logits crus de N <= 7
// linhas sobre uma copia propria das linhas do output.weight Q6_K (todas, ou a lista curta: as mais frequentes + as do
// contexto, com `map` = id de cada linha), e o top-16 em dois passos.
//
// Q6_K re-arrumado na carga (LocalTarget::repack_q6k), 1680 B por linha de 2048, os mesmos bits do GGUF:
//   [0, 1024)    nibbles baixos: span s (512 colunas) em s * 256, lane L em + L * 8: dois u32; o u32 h (h = 0, 1) tem no
//                byte e o nibble da faixa 2h (bits 0-3) e da faixa 2h + 1 (bits 4-7), elemento e da faixa
//   [1024, 1536) 2 bits altos: span s em 1024 + s * 128, lane L em + L * 4: u32, byte e, bits 2j da faixa j
//   [1536, 1664) escalas int8 (grupos de 16): span s em 1536 + s * 32, lane L em + (L / 4) * 4, byte j
//   [1664, 1680) d f16 dos 8 super-blocos de 256
// A faixa j da lane L no span s sao as colunas s * 512 + j * 128 + 4 L .. + 4 (como no GEMV do dflash.cu).
#include <stdint.h>
#include <cuda_fp16.h>

typedef unsigned int u32;
#define DM 2048
#define FULL 0xffffffffu
#define NEG_INF __int_as_float(0xff800000)
#define RB 1680

__device__ __forceinline__ float ubf(u32 u, int k) { return __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440 | k)); }

// Persistente: o bloco carrega x uma vez e anda pelos ladrilhos de 32 linhas (8 warps x 4) de blockIdx.x em gridDim.x.
template <int N>
__device__ __forceinline__ void head_body(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows) {
    extern __shared__ float4 hsm[];
    float* xs = (float*)hsm;   // [N][2048], smem dinamica
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    for (int i = t; i < N * DM / 4; i += 256) ((float4*)xs)[i] = ((const float4*)x)[i];
    __syncthreads();
    const int ntile = (rows + 31) / 32;
    for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
        const int r0 = (tile * 8 + warp) * 4;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; i++) acc[i] = 0.f;
#pragma unroll 1
        for (int s = 0; s < 4; s++) {
            uint2 lo[4]; u32 hi[4], sc[4], dd[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const unsigned char* row = w + (size_t)min(r0 + r, rows - 1) * RB;
                lo[r] = __ldg((const uint2*)(row + s * 256) + lane);
                hi[r] = __ldg((const u32*)(row + 1024 + s * 128) + lane);
                sc[r] = __ldg((const u32*)(row + 1536 + s * 32) + (lane >> 2));
                dd[r] = __ldg((const u32*)(row + 1664) + s);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float4 xv[N];
#pragma unroll
                for (int n = 0; n < N; n++) xv[n] = *(const float4*)(xs + n * DM + s * 512 + j * 128 + lane * 4);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const u32 l4 = ((j < 2 ? lo[r].x : lo[r].y) >> (4 * (j & 1))) & 0x0F0F0F0Fu;
                    const u32 q = l4 | (((hi[r] >> (2 * j)) & 0x03030303u) << 4);
                    const float dv = __half2float(__ushort_as_half((unsigned short)(j < 2 ? dd[r] & 0xffffu : dd[r] >> 16)));
                    const float scale = dv * (float)(signed char)((sc[r] >> (8 * j)) & 0xffu);
                    const float q0 = ubf(q, 0) - 8388640.f, q1 = ubf(q, 1) - 8388640.f, q2 = ubf(q, 2) - 8388640.f, q3 = ubf(q, 3) - 8388640.f;
#pragma unroll
                    for (int n = 0; n < N; n++) acc[r * 8 + n] += scale * (q0 * xv[n].x + q1 * xv[n].y + q2 * xv[n].z + q3 * xv[n].w);
                }
            }
        }
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const bool up = lane & s;
#pragma unroll
            for (int i = 0; i < s; i++) {
                const float send = up ? acc[i] : acc[i + s], keep = up ? acc[i + s] : acc[i];
                acc[i] = keep + __shfl_xor_sync(FULL, send, s);
            }
        }
        const int r = lane >> 3, n = lane & 7, row = r0 + r;
        if (n < N && row < rows) y[(size_t)n * rows + row] = acc[0];
    }
}

#define HEAD1(N) extern "C" __global__ void __launch_bounds__(256) tmp_head_n##N(const unsigned char* w, const float* x, float* y, int rows) { head_body<N>(w, x, y, rows); }
HEAD1(1) HEAD1(2) HEAD1(3) HEAD1(4) HEAD1(5) HEAD1(6) HEAD1(7)

// maior (valor, -indice): o empate fica com o menor indice
__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// top-16 de um bloco de 256 threads com C candidatos por thread (v, id); escreve em ov/oi, decrescente
template <int C>
__device__ __forceinline__ void block_top16(float* v, int* id, float* ov, int* oi) {
    __shared__ float wv[8]; __shared__ int wi[8];
    __shared__ int bi;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int round = 0; round < 16; round++) {
        float mv = NEG_INF; int mi = 0x7fffffff;
#pragma unroll
        for (int c = 0; c < C; c++) if (better(v[c], id[c], mv, mi)) { mv = v[c]; mi = id[c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov2 = __shfl_xor_sync(FULL, mv, o); const int oi2 = __shfl_xor_sync(FULL, mi, o);
            if (better(ov2, oi2, mv, mi)) { mv = ov2; mi = oi2; }
        }
        if (lane == 0) { wv[warp] = mv; wi[warp] = mi; }
        __syncthreads();
        if (t == 0) {
            float b = wv[0]; int x = wi[0];
            for (int i = 1; i < 8; i++) if (better(wv[i], wi[i], b, x)) { b = wv[i]; x = wi[i]; }
            bi = x; ov[round] = b; oi[round] = x;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < C; c++) if (id[c] == bi) v[c] = NEG_INF;
        __syncthreads();
    }
}

// passo 1: grid (G, n), cada bloco o top-16 de um pedaco da linha. pv/pi [n][G][16]. `map` (ou nulo = identidade): o id
// do token de cada linha da cabeca (lista curta); o empate continua com o menor id de token.
extern "C" __global__ void __launch_bounds__(256) tmp_topk_a(const float* __restrict__ lg, float* pv, int* pi, int V, const int* __restrict__ map) {
    const int n = blockIdx.y, b = blockIdx.x, G = gridDim.x, t = threadIdx.x;
    const int per = (V + G - 1) / G, lo = b * per, hi = min(V, lo + per);
    float v[4]; int id[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const int i = lo + t + 256 * c;
        const bool ok = i < hi;
        v[c] = ok ? lg[(size_t)n * V + i] : NEG_INF;
        id[c] = ok ? (map ? map[i] : i) : 0x7fffffff;
    }
    block_top16<4>(v, id, pv + ((size_t)n * G + b) * 16, pi + ((size_t)n * G + b) * 16);
}

// passo 2: grid n, junta os G * 16 candidatos (G = 256). ids/U [n][16]
extern "C" __global__ void __launch_bounds__(256) tmp_topk_b(const float* __restrict__ pv, const int* __restrict__ pi, int* ids, float* U, int G) {
    const int n = blockIdx.x, t = threadIdx.x;
    float v[16]; int id[16];
#pragma unroll
    for (int c = 0; c < 16; c++) {
        const int i = t + 256 * c;
        const bool ok = i < G * 16;
        v[c] = ok ? pv[(size_t)n * G * 16 + i] : NEG_INF;
        id[c] = ok ? pi[(size_t)n * G * 16 + i] : 0x7fffffff;
    }
    block_top16<16>(v, id, U + n * 16, ids + n * 16);
}
