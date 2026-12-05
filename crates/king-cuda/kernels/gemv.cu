// GEMV direto dos bytes quantizados do GGUF (F2: correto primeiro, sem quantizar a ativacao).
// Um warp por linha de saida; cada lane acumula em f32 e o warp reduz por shuffle.
// Layouts e matematica portados de ggml-quants.c (dequantize_row_*), mesma ordem de operacoes do
// king-quant (referencia CPU).
#include <stdint.h>
#include <cuda_fp16.h>

typedef unsigned char u8;

__constant__ signed char KV_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Leituras byte a byte: blocos de 18/34/210/... bytes nao garantem alinhamento de 2/4.
__device__ __forceinline__ float rd_h(const u8* p) {
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

// ggml get_scale_min_k4
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Tipos (ids ggml): 0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 20 IQ4_NL, 23 IQ4_XS, 30 BF16.

// Produto escalar parcial da lane com a linha `row`; `cols` multiplo do bloco.
template <int TY>
__device__ __forceinline__ float lane_dot(const u8* row, const float* x, int cols, int lane) {
    float acc = 0.f;
    if (TY == 0) {
        const float* w = (const float*)row;
        for (int i = lane; i < cols; i += 32) acc += w[i] * x[i];
    } else if (TY == 1) {
        for (int i = lane; i < cols; i += 32) acc += rd_h(row + 2 * i) * x[i];
    } else if (TY == 30) {
        for (int i = lane; i < cols; i += 32)
            acc += __uint_as_float(((unsigned)(row[2 * i] | (row[2 * i + 1] << 8))) << 16) * x[i];
    } else if (TY == 8) {
        for (int b = 0; b < cols / 32; b++) {
            const u8* p = row + (size_t)b * 34;
            acc += rd_h(p) * (float)(signed char)p[2 + lane] * x[b * 32 + lane];
        }
    } else if (TY == 20) {
        for (int b = 0; b < cols / 32; b++) {
            const u8* p = row + (size_t)b * 18;
            int q = lane < 16 ? (p[2 + lane] & 0xf) : (p[2 + lane - 16] >> 4);
            acc += rd_h(p) * (float)KV_IQ4NL[q] * x[b * 32 + lane];
        }
    } else {
        // super-blocos de 256: a lane cuida dos elementos lane, lane+32, ... lane+224
        const int bs = TY == 12 ? 144 : TY == 13 ? 176 : TY == 14 ? 210 : 136;
        for (int b = 0; b < cols / 256; b++) {
            const u8* p = row + (size_t)b * bs;
            const float* xb = x + b * 256;
            if (TY == 23) {
                float d = rd_h(p);
                int sh = p[2] | (p[3] << 8);
                for (int ib = 0; ib < 8; ib++) {
                    int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                    float dl = d * (float)(ls - 32);
                    int q = lane < 16 ? (p[8 + ib * 16 + lane] & 0xf) : (p[8 + ib * 16 + lane - 16] >> 4);
                    acc += dl * (float)KV_IQ4NL[q] * xb[ib * 32 + lane];
                }
            } else if (TY == 12 || TY == 13) {
                float d = rd_h(p), mn = rd_h(p + 2);
                const u8* sc = p + 4;
                const u8* qh = p + 16;
                const u8* ql = p + (TY == 12 ? 16 : 48);
                for (int g = 0; g < 4; g++) {
                    int s1, m1, s2, m2;
                    scale_min_k4(2 * g, sc, s1, m1);
                    scale_min_k4(2 * g + 1, sc, s2, m2);
                    int q = ql[32 * g + lane];
                    int lo = q & 0xF, hi = q >> 4;
                    if (TY == 13) {
                        lo += (qh[lane] & (1 << (2 * g))) ? 16 : 0;
                        hi += (qh[lane] & (2 << (2 * g))) ? 16 : 0;
                    }
                    acc += (d * (float)s1 * (float)lo - mn * (float)m1) * xb[64 * g + lane];
                    acc += (d * (float)s2 * (float)hi - mn * (float)m2) * xb[64 * g + 32 + lane];
                }
            } else {  // Q6_K
                float d = rd_h(p + 208);
                const int is = lane / 16;
                for (int n = 0; n < 2; n++) {
                    const u8* ql = p + 64 * n;
                    const u8* qh = p + 128 + 32 * n;
                    const signed char* sc = (const signed char*)(p + 192 + 8 * n);
                    int h = qh[lane];
                    int q1 = ((ql[lane] & 0xF) | ((h & 3) << 4)) - 32;
                    int q2 = ((ql[lane + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[lane] >> 4) | (((h >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[lane + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
                    const float* xn = xb + 128 * n;
                    acc += d * (float)sc[is] * (float)q1 * xn[lane];
                    acc += d * (float)sc[is + 2] * (float)q2 * xn[lane + 32];
                    acc += d * (float)sc[is + 4] * (float)q3 * xn[lane + 64];
                    acc += d * (float)sc[is + 6] * (float)q4 * xn[lane + 96];
                }
            }
        }
    }
    return acc;
}

// grid = (ceil(rows/4), k), block = 128 (4 warps, uma linha cada).
// `ids` nulo: matriz unica. Senao o bloco y calcula o especialista ids[blockIdx.y], cujos pesos
// comecam em w + ids[..] * rows * row_bytes. x_stride = 0 compartilha x; = cols da um x por especialista.
// Saida: y[blockIdx.y * rows + r].
template <int TY>
__device__ __forceinline__ void gemv_body(const u8* w, const int* ids, const float* x, long long x_stride,
                                          float* y, int rows, int cols, long long row_bytes) {
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    long long e = blockIdx.y;
    const u8* wm = w + (ids ? (long long)ids[e] * rows * row_bytes : 0);
    float acc = lane_dot<TY>(wm + (long long)r * row_bytes, x + e * x_stride, cols, lane);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[e * rows + r] = acc;
}

#define GEMV(NAME, TY)                                                                                      \
    extern "C" __global__ void gemv_##NAME(const u8* w, const int* ids, const float* x, long long x_stride, \
                                           float* y, int rows, int cols, long long row_bytes) {             \
        gemv_body<TY>(w, ids, x, x_stride, y, rows, cols, row_bytes);                                       \
    }
GEMV(f32, 0)
GEMV(f16, 1)
GEMV(q8_0, 8)
GEMV(q4_k, 12)
GEMV(q5_k, 13)
GEMV(q6_k, 14)
GEMV(iq4_nl, 20)
GEMV(iq4_xs, 23)
GEMV(bf16, 30)

// Emulacao opt-in do Q8_1 do mmvq (quantize.cu): blocos de 32, d = amax/127, q = roundf(x/d), d guardado em
// f16. Escreve y = f16(d) * q (a conta inteira do mmvq com d_w e d8 e igual a dot(w, y) em aritmetica exata).
// Um warp por bloco de 32; n multiplo de 32.
extern "C" __global__ void q8_1_fake(const float* x, float* y, int n) {
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= n) return;
    float xi = x[b * 32 + lane];
    float amax = fabsf(xi);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float d = amax / 127.0f;
    float q = amax == 0.0f ? 0.0f : roundf(xi / d);
    y[b * 32 + lane] = __half2float(__float2half(d)) * q;
}
