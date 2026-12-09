// Encoder de visao do mmproj do Qwen4 (clip `qwen3vl_merger`, como o tools/mtmd/models/qwen3vl.cpp do llama.cpp):
// patch 16 em ordem de merge 2x2, 27 camadas ViT (D = 1152, 16 cabecas de 72, FFN 4304, GELU tanh, LayerNorm com bias),
// rope 2D (y, x) e o merger (4608 -> 4608 GELU -> 2048). Pesos F16, ativacoes f32 entre camadas e f16 na entrada dos
// matmuls (tensor cores, acumulador f32).
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define VD 1152
#define VDH 72
#define VDP 80

__device__ __forceinline__ float vgelu(float x) { return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x))); }

// Y[n][m] = sum_k A[n][k] W[m][k] + bias[m] (fl & 1: GELU; fl & 2: + Y[n][m] antigo, f32; fl & 4: Y em f16), A f16 [N][K],
// W f16 [M][K], K % 8 == 0. Tiles de 128 x 128, 8 warps de 64 (n) x 32 (m). grid (ceil(M / 128), ceil(N / 128)), 256 threads.
#define GB 128
#define GK 32
#define GL (GK + 8)
extern "C" __global__ void __launch_bounds__(256) vis_gemm(const half* A, const half* W, const float* bias, void* Y, int N, int M, int K, int fl) {
    __shared__ __align__(32) half As[GB][GL];
    __shared__ __align__(32) half Bs[GB][GL];
    __shared__ __align__(32) float Cs[8][16][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * GB, n0 = blockIdx.y * GB;
    const int wn = (warp >> 2) * 64, wm = (warp & 3) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += GK) {
#pragma unroll
        for (int c = tid; c < GB * GK / 8; c += 256) {
            const int r = c >> 2, kk = (c & 3) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = make_uint4(0, 0, 0, 0);
            if (k0 + kk < K) {
                if (n0 + r < N) va = *(const uint4*)(A + (size_t)(n0 + r) * K + k0 + kk);
                if (m0 + r < M) vb = *(const uint4*)(W + (size_t)(m0 + r) * K + k0 + kk);
            }
            *(uint4*)&As[r][kk] = va;
            *(uint4*)&Bs[r][kk] = vb;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < GK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 4; i++) wmma::load_matrix_sync(fa[i], &As[wn + i * 16][ks], GL);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(fb[j], &Bs[wm + j * 16][ks], GL);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    const int r = lane >> 1, c0 = (lane & 1) * 8;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(&Cs[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            const int n = n0 + wn + i * 16 + r;
            if (n < N) {
                for (int e = 0; e < 8; e++) {
                    const int m = m0 + wm + j * 16 + c0 + e;
                    if (m >= M) break;
                    float v = Cs[warp][r][c0 + e] + bias[m];
                    if (fl & 1) v = vgelu(v);
                    const size_t o = (size_t)n * M + m;
                    if (fl & 4) ((half*)Y)[o] = __float2half(v);
                    else { if (fl & 2) v += ((float*)Y)[o]; ((float*)Y)[o] = v; }
                }
            }
            __syncwarp();
        }
}

__device__ __forceinline__ float vwsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// LayerNorm (ggml_norm + mul + add): out[n] = (x - media) / sqrt(var + eps) * w + b, em f16. Um warp por linha, 8 por bloco.
extern "C" __global__ void vis_ln(const float* X, const float* w, const float* b, half* out, int N, float eps) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* x = X + (size_t)row * VD;
    float v[VD / 32], s = 0.f;
#pragma unroll
    for (int i = 0; i < VD / 32; i++) { v[i] = x[lane + 32 * i]; s += v[i]; }
    const float mean = vwsum(s) / VD;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < VD / 32; i++) { v[i] -= mean; q += v[i] * v[i]; }
    const float sc = 1.0f / sqrtf(vwsum(q) / VD + eps);
#pragma unroll
    for (int i = 0; i < VD / 32; i++) { const int d = lane + 32 * i; out[(size_t)row * VD + d] = __float2half(v[i] * sc * w[d] + b[d]); }
}

// Patches na ordem do merge 2x2: linha n = (bloco 2x2 mi, sub-patch s) com mi = ty * (gw / 2) + tx e s = dy * 2 + dx; as 768
// colunas (canal, ky, kx) do patch duas vezes (os dois kernels do patch_embd num matmul de K = 1536). img: f32 [3][H][W]
// normalizado. grid N, 256 threads.
extern "C" __global__ void vis_im2col(const float* img, half* out, int W, int H) {
    const int n = blockIdx.x, gw = W / 16, mi = n >> 2, s = n & 3;
    const int py = (mi / (gw >> 1)) * 2 + (s >> 1), px = (mi % (gw >> 1)) * 2 + (s & 1);
    for (int k = threadIdx.x; k < 768; k += blockDim.x) {
        const int c = k >> 8, ky = (k >> 4) & 15, kx = k & 15;
        const half v = __float2half(img[((size_t)c * H + py * 16 + ky) * W + px * 16 + kx]);
        out[(size_t)n * 1536 + k] = v;
        out[(size_t)n * 1536 + 768 + k] = v;
    }
}

// qkv f32 [N][3456] (q | k | v, cabeca h nas colunas h * 72) -> Q, K, V f16 [16][NP][80] (colunas 72..79 ficam como estao:
// zeradas na alocacao), com o rope 2D (ggml_rope_multi, modo vision, n_dims 36) em q e k: o par (p, p + 36) gira de
// y * ts^p (p < 18) ou x * ts^(p - 18), ts = 10000^(-2/36). grid N, 256 threads.
extern "C" __global__ void vis_rope(const float* qkv, half* Q, half* K, half* V, int NP, int gw) {
    const int n = blockIdx.x, mi = n >> 2, s = n & 3;
    const float py = (float)((mi / (gw >> 1)) * 2 + (s >> 1)), px = (float)((mi % (gw >> 1)) * 2 + (s & 1));
    const float ts = powf(10000.0f, -2.0f / 36.0f);
    const float* r = qkv + (size_t)n * 3 * VD;
    for (int i = threadIdx.x; i < 16 * 36; i += blockDim.x) {
        const int h = i / 36, p = i % 36;
        const float th = p < 18 ? py * powf(ts, (float)p) : px * powf(ts, (float)(p - 18));
        const float cs = cosf(th), sn = sinf(th);
        const size_t o = ((size_t)h * NP + n) * VDP;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float* x = r + j * VD + h * VDH;
            half* y = (j ? K : Q) + o;
            const float x0 = x[p], x1 = x[p + 36];
            y[p] = __float2half(x0 * cs - x1 * sn);
            y[p + 36] = __float2half(x0 * sn + x1 * cs);
        }
        const float* x = r + 2 * VD + h * VDH;
        V[o + p] = __float2half(x[p]);
        V[o + p + 36] = __float2half(x[p + 36]);
    }
}

// Atencao nao causal (flash, softmax online) com mma f16: Q, K, V f16 [16][NP][80] (NP = N arredondado para 64, linhas e
// colunas extras zeradas), O f16 [N][1152]. Um warp por 16 queries, 4 por bloco; tiles de 64 chaves.
// grid (ceil(N / 64), 16), 128 threads, smem dinamica 4 * FA_WS.
#define FA_WS (5120 + 2048 + 5120 + 128)
extern "C" __global__ void __launch_bounds__(128) vis_fa(const half* Q, const half* K, const half* V, half* O, int N, int NP, float scale) {
    extern __shared__ __align__(32) unsigned char vsm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = blockIdx.y;
    const int q0 = (blockIdx.x * 4 + warp) * 16;
    if (q0 >= N) return;
    unsigned char* my = vsm + warp * FA_WS;
    float* S = (float*)my;              // S [16][64], depois P.V [16][80]
    half* P = (half*)(my + 5120);       // [16][64]
    float* Oa = (float*)(my + 7168);    // [16][80]
    float* ml = (float*)(my + 12288);   // max [16], soma [16]
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[5];
    const half* q = Q + ((size_t)h * NP + q0) * VDP;
#pragma unroll
    for (int d = 0; d < 5; d++) wmma::load_matrix_sync(qa[d], q + d * 16, VDP);
    for (int i = lane; i < 16 * VDP; i += 32) Oa[i] = 0.f;
    if (lane < 16) { ml[lane] = -INFINITY; ml[16 + lane] = 0.f; }
    __syncwarp();
    const int r = lane >> 1, half_ = lane & 1;
    for (int k0 = 0; k0 < N; k0 += 64) {
        const half* kb = K + ((size_t)h * NP + k0) * VDP;
        const half* vb = V + ((size_t)h * NP + k0) * VDP;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int d = 0; d < 5; d++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(b, kb + j * 16 * VDP + d * 16, VDP);
                wmma::mma_sync(acc, qa[d], b, acc);
            }
            wmma::store_matrix_sync(S + j * 16, acc, 64, wmma::mem_row_major);
        }
        __syncwarp();
        // linha r, colunas half_ * 32 .. + 32
        float sv[32], mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 32; c++) {
            const int kc = half_ * 32 + c;
            sv[c] = k0 + kc < N ? S[r * 64 + kc] * scale : -INFINITY;
            mx = fmaxf(mx, sv[c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const float mold = ml[r], mnew = fmaxf(mold, mx);
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c++) { const float p = expf(sv[c] - mnew); P[r * 64 + half_ * 32 + c] = __float2half(p); sum += p; }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        const float alpha = expf(mold - mnew);
        __syncwarp();
        if (!half_) { ml[r] = mnew; ml[16 + r] = ml[16 + r] * alpha + sum; }
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv[5];
#pragma unroll
        for (int d = 0; d < 5; d++) wmma::fill_fragment(pv[d], 0.0f);
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, P + kk * 16, 64);
#pragma unroll
            for (int d = 0; d < 5; d++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(b, vb + kk * 16 * VDP + d * 16, VDP);
                wmma::mma_sync(pv[d], pa, b, pv[d]);
            }
        }
#pragma unroll
        for (int d = 0; d < 5; d++) wmma::store_matrix_sync(S + d * 16, pv[d], VDP, wmma::mem_row_major);
        __syncwarp();
        for (int c = 0; c < 40; c++) { const int i = r * VDP + half_ * 40 + c; Oa[i] = Oa[i] * alpha + S[i]; }
        __syncwarp();
    }
    if (q0 + r < N) {
        const float inv = 1.0f / ml[16 + r];
        for (int c = 0; c < 40; c++) {
            const int d = half_ * 40 + c;
            if (d < VDH) O[(size_t)(q0 + r) * VD + h * VDH + d] = __float2half(Oa[r * VDP + d] * inv);
        }
    }
}
