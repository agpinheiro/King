// Gated DeltaNet, decode de 1 token (qwen4exp): tudo entre as saidas das projecoes e a entrada de ssm_out.
// Estado: conv [8192 ch][3] f32 (pre-conv, mais antigo primeiro), S [32 h][128 col][128 i] f32, ou f16 com QR_GDN16=1
// (os kernels *_h: a conta segue em f32, so o armazenamento de S em memoria global vira f16, arredondado ao mais proximo).
#include <cuda_fp16.h>

#define NCH 8192
#define NH 32
#define NK 16
#define D 128

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ float ld_s(const float* p) { return *p; }
__device__ __forceinline__ float ld_s(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ void st_s(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_s(__half* p, float v) { *p = __float2half_rn(v); }

__device__ float block_sum(float v, float* sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += sh[i];
    return t;
}

// qkv: primeiros 8192 do qkvz. conv_w [ch][4] (ggml ne=[4,8192]). out: silu(conv) [8192]. Atualiza conv_state.
extern "C" __global__ void gdn_conv(const float* qkv, float* conv_state, const float* conv_w, float* out) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= NCH) return;
    float x0 = conv_state[ch * 3], x1 = conv_state[ch * 3 + 1], x2 = conv_state[ch * 3 + 2], x3 = qkv[ch];
    const float* w = conv_w + ch * 4;
    out[ch] = silu(w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3);
    conv_state[ch * 3] = x1; conv_state[ch * 3 + 1] = x2; conv_state[ch * 3 + 2] = x3;
}

// grid (8 grupos de 16 colunas, 32 heads), block 128 (4 warps; cada warp 4 colunas).
// c: saida da conv [q 2048 | k 2048 | v 4096]. ba: [beta_raw 32 | alpha 32]. o: [4096] (antes da norm).
template <class T>
__device__ void gdn_delta_b(const float* c, const float* ba, const float* dt_bias, const float* ssm_a,
                                     T* S, float* o) {
    __shared__ float q[D], k[D], sh[4];
    int h = blockIdx.y, hk = h % NK, t = threadIdx.x;
    float qv = c[hk * D + t], kv_ = c[NK * D + hk * D + t];
    float nq = rsqrtf(block_sum(qv * qv, sh) + 1e-6f);
    float nk = rsqrtf(block_sum(kv_ * kv_, sh) + 1e-6f);
    q[t] = qv * nq; k[t] = kv_ * nk;
    __syncthreads();
    float beta = sigm(ba[h]);
    float a = ba[NH + h] + dt_bias[h];
    float sp = a > 20.f ? a : log1pf(expf(a));
    float d = expf(sp * ssm_a[h]);
    int w = t >> 5, l = t & 31;
    for (int j = 0; j < 4; j++) {
        int col = blockIdx.x * 16 + w * 4 + j;
        T* s = S + ((size_t)h * D + col) * D;
        float sv[4], kvs = 0.f;
        for (int m = 0; m < 4; m++) { sv[m] = ld_s(s + l + 32 * m); kvs += sv[m] * k[l + 32 * m]; }
        for (int off = 16; off; off >>= 1) kvs += __shfl_xor_sync(0xffffffffu, kvs, off);
        float delta = (c[2 * NK * D + h * D + col] - d * kvs) * beta;
        float os = 0.f;
        for (int m = 0; m < 4; m++) {
            float n = d * sv[m] + k[l + 32 * m] * delta;
            st_s(s + l + 32 * m, n);
            os += n * q[l + 32 * m];
        }
        for (int off = 16; off; off >>= 1) os += __shfl_xor_sync(0xffffffffu, os, off);
        if (l == 0) o[h * D + col] = os * 0.08838834764831845f;  // 1/sqrt(128)
    }
}

// grid 32 (heads), block 128. y = rms_norm(o, w) * sigmoid(z); z = qkvz[8192 + h*128 ...].
__device__ void gdn_norm_b(const float* o, const float* z, const float* w, float* y, float eps) {
    __shared__ float sh[4];
    int h = blockIdx.x, t = threadIdx.x;
    float v = o[h * D + t];
    float r = rsqrtf(block_sum(v * v, sh) / D + eps);
    y[h * D + t] = v * r * w[t] * sigm(z[h * D + t]);
}

extern "C" __global__ void gdn_delta(const float* c, const float* ba, const float* dt_bias, const float* ssm_a, float* S, float* o) {
    gdn_delta_b(c, ba, dt_bias, ssm_a, S, o); }
extern "C" __global__ void gdn_delta_h(const float* c, const float* ba, const float* dt_bias, const float* ssm_a, __half* S, float* o) {
    gdn_delta_b(c, ba, dt_bias, ssm_a, S, o); }
extern "C" __global__ void gdn_norm(const float* o, const float* z, const float* w, float* y, float eps) { gdn_norm_b(o, z, w, y, eps); }

// T tokens por lancamento (prefill). Mesma aritmetica, por elemento, que gdn_conv/gdn_delta_b (estado e saidas iguais
// bit a bit aos de T chamadas de 1 token), reorganizada para nao serializar em memoria:
//  - gdn_conv_t: um thread por (canal, grupo de 32 tokens), entradas anteriores ao lote vindas do estado; gdn_conv_st_t
//    grava o estado novo depois (as 3 ultimas entradas);
//  - gdn_prep_t: q e k normados no lugar (c) e ba [T][64] trocado por (beta | decaimento), em paralelo sobre os tokens;
//  - gdn_delta_t: cada warp guarda as suas 4 colunas de S em registradores durante os T tokens; as entradas de 16 tokens
//    por vez passam pela smem do bloco.
// qkv: stride 12288 por token; c [T][8192]. grid (NCH / 64, ceil(T / 32)), 64 threads.
extern "C" __global__ void __launch_bounds__(64) gdn_conv_t(const float* __restrict__ qkv, const float* __restrict__ conv_state,
                                                           const float* __restrict__ conv_w, float* __restrict__ out, int nt) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, i0 = blockIdx.y * 32, i1 = min(nt, i0 + 32);
    if (ch >= NCH) return;
    const float* w = conv_w + ch * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    auto x = [&](int i) { return i >= 0 ? qkv[(size_t)i * 12288 + ch] : conv_state[ch * 3 + 3 + i]; };
    float x0 = x(i0 - 3), x1 = x(i0 - 2), x2 = x(i0 - 1);
#pragma unroll 8
    for (int i = i0; i < i1; i++) {
        const float x3 = qkv[(size_t)i * 12288 + ch];
        out[(size_t)i * NCH + ch] = silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
        x0 = x1; x1 = x2; x2 = x3;
    }
}
// Estado da conv depois de T tokens: as 3 ultimas entradas (com T < 3, parte vem do estado antigo). grid NCH / 256.
extern "C" __global__ void gdn_conv_st_t(const float* __restrict__ qkv, float* conv_state, int nt) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= NCH) return;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; j++) { const int i = nt - 3 + j; v[j] = i >= 0 ? qkv[(size_t)i * 12288 + ch] : conv_state[ch * 3 + 3 + i]; }
#pragma unroll
    for (int j = 0; j < 3; j++) conv_state[ch * 3 + j] = v[j];
}
// grid (NK, T), 128 threads: normas de q e k da cabeca k `hk` (block_sum como no gdn_delta_b) e beta/decaimento das
// cabecas hk e hk + NK.
extern "C" __global__ void gdn_prep_t(float* c, float* ba, const float* dt_bias, const float* ssm_a) {
    __shared__ float sh[4];
    const int hk = blockIdx.x, t = threadIdx.x;
    float* ci = c + (size_t)blockIdx.y * NCH;
    const float qv = ci[hk * D + t], kv_ = ci[NK * D + hk * D + t];
    const float nq = rsqrtf(block_sum(qv * qv, sh) + 1e-6f);
    const float nk = rsqrtf(block_sum(kv_ * kv_, sh) + 1e-6f);
    ci[hk * D + t] = qv * nq; ci[NK * D + hk * D + t] = kv_ * nk;
    if (t < 2) {
        const int h = hk + t * NK;
        float* b = ba + blockIdx.y * 64;
        const float beta = sigm(b[h]);
        const float a = b[NH + h] + dt_bias[h];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        b[h] = beta; b[NH + h] = expf(sp * ssm_a[h]);
    }
}
// c e ba ja passaram por gdn_prep_t. 8 lanes por coluna de S: a lane s guarda os elementos i = l + 32 m das "lanes
// virtuais" l = s + 8 k (k, m < 4) do gdn_delta_b e refaz a mesma arvore de somas dele (xor 16 e 8 dentro da lane,
// 4, 2 e 1 por shuffle), entao saida e estado saem iguais bit a bit com menos shuffles por token. As entradas de DT_TOK
// tokens por vez passam pela smem do bloco (q e k transpostos: [s][j] = elemento s + 8 j).
// grid (128 / DT_COLS, 32 heads), DT_COLS * 8 threads.
#define DT_TOK 16
#define DT_COLS 16
template <class T>
__device__ __forceinline__ void gdn_delta_t_b(const float* __restrict__ c, const float* __restrict__ ba, T* S, float* __restrict__ o, int nt) {
    __shared__ __align__(16) float sq[DT_TOK][D], sk[DT_TOK][D], sv_[DT_TOK][DT_COLS], sbd[DT_TOK][2];
    const int h = blockIdx.y, hk = h % NK, tid = threadIdx.x, s = tid & 7, cb = blockIdx.x * DT_COLS, col = cb + (tid >> 3);
    float st[4][4];   // st[k][m] = S[col][i = s + 8 k + 32 m]
    T* Sc = S + ((size_t)h * D + col) * D;
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < 4; m++) st[k][m] = ld_s(Sc + s + 8 * k + 32 * m);
    for (int i0 = 0; i0 < nt; i0 += DT_TOK) {
        const int n = min(DT_TOK, nt - i0);
        __syncthreads();   // tokens anteriores consumidos
        for (int e = tid; e < n * D; e += DT_COLS * 8) {
            const int ii = e >> 7, i = e & (D - 1);
            const float* ci = c + (size_t)(i0 + ii) * NCH;
            sq[ii][(i & 7) * 16 + (i >> 3)] = ci[hk * D + i]; sk[ii][(i & 7) * 16 + (i >> 3)] = ci[NK * D + hk * D + i];
        }
        for (int e = tid; e < n * DT_COLS; e += DT_COLS * 8) sv_[e / DT_COLS][e % DT_COLS] = c[(size_t)(i0 + e / DT_COLS) * NCH + 2 * NK * D + h * D + cb + e % DT_COLS];
        if (tid < 2 * n) sbd[tid >> 1][tid & 1] = ba[(i0 + (tid >> 1)) * 64 + (tid & 1) * NH + h];
        __syncthreads();
        for (int ii = 0; ii < n; ii++) {
            float kc[4][4];   // kc[k][m] = k[s + 8 k + 32 m] = sk[ii][s * 16 + k + 4 m]
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const float4 a = *(const float4*)&sk[ii][s * 16 + 4 * m];
                kc[0][m] = a.x; kc[1][m] = a.y; kc[2][m] = a.z; kc[3][m] = a.w;
            }
            const float bc = sbd[ii][0], dc = sbd[ii][1];
            float p[4];
#pragma unroll
            for (int k = 0; k < 4; k++) { float a = 0.f;
#pragma unroll
                for (int m = 0; m < 4; m++) a += st[k][m] * kc[k][m];
                p[k] = a; }
            // xor 16 e 8 entre as lanes virtuais (k ^ 2, k ^ 1), depois 4, 2 e 1 entre as lanes reais
            p[0] = p[0] + p[2]; p[1] = p[1] + p[3];
            float kvs = p[0] + p[1];
            kvs += __shfl_xor_sync(0xffffffffu, kvs, 4);
            kvs += __shfl_xor_sync(0xffffffffu, kvs, 2);
            kvs += __shfl_xor_sync(0xffffffffu, kvs, 1);
            const float delta = (sv_[ii][tid >> 3] - dc * kvs) * bc;
            float qc[4][4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const float4 a = *(const float4*)&sq[ii][s * 16 + 4 * m];
                qc[0][m] = a.x; qc[1][m] = a.y; qc[2][m] = a.z; qc[3][m] = a.w;
            }
#pragma unroll
            for (int k = 0; k < 4; k++) { float a = 0.f;
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const float nn = dc * st[k][m] + kc[k][m] * delta;
                    st[k][m] = nn;
                    a += nn * qc[k][m];
                }
                p[k] = a; }
            p[0] = p[0] + p[2]; p[1] = p[1] + p[3];
            float os = p[0] + p[1];
            os += __shfl_xor_sync(0xffffffffu, os, 4);
            os += __shfl_xor_sync(0xffffffffu, os, 2);
            os += __shfl_xor_sync(0xffffffffu, os, 1);
            if (s == 0) o[(size_t)(i0 + ii) * 4096 + h * D + col] = os * 0.08838834764831845f;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
        for (int m = 0; m < 4; m++) st_s(Sc + s + 8 * k + 32 * m, st[k][m]);
}
extern "C" __global__ void __launch_bounds__(DT_COLS * 8) gdn_delta_t(const float* __restrict__ c, const float* __restrict__ ba, float* S,
                                                                     float* __restrict__ o, int nt) { gdn_delta_t_b(c, ba, S, o, nt); }
extern "C" __global__ void __launch_bounds__(DT_COLS * 8) gdn_delta_t_h(const float* __restrict__ c, const float* __restrict__ ba, __half* S,
                                                                       float* __restrict__ o, int nt) { gdn_delta_t_b(c, ba, S, o, nt); }
extern "C" __global__ void gdn_norm_t(const float* o, const float* z, const float* w, float* y, float eps) {
    const size_t b = blockIdx.y; gdn_norm_b(o + b * 4096, z + b * 12288, w, y + b * 4096, eps); }
