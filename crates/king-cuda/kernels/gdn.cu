// Gated DeltaNet, decode de 1 token (qwen4exp): tudo entre as saidas das projecoes e a entrada de ssm_out.
// Estado: conv [8192 ch][3] f32 (pre-conv, mais antigo primeiro), S [32 h][128 col][128 i] f32.

#define NCH 8192
#define NH 32
#define NK 16
#define D 128

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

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
__device__ void gdn_delta_b(const float* c, const float* ba, const float* dt_bias, const float* ssm_a,
                                     float* S, float* o) {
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
        float* s = S + ((size_t)h * D + col) * D;
        float sv[4], kvs = 0.f;
        for (int m = 0; m < 4; m++) { sv[m] = s[l + 32 * m]; kvs += sv[m] * k[l + 32 * m]; }
        for (int off = 16; off; off >>= 1) kvs += __shfl_xor_sync(0xffffffffu, kvs, off);
        float delta = (c[2 * NK * D + h * D + col] - d * kvs) * beta;
        float os = 0.f;
        for (int m = 0; m < 4; m++) {
            float n = d * sv[m] + k[l + 32 * m] * delta;
            s[l + 32 * m] = n;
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
extern "C" __global__ void gdn_norm(const float* o, const float* z, const float* w, float* y, float eps) { gdn_norm_b(o, z, w, y, eps); }

// T tokens por lancamento (prefill). Mesma aritmetica, por elemento, que gdn_conv/gdn_delta_b (estado e saidas iguais
// bit a bit aos de T chamadas de 1 token), reorganizada para nao serializar em memoria:
//  - gdn_conv_t: a janela de 4 entradas de cada canal fica em registradores; qkv: stride 12288 por token; c [T][8192];
//  - gdn_prep_t: q e k normados no lugar (c) e ba [T][64] trocado por (beta | decaimento), em paralelo sobre os tokens;
//  - gdn_delta_t: cada warp guarda as suas 4 colunas de S em registradores durante os T tokens.
extern "C" __global__ void __launch_bounds__(64) gdn_conv_t(const float* __restrict__ qkv, float* __restrict__ conv_state,
                                                           const float* __restrict__ conv_w, float* __restrict__ out, int nt) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= NCH) return;
    const float* w = conv_w + ch * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float x0 = conv_state[ch * 3], x1 = conv_state[ch * 3 + 1], x2 = conv_state[ch * 3 + 2];
#pragma unroll 8
    for (int i = 0; i < nt; i++) {
        const float x3 = qkv[(size_t)i * 12288 + ch];
        out[(size_t)i * NCH + ch] = silu(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
        x0 = x1; x1 = x2; x2 = x3;
    }
    conv_state[ch * 3] = x0; conv_state[ch * 3 + 1] = x1; conv_state[ch * 3 + 2] = x2;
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
// grid (8 grupos de 16 colunas, 32 heads), block 128 (4 warps; cada warp 4 colunas). c e ba ja passaram por gdn_prep_t.
extern "C" __global__ void __launch_bounds__(128) gdn_delta_t(const float* __restrict__ c, const float* __restrict__ ba, float* S,
                                                             float* __restrict__ o, int nt) {
    const int h = blockIdx.y, hk = h % NK, w = threadIdx.x >> 5, l = threadIdx.x & 31, col0 = blockIdx.x * 16 + w * 4;
    float sv[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int m = 0; m < 4; m++) sv[j][m] = S[((size_t)h * D + col0 + j) * D + l + 32 * m];
    float q[4], k[4], v[4], beta, d;
    auto ld = [&](int i) {
        const float* ci = c + (size_t)i * NCH;
#pragma unroll
        for (int m = 0; m < 4; m++) { q[m] = ci[hk * D + l + 32 * m]; k[m] = ci[NK * D + hk * D + l + 32 * m]; }
        const float4 v4 = *(const float4*)(ci + 2 * NK * D + h * D + col0);
        v[0] = v4.x; v[1] = v4.y; v[2] = v4.z; v[3] = v4.w;
        beta = ba[i * 64 + h]; d = ba[i * 64 + NH + h];
    };
    ld(0);
    for (int i = 0; i < nt; i++) {
        const float qc[4] = {q[0], q[1], q[2], q[3]}, kc[4] = {k[0], k[1], k[2], k[3]}, vc[4] = {v[0], v[1], v[2], v[3]};
        const float bc = beta, dc = d;
        if (i + 1 < nt) ld(i + 1);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float kvs = 0.f;
#pragma unroll
            for (int m = 0; m < 4; m++) kvs += sv[j][m] * kc[m];
            for (int off = 16; off; off >>= 1) kvs += __shfl_xor_sync(0xffffffffu, kvs, off);
            const float delta = (vc[j] - dc * kvs) * bc;
            float os = 0.f;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const float n = dc * sv[j][m] + kc[m] * delta;
                sv[j][m] = n;
                os += n * qc[m];
            }
            for (int off = 16; off; off >>= 1) os += __shfl_xor_sync(0xffffffffu, os, off);
            out[j] = os * 0.08838834764831845f;
        }
        if (l == 0) *(float4*)(o + (size_t)i * 4096 + h * D + col0) = make_float4(out[0], out[1], out[2], out[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int m = 0; m < 4; m++) S[((size_t)h * D + col0 + j) * D + l + 32 * m] = sv[j][m];
}
extern "C" __global__ void gdn_norm_t(const float* o, const float* z, const float* w, float* y, float eps) {
    const size_t b = blockIdx.y; gdn_norm_b(o + b * 4096, z + b * 12288, w, y + b * 4096, eps); }
