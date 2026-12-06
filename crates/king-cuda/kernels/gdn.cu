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
                                     float* S, float* o, float* snap) {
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
            if (snap) snap[((size_t)h * D + col) * D + l + 32 * m] = n;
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
    gdn_delta_b(c, ba, dt_bias, ssm_a, S, o, nullptr); }
extern "C" __global__ void gdn_norm(const float* o, const float* z, const float* w, float* y, float eps) { gdn_norm_b(o, z, w, y, eps); }

// T tokens por lancamento (a recorrencia roda dentro do kernel, na ordem dos tokens). qkv: stride 12288 por token;
// c [T][8192]; snap_*: estado depois de cada token menos o ultimo ([T-1][...]).
extern "C" __global__ void gdn_conv_t(const float* qkv, float* conv_state, const float* conv_w, float* out, int nt, float* snap) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= NCH) return;
    for (int i = 0; i < nt; i++) {
        float x0 = conv_state[ch * 3], x1 = conv_state[ch * 3 + 1], x2 = conv_state[ch * 3 + 2], x3 = qkv[(size_t)i * 12288 + ch];
        const float* w = conv_w + ch * 4;
        out[(size_t)i * NCH + ch] = silu(w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3);
        conv_state[ch * 3] = x1; conv_state[ch * 3 + 1] = x2; conv_state[ch * 3 + 2] = x3;
        if (snap && i + 1 < nt) { float* sn = snap + (size_t)i * NCH * 3 + ch * 3; sn[0] = x1; sn[1] = x2; sn[2] = x3; }
    }
}
extern "C" __global__ void gdn_delta_t(const float* c, const float* ba, const float* dt_bias, const float* ssm_a, float* S, float* o, int nt, float* snap) {
    for (int i = 0; i < nt; i++) {
        gdn_delta_b(c + (size_t)i * NCH, ba + i * 64, dt_bias, ssm_a, S, o + (size_t)i * 4096, snap && i + 1 < nt ? snap + (size_t)i * NH * D * D : nullptr);
        __syncthreads();
    }
}
extern "C" __global__ void gdn_norm_t(const float* o, const float* z, const float* w, float* y, float eps) {
    const size_t b = blockIdx.y; gdn_norm_b(o + b * 4096, z + b * 12288, w, y + b * 4096, eps); }
