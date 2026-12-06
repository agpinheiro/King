// PLE (layer 1) da fase F2: matvec BF16 ingenuo + injecao (gate, norms, conv dilatada com estado, add no residual).
// Tudo F32 entre ops. Corretude antes de velocidade; kernels de poucos microssegundos.

#define N_EMBD 2048
#define HC 4
#define CH (N_EMBD * HC)   // 8192 canais da conv
#define KERN 4
#define DIL 3
#define HIST ((KERN - 1) * DIL)   // 9 vetores nrm anteriores

__device__ __forceinline__ float bf16_to_f32(unsigned short b) { return __uint_as_float(((unsigned)b) << 16); }

// y[o] = sum_i w[o*n_in + i] * x[i], w BF16. Um warp por linha, 8 linhas por bloco (256 threads).
__device__ void ple_matvec_bf16_b(const unsigned short* w, const float* x, float* y, int n_in, int n_out) {
    int o = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= n_out) return;
    const unsigned short* row = w + (size_t)o * n_in;
    float acc = 0.f;
    for (int i = lane; i < n_in; i += 32) acc += bf16_to_f32(row[i]) * x[i];
    for (int m = 16; m; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[o] = acc;
}

__device__ float block_sum(float v, float* sm) {
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sm[i];
    return t;
}

// Um bloco por stream. R[st*2048+e] += gated + silu(conv); hist [9][8192] desloca 1 coluna e guarda nrm.
// Saidas de depuracao: gate_out[4], gated_out[8192], conv_out[8192] (silu(conv), sem o residual).
__device__ void ple_inject_b(float* R, const float* key, const float* value,
                                      const float* norm_key, const float* norm_query, const float* norm_conv,
                                      const float* conv_w /* [8192][4] */, float* hist,
                                      float* gate_out, float* gated_out, float* conv_out, float eps) {
    __shared__ float sm[32];
    const int st = blockIdx.x, base = st * N_EMBD;
    float sk = 0.f, sr = 0.f, sv = 0.f;
    for (int e = threadIdx.x; e < N_EMBD; e += blockDim.x) {
        float k = key[base + e], r = R[base + e], v = value[e];
        sk += k * k; sr += r * r; sv += v * v;
    }
    sk = block_sum(sk, sm); sr = block_sum(sr, sm); sv = block_sum(sv, sm);
    float rk = rsqrtf(sk / N_EMBD + eps), rr = rsqrtf(sr / N_EMBD + eps);
    float d = 0.f;
    for (int e = threadIdx.x; e < N_EMBD; e += blockDim.x)
        d += (key[base + e] * rk * norm_key[base + e]) * (R[base + e] * rr * norm_query[base + e]);
    d = block_sum(d, sm);
    float s = d * rsqrtf((float)N_EMBD);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    float gate = 1.f / (1.f + expf(-sg * mag));
    if (threadIdx.x == 0) gate_out[st] = gate;
    // gated = value * gate  =>  sum(gated^2) = gate^2 * sum(value^2)
    float rg = rsqrtf(gate * gate * sv / N_EMBD + eps);
    for (int e = threadIdx.x; e < N_EMBD; e += blockDim.x) {
        int c = base + e;
        float gated = value[e] * gate;
        float nrm = gated * rg * norm_conv[c];
        float4 w = *(const float4*)(conv_w + (size_t)c * KERN);
        float acc = w.x * hist[0 * CH + c] + w.y * hist[3 * CH + c] + w.z * hist[6 * CH + c] + w.w * nrm;
        for (int j = 0; j < HIST - 1; j++) hist[j * CH + c] = hist[(j + 1) * CH + c];
        hist[(HIST - 1) * CH + c] = nrm;
        float cv = acc / (1.f + expf(-acc));
        gated_out[c] = gated;
        conv_out[c] = cv;
        R[c] += gated + cv;
    }
}

extern "C" __global__ void ple_matvec_bf16(const unsigned short* w, const float* x, float* y, int n_in, int n_out) { ple_matvec_bf16_b(w, x, y, n_in, n_out); }
extern "C" __global__ void ple_inject(float* R, const float* key, const float* value, const float* norm_key, const float* norm_query, const float* norm_conv,
                                      const float* conv_w, float* hist, float* gate_out, float* gated_out, float* conv_out, float eps) {
    ple_inject_b(R, key, value, norm_key, norm_query, norm_conv, conv_w, hist, gate_out, gated_out, conv_out, eps); }
// Coluna = gridDim.y (x + y*n_in, y + y*n_out).
extern "C" __global__ void ple_matvec_bf16_t(const unsigned short* w, const float* x, float* y, int n_in, int n_out) {
    ple_matvec_bf16_b(w, x + (size_t)blockIdx.y * n_in, y + (size_t)blockIdx.y * n_out, n_in, n_out); }
// T tokens em ordem dentro do kernel; R [T][8192], key [T][8192], value [T][2048].
extern "C" __global__ void ple_inject_t(float* R, const float* key, const float* value, const float* norm_key, const float* norm_query, const float* norm_conv,
                                        const float* conv_w, float* hist, float* gate_out, float* gated_out, float* conv_out, float eps, int nt) {
    for (int i = 0; i < nt; i++) {
        ple_inject_b(R + (size_t)i * CH, key + (size_t)i * CH, value + (size_t)i * N_EMBD, norm_key, norm_query, norm_conv, conv_w, hist, gate_out, gated_out, conv_out, eps);
        __syncthreads();
    }
}

// Injecao de T tokens em paralelo (prefill), mesma aritmetica do ple_inject_b por token (resultado igual bit a bit):
// o gate de cada (token, stream) so depende da linha do proprio token, e a conv dilatada le nrm de i-3, i-6, i-9.
// ple_gate_t: G[i][st] = (gate, rg). grid (HC, T), 512 threads (o block_sum do ple_inject com o mesmo tamanho de bloco).
extern "C" __global__ void ple_gate_t(const float* R, const float* key, const float* value, const float* norm_key, const float* norm_query,
                                      float* G, float eps) {
    __shared__ float sm[32];
    const int st = blockIdx.x, base = st * N_EMBD, i = blockIdx.y;
    R += (size_t)i * CH; key += (size_t)i * CH; value += (size_t)i * N_EMBD;
    float sk = 0.f, sr = 0.f, sv = 0.f;
    for (int e = threadIdx.x; e < N_EMBD; e += blockDim.x) {
        float k = key[base + e], r = R[base + e], v = value[e];
        sk += k * k; sr += r * r; sv += v * v;
    }
    sk = block_sum(sk, sm); sr = block_sum(sr, sm); sv = block_sum(sv, sm);
    float rk = rsqrtf(sk / N_EMBD + eps), rr = rsqrtf(sr / N_EMBD + eps);
    float d = 0.f;
    for (int e = threadIdx.x; e < N_EMBD; e += blockDim.x)
        d += (key[base + e] * rk * norm_key[base + e]) * (R[base + e] * rr * norm_query[base + e]);
    d = block_sum(d, sm);
    float s = d * rsqrtf((float)N_EMBD);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sg = s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f);
    float gate = 1.f / (1.f + expf(-sg * mag));
    float rg = rsqrtf(gate * gate * sv / N_EMBD + eps);
    if (threadIdx.x == 0) { G[(i * HC + st) * 2] = gate; G[(i * HC + st) * 2 + 1] = rg; }
}
// nrm do token i no canal c (i < 0: do historico, hist[9 + i]).
__device__ __forceinline__ float ple_nrm(const float* value, const float* G, const float* norm_conv, const float* hist, int i, int c) {
    if (i < 0) return hist[(HIST + i) * CH + c];
    const int st = c / N_EMBD;
    const float gated = value[(size_t)i * N_EMBD + c % N_EMBD] * G[(i * HC + st) * 2];
    return gated * G[(i * HC + st) * 2 + 1] * norm_conv[c];
}
// R[i][c] += gated + silu(conv). grid (CH / 256, T), 256 threads. Saidas de depuracao do ultimo token.
extern "C" __global__ void ple_conv_t(float* R, const float* value, const float* G, const float* norm_conv, const float* conv_w, const float* hist,
                                      float* gate_out, float* gated_out, float* conv_out, int nt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y, st = c / N_EMBD;
    const float gated = value[(size_t)i * N_EMBD + c % N_EMBD] * G[(i * HC + st) * 2];
    const float nrm = gated * G[(i * HC + st) * 2 + 1] * norm_conv[c];
    const float4 w = *(const float4*)(conv_w + (size_t)c * KERN);
    const float acc = w.x * ple_nrm(value, G, norm_conv, hist, i - 9, c) + w.y * ple_nrm(value, G, norm_conv, hist, i - 6, c)
                    + w.z * ple_nrm(value, G, norm_conv, hist, i - 3, c) + w.w * nrm;
    const float cv = acc / (1.f + expf(-acc));
    R[(size_t)i * CH + c] += gated + cv;
    if (i == nt - 1) { gated_out[c] = gated; conv_out[c] = cv; if (c % N_EMBD == 0) gate_out[st] = G[(i * HC + st) * 2]; }
}
// Historico depois de T tokens: nrm de T-9..T-1. grid CH / 256.
extern "C" __global__ void ple_hist_t(const float* value, const float* G, const float* norm_conv, float* hist, int nt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float v[HIST];
#pragma unroll
    for (int j = 0; j < HIST; j++) v[j] = ple_nrm(value, G, norm_conv, hist, nt - HIST + j, c);
#pragma unroll
    for (int j = 0; j < HIST; j++) hist[j * CH + c] = v[j];
}
