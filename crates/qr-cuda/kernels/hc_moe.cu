// Hyper-connections (HC_MIX / HC_COMBINE) e partes nao-matmul do MoE do qwen4exp.
// Referencia: llama.cpp src/models/qwen4exp.cpp (build_hc_mix, build_hc_combine, build_layer_ffn),
// ggml-cuda/dsv4-hc.cu, topk-moe.cu. Tudo f32; correto antes de rapido.
#define HC 4
#define NE 2048
#define N_EXPERT 256
#define N_USED 8

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }

// Soma sobre o bloco (blockDim.x multiplo de 32, <= 1024). `sh` tem >= 32 floats. Todos recebem o total.
__device__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh[i];
    return t;
}

// xn[s,:] = rms_norm(R[s,:]) * g[s,:]; um bloco por stream. R, g, xn: [4][2048].
extern "C" __global__ void hc_norm(const float* R, const float* g, float* xn, float eps) {
    __shared__ float sh[32];
    const int s = blockIdx.x;
    const float* r = R + s * NE;
    float ss = 0.f;
    for (int i = threadIdx.x; i < NE; i += blockDim.x) ss += r[i] * r[i];
    ss = block_sum(ss, sh);
    const float k = rsqrtf(ss / NE + eps);
    for (int i = threadIdx.x; i < NE; i += blockDim.x) xn[s * NE + i] = r[i] * k * g[s * NE + i];
}

// li = saida crua do matmul fused [W_down; W_inject] @ xn, 256 + 4 linhas (sem a escala 1/4).
// lo = silu(li[0:256]/4); inject = li[256:260]/4 (cru, o 2*sigmoid fica no hc_post).
extern "C" __global__ void hc_split(const float* li, float* lo, float* inject) {
    int i = threadIdx.x;
    if (i < 256) lo[i] = silu(li[i] * 0.25f);
    else if (i < 260) inject[i - 256] = li[i] * 0.25f;
}

// a[e] = 1/4 * sum_s xn[s,e] * sigmoid(gate[s,e])   (dsv4_hc_pre_gated)
extern "C" __global__ void hc_pre(const float* xn, const float* gate, float* a) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NE) return;
    float sum = 0.f;
    for (int s = 0; s < HC; s++) sum += xn[s * NE + e] * sigm(gate[s * NE + e]);
    a[e] = 0.25f * sum;
}

// Rnew[s,e] = R[s,e] + y[e] * 2*sigmoid(inject[s])   (dsv4_hc_post sem comb). Pode ser in-place (Rnew == R).
extern "C" __global__ void hc_post(const float* y, const float* R, const float* inject, float* Rnew) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HC * NE) return;
    int s = i / NE, e = i % NE;
    Rnew[i] = R[i] + y[e] * (2.0f * sigm(inject[s]));
}

// Roteador: softmax sobre 256 logits, top-8, pesos renormalizados.
//   wts[k] = p[ids[k]] / max(sum_k p[ids[k]], 6.103515625e-5)   (clamp f16-min do build_moe_ffn; o GGUF nao tem
//   expert_weights_norm_eps). Saida ordenada por p decrescente; empate -> menor indice de expert (igual topk-moe.cu).
extern "C" __global__ void moe_route(const float* logits, int* ids, float* wts) {
    __shared__ float p[N_EXPERT];
    __shared__ float sh[32];
    int t = threadIdx.x; // 256 threads
    float v = logits[t];
    // max
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) sh[t >> 5] = m;
    __syncthreads();
    m = sh[0];
    for (int i = 1; i < N_EXPERT / 32; i++) m = fmaxf(m, sh[i]);
    float ex = expf(v - m);
    float sum = block_sum(ex, sh);
    p[t] = ex / sum;
    __syncthreads();
    if (t == 0) {
        float picked[N_USED], tot = 0.f;
        for (int k = 0; k < N_USED; k++) {
            int best = 0; float bv = -1.f;
            for (int i = 0; i < N_EXPERT; i++) if (p[i] > bv) { bv = p[i]; best = i; } // '>' => menor indice nos empates
            ids[k] = best; picked[k] = bv; tot += bv; p[best] = -2.f;
        }
        tot = fmaxf(tot, 6.103515625e-5f);
        for (int k = 0; k < N_USED; k++) wts[k] = picked[k] / tot;
    }
}

// out[i] = silu(gate[i]) * up[i]
extern "C" __global__ void swiglu(const float* gate, const float* up, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(gate[i]) * up[i];
}

// out[0] = dot(w, x) sobre n elementos; um bloco (gate escalar do shared expert).
extern "C" __global__ void dot_f32(const float* w, const float* x, float* out, unsigned n) {
    __shared__ float sh[32];
    float s = 0.f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s += w[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) out[0] = s;
}

// moe_out[e] = sum_k wts[k] * down[k][e]  (ffn_moe_out);  ffn_out[e] = moe_out[e] + sigmoid(sgate[0]) * shexp[e].
extern "C" __global__ void moe_out(const float* down, const float* wts, const float* shexp, const float* sgate,
                                   float* moe, float* ffn) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NE) return;
    float acc = 0.f;
    for (int k = 0; k < N_USED; k++) acc += wts[k] * down[k * NE + e];
    moe[e] = acc;
    ffn[e] = acc + sigm(sgate[0]) * shexp[e];
}
