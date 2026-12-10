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
__device__ void hc_norm_b(const float* R, const float* g, float* xn, float eps) {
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
__device__ void hc_split_b(const float* li, float* lo, float* inject) {
    int i = threadIdx.x;
    if (i < 256) lo[i] = silu(li[i] * 0.25f);
    else if (i < 260) inject[i - 256] = li[i] * 0.25f;
}

// a[e] = 1/4 * sum_s xn[s,e] * sigmoid(gate[s,e])   (dsv4_hc_pre_gated)
__device__ void hc_pre_b(const float* xn, const float* gate, float* a) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NE) return;
    float sum = 0.f;
    for (int s = 0; s < HC; s++) sum += xn[s * NE + e] * sigm(gate[s * NE + e]);
    a[e] = 0.25f * sum;
}

// Rnew[s,e] = R[s,e] + y[e] * 2*sigmoid(inject[s])   (dsv4_hc_post sem comb). Pode ser in-place (Rnew == R).
__device__ void hc_post_b(const float* y, const float* R, const float* inject, float* Rnew) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HC * NE) return;
    int s = i / NE, e = i % NE;
    Rnew[i] = R[i] + y[e] * (2.0f * sigm(inject[s]));
}

// hc_post (in-place) seguido do hc_norm do proximo HC_MIX: um bloco por stream, 256 threads, mesma ordem de soma do
// hc_norm (bit a bit igual aos dois kernels em sequencia).
// MOE: `y` = down [8][2048] e o y do hc_post sai de moe_out inline (ffn[e] = sum_k wts[k]*down[k][e] + sigmoid(sgate)*shexp[e]).
// yq != 0 (prefill): xn tambem sai quantizado para o MMQ do hc_down (block_q8_1_mmq D4, coluna `col` de `ycols`), bit a
// bit igual ao mmq_quant_d4 sobre o xn gravado: grupos de 32 valores = um warp (i = 256 j + 32 warp + lane).
// kout != 0 (prefill, so quem le o xn f32 e o hc_up fundido): grava kout[s] = k em vez do xn, e o hc_up refaz
// xn = (R * k) * g na mesma ordem (bit a bit igual).
struct q8_1_mmq { float d4[4]; signed char qs[128]; };
template <bool MOE>
__device__ void hc_post_norm_b(const float* y, float* R, const float* inject, const float* g, float* xn, float eps,
                               const float* wts = nullptr, const float* shexp = nullptr, const float* sgate = nullptr,
                               q8_1_mmq* yq = nullptr, int ycols = 0, int col = 0, float* kout = nullptr) {
    __shared__ float sh[32];
    const int s = blockIdx.x;
    float* r = R + s * NE;
    float v[NE / 256], gg[NE / 256];
    float dn[MOE ? NE / 256 : 1][MOE ? N_USED : 1], se[MOE ? NE / 256 : 1], wk[MOE ? N_USED : 1], sg = 0.f;
    float ss = 0.f;
    if (MOE) {  // todas as cargas em voo antes da conta: o kernel e so latencia (4 blocos)
        #pragma unroll
        for (int k = 0; k < N_USED; k++) wk[k] = wts[k];
        sg = sigm(sgate[0]);
        #pragma unroll
        for (int j = 0; j < NE / 256; j++) {
            se[j] = shexp[threadIdx.x + j * 256];
            #pragma unroll
            for (int k = 0; k < N_USED; k++) dn[j][k] = y[k * NE + threadIdx.x + j * 256];
        }
    }
    // R, y e inject tambem antes de qualquer gravacao: sem isso o r[i] = v[j] do laco prende a leitura seguinte de R
    // (podem ser o mesmo endereco para o compilador) e as 8 cargas saem uma depois da outra
    float yv[NE / 256];
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        gg[j] = g[s * NE + threadIdx.x + j * 256];  // ja em voo durante a soma
        v[j] = r[threadIdx.x + j * 256];
        if (!MOE) yv[j] = y[threadIdx.x + j * 256];
    }
    const float ij = 2.0f * sigm(inject[s]);
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        const int i = threadIdx.x + j * 256;
        float yi;
        if (MOE) {
            float acc = 0.f;
            #pragma unroll
            for (int k = 0; k < N_USED; k++) acc += wk[k] * dn[j][k];
            yi = acc + sg * se[j];
        } else yi = yv[j];
        v[j] = v[j] + yi * ij;
        r[i] = v[j];
    }
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) ss += v[j] * v[j];
    ss = block_sum(ss, sh);
    const float k = rsqrtf(ss / NE + eps);
    if (kout && threadIdx.x == 0) kout[s] = k;
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        const int i = threadIdx.x + j * 256;
        const float x = v[j] * k * gg[j];
        if (!kout) xn[s * NE + i] = x;
        if (yq) {
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            const int kk = s * NE + i;
            q8_1_mmq* b = yq + (long long)(kk / 128) * ycols + col;
            b->qs[kk % 128] = (signed char)roundf(x * d_inv);
            if ((threadIdx.x & 31) == 0) b->d4[(kk % 128) / 32] = 1.0f / d_inv;
        }
    }
}

// moe_post_norm com um bloco de 1024 por token (uma stream por grupo de 256 threads): o y do hc_post (ffn = soma dos
// 8 experts + shared) e igual nas 4 streams, e o kernel de 4 blocos por token lia o `down` [8][2048] (64 KiB) quatro vezes
// da L2. Aqui o ffn sai uma vez para a memoria compartilhada. Mesma conta e mesma ordem de soma (bit a bit igual).
__device__ float group_sum(float v, float* sh) {  // soma do grupo de 8 warps, na ordem do block_sum de 256
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; i++) t += sh[(w & ~7) + i];
    return t;
}
extern "C" __global__ void __launch_bounds__(1024) moe_post_norm4_t(const float* down, const float* wts, const float* shexp, const float* sgate, float* R, const float* inject, const float* g, float* xn, float eps, int ssg, int sr, int si, int sx, q8_1_mmq* yq, int ycols, float* kout) {
    __shared__ float sh[32], ys[NE];
    const size_t b = blockIdx.x;
    down += b * N_USED * NE;
    float wk[N_USED];
    #pragma unroll
    for (int k = 0; k < N_USED; k++) wk[k] = wts[b * N_USED + k];
    const float sg = sigm(sgate[b * ssg]);
    #pragma unroll
    for (int j = 0; j < NE / 1024; j++) {
        const int e = threadIdx.x + j * 1024;
        float dn[N_USED];
        #pragma unroll
        for (int k = 0; k < N_USED; k++) dn[k] = down[k * NE + e];
        const float se = shexp[b * NE + e];
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < N_USED; k++) acc += wk[k] * dn[k];
        ys[e] = acc + sg * se;
    }
    __syncthreads();
    const int s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    float* r = R + b * sr + s * NE;
    float v[NE / 256], gg[NE / 256];
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        gg[j] = g[s * NE + tid + j * 256];
        v[j] = r[tid + j * 256];
    }
    const float ij = 2.0f * sigm(inject[b * si + s]);
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        const int i = tid + j * 256;
        v[j] = v[j] + ys[i] * ij;
        r[i] = v[j];
    }
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) ss += v[j] * v[j];
    ss = group_sum(ss, sh);
    const float k = rsqrtf(ss / NE + eps);
    if (kout && tid == 0) kout[b * HC + s] = k;
    #pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        const int i = tid + j * 256;
        const float x = v[j] * k * gg[j];
        if (!kout) xn[b * sx + s * NE + i] = x;
        if (yq) {
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            const int kk = s * NE + i;
            q8_1_mmq* bq = yq + (long long)(kk / 128) * ycols + b;
            bq->qs[kk % 128] = (signed char)roundf(x * d_inv);
            if ((threadIdx.x & 31) == 0) bq->d4[(kk % 128) / 32] = 1.0f / d_inv;
        }
    }
}

// Roteador: softmax sobre 256 logits, top-8, pesos renormalizados.
//   wts[k] = p[ids[k]] / max(sum_k p[ids[k]], 6.103515625e-5)   (clamp f16-min do build_moe_ffn; o GGUF nao tem
//   expert_weights_norm_eps). Saida ordenada por p decrescente; empate -> menor indice de expert (igual topk-moe.cu).
__device__ void moe_route_b(const float* logits, int* ids, float* wts) {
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
    float pv = ex / sum;
    // top-8 por 8 rodadas de argmax no warp 0 (cada lane guarda 8 candidatos: indices t = lane + 32*i).
    // Maior p; empate -> menor indice (igual ao laco serial anterior e ao topk-moe.cu).
    p[t] = pv;
    __syncthreads();
    if (t < 32) {
        float v[8], picked[N_USED], tot = 0.f;
        for (int i = 0; i < 8; i++) v[i] = p[t + 32 * i];
        for (int k = 0; k < N_USED; k++) {
            float bv = v[0]; int bi = t;
            for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = t + 32 * i; }
            for (int o = 16; o; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == t) v[bi >> 5] = -2.f;
            picked[k] = bv; tot += bv;
            if (t == 0) ids[k] = bi;
        }
        tot = fmaxf(tot, 6.103515625e-5f);
        if (t == 0) for (int k = 0; k < N_USED; k++) wts[k] = picked[k] / tot;
    }
}

// out[i] = silu(gate[i]) * up[i]
extern "C" __global__ void swiglu(const float* gate, const float* up, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu(gate[i]) * up[i];
}

// gu = [gate(ff) | up(ff)] por linha (experts: 8 linhas; shared: 1): out[j*ff + i] = silu(gu[j*2ff + i]) * gu[j*2ff + ff + i]
extern "C" __global__ void swiglu_gu(const float* gu, float* out, unsigned ff, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { unsigned j = i / ff, r = i - j * ff; out[i] = silu(gu[j * 2 * ff + r]) * gu[j * 2 * ff + ff + r]; }
}

// out[0] = dot(w, x) sobre n elementos; um bloco (gate escalar do shared expert).
__device__ void dot_f32_b(const float* w, const float* x, float* out, unsigned n) {
    __shared__ float sh[32];
    float s = 0.f;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) s += w[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) out[0] = s;
}

// moe_out[e] = sum_k wts[k] * down[k][e]  (ffn_moe_out);  ffn_out[e] = moe_out[e] + sigmoid(sgate[0]) * shexp[e].
__device__ void moe_out_b(const float* down, const float* wts, const float* shexp, const float* sgate,
                                   float* moe, float* ffn) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NE) return;
    float acc = 0.f;
    for (int k = 0; k < N_USED; k++) acc += wts[k] * down[k * NE + e];
    moe[e] = acc;
    ffn[e] = acc + sigm(sgate[0]) * shexp[e];
}

// Originais = corpo `_b`; versoes `_t`: gridDim.y = coluna (token) com os ponteiros deslocados por `s*` elementos. Mesma conta.
extern "C" __global__ void hc_norm(const float* R, const float* g, float* xn, float eps) { hc_norm_b(R, g, xn, eps); }
extern "C" __global__ void hc_split(const float* li, float* lo, float* inject) { hc_split_b(li, lo, inject); }
extern "C" __global__ void hc_pre(const float* xn, const float* gate, float* a) { hc_pre_b(xn, gate, a); }
extern "C" __global__ void hc_post(const float* y, const float* R, const float* inject, float* Rnew) { hc_post_b(y, R, inject, Rnew); }
extern "C" __global__ void hc_post_norm(const float* y, float* R, const float* inject, const float* g, float* xn, float eps) { hc_post_norm_b<false>(y, R, inject, g, xn, eps); }
extern "C" __global__ void moe_post_norm(const float* down, const float* wts, const float* shexp, const float* sgate, float* R, const float* inject, const float* g, float* xn, float eps) {
    hc_post_norm_b<true>(down, R, inject, g, xn, eps, wts, shexp, sgate); }
extern "C" __global__ void moe_route(const float* logits, int* ids, float* wts) { moe_route_b(logits, ids, wts); }
extern "C" __global__ void dot_f32(const float* w, const float* x, float* out, unsigned n) { dot_f32_b(w, x, out, n); }
extern "C" __global__ void moe_out(const float* down, const float* wts, const float* shexp, const float* sgate, float* moe, float* ffn) { moe_out_b(down, wts, shexp, sgate, moe, ffn); }

extern "C" __global__ void hc_norm_t(const float* R, const float* g, float* xn, float eps, int sr, int sx) {
    hc_norm_b(R + (size_t)blockIdx.y * sr, g, xn + (size_t)blockIdx.y * sx, eps); }
extern "C" __global__ void hc_split_t(const float* li, float* lo, float* inject, int sl, int so, int si) {
    hc_split_b(li + (size_t)blockIdx.y * sl, lo + (size_t)blockIdx.y * so, inject + (size_t)blockIdx.y * si); }
extern "C" __global__ void hc_pre_t(const float* xn, const float* gate, float* a, int sx, int sg, int sa) {
    hc_pre_b(xn + (size_t)blockIdx.y * sx, gate + (size_t)blockIdx.y * sg, a + (size_t)blockIdx.y * sa); }
extern "C" __global__ void hc_post_t(const float* y, const float* R, const float* inject, float* Rnew, int sy, int sr, int si) {
    const size_t b = blockIdx.y; hc_post_b(y + b * sy, R + b * sr, inject + b * si, Rnew + b * sr); }
extern "C" __global__ void hc_post_norm_t(const float* y, float* R, const float* inject, const float* g, float* xn, float eps, int sy, int sr, int si, int sx, q8_1_mmq* yq, int ycols, float* kout) {
    const size_t b = blockIdx.y; hc_post_norm_b<false>(y + b * sy, R + b * sr, inject + b * si, g, xn + b * sx, eps, nullptr, nullptr, nullptr, yq, ycols, (int)b, kout ? kout + b * HC : nullptr); }
extern "C" __global__ void moe_post_norm_t(const float* down, const float* wts, const float* shexp, const float* sgate, float* R, const float* inject, const float* g, float* xn, float eps, int ssg, int sr, int si, int sx, q8_1_mmq* yq, int ycols, float* kout) {
    const size_t b = blockIdx.y; hc_post_norm_b<true>(down + b * N_USED * NE, R + b * sr, inject + b * si, g, xn + b * sx, eps, wts + b * N_USED, shexp + b * NE, sgate + b * ssg, yq, ycols, (int)b, kout ? kout + b * HC : nullptr); }
extern "C" __global__ void moe_route_t(const float* logits, int* ids, float* wts, int sl, int si, int sw) {
    const size_t b = blockIdx.y; moe_route_b(logits + b * sl, ids + b * si, wts + b * sw); }
extern "C" __global__ void dot_f32_t(const float* w, const float* x, float* out, unsigned n, int sx) {
    const size_t b = blockIdx.y; dot_f32_b(w, x + b * sx, out + b, n); }
extern "C" __global__ void moe_out_t(const float* down, const float* wts, const float* shexp, const float* sgate, float* moe, float* ffn, int ssg) {
    const size_t b = blockIdx.y; moe_out_b(down + b * N_USED * NE, wts + b * N_USED, shexp + b * NE, sgate + b * ssg, moe + b * NE, ffn + b * NE); }
