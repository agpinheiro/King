// Kernels soltos do forward (F2): argmax dos logits na GPU. Empate -> menor indice (como o golden).
#include <math.h>
#include <cuda_fp16.h>

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// 1 bloco de 1024 threads; out[0] = indice do maior x[0..n).
extern "C" __global__ void argmax_f32(const float* x, int n, int* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (better(x[i], i, bv, bi)) { bv = x[i]; bi = i; }
    for (int m = 16; m; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = sv[threadIdx.x]; bi = si[threadIdx.x];
        for (int m = 16; m; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (threadIdx.x == 0) out[0] = bi;
    }
}

// ---- F4a-2: argmax multi-bloco + embedding no dispositivo.

__device__ void block_best(float& bv, int& bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int m = 16; m; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, m);
        int oi = __shfl_xor_sync(0xffffffffu, bi, m);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x < 32) {
        const bool in = threadIdx.x < (blockDim.x >> 5);
        bv = in ? sv[threadIdx.x] : -INFINITY; bi = in ? si[threadIdx.x] : 0x7fffffff;
        for (int m = 16; m; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
    }
}

// Grid de G blocos de 1024 threads. Cada bloco grava seu melhor em (pv, pi); o ultimo a terminar (contador) reduz os G
// parciais, grava out[0] (empate -> menor indice, igual ao argmax_f32), zera o contador (o graph relanca) e soma 1 em
// *posp (a posicao do proximo token, se posp != null).
__device__ void argmax_mb_b(const float* x, int n, float* pv, int* pi, unsigned* cnt, int* out, unsigned* posp) {
    __shared__ bool last;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (better(x[i], i, bv, bi)) { bv = x[i]; bi = i; }
    block_best(bv, bi);
    if (threadIdx.x == 0) {
        pv[blockIdx.x] = bv; pi[blockIdx.x] = bi;
        __threadfence();
        last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = -INFINITY; bi = 0x7fffffff;
    for (int i = threadIdx.x; i < gridDim.x; i += blockDim.x) {
        float v = __ldcg(pv + i); int j = __ldcg(pi + i);
        if (better(v, j, bv, bi)) { bv = v; bi = j; }
    }
    block_best(bv, bi);
    if (threadIdx.x == 0) { out[0] = bi; *cnt = 0; if (posp) *posp += 1; }
}

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, int& sc, int& mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Linha do token_embd (Q5_K, 2048 = 8 blocos) -> r[4][2048] (o mesmo vetor nas 4 streams). Grid 8 x 256 threads;
// as contas sao as do dequant_row da CPU (sem FMA, para sair bit a bit igual).
__device__ void embed_q5k_b(const unsigned char* tbl, const int* tokp, int vocab, float* r) {
    int tok = *tokp;
    if (tok < 0 || tok >= vocab) tok = 0;
    const unsigned char* b = tbl + ((size_t)tok * 8 + blockIdx.x) * 176;
    const int t = threadIdx.x, j = t >> 6, i = t & 63, h = i >> 5, l = i & 31;
    const float d = __half2float(*(const __half*)b), dmin = __half2float(*(const __half*)(b + 2));
    int sc, mn;
    scale_min_k4(2 * j + h, b + 4, sc, mn);
    const unsigned char* qh = b + 16; const unsigned char* qs = b + 48;
    const unsigned char q = qs[32 * j + l];
    const int v = (h ? (q >> 4) : (q & 0xF)) + ((qh[l] >> (2 * j + h)) & 1) * 16;
    const float y = __fsub_rn(__fmul_rn(__fmul_rn(d, (float)sc), (float)v), __fmul_rn(dmin, (float)mn));
    const int idx = blockIdx.x * 256 + t;
    for (int s = 0; s < 4; s++) r[s * 2048 + idx] = y;
}

// Antes da PLE: espera o host liberar (flag != 0 em memoria pinned mapeada), consome a flag (volta a 0). O host lanca o
// graph do token antes de saber o id e so entao calcula as linhas da PLE; este kernel segura o stream ate la.
// Limite de ~1 s de espera para nunca passar do TDR; o host libera em microssegundos.
extern "C" __global__ void wait_flag(volatile unsigned* f) {
    const long long t0 = clock64();
    while (*f == 0 && clock64() - t0 < 1500000000LL) { }
    *f = 0;
    __threadfence_system();
}

// Puxa `bytes` de `p` para a L2 (1 linha de 128 B por thread e passada), sem esperar os dados: serve para esconder a
// latencia de DRAM de um GEMV pequeno que vem logo depois (roda num ramo paralelo do graph).
extern "C" __global__ void l2_prefetch(const char* p, unsigned long long bytes) {
    for (unsigned long long o = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 128; o < bytes; o += (unsigned long long)gridDim.x * blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
}
extern "C" __global__ void l2_prefetch_last(const char* p, unsigned long long bytes) {
    for (unsigned long long o = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 128; o < bytes; o += (unsigned long long)gridDim.x * blockDim.x * 128)
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + o));
}

extern "C" __global__ void argmax_mb(const float* x, int n, float* pv, int* pi, unsigned* cnt, int* out, unsigned* posp) { argmax_mb_b(x, n, pv, pi, cnt, out, posp); }
extern "C" __global__ void embed_q5k(const unsigned char* tbl, const int* tokp, int vocab, float* r) { embed_q5k_b(tbl, tokp, vocab, r); }
// Colunas em gridDim.y: x + y*n, parciais pv/pi por coluna (gridDim.x cada), contador cnt[y], out[y]; sem posp.
extern "C" __global__ void argmax_mb_t(const float* x, int n, float* pv, int* pi, unsigned* cnt, int* out) {
    const size_t b = blockIdx.y; argmax_mb_b(x + b * n, n, pv + b * gridDim.x, pi + b * gridDim.x, cnt + b, out + b, nullptr); }
extern "C" __global__ void embed_q5k_t(const unsigned char* tbl, const int* tokp, int vocab, float* r) {
    embed_q5k_b(tbl, tokp + blockIdx.y, vocab, r + (size_t)blockIdx.y * 8192); }
