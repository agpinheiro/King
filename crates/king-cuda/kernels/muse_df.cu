// Drafter DFlash2 do Muse Glimmer 1.5 (GGUF arch `dflash`; llama.cpp src/models/dflash.cpp + dflash2.cpp): os kernels que
// nao sao matmul. Os matmuls Q4_K vao pelo mmq.cu, os BF16 (conv_proj, selector_hidden) por `mdf_bf16`.
// Formas fixas: n_embd 6656, 32 heads q, 8 heads kv (GQA 4), head 128, conv de 2 taps em grupos de 16 (416 grupos),
// selector rank 256 top-16. Ativacoes f32 por token (linhas); K/V f16 no layout [kv_head][CELLS][128]: as 2048 primeiras
// celulas sao o anel do contexto injetado (a de posicao p e p % 2048), as 16 seguintes o bloco em curso.
#include <cuda_fp16.h>
#include <math.h>

#define NE 6656
#define HD 128
#define NH 32
#define NKV 8
#define WIN 2048
#define CELLS (WIN + 16)
#define QKVN ((NH + 2 * NKV) * HD)   // 6144
#define NL 5
#define GS 16
#define NG (NE / GS)                 // 416
#define PROJ (4 * NG)                // 1664 = 2 lados x 2 taps x NG
#define TK 16
#define SELR 256
#define NCH 32                       // pedacos do vocabulario no top-k

__device__ float bsum(float v, float* sm) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) t += sm[i];
    return t;
}

__constant__ float IQ4NL[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};

__device__ __forceinline__ float bf2f(unsigned short b) { return __uint_as_float((unsigned)b << 16); }

// x[t] = token_embd[tok[t]] (IQ4_XS: 26 blocos de 136 B por linha), sem norma. Um bloco de 256 por token.
extern "C" __global__ void __launch_bounds__(256) mdf_embed(const unsigned char* tbl, const int* tok, float* x) {
    const unsigned char* row = tbl + (size_t)tok[blockIdx.x] * (NE / 256) * 136;
    x += (size_t)blockIdx.x * NE;
    for (int e = threadIdx.x; e < NE; e += 256) {
        const unsigned char* b = row + (e / 256) * 136;
        const int i = e % 256, ib = i / 32, j = i % 32;
        const float d = __half2float(*(const __half*)b);
        const unsigned sh = *(const unsigned short*)(b + 2);
        const int ls = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
        const unsigned char q = b[8 + 16 * ib + (j % 16)];
        x[e] = d * (float)(ls - 32) * IQ4NL[j < 16 ? (q & 0xF) : (q >> 4)];
    }
}

// out = rms_norm(x) * w, uma linha de NE por bloco de 1024.
extern "C" __global__ void __launch_bounds__(1024) mdf_norm(const float* x, const float* w, float eps, float* out) {
    __shared__ float sm[32];
    x += (size_t)blockIdx.x * NE; out += (size_t)blockIdx.x * NE;
    float ss = 0.f;
    for (int e = threadIdx.x; e < NE; e += 1024) ss += x[e] * x[e];
    const float r = rsqrtf(bsum(ss, sm) / NE + eps);
    for (int e = threadIdx.x; e < NE; e += 1024) out[e] = x[e] * r * w[e];
}

// part[z][t][row] = sum_{k na fatia z} w[row][k] * x[t][k], w BF16 [rows][K], x f32 [T][K], T <= 16, fatias de BK = 512
// colunas (K multiplo de 512). grid (ceil(rows / 32), K / 512), 256 threads: o ladrilho de x da fatia vai uma vez para a smem;
// cada warp faz 4 linhas juntas (cada lane 16 pesos de cada uma), cada leitura de x da smem serve as 4. `mdf_bf16_sum` soma
// as fatias.
#define BT 16
#define BK 512
#define BR 32
extern "C" __global__ void __launch_bounds__(256) mdf_bf16(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ part,
                                                          int rows, int K, int T) {
    __shared__ __align__(16) float xs[BT][BK + 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k0 = blockIdx.y * BK, r0 = blockIdx.x * BR + warp * 4;
    // pesos das 4 linhas pedidos antes da espera pelo x
    uint4 wq[4][2];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint4* wr = (const uint4*)(w + (size_t)min(r0 + j, rows - 1) * K + k0);
        wq[j][0] = wr[lane]; wq[j][1] = wr[32 + lane];
    }
    for (int i = threadIdx.x; i < T * (BK / 4); i += 256) {
        const int t = i / (BK / 4), c = i % (BK / 4);
        *(float4*)&xs[t][c * 4] = *(const float4*)(x + (size_t)t * K + k0 + c * 4);
    }
    __syncthreads();
    float acc[4][BT];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int t = 0; t < BT; t++) acc[j][t] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float wv[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint4 c = wq[j][h];
            wv[j][0] = __uint_as_float(c.x << 16); wv[j][1] = __uint_as_float(c.x & 0xFFFF0000u);
            wv[j][2] = __uint_as_float(c.y << 16); wv[j][3] = __uint_as_float(c.y & 0xFFFF0000u);
            wv[j][4] = __uint_as_float(c.z << 16); wv[j][5] = __uint_as_float(c.z & 0xFFFF0000u);
            wv[j][6] = __uint_as_float(c.w << 16); wv[j][7] = __uint_as_float(c.w & 0xFFFF0000u);
        }
        const int kk = h * 256 + lane * 8;
#pragma unroll
        for (int t = 0; t < BT; t++) {
            if (t < T) {
                const float4 a = *(const float4*)&xs[t][kk], b = *(const float4*)&xs[t][kk + 4];
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int e = 0; e < 8; e++) acc[j][t] = fmaf(wv[j][e], xv[e], acc[j][t]);
            }
        }
    }
    // soma nas 32 lanes: no fim a lane t tem o token t de cada linha
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < BT; t++) {
            float u = acc[j][t];
            for (int o = 16; o; o >>= 1) u += __shfl_xor_sync(0xffffffffu, u, o);
            if (lane == t) v = u;
        }
        if (lane < T && r0 + j < rows) part[((size_t)blockIdx.y * T + lane) * rows + r0 + j] = v;
    }
}

// out[t][row] = sum_z part[z][t][row], nz fatias. grid ceil(T * rows / 256), 256 threads.
extern "C" __global__ void __launch_bounds__(256) mdf_bf16_sum(const float* __restrict__ part, int nz, int n, float* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = 0.f;
    for (int z = 0; z < nz; z++) v += part[(size_t)z * n + i];
    out[i] = v;
}

// Conv dinamica de 2 taps (build_dflash2_conv) sobre as linhas do bloco: o peso do canal c no token t e
// dyn[t][g + NG * (tap + 2 * side)] + base[c + NE * (tap + 2 * side)] (g = c / 16), o tap 1 le o token anterior do bloco
// (zero no primeiro). out = conv(x) (+ resid). Grade (T, NE / 256).
extern "C" __global__ void __launch_bounds__(256) mdf_conv(const float* x, const float* dyn, const float* base, const float* resid, float* out, int side) {
    const int t = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    if (c >= NE) return;
    const int g = c / GS;
    const float* d = dyn + (size_t)t * PROJ;
    float r = (d[g + NG * (2 * side)] + base[c + NE * (2 * side)]) * x[(size_t)t * NE + c];
    if (t > 0) r += (d[g + NG * (1 + 2 * side)] + base[c + NE * (1 + 2 * side)]) * x[(size_t)(t - 1) * NE + c];
    if (resid) r += resid[(size_t)t * NE + c];
    out[(size_t)t * NE + c] = r;
}

// RoPE NEOX (pares i, i + 64) de um vetor de 128 em smem `s`; thread d. Devolve o valor da dimensao d.
__device__ __forceinline__ float rope_neox(const float* s, int d, float pos, float theta) {
    const int i = d & 63;
    float sn, cs;
    sincosf(pos * powf(theta, -(float)i / 64.f), &sn, &cs);
    const float x0 = s[i], x1 = s[i + 64];
    return d < 64 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
}

// qkv [T][6144] = [q 32 x 128 | k 8 x 128 | v 8 x 128] por token. q e k: norma por cabeca (peso qn / kn) e RoPE na posicao
// pos0 + t; q vai para qout [T][32][128], k e v (f16) para a celula WIN + t do bloco. Grade (48, T), bloco de 128. pp != 0: pos0 = *pp
// (o CUDA graph do propose).
extern "C" __global__ void __launch_bounds__(128) mdf_qk(const float* qkv, const float* qn, const float* kn, float eps, int pos0, const int* pp,
                                                         float theta, float* qout, __half* kc, __half* vc) {
    __shared__ float sm[4], s[HD];
    if (pp) pos0 = *pp;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float v = qkv[(size_t)t * QKVN + h * HD + d];
    if (h >= NH + NKV) { vc[((size_t)(h - NH - NKV) * CELLS + WIN + t) * HD + d] = __float2half(v); return; }
    const float r = rsqrtf(bsum(v * v, sm) / HD + eps);
    s[d] = v * r * (h < NH ? qn : kn)[d];
    __syncthreads();
    v = rope_neox(s, d, (float)(pos0 + t), theta);
    if (h < NH) qout[((size_t)t * NH + h) * HD + d] = v;
    else kc[((size_t)(h - NH) * CELLS + WIN + t) * HD + d] = __float2half(v);
}

// Injecao do contexto: kvo [n][5 camadas][k 1024 | v 1024] (k_proj e v_proj do enc normalizado) -> k com norma por cabeca e
// RoPE, v cru, em f16 na celula (pos0 + t) % WIN do anel de cada camada. tbl = 5 ponteiros kn, 5 kc, 5 vc. Grade (n, 40).
extern "C" __global__ void __launch_bounds__(128) mdf_inject(const float* kvo, const unsigned long long* tbl, float eps, int pos0, float theta) {
    __shared__ float sm[4], s[HD];
    const int t = blockIdx.x, l = blockIdx.y / NKV, hh = blockIdx.y % NKV, d = threadIdx.x;
    const float* src = kvo + (size_t)t * (NL * 2 * NKV * HD) + (size_t)l * (2 * NKV * HD) + hh * HD;
    const float* kn = (const float*)tbl[l];
    __half* kc = (__half*)tbl[NL + l];
    __half* vc = (__half*)tbl[2 * NL + l];
    const int cell = (pos0 + t) & (WIN - 1);
    float v = src[d];
    const float r = rsqrtf(bsum(v * v, sm) / HD + eps);
    s[d] = v * r * kn[d];
    __syncthreads();
    kc[((size_t)hh * CELLS + cell) * HD + d] = __float2half(rope_neox(s, d, (float)(pos0 + t), theta));
    vc[((size_t)hh * CELLS + cell) * HD + d] = __float2half(src[NKV * HD + d]);
}

// Atencao nao causal do bloco. A consulta i (posicao pos0 + i) ve as chaves do contexto p em [max(0, pos0 + i - 2047), pos0)
// (celula p % WIN) e as T do bloco (celulas WIN + j). Cada bloco: um kv head e uma consulta, as 4 cabecas q do grupo; um
// warp por chave (lane = 4 dimensoes), softmax online por warp e fusao dos 8 no fim. q [T][32][128] f32; out [T][32 * 128].
// pp != 0: pos0 = *pp.
extern "C" __global__ void __launch_bounds__(256) mdf_attn(const float* q, const __half* kc, const __half* vc, int pos0, const int* pp, int T, float scale,
                                                           float* out) {
    __shared__ float sm_m[8][4], sm_l[8][4], sacc[8][4][HD];
    if (pp) pos0 = *pp;
    const int kvh = blockIdx.x, i = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float sc = scale * 1.4426950408889634f;
    float qv[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
        const float4 a = *(const float4*)(q + ((size_t)i * NH + kvh * 4 + h) * HD + lane * 4);
        qv[h][0] = a.x * sc; qv[h][1] = a.y * sc; qv[h][2] = a.z * sc; qv[h][3] = a.w * sc;
    }
    const int lo = max(0, pos0 + i - (WIN - 1)), nctx = pos0 - lo, ntot = nctx + T;
    const __half* kb = kc + (size_t)kvh * CELLS * HD + lane * 4;
    const __half* vb = vc + (size_t)kvh * CELLS * HD + lane * 4;
    float m[4], l[4], acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++) { m[h] = -INFINITY; l[h] = 0.f; acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f; }
    for (int n = warp; n < ntot; n += 8) {
        const int cell = n < nctx ? ((lo + n) & (WIN - 1)) : WIN + (n - nctx);
        const uint2 kr = *(const uint2*)(kb + (size_t)cell * HD), vr = *(const uint2*)(vb + (size_t)cell * HD);
        const float2 k01 = __half22float2(*(const __half2*)&kr.x), k23 = __half22float2(*(const __half2*)&kr.y);
        float s[4];
#pragma unroll
        for (int h = 0; h < 4; h++) s[h] = qv[h][0] * k01.x + qv[h][1] * k01.y + qv[h][2] * k23.x + qv[h][3] * k23.y;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int h = 0; h < 4; h++) s[h] += __shfl_xor_sync(0xffffffffu, s[h], o);
        const float2 v01 = __half22float2(*(const __half2*)&vr.x), v23 = __half22float2(*(const __half2*)&vr.y);
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float mn = fmaxf(m[h], s[h]), a = exp2f(m[h] - mn), p = exp2f(s[h] - mn);
            l[h] = l[h] * a + p;
            acc[h][0] = acc[h][0] * a + p * v01.x; acc[h][1] = acc[h][1] * a + p * v01.y;
            acc[h][2] = acc[h][2] * a + p * v23.x; acc[h][3] = acc[h][3] * a + p * v23.y;
            m[h] = mn;
        }
    }
#pragma unroll
    for (int h = 0; h < 4; h++) {
        *(float4*)&sacc[warp][h][lane * 4] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        if (lane == 0) { sm_m[warp][h] = m[h]; sm_l[warp][h] = l[h]; }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 4 * HD; idx += 256) {
        const int h = idx / HD, d = idx % HD;
        float mx = -INFINITY;
        for (int w = 0; w < 8; w++) mx = fmaxf(mx, sm_m[w][h]);
        float L = 0.f, A = 0.f;
        for (int w = 0; w < 8; w++) { const float e = exp2f(sm_m[w][h] - mx); L += sm_l[w][h] * e; A += sacc[w][h][d] * e; }
        out[((size_t)i * NH + kvh * 4 + h) * HD + d] = A / L;
    }
}

// ---- top-16 de cada linha de logits [R][V]: fase 1 por pedaco do vocabulario, fase 2 junta os NCH pedacos ----

// Argmax de bloco (valor maior; empate: indice menor). Cada thread traz (v, i); i < 0 = nada. Devolve o vencedor a todas.
__device__ void blk_argmax(float& v, int& i, float* sv, int* si) {
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) { v = ov; i = oi; }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    v = sv[0]; i = si[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); w++)
        if (si[w] >= 0 && (i < 0 || sv[w] > v || (sv[w] == v && si[w] < i))) { v = sv[w]; i = si[w]; }
}

// Fase 1: grade (R, NCH), bloco de 256, smem dinamica = pedaco floats. pv/pi [R][NCH][16].
extern "C" __global__ void __launch_bounds__(256) mdf_topk1(const float* logits, int V, float* pv, int* pi) {
    extern __shared__ float s[];
    __shared__ float sv[8]; __shared__ int si[8];
    const int row = blockIdx.x, c = blockIdx.y, chunk = (V + NCH - 1) / NCH;
    const int beg = c * chunk, n = min(V, beg + chunk) - beg;
    for (int e = threadIdx.x; e < n; e += 256) s[e] = logits[(size_t)row * V + beg + e];
    __syncthreads();
    for (int r = 0; r < TK; r++) {
        float bv = -INFINITY; int bi = -1;
        for (int e = threadIdx.x; e < n; e += 256) if (s[e] > bv) { bv = s[e]; bi = e; }
        blk_argmax(bv, bi, sv, si);
        if (threadIdx.x == 0) { pv[((size_t)row * NCH + c) * TK + r] = bv; pi[((size_t)row * NCH + c) * TK + r] = bi < 0 ? 0 : beg + bi; }
        if (bi >= 0 && threadIdx.x == 0) s[bi] = -INFINITY;
        __syncthreads();
    }
}

// Fase 2: grade R, bloco de 256: top-16 dos NCH * 16 candidatos. cand [R][16] i32 (ordem decrescente), val [R][16].
extern "C" __global__ void __launch_bounds__(256) mdf_topk2(const float* pv, const int* pi, int* cand, float* val) {
    __shared__ float s[NCH * TK]; __shared__ int ix[NCH * TK];
    __shared__ float sv[8]; __shared__ int si[8];
    const int row = blockIdx.x;
    for (int e = threadIdx.x; e < NCH * TK; e += 256) { s[e] = pv[(size_t)row * NCH * TK + e]; ix[e] = pi[(size_t)row * NCH * TK + e]; }
    __syncthreads();
    for (int r = 0; r < TK; r++) {
        // o indice que decide empate e o id do token (nao a posicao em s)
        float bv = -INFINITY; int bi = -1, bp = -1;
        for (int e = threadIdx.x; e < NCH * TK; e += 256)
            if (s[e] > bv || (s[e] == bv && bp >= 0 && ix[e] < bi)) { bv = s[e]; bi = ix[e]; bp = e; }
        blk_argmax(bv, bi, sv, si);
        // o dono do vencedor apaga a entrada (s[e] == bv e ix[e] == bi, unica)
        for (int e = threadIdx.x; e < NCH * TK; e += 256) if (ix[e] == bi && s[e] == bv) s[e] = -INFINITY;
        if (threadIdx.x == 0) { cand[row * TK + r] = bi; val[row * TK + r] = bv; }
        __syncthreads();
    }
}

// Seletor (build_dflash2_selector): linha j (= posicao j + 1 do bloco), p = candidato anterior, k = candidato atual:
// score[p][k] = succ[cand_j[k]] . (pred[prev] * gate_j) + logit_j[k], prev = cand_{j-1}[p] (a ancora na primeira linha).
// Grade R, bloco de 256 (um par (p, k) por thread). gate [R][256], pred/succ BF16 [V][256], scores [R][16 * 16].
extern "C" __global__ void __launch_bounds__(256) mdf_selector(const int* cand, const float* val, const float* gate, const unsigned short* pred,
                                                              const unsigned short* succ, const int* anchor, float* scores) {
    __shared__ float su[TK][SELR + 1], co[TK][SELR + 1];
    const int row = blockIdx.x;
    for (int idx = threadIdx.x; idx < TK * SELR; idx += 256) {
        const int k = idx / SELR, d = idx % SELR;
        su[k][d] = bf2f(succ[(size_t)cand[row * TK + k] * SELR + d]);
        const int pid = row == 0 ? anchor[0] : cand[(row - 1) * TK + k];
        co[k][d] = bf2f(pred[(size_t)pid * SELR + d]) * gate[row * SELR + d];
    }
    __syncthreads();
    const int p = threadIdx.x / TK, k = threadIdx.x % TK;
    float a = 0.f;
    for (int d = 0; d < SELR; d++) a = fmaf(su[k][d], co[p][d], a);
    scores[row * TK * TK + p * TK + k] = a + val[row * TK + k];
}

// Caminhada gulosa do lattice (common/speculative.cpp): predecessor = 0 na primeira linha; em cada linha o melhor score da
// linha do predecessor. ids [R] = token escolhido, conf [R] = 1 / sum exp(s - smax) (a probabilidade do escolhido).
extern "C" __global__ void mdf_walk(const int* cand, const float* scores, int R, int* ids, float* conf) {
    if (threadIdx.x) return;
    int prev = 0;
    for (int r = 0; r < R; r++) {
        const float* s = scores + r * TK * TK + prev * TK;
        int b = 0;
        for (int k = 1; k < TK; k++) if (s[k] > s[b]) b = k;
        float sum = 0.f;
        for (int k = 0; k < TK; k++) sum += expf(s[k] - s[b]);
        ids[r] = cand[r * TK + b];
        conf[r] = 1.f / sum;
        prev = b;
    }
}
