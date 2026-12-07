// Drafter de bloco DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2) no King. Referencia numerica: tools/dflash/dflash_ref.py;
// arquitetura e citacoes em docs/dflash2-aceitacao.md (secao 1 e "Implementacao no King").
//
// Uma chamada de `propose` e: prep (embeddings do bloco e tabela de RoPE) -> 5 camadas (8 kernels cada) -> norma final
// -> cabeca do alvo (fora daqui) -> seletor. A ingestao (`observe`) e: fc sobre as linhas do gancho -> hidden_norm e
// K/V das 5 camadas -> k_norm + RoPE -> anel de KV.
//
// GEMV com N linhas de ativacao (N = linhas do bloco, ou posicoes ingeridas, <= 8): pesos int8 com escala f32 por
// grupo de 128 colunas, ou bf16, re-arrumados na carga (dflash/weights.rs) para que a lane L leia 16 B contiguos e use
// a ativacao x[k0 + 128 j + 4 L .. + 4] (float4 sem conflito de banco na smem). Um warp faz RW = 4 linhas; o bloco, 8
// warps, divididos em KS fatias de K. Acumulacao em f32.
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned int u32;
typedef unsigned short u16;

#define DM 2048
#define HDIM 128
#define FFN 6144
#define RING 2048
#define NHK 5
#define QKV 2560
#define NCO 512
#define TOPK 16
#define RANK 256
#define NSPLIT 64
#define SPLIT_POS 32
#define CHUNK 32
static_assert(SPLIT_POS == CHUNK, "atencao: um pedaco por split (os warps ociosos saem cedo)");
#define KC 2048
#define RW 4
#define EPSN 1e-6f
#define FULL 0xffffffffu
#define NEG_INF __int_as_float(0xff800000)

// Parametros de uma chamada, na memoria do dispositivo (o host copia antes; um CUDA graph le daqui).
struct DParams {
    int P;        // posicao da ancora (slot 0 do bloco)
    int anchor;   // id da ancora
    int nb;       // linhas do bloco (k + 1)
    int use_sel;  // 1 = reticulado do seletor; 0 = top-1 da cabeca por slot
    float temp;   // 0 = greedy
    u32 seed;     // amostragem: semente da chamada
    int pos0;     // ingestao: primeira posicao
    int m;        // ingestao: posicoes
};

enum { PRO_X = 0, PRO_RMS = 1, PRO_CONV = 2, PRO_HOOK = 3 };
enum { EPI_STORE = 0, EPI_CONV = 1, EPI_SILU = 2 };

struct GemvArgs {
    const void* w;       // pesos re-arrumados
    const float* sc;     // int8: escalas [rows][K / 128]
    const void* x;       // entrada: f32 [n][ldx]; PRO_HOOK: o anel do gancho, bf16 [RING][5 * 2048]
    const float* nw;     // PRO_RMS / PRO_CONV: peso da RMSNorm [2048]
    const float* co;     // coeficientes da convolucao [n][512] (lado, tap, grupo)
    const float* base;   // base_kernel do lado 0 [2][2048] (prologo)
    const float* base1;  // base_kernel do lado 1 [2][2048] (epilogo EPI_CONV)
    float* y;            // saida; EPI_CONV: o residuo h [n][2048] (soma)
    const DParams* dp;
    int rows, K, ldx, ldy;
};

__device__ __forceinline__ float bflo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bfhi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
// byte k de u (= int8 ^ 0x80) como float + 2^23 + 128, sem I2F
__device__ __forceinline__ float ub(u32 u, int k) { return __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440 | k)); }
#define BIAS8 8388736.f

__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// Prologo: a entrada do GEMV na smem, xs[n][KC], colunas kc .. kc + kn.
template <int N, int PRO>
__device__ __forceinline__ void load_x(const GemvArgs& a, float* xs, int kc, int kn) {
    const int t = threadIdx.x;
    if (PRO == PRO_HOOK) {
        const u16* hk = (const u16*)a.x;
        const int pos0 = a.dp->pos0;
        for (int i = t; i < N * kn / 8; i += 256) {
            const int n = i / (kn / 8), c = (i % (kn / 8)) * 8;
            const int slot = (pos0 + n) & (RING - 1);
            uint4 v = *(const uint4*)(hk + (size_t)slot * (NHK * DM) + kc + c);
            float* d = xs + n * KC + c;
            *(float4*)d = make_float4(bflo(v.x), bfhi(v.x), bflo(v.y), bfhi(v.y));
            *(float4*)(d + 4) = make_float4(bflo(v.z), bfhi(v.z), bflo(v.w), bfhi(v.w));
        }
        return;
    }
    const float* x = (const float*)a.x;
    for (int i = t; i < N * kn / 4; i += 256) {
        const int n = i / (kn / 4), c = (i % (kn / 4)) * 4;
        *(float4*)(xs + n * KC + c) = *(const float4*)(x + (size_t)n * a.ldx + kc + c);
    }
    if (PRO == PRO_X) return;
    // RMSNorm (K = 2048, um pedaco so): warp w soma a linha w
    __shared__ float rinv[8];
    __syncthreads();
    const int warp = t >> 5, lane = t & 31;
    if (warp < N) {
        float s = 0.f;
        for (int c = lane * 4; c < DM; c += 128) { float4 v = *(const float4*)(xs + warp * KC + c); s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
        s = warp_sum(s);
        if (lane == 0) rinv[warp] = rsqrtf(s / DM + EPSN);
    }
    __syncthreads();
    // cada thread fica com 2 quartetos de colunas, em todas as linhas (a convolucao mistura a linha n com a n - 1)
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int c = (t + h * 256) * 4;
        const float4 w = *(const float4*)(a.nw + c);
        float4 v[N];
#pragma unroll
        for (int n = 0; n < N; n++) {
            float4 u = *(const float4*)(xs + n * KC + c);
            const float r = rinv[n];
            v[n] = make_float4(u.x * r * w.x, u.y * r * w.y, u.z * r * w.z, u.w * r * w.w);
        }
        if (PRO == PRO_CONV) {
            // out[n] = (b0 + co[n][0][g]) x[n] + (b1 + co[n][1][g]) x[n-1], g = c / 16 (os 4 canais no mesmo grupo)
            const float4 b0 = *(const float4*)(a.base + c), b1 = *(const float4*)(a.base + DM + c);
            const int g = c >> 4;
#pragma unroll
            for (int n = N - 1; n >= 0; n--) {
                const float d0 = a.co[n * NCO + g], d1 = a.co[n * NCO + 128 + g];
                float4 o = make_float4((b0.x + d0) * v[n].x, (b0.y + d0) * v[n].y, (b0.z + d0) * v[n].z, (b0.w + d0) * v[n].w);
                if (n > 0) {
                    o.x += (b1.x + d1) * v[n - 1].x; o.y += (b1.y + d1) * v[n - 1].y;
                    o.z += (b1.z + d1) * v[n - 1].z; o.w += (b1.w + d1) * v[n - 1].w;
                }
                v[n] = o;
            }
        }
#pragma unroll
        for (int n = 0; n < N; n++) *(float4*)(xs + n * KC + c) = v[n];
    }
}

// produto de um quarteto de pesos (int8 numa word, ou bf16 em duas) com a ativacao
__device__ __forceinline__ float dot_i8(u32 w, float4 x) {
    const u32 u = w ^ 0x80808080u;
    return (ub(u, 0) - BIAS8) * x.x + (ub(u, 1) - BIAS8) * x.y + (ub(u, 2) - BIAS8) * x.z + (ub(u, 3) - BIAS8) * x.w;
}
__device__ __forceinline__ float dot_bf(u32 w0, u32 w1, float4 x) {
    return bflo(w0) * x.x + bfhi(w0) * x.y + bflo(w1) * x.z + bfhi(w1) * x.w;
}

// palavra j de um uint4 (j constante depois do unroll; sem ponteiro, para o vetor ficar em registradores)
__device__ __forceinline__ u32 wget(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

template <int N, bool I8, int KS, int PRO, int EPI>
__device__ __forceinline__ void gemv_body(const GemvArgs& a) {
    extern __shared__ float4 smem4[];
    float* xs = (float*)smem4;
    __shared__ float red[KS > 1 ? (KS - 1) * (8 / KS) * 32 : 1];
    constexpr int SPAN = I8 ? 512 : 256, SL = I8 ? 4 : 2, ES = I8 ? 1 : 2, RG = 8 / KS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rg = warp % RG, kp = warp / RG;
    const int r0 = (blockIdx.x * RG + rg) * RW;
    const int K = a.K, nsc = K / 128;
    const size_t rowb = (size_t)K * ES;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    for (int kc = 0; kc < K; kc += KC) {
        const int kn = min(KC, K - kc);
        // o primeiro span de pesos (e as escalas) do warp para o L2 antes do prologo: a latencia da DRAM corre junto com
        // x/RMS/conv. So o primeiro: o pedaco inteiro de todos os blocos residentes passa dos 6 MB do L2 (no gu, 10 MB) e
        // e expulso antes do uso (medido: gu 48 -> 55 us)
        if ((lane & 7) == 0 && kp < kn / SPAN) {
#pragma unroll
            for (int r = 0; r < RW; r++)
                pf_l2((const char*)a.w + (size_t)(r0 + r) * rowb + (size_t)(kc + kp * SPAN) * ES + lane * 16);   // SPAN * ES = 512 B
        }
        if (I8 && lane < RW) pf_l2(a.sc + (size_t)(r0 + lane) * nsc + kc / 128);
        if (kc) __syncthreads();
        load_x<N, PRO>(a, xs, kc, kn);
        __syncthreads();
        const int nsp = kn / SPAN;
#pragma unroll 2
        for (int s = kp; s < nsp; s += KS) {
            const int k0 = kc + s * SPAN;
            uint4 wv[RW];
            float scl[RW][SL];
#pragma unroll
            for (int r = 0; r < RW; r++) {
                wv[r] = __ldg((const uint4*)((const char*)a.w + (size_t)(r0 + r) * rowb + (size_t)k0 * ES) + lane);
                if (I8) {
#pragma unroll
                    for (int j = 0; j < SL; j++) scl[r][j] = __ldg(a.sc + (size_t)(r0 + r) * nsc + k0 / 128 + j);
                }
            }
#pragma unroll
            for (int j = 0; j < SL; j++) {
                float4 xv[N];
#pragma unroll
                for (int n = 0; n < N; n++) xv[n] = *(const float4*)(xs + n * KC + (k0 - kc) + j * 128 + lane * 4);
#pragma unroll
                for (int r = 0; r < RW; r++) {
#pragma unroll
                    for (int n = 0; n < N; n++) {
                        if (I8) acc[r * 8 + n] += scl[r][j] * dot_i8(wget(wv[r], j), xv[n]);
                        else acc[r * 8 + n] += dot_bf(wget(wv[r], 2 * j), wget(wv[r], 2 * j + 1), xv[n]);
                    }
                }
            }
        }
    }
    // reducao: a lane L fica com o valor de indice L = r * 8 + n. A transposta (31 shuffles) com `lane & s ? acc[i] :
    // acc[i + s]` vira indexacao dinamica e manda acc[] para a memoria local; 32 somas de warp (160 shuffles, uma vez por
    // warp) saem mais baratas que isso.
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const float t2 = warp_sum(acc[i]);
        if (lane == i) v = t2;
    }
    if (KS > 1) {
        if (kp) red[((kp - 1) * RG + rg) * 32 + lane] = v;
        __syncthreads();
        if (kp) return;
#pragma unroll
        for (int q = 1; q < KS; q++) v += red[((q - 1) * RG + rg) * 32 + lane];
    }
    const int r = lane >> 3, n = lane & 7, row = r0 + r;
    if (EPI == EPI_STORE) {
        if (n < N) a.y[(size_t)n * a.ldy + row] = v;
    } else if (EPI == EPI_CONV) {
        const float vp = __shfl_up_sync(FULL, v, 1);
        if (n < N) {
            const int g = row >> 4;
            float o = (a.base1[row] + a.co[n * NCO + 256 + g]) * v;
            if (n > 0) o += (a.base1[DM + row] + a.co[n * NCO + 384 + g]) * vp;
            a.y[n * DM + row] += o;
        }
    } else {
        const float u = __shfl_xor_sync(FULL, v, 8);
        if (n < N && !(r & 1)) a.y[(size_t)n * a.ldy + (row >> 1)] = v / (1.f + __expf(-v)) * u;
    }
}

#define GEMV1(NAME, TY, I8, KS, PRO, EPI, N) \
    extern "C" __global__ void __launch_bounds__(256) dfl_gemv_##TY##_##NAME##_n##N(GemvArgs a) { gemv_body<N, I8, KS, PRO, EPI>(a); }
#define GEMVN(NAME, TY, I8, KS, PRO, EPI) \
    GEMV1(NAME, TY, I8, KS, PRO, EPI, 1) GEMV1(NAME, TY, I8, KS, PRO, EPI, 2) GEMV1(NAME, TY, I8, KS, PRO, EPI, 3) \
    GEMV1(NAME, TY, I8, KS, PRO, EPI, 4) GEMV1(NAME, TY, I8, KS, PRO, EPI, 5) GEMV1(NAME, TY, I8, KS, PRO, EPI, 6) \
    GEMV1(NAME, TY, I8, KS, PRO, EPI, 7) GEMV1(NAME, TY, I8, KS, PRO, EPI, 8)
#define GEMVT(NAME, KS, PRO, EPI) GEMVN(NAME, i8, true, KS, PRO, EPI) GEMVN(NAME, bf, false, KS, PRO, EPI)

// rms: kernel_projection das convolucoes e K/V da ingestao; conv: qkv; oc: o_proj e down (soma no residuo);
// gu: gate/up intercalados (silu * up); hook: fc sobre o gancho; x: entrada pronta (hidden_projection do seletor)
// KS (fatias de K por bloco) tem que bater com GEMV_KS em dflash/mod.rs. Mais fatias = mais blocos, e cada bloco paga o
// prologo inteiro (x, RMS, convolucao): com KS 4 (2 no gu) tudo ficou 20 a 50 % mais lento (medido, 2026-12-07)
GEMVT(rms, 2, PRO_RMS, EPI_STORE)
GEMVT(conv, 2, PRO_CONV, EPI_STORE)
GEMVT(oc, 2, PRO_X, EPI_CONV)
GEMVT(gu, 1, PRO_CONV, EPI_SILU)
GEMVT(hook, 2, PRO_HOOK, EPI_STORE)
GEMVT(x, 2, PRO_X, EPI_STORE)

// ---------------------------------------------------------------------------------------------------------------------
// RoPE neox, theta 1e7, 128 dimensoes: angulo em f64 como na referencia (pos * theta^(-2i/128), cos/sin em f64).
__device__ __forceinline__ float2 rope_cs(int pos, int i) {
    const double inv = exp(-(double)(2 * i) / HDIM * log(1e7));
    double s, c;
    sincos((double)pos * inv, &s, &c);
    return make_float2((float)c, (float)s);
}

// Bloco: h[0] = embedding da ancora, h[1..nb) = embedding do MASK; cs[j][i] = (cos, sin) da posicao P + j.
extern "C" __global__ void dfl_prep(const float* __restrict__ emb_anchor, const float* __restrict__ emb_mask,
                                    float* __restrict__ h, float2* __restrict__ cs, const DParams* __restrict__ dp) {
    const int j = blockIdx.x, t = threadIdx.x;
    const float* src = j ? emb_mask : emb_anchor;
    for (int c = t * 4; c < DM; c += 1024) *(float4*)(h + j * DM + c) = *(const float4*)(src + c);
    if (t < 64) cs[j * 64 + t] = rope_cs(dp->P + j, t);
}

// Ingestao, depois do GEMV de K/V: k_norm + RoPE na posicao absoluta, e K, V em f16 no anel da camada.
// grid (m, 5 camadas), 256 threads: t = cabeca * 128 + d. kvraw [m][2560]: camada l em l * 512 (K 256, V 256).
extern "C" __global__ void dfl_kv_store(const float* __restrict__ kvraw, const float* __restrict__ kn, __half* __restrict__ Kr,
                                        __half* __restrict__ Vr, int* __restrict__ tag, const DParams* __restrict__ dp) {
    const int i = blockIdx.x, l = blockIdx.y, t = threadIdx.x, d = t & 127;
    const int pos = dp->pos0 + i, slot = pos & (RING - 1);
    __shared__ float ks[256];
    __shared__ float ss[8];
    const float* src = kvraw + (size_t)i * QKV + l * 512;
    float k = src[t];
    float q = warp_sum(k * k);
    if ((t & 31) == 0) ss[t >> 5] = q;
    __syncthreads();
    const int hb = (t >> 7) * 4;
    const float r = rsqrtf((ss[hb] + ss[hb + 1] + ss[hb + 2] + ss[hb + 3]) / HDIM + EPSN);
    k = k * r * kn[l * HDIM + d];
    ks[t] = k;
    __syncthreads();
    const float2 c = rope_cs(pos, d & 63);
    const float o = d < 64 ? k * c.x - ks[t + 64] * c.y : k * c.x + ks[t - 64] * c.y;
    const size_t off = ((size_t)l * RING + slot) * 256 + t;
    Kr[off] = __float2half_rn(o);
    Vr[off] = __float2half_rn(src[256 + t]);
    if (l == 0 && t == 0) tag[slot] = pos;
}

// truncate: invalida os slots do anel com posicao >= n (o contexto volta a ter so as posicoes < n). grid 8, 256 threads
extern "C" __global__ void dfl_trunc(int* __restrict__ tag, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < RING && tag[i] >= n) tag[i] = -1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Atencao do bloco: GQA 16/2, janela de 2048, contexto (anel) + causal dentro do bloco.
// grid (NSPLIT + 1, 2 cabecas de KV): o split s < NSPLIT cobre as posicoes P - 2047 + s * 32 .. + 32 do contexto (um
// pedaco de CHUNK chaves: com 4 pedacos por bloco eram so 34 blocos, presos na leitura da smem, 69 us por camada); o
// split NSPLIT, as chaves do proprio bloco. Cada bloco: as consultas q = j * 8 + hl (linha j, cabeca 8 g + hl), 4
// threads por consulta (a thread kg fica com as dimensoes kg * 4 + 16 i), softmax online em base 2. Saida parcial
// (m, l, o) por split; dfl_attn_comb junta.
struct AttnArgs {
    const float* qkv;    // [nb][2560] (q, k, v crus)
    const float* qn; const float* kn;   // [128]
    const __half* Kr; const __half* Vr; // anel da camada [RING][2][128]
    const int* tag;      // [RING]: posicao guardada no slot
    const float2* cs;    // [nb][64]
    float* part;         // [2][NSPLIT + 1][64][132]
    const DParams* dp;
};
#define PSTR 132

// carrega 32 dimensoes (kg * 4 + 16 i) de um vetor de cabeca, normaliza (rms sobre as 4 threads), aplica o peso e a RoPE
__device__ __forceinline__ void head_vec(const float* src, const float* w, float2 const* cs, float mul, float* v, int kg) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float4 u = *(const float4*)(src + kg * 4 + 16 * i);
        v[4 * i] = u.x; v[4 * i + 1] = u.y; v[4 * i + 2] = u.z; v[4 * i + 3] = u.w;
        s += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    }
    s += __shfl_xor_sync(FULL, s, 1);
    s += __shfl_xor_sync(FULL, s, 2);
    const float r = rsqrtf(s / HDIM + EPSN);
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) v[4 * i + e] *= r * w[kg * 4 + 16 * i + e];
    // par (d, d + 64): i e i + 4 na mesma thread
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float2 c = cs[kg * 4 + 16 * i + e];
            const float x = v[4 * i + e], y = v[4 * (i + 4) + e];
            v[4 * i + e] = (x * c.x - y * c.y) * mul;
            v[4 * (i + 4) + e] = (y * c.x + x * c.y) * mul;
        }
}

template <int N>
__device__ __forceinline__ void attn_body(const AttnArgs& a) {
    const int s = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const int q = t >> 2, kg = t & 3, j = q >> 3, hl = q & 7;
    const bool act = q < N * 8;
    __shared__ __align__(16) float Ks[CHUNK][HDIM];
    __shared__ __align__(16) float Vs[CHUNK][HDIM];
    __shared__ float Ps[64][CHUNK + 1];
    __shared__ int kp[CHUNK];
    const int P = a.dp->P;
    // consulta: escala 1/sqrt(128) e log2(e) (softmax em base 2)
    float qv[32];
    if (act) head_vec(a.qkv + j * QKV + (8 * g + hl) * HDIM, a.qn, a.cs + j * 64, 0.08838834764831845f * 1.4426950408889634f, qv, kg);
    float m = NEG_INF, l = 0.f, o[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = 0.f;
    const int lo = P - (RING - 1) + s * SPLIT_POS;   // primeira posicao do split
    const int nch = s < NSPLIT ? SPLIT_POS / CHUNK : 1;
    for (int ch = 0; ch < nch; ch++) {
        __syncthreads();
        if (s < NSPLIT) {
            const int p0 = lo + ch * CHUNK;
            if (p0 + CHUNK <= 0 || p0 >= P) continue;   // uniforme no bloco
            // 32 chaves x 128 f16 = 512 uint4: 2 por thread
            for (int i = t; i < CHUNK * 16; i += 256) {
                const int kk = i >> 4, c = (i & 15) * 8, p = p0 + kk;
                const bool ok = p >= 0 && p < P && a.tag[p & (RING - 1)] == p;
                const size_t off = ((size_t)(p & (RING - 1)) * 2 + g) * HDIM + c;
                uint4 kv = ok ? *(const uint4*)(a.Kr + off) : make_uint4(0, 0, 0, 0);
                uint4 vv = ok ? *(const uint4*)(a.Vr + off) : make_uint4(0, 0, 0, 0);
                const __half2* kh = (const __half2*)&kv; const __half2* vh = (const __half2*)&vv;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    float2 f = __half22float2(kh[e]); Ks[kk][c + 2 * e] = f.x; Ks[kk][c + 2 * e + 1] = f.y;
                    f = __half22float2(vh[e]); Vs[kk][c + 2 * e] = f.x; Vs[kk][c + 2 * e + 1] = f.y;
                }
                if ((i & 15) == 0) kp[kk] = ok ? p : -1;
            }
        } else {
            // chaves do bloco (k_norm + RoPE da posicao P + kk), 4 threads por chave como nas consultas; as linhas >= N
            // repetem a ultima (os shuffles pedem o warp inteiro) e ficam mascaradas
            if (t < CHUNK * 4) {
                const int kk = t >> 2, kq = t & 3, rr = min(kk, N - 1);
                float kvv[32];
                head_vec(a.qkv + rr * QKV + 2048 + g * HDIM, a.kn, a.cs + rr * 64, 1.f, kvv, kq);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    *(float4*)&Ks[kk][kq * 4 + 16 * i] = make_float4(kvv[4 * i], kvv[4 * i + 1], kvv[4 * i + 2], kvv[4 * i + 3]);
                    *(float4*)&Vs[kk][kq * 4 + 16 * i] = *(const float4*)(a.qkv + rr * QKV + 2304 + g * HDIM + kq * 4 + 16 * i);
                }
                if (kq == 0) kp[kk] = kk < N ? P + kk : -1;
            }
        }
        __syncthreads();
        // um pedaco so por bloco (sem __syncthreads adiante): os warps sem consulta (q >= 8 N, uniforme no warp) saem
        if (!act) return;
        // escores parciais da thread nas suas 32 dimensoes, para as 32 chaves
        float sc[32];
#pragma unroll
        for (int kk = 0; kk < CHUNK; kk++) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 kv = *(const float4*)&Ks[kk][kg * 4 + 16 * i];
                acc += qv[4 * i] * kv.x + qv[4 * i + 1] * kv.y + qv[4 * i + 2] * kv.z + qv[4 * i + 3] * kv.w;
            }
            sc[kk] = acc;
        }
        // reducao transposta entre as 4 threads: a thread kg fica com as chaves kg * 8 .. + 8
#pragma unroll
        for (int st = 2; st >= 1; st >>= 1) {
            const bool up = kg & st;
#pragma unroll
            for (int i = 0; i < 8 * st; i++) {
                const float send = up ? sc[i] : sc[i + 8 * st], keep = up ? sc[i + 8 * st] : sc[i];
                sc[i] = keep + __shfl_xor_sync(FULL, send, st);
            }
        }
        // mascara: contexto na janela da linha j (p > P + j - 2048); bloco causal (chave i <= j)
        float cm = NEG_INF;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int p = kp[kg * 8 + i];
            const bool ok = act && p >= 0 && (s < NSPLIT ? p > P + j - RING : p <= P + j);
            sc[i] = ok ? sc[i] : NEG_INF;
            cm = fmaxf(cm, sc[i]);
        }
        cm = fmaxf(cm, __shfl_xor_sync(FULL, cm, 1));
        cm = fmaxf(cm, __shfl_xor_sync(FULL, cm, 2));
        const float mn = fmaxf(m, cm);
        const float alpha = mn == NEG_INF ? 1.f : exp2f(m - mn);
        float ps = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float p = mn == NEG_INF ? 0.f : exp2f(sc[i] - mn);
            Ps[q][kg * 8 + i] = p;
            ps += p;
        }
        ps += __shfl_xor_sync(FULL, ps, 1);
        ps += __shfl_xor_sync(FULL, ps, 2);
        l = l * alpha + ps;
        m = mn;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 32; i++) o[i] *= alpha;
#pragma unroll 4
        for (int kk = 0; kk < CHUNK; kk++) {
            const float p = Ps[q][kk];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 vv = *(const float4*)&Vs[kk][kg * 4 + 16 * i];
                o[4 * i] += p * vv.x; o[4 * i + 1] += p * vv.y; o[4 * i + 2] += p * vv.z; o[4 * i + 3] += p * vv.w;
            }
        }
    }
    if (!act) return;
    float* dst = a.part + ((size_t)(g * (NSPLIT + 1) + s) * 64 + q) * PSTR;
    if (kg == 0) { dst[0] = m; dst[1] = l; }
#pragma unroll
    for (int i = 0; i < 8; i++) *(float4*)(dst + 4 + kg * 4 + 16 * i) = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
}

#define ATTN1(N) extern "C" __global__ void __launch_bounds__(256) dfl_attn_n##N(AttnArgs a) { attn_body<N>(a); }
ATTN1(1) ATTN1(2) ATTN1(3) ATTN1(4) ATTN1(5) ATTN1(6) ATTN1(7) ATTN1(8)

// junta os splits: grid (nb, 16 cabecas), 128 threads (d). out [nb][2048]
extern "C" __global__ void dfl_attn_comb(const float* __restrict__ part, float* __restrict__ out) {
    const int j = blockIdx.x, h = blockIdx.y, d = threadIdx.x, g = h >> 3, q = j * 8 + (h & 7);
    const float* p = part + ((size_t)g * (NSPLIT + 1) * 64 + q) * PSTR;
    float M = NEG_INF;
    for (int s = 0; s <= NSPLIT; s++) M = fmaxf(M, p[(size_t)s * 64 * PSTR]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s <= NSPLIT; s++) {
        const float* ps = p + (size_t)s * 64 * PSTR;
        const float ms = ps[0];
        if (ms == NEG_INF) continue;
        const float w = exp2f(ms - M);
        L += w * ps[1];
        O += w * ps[4 + d];
    }
    out[j * DM + h * HDIM + d] = O / L;
}

// norma final nas linhas 1..nb-1 (os slots que propoem): hs[j - 1] = rms(h[j]) * norm. grid nb - 1, 256 threads
extern "C" __global__ void dfl_out_norm(const float* __restrict__ h, const float* __restrict__ w, float* __restrict__ hs) {
    const int j = blockIdx.x + 1, t = threadIdx.x;
    __shared__ float ss[8];
    const float* x = h + j * DM;
    float v[8], s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = x[t + 256 * i]; s += v[i] * v[i]; }
    s = warp_sum(s);
    if ((t & 31) == 0) ss[t >> 5] = s;
    __syncthreads();
    s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += ss[i];
    const float r = rsqrtf(s / DM + EPSN);
#pragma unroll
    for (int i = 0; i < 8; i++) hs[(j - 1) * DM + t + 256 * i] = v[i] * r * w[t + 256 * i];
}

// ---------------------------------------------------------------------------------------------------------------------
// Seletor (SGLang CandidateSelector; dflash_ref.py Drafter.select/walk):
//   S[e, p, c] = U[e, c] + <pred_cb[pred(e, p)] * hp[e], succ_cb[cand(e, c)]>, pred(0, .) = ancora, pred(e, p) = cand(e-1, p)
// grid (k), 256 threads: o bloco e calcula S[e] [16][16]; o ultimo bloco a terminar anda o caminho (greedy: argmax do
// slot 0 e dali argmax da linha do escolhido; T > 0: sorteio de softmax(S / T) na mesma linha) e escreve ids e q.
struct SelArgs {
    const float* hp;       // [k][256]
    const int* cand;       // [k][16]
    const float* U;        // [k][16]
    const __nv_bfloat16* pred; const __nv_bfloat16* succ;  // [V][256]
    float* S;              // [k][16][16]
    int* ids;              // [k]
    float* q;              // [k][16]: distribuicao da amostragem (T > 0) no caminho
    int* cidx;             // [k]: indice do escolhido no top-16
    u32* counter;          // [1], zerado pelo ultimo bloco
    const DParams* dp;
};

__device__ __forceinline__ float rng_u(u32 seed, u32 e) {
    u32 x = seed * 0x9E3779B9u ^ (e + 1) * 0x85EBCA6Bu;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return (x >> 8) * (1.f / 16777216.f);
}

extern "C" __global__ void __launch_bounds__(256) dfl_select(SelArgs a) {
    const int e = blockIdx.x, t = threadIdx.x, k = a.dp->nb - 1;
    const bool sel = a.dp->use_sel;
    __shared__ float Pr[16][RANK + 1];
    __shared__ float Su[16][RANK + 1];
    __shared__ bool last;
    if (sel) {
        // linhas dos codebooks: 16 predecessores (x hp) e 16 sucessores
        for (int i = t; i < 16 * RANK / 8; i += 256) {
            const int p = i / (RANK / 8), c = (i % (RANK / 8)) * 8;
            const int pid = e == 0 ? a.dp->anchor : a.cand[(e - 1) * 16 + p];
            const int sid = a.cand[e * 16 + p];
            uint4 pv = *(const uint4*)(a.pred + (size_t)pid * RANK + c), sv = *(const uint4*)(a.succ + (size_t)sid * RANK + c);
            const u32* pw = &pv.x; const u32* sw = &sv.x;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                Pr[p][c + 2 * w] = bflo(pw[w]) * a.hp[e * RANK + c + 2 * w];
                Pr[p][c + 2 * w + 1] = bfhi(pw[w]) * a.hp[e * RANK + c + 2 * w + 1];
                Su[p][c + 2 * w] = bflo(sw[w]);
                Su[p][c + 2 * w + 1] = bfhi(sw[w]);
            }
        }
        __syncthreads();
        const int p = t >> 4, c = t & 15;
        float s = a.U[e * 16 + c];
        for (int r = 0; r < RANK; r++) s += Pr[p][r] * Su[c][r];
        a.S[(e * 16 + p) * 16 + c] = s;
    } else {
        a.S[(e * 16 + (t >> 4)) * 16 + (t & 15)] = a.U[e * 16 + (t & 15)];
    }
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(a.counter, 1u) == (u32)k - 1;
    __syncthreads();
    if (!last || t >= 32) return;
    __threadfence();
    // caminho: warp 0, lane c = candidato
    const float T = a.dp->temp;
    int prev = 0;
    for (int ee = 0; ee < k; ee++) {
        const float s = ((volatile float*)a.S)[(ee * 16 + prev) * 16 + (t & 15)];
        int pick;
        if (T <= 0.f) {
            // argmax, menor indice no empate (torch.argmax)
            float bv = s; int bi = t & 15;
#pragma unroll
            for (int o = 8; o; o >>= 1) {
                const float ov = __shfl_xor_sync(FULL, bv, o); const int oi = __shfl_xor_sync(FULL, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            pick = bi;
            if (t < 16) a.q[ee * 16 + t] = t == pick ? 1.f : 0.f;
        } else {
            float mx = s;
#pragma unroll
            for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, o));
            const float pe = __expf((s - mx) / T);
            float z = pe;
#pragma unroll
            for (int o = 8; o; o >>= 1) z += __shfl_xor_sync(FULL, z, o);
            const float pr = pe / z;
            if (t < 16) a.q[ee * 16 + t] = pr;
            // soma acumulada (lanes 0..15) e o primeiro indice em que passa de u
            float cum = pr;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { const float v = __shfl_up_sync(FULL, cum, o); if ((t & 15) >= o) cum += v; }
            const float u = rng_u(a.dp->seed, ee);
            const unsigned bal = __ballot_sync(FULL, t < 16 && cum > u);
            pick = bal ? __ffs(bal) - 1 : 15;
        }
        if (t == 0) { a.ids[ee] = a.cand[ee * 16 + pick]; a.cidx[ee] = pick; }
        prev = pick;
    }
    if (t == 0) *a.counter = 0;
}
