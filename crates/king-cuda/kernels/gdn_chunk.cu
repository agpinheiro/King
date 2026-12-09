// Gated DeltaNet do prefill na forma em chunks (WY/UT) com tensor cores: substitui a recorrencia token a token do
// gdn_delta_t quando o bloco tem muitos tokens.
//
// Portado do QEngine (`src/kernels/dn_chunk.cu`: dn_chunk_prep_kernel, caminho nao fundido, e dn_chunk_scan_kernel),
// adaptado aos layouts do King: entradas em `c` [T][8192] (q e k ja normados pelo gdn_prep_t, v cru) e `ba` [T][64]
// (beta | decaimento), q escalado por 1/sqrt(128) na leitura, estado S [32 h][128 col][128 i] f32 num slot so. A conta
// dos pseudo-valores mudou de lugar (forma residual, abaixo) para nao perder precisao.
//
// Copyright (c) 2026 Krzysztof Jagus
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Por cabeca de valor h, com estado S [v][k] e os tokens i de um chunk de 64 (decaimentos a_i, betas b_i,
// gamma_i = a_0 * .. * a_i dentro do chunk), a recorrencia
//     S_i = a_i S_{i-1} (I - b_i k_i k_i^T) + b_i v_i k_i^T,   o_i = S_i q_i
// vira S_i = gamma_i S0 + sum_{j<=i} (gamma_i / gamma_j) u_j k_j^T com os pseudo-valores
//     U = T R,  R = diag(b) (V - diag(gamma) K S0^T),  T = (I + L)^-1,  L_ij = b_i (gamma_i / gamma_j) k_i.k_j  (j < i)
//     O = diag(gamma) Q S0^T + (M o Q K^T) U,   M_ij = gamma_i / gamma_j (j <= i)
//     S_C = gamma_C S0 + U^T diag(gamma_C / gamma) K
// O QEngine calcula U = U~ - W S0^T com W = T diag(b gamma) K e U~ = T diag(b) V prontos do prep. R e um residuo (v menos
// a previsao do estado, pequeno quando o estado ja sabe v): com W, U~ e S0 em f16 o erro de arredondamento (~5e-4 de |v|)
// fica do tamanho de R e a perplexidade piorou ~1 %. Aqui R sai de K e S0 partidos em f16 alto + baixo (3 mma: ~1e-6) e
// de V em f32; T so multiplica o residuo ja pronto. O termo do estado na saida (gamma Q S0^T, o maior quando o contexto
// e longo) tambem: Q alto e baixo lidos de `c` em f32 no scan. R e U entram nos produtos por T e por A partidos do mesmo
// jeito; so T e A (do prep) ficam em f16. A atualizacao do estado usa a mesma particao (U e K altos e baixos).
// gdn_chunk_prep: tudo o que nao depende de S0, todos os chunks em paralelo (T, A = M o QK^T; a inversa
// triangular T em f32). gdn_chunk_scan: os chunks de uma cabeca em ordem, 64 colunas de v por bloco, a fatia do estado
// nos acumuladores f32 do mma.
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int C = 64;    // tokens por chunk
constexpr int DK = 128;  // dimensao de k e de v por cabeca
constexpr int VS = 64;   // colunas de v por bloco do scan
constexpr int NH = 32, NK = 16, NCH = 8192;
constexpr int kThreads = 128;      // scan
constexpr int kPrepThreads = 256;  // prep: 8 warps

// rascunho por (cabeca, chunk): halves T [C][C] | A [C][C]; floats b [C] | gamma [C] | gamma_C / gamma [C] | gamma_C
constexpr int kPer = 2 * C * C;
constexpr int kF = 3 * C + 4;

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;"); }

// tiles f16 na smem, linhas de R halves (R = 64 ou 128) em pedacos de 16 bytes cujo indice e trocado por XOR com
// (row & 7): as leituras de linha do ldmatrix nao tem conflito de banco
template <int R>
__device__ __forceinline__ __half* at(__half* base, int row, int col) {
    constexpr int SW = R / 8 >= 8 ? 7 : R / 8 - 1;
    return base + row * R + ((((col >> 3) ^ (row & SW)) << 3) | (col & 7));
}
// fragmento A (16 x 16, origem X[row][col] por linhas) nas linhas r0, colunas c0
template <int R>
__device__ __forceinline__ void frag_a(uint32_t a[4], __half* X, int r0, int c0, int lane) {
    ldsm_x4(a, at<R>(X, r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
}
// fragmento A de X^T (X guardado [col][row])
template <int R>
__device__ __forceinline__ void frag_a_t(uint32_t a[4], __half* X, int r0, int c0, int lane) {
    const int mi = lane >> 3, j = lane & 7;
    const int k = c0 + ((mi >> 1) << 3) + j, r = r0 + ((mi & 1) << 3);
    ldsm_x4_t(a, at<R>(X, k, r));
}
// fragmentos B de dois tiles n8 (n0, n0 + 8), k16 em k0, de Y guardado [n][k] (B = Y^T)
template <int R>
__device__ __forceinline__ void frag_b_nk(uint32_t b[4], __half* Y, int n0, int k0, int lane) {
    const int mi = lane >> 3, j = lane & 7;
    ldsm_x4(b, at<R>(Y, n0 + ((mi >> 1) << 3) + j, k0 + ((mi & 1) << 3)));
}
// fragmentos B de dois tiles n8 de Y guardado [k][n]
template <int R>
__device__ __forceinline__ void frag_b_kn(uint32_t b[4], __half* Y, int n0, int k0, int lane) {
    const int mi = lane >> 3, j = lane & 7;
    ldsm_x4_t(b, at<R>(Y, k0 + ((mi & 1) << 3) + j, n0 + ((mi >> 1) << 3)));
}

constexpr int LS = C + 1;  // passo das linhas das matrizes f32
constexpr int kPrepSmem = 2 * C * DK * 2 + C * LS * 4 + 3 * C * 4;
constexpr int kScanSmem = (4 * C * DK + 2 * VS * DK) * 2 + kF * 4;
// os mesmos numeros em gdn.rs (CHUNK_PREP_SMEM, CHUNK_SCAN_SMEM)
static_assert(kPrepSmem == 50176 && kScanSmem == 99088, "smem do gdn_chunk");

// x = alto + baixo, os dois em f16 (alto = x arredondado; baixo = o resto, ~2^-11 de x)
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(a - f.x, b - f.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

}  // namespace

// grid (32 cabecas, chunks), 256 threads, smem kPrepSmem. c [T][8192] (q e k normados, v), ba [T][64] (beta | decaimento).
// scr [h][chunk][kPer] halves, fsc [h][chunk][kF] floats.
extern "C" __global__ void __launch_bounds__(kPrepThreads) gdn_chunk_prep(const float* __restrict__ c, const float* __restrict__ ba, int m,
                                                                          __half* __restrict__ scr, float* __restrict__ fsc) {
    extern __shared__ __align__(128) unsigned char smraw[];
    __half* Kf = reinterpret_cast<__half*>(smraw);  // k                    [C][DK]
    __half* Qf = Kf + C * DK;                         // q                    [C][DK]
    float* Lm = reinterpret_cast<float*>(Qf + C * DK); // L                   [C][LS]
    float* g = Lm + C * LS;                           // log do decaimento acumulado
    float* be = g + C;
    float* gam = be + C;
    const int h = blockIdx.x, ck = blockIdx.y, nch = gridDim.y, t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, gq = lane >> 2, tq = lane & 3;
    const int kh = h % NK;
    const int t0 = ck * C, n = min(C, m - t0);
    __half* Tg = scr + ((size_t)h * nch + ck) * kPer;
    __half* Ag = Tg + C * C;
    float* fg = fsc + ((size_t)h * nch + ck) * kF;

    if (t < C) {  // tokens de enchimento: decaimento 1, beta 0 (nao mexem no estado)
        const bool ok = t < n;
        const float dec = ok ? ba[(size_t)(t0 + t) * 64 + NH + h] : 1.f, bet = ok ? ba[(size_t)(t0 + t) * 64 + h] : 0.f;
        // decaimento que zera (underflow): log(0) = -inf daria gamma_i / gamma_j = NaN
        g[t] = ok ? __logf(fmaxf(dec, 1e-30f)) : 0.f;
        be[t] = bet;
    }
    __syncthreads();
    if (t < 32) {  // soma prefixada inclusiva dos 64 logs (dois por lane)
        const float a = g[2 * t], b = a + g[2 * t + 1];
        float x = b;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffffu, x, o);
            if (t >= o) x += y;
        }
        g[2 * t] = x - b + a;
        g[2 * t + 1] = x;
    }
    __syncthreads();
    if (t < C) gam[t] = __expf(g[t]);
    __syncthreads();
    const float gl = g[C - 1];
    if (t < C) { fg[t] = be[t]; fg[C + t] = gam[t]; fg[2 * C + t] = __expf(gl - g[t]); }
    if (t == 0) fg[3 * C] = __expf(gl);
    // entradas -> smem (f16)
    for (int e = t; e < C * DK / 4; e += kPrepThreads) {
        const int i = e / (DK / 4), k = (e % (DK / 4)) * 4;
        float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f), k4 = q4;
        if (i < n) {
            const float* r = c + (size_t)(t0 + i) * NCH;
            q4 = *reinterpret_cast<const float4*>(r + kh * DK + k);
            k4 = *reinterpret_cast<const float4*>(r + NK * DK + kh * DK + k);
            const float s = 0.08838834764831845f;  // 1/sqrt(128), que o decode aplica na saida
            q4.x *= s; q4.y *= s; q4.z *= s; q4.w *= s;
        }
        *reinterpret_cast<uint2*>(at<DK>(Kf, i, k)) = make_uint2(h2(k4.x, k4.y), h2(k4.z, k4.w));
        *reinterpret_cast<uint2*>(at<DK>(Qf, i, k)) = make_uint2(h2(q4.x, q4.y), h2(q4.z, q4.w));
    }
    __syncthreads();
    // K K^T (warps 0-3: L, f32 na smem) e Q K^T (warps 4-7: A, f16 no rascunho), 16 linhas cada
    {
        const int r0 = (warp & 3) * 16;
        const bool isq = warp >= 4;
        float kk[8][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t a[4];
            frag_a<DK>(a, isq ? Qf : Kf, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < 4; np++) {
                uint32_t b[4];
                frag_b_nk<DK>(b, Kf, np * 16, k0, lane);
                mma(kk[np * 2], a, b[0], b[1]);
                mma(kk[np * 2 + 1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int i = r0 + gq + hf * 8, j = nt * 8 + 2 * tq;
                const float d0 = j <= i ? __expf(g[i] - g[j]) : 0.f;
                const float d1 = j + 1 <= i ? __expf(g[i] - g[j + 1]) : 0.f;
                const float x0 = kk[nt][hf * 2], x1 = kk[nt][hf * 2 + 1];
                if (isq) {
                    *reinterpret_cast<uint32_t*>(Ag + i * C + j) = h2(d0 * x0, d1 * x1);
                } else {
                    Lm[i * LS + j] = j < i ? be[i] * d0 * x0 : 0.f;
                    Lm[i * LS + j + 1] = j + 1 < i ? be[i] * d1 * x1 : 0.f;
                }
            }
    }
    __syncthreads();
    // T = (I + L)^-1 (triangular inferior unitaria) em blocos de 16 x 16: Tm usa o espaco de Qf, Kf guarda os
    // produtos por warp. Blocos da diagonal por substituicao direta num warp; os de fora por distancia d:
    // T_IJ = -T_II sum_{K=J}^{I-1} L_IK T_KJ.
    float* Tm = reinterpret_cast<float*>(Qf);  // [C][C]
    float* Xs = reinterpret_cast<float*>(Kf);  // [warp][16][16]
    if (warp < 4) {
        const int b0 = warp * 16, jj = lane & 15;  // a lane jj (< 16) tem a coluna b0 + jj do bloco da diagonal
        float tc[16];
#pragma unroll
        for (int ii = 0; ii < 16; ii++) {
            float acc = 0.f;
#pragma unroll
            for (int l = 0; l < ii; l++) acc += Lm[(b0 + ii) * LS + b0 + l] * tc[l];
            tc[ii] = jj == ii ? 1.f : (jj < ii ? -acc : 0.f);
        }
        for (int e = lane; e < 16 * C; e += 32) {
            const int i = b0 + e / C, j = e % C;
            Tm[i * C + j] = 0.f;
        }
        __syncwarp();
        if (lane < 16)
#pragma unroll
            for (int ii = 0; ii < 16; ii++) Tm[(b0 + ii) * C + b0 + jj] = tc[ii];
    }
    __syncthreads();
    for (int d = 1; d < 4; d++) {
        if (warp < 4 - d) {
            const int J = warp, I = warp + d;
            const int r = lane & 15, c0 = (lane >> 4) * 8;
            float x[8] = {};
            for (int K = J; K < I; K++)
#pragma unroll
                for (int kk = 0; kk < 16; kk++) {
                    const float l = Lm[(16 * I + r) * LS + 16 * K + kk];
                    const float4 a0 = *reinterpret_cast<const float4*>(Tm + (16 * K + kk) * C + 16 * J + c0);
                    const float4 a1 = *reinterpret_cast<const float4*>(Tm + (16 * K + kk) * C + 16 * J + c0 + 4);
                    x[0] += l * a0.x; x[1] += l * a0.y; x[2] += l * a0.z; x[3] += l * a0.w;
                    x[4] += l * a1.x; x[5] += l * a1.y; x[6] += l * a1.z; x[7] += l * a1.w;
                }
            float* X = Xs + warp * 256;
            *reinterpret_cast<float4*>(X + r * 16 + c0) = make_float4(x[0], x[1], x[2], x[3]);
            *reinterpret_cast<float4*>(X + r * 16 + c0 + 4) = make_float4(x[4], x[5], x[6], x[7]);
            __syncwarp();
            float y[8] = {};
#pragma unroll
            for (int q2 = 0; q2 < 16; q2++) {  // T_II e triangular inferior (zeros acima)
                const float tv = Tm[(16 * I + r) * C + 16 * I + q2];
                const float4 x0 = *reinterpret_cast<const float4*>(X + q2 * 16 + c0);
                const float4 x1 = *reinterpret_cast<const float4*>(X + q2 * 16 + c0 + 4);
                y[0] += tv * x0.x; y[1] += tv * x0.y; y[2] += tv * x0.z; y[3] += tv * x0.w;
                y[4] += tv * x1.x; y[5] += tv * x1.y; y[6] += tv * x1.z; y[7] += tv * x1.w;
            }
            *reinterpret_cast<float4*>(Tm + (16 * I + r) * C + 16 * J + c0) = make_float4(-y[0], -y[1], -y[2], -y[3]);
            *reinterpret_cast<float4*>(Tm + (16 * I + r) * C + 16 * J + c0 + 4) = make_float4(-y[4], -y[5], -y[6], -y[7]);
        }
        __syncthreads();
    }
    for (int e = t; e < C * C; e += kPrepThreads) Tg[e] = __float2half_rn(Tm[e]);
}

// grid (32 cabecas, 128 / VS), 128 threads, smem kScanSmem. Os chunks em ordem; S [h][v][k] f32 lido no comeco e gravado
// no fim; k e v lidos em f32 de `c`; o [T][4096] (antes da norm).
// ld2_s / st2_s: 2 elementos de S em f32 (float2) ou f16 (half2, QR_GDN16=1; a conta segue em f32).
__device__ __forceinline__ float2 ld2_s(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2_s(const __half* p) { return __half22float2(*reinterpret_cast<const __half2*>(p)); }
__device__ __forceinline__ void st2_s(float* p, float2 v) { *reinterpret_cast<float2*>(p) = v; }
__device__ __forceinline__ void st2_s(__half* p, float2 v) { *reinterpret_cast<__half2*>(p) = __float22half2_rn(v); }

template <class T>
__device__ __forceinline__ void gdn_chunk_scan_b(const float* __restrict__ c, const __half* __restrict__ scr,
                                                 const float* __restrict__ fsc, int nch, int m,
                                                 T* __restrict__ S, float* __restrict__ o) {
    extern __shared__ __align__(128) unsigned char smraw[];
    __half* Kh = reinterpret_cast<__half*>(smraw);  // k alto  [C][DK]
    __half* Kl = Kh + C * DK;                        // k baixo [C][DK]
    __half* Qh = Kl + C * DK;                        // gamma Q alto  [C][DK]
    __half* Ql = Qh + C * DK;                        // gamma Q baixo [C][DK]
    __half* X = Ql + C * DK;                         // 2 VS DK halves, reusado por fase:
    __half* Ssh = X;                                 //   S0 alto  [VS][DK] (W S0^T e Q S0^T)
    __half* Ssl = X + VS * DK;                       //   S0 baixo [VS][DK]
    __half* Ts = X;                                  //   depois: T [C][C], A [C][C], R / U alto [C][VS], R / U baixo [C][VS]
    __half* As = Ts + C * C;
    __half* Us = As + C * C;
    __half* Ul = Us + C * VS;
    float* fb = reinterpret_cast<float*>(X + 2 * VS * DK);  // [kF]
    const int h = blockIdx.x, v0 = blockIdx.y * VS, t = threadIdx.x, kh = h % NK;
    const int warp = t >> 5, lane = t & 31, gq = lane >> 2, tq = lane & 3;
    const int r0 = warp * 16;  // linhas v deste warp (estado) / linhas de token (KS, U, O)
    T* sp = S + ((size_t)h * DK + v0) * DK;
    // fatia S[v0 + r0 .. +16][0 .. 128) como acumuladores m16n8
    float st[DK / 8][4];
#pragma unroll
    for (int nt = 0; nt < DK / 8; nt++)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            const float2 v = ld2_s(sp + (size_t)(r0 + gq + ((e >> 1) << 3)) * DK + nt * 8 + 2 * tq);
            st[nt][e] = v.x; st[nt][e + 1] = v.y;
        }
    for (int ck = 0; ck < nch; ck++) {
        const __half* src = scr + ((size_t)h * nch + ck) * kPer;
        const float* fs = fsc + ((size_t)h * nch + ck) * kF;
        const int t0 = ck * C;
        for (int e = t; e < kF; e += kThreads) fb[e] = fs[e];
        // k e gamma q (f32, q escalado por 1/sqrt(128) como no prep) -> alto e baixo
        for (int e = t; e < C * DK / 4; e += kThreads) {
            const int i = e / (DK / 4), k = (e % (DK / 4)) * 4;
            float4 k4 = make_float4(0.f, 0.f, 0.f, 0.f), q4 = k4;
            if (t0 + i < m) {
                const float* r = c + (size_t)(t0 + i) * NCH;
                k4 = *reinterpret_cast<const float4*>(r + NK * DK + kh * DK + k);
                q4 = *reinterpret_cast<const float4*>(r + kh * DK + k);
                const float s = 0.08838834764831845f * fs[C + i];
                q4.x *= s; q4.y *= s; q4.z *= s; q4.w *= s;
            }
            uint32_t a0, a1, b0, b1;
            split2(k4.x, k4.y, a0, b0);
            split2(k4.z, k4.w, a1, b1);
            *reinterpret_cast<uint2*>(at<DK>(Kh, i, k)) = make_uint2(a0, a1);
            *reinterpret_cast<uint2*>(at<DK>(Kl, i, k)) = make_uint2(b0, b1);
            split2(q4.x, q4.y, a0, b0);
            split2(q4.z, q4.w, a1, b1);
            *reinterpret_cast<uint2*>(at<DK>(Qh, i, k)) = make_uint2(a0, a1);
            *reinterpret_cast<uint2*>(at<DK>(Ql, i, k)) = make_uint2(b0, b1);
        }
        // estado -> smem, alto e baixo (operando B de K S0^T e Q S0^T)
#pragma unroll
        for (int nt = 0; nt < DK / 8; nt++) {
            const int col = nt * 8 + 2 * tq;
            uint32_t hi, lo;
            split2(st[nt][0], st[nt][1], hi, lo);
            *reinterpret_cast<uint32_t*>(at<DK>(Ssh, r0 + gq, col)) = hi;
            *reinterpret_cast<uint32_t*>(at<DK>(Ssl, r0 + gq, col)) = lo;
            split2(st[nt][2], st[nt][3], hi, lo);
            *reinterpret_cast<uint32_t*>(at<DK>(Ssh, r0 + gq + 8, col)) = hi;
            *reinterpret_cast<uint32_t*>(at<DK>(Ssl, r0 + gq + 8, col)) = lo;
        }
        __syncthreads();
        // KS = K S0^T e O = gamma Q S0^T (alto x alto + alto x baixo + baixo x alto), 16 linhas de token por warp
        float kp[VS / 8][4] = {}, ov[VS / 8][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t ah[4], al[4], aq[4], aql[4];
            frag_a<DK>(ah, Kh, r0, k0, lane);
            frag_a<DK>(al, Kl, r0, k0, lane);
            frag_a<DK>(aq, Qh, r0, k0, lane);
            frag_a<DK>(aql, Ql, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < VS / 16; np++) {
                uint32_t bh[4], bl[4];
                frag_b_nk<DK>(bh, Ssh, np * 16, k0, lane);
                frag_b_nk<DK>(bl, Ssl, np * 16, k0, lane);
#pragma unroll
                for (int x = 0; x < 2; x++) {
                    mma(kp[np * 2 + x], ah, bh[2 * x], bh[2 * x + 1]);
                    mma(kp[np * 2 + x], ah, bl[2 * x], bl[2 * x + 1]);
                    mma(kp[np * 2 + x], al, bh[2 * x], bh[2 * x + 1]);
                    mma(ov[np * 2 + x], aq, bh[2 * x], bh[2 * x + 1]);
                    mma(ov[np * 2 + x], aq, bl[2 * x], bl[2 * x + 1]);
                    mma(ov[np * 2 + x], aql, bh[2 * x], bh[2 * x + 1]);
                }
            }
        }
        __syncthreads();  // S0 na smem nao serve mais: T e A no lugar
        for (int e = t; e < C * C / 8; e += kThreads) {
            const int i = e / (C / 8), k = (e % (C / 8)) * 8;
            cp_async16(at<C>(Ts, i, k), src + i * C + k);
            cp_async16(at<C>(As, i, k), src + C * C + i * C + k);
        }
        cp_commit();
        // R = b (v - gamma KS), v em f32; alto e baixo
#pragma unroll
        for (int nt = 0; nt < VS / 8; nt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int i = r0 + gq + hf * 8, col = nt * 8 + 2 * tq;
                float2 v = make_float2(0.f, 0.f);
                if (t0 + i < m) v = *reinterpret_cast<const float2*>(c + (size_t)(t0 + i) * NCH + 2 * NK * DK + h * DK + v0 + col);
                const float b = fb[i], ga = fb[C + i];
                uint32_t hi, lo;
                split2(b * (v.x - ga * kp[nt][hf * 2]), b * (v.y - ga * kp[nt][hf * 2 + 1]), hi, lo);
                *reinterpret_cast<uint32_t*>(at<VS>(Us, i, col)) = hi;
                *reinterpret_cast<uint32_t*>(at<VS>(Ul, i, col)) = lo;
            }
        cp_wait0();
        __syncthreads();
        // U = T R (T triangular inferior: so os blocos k16 <= as linhas deste warp)
        float u[VS / 8][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < C; k0 += 16) {
            if (k0 > r0) break;
            uint32_t a[4];
            frag_a<C>(a, Ts, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < VS / 16; np++) {
                uint32_t b[4], bl[4];
                frag_b_kn<VS>(b, Us, np * 16, k0, lane);
                frag_b_kn<VS>(bl, Ul, np * 16, k0, lane);
                mma(u[np * 2], a, b[0], b[1]);
                mma(u[np * 2 + 1], a, b[2], b[3]);
                mma(u[np * 2], a, bl[0], bl[1]);
                mma(u[np * 2 + 1], a, bl[2], bl[3]);
            }
        }
        __syncthreads();  // R lido por todos: U alto e baixo no lugar
#pragma unroll
        for (int nt = 0; nt < VS / 8; nt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int col = nt * 8 + 2 * tq;
                uint32_t hi, lo;
                split2(u[nt][hf * 2], u[nt][hf * 2 + 1], hi, lo);
                *reinterpret_cast<uint32_t*>(at<VS>(Us, r0 + gq + hf * 8, col)) = hi;
                *reinterpret_cast<uint32_t*>(at<VS>(Ul, r0 + gq + hf * 8, col)) = lo;
            }
        __syncthreads();
        // O += A U (A triangular inferior; U alto e baixo)
#pragma unroll
        for (int k0 = 0; k0 < C; k0 += 16) {
            if (k0 > r0) break;
            uint32_t a[4];
            frag_a<C>(a, As, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < VS / 16; np++) {
                uint32_t b[4], bl[4];
                frag_b_kn<VS>(b, Us, np * 16, k0, lane);
                frag_b_kn<VS>(bl, Ul, np * 16, k0, lane);
                mma(ov[np * 2], a, b[0], b[1]);
                mma(ov[np * 2 + 1], a, b[2], b[3]);
                mma(ov[np * 2], a, bl[0], bl[1]);
                mma(ov[np * 2 + 1], a, bl[2], bl[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < VS / 8; nt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int i = r0 + gq + hf * 8;
                if (t0 + i < m)
                    *reinterpret_cast<float2*>(o + (size_t)(t0 + i) * (NH * DK) + h * DK + v0 + nt * 8 + 2 * tq) =
                        make_float2(ov[nt][hf * 2], ov[nt][hf * 2 + 1]);
            }
        __syncthreads();  // U lido por todos: (gamma_C / gamma) U alto e baixo no lugar
#pragma unroll
        for (int nt = 0; nt < VS / 8; nt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int i = r0 + gq + hf * 8, col = nt * 8 + 2 * tq;
                const float kc = fb[2 * C + i];
                uint32_t hi, lo;
                split2(kc * u[nt][hf * 2], kc * u[nt][hf * 2 + 1], hi, lo);
                *reinterpret_cast<uint32_t*>(at<VS>(Us, i, col)) = hi;
                *reinterpret_cast<uint32_t*>(at<VS>(Ul, i, col)) = lo;
            }
        __syncthreads();
        // S = gamma_C S + U'^T K (as 16 linhas v deste warp, os 128 k; alto x alto + alto x baixo + baixo x alto)
        const float gc = fb[3 * C];
#pragma unroll
        for (int nt = 0; nt < DK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) st[nt][e] *= gc;
#pragma unroll
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t ah[4], al[4];
            frag_a_t<VS>(ah, Us, r0, k0, lane);  // (U^T)[v][tok] de Us[tok][v]
            frag_a_t<VS>(al, Ul, r0, k0, lane);
#pragma unroll
            for (int np = 0; np < DK / 16; np++) {
                uint32_t bh[4], bl[4];
                frag_b_kn<DK>(bh, Kh, np * 16, k0, lane);
                frag_b_kn<DK>(bl, Kl, np * 16, k0, lane);
#pragma unroll
                for (int x = 0; x < 2; x++) {
                    mma(st[np * 2 + x], ah, bh[2 * x], bh[2 * x + 1]);
                    mma(st[np * 2 + x], ah, bl[2 * x], bl[2 * x + 1]);
                    mma(st[np * 2 + x], al, bh[2 * x], bh[2 * x + 1]);
                }
            }
        }
        __syncthreads();  // a smem e reescrita pelo proximo chunk
    }
#pragma unroll
    for (int nt = 0; nt < DK / 8; nt++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++)
            st2_s(sp + (size_t)(r0 + gq + hf * 8) * DK + nt * 8 + 2 * tq, make_float2(st[nt][hf * 2], st[nt][hf * 2 + 1]));
}
extern "C" __global__ void __launch_bounds__(kThreads, 1) gdn_chunk_scan(const float* __restrict__ c, const __half* __restrict__ scr,
                                                                         const float* __restrict__ fsc, int nch, int m,
                                                                         float* __restrict__ S, float* __restrict__ o) { gdn_chunk_scan_b(c, scr, fsc, nch, m, S, o); }
extern "C" __global__ void __launch_bounds__(kThreads, 1) gdn_chunk_scan_h(const float* __restrict__ c, const __half* __restrict__ scr,
                                                                           const float* __restrict__ fsc, int nch, int m,
                                                                           __half* __restrict__ S, float* __restrict__ o) { gdn_chunk_scan_b(c, scr, fsc, nch, m, S, o); }
