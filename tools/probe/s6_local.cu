// S6: motor "intermediario local". Cada SM e dono de uma fatia do modelo de ponta a ponta (pareamento produtor/consumidor
//  estilo Megatron): GEMV por LINHAS que produz o intermediario, a conta pequena, e o GEMV por COLUNAS que o consome ficam
//  no mesmo SM; o intermediario vive em registradores/smem. Entre SMs so passam (a) reducoes por red.global.add em
//  acumuladores no L2 e (b) vetores pequenos difundidos (a/f de 2048, lo de 256, logits do router, q/k por grupo).
//  Os 512 threads do bloco andam em passo (__syncthreads entre etapas); nao ha anel, carregador, mestre nem imagem do x.
//
//  Donos (64 SMs "trabalhadores", eb = sm; calibracao s6_cal: 16 SMs ja saturam a DRAM, equilibrio por SM nao e obrigatorio):
//   - HC: bloco de 32 elementos do residuo x 4 streams. hc_down por colunas (x = fatia local de R), hc_up por linhas.
//     Os pesos do HC (62 KB por SM) sao pre-carregados em smem por cp.async durante o estagio grande anterior (STAGE=1).
//   - GDN: grupo de 4 SMs por cabeca k (g = eb/4); cada SM tem 64 colunas de uma cabeca v: linhas q/k (1/4), linhas v e z
//     das suas colunas, estado S das suas colunas, e as 64 colunas do ssm_out. q/k do grupo passam pelo L2 (troca de grupo,
//     escondida atras das linhas v/z); a norma RMS da cabeca chega no fim (parcial em smem, escala antes do RED).
//   - atencao: grupo de 4 SMs por cabeca q; linhas q (1/4) + k/v novas, linhas do gate das suas 64 dims, scores de 1/4 das
//     posicoes (troca de grupo, bloqueante), V das suas dims, 64 colunas do attn_output.
//   - MoE: SM e dono de 64 colunas ffn de um expert escolhido: linhas gate/up (IQ4_XS) + 64 colunas do down (Q4_K
//     reempacotado em pecas de 64 colunas: 32 B de nibbles + 8 B de cabecalho por linha, +11% nos bytes do down).
//     16 SMs fora dos 64 tem o shared expert (32 colunas cada). Router: 3-4 linhas por SM (82), top-k replicado.
//   - cabeca: linhas do output em 82 SMs, argmax local (os logits nao saem do SM).
//  Trocas bloqueantes por camada: 6 (E1 li, E2 a, E4 y, E1' li, E2' f, E6 z) + scores na atencao; escondidas: q/k, rms da
//  cabeca, top-k (atras do staging do HC seguinte).
//  Reducoes em ponto fixo 16.16 (u32): soma associativa => resultado identico em qualquer ordem de chegada. A conferencia
//  e isso: saida identica entre execucoes e com atrasos aleatorios antes de cada arrive (M_PERT); um wait furado diverge.
//  Fidelidade (FID, mascara; rodada 3): 1 ganhos reais das norms (HC, ssm_norm, q/k, dt/ssm_a), 2 conv1d do GDN (kernel 4,
//  estado por SM), 4 atencao real (q/k rms_norm * ganho, IMROPE nos 64 dims, KV f16 de NPOS posicoes, scores densos,
//  softmax do bloco, V), 8 PLE na camada 1 (160 linhas BF16 por SM dono, gate, conv dilatada, historico). X8: x em int8
//  (dp4a) nas linhas e colunas Q8_0; X8=2 mede o erro contra o f32 camada a camada. NWP: warps por SM; LAH: HC fora da smem.
//  shortcut: pesos sinteticos (escalas ajustadas para saidas de ordem 1); indexer/QSA fora (o caminho rapido real nao o
//  roda abaixo de ~2k tokens); hc_up da cabeca em Q6_K (no GGUF e Q8_0); embedding do token e ida ao host da PLE fora.
//  Atualizar quando for para o modelo.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include "gemv_fast.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64;

#define NSM 82
#define NWK 64
#define NLAY 40
#ifndef STAGE
#define STAGE 1   // 0: HC direto da DRAM; 1: as duas misturas pre-carregadas em smem; 2: so a mistura 0 (durante a espera do top-k)
#endif
#ifndef HCUP16
#define HCUP16 1  // hc_up em 512 threads (1/4 de bloco Q6_K por thread, lido de smem) em vez de 4 warps
#endif
#ifndef LAS
#define LAS 1     // lookahead por cp.async (ordem LATE, depois do arrive de E1) para a regiao de smem que o hc_down liberou:
#endif            //  1: 1a parte da etapa seguinte (q/k do GDN, q da atencao, router); 2: SMs do shared adiantam linhas gate/up
#ifndef LAU
#define LAU 1     // 1: depois do arrive de E2 a regiao do hc_up esta livre: adianta ali o hc_up da proxima mistura (o staging so traz o hc_down)
                  // 2: na mistura 0 essa regiao recebe mais tiles da etapa seguinte, e o hc_up da mistura 1 vem depois do arrive de E4
#endif
#ifndef TKC
#define TKC 0     // o warp 0 espera o router e faz o top-k enquanto os outros 15 emitem o staging do HC seguinte
#endif
#ifndef SDL
#define SDL 1     // o hc_down da proxima camada e pre-carregado depois do arrive de E6 (na espera do z), nao entre o router e o top-k
#endif
#ifndef TKP
#define TKP 3     // 1: softmax do top-k em 8 lanes; 3: alem disso top-k com as reducoes de warp (topk8r)
#endif
#ifndef SHW
#define SHW 0     // shared expert nos 64 SMs donos (8 dims ffn cada: 16 linhas + peca de 8 colunas do down), com as linhas nos warps 1..15
#endif            //  enquanto o warp 0 espera o router e faz o top-k; z do shared vai num acumulador proprio e o sg entra no combine
#ifndef KSH
#define KSH 0     // os 16 SMs do shared (ociosos no misturador) fazem: 1 as linhas k do GDN (1 cabeca k cada); 2 as linhas k/v novas da atencao
#endif
#ifndef LA
#define LA 0      // mascara: adianta em registradores a 1a rodada da etapa que segue a janela do HC (1 q/k do GDN, 2 q da atencao, 4 router)
#endif
#ifndef FID
#define FID 0     // fidelidade ao forward real (mascara): 1 ganhos das norms (HC, ssm_norm, dt/ssm_a); 2 conv1d do GDN (estado [3] + pesos [4], F32);
#endif            //  4 atencao real (norm + ganho de q/k, RoPE nos 64 dims, KV f16 com NPOS posicoes, densa); 8 PLE na camada 1 (BF16)
#ifndef NPOS
#define NPOS ((FID & 4) ? 1024 : 64)
#endif
#ifndef X8
#define X8 0      // x em int8 (dp4a) nas linhas e colunas Q8_0 (q, k/v, gate, beta/alpha, shared; ssm_out, attn_out, down do shared): 1 sempre; 2 so na camada C.x8l (erro)
#endif
#ifndef X8M
#define X8M 3    // 1 linhas, 2 colunas
#endif
#ifndef NWP
#define NWP 16    // warps por SM
#endif
#ifndef DNR
#define DNR 0     // 1: down dos experts lido no lugar, do layout por linhas do gemv_fast (tile Q4_K de 16 linhas x 2 unidades), sem copia por colunas
#endif
#ifndef DNLD
#define DNLD __ldcg   // carga do down no lugar: as linhas sao lidas por 2 a 8 SMs, entao nao e streaming
#endif
#ifndef LAH
#define LAH 0     // com STAGE=0 (HC direto da DRAM) a smem inteira do HC vira lookahead da etapa seguinte (11 tiles Q5_K / 28 Q8_0)
#endif
enum { F1 = FID & 1, F2 = (FID >> 1) & 1, F4 = (FID >> 2) & 1, F8 = (FID >> 3) & 1, NT = NWP * 32, NLG = LAH ? 11 : 6, NLA = LAH ? 28 : 16 };
enum { T13 = 5632, T8 = 2176, T23 = 4352, T14 = 6720, TC8 = 1088, TC4 = 1280 };  // bytes por tile (32 lanes)
enum { HCD = 33 * TC8, HCB = HCD + 4 * T14 };                                      // HC por SM e por mistura: 62784 B
enum { GQK = 16 * T13, GVZ = 32 * T13, GBA = 2 * T8, COLS8 = 128 * TC8, MIXG = GQK + GVZ + GBA + COLS8 };
enum { AQ = 64 * T8, AKV = 16 * T8, AG = 64 * T8, MIXA = AQ + AKV + AG + COLS8 };
enum { STG = 64 * 512, KVB = F4 ? 2 * NPOS * 1024 : 2 * 64 * 2048, RTB = 257 * 8192, SHB = 64 * T8 + 64 * TC8, CHB = 32 * T23 + 64 * TC4, EXPB = 8 * CHB, NHT = 62080 };
enum { HCALL = 2 * NWK * HCB };
// regiao de acumuladores/contadores por camada (words)
enum { OP = 0, OA = 2112, OY = 6208, OZ = 8256, OGQ = 10304, OG2 = 14528, OG3 = 14560, OLG = 15584, OC = 15872, OCG = 16000, OCH = 16128, OCS = 16384, OZS = 16640, OPL = 18688, LW = 18752 };
enum { TC1 = 320, SHB2 = 16 * T8 + 64 * TC1, SHALL = SHW ? NWK * SHB2 : 16 * SHB };  // peca de 8 colunas Q8_0: 8 B por linha + f16 d
// extras por conjunto (depois do shared): ganhos do HC [mix][sm][128 f32] | conv do GDN [sm][128 canais][w4 | s3+pad] | pequenos (ssm_norm 128, dt/a 64; ou q_norm, k_norm)
enum { XGN = 2 * NWK * 512, XCV = NWK * 4096, XSM = 2048, XB = XGN + XCV + XSM, PLR = 160 * 4096, PLS = 8704 };
enum { E1 = 0, E2 = 1, E4 = 4, E5 = 5, E6 = 6, EKV = 7 };  // contadores de grade: OC + 16 * (E + 2 * mix)
enum { NST = 24 };
enum { M_NOSYNC = 1, M_NOSEL = 2, M_PERT = 4, M_TL = 8, M_NOCOMP = 16 };
#define SMEM (HCB + 8192 + 8704 + 2720 + 1040 + 4608 + (NLAY + 1) * NST * 4 + (X8 ? 3200 : 0))
static_assert(SMEM <= 101376, "smem");
static_assert(!(LA && KSH) && !(LAU == 2 && KSH), "LA e LAU=2 so sem KSH");
static_assert(!((FID || X8 || NWP != 16 || LAH) && (KSH || SHW || LA || TKC || LAU == 2 || (LAS & 2))), "FID/X8/NWP/LAH so com as variantes padrao");
static_assert(!F4 || ((NPOS / 4) % (4 * NWP) == 0 && NPOS % NT == 0), "NPOS");
static_assert(!X8 || (LAS == 1 && (STAGE == 1 || LAH)), "X8 so no caminho com lookahead");
static_assert(!LAH || STAGE == 0, "LAH = HC fora da smem");
enum { KG = KSH & 1, KA = (KSH >> 1) & 1 };
#define TIMEOUT_CYC 600000000ll

struct Cfg { const u8* set[4]; const u8* head; const u8* pool; const u8* pool2; u32* acc; u32* ctr0; int* err; u32* tl; u32* out; int mode; float* scr; const u8* ple; int x8l; };

__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void red_u32(u32* p, u32 v) { asm volatile("red.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ float san(float v) { return fabsf(v) <= 1e4f ? v : 0.25f; }
__device__ __forceinline__ u32 fx(float v) { return (u32)(int)(fminf(fmaxf(v, -3e4f), 3e4f) * 65536.f); }   // NaN -> -3e4
__device__ __forceinline__ float unfx(u32 v) { return (float)(int)v * (1.f / 65536.f); }
__device__ __forceinline__ float sig(float v) { return 1.f / (1.f + __expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sig(v); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float dot44(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// registradores de uma rodada de tiles de um warp (para adiantar a 1a rodada da etapa seguinte durante a janela do HC)
template <int TY> struct Reg { enum { NW = F<TY>::NCH * 4, TPB = TY == 0 ? 16 : TY == 8 ? 2 : 1 }; u32 c[TPB][NW], ta[TPB], tb[TPB]; };
template <int TY, bool G> __device__ __forceinline__ void rload(Reg<TY>& r, const u8* w, int nt, int U, int wid, int lane, int k) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL), TPB = Reg<TY>::TPB;
    const int lgU = 31 - __clz(U), lgt = U >= 32 ? lgU - 5 : 0, tpj = 1 << lgt;
    const int ng = nt >> lgt, nk = wid < ng ? ((ng - wid + NWP - 1) / NWP) << lgt : 0;
#pragma unroll
    for (int b = 0; b < TPB; b++) {
        r.ta[b] = 0; r.tb[b] = 0;
#pragma unroll
        for (int i = 0; i < NW; i++) r.c[b][i] = 0;
        const int kk = k + b;
        if (kk < nk) {
            const u8* tp = w + (size_t)(((wid + NWP * (kk >> lgt)) << lgt) + (kk & (tpj - 1))) * TB;
#pragma unroll
            for (int i = 0; i < NCH; i++) { const uint4* p = (const uint4*)(tp + i * 512) + lane; const uint4 v = G ? __ldcs(p) : *p; r.c[b][4 * i] = v.x; r.c[b][4 * i + 1] = v.y; r.c[b][4 * i + 2] = v.z; r.c[b][4 * i + 3] = v.w; }
            const u8* tq = tp + NCH * 512;
            if (TL == 2) { const unsigned short* p = (const unsigned short*)tq + lane; r.ta[b] = G ? __ldcs(p) : *p; }
            if (TL == 4) { const u32* p = (const u32*)tq + lane; r.ta[b] = G ? __ldcs(p) : *p; }
            if (TL == 8) { const uint2* p = (const uint2*)tq + lane; const uint2 v = G ? __ldcs(p) : *p; r.ta[b] = v.x; r.tb[b] = v.y; }
        }
    }
}
// GEMV por linhas sobre nt tiles de um SM (layout do gemv_fast); o warp wid faz os grupos wid, wid+16, ...
//  out = saida local (smem), indexada pela linha dentro da fatia; out == nullptr: argmax local (cabeca).
template <int TY, bool I8, bool G>
__device__ __forceinline__ void rows(const u8* w, int nt, int U, const void* x, float* out, int wid, int lane, bool comp,
                                     float* bv = nullptr, int* bi = nullptr, u32* cx = nullptr, int rowbase = 0, const Reg<TY>* pre = nullptr) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL), UEL = Fm::UEL, PAD = Fm::PAD;
    constexpr int NSB = UEL / 32 > 0 ? UEL / 32 : 1, DS = 2 * NSB + 1;
    constexpr int TPB = TY == 0 ? 16 : TY == 8 ? 2 : 1;
    const int lgU = 31 - __clz(U), lgt = U >= 32 ? lgU - 5 : 0, tpj = 1 << lgt, span = U >= 32 ? 32 : U;
    const int ng = nt >> lgt, nk = wid < ng ? ((ng - wid + NWP - 1) / NWP) << lgt : 0;
    float acc = 0.f;
    for (int k = 0; k < nk; k += TPB) {
        Reg<TY> r; if (pre && k == 0) r = *pre; else rload<TY, G>(r, w, nt, U, wid, lane, k);
        u32 (*c)[NW] = r.c; u32 *ta = r.ta, *tb = r.tb;
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            const int kk = k + b;
            if (kk >= nk) break;
            const int grp = wid + NWP * (kk >> lgt), it = kk & (tpj - 1), uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
            if (!comp) { u32 s = ta[b] ^ tb[b];
#pragma unroll
                for (int i = 0; i < NW; i++) s ^= c[b][i];
                acc += (float)(s & 1); }
            else if (I8) acc += unit_dot8<TY>(c[b], ta[b], tb[b], (const int*)((const char*)x + uu * (UEL + 16)), (const float*)x + (U * (UEL + 16) + 3) / 4 + uu * DS);
            else acc += unit_dot<TY>(c[b], ta[b], tb[b], (const float*)x + uu * (UEL + PAD), (const float*)x);
            if (it == tpj - 1) {
                for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                const int row = U >= 32 ? grp : (grp << (5 - lgU)) + (lane >> lgU);
                if ((lane & (span - 1)) == 0) { const float v = san(acc); if (out) out[row] = v; else { *cx ^= __float_as_uint(v); if (v > *bv) { *bv = v; *bi = rowbase + row; } } }
                acc = 0.f;
            }
        }
    }
}
// 1/4 de bloco Q6_K (64 elementos: metade n, faixa cc) de uma linha de um tile em smem; mesma conta do unit_dot<14>
__device__ __forceinline__ float q6q(const u8* tile, int row, int p, const float* xu, bool comp) {
    const int n = p >> 1, cc = p & 1;
    const u32* A_ = (const u32*)(tile + (4 * n + cc) * 512 + row * 16); const u32* B_ = (const u32*)(tile + (4 * n + 2 + cc) * 512 + row * 16);
    const u32* h_ = (const u32*)(tile + (8 + p) * 512 + row * 16); const u32* sc = (const u32*)(tile + 12 * 512 + row * 16);
    if (!comp) return (float)((A_[0] ^ B_[3] ^ h_[1]) & 1);
    const float d = hlo(*(const unsigned short*)(tile + 13 * 512 + row * 2));
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < 4; w++) {
        const u32 A = A_[w], Bq = B_[w], h = h_[w];
        u32 q[4];
        q[0] = (A & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
        q[1] = (Bq & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
        q[2] = ((A >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
        q[3] = ((Bq >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += dot4(q[k], ld4(xu + 128 * n + 32 * k + 16 * cc + 4 * w), B0 + 32.f);
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) acc += d * (float)sbyte(sc, 8 * n + cc + 2 * k) * a[k];
    return acc;
}
// GEMV por colunas, um bloco Q8_0 (32 colunas) por linha: tile = 32 linhas x [16 B | 16 B | f16 d]; x = 32 f32 locais
template <bool G> __device__ __forceinline__ float c8dot(const u8* tp, int lane, const float* x, bool comp) {
    const uint4* pa = (const uint4*)tp + lane; const uint4* pb = (const uint4*)(tp + 512) + lane; const unsigned short* ps = (const unsigned short*)(tp + 1024) + lane;
    const uint4 a = G ? __ldcs(pa) : *pa, b = G ? __ldcs(pb) : *pb; const u32 s = G ? __ldcs(ps) : *ps;
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    if (!comp) return (float)((a.x ^ b.w ^ s) & 1);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) acc += dot4(c[i] ^ 0x80808080u, ld4(x + 4 * i), B0 + 128.f);
    return hlo(s) * acc;
}
// GEMV por colunas, peca de 8 colunas de um bloco Q8_0: tile = 32 linhas x [8 B | f16 d]; x = 8 f32 locais
__device__ __forceinline__ float c1dot(const u8* tp, int lane, const float* x, bool comp) {
    const uint2 a = __ldcs((const uint2*)tp + lane); const u32 s = __ldcs((const unsigned short*)(tp + 256) + lane);
    if (!comp) return (float)((a.x ^ a.y ^ s) & 1);
    return hlo(s) * (dot4(a.x ^ 0x80808080u, ld4(x), B0 + 128.f) + dot4(a.y ^ 0x80808080u, ld4(x + 4), B0 + 128.f));
}
// c8dot com x em int8 (um bloco de 32, escala d): 8 dp4a
template <bool G> __device__ __forceinline__ float c8dot8(const u8* tp, int lane, const int* xq, float d, bool comp) {
    const uint4* pa = (const uint4*)tp + lane; const uint4* pb = (const uint4*)(tp + 512) + lane; const unsigned short* ps = (const unsigned short*)(tp + 1024) + lane;
    const uint4 a = G ? __ldcs(pa) : *pa, b = G ? __ldcs(pb) : *pb; const u32 s = G ? __ldcs(ps) : *ps;
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    if (!comp) return (float)((a.x ^ b.w ^ s) & 1);
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) acc = __dp4a((int)c[i], xq[i], acc);
    return hlo(s) * d * (float)acc;
}
__device__ __forceinline__ float bf(u32 w) { return __uint_as_float(w << 16); }
// GEMV por colunas, peca Q4_K de 64 colunas (2 sub-blocos) por linha: [32 B de nibbles | f16 d, f16 dmin, sc0, m0, sc1, m1];
//  mesma aritmetica do dot8_q45 para um par de sub-blocos. xq = 64 int8 locais; ds = {d0, d0*soma0, d1, d1*soma1}
__device__ __forceinline__ float c4dot(const u8* tp, int lane, const int* xq, const float* ds, bool comp) {
    const uint4 a = __ldcs((const uint4*)tp + lane), b = __ldcs((const uint4*)(tp + 512) + lane); const uint2 h = __ldcs((const uint2*)(tp + 1024) + lane);
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    if (!comp) return (float)((a.x ^ b.w ^ h.x) & 1);
    int i1 = 0, i2 = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) { i1 = dp4a_us(c[w] & 0x0F0F0F0Fu, xq[w], i1); i2 = dp4a_us((c[w] >> 4) & 0x0F0F0F0Fu, xq[8 + w], i2); }
    const float d = hlo(h.x), mn = hhi(h.x);
    return d * (float)(h.y & 63) * ds[0] * (float)i1 - mn * (float)((h.y >> 8) & 63) * ds[1]
         + d * (float)((h.y >> 16) & 63) * ds[2] * (float)i2 - mn * (float)((h.y >> 24) & 63) * ds[3];
}
// 64 colunas (par de sub-blocos j da unidade u) de uma linha Q4_K lida no lugar do tile por linhas do gemv_fast:
//  slot = linha * 2 + u; chunk 0 = cabecalho (d, dmin, 12 B de escalas), chunks 1 + 2j e 2 + 2j = 32 B de nibbles
__device__ __forceinline__ float c4dot_r(const u8* tile, int slot, int j, const int* xq, const float* ds, bool comp) {
    const uint4 h = DNLD((const uint4*)tile + slot), a = DNLD((const uint4*)(tile + (1 + 2 * j) * 512) + slot), b = DNLD((const uint4*)(tile + (2 + 2 * j) * 512) + slot);
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; const u32 hw[4] = {h.x, h.y, h.z, h.w};
    if (!comp) return (float)((a.x ^ b.w ^ h.x) & 1);
    int i1 = 0, i2 = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) { i1 = dp4a_us(c[w] & 0x0F0F0F0Fu, xq[w], i1); i2 = dp4a_us((c[w] >> 4) & 0x0F0F0F0Fu, xq[8 + w], i2); }
    float s1, m1, s2, m2; scale_min(2 * j, hw + 1, s1, m1); scale_min(2 * j + 1, hw + 1, s2, m2);
    const float d = hlo(h.x), mn = hhi(h.x);
    return d * s1 * ds[0] * (float)i1 - mn * m1 * ds[1] + d * s2 * ds[2] * (float)i2 - mn * m2 * ds[3];
}
// top-8 dos 256 logits (S5), com os valores
__device__ __forceinline__ void topk8(const float* yp, int* ids, float* vals, int lane) {
    float v[8]; int bi[8];
    const float4 r0 = __ldcg((const float4*)(yp + lane * 8)), r1 = __ldcg((const float4*)(yp + lane * 8 + 4));
    v[0] = r0.x; v[1] = r0.y; v[2] = r0.z; v[3] = r0.w; v[4] = r1.x; v[5] = r1.y; v[6] = r1.z; v[7] = r1.w;
#pragma unroll
    for (int i = 0; i < 8; i++) bi[i] = lane * 8 + i;
    for (int rr = 0; rr < 8; rr++) {
        float bv = v[0]; int bx = bi[0], bk = 0;
#pragma unroll
        for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bx = bi[i]; bk = i; }
        float mv = bv; int mi = bx;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o); const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { ids[rr] = mi; vals[rr] = mv; }
        if (mi == bx && bv == mv) {
#pragma unroll
            for (int i = 0; i < 8; i++) if (i == bk) v[i] = -3e38f;
        }
    }
}

// top-8 com as reducoes de warp do sm_80+ (1 instrucao cada) em chaves u32 monotonas: 2 reducoes por rodada em vez de 10 shuffles
__device__ __forceinline__ void topk8r(const float* yp, int* ids, float* vals, int lane) {
    u32 k[8];
    const float4 r0 = __ldcg((const float4*)(yp + lane * 8)), r1 = __ldcg((const float4*)(yp + lane * 8 + 4));
    const float v[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) { const u32 u = __float_as_uint(v[i]); k[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#pragma unroll
    for (int rr = 0; rr < 8; rr++) {
        u32 bk = k[0]; int bi = 0;
#pragma unroll
        for (int i = 1; i < 8; i++) { const bool g = k[i] > bk; bk = g ? k[i] : bk; bi = g ? i : bi; }
        const u32 mk = __reduce_max_sync(0xffffffffu, bk);
        const u32 cand = bk == mk ? (u32)(lane * 8 + bi) : 0xffffffffu;
        const u32 mi = __reduce_min_sync(0xffffffffu, cand);
        if (lane == 0) { ids[rr] = (int)mi; vals[rr] = __uint_as_float((mk & 0x80000000u) ? (mk & 0x7fffffffu) : ~mk); }
#pragma unroll
        for (int i = 0; i < 8; i++) k[i] = (cand == mi && i == bi) ? 0u : k[i];
    }
}

extern "C" __global__ void __launch_bounds__(NT, 1) s6_run(Cfg C) {
    extern __shared__ __align__(16) u8 smem[];
    u8* hcb = smem; float* xp = (float*)(smem + HCB); float* x64 = xp + 2048; u8* xi8 = (u8*)(x64 + 2176);
    float* lo = (float*)(xi8 + 2720); float* ms = lo + 260; u32* tls = (u32*)(ms + 1152); u8* xq8 = (u8*)(tls + (NLAY + 1) * NST);
    float *Rl = ms, *gate = ms + 128, *la = ms + 256, *qn = ms + 384, *orw = ms + 640, *xo = ms + 704, *pp = ms + 768, *hds = ms + 848, *sc = ms + 856, *wts = ms + 896, *best = ms + 904;
    int* hq8 = (int*)(ms + 832); int* ids = (int*)(ms + 888); float* xg = F1 ? la : Rl;
    enum { RS = 0, WC = 4, RQ = 8, BE = 10, SQ = 12 };
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, mode = C.mode;
    const bool wk = sm < NWK, shs = sm >= NWK && sm < NWK + 16, sh = !SHW && shs, nosync = mode & M_NOSYNC, nosel = mode & M_NOSEL, tl = mode & M_TL, comp = !(mode & M_NOCOMP);
    const int eb = sm;
    const u8* hcp = hcb;
    int L = 0;
    Reg<13> lq; Reg<8> lq8; Reg<0> lr;
    auto poll = [&](const u32* c, u32 target) {
        if (!nosync) { const long long c0 = clock64(); while ((int)(ld_acq(c) - target) < 0) if (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1 + L); break; } }
    };
    auto wait = [&](const u32* c, u32 target) { if (tid == 0) poll(c, target); __syncthreads(); };
    auto arrive = [&](u32* c, bool me) {
        __syncthreads();
        if (tid == 0 && me) { if (mode & M_PERT) __nanosleep((((u32)sm * 2654435761u + (u32)(size_t)c * 40503u) >> 20) & 4095); red_rel(c); }
    };
    auto stage = [&](int L2, int mix, int part = 0) {   // part: 0 tudo, 1 so hc_up, 2 so hc_down
        const u8* s = L2 == NLAY ? C.head + (size_t)eb * HCB : C.set[L2 & 3] + ((size_t)mix * NWK + eb) * HCB;
        if (STAGE == 1 || (STAGE == 2 && !mix)) { for (int o = (part == 1 ? HCD : 0) + tid * 16; o < (part == 2 ? HCD : HCB); o += NT * 16) cp16(hcb + o, s + o); hcp = hcb; } else hcp = s;
    };
#define ROWS8(G, w_, nt_, U_, out_, wd_) do { if (x8 && (X8M & 1)) rows<8, true, G>(w_, nt_, U_, xq8, out_, wd_, lane, comp); else rows<8, false, G>(w_, nt_, U_, x64, out_, wd_, lane, comp); } while (0)
#define QX(v) do { const float v_ = (v); xo[tid] = v_; if (x8 && (X8M & 2)) { const float am_ = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v_)))), d_ = am_ / 127.f; ((signed char*)hq8)[tid] = (signed char)(int)roundf(d_ ? v_ / d_ : 0.f); if (lane == 0) hds[wid] = d_; } } while (0)
#define C8P(b_, t_) (x8 && (X8M & 2) ? c8dot8<true>((b_) + (size_t)(2 * (t_)) * TC8, lane, hq8, hds[0], comp) + c8dot8<true>((b_) + (size_t)(2 * (t_) + 1) * TC8, lane, hq8 + 8, hds[1], comp) : c8dot<true>((b_) + (size_t)(2 * (t_)) * TC8, lane, xo, comp) + c8dot<true>((b_) + (size_t)(2 * (t_) + 1) * TC8, lane, xo + 32, comp))
#define ST(i) do { if (tl && tid == 0) tls[L * NST + (i)] = (u32)gt(); } while (0)
    // zera os acumuladores (por camada, usados uma vez por token) e alinha a grade
    for (size_t i = (size_t)sm * NT + tid; i < (size_t)(NLAY + 1) * LW; i += NSM * NT) C.acc[i] = 0;
    if (tid < 128) Rl[tid] = 0.5f * sinf(0.37f * (float)(eb * 32 + (tid & 31)) + (float)(tid >> 5));
    if (tid < 32) sc[tid] = 1.f;
    if (wk) stage(0, 0);
    __syncthreads();
    if (tid == 0) { red_rel(C.ctr0); while ((int)(ld_acq(C.ctr0) - NSM) < 0) if (*(volatile int*)C.err) break; }
    __syncthreads();

    for (L = 0; L <= NLAY; L++) {
        const bool attn = (L & 3) == 3 && L < NLAY, head = L == NLAY;
        const u8* set = head ? C.head : C.set[L & 3];
        u32* A_ = C.acc + (size_t)L * LW;
        const u8* xb = set + HCALL + (size_t)NWK * (attn ? MIXA : MIXG) + (attn ? (size_t)KVB : (size_t)NWK * STG) + RTB + SHALL;
        for (int mix = 0; mix < (head ? 1 : 2); mix++) {
            // ---------------- janela do HC: combine do bloco anterior -> hc_down (colunas) -> E1 -> hc_up (linhas) -> E2 -> x
            const bool x8 = X8 == 1 || (X8 == 2 && L == (C.x8l & 63) && ((C.x8l >> 6) & (mix + 1)));   // X8=2: bit 6 misturador, bit 7 shared
            float g4[4] = {1.f, 1.f, 1.f, 1.f};   // ganhos da norm do HC do meu bloco (carga emitida antes da espera)
            if (F1 && wk && tid < 32) for (int s = 0; s < 4; s++) g4[s] = __ldcs((const float*)(head ? C.head + (size_t)NWK * HCB + (size_t)NHT * T14 : xb) + (mix * NWK + eb) * 128 + s * 32 + tid);
            if (L || mix) wait(mix ? A_ + OC + 16 * E4 : A_ - LW + OC + 16 * E6, mix ? NWK : NSM);
            ST(mix * 12 + 0);
            u32* P = A_ + OP + mix * 1056;
            if (wk) {
                const bool hg = hcp != hcb;
                if (!hg) cp_wait_all();
                if ((L || mix) && tid < 32) { float y = unfx(__ldcg((mix ? A_ + OY : A_ - LW + OZ) + eb * 32 + tid));
                    if (SHW && !mix) y += (nosel ? 0.5f : sig(__ldcg((const float*)(A_ - LW + OLG) + 256))) * unfx(__ldcg(A_ - LW + OZS + eb * 32 + tid)); for (int s = 0; s < 4; s++) { const float r = san(Rl[s * 32 + tid] + y * sc[WC + s]); Rl[s * 32 + tid] = r; if (F1) la[s * 32 + tid] = r * g4[s]; } }
                if (F1 && !(L || mix) && tid < 32) for (int s = 0; s < 4; s++) la[s * 32 + tid] = Rl[s * 32 + tid] * g4[s];
                if (F8 && L == 1 && !mix) {   // ---------------- PLE: 128 linhas do ple_key + 32 do ple_value (BF16) do meu bloco, uma troca (13 escalares), conv dilatada local
                    const u8* pw = C.ple + (size_t)eb * PLR; const float* ps = (const float*)(C.ple + (size_t)NWK * PLR + (size_t)eb * PLS); u32* PL = A_ + OPL;
                    float gk = 0.f, gq = 0.f, gc = 0.f, gp = 1.f; uint2 cw = make_uint2(0, 0); float4 h0 = make_float4(0, 0, 0, 0), h1 = h0, h2 = h0;
                    if (tid < 128) { gk = __ldcs(ps + tid); gq = __ldcs(ps + 128 + tid); gc = __ldcs(ps + 256 + tid); cw = __ldcs((const uint2*)(ps + 384) + tid);
                        const float4* hp = (const float4*)(ps + 640) + tid * 3; h0 = __ldcs(hp); h1 = __ldcs(hp + 1); h2 = __ldcs(hp + 2); if (F1) gp = __ldcs((const float*)xb + eb * 128 + tid); }
                    if (tid < 512) *(float4*)(xp + tid * 4) = __ldcg((const float4*)(C.ple + (size_t)NWK * (PLR + PLS)) + tid);
                    __syncthreads();
                    for (int r = wid; r < 160; r += NWP) {
                        const u8* rw = pw + (size_t)r * 4096; float acc = 0.f;
                        for (int k = 0; k < 8; k += 4) {    // linha = 2048 BF16 = 8 rodadas de 512 B; 4 cargas emitidas antes da conta
                            uint4 v4[4];
#pragma unroll
                            for (int j = 0; j < 4; j++) v4[j] = __ldcs((const uint4*)(rw + (k + j) * 512) + lane);
#pragma unroll
                            for (int j = 0; j < 4; j++) { const uint4 v = v4[j]; const float4 a = ld4(xp + (k + j) * 256 + lane * 8), b = ld4(xp + (k + j) * 256 + lane * 8 + 4);
                                acc += comp ? bf(v.x & 0xffffu) * a.x + bf(v.x >> 16) * a.y + bf(v.y & 0xffffu) * a.z + bf(v.y >> 16) * a.w + bf(v.z & 0xffffu) * b.x + bf(v.z >> 16) * b.y + bf(v.w & 0xffffu) * b.z + bf(v.w >> 16) * b.w : (float)((v.x ^ v.w) & 1); }
                        }
                        acc = wsum(acc); if (lane == 0) qn[r] = san(acc);
                    }
                    __syncthreads();
                    if (tid < 128) { const float k = qn[tid], r = Rl[tid], vl = qn[128 + lane]; const float sk = wsum(k * k), sr = wsum(r * r), dw = wsum(k * gk * r * gq), sv = wsum(vl * vl);
                        if (lane == 0) { red_u32(PL + wid, fx(sk)); red_u32(PL + 4 + wid, fx(sr)); red_u32(PL + 8 + wid, fx(dw)); if (!wid) red_u32(PL + 12, fx(sv)); } }
                    arrive(PL + 16, true); wait(PL + 16, NWK);
                    if (tid < 128) {
                        const float rk = rsqrtf(unfx(__ldcg(PL + wid)) * (1.f / 2048.f) + 1e-6f), rr = rsqrtf(unfx(__ldcg(PL + 4 + wid)) * (1.f / 2048.f) + 1e-6f);
                        const float d = unfx(__ldcg(PL + 8 + wid)) * rk * rr * 0.022097087f, mag = sqrtf(fmaxf(fabsf(d), 1e-6f)), gt_ = sig(d > 0.f ? mag : d < 0.f ? -mag : 0.f);
                        const float rg = rsqrtf(gt_ * gt_ * unfx(__ldcg(PL + 12)) * (1.f / 2048.f) + 1e-6f), gated = qn[128 + lane] * gt_, nrm = gated * rg * gc;
                        const float cv = hlo(cw.x) * h0.x + hhi(cw.x) * h0.w + hlo(cw.y) * h1.z + hhi(cw.y) * nrm;
                        float4* hp = (float4*)(ps + 640) + tid * 3; hp[0] = make_float4(h0.y, h0.z, h0.w, h1.x); hp[1] = make_float4(h1.y, h1.z, h1.w, h2.x); hp[2] = make_float4(san(nrm), 0.f, 0.f, 0.f);
                        const float r = san(Rl[tid] + gated + silu(cv)); Rl[tid] = r; if (F1) la[tid] = r * gp;
                    }
                    __syncthreads();
                }
                __syncthreads();
                if (wid < 4) { float v = Rl[tid]; v = wsum(v * v); if (lane == 0) red_u32(P + 1040 + wid, (u32)(fminf(v, 1.6e7f) * 256.f)); }
                for (int t = wid; t < 33; t += NWP) { const int pc = t * 32 + lane; if (pc < 1040) red_u32(P + (pc & 3) * 260 + (pc >> 2), fx(hg ? c8dot<true>(hcp + t * TC8, lane, xg + (pc & 3) * 32, comp) : c8dot<false>(hcp + t * TC8, lane, xg + (pc & 3) * 32, comp))); }
            }
            arrive(A_ + OC + 16 * (E1 + 2 * mix), wk); ST(mix * 12 + 1);
            const u8* mw = set + HCALL + (size_t)eb * (attn ? MIXA : MIXG);
            const u8* mo = set + HCALL + (size_t)NWK * (attn ? MIXA : MIXG) + (attn ? KVB : NWK * STG);
            const int r0 = sm * 257 / NSM, nr = (sm + 1) * 257 / NSM - r0;
            const u8* shw = mo + RTB + (size_t)(sm - NWK) * SHB;
            const bool las = (LAS & 1) && (STAGE == 1 || LAH) && !head;
            auto pref = [&](const u8* src, int n) { for (int o = tid * 16; o < n; o += NT * 16) cp16(hcb + o, src + o); };
            const bool lar = las && !((LAS & 2) && sh);
            if (las) { if (mix) { if (lar) pref(mo + (size_t)r0 * 8192, nr * 8192); } else if (wk) pref(mw, attn ? NLA * T8 : NLG * T13); }
            if ((LAS & 2) && sh && !mix) pref(shw, 28 * T8);
            if (LA && !head) {
                if (mix) { if (LA & 4) rload<0, true>(lr, mo + (size_t)r0 * 8192, nr * 16, 512, wid, lane, 0); }
                else if (wk && !attn) { if (LA & 1) rload<13, true>(lq, mw, 16, 8, wid, lane, 0); }
                else if (wk && (LA & 2)) rload<8, true>(lq8, mw, 80, 32, wid, lane, 0);
            }
            wait(A_ + OC + 16 * (E1 + 2 * mix), NWK); ST(mix * 12 + 2);
            if (wk) {
                if (tid < 260) {
                    float li = 0.f;
                    for (int s = 0; s < 4; s++) { const float rs = rsqrtf((float)__ldcg(P + 1040 + s) * (1.f / 256.f / 2048.f) + 1e-6f); if (tid == s) sc[RS + s] = rs; li += rs * unfx(__ldcg(P + s * 260 + tid)); }
                    li *= 0.25f;
                    if (tid < 256) lo[tid] = silu(li); else sc[WC + tid - 256] = 2.f * sig(li);
                }
                __syncthreads(); if (!mix) ST(23);
                if (hcp != hcb) rows<14, false, true>(hcp + HCD, 4, 1, lo, gate, wid, lane, comp);
                else if (HCUP16) { if (tid < 512) { float v = q6q(hcb + HCD + (tid >> 7) * T14, (tid >> 2) & 31, tid & 3, lo, comp); v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); if (!(tid & 3)) gate[tid >> 2] = san(v); } }
                else rows<14, false, false>(hcp + HCD, 4, 1, lo, gate, wid, lane, comp);
                __syncthreads();
                if (tid < 32) { float a = 0.f; for (int s = 0; s < 4; s++) a += xg[s * 32 + tid] * sc[RS + s] * sig(gate[s * 32 + tid]); ((float*)(A_ + OA + mix * 2048))[eb * 32 + tid] = san(0.25f * a); }
            }
            arrive(A_ + OC + 16 * (E2 + 2 * mix), wk); ST(mix * 12 + 3);
            const int sd = LAU && STAGE == 1 ? 2 : 0;
            if (sd && wk && !head) { if (LAU == 2 && !mix) { if (las) for (int o = tid * 16; o < (attn ? 12 * T8 : 4 * T13); o += NT * 16) cp16(hcb + HCD + o, mw + (attn ? 16 * T8 : 6 * T13) + o); } else stage(mix ? L + 1 : L, !mix, 1); }
            wait(A_ + OC + 16 * (E2 + 2 * mix), NWK); ST(mix * 12 + 4);
            if (tid < 512) {   // difusao de a/f: todo SM le os 2048 f32 e monta as imagens locais (f32 simples, f32 com folga, int8 por sub-bloco de 32)
                const float4 v4 = __ldcg((const float4*)(A_ + OA + mix * 2048) + tid);
                const float v[4] = {v4.x, v4.y, v4.z, v4.w};
                float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                for (int o = 1; o < 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float d = am / 127.f, id = d ? 1.f / d : 0.f;
                int qs = 0;
                for (int k = 0; k < 4; k++) {
                    const int i = tid * 4 + k, q = (int)roundf(v[k] * id);
                    xp[i] = v[k];
                    if (head) x64[(i >> 8) * 260 + (i & 255)] = v[k]; else x64[(i >> 6) * 68 + (i & 63)] = v[k];
                    ((signed char*)xi8)[(i >> 8) * 272 + (i & 255)] = (signed char)q; qs += q;
                    if (X8 && !head) ((signed char*)xq8)[(i >> 6) * 80 + (i & 63)] = (signed char)q;
                }
                for (int o = 1; o < 8; o <<= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
                if ((lane & 7) == 0) { float* xs = (float*)xi8 + 544 + (tid >> 6) * 17 + 2 * ((tid >> 3) & 7); xs[0] = d; xs[1] = d * (float)qs; if (X8 && !head) ((float*)xq8)[640 + (tid >> 4) * 5 + 2 * ((tid >> 3) & 1)] = d; }
            }
            __syncthreads(); ST(mix * 12 + 5);

            if (head) {   // ---------------- cabeca: linhas do output, argmax local
                const int t0 = (int)((long long)sm * NHT / NSM), n = (int)((long long)(sm + 1) * NHT / NSM) - t0;
                float bv = -3e38f; int bi = 0; u32 cx = 0;
                rows<14, false, true>(C.head + (size_t)NWK * HCB + (size_t)t0 * T14, n, 8, x64, nullptr, wid, lane, comp, &bv, &bi, &cx, t0 * 4);
                for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o); cx ^= __shfl_xor_sync(0xffffffffu, cx, o); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
                if (lane == 0) { best[wid * 3] = bv; best[wid * 3 + 1] = __int_as_float(bi); best[wid * 3 + 2] = __uint_as_float(cx); }
                __syncthreads();
                if (tid == 0) { for (int w = 1; w < NWP; w++) { const float ov = best[w * 3]; const int oi = __float_as_int(best[w * 3 + 1]); cx ^= __float_as_uint(best[w * 3 + 2]); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
                    C.out[sm * 4] = __float_as_uint(bv); C.out[sm * 4 + 1] = (u32)bi; C.out[sm * 4 + 2] = cx; }
                ST(6);
            } else if (mix == 0) {
              if (wk) {
                const u8* stp = set + HCALL + (size_t)NWK * (attn ? MIXA : MIXG);
                const int g = eb >> 2, c = eb & 3;
                float* GQ = (float*)(A_ + OGQ) + g * 264;
                u32* Y = A_ + OY;
                if (!attn) {   // ---------------- GDN: 64 colunas de uma cabeca v, de ponta a ponta
                    const int h = g + 16 * (c >> 1);
                    float4* cvp = (float4*)(xb + XGN + (size_t)eb * 4096); const float* sml = (const float*)(xb + XGN + XCV);
                    float4 cw0 = make_float4(0, 0, 0, 0), cs0 = cw0, cw1 = cw0, cs1 = cw0; float gn = 1.f; float2 dav = make_float2(1.f, 1.f);   // cargas emitidas antes das linhas
                    if (F2 && tid < 64) { cw0 = __ldcs(cvp + tid * 2); cs0 = __ldcs(cvp + tid * 2 + 1); cw1 = __ldcs(cvp + 128 + tid * 2); cs1 = __ldcs(cvp + 129 + tid * 2); }
                    if (F1 && tid < 64) gn = __ldcs(sml + (c & 1) * 64 + tid);
                    if (F1 && !(c & 1) && tid == 1) dav = __ldcs((const float2*)(sml + 128) + h);
                    if (las) { cp_wait_all(); rows<13, true, false>(hcb, NLG, 8, xi8, la, wid, lane, comp); if (LAU == 2) { rows<13, true, false>(hcb + HCD, 4, 8, xi8, la + 24, (wid + 10) & 15, lane, comp); rows<13, true, true>(mw + 10 * T13, 6, 8, xi8, la + 40, (wid + 6) & 15, lane, comp); }
                        else rows<13, true, true>(mw + NLG * T13, (KG ? 8 : 16) - NLG, 8, xi8, la + 4 * NLG, (wid + NWP - NLG % NWP) % NWP, lane, comp); }
                    else rows<13, true, true>(mw, KG ? 8 : 16, 8, xi8, la, wid, lane, comp, nullptr, nullptr, nullptr, 0, (LA & 1) ? &lq : nullptr);                       // q[32c..] e k[32c..] da cabeca g
                    if (!(c & 1)) ROWS8(true, mw + GQK + GVZ, 2, 32, la + 64, wid);  // beta, alpha da cabeca v
                    __syncthreads();
                    if (tid < (KG ? 32 : 64)) { float x = la[tid]; if (F2) { cvp[tid * 2 + 1] = make_float4(cs0.y, cs0.z, x, 0.f); x = cw0.x * cs0.x + cw0.y * cs0.y + cw0.z * cs0.z + cw0.w * x; } GQ[(tid < 32 ? 0 : 128) + c * 32 + (tid & 31)] = silu(x); }
                    if (!(c & 1) && tid < 2) GQ[256 + (c >> 1) * 2 + tid] = tid ? __expf(-0.05f * dav.y * log1pf(__expf(fminf(la[65] + dav.x - 1.f, 30.f)))) : sig(la[64]);
                    arrive(A_ + OCG + g * 8, true); ST(6);
                    stage(L, 1, sd);
                    rows<13, true, true>(mw + GQK, 32, 8, xi8, la, wid, lane, comp);                // v (0..63) e z (64..127) das minhas colunas
                    ST(7); wait(A_ + OCG + g * 8, 4 + KG); ST(8);
                    if (tid < 256) qn[tid] = __ldcg(GQ + tid);
                    if (tid < 2) sc[BE + tid] = __ldcg(GQ + 256 + (c >> 1) * 2 + tid);
                    if (F2 && tid < 64) { const float x = la[tid]; cvp[129 + tid * 2] = make_float4(cs1.y, cs1.z, x, 0.f); la[tid] = silu(cw1.x * cs1.x + cw1.y * cs1.y + cw1.z * cs1.z + cw1.w * x); }
                    __syncthreads();
                    if (wid < 2) { const float4 v = ld4(qn + wid * 128 + lane * 4); const float s = wsum(dot44(v, v)); if (lane == 0) sc[RQ + wid] = rsqrtf(s + 1e-6f); }
                    __syncthreads();
                    {   // regra delta por coluna: le S[:, col] (512 B), atualiza no lugar, o[col] = S' q / sqrt(128)
                        const float rq = sc[RQ], rk = sc[RQ + 1], be = sc[BE], dd = sc[BE + 1];
                        float4* st = (float4*)(stp + (size_t)eb * STG);
                        float4 k4 = ld4(qn + 128 + lane * 4), q4 = ld4(qn + lane * 4);
                        k4.x *= rk; k4.y *= rk; k4.z *= rk; k4.w *= rk; q4.x *= rq; q4.y *= rq; q4.z *= rq; q4.w *= rq;
                        for (int col = wid; col < 64; col += NWP) {
                            float4 s = __ldcs(st + col * 32 + lane);
                            const float kv = wsum(dot44(s, k4)), dl = ((F2 ? la[col] : silu(la[col])) - dd * kv) * be;
                            s.x = san(dd * s.x + k4.x * dl); s.y = san(dd * s.y + k4.y * dl); s.z = san(dd * s.z + k4.z * dl); s.w = san(dd * s.w + k4.w * dl);
                            st[col * 32 + lane] = s;
                            const float o = wsum(dot44(s, q4));
                            if (lane == 0) orw[col] = san(o * 0.08838835f);
                        }
                    }
                    __syncthreads();
                    if (wid < 2) { const float s = wsum(orw[tid] * orw[tid]); if (lane == 0) sc[SQ + wid] = s; }
                    if (tid < 64) QX(san(orw[tid] * sig(la[64 + tid]) * gn));
                    __syncthreads();
                    if (tid == 0) red_f32((float*)(A_ + OG2) + h, sc[SQ] + sc[SQ + 1]);   // 2 parcelas por cabeca: soma comutativa, deterministica
                    arrive(A_ + OCH + h * 8, true); ST(9);
                    for (int t = wid; t < 64; t += NWP) xp[t * 32 + lane] = C8P(mw + GQK + GVZ + GBA, t);
                    ST(10); wait(A_ + OCH + h * 8, 2);
                    const float rs = rsqrtf(__ldcg((const float*)(A_ + OG2) + h) * (1.f / 128.f) + 1e-6f);   // rms da cabeca: so agora, a parcial ficou em smem
                    for (int r = tid; r < 2048; r += NT) red_u32(Y + r, fx(san(xp[r] * rs)));
                } else {       // ---------------- atencao: 64 dims de uma cabeca q
                    const int kvh = g >> 3;
                    float* KV = (float*)stp; float* G3 = F4 ? C.scr + 1024 + g * NPOS : (float*)(A_ + OG3) + g * 64;
                    if (las) { cp_wait_all(); ROWS8(false, hcb, NLA, 32, la, wid); if (LAU == 2) { rows<8, false, false>(hcb + HCD, 12, 32, x64, la + 16, wid, lane, comp); rows<8, false, true>(mw + 28 * T8, 52, 32, x64, la + 28, wid, lane, comp); }
                        else ROWS8(true, mw + NLA * T8, (KA ? 64 : 80) - NLA, 32, la + NLA, (wid + NWP - NLA % NWP) % NWP); }
                    else rows<8, false, true>(mw, KA ? 64 : 80, 32, x64, la, wid, lane, comp, nullptr, nullptr, nullptr, 0, (LA & 2) ? &lq8 : nullptr);                    // 64 linhas de q + 16 linhas de k/v do token novo
                    __syncthreads();
                    if (tid < 64) GQ[c * 64 + tid] = la[tid];
                    else if (!KA && tid < 80) { const int r = eb * 16 + tid - 64; if (F4) C.scr[r] = la[tid]; else KV[((r >> 9) * 64 + 63) * 512 + (r & 511)] = la[tid]; }
                    __syncthreads();
                    if (tid == 0) { red_rel(A_ + OCG + g * 8); if (!KA) red_rel(A_ + OC + 16 * EKV); }
                    ST(6);
                    stage(L, 1, sd);
                    ROWS8(true, mw + AQ + AKV, 64, 32, gate, wid);       // gate das minhas 64 dims
                    ST(7); wait(A_ + OCG + g * 8, 4); wait(A_ + OC + 16 * EKV, KA ? 16 : NWK); ST(8);
                    if (F4) {
                        const float* qkw = (const float*)(xb + XGN + XCV); const float* KN = C.scr + kvh * 512;
                        float gq = 1.f, gk = 1.f;
                        if (tid < 256) { qn[tid] = __ldcg(GQ + tid); x64[tid] = __ldcg(KN + tid); gq = __ldcg(qkw + tid); gk = __ldcg(qkw + 256 + tid); }
                        if (tid < 64) x64[256 + tid] = __ldcg(KN + 256 + c * 64 + tid);
                        __syncthreads();
                        if (wid < 2) { const float* v = wid ? x64 : qn; const float4 a = ld4(v + lane * 8), b = ld4(v + lane * 8 + 4); const float s = wsum(dot44(a, a) + dot44(b, b)); if (lane == 0) sc[RQ + wid] = rsqrtf(s * (1.f / 256.f) + 1e-6f); }
                        __syncthreads();
                        if (tid < 256) { qn[tid] *= sc[RQ] * gq; x64[tid] *= sc[RQ + 1] * gk; }   // rms_norm * ganho, q e k novo
                        __syncthreads();
                        if (tid < 32) {   // IMROPE de texto: o par p gira (x[p], x[p+32]) com theta = pos * base^(-p/32); pos = NPOS - 1
                            float sn, cs; sincosf((float)(NPOS - 1) * powf(1e7f, -(float)tid * (1.f / 32.f)), &sn, &cs);
                            const float q0 = qn[tid], q1 = qn[tid + 32], k0 = x64[tid], k1 = x64[tid + 32];
                            qn[tid] = q0 * cs - q1 * sn; qn[tid + 32] = q0 * sn + q1 * cs; x64[tid] = k0 * cs - k1 * sn; x64[tid + 32] = k0 * sn + k1 * cs;
                        }
                        __syncthreads();
                        __half* K16 = (__half*)stp + (size_t)kvh * NPOS * 256; __half* V16 = (__half*)stp + (size_t)(2 + kvh) * NPOS * 256;
                        if (c == 0 && (g & 7) == 0 && tid < 256) { K16[(size_t)(NPOS - 1) * 256 + tid] = __float2half(x64[tid]); V16[(size_t)(NPOS - 1) * 256 + tid] = __float2half(__ldcg(KN + 256 + tid)); }   // celula nova no cache
                        {   // scores de 1/4 das posicoes (j = 4 m + c), 4 por rodada do warp; a posicao nova vem da smem
                            const float4 q0 = ld4(qn + lane * 8), q1 = ld4(qn + lane * 8 + 4);
                            const float sk = dot44(ld4(x64 + lane * 8), q0) + dot44(ld4(x64 + lane * 8 + 4), q1);
                            for (int m = wid; m < NPOS / 4; m += 4 * NWP) {
                                uint4 v[4];
#pragma unroll
                                for (int b = 0; b < 4; b++) v[b] = __ldcs((const uint4*)(K16 + (size_t)(4 * (m + b * NWP) + c) * 256) + lane);
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int j = 4 * (m + b * NWP) + c;
                                    float s = hlo(v[b].x) * q0.x + hhi(v[b].x) * q0.y + hlo(v[b].y) * q0.z + hhi(v[b].y) * q0.w + hlo(v[b].z) * q1.x + hhi(v[b].z) * q1.y + hlo(v[b].w) * q1.z + hhi(v[b].w) * q1.w;
                                    s = wsum(j == NPOS - 1 ? sk : s); if (lane == 0) G3[j] = san(s * 0.0625f); }
                            }
                        }
                        arrive(A_ + OCS + g * 8, true); ST(9);
                        wait(A_ + OCS + g * 8, 4);
                        float* pr = x64 + 320; float* bm = best + 96;
                        {   // softmax sobre as NPOS posicoes, replicado nos 4 SMs do grupo
                            float s[NPOS / NT > 0 ? NPOS / NT : 1], m = -3e38f, z = 0.f;
                            for (int i = 0; i < NPOS / NT; i++) { s[i] = __ldcg(G3 + i * NT + tid); m = fmaxf(m, s[i]); }
                            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                            if (lane == 0) bm[wid] = m;
                            __syncthreads();
                            m = bm[0]; for (int w = 1; w < NWP; w++) m = fmaxf(m, bm[w]);
                            for (int i = 0; i < NPOS / NT; i++) { s[i] = __expf(s[i] - m); z += s[i]; }
                            z = wsum(z); if (lane == 0) bm[32 + wid] = z;
                            __syncthreads();
                            z = 0.f; for (int w = 0; w < NWP; w++) z += bm[32 + w];
                            z = 1.f / z;
                            for (int i = 0; i < NPOS / NT; i++) pr[i * NT + tid] = s[i] * z;
                        }
                        __syncthreads();
                        {   // o[minhas 64 dims] = sum_j p_j V[j]: 4 posicoes por rodada do warp (8 lanes x 16 B cada)
                            float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            const int sub = lane >> 3, d8 = (lane & 7) * 8; const __half* vb = V16 + c * 64 + d8;
                            for (int r = wid; r < NPOS / 4; r += 4 * NWP) {
                                uint4 v[4];
#pragma unroll
                                for (int b = 0; b < 4; b++) v[b] = __ldcs((const uint4*)(vb + (size_t)(4 * (r + b * NWP) + sub) * 256));
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int j = 4 * (r + b * NWP) + sub; const float p = pr[j]; const bool nw = j == NPOS - 1; const float* vn = x64 + 256 + d8;
                                    a8[0] += p * (nw ? vn[0] : hlo(v[b].x)); a8[1] += p * (nw ? vn[1] : hhi(v[b].x)); a8[2] += p * (nw ? vn[2] : hlo(v[b].y)); a8[3] += p * (nw ? vn[3] : hhi(v[b].y));
                                    a8[4] += p * (nw ? vn[4] : hlo(v[b].z)); a8[5] += p * (nw ? vn[5] : hhi(v[b].z)); a8[6] += p * (nw ? vn[6] : hlo(v[b].w)); a8[7] += p * (nw ? vn[7] : hhi(v[b].w)); }
                            }
#pragma unroll
                            for (int i = 0; i < 8; i++) { a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 8); a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 16); if (lane < 8) xp[wid * 64 + d8 + i] = a8[i]; }
                        }
                        __syncthreads();
                        if (tid < 64) { float o = 0.f; for (int w = 0; w < NWP; w++) o += xp[w * 64 + tid]; QX(san(o * sig(gate[tid]))); }
                        __syncthreads();
                    } else {
                    if (tid < 256) qn[tid] = __ldcg(GQ + tid);
                    __syncthreads();
                    if (wid == 0) { const float4 a = ld4(qn + lane * 8), b = ld4(qn + lane * 8 + 4); const float s = wsum(dot44(a, a) + dot44(b, b)); if (lane == 0) sc[RQ] = rsqrtf(s * (1.f / 256.f) + 1e-6f); }
                    __syncthreads();
                    if (wid < 16) {   // scores de 1/4 das posicoes (j = 4 wid + c): K inteiro da posicao (1 KB)
                        const float4* kp = (const float4*)(KV + (kvh * 64 + wid * 4 + c) * 512);
                        const float4 a = __ldcs(kp + lane * 2), b = __ldcs(kp + lane * 2 + 1);
                        const float s = wsum(dot44(a, ld4(qn + lane * 8)) + dot44(b, ld4(qn + lane * 8 + 4)));
                        if (lane == 0) G3[wid * 4 + c] = san(s * sc[RQ] * 0.0625f);
                    }
                    arrive(A_ + OCS + g * 8, true); ST(9);
                    wait(A_ + OCS + g * 8, 4);
                    if (wid == 0) {   // softmax replicado nos 4 SMs do grupo
                        const float s0 = __ldcg(G3 + lane), s1 = __ldcg(G3 + 32 + lane);
                        float m = fmaxf(s0, s1); for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                        const float e0 = __expf(s0 - m), e1 = __expf(s1 - m), z = 1.f / wsum(e0 + e1);
                        pp[lane] = e0 * z; pp[32 + lane] = e1 * z;
                    }
                    __syncthreads();
                    {   // o[minhas 64 dims] = sum_j p_j V[j]
                        float ax = 0.f, ay = 0.f;
                        for (int j = wid; j < 64; j += NWP) { const float2 v = __ldcs((const float2*)(KV + (kvh * 64 + j) * 512 + 256 + c * 64) + lane); ax += pp[j] * v.x; ay += pp[j] * v.y; }
                        xp[wid * 64 + lane * 2] = ax; xp[wid * 64 + lane * 2 + 1] = ay;
                    }
                    __syncthreads();
                    if (tid < 64) { float o = 0.f; for (int w = 0; w < NWP; w++) o += xp[w * 64 + tid]; QX(san(o * sig(gate[tid]))); }
                    __syncthreads();
                    }
                    ST(10);
                    for (int t = wid; t < 64; t += NWP) red_u32(Y + t * 32 + lane, fx(san(C8P(mw + AQ + AKV + AG, t))));
                }
              } else if (shs && (attn ? KA : KG)) {   // SM do shared: linhas k da cabeca j (GDN) ou linhas k/v novas dos 4 SMs do grupo j (atencao)
                const int j = sm - NWK;
                if (!attn) {
                    for (int c = 0; c < 4; c++) rows<13, true, true>(set + HCALL + (size_t)(4 * j + c) * MIXG + 8 * T13, 8, 8, xi8, la + c * 32, (wid + 8 * (c & 1)) & 15, lane, comp);
                    __syncthreads();
                    if (tid < 128) ((float*)(A_ + OGQ) + j * 264)[128 + tid] = silu(la[tid]);
                    arrive(A_ + OCG + j * 8, true);
                } else {
                    for (int c = 0; c < 4; c++) rows<8, false, true>(set + HCALL + (size_t)(4 * j + c) * MIXA + AQ, 16, 32, x64, la + c * 16, wid, lane, comp);
                    __syncthreads();
                    if (tid < 64) { const int r = j * 64 + tid; ((float*)(set + HCALL + (size_t)NWK * MIXA))[((r >> 9) * 64 + 63) * 512 + (r & 511)] = la[tid]; }
                    arrive(A_ + OC + 16 * EKV, true);
                }
              }
              arrive(A_ + OC + 16 * E4, wk); ST(11);
              if (LAU == 2 && STAGE == 1 && wk) stage(L, 1, 1);
            } else {   // ---------------- MoE: router (82 SMs) -> [staging do HC seguinte | shared expert] -> top-k -> 64 colunas de um expert
                float* LG = (float*)(A_ + OLG); u32* Z = A_ + OZ;
                if (lar) { cp_wait_all(); rows<0, false, false>(hcb, nr * 16, 512, xp, la, wid, lane, comp); }
                else rows<0, false, true>(mo + (size_t)r0 * 8192, nr * 16, 512, xp, la, wid, lane, comp, nullptr, nullptr, nullptr, 0, (LA & 4) ? &lr : nullptr);
                __syncthreads();
                if (tid < nr) LG[r0 + tid] = la[tid];
                arrive(A_ + OC + 16 * E5, true); ST(18);
                const bool tkc = TKC && wk;
                if (wk && !(tkc && wid == 0) && !(SDL && sd)) stage(L + 1, 0, sd);
                if (sh) { if (LAS & 2) { cp_wait_all(); rows<8, false, false>(hcb, 28, 32, x64, la, wid, lane, comp); rows<8, false, true>(shw + 28 * T8, 36, 32, x64, la + 28, wid, lane, comp); } else ROWS8(true, shw, 64, 32, la, wid); __syncthreads(); if (tid < 32) QX(san(silu(la[tid]) * la[32 + tid])); }
                if (SHW && wk) {
                    const u8* sw = mo + RTB + (size_t)eb * SHB2;
                    if (wid == 0) {
                        if (nosel) { if (lane < 8) { ids[lane] = (lane * 37 + L * 11) & 255; wts[lane] = 0.125f; } }
                        else { if (tid == 0) poll(A_ + OC + 16 * E5, NSM); __syncwarp(); topk8(LG, ids, wts, lane); if (lane < 8) { const float e = __expf(wts[lane] - wts[0]); float z = e; for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o); wts[lane] = e / z; } }
                    } else { rows<8, false, true>(sw, 15, 32, x64, la, wid - 1, lane, comp); if (wid == 1) rows<8, false, true>(sw + 15 * T8, 1, 32, x64, la + 15, 0, lane, comp); }
                    __syncthreads(); ST(19);
                    if (tid < 8) xo[tid] = san(silu(la[tid]) * la[8 + tid]);
                    __syncthreads();
                    for (int t = wid; t < 64; t += NWP) red_u32(A_ + OZS + t * 32 + lane, fx(san(c1dot(sw + 16 * T8 + (size_t)t * TC1, lane, xo, comp))));
                } else {
                ST(19);
                if (tkc) { if (wid == 0) { if (tid == 0 && !nosel) poll(A_ + OC + 16 * E5, NSM); __syncwarp(); } }
                else if (nosel) __syncthreads(); else wait(A_ + OC + 16 * E5, NSM);
                }
                if (wk) {
                    if (SHW) {
                    } else if (TKP && !nosel) {
                        if (wid == 0) { if (TKP == 3) topk8r(LG, ids, wts, lane); else topk8(LG, ids, wts, lane); if (lane < 8) { const float e = __expf(wts[lane] - wts[0]); float z = e; for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o); wts[lane] = e / z; } }
                    } else if (wid == 0) {
                        if (nosel) { if (lane < 8) { ids[lane] = (lane * 37 + L * 11) & 255; wts[lane] = 0.125f; } }
                        else { topk8(LG, ids, wts, lane); if (lane == 0) { float e[8], z = 0.f; for (int i = 0; i < 8; i++) { e[i] = __expf(wts[i] - wts[0]); z += e[i]; } for (int i = 0; i < 8; i++) wts[i] = e[i] / z; } }
                    }
                    __syncthreads(); if (tkc && wid == 0 && !(SDL && sd)) stage(L + 1, 0, sd);
                    ST(20);
                    const u8* ew = C.pool + (size_t)ids[eb >> 3] * EXPB + (size_t)(eb & 7) * CHB;
                    rows<23, true, true>(ew, 32, 8, xi8, la, wid, lane, comp);                      // gate (0..63) e up (64..127) das minhas 64 colunas ffn
                    __syncthreads();
                    if (tid < 64) {   // h local, ja com o peso do router; int8 por sub-bloco de 32 (um warp)
                        const float hv = san(silu(la[tid]) * la[64 + tid] * wts[eb >> 3]);
                        const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(hv)))), d = am / 127.f, id = d ? 1.f / d : 0.f;
                        const int q = (int)roundf(hv * id), qs = __reduce_add_sync(0xffffffffu, q);
                        ((signed char*)hq8)[tid] = (signed char)q;
                        if (lane == 0) { hds[wid * 2] = d; hds[wid * 2 + 1] = d * (float)qs; }
                    }
                    __syncthreads(); ST(21);
                    if (DNR) { const u8* dw = C.pool2 + (size_t)ids[eb >> 3] * (128 * 4608);
                        for (int t = wid; t < 64; t += NWP) { const int tile = 2 * t + (lane >> 4), row = lane & 15; red_u32(Z + tile * 16 + row, fx(san(c4dot_r(dw + (size_t)tile * 4608, row * 2 + ((eb >> 2) & 1), eb & 3, hq8, hds, comp)))); } }
                    else
                    for (int t = wid; t < 64; t += NWP) red_u32(Z + t * 32 + lane, fx(san(c4dot(ew + 32 * T23 + (size_t)t * TC4, lane, hq8, hds, comp))));
                } else if (sh) {
                    const float sg = nosel ? 0.5f : sig(__ldcg(LG + 256));
                    for (int t = wid; t < 64; t += NWP) red_u32(Z + t * 32 + lane, fx(san(sg * (x8 && (X8M & 2) ? c8dot8<true>(shw + 64 * T8 + (size_t)t * TC8, lane, hq8, hds[0], comp) : c8dot<true>(shw + 64 * T8 + (size_t)t * TC8, lane, xo, comp)))));
                }
                arrive(A_ + OC + 16 * E6, true); ST(22);
                if (SDL && sd && wk) stage(L + 1, 0, sd);
            }
        }
    }
    __syncthreads();
    if (tl) for (int i = tid; i < (NLAY + 1) * NST; i += NT) C.tl[(size_t)sm * (NLAY + 1) * NST + i] = tls[i];
}

// ---------------------------------------------------------------- pesos sinteticos
__global__ void fillpool(u8* p, u64 n, u32 seed) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n / 4; i += (u64)gridDim.x * blockDim.x) {
        u32 h = ((u32)i + seed) * 2654435761u ^ (u32)(i >> 32); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        ((u32*)p)[i] = h;
    }
}
// escalas sas: em `cnt` regioes (base + r * period), `nt` tiles de `tb` bytes; por lane, nv f16 em off + lane * stride.
//  kind 1: a word seguinte vira 4 bytes de 6 bits (peca Q4_K); kind 2: a regiao inteira vira f32 uniforme em (-d0, d0)
__global__ void fillbf(unsigned short* p, u64 n, float d) {   // BF16 uniforme em (-d, d)
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        u32 h = (u32)i * 2654435761u ^ (u32)(i >> 32); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        p[i] = (unsigned short)(__float_as_uint(((float)(h >> 8) * (1.f / 8388608.f) - 1.f) * d) >> 16);
    }
}
__global__ void patch(u8* base, u64 period, int cnt, int nt, int tb, int off, int stride, int nv, float d0, float d1, int kind) {
    const u64 total = (u64)cnt * nt * 32;
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
        const u64 r = i / ((u64)nt * 32), t = (i / 32) % nt; const int lane = (int)(i & 31);
        u8* tp = base + r * period + t * (u64)tb;
        if (kind == 2) { for (int k = 0; k < tb / 128; k++) { u32* w = (u32*)(tp + (k * 32 + lane) * 4); *(float*)w = ((float)(*w >> 8) * (1.f / 8388608.f) - 1.f) * d0 + d1; } continue; }
        unsigned short* q = (unsigned short*)(tp + off + lane * stride);
        q[0] = __half_as_ushort(__float2half(d0)); if (nv > 1) q[1] = __half_as_ushort(__float2half(d1));
        if (kind == 1) ((u32*)q)[1] &= 0x3f3f3f3fu;
    }
}
// auto-teste das pecas por colunas contra a conta escalar no host
__global__ void piece_test(const u8* t8, const u8* t4, const float* x, const int* xq, const float* ds, float* out, const u8* t6, const float* x6, const u8* tr8, const float* xr8) {
    const int lane = threadIdx.x;
    { u32 c[16]; for (int i = 0; i < 4; i++) { const uint4 v = *((const uint4*)(tr8 + i * 512) + lane); c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
      const u32 t0 = *((const u32*)(tr8 + 4 * 512) + lane); out[160 + lane] = unit_dot<8>(c, t0, 0, xr8, xr8); out[192 + lane] = unit_dot8<8>(c, t0, 0, xq, ds); }
    { u32 c[52]; for (int i = 0; i < 13; i++) { const uint4 v = *((const uint4*)(t6 + i * 512) + lane); c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
      out[64 + lane] = unit_dot<14>(c, *((const unsigned short*)(t6 + 13 * 512) + lane), 0, x6, x6);
      float a = 0.f; for (int p = 0; p < 4; p++) a += q6q(t6, lane, p, x6, true); out[96 + lane] = a; }
    out[128 + lane] = c1dot(t8, lane, x, true);
    out[lane] = c8dot<true>(t8, lane, x, true); out[32 + lane] = c4dot(t4, lane, xq, ds, true);
}
static float h2f(unsigned short h) { int e = (h >> 10) & 31, m = h & 1023; float v = e == 0 ? ldexpf((float)m, -24) : ldexpf((float)(m + 1024), e - 25); return (h & 0x8000) ? -v : v; }

static unsigned short f2h(float f) { u32 x; memcpy(&x, &f, 4); const int e = (int)((x >> 23) & 255) - 112; if (e <= 0) return (unsigned short)((x >> 16) & 0x8000); return (unsigned short)(((x >> 16) & 0x8000) | (e << 10) | ((x >> 13) & 1023)); }
static int g_x8l = -1;

int main(int argc, char** argv) {
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    if (nsm != NSM) { printf("compilado para %d SMs, ha %d\n", NSM, nsm); return 2; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    const u64 setb[2] = {(u64)HCALL + (u64)NWK * MIXG + (u64)NWK * STG +  RTB + (u64)SHALL + XB, (u64)HCALL + (u64)NWK * MIXA + KVB +  RTB + (u64)SHALL + XB};
    const u64 pleb = F8 ? (u64)NWK * (PLR + PLS) + 8192 : 16, scrb = (u64)(1024 + 16 * NPOS) * 4;
    const u64 headb = (u64)NWK * HCB + (u64)NHT * T14 + (u64)NWK * 512, poolb = 256ull * EXPB, accb = (u64)(NLAY + 1) * LW * 4;
    const u64 total = 3 * setb[0] + setb[1] + headb + poolb + accb + pleb + scrb;
    printf("# FID=%d (1 ganhos, 2 conv1d, 4 atencao real, 8 PLE) NPOS=%d X8=%d NWP=%d LAH=%d DNR=%d\n", FID, NPOS, X8, NWP, LAH, DNR);
    printf("# S6 (STAGE=%d LA=%d HCUP16=%d LAS=%d LAU=%d TKC=%d SDL=%d TKP=%d SHW=%d KSH=%d): motor de intermediario local, 64 SMs donos + 18 auxiliares; pesos sinteticos %.1f MiB; livre %.2f GiB\n", STAGE, LA, HCUP16, LAS, LAU, TKC, SDL, TKP, SHW, KSH, total / 1048576.0, fr / 1073741824.0);
    if (fr < total + (1700ull << 20)) { printf("memoria livre insuficiente\n"); return 2; }
    u8 *dset[4], *dhead, *dpool; u32 *dacc, *dctr, *dtl, *dout; int* derr;
    for (int s = 0; s < 4; s++) { CK(cudaMalloc(&dset[s], setb[s == 3])); fillpool<<<1024, 256>>>(dset[s], setb[s == 3], 1000 * (s + 1)); }
    CK(cudaMalloc(&dhead, headb)); fillpool<<<1024, 256>>>(dhead, headb, 7777);
    CK(cudaMalloc(&dpool, poolb)); fillpool<<<1024, 256>>>(dpool, poolb, 31);
    u8* dpool2 = nullptr; const u64 pool2b = DNR ? 256ull * 128 * 4608 : 16; CK(cudaMalloc(&dpool2, pool2b)); fillpool<<<1024, 256>>>(dpool2, pool2b, 57);
    u8* dple; float* dscr; CK(cudaMalloc(&dple, pleb)); CK(cudaMalloc(&dscr, scrb)); CK(cudaMemset(dscr, 0, scrb));
    if (F8) fillbf<<<1024, 256>>>((unsigned short*)dple, (u64)NWK * PLR / 2, 0.1f);
    CK(cudaMalloc(&dacc, accb)); CK(cudaMalloc(&dctr, 64)); CK(cudaMalloc(&derr, 4)); CK(cudaMalloc(&dtl, (size_t)NSM * (NLAY + 1) * NST * 4)); CK(cudaMalloc(&dout, NSM * 16));
    CK(cudaMemset(derr, 0, 4));
    // escalas: saidas de ordem 1 para x de ordem 1 (a clampagem san/fx fica so de seguranca)
    const float D8 = 6e-4f, D5 = 8e-5f, D6 = 1.5e-4f, DI = 3e-5f, D4 = 2e-4f;
    auto P = [&](u8* b, u64 per, int cnt, int nt, int tb, int off, int st, int nv, float d0, float d1, int kind) { patch<<<512, 256>>>(b, per, cnt, nt, tb, off, st, nv, d0, d1, kind); };
    auto hc = [&](u8* b, int cnt) { P(b, HCB, cnt, 33, TC8, 1024, 2, 1, D8, 0, 0); P(b + HCD, HCB, cnt, 4, T14, 13 * 512, 2, 1, D6, 0, 0); };
    for (int s = 0; s < 4; s++) {
        const bool at = s == 3; u8* b = dset[s]; const u64 mixb = at ? MIXA : MIXG;
        hc(b, 2 * NWK); b += HCALL;
        if (!at) { P(b, mixb, NWK, 48, T13, 0, 16, 2, D5, D5 * 15.5f, 0); P(b + GQK + GVZ, mixb, NWK, 2, T8, 2048, 4, 2, D8, D8, 0); P(b + GQK + GVZ + GBA, mixb, NWK, 128, TC8, 1024, 2, 1, D8, 0, 0); }
        else { P(b, mixb, NWK, 144, T8, 2048, 4, 2, D8, D8, 0); P(b + AQ + AKV + AG, mixb, NWK, 128, TC8, 1024, 2, 1, D8, 0, 0); }
        b += NWK * mixb + (at ? (u64)KVB : (u64)NWK * STG);
        P(b, 0, 1, RTB / 512, 512, 0, 0, 0, 0.08f, 0, 2);
        if (SHW) { P(b + RTB, SHB2, NWK, 16, T8, 2048, 4, 2, D8, D8, 0); P(b + RTB + 16 * T8, SHB2, NWK, 64, TC1, 256, 2, 1, D8, 0, 0); }
        else { P(b + RTB, SHB, 16, 64, T8, 2048, 4, 2, D8, D8, 0); P(b + RTB + 64 * T8, SHB, 16, 64, TC8, 1024, 2, 1, D8, 0, 0); }
        P(b + RTB + SHALL, 0, 1, XGN / 512, 512, 0, 0, 0, 0.3f, 1.f, 2); P(b + RTB + SHALL + XGN + XCV, 0, 1, XSM / 512, 512, 0, 0, 0, 0.3f, at ? 1.3f : 1.f, 2);   // ganhos != 1
    }
    hc(dhead, NWK); P(dhead + (u64)NWK * HCB, 0, 1, NHT, T14, 13 * 512, 2, 1, D6 * 0.3f, 0, 0); P(dhead + (u64)NWK * HCB + (u64)NHT * T14, 0, 1, NWK, 512, 0, 0, 0, 0.3f, 1.f, 2);
    P(dpool, CHB, 256 * 8, 32, T23, 4096, 8, 1, DI, 0, 0); P(dpool + 32 * T23, CHB, 256 * 8, 64, TC4, 1024, 8, 2, D4, D4 * 7.5f, 1);
    if (DNR) P(dpool2, 0, 1, 256 * 128, 4608, 0, 16, 2, D4, D4 * 7.5f, 0);
    CK(cudaDeviceSynchronize());
    {   // auto-teste: 1 tile de cada peca por colunas, GPU contra escalar no host (as mesmas operacoes; tolerancia de fma)
        std::vector<u8> t8(TC8), t4(TC4); float x[64], ds[4], o[224], x6[256], xr[68]; int xq[16];
        CK(cudaMemcpy(t8.data(), dset[0] + HCALL + GQK + GVZ + GBA, TC8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(t4.data(), dpool + 32 * T23, TC4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 64; i++) { x[i] = sinf(0.7f * i); ((signed char*)xq)[i] = (signed char)(int)(100.f * cosf(1.3f * i)); }
        ds[0] = 0.01f; ds[1] = 0.37f; ds[2] = 0.02f; ds[3] = -0.21f;
        float *dx, *dds, *dob; int* dxq; CK(cudaMalloc(&dx, 256)); CK(cudaMalloc(&dxq, 64)); CK(cudaMalloc(&dds, 16)); CK(cudaMalloc(&dob, 896)); float* dxr; CK(cudaMalloc(&dxr, 272)); float* dx6; CK(cudaMalloc(&dx6, 1024)); for (int i = 0; i < 256; i++) x6[i] = cosf(0.3f * i); CK(cudaMemcpy(dx6, x6, 1024, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x, 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dxq, xq, 64, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dds, ds, 16, cudaMemcpyHostToDevice));
        for (int i = 0; i < 64; i++) xr[i] = (float)((signed char*)xq)[i] * ds[2 * (i / 32)];
        CK(cudaMemcpy(dxr, xr, 256, cudaMemcpyHostToDevice));
        piece_test<<<1, 32>>>(dset[0] + HCALL + GQK + GVZ + GBA, dpool + 32 * T23, dx, dxq, dds, dob, dhead + HCD, dx6, dset[3] + HCALL, dxr); CK(cudaMemcpy(o, dob, 896, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int l = 0; l < 32; l++) {
            double a = 0; for (int i = 0; i < 32; i++) a += (double)(signed char)t8[(i / 16) * 512 + l * 16 + i % 16] * x[i];
            a *= h2f(*(unsigned short*)&t8[1024 + l * 2]);
            int i1 = 0, i2 = 0; for (int i = 0; i < 32; i++) { u8 q = t4[(i / 16) * 512 + l * 16 + i % 16]; i1 += (q & 15) * ((signed char*)xq)[i]; i2 += (q >> 4) * ((signed char*)xq)[32 + i]; }
            const u8* hh = &t4[1024 + l * 8]; double d = h2f(*(unsigned short*)hh), mn = h2f(*(unsigned short*)(hh + 2));
            double b = d * (hh[4] & 63) * ds[0] * i1 - mn * (hh[5] & 63) * ds[1] + d * (hh[6] & 63) * ds[2] * i2 - mn * (hh[7] & 63) * ds[3];
            { double c = 0; for (int i = 0; i < 8; i++) c += (double)(signed char)t8[l * 8 + i] * x[i]; c *= h2f(*(unsigned short*)&t8[256 + l * 2]); worst = std::max(worst, fabs(c - o[128 + l]) / (fabs(c) + 1e-3)); }
            worst = std::max(worst, fabs((double)o[160 + l] - o[192 + l]) / (fabs((double)o[160 + l]) + 1e-3)); if (l < 3) printf("# Q8_0 linhas: f32 %g int8 %g\n", o[160 + l], o[192 + l]);
            worst = std::max(worst, fabs((double)o[64 + l] - o[96 + l]) / (fabs((double)o[64 + l]) + 1e-3));
            worst = std::max(worst, std::max(fabs(a - o[l]) / (fabs(a) + 1e-3), fabs(b - o[32 + l]) / (fabs(b) + 1e-3)));
        }
        printf("# auto-teste das pecas por colunas (Q8_0 de 32, Q4_K de 64) contra o host: erro relativo max %.2e %s\n", worst, worst < 1e-4 ? "OK" : "FALHOU");
        if (!(worst < 1e-4)) return 1;
    }
    CK(cudaFuncSetAttribute(s6_run, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    // estado inicial (S do GDN e cache KV), restaurado antes de cada execucao conferida
    std::vector<float> st0((size_t)NWK * STG / 4); for (size_t i = 0; i < st0.size(); i++) st0[i] = cosf(0.011f * i) * 0.05f;
    std::vector<float> cv0((size_t)XCV / 4); for (size_t i = 0; i < cv0.size(); i++) cv0[i] = 0.5f * sinf(0.013f * i + 1.f);                       // conv do GDN: pesos e estado
    std::vector<unsigned short> kv0; if (F4) { kv0.resize((size_t)KVB / 2); for (size_t i = 0; i < kv0.size(); i++) kv0[i] = f2h((i < kv0.size() / 2 ? 1.f : 0.5f) * cosf(0.37f * (float)(i % 65521) + (float)(i >> 8))); }
    std::vector<u8> ps0; if (F8) { ps0.resize((size_t)NWK * PLS + 8192); float* f = (float*)ps0.data();
        for (int m = 0; m < NWK; m++) { float* q = f + (size_t)m * (PLS / 4); for (int i = 0; i < 384; i++) q[i] = 1.f + 0.3f * sinf(0.7f * i + m);
            unsigned short* hw = (unsigned short*)(q + 384); for (int i = 0; i < 512; i++) hw[i] = f2h(0.5f * sinf(0.31f * i + m)); for (int i = 640; i < PLS / 4; i++) q[i] = 0.5f * cosf(0.017f * i + m); }
        for (int i = 0; i < 2048; i++) f[(size_t)NWK * (PLS / 4) + i] = 0.5f * sinf(0.37f * i); }
    auto streset = [&]() { for (int s = 0; s < 3; s++) { CK(cudaMemcpy(dset[s] + HCALL + (u64)NWK * MIXG, st0.data(), (size_t)NWK * STG, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dset[s] + HCALL + (u64)NWK * MIXG + (u64)NWK * STG + RTB + (u64)SHALL + XGN, cv0.data(), XCV, cudaMemcpyHostToDevice)); }
        CK(cudaMemcpy(dset[3] + HCALL + (u64)NWK * MIXA, F4 ? (const void*)kv0.data() : (const void*)st0.data(), KVB, cudaMemcpyHostToDevice));
        if (F8) CK(cudaMemcpy(dple + (u64)NWK * PLR, ps0.data(), ps0.size(), cudaMemcpyHostToDevice)); };
    static_assert((size_t)NWK * STG >= (size_t)KVB || F4, "st0");

    // bytes que o token precisa ler/escrever
    const double hcmix = (double)NWK * HCB;
    const double gdn_mix = (double)NWK * (GQK + GVZ + COLS8) + 32.0 * GBA + (double)NWK * STG, gdn_wr = (double)NWK * STG;
    const double att_mix = (double)NWK * (AQ + AKV + AG + COLS8) + (F4 ? (double)KVB + 2048.0 : NWK * 16.0 * 1024 + NWK * 64.0 * 256);
    const double moe = (double)RTB + (double)SHALL + (DNR ? (double)NWK * 32 * T23 + 8.0 * 128 * 4608 : (double)NWK * CHB), headw = (double)NHT * T14;
    const double frd = (F1 ? 81.0 * NWK * 512 + 30 * 768.0 : 0) + (F2 ? 30.0 * NWK * 128 * 28 : 0) + (F8 ? (double)NWK * PLR + 3 * 32768.0 + 65536.0 + 9 * 32768.0 + 8192.0 : 0);
    const double fwr = (F2 ? 30.0 * NWK * 128 * 12 : 0) + (F4 ? 10 * 2048.0 : 0) + (F8 ? 9 * 32768.0 : 0);
    const double rd = 30 * (2 * hcmix + gdn_mix + moe) + 10 * (2 * hcmix + att_mix + moe) + hcmix + headw + frd, wr = 30 * gdn_wr + fwr, by = rd + wr;
    printf("# bytes por token: %.1f MiB lidos + %.1f MiB escritos (minimo a 884 GB/s: %.3f ms). Camada GDN %.2f MiB, atencao %.2f MiB, cabeca %.1f MiB\n",
           rd / 1048576, wr / 1048576, by / 884e9 * 1e3, (2 * hcmix + gdn_mix + gdn_wr + moe) / 1048576, (2 * hcmix + att_mix + moe) / 1048576, (hcmix + headw) / 1048576);
    printf("# bytes por SM e por camada GDN (KB): dono HC %.1f x2, misturador %.1f (+%.1f escritos), MoE %.1f | shared %.1f | so router %.1f; cabeca %.0f\n",
           HCB / 1024.0, (GQK + GVZ + GBA + COLS8 + STG) / 1024.0, STG / 1024.0, (CHB + (SHW ? SHB2 : 0) + 3.13 * 8192) / 1024.0, (SHW ? 0 : SHB + 3.13 * 8192) / 1024.0, 3.13 * 8192 / 1024.0, headw / NSM / 1024);

    cudaEvent_t ea, eb2; cudaEventCreate(&ea); cudaEventCreate(&eb2);
    auto one = [&](int mode) -> double {
        Cfg C; for (int s = 0; s < 4; s++) C.set[s] = dset[s]; C.head = dhead; C.pool = dpool; C.pool2 = dpool2; C.acc = dacc; C.ctr0 = dctr; C.err = derr; C.tl = dtl; C.out = dout; C.mode = mode; C.scr = dscr; C.ple = dple; C.x8l = g_x8l;
        CK(cudaMemset(dctr, 0, 64));
        cudaEventRecord(ea);
        s6_run<<<NSM, NT, SMEM>>>(C);
        cudaEventRecord(eb2); CK(cudaEventSynchronize(eb2));
        float ms; cudaEventElapsedTime(&ms, ea, eb2);
        int he; CK(cudaMemcpy(&he, derr, 4, cudaMemcpyDeviceToHost));
        if (he) { printf("TIMEOUT na camada %d (modo %d)\n", he - 1, mode); CK(cudaMemset(derr, 0, 4)); return -1; }
        return ms;
    };
    auto outs = [&]() { std::vector<u32> v(NSM * 4); CK(cudaMemcpy(v.data(), dout, NSM * 16, cudaMemcpyDeviceToHost)); return v; };
    // referencia e conferencia: saida (argmax e xor dos logits por SM) identica entre execucoes e sob atrasos aleatorios
    streset(); if (one(0) < 0) return 1; const std::vector<u32> ref = outs();
    int arg = 0; { float bv = -3e38f; for (int s = 0; s < NSM; s++) { float v; memcpy(&v, &ref[s * 4], 4); if (v > bv) { bv = v; arg = (int)ref[s * 4 + 1]; } } }
    int bad = 0;
    for (int r = 0; r < 4; r++) { streset(); if (one(r & 1 ? M_PERT : 0) < 0) return 1; if (outs() != ref) bad++; }
    streset(); one(M_NOSYNC); const bool sens = outs() != ref;
    printf("# conferencia: argmax %d; 4 repeticoes (2 com atrasos aleatorios antes de cada arrive): %d divergentes; sem sincronia diverge: %s\n", arg, bad, sens ? "sim (o teste enxerga corrida)" : "NAO (teste cego)");
    printf("%-52s %9s %9s %8s %8s\n", "variante", "ms(best)", "ms(med)", "GB/s", "%884");
    auto row = [&](const char* nm, int mode) {
        std::vector<double> ts; for (int r = 0; r < 15; r++) { double t = one(mode); if (t < 0) return; ts.push_back(t); }
        std::sort(ts.begin(), ts.end()); const double b = ts[0], m = ts[ts.size() / 2];
        printf("%-52s %9.3f %9.3f %8.1f %7.1f%%\n", nm, b, m, by / (b * 1e-3) / 1e9, by / (b * 1e-3) / 884e9 * 100); fflush(stdout);
    };
    row("intermediario local + dependencias reais", 0);
    row("[piso] experts estaticos (incorreto)", M_NOSEL);
    row("[piso] sem sincronia (incorreto)", M_NOSYNC | M_NOSEL);
    row("[piso] so transporte, com sincronia", M_NOCOMP);
    row("[piso] so transporte, sem sincronia", M_NOCOMP | M_NOSYNC | M_NOSEL);

    if (X8 == 2) {   // erro do x em int8, camada por camada: so a camada L usa int8 (entradas identicas ate ali); compara y (misturador) e z (MoE) com o caminho f32
        std::vector<u32> a0((size_t)(NLAY + 1) * LW), a1(a0.size());
        g_x8l = -1; streset(); one(0); CK(cudaMemcpy(a0.data(), dacc, a0.size() * 4, cudaMemcpyDeviceToHost));
        double wr_[3] = {0, 0, 0}, wm_[3] = {0, 0, 0}, ar_[3] = {0, 0, 0}; int n_[3] = {0, 0, 0};
        for (int L = 0; L < NLAY; L++) {
            for (int k = 0; k < 2; k++) {
                g_x8l = L | (k ? 128 : 64); streset(); one(0); CK(cudaMemcpy(a1.data(), dacc, a1.size() * 4, cudaMemcpyDeviceToHost));
                const size_t o = (size_t)L * LW + (k ? OZ : OY); double se = 0, sr = 0, me = 0;
                for (int i = 0; i < 2048; i++) { const double r = (double)(int)a0[o + i] / 65536.0, e = (double)(int)a1[o + i] / 65536.0 - r; se += e * e; sr += r * r; me = std::max(me, fabs(e)); }
                const double rms = sqrt(se / (sr + 1e-30)), mx = me / sqrt(sr / 2048 + 1e-30); const int c = k ? 2 : (L & 3) == 3;
                wr_[c] = std::max(wr_[c], rms); wm_[c] = std::max(wm_[c], mx); ar_[c] += rms; n_[c]++;
            }
        }
        {   // qualidade da quantizacao do proprio x (a e f de cada camada, blocos de 32, d = amax/127)
            double worst = 0, avg = 0, wk_ = 0, ak_ = 0;
            for (int L = 0; L < NLAY; L++) for (int mix = 0; mix < 2; mix++) { const float* x = (const float*)&a0[(size_t)L * LW + OA + mix * 2048]; double se = 0, sx = 0, mx = 0;
                for (int b = 0; b < 64; b++) { float am = 0; for (int i = 0; i < 32; i++) am = std::max(am, fabsf(x[b * 32 + i])); const float d = am / 127.f;
                    for (int i = 0; i < 32; i++) { const float v = x[b * 32 + i], q = d ? roundf(v / d) * d : 0.f; se += (double)(v - q) * (v - q); sx += (double)v * v; mx = std::max(mx, (double)fabsf(v)); } }
                const double r = sqrt(se / (sx + 1e-30)), k = mx / sqrt(sx / 2048 + 1e-30); worst = std::max(worst, r); avg += r / (2 * NLAY); wk_ = std::max(wk_, k); ak_ += k / (2 * NLAY); }
            printf("# x sintetico (a, f): erro rms relativo da quantizacao int8 medio %.3e, pior %.3e; max|x| / rms medio %.1f, pior %.1f\n", avg, worst, ak_, wk_);
        }
        g_x8l = -1;
        static const char* nm_[3] = {"y do GDN (beta/alpha + ssm_out)", "y da atencao (q, k/v, gate, attn_out)", "z do MoE (so o shared muda)"};
        for (int c = 0; c < 3; c++) printf("# erro int8 x f32, %-38s: rms relativo medio %.3e, pior camada %.3e; max |erro| / rms %.3e\n", nm_[c], ar_[c] / n_[c], wr_[c], wm_[c]);
    }

    // linha do tempo: media sobre os 64 donos e sobre as camadas do tipo
    std::vector<u32> tlv((size_t)NSM * (NLAY + 1) * NST), tl1(tlv.size()); double tt = 1e9;
    for (int r = 0; r < 7; r++) { const double t = one(M_TL); if (t < 0) return 1; CK(cudaMemcpy(tl1.data(), dtl, tl1.size() * 4, cudaMemcpyDeviceToHost)); if (t < tt) { tt = t; tlv = tl1; } }
    auto T = [&](int s, int L, int i) { return (double)(int)(tlv[((size_t)s * (NLAY + 1) + L) * NST + i] - tlv[0]) * 1e-3; };
    static const int seq[23] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
    static const char* nmg[23] = {"espera E6 (z) [grade]", "combine + hc_down (smem) + RED li", "espera E1 [grade]", "lo + hc_up (smem) + a", "espera E2 [grade]", "difusao de a + imagens x",
        "linhas q/k (+beta/alpha)", "linhas v/z (+staging HC)", "espera q/k [grupo]", "estado S + regra delta", "colunas ssm_out", "espera rms [par] + RED y", "espera E4 (y) [grade]",
        "combine + hc_down (smem) + RED li", "espera E1' [grade]", "lo + hc_up (smem) + f", "espera E2' [grade]", "difusao de f + imagens x", "linhas do router", "staging HC seguinte",
        "espera E5 + top-k [grade]", "linhas gate/up do expert + h", "colunas down + RED z"};
    static const char* nma[23] = {0, 0, 0, 0, 0, 0, "linhas q + k/v novas", "linhas do gate (+staging HC)", "espera q [grupo] + kv [grade]", "norma q + scores K", "espera scores [grupo] + softmax + V", "colunas attn_out + RED y"};
    const bool gridw[23] = {1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0};
    printf("# linha do tempo (lancamento %.3f ms = %.1f%% de 884): us por etapa, media dos 64 SMs donos; nas esperas de grade: atraso do ultimo SM (skew) + barreira\n", tt, by / (tt * 1e-3) / 884e9 * 100);
    for (int ty = 0; ty < 2; ty++) {
        printf("# --- camada %s (ideal de DRAM %.2f us)\n# %-40s %8s %8s %8s\n", ty ? "de atencao" : "GDN", (ty ? 2 * hcmix + att_mix + moe : 2 * hcmix + gdn_mix + gdn_wr + moe) / 884e9 * 1e6, "etapa", "media", "skew", "barreira");
        double sw = 0, se = 0;
        for (int k = 0; k < 23; k++) {
            const int i = seq[k]; double m = 0, sk = 0, br = 0; int n = 0;
            for (int L = 1; L < NLAY; L++) if (((L & 3) == 3) == (ty == 1)) {
                double mp = 0, xp_ = -1e30, mc = 0;
                for (int s = 0; s < NWK; s++) { const double p = i ? T(s, L, i - 1) : T(s, L - 1, 22), c = T(s, L, i); mp += p / NWK; xp_ = std::max(xp_, p); mc += c / NWK; }
                m += mc - mp; sk += xp_ - mp; br += mc - xp_; n++;
            }
            m /= n; sk /= n; br /= n;
            const char* nm = ty && nma[k] ? nma[k] : nmg[k];
            if (gridw[k]) { printf("# %-40s %8.2f %8.2f %8.2f\n", nm, m, sk, br); se += m; } else { printf("# %-40s %8.2f\n", nm, m); if (strstr(nm, "espera")) se += m; else sw += m; }
        }
        printf("# %-40s %8.2f  (trabalho %.2f + esperas %.2f)\n", "soma/camada", sw + se, sw, se);
    }
    { double a = 0, b = 0; for (int L = 1; L < NLAY; L++) for (int s = 0; s < NWK; s++) { a += (T(s, L, 23) - T(s, L, 2)) / NWK / (NLAY - 1); b += (T(s, L, 3) - T(s, L, 23)) / NWK / (NLAY - 1); }
      printf("# dentro de 'lo + hc_up + a' (mistura 0): ler P do L2 + lo %.2f us; hc_up + a + escrita + arrive %.2f us\n", a, b); }
    {   // chegada em E5 (fim das linhas do router) e fim do staging, por classe de SM, relativo ao fim da difusao de f (media dos donos)
        double c18[3] = {0, 0, 0}, x18[3] = {0, 0, 0}, c19[3] = {0, 0, 0}, x19[3] = {0, 0, 0}, t20 = 0; const int cn[3] = {NWK, 16, NSM - NWK - 16};
        for (int L = 1; L < NLAY; L++) { double b = 0; for (int s = 0; s < NWK; s++) b += T(s, L, 17) / NWK;
            double m18[3] = {-1e30, -1e30, -1e30}, m19[3] = {-1e30, -1e30, -1e30};
            for (int s = 0; s < NSM; s++) { const int c = s < NWK ? 0 : s < NWK + 16 ? 1 : 2; const double a = T(s, L, 18) - b, d = T(s, L, 19) - b; c18[c] += a / cn[c] / (NLAY - 1); c19[c] += d / cn[c] / (NLAY - 1); m18[c] = std::max(m18[c], a); m19[c] = std::max(m19[c], d); if (!c) t20 += (T(s, L, 20) - b) / NWK / (NLAY - 1); }
            for (int c = 0; c < 3; c++) { x18[c] += m18[c] / (NLAY - 1); x19[c] += m19[c] / (NLAY - 1); } }
        printf("# E5, us depois da difusao de f, media/max por classe (donos | shared | sobra): router pronto %.2f/%.2f | %.2f/%.2f | %.2f/%.2f; staging ou linhas do shared emitidos %.2f/%.2f | %.2f/%.2f | %.2f/%.2f; top-k pronto (donos) %.2f\n",
               c18[0], x18[0], c18[1], x18[1], c18[2], x18[2], c19[0], x19[0], c19[1], x19[1], c19[2], x19[2], t20); }
    { double m5 = 0, m6 = 0; for (int s = 0; s < NSM; s++) { m5 += (T(s, NLAY, 5) - T(s, NLAY - 1, 22)) / NSM; m6 += (T(s, NLAY, 6) - T(s, NLAY, 5)) / NSM; }
      printf("# cabeca: janela HC %.2f us; linhas do output + argmax local %.2f us (ideal de DRAM %.2f)\n", m5, m6, headw / 884e9 * 1e6); }
    return 0;
}
