// S6 no modelo real (QR_MK=2): o motor "intermediario local" de tools/probe/s6_local.cu rodando o token do qwen4exp, um
// lancamento cooperativo de C.nsm blocos x 512 threads por token (82 na 3090; layout abaixo). Cada SM e dono de uma fatia do modelo de ponta a ponta:
// GEMV por LINHAS que produz o intermediario, a conta pequena e o GEMV por COLUNAS que o consome ficam no mesmo SM.
// Entre SMs so passam reducoes por red.global.add em acumuladores de ponto fixo e vetores pequenos difundidos.
//
// Layout por numero de SMs (C.nsm, um bloco por SM; s6.rs: `Layout`, testado para todo nsm de NSM_MIN a 512):
//  - NWK = 64 donos, FIXO: a fatia de cada dono vem do modelo, nao da GPU (residuo 2048 = 64 x 32; 16 cabecas q/k do
//    GDN x 4; 16 cabecas q da atencao x 4 = 2 cabecas kv x 32 SMs do flash-decoding; 8 experts x 8 SMs x 64 dims ffn;
//    640 linhas do indexer = 64 x 10). Os donos fazem o caminho critico inteiro (HC, misturador, experts) e leem a maior
//    parte dos bytes; mudar o numero deles e reparticionar tudo isso (fatias menores: um 2o nivel, nao um parametro).
//  - nsm - 64 auxiliares: o shared expert (512 dims = 16 blocos Q8_0 de 32) em NSH = min(16, nsm - 64) SMs, bloco b
//    no aux b % NSH (com 16 ou mais aux, um bloco cada: igual a 3090), em paralelo com os experts dos donos; com menos
//    de 16, os aux pegam ate ceil(16 / NSH) blocos e o shared vira o caminho critico do MoE (mais lento, mesma conta).
//  - router (257 linhas F32) e cabeca (output.weight) nos nsm SMs: as duas partes que escalam com a banda da placa.
//  - NSM_MIN = 65: pelo menos um aux para o shared expert, e o router adiantado na smem cabe na regiao do hc_down
//    (ceil(257 / nsm) <= 4 linhas de 8 KiB <= HCD). Abaixo disso o s6.rs volta ao CUDA graph.
//  Toda reducao entre SMs e por (bloco, linha) em ponto fixo: a saida nao depende de nsm.
// Donos (eb = sm < 64):
//  - HC: 32 elementos do residuo x 4 streams. hc_down por colunas (copia por colunas feita na carga, s6.rs), hc_up por
//    linhas (as 128 linhas e*4+s do SM sao 4 tiles contiguos do buffer permutado do caminho com graph).
//  - GDN: g = eb/4 (cabeca q/k), c = eb%4: linhas q/k [32c, 32c+32) da cabeca g, linhas v/z e estado S das 64 colunas
//    (c&1) da cabeca v h = g + 16 (c>>1), beta/alpha de h quando c e par, 64 colunas do ssm_out.
//  - atencao: 4 SMs por cabeca q: 64 linhas de q, 64 do gate, 16 linhas de k/v novas, scores das posicoes j = c (mod 4),
//    V das suas 64 dims, 64 colunas do attn_output. Densa como o caminho com graph (sem indexer); acima de MAXP
//    posicoes vai por flash-decoding por cabeca kv (`attn_gqa_part` / `attn_gqa_comb`): cada linha de K/V lida uma vez.
//  - MoE: 64 dims ffn de um expert escolhido (linhas gate/up IQ4_XS; down Q4_K lido NO LUGAR do layout por linhas do
//    gemv_fast: a copia por colunas custaria 6,4 GiB). Shared expert: 32 dims por SM (64..79).
//  - PLE (camada C.ple_il): 128 linhas do ple_key + 32 do ple_value por SM, uma troca de 13 escalares. O ple_embd vem das
//    16 linhas IQ4_NL cruas na memoria do host (C.prow), que o host copia do mmap com o kernel ja rodando (C.pflag).
// Os pesos por linhas sao os MESMOS buffers do caminho com graph (FastW); estado GDN, KV e historico da PLE tambem.
// Reducoes: s64 em ponto fixo 2^-32 (a conversao de um f32 e exata; soma inteira = mesma resposta em qualquer ordem de
// chegada). Conferencia: saida identica entre execucoes e com atrasos aleatorios antes de cada arrive (flag 4).
// x: f32 nas linhas/colunas Q8_0 e Q6_K, int8 por sub-bloco de 32 nos K-quants e no IQ4_XS (igual ao caminho com graph);
// flags 1 / 2 passam as linhas / colunas Q8_0 para int8 (dp4a).
// Compilado com -fmad=false (build.rs): nenhuma contracao implicita, os FMA dos lacos quentes sao explicitos (FMA). Assim
// a conta de uma coluna e uma funcao so do codigo-fonte, igual no passo de 1 token e em cada coluna do passo com T colunas.
#define KING_FMA
#include "gemv_fast.cuh"
#include "kvq4.cuh"

typedef unsigned long long u64;
typedef long long s64;
// Imagens (M-RoPE): os tokens do decode/verificacao sao sempre texto, e o texto depois de uma imagem gira na posicao
// `celula - g_rdel` (o host grava, Model::rope_sync). 0 sem imagem.
__device__ unsigned g_rdel;

#define NWK 64         // donos (fixo, veja o layout acima); o numero de SMs e C.nsm
#define NSM_MIN 65     // s6.rs: NSM_MIN
#define NSH 16         // blocos de 32 dims do shared expert (512 / 32)
#define NLAY 40
#define NWP 16
#define NT 512
#define NLG 6          // tiles Q5_K (q do GDN) adiantados em smem durante a espera de E1
#define NLA 16         // tiles Q8_0 (q da atencao) idem
#define MAXP 2048      // posicoes do softmax em registradores (s6.rs: S6_MAX_POS); acima disso, attn_gqa_*
#define GCH 64         // posicoes por rodada do flash-decoding (scores das 8 cabecas em smem; V da rodada em registradores)
#define GPART 260      // floats por parcial (m, z, -, -, o[256]); 2 cabecas kv x 32 SMs x 8 cabecas q (s6.rs: scr)
enum { T13 = 5632, T8 = 2176, T23 = 4352, T14 = 6720, TC8 = 1088, T12 = 4608 };   // bytes por tile (32 lanes)
enum { HCD = 33 * TC8, HCB = HCD + 4 * T14 };                                       // HC por SM e por mistura: 62784 B
// regiao por camada (words u32). [0, LZ) e zerada no inicio do token: acumuladores e contadores.
enum { OP = 0, OY = 4176, OZ = 8272, OG2 = 12368, OC = 12400, OCG = 12528, OCH = 12656, OCS = 12912, OPL = 13040, LZ = 13120,
       OA = 13120, OGQ = 17216, OLG = 21440, LW = 21728 };
enum { E1 = 0, E2 = 1, E4 = 4, E5 = 5, E6 = 6, EKV = 7 };   // contadores de grade: OC + 16 * (E + 2 * mix)
enum { NST = 24 };
enum { F_X8R = 1, F_X8C = 2, F_PERT = 4, F_ROT = 8, F_G16 = 256 };   // F_ROT: KV q4_0 com rotacao de Hadamard (s6_run*_q4); F_G16: estado S do GDN em f16 (QR_GDN16=1)
#define SMEM (HCB + 8192 + 8704 + 2720 + 1088 + 4608 + (NLAY + 1) * NST * 4 + 3200)
static_assert(SMEM == 95232, "smem (s6.rs: SMEM)");
#define TIMEOUT_CYC 600000000ll

// ponteiros por camada (a 40 e a cabeca). GDN / atencao dividem os campos do misturador.
struct LP {
    u64 hd[2], hu[2], hg[2];   // hc_down por colunas [sm][33 TC8]; hc_up por linhas; ganhos da norm [4][2048]
    u64 mw, mb, mo;            // GDN: qkvz, beta_alpha, ssm_out por colunas | atencao: q;k;v, -, attn_output por colunas | cabeca: output.weight
    u64 st, cst, cw, dt, sa, sn;   // GDN: S, estado da conv, pesos da conv, dt, ssm_a, ssm_norm | atencao: K, V, q_norm, k_norm
    u64 rt, sgu, sdn, egu, edn;    // router, shared gate;up (linhas), shared down (colunas), experts gate;up, experts down
    u64 pad[4];
};
static_assert(sizeof(LP) == 192, "LP");
struct Cfg {
    const LP* lp; u32* acc; u32* ctr0; int* err; float* R; float* logits; float* scr; float* dbg; u32* tl;
    const float* emb; const u8* pk; const u8* pv; const float* pnk; const float* pnq; const float* pnc; const float* pcw; float* phist;
    u32 pos, max_ctx, epoch, nht; int flags, ple_il; float eps, peps;
    int nsm;   // blocos da grade = SMs usados (s6.rs: Layout)
    // PLE pela area pinned (prow != 0): as 16 linhas IQ4_NL cruas (16 x 72 B) que o host copia do mmap DEPOIS de lancar
    // este kernel, enquanto a camada 0 roda; ele grava *pflag = pseq quando terminou. O bloco 0 le e dequantiza para emb e
    // grava err[3] = pseq; os outros esperam por isso. Com prow == 0 o ple_embd vem de emb, escrito pelo host.
    u32 pseq; const u8* prow; const u32* pflag;
    // Verificacao de NC colunas (s6_runN, docs/mtp-plan.md): sx = scratch das colunas j >= 1 (k/v novos [NC - 1][1024],
    // scores [NC - 1][16][MAXP]); no caminho longo, um scr inteiro por coluna j >= 1 em sx + (j - 1) zs (floats)
    float* sx; int zs;
    // pendentes da verificacao (s6_commit): o s6_runN deixa o estado (S e conv do GDN, historico da PLE) depois da coluna 0
    // e guarda aqui as entradas das colunas 1 .. NC - 1; o s6_commit aplica as aceitas. Layout: PD_CONV / PD_BD / PD_PLE.
    float* pend;
};
static_assert(sizeof(Cfg) == 216, "Cfg (s6.rs)");
enum { PD_NC = 8 };   // colunas por verificacao (s6.rs: NCMAX)
// floats: entradas da conv do GDN [NLAY][PD_NC][8192], beta / decaimento [NLAY][PD_NC][32 cabecas][2], nrm da PLE [PD_NC][8192]
#define PD_CONV(L, j) ((size_t)((L) * PD_NC + (j)) * 8192)
#define PD_BD(L, j) ((size_t)NLAY * PD_NC * 8192 + (size_t)((L) * PD_NC + (j)) * 64)
#define PD_PLE(j) ((size_t)NLAY * PD_NC * (8192 + 64) + (size_t)(j) * 8192)
#define PD_LEN ((size_t)NLAY * PD_NC * (8192 + 64) + (size_t)PD_NC * 8192)
// valores do IQ4_NL (king-quant: KVALUES_IQ4NL)
__device__ __constant__ signed char KV_NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ u32 ld_acq_sys(const u32* p) { u32 v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void red_reln(u32* p, u32 v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_s64(u64* p, s64 v) { asm volatile("red.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ void red_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// ponto fixo: fx = 2^-32 (saidas de GEMV), fq = 2^-20 (somas de quadrados / produtos internos). NaN vira o limite negativo.
__device__ __forceinline__ s64 fx(float v) { return __float2ll_rn(fminf(fmaxf(v, -1e8f), 1e8f) * 4294967296.f); }
__device__ __forceinline__ float unfx(u64 v) { return (float)(s64)v * (1.f / 4294967296.f); }
__device__ __forceinline__ s64 fq(float v) { return __float2ll_rn(fminf(fmaxf(v, -1e12f), 1e12f) * 1048576.f); }
__device__ __forceinline__ float unfq(u64 v) { return (float)(s64)v * (1.f / 1048576.f); }
__device__ __forceinline__ float sig(float v) { return 1.f / (1.f + __expf(-v)); }
__device__ __forceinline__ float silu(float v) { return v * sig(v); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float dot44(float4 a, float4 b) { return FMA(a.w, b.w, FMA(a.z, b.z, FMA(a.y, b.y, a.x * b.x))); }
// Estado S do GDN: uma coluna = 128 elementos = 32 lanes x 4; f32 (float4) ou, com F_G16, f16 (4 halves = uint2). A conta
// segue em f32; so o armazenamento muda (f32 -> f16 arredonda ao mais proximo). `i` indexa grupos de 4 elementos.
__device__ __forceinline__ float4 ld_s4(const void* p, size_t i, bool g16) {
    if (!g16) return __ldcs((const float4*)p + i);
    const uint2 u = __ldcs((const uint2*)p + i);
    const float2 a = __half22float2(*(const __half2*)&u.x), b = __half22float2(*(const __half2*)&u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st_s4(void* p, size_t i, float4 v, bool g16) {
    if (!g16) { ((float4*)p)[i] = v; return; }
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    ((uint2*)p)[i] = make_uint2(*(const u32*)&a, *(const u32*)&b);
}
// S arredondado a f16 e de volta (o que o passo T = 1 le no token seguinte): a verificacao de varias colunas e o
// s6_commit arredondam S a cada coluna, para que a cadeia saia bit a bit igual a do T = 1 tambem com F_G16.
__device__ __forceinline__ float4 rn_s4(float4 v) {
    const float2 a = __half22float2(__floats2half2_rn(v.x, v.y)), b = __half22float2(__floats2half2_rn(v.z, v.w));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float bf(u32 w) { return __uint_as_float(w << 16); }
// 8 BF16 de v (uint4) contra a, b: a soma de 8 produtos em cadeia de FMA
__device__ __forceinline__ float bf8(uint4 v, float4 a, float4 b) {
    return FMA(bf(v.w >> 16), b.w, FMA(bf(v.w & 0xffffu), b.z, FMA(bf(v.z >> 16), b.y, FMA(bf(v.z & 0xffffu), b.x,
           FMA(bf(v.y >> 16), a.w, FMA(bf(v.y & 0xffffu), a.z, FMA(bf(v.x >> 16), a.y, bf(v.x & 0xffffu) * a.x)))))));
}
// k[0..8) . (a, b)
__device__ __forceinline__ float dot8(const float* k, float4 a, float4 b) {
    return FMA(k[7], b.w, FMA(k[6], b.z, FMA(k[5], b.y, FMA(k[4], b.x, FMA(k[3], a.w, FMA(k[2], a.z, FMA(k[1], a.y, k[0] * a.x)))))));
}
__device__ __forceinline__ float h2f(float v) { return __half2float(__float2half(v)); }

// GEMV por linhas sobre nt tiles (layout do gemv_fast); o warp wid faz os grupos wid, wid + 16, ...; out[linha na fatia].
//  G: tiles na memoria global (senao smem). I8: x em int8 (imagem com as escalas depois das unidades).
template <int TY, bool I8, bool G, bool XI = false>   // XI (TY 8, U = 32): x int8 no layout do xi8 (unidade de 64 = 1/4 da de 256)
__device__ __forceinline__ void rows(const u8* w, int nt, int U, const void* x, float* out, int wid, int lane) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL), UEL = Fm::UEL, PAD = Fm::PAD;
    constexpr int NSB = UEL / 32 > 0 ? UEL / 32 : 1, DS = 2 * NSB + 1;
    constexpr int TPB = TY == 0 ? 16 : TY == 8 ? 2 : 1;
    const int lgU = 31 - __clz(U), lgt = U >= 32 ? lgU - 5 : 0, tpj = 1 << lgt, span = U >= 32 ? 32 : U;
    const int ng = nt >> lgt, nk = wid < ng ? ((ng - wid + NWP - 1) / NWP) << lgt : 0;
    float acc = 0.f;
    for (int k = 0; k < nk; k += TPB) {
        u32 c[TPB][NW], ta[TPB], tb[TPB];
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            ta[b] = 0; tb[b] = 0;
#pragma unroll
            for (int i = 0; i < NW; i++) c[b][i] = 0;
            const int kk = k + b;
            if (kk < nk) {
                const u8* tp = w + (size_t)(((wid + NWP * (kk >> lgt)) << lgt) + (kk & (tpj - 1))) * TB;
#pragma unroll
                for (int i = 0; i < NCH; i++) { const uint4* p = (const uint4*)(tp + i * 512) + lane; const uint4 v = G ? __ldcs(p) : *p; c[b][4 * i] = v.x; c[b][4 * i + 1] = v.y; c[b][4 * i + 2] = v.z; c[b][4 * i + 3] = v.w; }
                const u8* tq = tp + NCH * 512;
                if (TL == 2) { const unsigned short* p = (const unsigned short*)tq + lane; ta[b] = G ? __ldcs(p) : *p; }
                if (TL == 4) { const u32* p = (const u32*)tq + lane; ta[b] = G ? __ldcs(p) : *p; }
                if (TL == 8) { const uint2* p = (const uint2*)tq + lane; const uint2 v = G ? __ldcs(p) : *p; ta[b] = v.x; tb[b] = v.y; }
            }
        }
#pragma unroll
        for (int b = 0; b < TPB; b++) {
            const int kk = k + b;
            if (kk >= nk) break;
            const int grp = wid + NWP * (kk >> lgt), it = kk & (tpj - 1), uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
            if (I8 && XI) acc += unit_dot8<TY>(c[b], ta[b], tb[b], (const int*)((const char*)x + (uu >> 2) * 272 + (uu & 3) * 64), (const float*)x + 544 + (uu >> 2) * 17 + (uu & 3) * 4);
            else if (I8) acc += unit_dot8<TY>(c[b], ta[b], tb[b], (const int*)((const char*)x + uu * (UEL + 16)), (const float*)x + (U * (UEL + 16) + 3) / 4 + uu * DS);
            else acc += unit_dot<TY>(c[b], ta[b], tb[b], (const float*)x + uu * (UEL + PAD), (const float*)x);
            if (it == tpj - 1) {
                for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                const int row = U >= 32 ? grp : (grp << (5 - lgU)) + (lane >> lgU);
                if ((lane & (span - 1)) == 0) out[row] = acc;
                acc = 0.f;
            }
        }
    }
}
// gate e up IQ4_XS da fatia de um expert (16 tiles de 4 linhas cada, um tile de cada por warp; x int8 com U = 8): as duas
//  cargas saem juntas e a conta do gate corre enquanto o up chega. Com rows<23> uma depois da outra eram duas idas a DRAM em
//  serie, cada uma seguida da conta parada. Mesma conta e mesma ordem de soma do rows<23, true, true>; out[0, 64) = gate, [64, 128) = up.
__device__ __forceinline__ void gu23(const u8* wg, const u8* wu, const void* x, float* out, int wid, int lane) {
    constexpr int TB = T23, U = 8, UEL = 256, DS = 17;
    u32 c[2][32]; uint2 t[2];
#pragma unroll
    for (int b = 0; b < 2; b++) {
        const u8* tp = (b ? wu : wg) + (size_t)wid * TB;
#pragma unroll
        for (int i = 0; i < 8; i++) { const uint4 v = __ldcs((const uint4*)(tp + i * 512) + lane); c[b][4 * i] = v.x; c[b][4 * i + 1] = v.y; c[b][4 * i + 2] = v.z; c[b][4 * i + 3] = v.w; }
        t[b] = __ldcs((const uint2*)(tp + 8 * 512) + lane);
    }
    const int uu = lane & (U - 1);
    const int* xw = (const int*)((const char*)x + uu * (UEL + 16)); const float* ds = (const float*)x + (U * (UEL + 16) + 3) / 4 + uu * DS;
#pragma unroll
    for (int b = 0; b < 2; b++) {
        float acc = 0.f;
        acc += unit_dot8<23>(c[b], t[b].x, t[b].y, xw, ds);
        for (int o = U / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((lane & (U - 1)) == 0) out[64 * b + wid * 4 + (lane >> 3)] = acc;
    }
}
// 1/4 de bloco Q6_K (64 elementos: metade n, faixa cc) de uma linha de um tile em smem; mesma conta do unit_dot<14>
__device__ __forceinline__ float q6q(const u8* tile, int row, int p, const float* xu) {
    const int n = p >> 1, cc = p & 1;
    const u32* A_ = (const u32*)(tile + (4 * n + cc) * 512 + row * 16); const u32* B_ = (const u32*)(tile + (4 * n + 2 + cc) * 512 + row * 16);
    const u32* h_ = (const u32*)(tile + (8 + p) * 512 + row * 16); const u32* sc = (const u32*)(tile + 12 * 512 + row * 16);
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
        for (int k = 0; k < 4; k++) a[k] = dot4a(q[k], ld4(xu + 128 * n + 32 * k + 16 * cc + 4 * w), B0 + 32.f, a[k]);
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) acc = FMA(d * (float)sbyte(sc, 8 * n + cc + 2 * k), a[k], acc);
    return acc;
}
// q6q de NC colunas (x da coluna j em xu + j xs): o tile decodificado uma vez, as mesmas contas por coluna
// P: x no layout permutado LOP (grupos de 4 floats da metade n = 1 com o bit 1 trocado): as 4 quartas p de um warp leem
// bancos distintos (sem P, 128 n + 16 cc cai em 2 grupos de bancos). Mesmos valores, mesma conta.
#define LOP(i) ((i) ^ ((((i) >> 7) & 1) << 3))
template <int NC, bool P = false> __device__ __forceinline__ void q6qn(const u8* tile, int row, int p, const float* xu, int xs, float* out) {
    const int n = p >> 1, cc = p & 1;
    const u32* A_ = (const u32*)(tile + (4 * n + cc) * 512 + row * 16); const u32* B_ = (const u32*)(tile + (4 * n + 2 + cc) * 512 + row * 16);
    const u32* h_ = (const u32*)(tile + (8 + p) * 512 + row * 16); const u32* sc = (const u32*)(tile + 12 * 512 + row * 16);
    const float d = hlo(*(const unsigned short*)(tile + 13 * 512 + row * 2));
    float a[NC][4];
#pragma unroll
    for (int j = 0; j < NC; j++)
#pragma unroll
        for (int k = 0; k < 4; k++) a[j][k] = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        const u32 A = A_[w], Bq = B_[w], h = h_[w];
        u32 q[4];
        q[0] = (A & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
        q[1] = (Bq & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
        q[2] = ((A >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
        q[3] = ((Bq >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
#pragma unroll
        for (int j = 0; j < NC; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) a[j][k] = dot4a(q[k], ld4(xu + j * xs + (P ? LOP(128 * n + 32 * k + 16 * cc + 4 * w) : 128 * n + 32 * k + 16 * cc + 4 * w)), B0 + 32.f, a[j][k]);
    }
#pragma unroll
    for (int j = 0; j < NC; j++) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) acc = FMA(d * (float)sbyte(sc, 8 * n + cc + 2 * k), a[j][k], acc);
        out[j] = acc;
    }
}
// GEMV por colunas, um bloco Q8_0 (32 colunas) por linha: tile = 32 linhas x [16 B | 16 B | f16 d]; x = 32 f32 locais
template <bool G> __device__ __forceinline__ float c8dot(const u8* tp, int lane, const float* x) {
    const uint4* pa = (const uint4*)tp + lane; const uint4* pb = (const uint4*)(tp + 512) + lane; const unsigned short* ps = (const unsigned short*)(tp + 1024) + lane;
    const uint4 a = G ? __ldcs(pa) : *pa, b = G ? __ldcs(pb) : *pb; const u32 s = G ? __ldcs(ps) : *ps;
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) acc = dot4a(c[i] ^ 0x80808080u, ld4(x + 4 * i), B0 + 128.f, acc);
    return hlo(s) * acc;
}
// c8dot com x em int8 (um bloco de 32, escala d): 8 dp4a
__device__ __forceinline__ float c8dot8(const u8* tp, int lane, const int* xq, float d) {
    const uint4 a = __ldcs((const uint4*)tp + lane), b = __ldcs((const uint4*)(tp + 512) + lane); const u32 s = __ldcs((const unsigned short*)(tp + 1024) + lane);
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) acc = __dp4a((int)c[i], xq[i], acc);
    return hlo(s) * d * (float)acc;
}
// 64 colunas (par de sub-blocos j da unidade u) de uma linha Q4_K lida no lugar do tile por linhas do gemv_fast:
//  slot = linha * 2 + u; chunk 0 = cabecalho (d, dmin, 12 B de escalas), chunks 1 + 2j e 2 + 2j = 32 B de nibbles.
//  xq = 64 int8 locais; ds = {d0, d0 * soma0, d1, d1 * soma1}. As linhas sao lidas por 2 a 8 SMs: __ldcg, nao streaming.
__device__ __forceinline__ float c4dot_r(const u8* tile, int slot, int j, const int* xq, const float* ds) {
    const uint4 h = __ldcg((const uint4*)tile + slot), a = __ldcg((const uint4*)(tile + (1 + 2 * j) * 512) + slot), b = __ldcg((const uint4*)(tile + (2 + 2 * j) * 512) + slot);
    const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; const u32 hw[4] = {h.x, h.y, h.z, h.w};
    int i1 = 0, i2 = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) { i1 = dp4a_us(c[w] & 0x0F0F0F0Fu, xq[w], i1); i2 = dp4a_us((c[w] >> 4) & 0x0F0F0F0Fu, xq[8 + w], i2); }
    float s1, m1, s2, m2; scale_min(2 * j, hw + 1, s1, m1); scale_min(2 * j + 1, hw + 1, s2, m2);
    const float d = hlo(h.x), mn = hhi(h.x);
    return FMA(d * s1 * ds[0], (float)i1, -(mn * m1 * ds[1])) + FMA(d * s2 * ds[2], (float)i2, -(mn * m2 * ds[3]));
}
// top-8 dos 256 logits com as reducoes de warp em chaves u32 monotonas (empate -> menor indice), com os valores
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
        if (lane == 0) { ids[rr] = (int)(mi & 255); vals[rr] = __uint_as_float((mk & 0x80000000u) ? (mk & 0x7fffffffu) : ~mk); }
#pragma unroll
        for (int i = 0; i < 8; i++) k[i] = (cand == mi && i == bi) ? 0u : k[i];
    }
}

// ---------------- PROTO MTP fase 0b: verificacao de NC colunas com tensor cores (mma.sync m16n8k32 int8)
// O peso e o operando A (16 linhas x 32 = um sub-bloco: uma escala por (linha, sub-bloco)), as NC colunas de x int8 sao o
// B (colunas >= NC zeradas). A soma inteira de cada (linha, coluna, sub-bloco) e exatamente a do dp4a; o epilogo em float
// repete a expressao e a ordem do unit_dot8 / c4dot_r, e a soma das unidades segue a arvore de shuffles do rows: a coluna 0
// sai igual ao s6_run bit a bit. A ordem de k dentro do mma e livre (soma inteira): a thread t (= lane & 3) entra com a
// word wq = {0, 2, 1, 3}[t] do plano, e o B le os mesmos elementos de x.
__device__ __forceinline__ void mma_ss(int (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_us(int (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {   // pesos sem sinal
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
// Par de unidades (u, u + 1) de uma linha: as 4 threads da linha leem o setor de 32 B (LDG.64, thread t em 8 t: u w0-1,
// u w2-3, u+1 w0-1, u+1 w2-3); um shfl deixa na thread t a word wq de cada unidade.
__device__ __forceinline__ void pairw(uint2 v, int t, u32& mu, u32& mv) {
    const u32 snd = t < 2 ? v.y : v.x, rcv = __shfl_xor_sync(0xffffffffu, snd, 2);
    mu = t < 2 ? v.x : rcv; mv = t < 2 ? rcv : v.y;
}
// soma de N valores na ordem da arvore de shuffles xor (N / 2 primeiro): a do rows / gu23 na lane 0
template <int N> __device__ __forceinline__ float bfly(const float* v) {
    if constexpr (N == 1) return v[0];
    else {
        float w[N / 2];
#pragma unroll
        for (int i = 0; i < N / 2; i++) w[i] = v[i] + v[i + N / 2];
        return bfly<N / 2>(w);
    }
}
// GEMV por linhas de NC colunas: rows<TY, true, true> com x int8 (TY 13 = Q5_K e 23 = IQ4_XS com U = 8; TY 8 = Q8_0 com
// U = 32, x no layout do xi8: os mesmos int8 e escalas do xq8), em grupos de 16 linhas; o grupo gi < nh vem de w0 + gi * 16 linhas, os outros de w1. WPG warps por grupo: o warp
// ws faz os pares de unidades P = ws + WPG m e soma as suas unidades na ordem da arvore; a ultima parte da arvore (2 WPG
// classes) passa pela smem em xch (512 NC floats). Saida: coluna 0 em out0[linha], coluna j >= 1 em outs[(j - 1) os + linha].
template <int TY, int NC, int WPG>
__device__ __noinline__ void rowsm(const u8* w0, const u8* w1, int nh, int ngrp, const u8* x, int zs, float* out0, float* outs, int os, float* xch,
                                  const u8* pf = nullptr, int pfb = 0) {
    constexpr int U = TY == 8 ? 32 : 8, TB = TY == 8 ? T8 : TY == 13 ? T13 : T23, GB = (U == 8 ? 4 : 16) * TB;
    constexpr int NPW = U / 2 / WPG, GPR = NWP / WPG, NCL = 2 * WPG;   // pares por warp, grupos por rodada, classes
    constexpr int XU = 272, XS = 544, XD = 17;   // imagem de x (layout do xi8): bytes/unidade de 256, escalas
    static_assert(NPW >= 1 && GPR * WPG == NWP && NC <= 8, "rowsm");
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wq = ((t & 1) << 1) | (t >> 1), ws = wid % WPG;
    const u8* xg = x + (g < NC ? g : 0) * zs;   // coluna do B desta thread (g >= NC: B zerado)
    for (int g0 = 0; g0 < ngrp; g0 += GPR) {
        const int gi = g0 + wid / WPG;
        if (gi < ngrp) {
            const u8* gb = gi < nh ? w0 + (size_t)gi * GB : w1 + (size_t)(gi - nh) * GB;
            float pu[NPW][2][4];   // parcial por (par, unidade do par, entrada c0..c3)
#pragma unroll
            for (int m = 0; m < NPW; m++) {
                const int u = 2 * (ws + WPG * m);
                const u8* tp[2]; int lb;   // tiles das linhas g e g + 8; lane do tile da unidade u
                if (U == 8) { tp[0] = gb + (g >> 2) * TB; tp[1] = gb + (2 + (g >> 2)) * TB; lb = (g & 3) * 8 + u; }
                else { tp[0] = gb + g * TB; tp[1] = gb + (g + 8) * TB; lb = u; }
#pragma unroll
                for (int e = 0; e < 2; e++)
#pragma unroll
                    for (int k = 0; k < 4; k++) pu[m][e][k] = 0.f;
                if constexpr (TY == 23) {
                    uint2 q[2][8]; uint4 hd[2];
#pragma unroll
                    for (int r = 0; r < 2; r++) {
#pragma unroll
                        for (int ib = 0; ib < 8; ib++) q[r][ib] = __ldcs((const uint2*)(tp[r] + ib * 512 + lb * 16) + t);
                        hd[r] = __ldcs((const uint4*)(tp[r] + 4096 + lb * 8));   // (t0, t1) de u e de u + 1
                    }
                    if (m == 0 && pf) for (int o = tid * 128; o < pfb; o += NT * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + o));   // depois das cargas
#pragma unroll
                    for (int ib = 0; ib < 8; ib++) {
                        u32 wu[2], wv[2];
#pragma unroll
                        for (int r = 0; r < 2; r++) pairw(q[r][ib], t, wu[r], wv[r]);
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const uint2 l0 = iq4_lut(e ? wv[0] : wu[0]), l1 = iq4_lut(e ? wv[1] : wu[1]);
                            const u8* xb = xg + (u + e) * XU + 32 * ib + 4 * wq;
                            int c[4];
                            mma_ss(c, l0.x ^ 0x80808080u, l1.x ^ 0x80808080u, l0.y ^ 0x80808080u, l1.y ^ 0x80808080u, g < NC ? *(const u32*)xb : 0u, g < NC ? *(const u32*)(xb + 16) : 0u);
                            float sr[2], dx[2];   // escala da linha (g, g + 8) e d_x das colunas 2t, 2t + 1: as contas do unit_dot8 uma vez
#pragma unroll
                            for (int r = 0; r < 2; r++) {
                                const uint4 h = hd[r]; const u32 t0 = e ? h.z : h.x, t1 = e ? h.w : h.y;
                                const int ls = (int)(((t1 >> (4 * ib)) & 0xF) | ((((t0 >> 16) >> (2 * ib)) & 3) << 4));
                                sr[r] = hlo(t0) * (float)(ls - 32);
                                const int col = 2 * t + r;
                                dx[r] = col < NC ? ((const float*)(x + col * zs) + XS + (u + e) * XD)[2 * ib] : 0.f;
                            }
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                if (2 * t + (k & 1) >= NC) continue;
                                pu[m][e][k] = FMA(sr[k >> 1] * dx[k & 1], (float)c[k], pu[m][e][k]);
                            }
                        }
                    }
                } else if constexpr (TY == 13) {
                    uint2 q[2][10]; uint4 hd[2][2];
#pragma unroll
                    for (int r = 0; r < 2; r++) {
#pragma unroll
                        for (int i = 0; i < 10; i++) q[r][i] = __ldcs((const uint2*)(tp[r] + (1 + i) * 512 + lb * 16) + t);   // qh h = 0, 1; ql
                        hd[r][0] = __ldcs((const uint4*)(tp[r] + lb * 16)); hd[r][1] = __ldcs((const uint4*)(tp[r] + lb * 16 + 16));
                    }
                    u32 wu[2][10], wv[2][10];
#pragma unroll
                    for (int r = 0; r < 2; r++)
#pragma unroll
                        for (int i = 0; i < 10; i++) pairw(q[r][i], t, wu[r][i], wv[r][i]);
#pragma unroll
                    for (int e = 0; e < 2; e++) {
#pragma unroll
                        for (int gg = 0; gg < 4; gg++) {
                            u32 lo[2][2], hi[2][2];   // [linha][metade h]
#pragma unroll
                            for (int r = 0; r < 2; r++)
#pragma unroll
                                for (int hh = 0; hh < 2; hh++) {
                                    const u32 A = e ? wv[r][2 + 2 * gg + hh] : wu[r][2 + 2 * gg + hh], Q = e ? wv[r][hh] : wu[r][hh];
                                    lo[r][hh] = (A & 0x0F0F0F0Fu) | (((Q >> (2 * gg)) & 0x01010101u) << 4);
                                    hi[r][hh] = ((A >> 4) & 0x0F0F0F0Fu) | (((Q >> (2 * gg + 1)) & 0x01010101u) << 4);
                                }
                            const u8* xb = xg + (u + e) * XU + 64 * gg + 4 * wq;
                            int cl[4], ch[4];
                            mma_us(cl, lo[0][0], lo[1][0], lo[0][1], lo[1][1], g < NC ? *(const u32*)xb : 0u, g < NC ? *(const u32*)(xb + 16) : 0u);
                            mma_us(ch, hi[0][0], hi[1][0], hi[0][1], hi[1][1], g < NC ? *(const u32*)(xb + 32) : 0u, g < NC ? *(const u32*)(xb + 48) : 0u);
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const int col = 2 * t + (k & 1);
                                if (col >= NC) continue;
                                const uint4 h = hd[k >> 1][e]; const u32 hw[3] = {h.y, h.z, h.w};
                                const float d = hlo(h.x), mn = hhi(h.x);
                                float s1, m1, s2, m2;
                                scale_min(2 * gg, hw, s1, m1);
                                scale_min(2 * gg + 1, hw, s2, m2);
                                const float* ds = (const float*)(x + col * zs) + XS + (u + e) * XD;
                                pu[m][e][k] += FMA(d * s1 * ds[4 * gg], (float)cl[k], -(mn * m1 * ds[4 * gg + 1]));
                                pu[m][e][k] += FMA(d * s2 * ds[4 * gg + 2], (float)ch[k], -(mn * m2 * ds[4 * gg + 3]));
                            }
                        }
                    }
                } else {   // TY 8: unidade = 2 blocos Q8_0 (planos 2b, 2b + 1), cauda = f16 d0 | d1
                    uint2 q[2][4], tl[2];
#pragma unroll
                    for (int r = 0; r < 2; r++) {
#pragma unroll
                        for (int i = 0; i < 4; i++) q[r][i] = __ldcs((const uint2*)(tp[r] + i * 512 + lb * 16) + t);
                        tl[r] = __ldcs((const uint2*)(tp[r] + 2048 + lb * 4));
                    }
#pragma unroll
                    for (int b = 0; b < 2; b++) {
                        u32 wu[2][2], wv[2][2];
#pragma unroll
                        for (int r = 0; r < 2; r++)
#pragma unroll
                            for (int i = 0; i < 2; i++) pairw(q[r][2 * b + i], t, wu[r][i], wv[r][i]);
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const int uu = u + e;   // unidade Q8_0 de 64 no layout do xi8: 4 por unidade de 256
                            const u8* xb = xg + (uu >> 2) * XU + (uu & 3) * 64 + 32 * b + 4 * wq;
                            int c[4];
                            if (e) mma_ss(c, wv[0][0], wv[1][0], wv[0][1], wv[1][1], g < NC ? *(const u32*)xb : 0u, g < NC ? *(const u32*)(xb + 16) : 0u);
                            else mma_ss(c, wu[0][0], wu[1][0], wu[0][1], wu[1][1], g < NC ? *(const u32*)xb : 0u, g < NC ? *(const u32*)(xb + 16) : 0u);
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const int col = 2 * t + (k & 1);
                                if (col >= NC) continue;
                                const u32 t0 = e ? tl[k >> 1].y : tl[k >> 1].x;
                                const float* ds = (const float*)(x + col * zs) + XS + (uu >> 2) * XD + (uu & 3) * 4;
                                pu[m][e][k] = FMA((b ? hhi(t0) : hlo(t0)) * ds[2 * b], (float)c[k], pu[m][e][k]);
                            }
                        }
                    }
                }
            }
            // classes 2 ws + e: unidades 2 ws + e + 2 WPG m, somadas na ordem da arvore; para a smem
            float* xw = xch + (size_t)((wid / WPG) * 16) * NC * NCL;
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int col = 2 * t + (k & 1), row = g + 8 * (k >> 1);
                    if (col >= NC) continue;
                    float v[NPW];
#pragma unroll
                    for (int m = 0; m < NPW; m++) v[m] = pu[m][e][k];
                    xw[(row * NC + col) * NCL + 2 * ws + e] = bfly<NPW>(v);
                }
        }
        __syncthreads();
        const int ng = ngrp - g0 < GPR ? ngrp - g0 : GPR;
        for (int i = tid; i < ng * 16 * NC; i += NT) {
            const int gl = i / (16 * NC), row = (i / NC) % 16, col = i % NC, rg = (g0 + gl) * 16 + row;
            const float v = bfly<NCL>(xch + (size_t)i * NCL);
            if (col == 0) out0[rg] = v; else outs[(col - 1) * os + rg] = v;
        }
        __syncthreads();
    }
}
// C8P (dois tiles Q8_0 por colunas, x f32) com NC colunas e o peso lido uma vez; coluna j: x + j * zsf
template <int NC>
__device__ __forceinline__ void c8pn(const u8* b_, int t, int lane, const float* xo, int zsf, float* v) {
    const u8* p0 = b_ + (size_t)(2 * t) * TC8; const u8* p1 = p0 + TC8;
    const uint4 a0 = __ldcs((const uint4*)p0 + lane), b0 = __ldcs((const uint4*)(p0 + 512) + lane), a1 = __ldcs((const uint4*)p1 + lane), b1 = __ldcs((const uint4*)(p1 + 512) + lane);
    const u32 s0 = __ldcs((const unsigned short*)(p0 + 1024) + lane), s1 = __ldcs((const unsigned short*)(p1 + 1024) + lane);
    const u32 c0[8] = {a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w}, c1[8] = {a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int j = 0; j < NC; j++) {
        const float* x = xo + j * zsf;
        float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) acc0 = dot4a(c0[i] ^ 0x80808080u, ld4(x + 4 * i), B0 + 128.f, acc0);
#pragma unroll
        for (int i = 0; i < 8; i++) acc1 = dot4a(c1[i] ^ 0x80808080u, ld4(x + 32 + 4 * i), B0 + 128.f, acc1);
        v[j] = hlo(s0) * acc0 + hlo(s1) * acc1;
    }
}

// Contexto longo (n > MAXP): flash-decoding por cabeca kv. No caminho curto cada linha de K/V e lida pelos 8 SMs das 8
// cabecas q que dividem a cabeca kv (8x o trafego L2 -> SM, que vira o gargalo acima de ~2k posicoes). Aqui os 32 SMs
// da cabeca kv (w = 4 (g & 7) + c) dividem as n posicoes em faixas contiguas; cada um le a sua faixa de K e V UMA vez e
// atende as 8 cabecas q, com softmax online em rodadas de GCH posicoes. A parcial de cada cabeca (m, z, o[256]) fica
// no L2 (part), e attn_gqa_comb junta as 32 do jeito que cada SM consome: a sua cabeca, as suas 64 dims.
// smem: q8 = xp [8][256]; x64: k novo [0,256), v novo [256,512), scores/probabilidades [GCH][8], m/z/escala/rms.
// Por rodada: V pedido primeiro (registradores), K e os scores, softmax online, P*V; o V chega enquanto os scores rodam.
// KQ (KV q4_0, kvq4.cuh): K16/V16 apontam os nibbles da cabeca kv (128 B por celula) e KS/VS as escalas (8 por celula);
// com rot o q das 8 cabecas e o V novo vao para a base rodada, igual ao que o SM escritor gravou.
template <bool KQ>
__device__ __noinline__ void attn_gqa_part(const float* GQ8, const float* qw, const __half* K16, const __half* V16, const float* VN,
                                           float* part, int n, int pos, int w, float* q8, float* x64, int tid, int wid, int lane,
                                           const __half* KS, const __half* VS, bool rot, const int* cl, int ncl, const float* QP = nullptr) {
    float *kn = x64, *vn = x64 + 256, *S = x64 + 512, *mz = x64 + 512 + 8 * GCH;   // mz: m[8] z[8] escala[8] rms[8]
    // QP: o q das 8 cabecas ja com norm, rope (e rotacao), da fase A da verificacao (qsa_nc / attn_nc_part): as mesmas contas
    if (QP) { for (int e = tid; e < 2048; e += NT) q8[e] = __ldcg(QP + e); }
    else for (int e = tid; e < 2048; e += NT) q8[e] = __ldcg(GQ8 + (e >> 8) * 264 + (e & 255));
    if (!KQ) { if (tid < 256) vn[tid] = h2f(__ldcg(VN + tid)); }
    else if (wid < 4) {   // V novo: 4 blocos de rotacao de 64, quantizado e de volta (= a celula do cache)
        float r[2] = {__ldcg(VN + wid * 64 + 2 * lane), __ldcg(VN + wid * 64 + 2 * lane + 1)};
        if (rot) fwht_warp<2>(r, lane);
        q4_warp<2>(r, lane, nullptr, nullptr);
        vn[wid * 64 + 2 * lane] = r[0]; vn[wid * 64 + 2 * lane + 1] = r[1];
    }
    if (tid < 8) { mz[tid] = -3e38f; mz[8 + tid] = 0.f; }
    __syncthreads();
    if (!QP) {
    if (wid < 8) { const float4 a = ld4(q8 + wid * 256 + lane * 8), b = ld4(q8 + wid * 256 + lane * 8 + 4); const float s = wsum(dot44(a, a) + dot44(b, b)); if (lane == 0) mz[24 + wid] = rsqrtf(s * (1.f / 256.f) + 1e-6f); }
    __syncthreads();
    for (int e = tid; e < 2048; e += NT) q8[e] *= mz[24 + (e >> 8)] * __ldcg(qw + (e & 255));   // rms_norm * ganho, como qn
    __syncthreads();
    if (tid < 256) {   // IMROPE de texto, igual ao caminho curto, nas 8 cabecas
        const int p = tid & 31; float* q = q8 + (tid >> 5) * 256; float sn, cs; sincosf((float)(pos - (int)g_rdel) * powf(1e7f, -(float)p * (1.f / 32.f)), &sn, &cs);
        const float q0 = q[p], q1 = q[p + 32]; q[p] = q0 * cs - q1 * sn; q[p + 32] = q0 * sn + q1 * cs;
    }
    __syncthreads();
    if (KQ && rot && wid < 8) {   // q da cabeca wid na base rodada (Hadamard 256)
        float r[8];
#pragma unroll
        for (int i = 0; i < 8; i++) r[i] = q8[wid * 256 + lane * 8 + i];
        fwht_warp<8>(r, lane);
#pragma unroll
        for (int i = 0; i < 8; i++) q8[wid * 256 + lane * 8 + i] = r[i];
    }
    if (KQ) __syncthreads();
    }
    const int qo = KQ ? 32 * (lane >> 2) + 4 * (lane & 3) : lane * 8;   // KQ: a lane tem os elementos qo + i e qo + 16 + i
    // QSA (cl): a faixa e a lista de celulas escolhidas deste SM (smem, ncl entradas); sem lista, as posicoes [j0, j1)
    const int per = (n + 31) >> 5, j0 = cl ? 0 : w * per, j1 = cl ? ncl : n < j0 + per ? n : j0 + per;
#define CELL(i_) (cl ? cl[i_] : (i_))
    const int d = tid & 255, hv = tid >> 8;   // P*V: 1 dim x 8 cabecas por thread; as duas metades do bloco dividem as posicoes
    const int hl = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);   // cabeca que a lane fecha na reducao
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int base = j0; base < j1; base += GCH) {
        const int cnt = j1 - base < GCH ? j1 - base : GCH;
        // V da rodada (posicoes hv, hv + 2, ...): pedido antes dos scores, chega durante eles. KQ: o warp cobre um bloco q4_0
        // (32 dims), entao a lane b traz escala e 16 B de nibbles da posicao hv + 2 b (difundidos no uso); f16: u = a dim d
        unsigned short u[GCH / 2];
        unsigned sq = 0u;
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);   // KQ: a lane b traz os 16 B do bloco (d >> 5) da posicao hv + 2 b (um pedido por warp)
        if (KQ) { const int jj = hv + 2 * lane, j = jj < cnt ? CELL(base + jj) : 0;
            if (jj < cnt && j != pos) { sq = __ldcs((const unsigned short*)VS + (size_t)j * 8 + (d >> 5)); vb = __ldcs((const uint4*)((const unsigned char*)V16 + (size_t)j * 128 + 16 * (d >> 5))); } }
        else {
#pragma unroll
            for (int b = 0; b < GCH / 2; b++) { const int jj = hv + 2 * b, j = jj < cnt ? CELL(base + jj) : 0;
                u[b] = jj < cnt && j != pos ? __ldcs((const unsigned short*)(V16 + (size_t)j * 256 + d)) : (unsigned short)0; } }
        {   // scores: warp por posicao (lane = 8 dims), as 8 cabecas de uma vez; GCH = 4 NWP: uma rodada
            uint4 v[4];
#pragma unroll
            for (int b = 0; b < 4; b++) { const int jj = wid + b * NWP, j = jj < cnt ? CELL(base + jj) : 0; const bool ok = jj < cnt && j != pos;
                if (KQ) v[b] = ok ? make_uint4(__ldcs((const unsigned*)((const unsigned char*)K16 + (size_t)j * 128) + lane), __ldcs((const unsigned short*)KS + (size_t)j * 8 + (lane >> 2)), 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
                else v[b] = ok ? __ldcs((const uint4*)(K16 + (size_t)j * 256) + lane) : make_uint4(0u, 0u, 0u, 0u); }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int jj = wid + b * NWP; if (jj >= cnt) break;
                float k[8];
                if (CELL(base + jj) == pos) { const float4 a = ld4(kn + qo), c = ld4(kn + qo + (KQ ? 16 : 4)); k[0] = a.x; k[1] = a.y; k[2] = a.z; k[3] = a.w; k[4] = c.x; k[5] = c.y; k[6] = c.z; k[7] = c.w; }
                else if (KQ) { const float dk = __half2float(__ushort_as_half((unsigned short)v[b].y));
#pragma unroll
                    for (int i = 0; i < 4; i++) { k[i] = dk * q4n(v[b].x, 8 * i); k[4 + i] = dk * q4n(v[b].x, 8 * i + 4); } }
                else { k[0] = hlo(v[b].x); k[1] = hhi(v[b].x); k[2] = hlo(v[b].y); k[3] = hhi(v[b].y); k[4] = hlo(v[b].z); k[5] = hhi(v[b].z); k[6] = hlo(v[b].w); k[7] = hhi(v[b].w); }
                float s8[8];
#pragma unroll
                for (int h = 0; h < 8; h++) { const float4 a = ld4(q8 + h * 256 + qo), c = ld4(q8 + h * 256 + qo + (KQ ? 16 : 4));
                    s8[h] = dot8(k, a, c); }
                // 8 somas de warp em 9 trocas: metade das cabecas por passo, depois as 4 lanes que sobram
                const bool u16 = lane & 16, u8 = lane & 8, u4 = lane & 4;
                float a4[4], a2[2];
#pragma unroll
                for (int i = 0; i < 4; i++) a4[i] = (u16 ? s8[i + 4] : s8[i]) + __shfl_xor_sync(0xffffffffu, u16 ? s8[i] : s8[i + 4], 16);
#pragma unroll
                for (int i = 0; i < 2; i++) a2[i] = (u8 ? a4[i + 2] : a4[i]) + __shfl_xor_sync(0xffffffffu, u8 ? a4[i] : a4[i + 2], 8);
                float a1 = (u4 ? a2[1] : a2[0]) + __shfl_xor_sync(0xffffffffu, u4 ? a2[0] : a2[1], 4);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 2); a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                if ((lane & 3) == 0) S[jj * 8 + hl] = a1 * 0.0625f;
            }
        }
        __syncthreads();
        if (wid < 8) {   // softmax online da cabeca wid: novo maximo, probabilidades no lugar, z e a escala do acumulado
            float mc = -3e38f;
            for (int jj = lane; jj < cnt; jj += 32) mc = fmaxf(mc, S[jj * 8 + wid]);
            for (int o = 16; o; o >>= 1) mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, o));
            const float mo = mz[wid], mn = fmaxf(mo, mc);
            float zs = 0.f;
            for (int jj = lane; jj < cnt; jj += 32) { const float p = __expf(S[jj * 8 + wid] - mn); S[jj * 8 + wid] = p; zs += p; }
            zs = wsum(zs);
            if (lane == 0) { const float f = __expf(mo - mn); mz[16 + wid] = f; mz[8 + wid] = mz[8 + wid] * f + zs; mz[wid] = mn; }
        }
        __syncthreads();
        { const float4 f0 = ld4(mz + 16), f1 = ld4(mz + 20);
          acc[0] *= f0.x; acc[1] *= f0.y; acc[2] *= f0.z; acc[3] *= f0.w; acc[4] *= f1.x; acc[5] *= f1.y; acc[6] *= f1.z; acc[7] *= f1.w; }
#pragma unroll
        for (int b = 0; b < GCH / 2; b++) {
            const int jj = hv + 2 * b; if (jj >= cnt) break;
            float vv;
            if (KQ) {   // o byte (d & 15) do bloco: palavra (d >> 2) & 3 da lane b
                const unsigned w0 = __shfl_sync(0xffffffffu, vb.x, b), w1 = __shfl_sync(0xffffffffu, vb.y, b), w2 = __shfl_sync(0xffffffffu, vb.z, b), w3 = __shfl_sync(0xffffffffu, vb.w, b);
                const unsigned ws = d & 8 ? (d & 4 ? w3 : w2) : (d & 4 ? w1 : w0);
                const float sv = __half2float(__ushort_as_half((unsigned short)__shfl_sync(0xffffffffu, sq, b)));
                vv = CELL(base + jj) == pos ? vn[d] : sv * q4n(ws, 8 * (d & 3) + (d & 16 ? 4 : 0));
            } else vv = CELL(base + jj) == pos ? vn[d] : __half2float(__ushort_as_half(u[b]));
            const float4 p0 = ld4(S + jj * 8), p1 = ld4(S + jj * 8 + 4);
            acc[0] = FMA(p0.x, vv, acc[0]); acc[1] = FMA(p0.y, vv, acc[1]); acc[2] = FMA(p0.z, vv, acc[2]); acc[3] = FMA(p0.w, vv, acc[3]);
            acc[4] = FMA(p1.x, vv, acc[4]); acc[5] = FMA(p1.y, vv, acc[5]); acc[6] = FMA(p1.z, vv, acc[6]); acc[7] = FMA(p1.w, vv, acc[7]);
        }
        __syncthreads();   // S e reusado na proxima rodada
    }
#undef CELL
    // as duas metades: a de cima passa pela smem (q8 ja nao e usado), a de baixo soma e grava a parcial
    if (hv) for (int h = 0; h < 8; h++) q8[h * 256 + d] = acc[h];
    __syncthreads();
    float* P = part + (size_t)w * 8 * GPART;
    if (!hv) for (int h = 0; h < 8; h++) P[h * GPART + 4 + d] = acc[h] + q8[h * 256 + d];
    if (tid < 8) { P[tid * GPART] = mz[tid]; P[tid * GPART + 1] = mz[8 + tid]; }
}
// As 32 parciais da cabeca hh nas dims [64c, 64c + 64): thread = (parcial w, 4 dims). Saida em pa[0, 64) (o resto zerado:
// o fim da atencao soma pa[w * 64 + d] sobre os 16 warps, como no caminho curto).
__device__ __noinline__ void attn_gqa_comb(const float* part, int hh, int c, float* buf, float* pa, float* bm, int tid, int wid, int lane) {
    const int w = tid >> 4, dq = (tid & 15) * 4;
    const float* P = part + ((size_t)w * 8 + hh) * GPART;
    const float mw = __ldcg(P), zw = __ldcg(P + 1); const float4 a = __ldcg((const float4*)(P + 4 + c * 64 + dq));
    float m = mw;
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) bm[wid] = m;
    __syncthreads();
    m = bm[0]; for (int i = 1; i < NWP; i++) m = fmaxf(m, bm[i]);
    const float f = __expf(mw - m);
    buf[w * 64 + dq] = f * a.x; buf[w * 64 + dq + 1] = f * a.y; buf[w * 64 + dq + 2] = f * a.z; buf[w * 64 + dq + 3] = f * a.w;
    if ((tid & 15) == 0) bm[16 + w] = f * zw;
    for (int i = 64 + tid; i < NWP * 64; i += NT) pa[i] = 0.f;
    __syncthreads();
    if (tid < 64) { float o = 0.f, z = 0.f; for (int i = 0; i < 32; i++) { o += buf[i * 64 + tid]; z += bm[16 + i]; } pa[tid] = o / z; }
}

// Espera de contador fora do kernel principal (mesma regra do poll de s6_run: erro com a camada, timeout).
__device__ __forceinline__ void poll_g(const u32* c, u32 target, int* err, int L) {
    const long long c0 = clock64(); int it = 0;
    while ((int)(ld_acq(c) - target) < 0) if ((++it & 255) == 0 && (*(volatile int*)err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(err, 0, 1 + L); break; }
}
// Fase D do MoE de NC colunas: itens (expert u da uniao, tile de 16 linhas do down Q4_K) em ordem expert-major; o SM faz
// os itens [i0, i1) (faixa contigua, < 128 itens: no maximo 2 experts) e o warp os itens i0 + wid + 16 k. Um item le o tile
// inteiro (16 linhas x 512 dims, 4608 B, uma vez na grade) e faz as 8 fatias p de 64 dims (2 mma cada: as 2 metades do byte =
// os 2 sub-blocos do par). O float de cada (linha, fatia, coluna) e a expressao do c4dot_r; o s64 soma as 8 fatias e sai num
// red por (linha, coluna roteada) e item: a mesma soma inteira do s6_run.
// O peso do 1o item sai antes da barreira da fase G (bar, nbar: o h ainda nao esta pronto); o do item seguinte vai para a L2
// (prefetch) enquanto o atual e calculado. h em smem (hs): [u - u0][coluna][512 int8 | 16 x (d, d * soma) por sub-bloco de 32],
// lido de A_ + col CW + OA + 2048 + urk 640.
template <int NC>
__device__ __noinline__ void downd(const u8* edp, const int* ue, const int* um, const int* urk, int i0, int i1, u32* A_, u8* hs,
                                   const u32* bar, u32 nbar, int* err, int L) {
    constexpr size_t CW = (size_t)(NLAY + 1) * LW;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, u0 = i0 >> 7;
    uint4 hh[2][2]; uint2 nb[8][2];   // cabecalho [superbloco][linha g, g + 8]; nibbles [fatia][linha]
    auto tile_of = [&](int i) { return edp + (size_t)ue[i >> 7] * (128 * T12) + (size_t)(i & 127) * T12; };
    auto load = [&](int i) {
        const u8* tp = tile_of(i);
#pragma unroll
        for (int r = 0; r < 2; r++) {
#pragma unroll
            for (int uu = 0; uu < 2; uu++) hh[uu][r] = __ldcs((const uint4*)tp + (g + 8 * r) * 2 + uu);
#pragma unroll
            for (int p = 0; p < 8; p++) nb[p][r] = __ldcs((const uint2*)(tp + (1 + 2 * (p & 3) + (t >> 1)) * 512 + ((g + 8 * r) * 2 + (p >> 2)) * 16) + (t & 1));
        }
    };
    int i = i0 + wid;
    if (i < i1) load(i);
    if (tid == 0) for (int u = u0; u <= (i1 - 1) >> 7; u++) poll_g(bar + u, nbar, err, L);   // so os meus experts (contador por expert do G)
    __syncthreads();
    const int ne = ((i1 - 1) >> 7) - u0 + 1;   // <= 2 experts (i1 - i0 <= 128)
    for (int idx = tid; idx < ne * NC * 40; idx += NT) {   // h dos meus experts para a smem
        const int e = idx / (NC * 40), col = (idx / 40) % NC, w = idx % 40, uix = u0 + e;
        if ((um[uix] >> col) & 1) ((uint4*)(hs + (e * NC + col) * 640))[w] = __ldcg((const uint4*)((const u8*)(A_ + col * CW + OA + 2048) + urk[uix * NC + col] * 640) + w);
    }
    __syncthreads();
    for (; i < i1; i += NWP) {
        if (i + NWP < i1) { const u8* tq = tile_of(i + NWP); asm volatile("prefetch.global.L2 [%0];" :: "l"(tq + lane * 128)); if (lane < 4) asm volatile("prefetch.global.L2 [%0];" :: "l"(tq + (32 + lane) * 128)); }
        const int u = i >> 7, tile = i & 127, m = um[u];
        const u8* hb = hs + ((u - u0) * NC + (g < NC ? g : 0)) * 640; const bool bv = g < NC && ((m >> g) & 1);
        s64 a[4] = {0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < 8; p++) {
            const int* hw8 = (const int*)(hb + 64 * p); const int j = p & 3;
            const int b0l = bv ? hw8[2 * t] : 0, b1l = bv ? hw8[2 * t + 1] : 0, b0h = bv ? hw8[8 + 2 * t] : 0, b1h = bv ? hw8[9 + 2 * t] : 0;
            int cl[4], ch[4];
            const uint2 n0 = nb[p][0], n1 = nb[p][1];
            mma_us(cl, n0.x & 0x0F0F0F0Fu, n1.x & 0x0F0F0F0Fu, n0.y & 0x0F0F0F0Fu, n1.y & 0x0F0F0F0Fu, b0l, b1l);
            mma_us(ch, (n0.x >> 4) & 0x0F0F0F0Fu, (n1.x >> 4) & 0x0F0F0F0Fu, (n0.y >> 4) & 0x0F0F0F0Fu, (n1.y >> 4) & 0x0F0F0F0Fu, b0h, b1h);
            float k1[2], q1[2], k2[2], q2[2];   // d s1, mn m1, d s2, mn m2 da linha g / g + 8 (os fatores do c4dot_r, uma vez por linha)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const uint4 h = hh[p >> 2][r]; const u32 hw[4] = {h.x, h.y, h.z, h.w};
                float s1, m1, s2, m2; scale_min(2 * j, hw + 1, s1, m1); scale_min(2 * j + 1, hw + 1, s2, m2);
                const float d = hlo(h.x), mn = hhi(h.x);
                k1[r] = d * s1; q1[r] = mn * m1; k2[r] = d * s2; q2[r] = mn * m2;
            }
#pragma unroll
            for (int c2 = 0; c2 < 2; c2++) {
                const int col = 2 * t + c2;
                if (col >= NC || !((m >> col) & 1)) continue;
                const float4 ds = *(const float4*)(hs + ((u - u0) * NC + col) * 640 + 512 + 16 * p);
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const int e = 2 * r + c2;
                    const float fv = FMA(k1[r] * ds.x, (float)cl[e], -(q1[r] * ds.y)) + FMA(k2[r] * ds.z, (float)ch[e], -(q2[r] * ds.w));
                    a[e] += fx(fv);
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int col = 2 * t + (e & 1);
            if (col >= NC || !((m >> col) & 1)) continue;
            red_s64((u64*)(A_ + (size_t)col * CW + OZ) + tile * 16 + g + 8 * (e >> 1), a[e]);
        }
        if (i + NWP < i1) load(i + NWP);
    }
}
// ---------------- QSA: indexer (docs/qwen4exp-forward.md 3.5; llama.cpp qwen4exp.cpp build_qsa_sel)
// Por camada de atencao (LP.pad): [0] 640 linhas BF16 de 2048 (q_proj 512 ; k_proj 128), [1] q_norm[128] ; k_norm[128],
// [2] estado: anel f32 [4][128] com o k_raw das posicoes pos & 3 (arredondado a f16, como a celula do idx cache do
// llama.cpp) e depois os pooled f16 [pool][128] (norma + IMROPE na posicao do 1o membro), gravados quando o pool fecha.
// Abaixo de MAXP o s6_run nao muda: s6_idx / s6_idx_pool (abaixo) gravam o anel e os pools depois do lancamento, a
// partir do `a` de cada camada que fica em A_ + OA. No s6_run_long o SM 0 grava; os 64 SMs pontuam os pools em faixas,
// e cada SM escolhe o top-512 (radix select sobre as chaves no L2, empate -> menor indice) e monta a sua fatia da lista.
#define IXR 640          // linhas do indexer por camada
#define IXK 512          // pools escolhidos: top_k 2048 / kpool 4
#define SCR_IX (1024 + 16 * MAXP + 2 * 32 * 8 * GPART)   // scr: saida das 640 linhas (s6.rs: scr)
#define SCR_HG (SCR_IX + IXR)                          // scr: histograma dos 11 bits de cima das chaves, 2048 por camada de atencao
#define SCR_SC (SCR_HG + (NLAY / 4) * 2048)             // scr: chaves u32 dos pools (max_ctx / 4)
enum { F_QSA = 16 };
// linha BF16 de 2048 . x (f32 em smem), soma do warp
__device__ __forceinline__ float ix_row(const u8* rw, const float* x, int lane) {
    float acc = 0.f;
    for (int k = 0; k < 8; k += 4) {
        uint4 v4[4];
#pragma unroll
        for (int j = 0; j < 4; j++) v4[j] = __ldcs((const uint4*)(rw + (k + j) * 512) + lane);
#pragma unroll
        for (int j = 0; j < 4; j++) { const uint4 v = v4[j]; const float4 a = ld4(x + (k + j) * 256 + lane * 8), b = ld4(x + (k + j) * 256 + lane * 8 + 4);
            acc += bf8(v, a, b); }
    }
    return wsum(acc);
}
// rms_norm * w e IMROPE (n_rot 64: pares (p, p + 32), theta = p0 * 1e7^(-p/32)) de um vetor de 128 num warp: v[i] = x[lane + 32 i]
__device__ __forceinline__ void ix_norm_rope(float v[4], const float* w, int p0, int lane) {
    const float r = rsqrtf(wsum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) * (1.f / 128.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] *= r * __ldcg(w + lane + 32 * i);
    float sn, cs; sincosf((float)(p0 - (int)g_rdel) * powf(1e7f, -(float)lane * (1.f / 32.f)), &sn, &cs);
    const float a = v[0], b = v[1]; v[0] = a * cs - b * sn; v[1] = a * sn + b * cs;
}
// pooled de um pool fechado: media dos 4 k_raw (em ordem), norma, rope na posicao p0 do 1o membro
__device__ __forceinline__ void ix_pool(const float* const r[4], const float* kw, int p0, int lane, float v[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) { const int d = lane + 32 * i; v[i] = (((r[0][d] + r[1][d]) + r[2][d]) + r[3][d]) * 0.25f; }
    ix_norm_rope(v, kw, p0, lane);
}
// score[j] = sum_h max(0, q_h . pooled_j) / sqrt(128) dos pools da faixa `part` de `nparts`, como chave u32 (score >= 0:
// a ordem dos bits e a dos valores). O pool novo (newj) vem de pn (smem), ainda nao lido do cache. hl (smem, 2048 u32):
// conta os 11 bits de cima de cada chave (o histograma que a selecao junta dos 64 SMs).
__device__ __forceinline__ void ix_scores(const float* qi, const __half* PK, const float* pn, int nv, int newj, u32* SC, int part, int nparts, int wid, int lane, u32* hl) {
    const int per = (nv + nparts - 1) / nparts, j0 = part * per, j1 = nv < j0 + per ? nv : j0 + per;
    float q[4][4];
#pragma unroll
    for (int h = 0; h < 4; h++) { const float4 t = ld4(qi + h * 128 + 4 * lane); q[h][0] = t.x; q[h][1] = t.y; q[h][2] = t.z; q[h][3] = t.w; }
    for (int j = j0 + wid; j < j1; j += NWP) {
        float k[4];
        if (j == newj) { const float4 t = ld4(pn + 4 * lane); k[0] = t.x; k[1] = t.y; k[2] = t.z; k[3] = t.w; }
        else { const uint2 u = __ldcg((const uint2*)(PK + (size_t)j * 128) + lane); k[0] = hlo(u.x); k[1] = hhi(u.x); k[2] = hlo(u.y); k[3] = hhi(u.y); }
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) sc += fmaxf(wsum(k[0] * q[h][0] + k[1] * q[h][1] + k[2] * q[h][2] + k[3] * q[h][3]), 0.f);
        if (lane == 0) { const u32 key = __float_as_uint(sc * 0.08838834764831845f) & 0x7fffffffu; SC[j] = key; atomicAdd(hl + (key >> 21), 1u); }
    }
}
// somas exclusivas no bloco (NT threads): de baixo (prefixo) ou de cima (sufixo); tmp >= NWP ints
__device__ __forceinline__ int blk_scan_ex(int v, bool up, int* tmp, int wid, int lane) {
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = up ? __shfl_down_sync(0xffffffffu, x, o) : __shfl_up_sync(0xffffffffu, x, o); if (up ? lane + o < 32 : lane >= o) x += y; }
    if (lane == (up ? 0 : 31)) tmp[wid] = x;
    __syncthreads();
    int o2 = 0;
    for (int w = 0; w < NWP; w++) if (up ? w > wid : w < wid) o2 += tmp[w];
    __syncthreads();
    return x - v + o2;
}
// top-IXK das nv chaves (empate: menor indice) e a fatia [w * per, w * per + per) da lista de celulas: pools escolhidos
// em ordem de indice (4 celulas cada), depois a cauda 4 nv .. n - 1; per = ceil(ncell / 32). Devolve o tamanho da fatia.
// HG: histograma global dos 11 bits de cima (os 64 SMs no ix_scores) -> o bin b0 do limiar sem reler as chaves. Warp wid
// fica com os indices [b0w, b1w). Com c0 = HG[b0] <= capc, um passe pelas chaves conta as de bin > b0 da faixa do warp e
// guarda as do bin b0 em cand (smem: 21 bits de baixo | warp << 21); o resto do radix (8, 8, 5 bits; hs: 256 u32) e a
// contagem > / == limiar por faixa rodam so sobre elas. Com c0 > capc, os passes de 11 e 10 bits e a contagem releem as
// nv chaves (hist: 2048 u32). Depois, so o warp cujos pools caem na fatia relê a sua faixa e monta. tmp: 2 NWP + 3 + 32.
__device__ __forceinline__ int ix_select(const u32* SC, const u32* HG, int nv, int n, int w, u32* cand, int capc, u32* hs, u32* hist, int* tmp, int* cl, int tid, int wid, int lane) {
    const unsigned lt = (1u << lane) - 1u;
    const int cw = (nv + NWP * 32 - 1) / (NWP * 32) * 32, b0 = min(nv, wid * cw), b1 = min(nv, b0 + cw);
    int need = IXK, c0, gt = 0, eq = 0;
    u32 pre, pm = 0x7ffu << 21;
    {   // passo 0 pelo histograma global: 4 bins por thread
        const uint4 h = __ldcg((const uint4*)HG + tid); const u32 b4[4] = {h.x, h.y, h.z, h.w};
        const int loc = (int)(h.x + h.y + h.z + h.w);
        const int above = blk_scan_ex(loc, true, tmp, wid, lane);
        if (above < need && above + loc >= need) { int a = above;
            for (int i = 3; i >= 0; i--) { if (a + (int)b4[i] >= need) { tmp[2 * NWP] = 4 * tid + i; tmp[2 * NWP + 1] = need - a; tmp[2 * NWP + 2] = (int)b4[i]; break; } a += (int)b4[i]; } }
        if (tid < 2 * NWP) tmp[2 * NWP + 3 + tid] = 0;   // contagens > / == limiar das candidatas, por faixa
        __syncthreads();
        pre = (u32)tmp[2 * NWP] << 21; need = tmp[2 * NWP + 1]; c0 = tmp[2 * NWP + 2];
        __syncthreads();
    }
    if (c0 <= capc) {
        int* const ct = tmp + 2 * NWP + 3;
        if (tid == 0) tmp[2 * NWP + 2] = 0;
        __syncthreads();
        for (int jb = b0; jb < b1; jb += 128) {
            u32 k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { const int j = jb + 32 * i + lane; k[i] = j < b1 ? __ldcg(SC + j) : 0u; }
#pragma unroll
            for (int i = 0; i < 4; i++) { const bool v = jb + 32 * i + lane < b1, ok = v && (k[i] & pm) == pre;
                gt += __popc(__ballot_sync(0xffffffffu, v && (k[i] & pm) > pre));
                const unsigned m = __ballot_sync(0xffffffffu, ok);
                if (m) { int o = 0; if (lane == 0) o = atomicAdd(tmp + 2 * NWP + 2, __popc(m)); o = __shfl_sync(0xffffffffu, o, 0); if (ok) cand[o + __popc(m & lt)] = (k[i] & 0x1fffffu) | (u32)wid << 21; } }
        }
        __syncthreads();
        for (int ps = 0; ps < 3; ps++) {   // bits 20..13, 12..5, 4..0
            const int sh = ps == 0 ? 13 : ps == 1 ? 5 : 0, nb = ps == 2 ? 32 : 256;
            if (tid < 256) hs[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < c0; i += NT) { const u32 k = (cand[i] & 0x1fffffu) | (pre & 0xffe00000u); if ((k & pm) == pre) atomicAdd(hs + ((k >> sh) & (nb - 1)), 1u); }
            __syncthreads();
            const int loc = tid < nb ? (int)hs[tid] : 0;
            const int above = blk_scan_ex(loc, true, tmp, wid, lane);
            if (tid < nb && above < need && above + loc >= need) { tmp[2 * NWP] = tid; tmp[2 * NWP + 1] = need - above; }
            __syncthreads();
            pre |= (u32)tmp[2 * NWP] << sh; pm |= (u32)(nb - 1) << sh; need = tmp[2 * NWP + 1];
            __syncthreads();
        }
        for (int i = tid; i < c0; i += NT) { const u32 v = cand[i], k = (v & 0x1fffffu) | (pre & 0xffe00000u);
            if (k > pre) atomicAdd(ct + (v >> 21), 1); else if (k == pre) atomicAdd(ct + NWP + (v >> 21), 1); }
        __syncthreads();
        gt += ct[wid]; eq = ct[NWP + wid];
    } else {
        for (int ps = 1; ps < 3; ps++) {   // bits 20..10, 9..0 sobre as nv chaves
            const int sh = ps == 1 ? 10 : 0; const u32 nb = ps == 2 ? 1024u : 2048u;
            for (int i = tid; i < 2048; i += NT) hist[i] = 0u;
            __syncthreads();
            for (int j = tid; j < nv; j += NT) { const u32 k = __ldcg(SC + j); if ((k & pm) == pre) atomicAdd(hist + ((k >> sh) & (nb - 1)), 1u); }
            __syncthreads();
            u32 b4[4]; int loc = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) { b4[i] = hist[4 * tid + i]; loc += (int)b4[i]; }
            const int above = blk_scan_ex(loc, true, tmp, wid, lane);
            if (above < need && above + loc >= need) { int a = above;
                for (int i = 3; i >= 0; i--) { if (a + (int)b4[i] >= need) { tmp[2 * NWP] = 4 * tid + i; tmp[2 * NWP + 1] = need - a; break; } a += (int)b4[i]; } }
            __syncthreads();
            pre |= (u32)tmp[2 * NWP] << sh; pm |= (nb - 1) << sh; need = tmp[2 * NWP + 1];
            __syncthreads();
        }
        for (int jb = b0; jb < b1; jb += 128) {
            u32 k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { const int j = jb + 32 * i + lane; k[i] = j < b1 ? __ldcg(SC + j) : 0u; }
#pragma unroll
            for (int i = 0; i < 4; i++) { const bool v = jb + 32 * i + lane < b1;
                gt += __popc(__ballot_sync(0xffffffffu, v && k[i] > pre)); eq += __popc(__ballot_sync(0xffffffffu, v && k[i] == pre)); }
        }
    }
    // pre = a chave limiar; entram as > pre e as `need` primeiras == pre em ordem de indice
    if (lane == 0) { tmp[wid] = gt; tmp[NWP + wid] = eq; }
    __syncthreads();
    int gtb = 0, eqb = 0;
    for (int v = 0; v < wid; v++) { gtb += tmp[v]; eqb += tmp[NWP + v]; }
    const int ncell = 4 * IXK + (n - 4 * nv), per = (ncell + 31) >> 5, lo = w * per, hi = min(ncell, lo + per);
    int r = gtb + min(eqb, need);                             // posto do 1o pool escolhido do warp
    const int rend = r + gt + max(0, min(eq, need - eqb));
    if (r * 4 < hi && rend * 4 > lo) {                        // so o warp cujos pools caem na minha fatia remonta
        for (int jb = b0, e = eqb; jb < b1 && r * 4 < hi; jb += 128) {
            u32 k[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { const int j = jb + 32 * i + lane; k[i] = j < b1 ? __ldcg(SC + j) : 0u; }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int j = jb + 32 * i + lane;
                const unsigned mg = __ballot_sync(0xffffffffu, j < b1 && k[i] > pre), me = __ballot_sync(0xffffffffu, j < b1 && k[i] == pre);
                const bool s = (mg >> lane & 1u) || ((me >> lane & 1u) && e + __popc(me & lt) < need);
                const unsigned ms = __ballot_sync(0xffffffffu, s);
                if (s) { const int rr = r + __popc(ms & lt);
#pragma unroll
                    for (int m = 0; m < 4; m++) { const int ix = 4 * rr + m; if (ix >= lo && ix < hi) cl[ix - lo] = 4 * j + m; } }
                r += __popc(ms); e += __popc(me);
            }
        }
    }
    if (tid < n - 4 * nv) { const int ix = 4 * IXK + tid; if (ix >= lo && ix < hi) cl[ix - lo] = 4 * nv + tid; }
    __syncthreads();
    return max(0, hi - lo);
}
// Indexer da camada no s6_run_long, depois que as 640 linhas chegaram (contador OCH + 32): q das 4 cabecas, k_raw no anel,
// pool novo, scores nas faixas dos 64 SMs (contador OCH + 40) e a selecao. Devolve -1 (densa: nv <= IXK) ou o tamanho da
// fatia em cl. smem: x64[512, 1024) q, [1280, 1408) k_raw, [1408, 1536) pool novo, cl em [1600, 1672), tmp em [1700, 1767),
// hist de 256 em [1792, 2048); xp (o `a` ja foi consumido) e o histograma local dos scores, depois as chaves do bin do
// limiar (ou o histograma de 2048 da selecao pelo L2). x64[0, 512) (k e v novos) fica intacto.
__device__ __noinline__ int qsa_layer(const LP* lp, u32* A_, float* scr, int* err, int L, int n, int pos, int eb, int w, float* xp, float* x64) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float *qi = x64 + 512, *kr = x64 + 1280, *pn = x64 + 1408; int *cl = (int*)(x64 + 1600), *tmp = (int*)(x64 + 1700);
    if (tid == 0) poll_g(A_ + OCH + 32, NWK, err, L);
    __syncthreads();
    const float* IX = scr + SCR_IX; const float* nw = (const float*)__ldcg(&lp->pad[1]);
    float* ring = (float*)__ldcg(&lp->pad[2]); __half* PK = (__half*)(ring + 512);
    if (wid < 4) { float v[4];
#pragma unroll
        for (int i = 0; i < 4; i++) v[i] = __ldcg(IX + wid * 128 + lane + 32 * i);
        ix_norm_rope(v, nw, pos, lane);
#pragma unroll
        for (int i = 0; i < 4; i++) qi[wid * 128 + lane + 32 * i] = v[i]; }
    else if (wid == 4) for (int i = 0; i < 4; i++) kr[lane + 32 * i] = h2f(__ldcg(IX + 512 + lane + 32 * i));
    __syncthreads();
    const bool np = (pos & 3) == 3;
    if (wid == 4 && eb == 0) for (int i = 0; i < 4; i++) ring[(pos & 3) * 128 + lane + 32 * i] = kr[lane + 32 * i];
    if (np && wid == 5) { const float* const rr[4] = {ring + ((pos - 3) & 3) * 128, ring + ((pos - 2) & 3) * 128, ring + ((pos - 1) & 3) * 128, kr};
        float v[4]; ix_pool(rr, nw + 128, pos - 3, lane, v);
        for (int i = 0; i < 4; i++) { const __half hv = __float2half(v[i]); pn[lane + 32 * i] = __half2float(hv); if (eb == 0) PK[(size_t)(pos >> 2) * 128 + lane + 32 * i] = hv; } }
    __syncthreads();
    const int nv = n >> 2;
    if (nv <= IXK) return -1;
    u32 *SC = (u32*)(scr + SCR_SC), *HG = (u32*)(scr + SCR_HG) + (L >> 2) * 2048, *hl = (u32*)xp;
    for (int i = tid; i < 2048; i += NT) hl[i] = 0u;
    __syncthreads();
    ix_scores(qi, PK, pn, nv, np ? nv - 1 : -1, SC, eb, NWK, wid, lane, hl);
    __syncthreads();
    for (int i = tid; i < 2048; i += NT) { const u32 v = hl[i]; if (v) atomicAdd(HG + i, v); }   // HG zerado no inicio do token
    __syncthreads();
    if (tid == 0) { red_rel(A_ + OCH + 40); poll_g(A_ + OCH + 40, NWK, err, L); }
    __syncthreads();
    return ix_select(SC, HG, nv, n, w, (u32*)xp, 2048, (u32*)(x64 + 1792), (u32*)xp, tmp, cl, tid, wid, lane);
}

// Contexto longo inteiro numa chamada (um ponto de chamada em s6_run: cada um custa spill do estado vivo): espera o q das
// 8 cabecas do grupo (ocg: 8 contadores, 4 SMs cada), parciais, troca entre os 32 SMs da cabeca kv (ctr), junta.
template <bool KQ>
__device__ __noinline__ void attn_gqa(u32* A_, const LP* lp, float* scr, int* err, u32 max_ctx, int L, int n, int g, int c, float* xp, float* x64, float* bm, bool rot, bool qsa) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, kvh = g >> 3, hh = g & 7;
    void *KB = (void*)__ldcg(&lp->st), *VB = (void*)__ldcg(&lp->cst);
    const __half* K16 = KQ ? (const __half*)kv_nib(KB, max_ctx, kvh, 0) : (const __half*)KB + (size_t)kvh * max_ctx * 256;
    const __half* V16 = KQ ? (const __half*)kv_nib(VB, max_ctx, kvh, 0) : (const __half*)VB + (size_t)kvh * max_ctx * 256;
    const __half *KS = KQ ? kv_sc(KB, max_ctx, kvh, 0) : nullptr, *VS = KQ ? kv_sc(VB, max_ctx, kvh, 0) : nullptr;
    float* part = scr + 1024 + 16 * MAXP + (size_t)kvh * 32 * 8 * GPART;
    u32* ctr = A_ + OCH + kvh * 8;   // contador do GDN, livre nas camadas de atencao
    // QSA: a selecao vem antes (usa xp como histograma; o q8 das 8 cabecas so e montado depois, no attn_gqa_part)
    const int ncl = qsa ? qsa_layer(lp, A_, scr, err, L, n, n - 1, g * 4 + c, hh * 4 + c, xp, x64) : -1;
    if (tid == 0) for (int h8 = 0; h8 < 8; h8++) poll_g(A_ + OCG + (kvh * 8 + h8) * 8, 4, err, L);
    __syncthreads();
    attn_gqa_part<KQ>((const float*)(A_ + OGQ) + kvh * 8 * 264, (const float*)__ldcg(&lp->cw), K16, V16, scr + 512 + kvh * 256, part, n, n - 1, hh * 4 + c, xp, x64, tid, wid, lane, KS, VS, rot,
                      ncl >= 0 ? (const int*)(x64 + 1600) : nullptr, ncl);
    __syncthreads();
    if (tid == 0) { red_rel(ctr); poll_g(ctr, 32, err, L); }
    __syncthreads();
    attn_gqa_comb(part, hh, c, xp, x64 + 320, bm, tid, wid, lane);
}

// Atencao longa das NC colunas da verificacao numa chamada (a coluna j na posicao pos + j, n + j celulas). Cada coluna
// faz as mesmas contas do attn_gqa no passo T = 1 (mesmas funcoes, mesma particao das celulas entre os 32 SMs), mas as
// esperas e as barreiras sao uma vez para as NC colunas, nao uma por coluna:
//  - QSA: os pools que as colunas fecham saem de uma copia local do anel (o SM 0 so grava anel e PK depois da barreira);
//    os scores das NC colunas num passe pelo PK (cada pool lido uma vez, NC produtos); uma barreira de grade (OCH + 40 da
//    coluna 0); depois as NC selecoes (ix_select) em sequencia, listas em S + 5632 + 68 j.
//  - os q das 8 cabecas de cada coluna: as 8 NC esperas em paralelo (uma thread por contador);
//  - NC passes do attn_gqa_part (parciais no scr de cada coluna), uma barreira entre os 32 SMs da cabeca kv, NC juncoes.
// smem: q do indexer da coluna j em xp + 512 j (j < 4) / x64 + 512 (j - 4); anel local em x64 + 1536 (so antes dos q das
// colunas 4..7); pools novos em S + 6208 (2 x 128). Saida da coluna j (rotacao desfeita, vezes sig(gate)) em S + 5120 + 64 j.
template <int NC>
__device__ __noinline__ void qsa_nc(u32* A_, const LP* lp, float* scr0, float* sx, int zs, int* err, int L, int n, int g, int c, float* xp, float* x64, bool qsa, float* S) {
    constexpr size_t CW = (size_t)(NLAY + 1) * LW;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, hh = g & 7, eb = g * 4 + c, w = hh * 4 + c, pos = n - 1;
    auto SJ = [&](int j) { return j ? sx + (size_t)(j - 1) * zs : scr0; };
    int* cls = (int*)(S + 5632); float* PN = S + 6208;
    int* ncl = (int*)(S + 6464);
    if (tid < NC) ncl[tid] = -1;
    __syncthreads();
    if (qsa) {
        if (tid < NC) poll_g(A_ + tid * CW + OCH + 32, NWK, err, L);   // as 640 linhas do indexer de cada coluna
        __syncthreads();
        const float* nw = (const float*)__ldcg(&lp->pad[1]);
        float* ring = (float*)__ldcg(&lp->pad[2]); __half* PK = (__half*)(ring + 512);
        const int kb = pos >> 2, nvm = (n + NC - 1) >> 2;   // pools fechados antes do bloco; pools da ultima coluna
        auto QI = [&](int j) { return j < 4 ? xp + 512 * j : x64 + 512 * (j - 4); };
        auto qtask = [&](int t) {   // q da cabeca t & 3 da coluna t >> 2: rms_norm * w e IMROPE na posicao da coluna
            const int j = t >> 2, h = t & 3; const float* IX = SJ(j) + SCR_IX; float v[4];
#pragma unroll
            for (int i = 0; i < 4; i++) v[i] = __ldcg(IX + h * 128 + lane + 32 * i);
            ix_norm_rope(v, nw, pos + j, lane);
#pragma unroll
            for (int i = 0; i < 4; i++) QI(j)[h * 128 + lane + 32 * i] = v[i];
        };
        if (wid == 0) {   // pools que as colunas fecham, em ordem, sobre a copia do anel
            float* W = x64 + 1536;
            for (int i = lane; i < 512; i += 32) W[i] = __ldcg(ring + i);
            for (int j = 0; j < NC; j++) {
                const int p = pos + j; const float* IX = SJ(j) + SCR_IX;
#pragma unroll
                for (int i = 0; i < 4; i++) W[(p & 3) * 128 + lane + 32 * i] = h2f(__ldcg(IX + 512 + lane + 32 * i));
                __syncwarp();
                if ((p & 3) == 3) {
                    const float* const rr[4] = {W + ((p - 3) & 3) * 128, W + ((p - 2) & 3) * 128, W + ((p - 1) & 3) * 128, W + (p & 3) * 128};
                    float v[4]; ix_pool(rr, nw + 128, p - 3, lane, v);
#pragma unroll
                    for (int i = 0; i < 4; i++) PN[((p >> 2) - kb) * 128 + lane + 32 * i] = __half2float(__float2half(v[i]));
                }
                __syncwarp();
            }
        } else for (int t = wid - 1; t < 4 * (NC < 4 ? NC : 4); t += NWP - 1) qtask(t);
        __syncthreads();
        if constexpr (NC > 4) { for (int t = 16 + wid; t < 4 * NC; t += NWP) qtask(t); __syncthreads(); }
        {   // scores: os pools [0, nvm) em faixas pelos 64 SMs; o pool p entra na coluna j se p < nv_j
            const int per = (nvm + NWK - 1) / NWK, p0 = eb * per, p1 = nvm < p0 + per ? nvm : p0 + per;
            for (int p = p0 + wid; p < p1; p += NWP) {
                float k[4];
                if (p >= kb) { const float4 t = ld4(PN + (p - kb) * 128 + 4 * lane); k[0] = t.x; k[1] = t.y; k[2] = t.z; k[3] = t.w; }
                else { const uint2 u = __ldcg((const uint2*)(PK + (size_t)p * 128) + lane); k[0] = hlo(u.x); k[1] = hhi(u.x); k[2] = hlo(u.y); k[3] = hhi(u.y); }
#pragma unroll
                for (int j = 0; j < NC; j++) {
                    if (p >= ((n + j) >> 2)) continue;
                    const float* q = QI(j);
                    float sc = 0.f;
#pragma unroll
                    for (int h = 0; h < 4; h++) { const float4 t = ld4(q + h * 128 + 4 * lane); sc += fmaxf(wsum(k[0] * t.x + k[1] * t.y + k[2] * t.z + k[3] * t.w), 0.f); }
                    if (lane == 0) { const u32 key = __float_as_uint(sc * 0.08838834764831845f) & 0x7fffffffu; float* sj = SJ(j);
                        ((u32*)(sj + SCR_SC))[p] = key; atomicAdd((u32*)(sj + SCR_HG) + (L >> 2) * 2048 + (key >> 21), 1u); }
                }
            }
        }
        __syncthreads();
        if (tid == 0) { red_rel(A_ + OCH + 40); poll_g(A_ + OCH + 40, NWK, err, L); }
        __syncthreads();
        if (eb == 0) {   // o anel (a ultima coluna de cada entrada) e o PK dos pools novos, agora que ninguem mais le
            if (wid < NC && wid + 4 >= NC) { const int p = pos + wid; const float* IX = SJ(wid) + SCR_IX;
#pragma unroll
                for (int i = 0; i < 4; i++) ring[(p & 3) * 128 + lane + 32 * i] = h2f(__ldcg(IX + 512 + lane + 32 * i)); }
            for (int i = tid; i < (nvm - kb) * 128; i += NT) PK[(size_t)kb * 128 + i] = __float2half(PN[i]);
        }
#pragma unroll
        for (int j = 0; j < NC; j++) { const int nv = (n + j) >> 2; float* sj = SJ(j);
            if (nv > IXK) { const int r = ix_select((const u32*)(sj + SCR_SC), (const u32*)(sj + SCR_HG) + (L >> 2) * 2048, nv, n + j, w, (u32*)xp, 2048, (u32*)(x64 + 1792), (u32*)xp,
                                             (int*)(x64 + 1700), cls + 68 * j, tid, wid, lane); if (tid == 0) ncl[j] = r; } }
    }
    __syncthreads();
}
template <bool KQ, int NC>
__device__ __noinline__ void attn_nc_part(u32* A_, const LP* lp, float* scr0, float* sx, int zs, int* err, u32 max_ctx, int L, int n, int g, int c,
                                          float* xp, float* x64, float* bm, bool rot, float* S) {
    constexpr size_t CW = (size_t)(NLAY + 1) * LW;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, kvh = g >> 3, hh = g & 7, w = hh * 4 + c, pos = n - 1;
    auto SJ = [&](int j) { return j ? sx + (size_t)(j - 1) * zs : scr0; };
    const int* cls = (const int*)(S + 5632); const int* ncl = (const int*)(S + 6464);
    void *KB = (void*)__ldcg(&lp->st), *VB = (void*)__ldcg(&lp->cst);
    const __half* K16 = KQ ? (const __half*)kv_nib(KB, max_ctx, kvh, 0) : (const __half*)KB + (size_t)kvh * max_ctx * 256;
    const __half* V16 = KQ ? (const __half*)kv_nib(VB, max_ctx, kvh, 0) : (const __half*)VB + (size_t)kvh * max_ctx * 256;
    const __half *KS = KQ ? kv_sc(KB, max_ctx, kvh, 0) : nullptr, *VS = KQ ? kv_sc(VB, max_ctx, kvh, 0) : nullptr;
    if (tid < 8 * NC) poll_g(A_ + (tid >> 3) * CW + OCG + (kvh * 8 + (tid & 7)) * 8, 4, err, L);   // q das 8 cabecas de cada coluna
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < NC; j++) {
        if (tid < 256) x64[tid] = S[2048 + j * 256 + tid];   // k novo da coluna (o que o cache guarda)
        __syncthreads();
        attn_gqa_part<KQ>((const float*)(A_ + j * CW + OGQ) + kvh * 8 * 264, (const float*)__ldcg(&lp->cw), K16, V16, SJ(j) + 512 + kvh * 256,
                          SJ(j) + 1024 + 16 * MAXP + (size_t)kvh * 32 * 8 * GPART, n + j, pos + j, w, xp, x64, tid, wid, lane, KS, VS, rot,
                          ncl[j] >= 0 ? cls + 68 * j : nullptr, ncl[j], SJ(j) + 1024 + kvh * 8 * 256);
        __syncthreads();
    }
    if (tid == 0) { u32* ctr = A_ + OCH + kvh * 8; red_rel(ctr); poll_g(ctr, 32, err, L); }
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < NC; j++) {
        attn_gqa_comb(SJ(j) + 1024 + 16 * MAXP + (size_t)kvh * 32 * 8 * GPART, hh, c, xp, x64 + 320, bm, tid, wid, lane);
        const float* pa = x64 + 320;
        __syncthreads();
        if (rot) {   // desfaz a rotacao de V nas minhas 64 dims, como no passo T = 1
            if (tid < 64) { float o = 0.f; for (int v = 0; v < NWP; v++) o += pa[v * 64 + tid]; x64[tid] = o; }
            __syncthreads();
            if (wid == 0) { float r[2] = {x64[2 * lane], x64[2 * lane + 1]}; fwht_warp<2>(r, lane); x64[2 * lane] = r[0]; x64[2 * lane + 1] = r[1]; }
            __syncthreads();
            if (tid < 64) S[5120 + j * 64 + tid] = x64[tid] * sig(S[4608 + j * 64 + tid]);
        } else if (tid < 64) { float o = 0.f; for (int v = 0; v < NWP; v++) o += pa[v * 64 + tid]; S[5120 + j * 64 + tid] = o * sig(S[4608 + j * 64 + tid]); }
        __syncthreads();
    }
}

#include "head4.cuh"   // cabeca com triagem (F_SCR) e o s6_head

// O corpo e compilado duas vezes (s6_run / s6_run_long, abaixo): com LG = true a atencao vai por attn_gqa (n > MAXP).
// MoE de NC colunas (o trecho depois da espera de E5), fora do s6_body: os registradores dele nao entram na alocacao do
// corpo (no corpo, a fase G + D custava ~370 B a mais de spill no s6_run4 e ~5 % nos outros trechos).
template <int NC>
__device__ __noinline__ void moe_nc(const Cfg& C, const LP* lp, u32* A_, u8* hcb, float* xp, int L, int sm, int nsm, int nsh, bool sh, u32* tls) {
    constexpr size_t CW = (size_t)(NLAY + 1) * LW; constexpr int ZS = 2720;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, j = sm - NWK;
    u8* X = hcb + HCD;
    float* sxo = (float*)(hcb + HCB - 4096);
#define STN(i) do { if (tls && tid == 0) tls[L * NST + (i)] = (u32)gt(); } while (0)
    // top-8 de cada coluna (warp j) e a uniao dos experts. Duas fases nos nsm SMs, com uma barreira de grade entre elas:
    //  G: unidades (expert da uniao, meia fatia de 32 dims: 32 linhas de gate + 32 de up) em faixas contiguas e
    //     balanceadas (o shared down dos aux conta como uma unidade); o h de cada coluna roteada (int8 por sub-bloco
    //     de 32, a conta do s6_run) vai para a L2, em A_ + col CW + OA + 2048 (o x do router, ja consumido).
    //  D: o down em itens (expert, tile de 16 linhas) expert-major (downd): cada tile lido uma vez na grade.
    float* tb = (float*)hcb + 4096;   // tabelas depois da troca do rowsm (512 NC floats)
    int* mids = (int*)tb; float* mwts = tb + 64; int* ue = (int*)(tb + 128); int* um = (int*)(tb + 192); float* uw = tb + 256;
    int* nu = (int*)(tb + 768); int* urk = (int*)(tb + 832);   // urk: posicao do expert no top-8 da coluna (slot do h)
    if (wid < NC) {
        topk8r((const float*)(A_ + wid * CW + OLG), mids + wid * 8, mwts + wid * 8, lane); __syncwarp();
        if (lane < 8) { float* w = mwts + wid * 8; const float e = __expf(w[lane] - w[0]); float z = e; for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o); w[lane] = e / z; }
    }
    __syncthreads();
    if (wid == 0) {   // uniao: a entrada i (coluna i / 8) entra se nenhuma anterior tem o mesmo expert; 2 entradas por lane
        const int ne = NC * 8, e0 = lane < ne ? mids[lane] : -1, e1 = lane + 32 < ne ? mids[lane + 32] : -1;
        bool f0 = lane < ne, f1 = lane + 32 < ne;
        for (int i = 0; i < ne; i++) { const int ei = mids[i]; if (i < lane && ei == e0) f0 = false; if (i < lane + 32 && ei == e1) f1 = false; }
        const u32 b0 = __ballot_sync(0xffffffffu, f0), b1 = __ballot_sync(0xffffffffu, f1), lt = (1u << lane) - 1u;
#pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
            const int e = h2 ? e1 : e0;
            if (!(h2 ? f1 : f0)) continue;
            const int p = h2 ? __popc(b0) + __popc(b1 & lt) : __popc(b0 & lt); int m = 0;
            for (int jc = 0; jc < NC; jc++) { float wv = 0.f; int rk = 0; for (int q = 0; q < 8; q++) if (mids[jc * 8 + q] == e) { m |= 1 << jc; wv = mwts[jc * 8 + q]; rk = q; } uw[p * NC + jc] = wv; urk[p * NC + jc] = rk; }
            ue[p] = e; um[p] = m;
        }
        if (lane == 0) *nu = __popc(b0) + __popc(b1);
    }
    __syncthreads();
    STN(20);
    const int nun = *nu, V = 16 * nun + nsh, v0 = sm * V / nsm, v1 = (sm + 1) * V / nsm;
    const int shb = sm < NWK ? 0 : sm - NWK < nsh ? sm - NWK : nsh;   // aux com o shared expert antes de mim
    const int gs0 = v0 - shb, gs1 = v1 - shb - (sh ? 1 : 0);
    const u8* egp = (const u8*)__ldcg(&lp->egu); const u8* edp = (const u8*)__ldcg(&lp->edn);
    // a metade gate de uma unidade (8 tiles contiguos): o que vai para a L2 antes da vez dela
    auto gpf = [&](int gi) { return egp + (size_t)ue[gi >> 4] * (256 * T23) + (size_t)(8 * (gi & 15)) * T23; };
    if (gs0 < gs1) { const u8* pf = gpf(gs0); for (int o = tid * 128; o < 8 * T23; o += NT * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + o)); }
    if (sh) {   // down do shared expert: peso lido uma vez, NC produtos (a conta do c8dot na coluna 0)
        const u8* sd = (const u8*)__ldcg(&lp->sdn) + (size_t)j * (64 * TC8);
        float sg[NC];
#pragma unroll
        for (int jc = 0; jc < NC; jc++) sg[jc] = sig(__ldcg((const float*)(A_ + jc * CW + OLG) + 256));
        for (int t = wid; t < 64; t += NWP) {
            const u8* tp = sd + (size_t)t * TC8;
            const uint4 a = __ldcs((const uint4*)tp + lane), bb = __ldcs((const uint4*)(tp + 512) + lane); const u32 s = __ldcs((const unsigned short*)(tp + 1024) + lane);
            const u32 cc[8] = {a.x, a.y, a.z, a.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int jc = 0; jc < NC; jc++) {
                float af = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) af = dot4a(cc[i] ^ 0x80808080u, ld4(sxo + 32 * jc + 4 * i), B0 + 128.f, af);
                red_s64((u64*)(A_ + jc * CW + OZ) + t * 32 + lane, fx(sg[jc] * (hlo(s) * af)));
            }
        }
    }
    u32* ecn = A_ + CW + OCS;   // por expert da uniao (< 64; OCS da coluna 1, livre no MoE, zerado no token): unidades de G com o h na L2
    for (int gi = gs0; gi < gs1; gi++) {   // uma unidade por rowsm; a metade gate da seguinte vai para a L2 depois das cargas desta
        const int uix = gi >> 4, hs = gi & 15, m = um[uix];
        const u8* ew = egp + (size_t)ue[uix] * (256 * T23);
        rowsm<23, NC, 4>(ew + (size_t)(8 * hs) * T23, ew + (size_t)(128 + 8 * hs) * T23, 2, 4, X, ZS, xp, xp + 128, 128, (float*)hcb, gi + 1 < gs1 ? gpf(gi + 1) : nullptr, 8 * T23);
        if (tid < 32 * NC) {   // h das colunas que escolheram o expert, com o peso do router da coluna (a conta do s6_run)
            const int col = wid;
            if ((m >> col) & 1) {
                const float hv = silu(xp[col * 128 + lane]) * xp[col * 128 + 32 + lane] * uw[uix * NC + col];
                const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(hv)))), d = am / 127.f, id = d ? 1.f / d : 0.f;
                const int qv = (int)roundf(hv * id), qs = __reduce_add_sync(0xffffffffu, qv);
                signed char* hg = (signed char*)(A_ + col * CW + OA + 2048) + urk[uix * NC + col] * 640;
                hg[hs * 32 + lane] = (signed char)qv;
                if (lane == 0) { float* hd = (float*)(hg + 512) + 2 * hs; hd[0] = d; hd[1] = d * (float)qs; }
            }
        }
        if (gi + 1 == gs1 || ((gi + 1) >> 4) != uix) {   // ultima unidade minha deste expert: as minhas unidades dele no contador
            __syncthreads();
            if (tid == 0) red_reln(ecn + uix, (u32)(gi + 1 - (gs0 > (uix << 4) ? gs0 : (uix << 4))));
        }
    }
    STN(21);
    // D sem barreira de grade: cada SM espera so os experts dos seus itens (16 unidades de G cada, contador ecn)
    const int NI = 128 * nun, i0 = sm * NI / nsm, i1 = (sm + 1) * NI / nsm;
    __syncthreads();
    if (i0 < i1) downd<NC>(edp, ue, um, urk, i0, i1, A_, hcb, ecn, 16, C.err, L);   // a troca do rowsm, livre
#undef STN
}

// Duas instancias para o caminho curto nao pagar a alocacao de registradores do longo (+250 us/token medidos com um so).
// KQ: KV q4_0 (kvq4.cuh), mais duas (s6_run_q4 / s6_run_long_q4); a f16 compila como antes.
template <bool LG, bool KQ, int NC = 1>
__device__ __forceinline__ void s6_body(const Cfg& C) {
    extern __shared__ __align__(16) u8 smem[];
    u8* hcb = smem; float* xp = (float*)(smem + HCB); float* x64 = xp + 2048; u8* xi8 = (u8*)(x64 + 2176);
    float* lo = (float*)(xi8 + 2720); float* ms = lo + 272; u32* tls = (u32*)(ms + 1152); u8* xq8 = (u8*)(tls + (NLAY + 1) * NST);
    float *Rl = ms, *gate = ms + 128, *la = ms + 256, *qn = ms + 384, *orw = ms + 640, *xo = ms + 704, *hds = ms + 848, *sc = ms + 856, *wts = ms + 896, *bm = ms + 904;
    int* hq8 = (int*)(ms + 832); int* ids = (int*)(ms + 888);
    enum { RS = 0, WC = 4, RQ = 8, BE = 10, SQ = 12 };
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, eb = sm, nsm = C.nsm;
    if ((int)gridDim.x != nsm || nsm < NSM_MIN) { if (sm == 0 && tid == 0) atomicCAS(C.err, 0, -1); return; }   // uniforme: todos saem
    const int nsh = nsm - NWK < NSH ? nsm - NWK : NSH;   // aux com o shared expert: blocos sm - NWK, + nsh, ...
    const bool wk = sm < NWK, sh = sm >= NWK && sm < NWK + nsh, tl = C.tl != nullptr, x8r = C.flags & F_X8R, x8c = C.flags & F_X8C;
    const u32 pos = C.pos; const int n = (int)pos + 1;
    int L = 0;
    auto poll = [&](const u32* c, u32 target) {
        const long long c0 = clock64(); int it = 0;
        while ((int)(ld_acq(c) - target) < 0) if ((++it & 255) == 0 && (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(C.err, 0, 1 + L); break; }
    };
    auto wait = [&](const u32* c, u32 target) { if (tid == 0) poll(c, target); __syncthreads(); };
    auto arrive = [&](u32* c, bool me) {
        __syncthreads();
        if (tid == 0 && me) { if (C.flags & F_PERT) __nanosleep((((u32)sm * 2654435761u + (u32)(size_t)c * 40503u + pos * 97u) >> 20) & 4095); red_rel(c); }
    };
    // HC da mistura (L2, mix) para a smem: part 0 tudo, 1 so hc_up, 2 so hc_down. O hc_up da cabeca (Q8_0) e lido direto.
    auto stage = [&](int L2, int mix, int part) {
        const LP* q = C.lp + L2;
        if (part != 1) { const u8* s = (const u8*)__ldcg(&q->hd[mix]) + (size_t)eb * HCD; for (int o = tid * 16; o < HCD; o += NT * 16) cp16(hcb + o, s + o); }
        if (part != 2 && L2 < NLAY) { const u8* s = (const u8*)__ldcg(&q->hu[mix]) + (size_t)eb * (4 * T14); for (int o = tid * 16; o < 4 * T14; o += NT * 16) cp16(hcb + HCD + o, s + o); }
    };
    auto pref = [&](const u8* src, int nb) { for (int o = tid * 16; o < nb; o += NT * 16) cp16(hcb + o, src + o); };
#define ROWS8(G, w_, nt_, out_, wd_) do { if (x8r) rows<8, true, G>(w_, nt_, 32, xq8, out_, wd_, lane); else rows<8, false, G>(w_, nt_, 32, x64, out_, wd_, lane); } while (0)
// x de um GEMV por colunas Q8_0 (um elemento por thread, warp = bloco de 32): f32 em xo e, com F_X8C, int8 em hq8 / hds
#define QXT(v, xo_, hq8_, hds_) do { const float v_ = (v); (xo_)[tid] = v_; if (x8c) { const float am_ = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v_)))), d_ = am_ / 127.f; ((signed char*)(hq8_))[tid] = (signed char)(int)roundf(d_ ? v_ / d_ : 0.f); if (lane == 0) (hds_)[wid] = d_; } } while (0)
#define QX(v) QXT(v, xo, hq8, hds)
#define C8P(b_, t_) (x8c ? c8dot8((b_) + (size_t)(2 * (t_)) * TC8, lane, hq8, hds[0]) + c8dot8((b_) + (size_t)(2 * (t_) + 1) * TC8, lane, hq8 + 8, hds[1]) : c8dot<true>((b_) + (size_t)(2 * (t_)) * TC8, lane, xo) + c8dot<true>((b_) + (size_t)(2 * (t_) + 1) * TC8, lane, xo + 32))
#define ST(i) do { if (tl && tid == 0) tls[L * NST + (i)] = (u32)gt(); } while (0)
#define PTR(T, f) ((T)__ldcg(&lp->f))
    // NC > 1 (verificacao de NC colunas): a coluna j tem a sua regiao de acumuladores (A_ + j CW, contadores inclusos) e,
    // depois da smem do s6_run, R (128) e sc (RS, WC: 8) do dono em Rx + (j - 1) 136; a coluna 0 fica em Rl / sc. As
    // imagens int8 de x das colunas (layout do xi8) ficam na regiao do hc_up, em X + j ZS: o hc_up da proxima mistura so
    // entra la depois que o misturador as consumiu.
    [[maybe_unused]] constexpr size_t CW = (size_t)(NLAY + 1) * LW; [[maybe_unused]] constexpr int ZS = 2720;
    [[maybe_unused]] constexpr int XC = 4 * 36;   // NC > 1: la da coluna j no combine em x64 + j XC + 36 s (sem conflito de banco entre os s)
    float* Rx = (float*)(smem + SMEM); [[maybe_unused]] u8* X = hcb + HCD;
    [[maybe_unused]] auto RL = [&](int j) { return j ? Rx + (j - 1) * 136 : Rl; };
    [[maybe_unused]] auto SCj = [&](int j) { return j ? Rx + (j - 1) * 136 + 128 : sc; };
    // zera os acumuladores e contadores (por camada, usados uma vez por token), carrega o residuo e alinha a grade
    for (int i = sm * NT + tid; i < NC * (NLAY + 1) * LZ; i += nsm * NT) C.acc[(size_t)(i / LZ) * LW + i % LZ] = 0;   // NC > 1: uma regiao por coluna
    if (LG && (C.flags & F_QSA)) for (int i = sm * NT + tid; i < (NLAY / 4) * 2048; i += nsm * NT) ((u32*)(C.scr + SCR_HG))[i] = 0u;   // QSA: HG
    if constexpr (LG && NC > 1) { if (C.flags & F_QSA) for (int j = 1; j < NC; j++) for (int i = sm * NT + tid; i < (NLAY / 4) * 2048; i += nsm * NT) ((u32*)(C.sx + (size_t)(j - 1) * C.zs + SCR_HG))[i] = 0u; }
    if (tl) for (int i = tid; i < (NLAY + 1) * NST; i += NT) tls[i] = 0;
    if (wk && tid < 128) Rl[tid] = __ldcg(C.R + (tid >> 5) * 2048 + eb * 32 + lane);
    if (tid < 32) sc[tid] = 1.f;
    if constexpr (NC > 1) { for (int j = 1; j < NC; j++) { if (wk && tid < 128) RL(j)[tid] = __ldcg(C.R + j * 8192 + (tid >> 5) * 2048 + eb * 32 + lane); if (tid < 8) SCj(j)[tid] = 1.f; } }
    if (wk) stage(0, 0, 0);
    __syncthreads();
    if (tid == 0) { red_rel(C.ctr0); poll(C.ctr0, C.epoch * nsm); }
    __syncthreads();

    for (L = 0; L <= NLAY; L++) {
        const bool attn = (L & 3) == 3 && L < NLAY, head = L == NLAY;
        const LP* lp = C.lp + L;
        u32* A_ = C.acc + (size_t)L * LW;
        for (int mix = 0; mix < (head ? 1 : 2); mix++) {
            // ---------------- janela do HC: combine do bloco anterior -> hc_down (colunas) -> E1 -> hc_up (linhas) -> E2 -> x
            float g4[4] = {1.f, 1.f, 1.f, 1.f};   // ganhos da norm do HC do meu bloco (carga emitida antes da espera)
            const float* hg = PTR(const float*, hg[mix]);
            if (wk && tid < 32 * NC) for (int s = 0; s < 4; s++) g4[s] = __ldcs(hg + s * 2048 + eb * 32 + lane);   // NC > 1: um warp por coluna
            if (L || mix) wait(mix ? A_ + OC + 16 * E4 : A_ - LW + OC + 16 * E6, mix ? NWK : nsm);
            ST(mix * 12 + 0);
            u64* P = (u64*)(A_ + OP) + mix * 1044;
            if (wk) {
              if constexpr (NC == 1) {
                cp_wait_all();
                if (tid < 32) {
                    const float y = (L || mix) ? unfx(__ldcg((const u64*)(mix ? A_ + OY : A_ - LW + OZ) + eb * 32 + tid)) : 0.f;
                    for (int s = 0; s < 4; s++) {
                        const float r = (L || mix) ? FMA(y, sc[WC + s], Rl[s * 32 + tid]) : Rl[s * 32 + tid];
                        Rl[s * 32 + tid] = r; la[s * 32 + tid] = r * g4[s];
                        if (!mix && L) { if (C.dbg) C.dbg[(size_t)(L - 1) * 8192 + s * 2048 + eb * 32 + tid] = r; if (head) C.R[s * 2048 + eb * 32 + tid] = r; }   // R depois da camada L - 1
                    }
                }
                if (L == C.ple_il && !mix) {   // ---------------- PLE: 128 linhas do ple_key + 32 do ple_value (BF16) do meu bloco, uma troca, conv dilatada local
                    u64* PL = (u64*)(A_ + OPL);
                    const int cch = (tid >> 5) * 2048 + eb * 32 + lane;
                    float gk = 0.f, gq = 0.f, gc = 0.f, gp = 1.f, hh[9]; float4 cw = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (tid < 128) { gk = __ldcs(C.pnk + cch); gq = __ldcs(C.pnq + cch); gc = __ldcs(C.pnc + cch); cw = __ldcs((const float4*)C.pcw + cch); gp = __ldcs(hg + cch);
#pragma unroll
                        for (int j = 0; j < 9; j++) hh[j] = __ldcs(C.phist + j * 8192 + cch); }
                    if (C.prow) {   // linhas do host: so o bloco 0 vai ao PCIe (64 blocos lendo a memoria do host custavam ~110 us)
                        u32* pdone = (u32*)C.err + 3;   // C.err[3] (err[1], err[2] sao da cabeca, head4.cuh): o ple_embd deste passo (C.pseq) esta em C.emb
                        if (sm == 0) {   // espera a flag na memoria do host e dequantiza as 16 linhas, bit a bit o dequant_row da CPU
                            if (tid == 0) { const long long c0 = clock64(); int it = 0;
                                while (ld_acq_sys(C.pflag) != C.pseq) if ((++it & 255) == 0 && (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(C.err, 0, 1 + L); break; } }
                            __syncthreads();
                            if (tid < 72) ((uint4*)x64)[tid] = __ldcv((const uint4*)C.prow + tid);   // 1152 B; o x64 so volta a ser usado na difusao
                            __syncthreads();
                            // 4 valores do bloco tid / 8 (18 B: d f16 + 16 B de nibbles) por thread: y[j] = d * kv[q[j] & 15], y[j + 16] = d * kv[q[j] >> 4]
                            const u8* bk = (const u8*)x64 + (tid >> 3) * 18;
                            const float d = __half2float(__ushort_as_half(*(const unsigned short*)bk));
                            const int sh = tid & 4, j0 = 2 + (tid & 3) * 4;
                            const float4 y = make_float4(d * (float)KV_NL[(bk[j0] >> sh) & 15], d * (float)KV_NL[(bk[j0 + 1] >> sh) & 15],
                                                         d * (float)KV_NL[(bk[j0 + 2] >> sh) & 15], d * (float)KV_NL[(bk[j0 + 3] >> sh) & 15]);
                            *(float4*)(xp + tid * 4) = y;
                            __stcg((float4*)C.emb + tid, y);
                            __threadfence();
                            __syncthreads();
                            if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(pdone), "r"(C.pseq) : "memory");
                        } else {   // os outros esperam o bloco 0 na L2
                            if (tid == 0) { const long long c0 = clock64(); int it = 0;
                                while (ld_acq(pdone) != C.pseq) if ((++it & 255) == 0 && (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(C.err, 0, 1 + L); break; } }
                            __syncthreads();
                            *(float4*)(xp + tid * 4) = __ldcg((const float4*)C.emb + tid);
                        }
                    } else *(float4*)(xp + tid * 4) = __ldcg((const float4*)C.emb + tid);
                    __syncthreads();
                    for (int r = wid; r < 160; r += NWP) {
                        const u8* rw = r < 128 ? C.pk + (size_t)((r >> 5) * 2048 + eb * 32 + (r & 31)) * 4096 : C.pv + (size_t)(eb * 32 + r - 128) * 4096;
                        float acc = 0.f;
                        for (int k = 0; k < 8; k += 4) {    // linha = 2048 BF16 = 8 rodadas de 512 B; 4 cargas emitidas antes da conta
                            uint4 v4[4];
#pragma unroll
                            for (int j = 0; j < 4; j++) v4[j] = __ldcs((const uint4*)(rw + (k + j) * 512) + lane);
#pragma unroll
                            for (int j = 0; j < 4; j++) { const uint4 v = v4[j]; const float4 a = ld4(xp + (k + j) * 256 + lane * 8), b = ld4(xp + (k + j) * 256 + lane * 8 + 4);
                                acc += bf8(v, a, b); }
                        }
                        acc = wsum(acc); if (lane == 0) qn[r] = acc;
                    }
                    __syncthreads();
                    if (tid < 128) { const float k = qn[tid], r = Rl[tid], vl = qn[128 + lane]; const float sk = wsum(k * k), sr = wsum(r * r), dw = wsum(k * gk * r * gq), sv = wsum(vl * vl);
                        if (lane == 0) { red_s64(PL + wid, fq(sk)); red_s64(PL + 4 + wid, fq(sr)); red_s64(PL + 8 + wid, fq(dw)); if (!wid) red_s64(PL + 12, fq(sv)); } }
                    arrive(A_ + OPL + 32, true); wait(A_ + OPL + 32, NWK);
                    if (tid < 128) {
                        const float rk = rsqrtf(unfq(__ldcg(PL + wid)) * (1.f / 2048.f) + C.peps), rr = rsqrtf(unfq(__ldcg(PL + 4 + wid)) * (1.f / 2048.f) + C.peps);
                        const float d = unfq(__ldcg(PL + 8 + wid)) * rk * rr * 0.022097087f, mag = sqrtf(fmaxf(fabsf(d), 1e-6f)), gt_ = 1.f / (1.f + expf(-(d > 0.f ? mag : d < 0.f ? -mag : 0.f)));
                        const float rg = rsqrtf(gt_ * gt_ * unfq(__ldcg(PL + 12)) * (1.f / 2048.f) + C.peps), gated = qn[128 + lane] * gt_, nrm = gated * rg * gc;
                        const float cv = cw.x * hh[0] + cw.y * hh[3] + cw.z * hh[6] + cw.w * nrm;
#pragma unroll
                        for (int j = 0; j < 8; j++) C.phist[j * 8192 + cch] = hh[j + 1];
                        C.phist[8 * 8192 + cch] = nrm;
                        const float r = Rl[tid] + gated + cv / (1.f + expf(-cv)); Rl[tid] = r; la[tid] = r * gp;
                    }
                }
                __syncthreads();
                if (wid < 4) { float v = Rl[tid]; v = wsum(v * v); if (lane == 0) red_s64(P + 1040 + wid, fq(v)); }
                for (int t = wid; t < 33; t += NWP) { const int pc = t * 32 + lane; if (pc < 1040) red_s64(P + (pc & 3) * 260 + (pc >> 2), fx(c8dot<false>(hcb + t * TC8, lane, la + (pc & 3) * 32))); }
              } else {   // NC colunas em sequencia: R, PLE e as reducoes do hc_down de cada uma (a troca da PLE e por coluna)
                cp_wait_all();
                const bool ple = L == C.ple_il && !mix;
                const int cch = (tid >> 5) * 2048 + eb * 32 + lane;
                float gk = 0.f, gq = 0.f, gc = 0.f, gp = 1.f, hh[9]; float4 cw = make_float4(0.f, 0.f, 0.f, 0.f);
                if (ple && tid < 128) { gk = __ldcs(C.pnk + cch); gq = __ldcs(C.pnq + cch); gc = __ldcs(C.pnc + cch); cw = __ldcs((const float4*)C.pcw + cch); gp = __ldcs(hg + cch);
#pragma unroll
                    for (int k = 0; k < 9; k++) hh[k] = __ldcs(C.phist + k * 8192 + cch); }
                if (!ple) {   // fora da camada da PLE: as NC colunas juntas. Warp j: y, R e la da coluna j (la em x64 + 128 j, livre na
                              // janela do HC); depois cada tile do hc_down sai da smem uma vez para as NC colunas (as contas do c8dot)
                    if (tid < 32 * NC) {
                        const int j = wid; u32* Aj = A_ + j * CW; float* Rj = RL(j); const float* sj = SCj(j);
                        const float y = (L || mix) ? unfx(__ldcg((const u64*)(mix ? Aj + OY : Aj - LW + OZ) + eb * 32 + lane)) : 0.f;
                        for (int s = 0; s < 4; s++) {
                            const float r = (L || mix) ? FMA(y, sj[WC + s], Rj[s * 32 + lane]) : Rj[s * 32 + lane];
                            Rj[s * 32 + lane] = r; x64[j * XC + s * 36 + lane] = r * g4[s];
                            if (!mix && L) { if (C.dbg && !j) C.dbg[(size_t)(L - 1) * 8192 + s * 2048 + eb * 32 + lane] = r; if (head) C.R[j * 8192 + s * 2048 + eb * 32 + lane] = r; }
                        }
                    }
                    __syncthreads();
                    for (int q = wid; q < 4 * NC; q += NWP) { const int j = q >> 2, s = q & 3; float v = RL(j)[s * 32 + lane]; v = wsum(v * v); if (lane == 0) red_s64((u64*)(A_ + j * CW + OP) + mix * 1044 + 1040 + s, fq(v)); }
                    for (int t = wid; t < 33; t += NWP) {
                        const int pc = t * 32 + lane;
                        if (pc < 1040) {
                            const u8* tp = hcb + t * TC8;
                            const uint4 a = *((const uint4*)tp + lane), b = *((const uint4*)(tp + 512) + lane); const float dw = hlo(*((const unsigned short*)(tp + 1024) + lane));
                            const u32 c[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                            for (int j = 0; j < NC; j++) {
                                const float* xj = x64 + j * XC + (pc & 3) * 36;
                                float acc = 0.f;
#pragma unroll
                                for (int i = 0; i < 8; i++) acc = dot4a(c[i] ^ 0x80808080u, ld4(xj + 4 * i), B0 + 128.f, acc);
                                red_s64((u64*)(A_ + j * CW + OP) + mix * 1044 + (pc & 3) * 260 + (pc >> 2), fx(dw * acc));
                            }
                        }
                    }
                } else for (int j = 0; j < NC; j++) {
                    u32* Aj = A_ + j * CW; float* Rj = RL(j); const float* sj = SCj(j);
                    if (tid < 32) {
                        const float y = (L || mix) ? unfx(__ldcg((const u64*)(mix ? Aj + OY : Aj - LW + OZ) + eb * 32 + tid)) : 0.f;
                        for (int s = 0; s < 4; s++) {
                            const float r = (L || mix) ? FMA(y, sj[WC + s], Rj[s * 32 + tid]) : Rj[s * 32 + tid];
                            Rj[s * 32 + tid] = r; la[s * 32 + tid] = r * g4[s];
                            if (!mix && L) { if (C.dbg && !j) C.dbg[(size_t)(L - 1) * 8192 + s * 2048 + eb * 32 + tid] = r; if (head) C.R[j * 8192 + s * 2048 + eb * 32 + tid] = r; }
                        }
                    }
                    if (ple) {   // a PLE do s6_run com o ple_embd da coluna (emb + 2048 j, do host) e o historico deslizando
                        u64* PL = (u64*)(Aj + OPL);
                        *(float4*)(xp + tid * 4) = __ldcg((const float4*)(C.emb + j * 2048) + tid);
                        __syncthreads();
                        for (int r = wid; r < 160; r += NWP) {
                            const u8* rw = r < 128 ? C.pk + (size_t)((r >> 5) * 2048 + eb * 32 + (r & 31)) * 4096 : C.pv + (size_t)(eb * 32 + r - 128) * 4096;
                            float acc = 0.f;
                            for (int k = 0; k < 8; k += 4) {
                                uint4 v4[4];
#pragma unroll
                                for (int i = 0; i < 4; i++) v4[i] = __ldcs((const uint4*)(rw + (k + i) * 512) + lane);
#pragma unroll
                                for (int i = 0; i < 4; i++) { const uint4 v = v4[i]; const float4 a = ld4(xp + (k + i) * 256 + lane * 8), b = ld4(xp + (k + i) * 256 + lane * 8 + 4);
                                    acc += bf8(v, a, b); }
                            }
                            acc = wsum(acc); if (lane == 0) qn[r] = acc;
                        }
                        __syncthreads();
                        if (tid < 128) { const float k = qn[tid], r = Rj[tid], vl = qn[128 + lane]; const float sk = wsum(k * k), sr = wsum(r * r), dw = wsum(k * gk * r * gq), sv = wsum(vl * vl);
                            if (lane == 0) { red_s64(PL + wid, fq(sk)); red_s64(PL + 4 + wid, fq(sr)); red_s64(PL + 8 + wid, fq(dw)); if (!wid) red_s64(PL + 12, fq(sv)); } }
                        arrive(Aj + OPL + 32, true); wait(Aj + OPL + 32, NWK);
                        if (tid < 128) {
                            const float rk = rsqrtf(unfq(__ldcg(PL + wid)) * (1.f / 2048.f) + C.peps), rr = rsqrtf(unfq(__ldcg(PL + 4 + wid)) * (1.f / 2048.f) + C.peps);
                            const float d = unfq(__ldcg(PL + 8 + wid)) * rk * rr * 0.022097087f, mag = sqrtf(fmaxf(fabsf(d), 1e-6f)), gt_ = 1.f / (1.f + expf(-(d > 0.f ? mag : d < 0.f ? -mag : 0.f)));
                            const float rg = rsqrtf(gt_ * gt_ * unfq(__ldcg(PL + 12)) * (1.f / 2048.f) + C.peps), gated = qn[128 + lane] * gt_, nrm = gated * rg * gc;
                            const float cv = cw.x * hh[0] + cw.y * hh[3] + cw.z * hh[6] + cw.w * nrm;
#pragma unroll
                            for (int k = 0; k < 8; k++) hh[k] = hh[k + 1];
                            hh[8] = nrm;
                            const float r = Rj[tid] + gated + cv / (1.f + expf(-cv)); Rj[tid] = r; la[tid] = r * gp;
                            if (j == 0) {   // o historico depois da coluna 0 (sempre aceita); as outras ficam pendentes
#pragma unroll
                                for (int k = 0; k < 9; k++) C.phist[k * 8192 + cch] = hh[k];
                            } else C.pend[PD_PLE(j) + cch] = nrm;
                        }
                    }
                    __syncthreads();
                    u64* Pj = (u64*)(Aj + OP) + mix * 1044;
                    if (wid < 4) { float v = Rj[tid]; v = wsum(v * v); if (lane == 0) red_s64(Pj + 1040 + wid, fq(v)); }
                    for (int t = wid; t < 33; t += NWP) { const int pc = t * 32 + lane; if (pc < 1040) red_s64(Pj + (pc & 3) * 260 + (pc >> 2), fx(c8dot<false>(hcb + t * TC8, lane, la + (pc & 3) * 32))); }
                    __syncthreads();   // la e da proxima coluna
                }
              }
            }
            arrive(A_ + OC + 16 * (E1 + 2 * mix), wk); ST(mix * 12 + 1);
            // adianta em smem (na regiao que o hc_down liberou) a 1a parte da etapa seguinte
            const int g = eb >> 2, c = eb & 3;
            const int r0 = sm * 257 / nsm, nr = (sm + 1) * 257 / nsm - r0;   // <= 4 linhas (nsm >= NSM_MIN): cabe em HCD
            const u8* mw = PTR(const u8*, mw);
            const u8* qw = mw + (size_t)(attn ? g * 512 + c * 64 : g * 32 + c * 8) * (attn ? T8 : T13);   // minhas linhas de q
            const u8* rt = PTR(const u8*, rt) + (size_t)r0 * 8192;
            if (!head) { if (mix) pref(rt, nr * 8192); else if (wk && NC == 1) pref(qw, attn ? NLA * T8 : NLG * T13);
                         else if (wk) { const int nb = attn ? 20 * T8 : 8 * T13;   // NC > 1: a hcb e a troca do rowsm; as linhas de q vao para a L2
                                        for (int o = tid * 128; o < nb; o += NT * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(qw + o)); } }
            wait(A_ + OC + 16 * (E1 + 2 * mix), NWK); ST(mix * 12 + 2);
            if (wk) {
              if constexpr (NC == 1) {
                if (tid < 260) {
                    float li = 0.f;
                    for (int s = 0; s < 4; s++) { const float rs = rsqrtf(unfq(__ldcg(P + 1040 + s)) * (1.f / 2048.f) + 1e-6f); if (tid == s) sc[RS + s] = rs; li = FMA(rs, unfx(__ldcg(P + s * 260 + tid)), li); }
                    li *= 0.25f;
                    if (tid < 256) lo[head ? (tid >> 6) * 68 + (tid & 63) : tid] = silu(li); else sc[WC + tid - 256] = 2.f * sig(li);
                }
                __syncthreads(); if (!mix) ST(23);
                if (head) { const u8* hu = PTR(const u8*, hu[0]); for (int s = 0; s < 4; s++) rows<8, false, true>(hu + (size_t)((s * 2048 + eb * 32) >> 3) * T8, 4, 4, lo, gate + s * 32, (wid + NWP - 4 * s) & 15, lane); }
                else { float v = q6q(hcb + HCD + (tid >> 7) * T14, (tid >> 2) & 31, tid & 3, lo); v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); if (!(tid & 3)) gate[tid >> 2] = v; }
                __syncthreads();
                // linha local do hc_up: e * 4 + s no buffer permutado; s * 32 + e na cabeca
                if (tid < 32) { float a = 0.f; for (int s = 0; s < 4; s++) a = FMA(la[s * 32 + tid] * sc[RS + s], sig(gate[head ? s * 32 + tid : tid * 4 + s]), a); ((float*)(A_ + OA + mix * 2048))[eb * 32 + tid] = 0.25f * a; }
              } else if (!head) {   // as NC colunas juntas: lo de cada uma em xp + 256 j (livre ate a difusao), gate em x64 + 128 j;
                                     // o tile do hc_up decodificado uma vez para as NC colunas (q6qn)
                if (tid < 260) {   // as cargas da L2 de CH colunas emitidas antes da conta (antes, as stores na smem entre elas
                                   // serializavam uma ida a L2 por carga); a mesma conta por coluna
                    constexpr int CH = NC < 4 ? NC : 4;
#pragma unroll
                    for (int j0 = 0; j0 < NC; j0 += CH) {
                        u64 pr[CH][4], pv[CH][4];
#pragma unroll
                        for (int jj = 0; jj < CH; jj++) if (j0 + jj < NC) {
                            const u64* Pj = (const u64*)(A_ + (j0 + jj) * CW + OP) + mix * 1044;
#pragma unroll
                            for (int s = 0; s < 4; s++) { pr[jj][s] = __ldcg(Pj + 1040 + s); pv[jj][s] = __ldcg(Pj + s * 260 + tid); }
                        }
#pragma unroll
                        for (int jj = 0; jj < CH; jj++) if (j0 + jj < NC) {
                            const int j = j0 + jj; float* sj = SCj(j);
                            float li = 0.f;
#pragma unroll
                            for (int s = 0; s < 4; s++) { const float rs = rsqrtf(unfq(pr[jj][s]) * (1.f / 2048.f) + 1e-6f); if (tid == s) sj[RS + s] = rs; li = FMA(rs, unfx(pv[jj][s]), li); }
                            li *= 0.25f;
                            if (tid < 256) xp[j * 256 + LOP(tid)] = silu(li); else sj[WC + tid - 256] = 2.f * sig(li);
                        }
                    }
                }
                __syncthreads(); if (!mix) ST(23);
                {
                    float v[NC];
                    q6qn<NC, true>(hcb + HCD + (tid >> 7) * T14, (tid >> 2) & 31, tid & 3, xp, 256, v);
#pragma unroll
                    for (int j = 0; j < NC; j++) { float w = v[j]; w += __shfl_xor_sync(0xffffffffu, w, 1); w += __shfl_xor_sync(0xffffffffu, w, 2); if (!(tid & 3)) { const int r_ = tid >> 2; x64[j * 128 + (r_ & 3) * 32 + (r_ >> 2)] = w; } }
                }
                __syncthreads();
                if (tid < 32 * NC) { const int j = wid; const float* Rj = RL(j); const float* sj = SCj(j); float a = 0.f;
                    for (int s = 0; s < 4; s++) a = FMA(Rj[s * 32 + lane] * g4[s] * sj[RS + s], sig(x64[j * 128 + s * 32 + lane]), a);
                    ((float*)(A_ + j * CW + OA + mix * 2048))[eb * 32 + lane] = 0.25f * a; }
                __syncthreads();
              } else {
                for (int j = 0; j < NC; j++) {
                    u32* Aj = A_ + j * CW; const u64* Pj = (const u64*)(Aj + OP) + mix * 1044; float* sj = SCj(j); const float* Rj = RL(j);
                    if (tid < 260) {
                        float li = 0.f;
                        for (int s = 0; s < 4; s++) { const float rs = rsqrtf(unfq(__ldcg(Pj + 1040 + s)) * (1.f / 2048.f) + 1e-6f); if (tid == s) sj[RS + s] = rs; li = FMA(rs, unfx(__ldcg(Pj + s * 260 + tid)), li); }
                        li *= 0.25f;
                        if (tid < 256) lo[head ? (tid >> 6) * 68 + (tid & 63) : tid] = silu(li); else sj[WC + tid - 256] = 2.f * sig(li);
                    }
                    __syncthreads(); if (!mix && !j) ST(23);
                    if (head) { const u8* hu = PTR(const u8*, hu[0]); for (int s = 0; s < 4; s++) rows<8, false, true>(hu + (size_t)((s * 2048 + eb * 32) >> 3) * T8, 4, 4, lo, gate + s * 32, (wid + NWP - 4 * s) & 15, lane); }
                    else { float v = q6q(hcb + HCD + (tid >> 7) * T14, (tid >> 2) & 31, tid & 3, lo); v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); if (!(tid & 3)) gate[tid >> 2] = v; }
                    __syncthreads();
                    // la = R g4 (a mesma conta da parte 1, refeita: la e da coluna seguinte)
                    if (tid < 32) { float a = 0.f; for (int s = 0; s < 4; s++) a = FMA(Rj[s * 32 + tid] * g4[s] * sj[RS + s], sig(gate[head ? s * 32 + tid : tid * 4 + s]), a); ((float*)(Aj + OA + mix * 2048))[eb * 32 + tid] = 0.25f * a; }
                    __syncthreads();
                }
              }
            }
            arrive(A_ + OC + 16 * (E2 + 2 * mix), wk); ST(mix * 12 + 3);
            if (wk && !head && NC == 1) stage(mix ? L + 1 : L, !mix, 1);   // a regiao do hc_up esta livre: adianta o hc_up da proxima mistura (NC > 1: depois do misturador)
            wait(A_ + OC + 16 * (E2 + 2 * mix), NWK); ST(mix * 12 + 4);
            if constexpr (NC == 1)
            {   // difusao de a/f: todo SM le os 2048 f32 e monta as imagens locais (f32 simples, f32 com folga, int8 por sub-bloco de 32)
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
                    if (!head) ((signed char*)xq8)[(i >> 6) * 80 + (i & 63)] = (signed char)q;
                }
                for (int o = 1; o < 8; o <<= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
                if ((lane & 7) == 0) { float* xs = (float*)xi8 + 544 + (tid >> 6) * 17 + 2 * ((tid >> 3) & 7); xs[0] = d; xs[1] = d * (float)qs; if (!head) ((float*)xq8)[640 + (tid >> 4) * 5 + 2 * ((tid >> 3) & 1)] = d; }
            }
            else {   // NC: so as imagens int8 (layout do xi8) de cada coluna em X + j ZS; xp = coluna 0. As NC cargas antes da conta
              float4 vv[NC];
#pragma unroll
              for (int j = 0; j < NC; j++) vv[j] = __ldcg((const float4*)(A_ + j * CW + OA + mix * 2048) + tid);
#pragma unroll
              for (int j = 0; j < NC; j++) {
                const float4 v4 = vv[j];
                const float v[4] = {v4.x, v4.y, v4.z, v4.w};
                float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                for (int o = 1; o < 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float d = am / 127.f, id = d ? 1.f / d : 0.f;
                u8* xj = X + j * ZS;
                int qs = 0; u32 pk = 0;   // os 4 int8 da thread numa store so
                for (int k = 0; k < 4; k++) {
                    const int i = tid * 4 + k, q = (int)roundf(v[k] * id);
                    if (!j) xp[i] = v[k];
                    pk |= (u32)(q & 0xff) << (8 * k); qs += q;
                }
                *(u32*)(xj + (tid >> 6) * 272 + ((tid * 4) & 255)) = pk;
                for (int o = 1; o < 8; o <<= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
                if ((lane & 7) == 0) { float* xs = (float*)xj + 544 + (tid >> 6) * 17 + 2 * ((tid >> 3) & 7); xs[0] = d; xs[1] = d * (float)qs; }
              }
            }
            cp_wait_all(); __syncthreads(); ST(mix * 12 + 5);   // os cp.async de todos (pref / stage) terminam antes desta barreira

            if (head) {   // ---------------- cabeca: linhas do output.weight nos nsm SMs; os logits vao para a memoria global
                if (!(C.flags & F_SCR)) {   // F_SCR: a cabeca com triagem vai pelo s6_hscr, lancado depois deste (head4.cuh)
                    const int t0 = (int)((long long)sm * C.nht / nsm), nt_ = (int)((long long)(sm + 1) * C.nht / nsm) - t0;
                    rows<14, false, true>(mw + (size_t)t0 * T14, nt_, 8, x64, C.logits + (size_t)t0 * 4, wid, lane);
                    ST(6);
                }
            } else if (mix == 0) {
              if (wk) {
                float* GQ = (float*)(A_ + OGQ) + g * 264;
                u64* Y = (u64*)(A_ + OY);
                const u8* oc = PTR(const u8*, mo) + (size_t)eb * (128 * TC8);   // minhas 64 colunas do ssm_out / attn_output
                if constexpr (NC == 1) {
                if (!attn) {   // ---------------- GDN: 64 colunas de uma cabeca v, de ponta a ponta
                    const int hf = c & 1, h = g + 16 * (c >> 1);
                    const int chq = (tid < 32 ? 0 : 2048) + g * 128 + c * 32 + lane, chv = 4096 + h * 128 + hf * 64 + tid;   // canais da conv (tid < 64)
                    const float4* cwp = PTR(const float4*, cw); float* csp = PTR(float*, cst);
                    float4 cw0 = make_float4(0, 0, 0, 0), cw1 = cw0; float3 cs0 = make_float3(0, 0, 0), cs1 = cs0; float gn = 1.f, dtv = 0.f, sav = 0.f;   // cargas emitidas antes das linhas
                    if (tid < 64) { cw0 = __ldcs(cwp + chq); cw1 = __ldcs(cwp + chv); cs0 = make_float3(__ldcs(csp + chq * 3), __ldcs(csp + chq * 3 + 1), __ldcs(csp + chq * 3 + 2));
                        cs1 = make_float3(__ldcs(csp + chv * 3), __ldcs(csp + chv * 3 + 1), __ldcs(csp + chv * 3 + 2)); gn = __ldcs(PTR(const float*, sn) + hf * 64 + tid); }
                    if (!hf && tid == 1) { dtv = __ldcs(PTR(const float*, dt) + h); sav = __ldcs(PTR(const float*, sa) + h); }
                    cp_wait_all();
                    rows<13, true, false>(hcb, NLG, 8, xi8, la, wid, lane);                                                   // q[32c..] da cabeca g: 6 tiles da smem,
                    rows<13, true, true>(qw + NLG * T13, 8 - NLG, 8, xi8, la + 4 * NLG, (wid + NWP - NLG) & 15, lane);        //  2 da DRAM,
                    rows<13, true, true>(mw + (size_t)(512 + g * 32 + c * 8) * T13, 8, 8, xi8, la + 32, (wid + 8) & 15, lane); //  e k[32c..]
                    if (!hf) { const u8* ba = PTR(const u8*, mb); ROWS8(true, ba + (size_t)h * T8, 1, la + 64, wid); ROWS8(true, ba + (size_t)(32 + h) * T8, 1, la + 65, (wid + 15) & 15); }   // beta, alpha da cabeca v
                    __syncthreads();
                    if (tid < 64) { const float x = la[tid]; csp[chq * 3] = cs0.y; csp[chq * 3 + 1] = cs0.z; csp[chq * 3 + 2] = x;
                        GQ[(tid < 32 ? 0 : 128) + c * 32 + lane] = silu(FMA(cw0.w, x, FMA(cw0.z, cs0.z, FMA(cw0.y, cs0.y, cw0.x * cs0.x)))); }
                    if (!hf && tid < 2) { float v = sig(la[64]); if (tid) { const float a = la[65] + dtv; v = expf((a > 20.f ? a : log1pf(expf(a))) * sav); } GQ[256 + (c >> 1) * 2 + tid] = v; }   // beta, d
                    arrive(A_ + OCG + g * 8, true); ST(6);
                    stage(L, 1, 2);
                    rows<13, true, true>(mw + (size_t)(1024 + h * 32 + hf * 16) * T13, 16, 8, xi8, la, wid, lane);        // v das minhas 64 colunas
                    rows<13, true, true>(mw + (size_t)(2048 + h * 32 + hf * 16) * T13, 16, 8, xi8, la + 64, wid, lane);   // z
                    ST(7); wait(A_ + OCG + g * 8, 4); ST(8);
                    if (tid < 256) qn[tid] = __ldcg(GQ + tid);
                    if (tid < 2) sc[BE + tid] = __ldcg(GQ + 256 + (c >> 1) * 2 + tid);
                    if (tid < 64) { const float x = la[tid]; csp[chv * 3] = cs1.y; csp[chv * 3 + 1] = cs1.z; csp[chv * 3 + 2] = x; la[tid] = silu(FMA(cw1.w, x, FMA(cw1.z, cs1.z, FMA(cw1.y, cs1.y, cw1.x * cs1.x)))); }
                    __syncthreads();
                    if (wid < 2) { const float4 v = ld4(qn + wid * 128 + lane * 4); const float s = wsum(dot44(v, v)); if (lane == 0) sc[RQ + wid] = rsqrtf(s + 1e-6f); }
                    __syncthreads();
                    {   // regra delta por coluna: le S[:, col] (512 B), atualiza no lugar, o[col] = S' q / sqrt(128)
                        const float rq = sc[RQ], rk = sc[RQ + 1], be = sc[BE], dd = sc[BE + 1];
                        void* st = PTR(void*, st); const size_t sb = (size_t)(h * 128 + hf * 64) * 32; const bool g16 = C.flags & F_G16;
                        float4 k4 = ld4(qn + 128 + lane * 4), q4 = ld4(qn + lane * 4);
                        k4.x *= rk; k4.y *= rk; k4.z *= rk; k4.w *= rk; q4.x *= rq; q4.y *= rq; q4.z *= rq; q4.w *= rq;
                        for (int col = wid; col < 64; col += NWP) {
                            float4 s = ld_s4(st, sb + col * 32 + lane, g16);
                            const float kv = wsum(dot44(s, k4)), dl = FMA(-dd, kv, la[col]) * be;
                            s.x = FMA(k4.x, dl, dd * s.x); s.y = FMA(k4.y, dl, dd * s.y); s.z = FMA(k4.z, dl, dd * s.z); s.w = FMA(k4.w, dl, dd * s.w);
                            st_s4(st, sb + col * 32 + lane, s, g16);
                            const float o = wsum(dot44(s, q4));
                            if (lane == 0) orw[col] = o * 0.08838834764831845f;
                        }
                    }
                    __syncthreads();
                    if (wid < 2) { const float s = wsum(orw[tid] * orw[tid]); if (lane == 0) sc[SQ + wid] = s; }
                    if (tid < 64) QX(orw[tid] * sig(la[64 + tid]) * gn);
                    __syncthreads();
                    if (tid == 0) red_f32((float*)(A_ + OG2) + h, sc[SQ] + sc[SQ + 1]);   // 2 parcelas por cabeca: soma comutativa, deterministica
                    arrive(A_ + OCH + h * 8, true); ST(9);
                    for (int t = wid; t < 64; t += NWP) xp[t * 32 + lane] = C8P(oc, t);
                    ST(10); wait(A_ + OCH + h * 8, 2);
                    const float rs = rsqrtf(__ldcg((const float*)(A_ + OG2) + h) * (1.f / 128.f) + C.eps);   // rms da cabeca: so agora, a parcial ficou em smem
                    for (int r = tid; r < 2048; r += NT) red_s64(Y + r, fx(xp[r] * rs));
                } else {       // ---------------- atencao: 64 dims de uma cabeca q
                    const int kvh = g >> 3;
                    float* G3 = C.scr + 1024 + g * MAXP;
                    cp_wait_all();
                    ROWS8(false, hcb, NLA, la, wid);                                               // 64 linhas de q: 16 da smem,
                    ROWS8(true, qw + NLA * T8, 64 - NLA, la + NLA, wid);                           //  48 da DRAM,
                    ROWS8(true, mw + (size_t)(8192 + eb * 16) * T8, 16, la + 64, wid);             //  e 16 linhas de k/v do token novo
                    __syncthreads();
                    if (tid < 64) GQ[c * 64 + tid] = la[tid]; else if (tid < 80) C.scr[eb * 16 + tid - 64] = la[tid];
                    arrive(A_ + OCG + g * 8, true); arrive(A_ + OC + 16 * EKV, true);
                    ST(6);
                    stage(L, 1, 2);
                    ROWS8(true, mw + (size_t)(g * 512 + 256 + c * 64) * T8, 64, gate, wid);        // gate das minhas 64 dims
                    if (LG && (C.flags & F_QSA)) {   // QSA: 10 das 640 linhas do indexer sobre a (xp), para o scr; contador OCH + 32
                        const u8* iw = PTR(const u8*, pad[0]); float* IX = C.scr + SCR_IX;
                        for (int r = wid; r < IXR / NWK; r += NWP) { const int row = eb * (IXR / NWK) + r; const float v = ix_row(iw + (size_t)row * 4096, xp, lane); if (lane == 0) IX[row] = v; }
                        arrive(A_ + OCH + 32, true);
                    }
                    ST(7); wait(A_ + OCG + g * 8, 4); wait(A_ + OC + 16 * EKV, NWK); ST(8);
                    const float* KN = C.scr + kvh * 256; const float* VN = C.scr + 512 + kvh * 256;
                    float gq = 1.f, gk = 1.f;
                    if (tid < 256) { qn[tid] = __ldcg(GQ + tid); x64[tid] = __ldcg(KN + tid); gq = __ldcg(PTR(const float*, cw) + tid); gk = __ldcg(PTR(const float*, dt) + tid); }
                    if (tid < 64) x64[256 + tid] = h2f(__ldcg(VN + c * 64 + tid));
                    __syncthreads();
                    if (wid < 2) { const float* v = wid ? x64 : qn; const float4 a = ld4(v + lane * 8), b = ld4(v + lane * 8 + 4); const float s = wsum(dot44(a, a) + dot44(b, b)); if (lane == 0) sc[RQ + wid] = rsqrtf(s * (1.f / 256.f) + 1e-6f); }
                    __syncthreads();
                    if (tid < 256) { qn[tid] *= sc[RQ] * gq; x64[tid] *= sc[RQ + 1] * gk; }   // rms_norm * ganho, q e k novo
                    __syncthreads();
                    if (tid < 32) {   // IMROPE de texto: o par p gira (x[p], x[p+32]) com theta = pos * base^(-p/32)
                        float sn, cs; sincosf((float)(pos - g_rdel) * powf(1e7f, -(float)tid * (1.f / 32.f)), &sn, &cs);
                        const float q0 = qn[tid], q1 = qn[tid + 32], k0 = x64[tid], k1 = x64[tid + 32];
                        qn[tid] = q0 * cs - q1 * sn; qn[tid + 32] = q0 * sn + q1 * cs; x64[tid] = k0 * cs - k1 * sn; x64[tid + 32] = k0 * sn + k1 * cs;
                    }
                    __syncthreads();
                    __half* K16 = PTR(__half*, st) + (size_t)kvh * C.max_ctx * 256; __half* V16 = PTR(__half*, cst) + (size_t)kvh * C.max_ctx * 256;
                    const bool rot = KQ && (C.flags & F_ROT);
                    if (!KQ) { if (tid < 256) { const __half kh = __float2half(x64[tid]); x64[tid] = __half2float(kh);   // a celula nova vale o que o cache guarda (f16)
                        if (c == 0 && (g & 7) == 0) { K16[(size_t)pos * 256 + tid] = kh; V16[(size_t)pos * 256 + tid] = __float2half(__ldcg(VN + tid)); } } }
                    else {   // q4_0: K (warp 0) e as minhas 64 dims de V (warp 2) rodados e quantizados; os SMs escritores gravam
                        void *KB = PTR(void*, st), *VB = PTR(void*, cst);
                        if (wid == 0) { float r[8];
#pragma unroll
                            for (int i = 0; i < 8; i++) r[i] = x64[lane * 8 + i];
                            if (rot) fwht_warp<8>(r, lane);
                            const bool w = c == 0 && (g & 7) == 0;
                            q4_warp<8>(r, lane, w ? kv_nib(KB, C.max_ctx, kvh, pos) : nullptr, kv_sc(KB, C.max_ctx, kvh, pos));
#pragma unroll
                            for (int i = 0; i < 8; i++) x64[lane * 8 + i] = r[i]; }
                        else if (wid == 1 && rot) { float r[8];
#pragma unroll
                            for (int i = 0; i < 8; i++) r[i] = qn[lane * 8 + i];
                            fwht_warp<8>(r, lane);
#pragma unroll
                            for (int i = 0; i < 8; i++) qn[lane * 8 + i] = r[i]; }
                        else if (wid == 2) { float r[2] = {__ldcg(VN + c * 64 + 2 * lane), __ldcg(VN + c * 64 + 2 * lane + 1)};
                            if (rot) fwht_warp<2>(r, lane);
                            const bool w = (g & 7) == 0;
                            q4_warp<2>(r, lane, w ? kv_nib(VB, C.max_ctx, kvh, pos) + 32 * c : nullptr, kv_sc(VB, C.max_ctx, kvh, pos) + 2 * c);
                            x64[256 + 2 * lane] = r[0]; x64[256 + 2 * lane + 1] = r[1]; }
                    }
                    __syncthreads();
                    float* pa = x64 + 320;
                    if (LG) {   // contexto longo (n > MAXP): flash-decoding por cabeca kv, depois cada SM junta a sua cabeca
                        attn_gqa<KQ>(A_, lp, C.scr, C.err, C.max_ctx, L, n, g, c, xp, x64, bm, rot, C.flags & F_QSA);   // saida em pa
                        ST(9);   // perfil: o trecho "scores" leva a atencao longa inteira
                    } else {
                    if (KQ) {   // q4_0: a lane le os bytes [4 lane, 4 lane + 4) da celula = elementos qo + i e qo + 16 + i
                        const int qo = 32 * (lane >> 2) + 4 * (lane & 3);
                        const float4 q0 = ld4(qn + qo), q1 = ld4(qn + qo + 16);
                        const float sk = dot44(ld4(x64 + qo), q0) + dot44(ld4(x64 + qo + 16), q1);
                        const unsigned char* KN4 = kv_nib(PTR(void*, st), C.max_ctx, kvh, 0); const __half* KS4 = kv_sc(PTR(void*, st), C.max_ctx, kvh, 0);
                        for (int m = wid; 4 * m + c < n; m += 4 * NWP) {
                            unsigned v[4]; unsigned short dv[4];
#pragma unroll
                            for (int b = 0; b < 4; b++) { const size_t j = 4 * (m + b * NWP) + c < n ? 4 * (m + b * NWP) + c : pos;
                                v[b] = __ldcs((const unsigned*)(KN4 + j * 128) + lane); dv[b] = __ldcs((const unsigned short*)KS4 + j * 8 + (lane >> 2)); }
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (m + b * NWP) + c;
                                if (j < n) {
                                    const float kk[8] = {q4n(v[b], 0), q4n(v[b], 8), q4n(v[b], 16), q4n(v[b], 24), q4n(v[b], 4), q4n(v[b], 12), q4n(v[b], 20), q4n(v[b], 28)};
                                    float s = dot8(kk, q0, q1) * __half2float(__ushort_as_half(dv[b]));
                                    s = wsum(j == (int)pos ? sk : s); if (lane == 0) G3[j] = s * 0.0625f; } }
                        }
                    } else
                    {   // scores das posicoes j = 4 m + c, 4 por rodada do warp; a posicao nova vem da smem
                        const float4 q0 = ld4(qn + lane * 8), q1 = ld4(qn + lane * 8 + 4);
                        const float sk = dot44(ld4(x64 + lane * 8), q0) + dot44(ld4(x64 + lane * 8 + 4), q1);
                        for (int m = wid; 4 * m + c < n; m += 4 * NWP) {
                            uint4 v[4];
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (m + b * NWP) + c; v[b] = __ldcs((const uint4*)(K16 + (size_t)(j < n ? j : (int)pos) * 256) + lane); }
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (m + b * NWP) + c;
                                if (j < n) {
                                    const float kk[8] = {hlo(v[b].x), hhi(v[b].x), hlo(v[b].y), hhi(v[b].y), hlo(v[b].z), hhi(v[b].z), hlo(v[b].w), hhi(v[b].w)};
                                    float s = dot8(kk, q0, q1);
                                    s = wsum(j == (int)pos ? sk : s); if (lane == 0) G3[j] = s * 0.0625f; } }
                        }
                    }
                    arrive(A_ + OCS + g * 8, true); ST(9);
                    wait(A_ + OCS + g * 8, 4);
                    float* pr = xp;
                    {   // softmax sobre as n posicoes, replicado nos 4 SMs do grupo
                        float s[MAXP / NT], m = -3e38f, z = 0.f;
#pragma unroll
                        for (int i = 0; i < MAXP / NT; i++) { s[i] = i * NT + tid < n ? __ldcg(G3 + i * NT + tid) : -3e38f; m = fmaxf(m, s[i]); }
                        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                        if (lane == 0) bm[wid] = m;
                        __syncthreads();
                        m = bm[0]; for (int w = 1; w < NWP; w++) m = fmaxf(m, bm[w]);
#pragma unroll
                        for (int i = 0; i < MAXP / NT; i++) { s[i] = i * NT + tid < n ? __expf(s[i] - m) : 0.f; z += s[i]; }
                        z = wsum(z); if (lane == 0) bm[32 + wid] = z;
                        __syncthreads();
                        z = 0.f; for (int w = 0; w < NWP; w++) z += bm[32 + w];
                        z = 1.f / z;
#pragma unroll
                        for (int i = 0; i < MAXP / NT; i++) if (i * NT + tid < n) pr[i * NT + tid] = s[i] * z;
                    }
                    __syncthreads();
                    if (KQ) {   // q4_0: 8 lanes x 4 B = os 2 blocos das minhas 64 dims; dims locais do + i e do + 16 + i
                        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        const int sub = lane >> 3, l7 = lane & 7, do_ = 32 * (l7 >> 2) + 4 * (l7 & 3);
                        const unsigned char* VN4 = kv_nib(PTR(void*, cst), C.max_ctx, kvh, 0) + 32 * c + 4 * l7; const __half* VS4 = kv_sc(PTR(void*, cst), C.max_ctx, kvh, 0) + 2 * c + (l7 >> 2);
                        const float* vn = x64 + 256 + do_;
                        for (int r = wid; 4 * r < n; r += 4 * NWP) {
                            unsigned v[4]; unsigned short dv[4];
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (r + b * NWP) + sub; const size_t jj = j < n ? j : pos;
                                v[b] = __ldcs((const unsigned*)(VN4 + jj * 128)); dv[b] = __ldcs((const unsigned short*)VS4 + jj * 8); }
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (r + b * NWP) + sub; const float p = j < n ? pr[j < n ? j : 0] : 0.f; const bool nw = j == (int)pos;
                                const float pd = p * __half2float(__ushort_as_half(dv[b]));
#pragma unroll
                                for (int i = 0; i < 4; i++) { a8[i] = nw ? FMA(p, vn[i], a8[i]) : FMA(pd, q4n(v[b], 8 * i), a8[i]); a8[4 + i] = nw ? FMA(p, vn[16 + i], a8[4 + i]) : FMA(pd, q4n(v[b], 8 * i + 4), a8[4 + i]); } }
                        }
#pragma unroll
                        for (int i = 0; i < 8; i++) { a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 8); a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 16); }
                        if (lane < 8)
#pragma unroll
                            for (int i = 0; i < 4; i++) { pa[wid * 64 + do_ + i] = a8[i]; pa[wid * 64 + do_ + 16 + i] = a8[4 + i]; }
                    } else
                    {   // o[minhas 64 dims] = sum_j p_j V[j]: 4 posicoes por rodada do warp (8 lanes x 16 B cada)
                        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        const int sub = lane >> 3, d8 = (lane & 7) * 8; const __half* vb = V16 + c * 64 + d8; const float* vn = x64 + 256 + d8;
                        for (int r = wid; 4 * r < n; r += 4 * NWP) {
                            uint4 v[4];
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (r + b * NWP) + sub; v[b] = __ldcs((const uint4*)(vb + (size_t)(j < n ? j : (int)pos) * 256)); }
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int j = 4 * (r + b * NWP) + sub; const float p = j < n ? pr[j < n ? j : 0] : 0.f; const bool nw = j == (int)pos;
                                a8[0] = FMA(p, nw ? vn[0] : hlo(v[b].x), a8[0]); a8[1] = FMA(p, nw ? vn[1] : hhi(v[b].x), a8[1]); a8[2] = FMA(p, nw ? vn[2] : hlo(v[b].y), a8[2]); a8[3] = FMA(p, nw ? vn[3] : hhi(v[b].y), a8[3]);
                                a8[4] = FMA(p, nw ? vn[4] : hlo(v[b].z), a8[4]); a8[5] = FMA(p, nw ? vn[5] : hhi(v[b].z), a8[5]); a8[6] = FMA(p, nw ? vn[6] : hlo(v[b].w), a8[6]); a8[7] = FMA(p, nw ? vn[7] : hhi(v[b].w), a8[7]); }
                        }
#pragma unroll
                        for (int i = 0; i < 8; i++) { a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 8); a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 16); if (lane < 8) pa[wid * 64 + d8 + i] = a8[i]; }
                    }
                    }
                    __syncthreads();
                    if (rot) {   // desfaz a rotacao de V nas minhas 64 dims (um bloco de 64) antes do gate; x64[0, 64) esta livre
                        if (tid < 64) { float o = 0.f; for (int w = 0; w < NWP; w++) o += pa[w * 64 + tid]; x64[tid] = o; }
                        __syncthreads();
                        if (wid == 0) { float r[2] = {x64[2 * lane], x64[2 * lane + 1]}; fwht_warp<2>(r, lane); x64[2 * lane] = r[0]; x64[2 * lane + 1] = r[1]; }
                        __syncthreads();
                        if (tid < 64) QX(x64[tid] * sig(gate[tid]));
                    } else
                    if (tid < 64) { float o = 0.f; for (int w = 0; w < NWP; w++) o += pa[w * 64 + tid]; QX(o * sig(gate[tid])); }
                    __syncthreads();
                    ST(10);
                    for (int t = wid; t < 64; t += NWP) red_s64(Y + t * 32 + lane, fx(C8P(oc, t)));
                  }
                } else if (!attn) {   // ---------------- GDN, NC colunas: os GEMV leem o peso uma vez (rowsm); conv e regra delta em sequencia
                    const int hf = c & 1, h = g + 16 * (c >> 1);
                    const int chq = (tid < 32 ? 0 : 2048) + g * 128 + c * 32 + lane, chv = 4096 + h * 128 + hf * 64 + tid;
                    const float4* cwp = PTR(const float4*, cw); float* csp = PTR(float*, cst);
                    float4 cw0 = make_float4(0, 0, 0, 0), cw1 = cw0; float3 cs0 = make_float3(0, 0, 0), cs1 = cs0; float gn = 1.f, dtv = 0.f, sav = 0.f;
                    if (tid < 64) { cw0 = __ldcs(cwp + chq); cw1 = __ldcs(cwp + chv); cs0 = make_float3(__ldcs(csp + chq * 3), __ldcs(csp + chq * 3 + 1), __ldcs(csp + chq * 3 + 2));
                        cs1 = make_float3(__ldcs(csp + chv * 3), __ldcs(csp + chv * 3 + 1), __ldcs(csp + chv * 3 + 2)); gn = __ldcs(PTR(const float*, sn) + hf * 64 + tid); }
                    if (!hf && tid == 1) { dtv = __ldcs(PTR(const float*, dt) + h); sav = __ldcs(PTR(const float*, sa) + h); }
                    cp_wait_all();
                    // q e k: coluna 0 em la [0, 64), coluna j em x64 + (j - 1) 128; beta / alpha em + 64 / + 65 (warps 2j, 2j + 1)
                    rowsm<13, NC, 4>(qw, mw + (size_t)(512 + g * 32 + c * 8) * T13, 2, 4, X, ZS, la, x64, 128, (float*)hcb);
                    if (!hf) { const u8* ba = PTR(const u8*, mb);
                        for (int j = 0; j < NC; j++) { float* o = j ? x64 + (j - 1) * 128 + 64 : la + 64;
                            rows<8, true, true, true>(ba + (size_t)h * T8, 1, 32, X + j * ZS, o, (wid + 16 - 2 * j) & 15, lane);
                            rows<8, true, true, true>(ba + (size_t)(32 + h) * T8, 1, 32, X + j * ZS, o + 1, (wid + 15 - 2 * j) & 15, lane); } }
                    __syncthreads();
                    if (tid < 64) { float3 w = cs0;   // janela da conv deslizando pelas colunas; o estado final e o da ultima
                        for (int j = 0; j < NC; j++) { const float x = (j ? x64 + (j - 1) * 128 : la)[tid];
                            ((float*)(A_ + j * CW + OGQ) + g * 264)[(tid < 32 ? 0 : 128) + c * 32 + lane] = silu(FMA(cw0.w, x, FMA(cw0.z, w.z, FMA(cw0.y, w.y, cw0.x * w.x))));
                            w = make_float3(w.y, w.z, x);
                            if (j == 0) { csp[chq * 3] = w.x; csp[chq * 3 + 1] = w.y; csp[chq * 3 + 2] = w.z; }   // estado depois da coluna 0
                            else C.pend[PD_CONV(L, j) + chq] = x; } }
                    if (!hf && tid < 2) for (int j = 0; j < NC; j++) { const float* b_ = j ? x64 + (j - 1) * 128 + 64 : la + 64;
                        float v = sig(b_[0]); if (tid) { const float a = b_[1] + dtv; v = expf((a > 20.f ? a : log1pf(expf(a))) * sav); }
                        ((float*)(A_ + j * CW + OGQ) + g * 264)[256 + (c >> 1) * 2 + tid] = v; if (j) C.pend[PD_BD(L, j) + h * 2 + tid] = v; }
                    arrive(A_ + OCG + g * 8, true); ST(6);
                    rowsm<13, NC, 4>(mw + (size_t)(1024 + h * 32 + hf * 16) * T13, nullptr, 4, 4, X, ZS, la, x64, 128, (float*)hcb);        // v
                    rowsm<13, NC, 4>(mw + (size_t)(2048 + h * 32 + hf * 16) * T13, nullptr, 4, 4, X, ZS, la + 64, x64 + 64, 128, (float*)hcb);   // z
                    stage(L, 1, 2);   // a hcb (troca do rowsm) esta livre: hc_down do MoE
                    ST(7); wait(A_ + OCG + g * 8, 4); ST(8);
                    // scratch na regiao das imagens (ja consumidas): q;k da coluna j em S + 256 j, o em 2048 + 64 j, x do ssm_out em
                    // 2560 + 64 j, beta / d em 3072 + 2 j, rq / rk / somas de o^2 em 3088 + 4 j
                    float* S = (float*)X;
                    for (int i = tid; i < 256 * NC; i += NT) S[i] = __ldcg((const float*)(A_ + (i >> 8) * CW + OGQ) + g * 264 + (i & 255));
                    if (tid < 2 * NC) S[3072 + tid] = __ldcg((const float*)(A_ + (tid >> 1) * CW + OGQ) + g * 264 + 256 + (c >> 1) * 2 + (tid & 1));
                    if (tid < 64) { float3 w = cs1;
                        for (int j = 0; j < NC; j++) { float* vj = j ? x64 + (j - 1) * 128 : la; const float x = vj[tid];
                            vj[tid] = silu(FMA(cw1.w, x, FMA(cw1.z, w.z, FMA(cw1.y, w.y, cw1.x * w.x)))); w = make_float3(w.y, w.z, x);
                            if (j == 0) { csp[chv * 3] = w.x; csp[chv * 3 + 1] = w.y; csp[chv * 3 + 2] = w.z; }
                            else C.pend[PD_CONV(L, j) + chv] = x; } }
                    __syncthreads();
                    if (wid < 2 * NC) { const int j = wid >> 1; const float4 v = ld4(S + j * 256 + (wid & 1) * 128 + lane * 4); const float s = wsum(dot44(v, v)); if (lane == 0) S[3088 + j * 4 + (wid & 1)] = rsqrtf(s + 1e-6f); }
                    __syncthreads();
                    {   // regra delta: a coluna S[:, col] fica em registradores pelas NC colunas e volta a memoria uma vez
                        void* st = PTR(void*, st); const size_t sb = (size_t)(h * 128 + hf * 64) * 32; const bool g16 = C.flags & F_G16;
                        for (int col = wid; col < 64; col += NWP) {
                            float4 s = ld_s4(st, sb + col * 32 + lane, g16);
#pragma unroll 1
                            for (int j = 0; j < NC; j++) {
                                const float* qj = S + j * 256; const float rq = S[3088 + j * 4], rk = S[3088 + j * 4 + 1], be = S[3072 + 2 * j], dd = S[3072 + 2 * j + 1];
                                float4 k4 = ld4(qj + 128 + lane * 4), q4 = ld4(qj + lane * 4);
                                k4.x *= rk; k4.y *= rk; k4.z *= rk; k4.w *= rk; q4.x *= rq; q4.y *= rq; q4.z *= rq; q4.w *= rq;
                                const float kv = wsum(dot44(s, k4)), dl = FMA(-dd, kv, (j ? x64 + (j - 1) * 128 : la)[col]) * be;
                                s.x = FMA(k4.x, dl, dd * s.x); s.y = FMA(k4.y, dl, dd * s.y); s.z = FMA(k4.z, dl, dd * s.z); s.w = FMA(k4.w, dl, dd * s.w);
                                const float o = wsum(dot44(s, q4));
                                if (lane == 0) S[2048 + j * 64 + col] = o * 0.08838834764831845f;
                                if (j == 0) st_s4(st, sb + col * 32 + lane, s, g16);   // S depois da coluna 0; as outras: s6_commit
                                if (g16) s = rn_s4(s);
                            }
                        }
                    }
                    __syncthreads();
                    if (wid < 2 * NC) { const float* o = S + 2048 + (wid >> 1) * 64 + (wid & 1) * 32; const float s = wsum(o[lane] * o[lane]); if (lane == 0) S[3088 + (wid >> 1) * 4 + 2 + (wid & 1)] = s; }
                    if (tid < 64) for (int j = 0; j < NC; j++) S[2560 + j * 64 + tid] = S[2048 + j * 64 + tid] * sig((j ? x64 + (j - 1) * 128 : la)[64 + tid]) * gn;
                    __syncthreads();
                    if (tid < NC) red_f32((float*)(A_ + tid * CW + OG2) + h, S[3088 + tid * 4 + 2] + S[3088 + tid * 4 + 3]);
                    arrive(A_ + OCH + h * 8, true); ST(9);
                    ST(10); wait(A_ + OCH + h * 8, 2);
                    float rs[NC];
#pragma unroll
                    for (int j = 0; j < NC; j++) rs[j] = rsqrtf(__ldcg((const float*)(A_ + j * CW + OG2) + h) * (1.f / 128.f) + C.eps);
                    for (int t = wid; t < 64; t += NWP) { float v[NC]; c8pn<NC>(oc, t, lane, S + 2560, 64, v);
#pragma unroll
                        for (int j = 0; j < NC; j++) red_s64((u64*)(A_ + j * CW + OY) + t * 32 + lane, fx(v[j] * rs[j])); }
                    __syncthreads(); stage(L, 1, 1);   // scratch consumido: hc_up do MoE
                } else {   // ---------------- atencao, NC colunas: a coluna j esta na posicao pos + j
                    // curto (f16 ou q4_0): scores / softmax / P*V das n + j posicoes aqui; longo (f16 ou q4_0): o attn_gqa (e o QSA) de
                    // cada coluna em sequencia, com a regiao de acumuladores da coluna e um scr por coluna (SJ: sx + (j - 1) zs)
                    const int kvh = g >> 3;
                    auto SJ = [&](int j) { return j ? C.sx + (size_t)(j - 1) * (LG ? (size_t)C.zs : (size_t)1024) : C.scr; };
                    cp_wait_all();
                    rowsm<8, NC, 4>(qw, nullptr, 4, 4, X, ZS, la, x64, 128, (float*)hcb);                                          // q
                    rowsm<8, NC, 16>(mw + (size_t)(8192 + eb * 16) * T8, nullptr, 1, 1, X, ZS, la + 64, x64 + 64, 128, (float*)hcb);   // k/v novos
                    for (int i = tid; i < 80 * NC; i += NT) { const int j = i / 80, r = i % 80; const float v = (j ? x64 + (j - 1) * 128 : la)[r];
                        if (r < 64) ((float*)(A_ + j * CW + OGQ) + g * 264)[c * 64 + r] = v; else SJ(j)[eb * 16 + r - 64] = v; }
                    arrive(A_ + OCG + g * 8, true); arrive(A_ + OC + 16 * EKV, true);
                    if constexpr (LG) { for (int j = 1; j < NC; j++) arrive(A_ + j * CW + OCG + g * 8, true); }   // o attn_gqa da coluna j espera o q no contador dela
                    ST(6);
                    rowsm<8, NC, 4>(mw + (size_t)(g * 512 + 256 + c * 64) * T8, nullptr, 4, 4, X, ZS, gate, x64 + 896, 64, (float*)hcb);   // gate
                    stage(L, 1, 2);
                    if constexpr (LG) { if (C.flags & F_QSA) {   // QSA: as 10 linhas do indexer de cada coluna (a da coluna em xp), para o scr dela
                        const u8* iw = PTR(const u8*, pad[0]);
                        for (int j = 0; j < NC; j++) {
                            if (j) { __syncthreads(); for (int i = tid; i < 512; i += NT) ((float4*)xp)[i] = __ldcg((const float4*)(A_ + j * CW + OA) + i); __syncthreads(); }
                            float* IX = SJ(j) + SCR_IX;
                            for (int r = wid; r < IXR / NWK; r += NWP) { const int row = eb * (IXR / NWK) + r; const float v = ix_row(iw + (size_t)row * 4096, xp, lane); if (lane == 0) IX[row] = v; }
                            arrive(A_ + j * CW + OCH + 32, true);
                        } } }
                    ST(7); wait(A_ + OCG + g * 8, 4); wait(A_ + OC + 16 * EKV, NWK); ST(8);
                    // scratch (imagens consumidas): q da coluna j em S + 256 j, k novo em 2048 + 256 j, v novo (minhas 64) em
                    // 4096 + 64 j, gate em 4608 + 64 j, x do attn_output em 5120 + 64 j
                    float* S = (float*)X;
                    if (tid < 64) for (int j = 0; j < NC; j++) S[4608 + j * 64 + tid] = (j ? x64 + 896 + (j - 1) * 64 : gate)[tid];
                    __half* K16 = PTR(__half*, st) + (size_t)kvh * C.max_ctx * 256; __half* V16 = PTR(__half*, cst) + (size_t)kvh * C.max_ctx * 256;
                    const bool rot = KQ && (C.flags & F_ROT);
                    {   // fase A das NC colunas juntas (norm, rope na posicao pos + j, a celula nova no cache): as contas de cada
                        // elemento sao as do passo T = 1, so as barreiras sao uma vez para as NC colunas. q da coluna j em S + 256 j,
                        // k em S + 2048 + 256 j, v (minhas 64) em S + 4096 + 64 j; rms de q / k da coluna j em bm[2 j], bm[2 j + 1]
                        const float* gqp = PTR(const float*, cw); const float* gkp = PTR(const float*, dt);
                        for (int i = tid; i < NC * 256; i += NT) { const int j = i >> 8, d = i & 255;
                            S[i] = __ldcg((const float*)(A_ + j * CW + OGQ) + g * 264 + d); S[2048 + i] = __ldcg(SJ(j) + kvh * 256 + d); }
                        for (int i = tid; i < NC * 64; i += NT) S[4096 + i] = h2f(__ldcg(SJ(i >> 6) + 512 + kvh * 256 + c * 64 + (i & 63)));
                        __syncthreads();
                        if (wid < 2 * NC) { const float* v = S + (wid & 1) * 2048 + (wid >> 1) * 256; const float4 a = ld4(v + lane * 8), b = ld4(v + lane * 8 + 4);
                            const float s = wsum(dot44(a, a) + dot44(b, b)); if (lane == 0) bm[wid] = rsqrtf(s * (1.f / 256.f) + 1e-6f); }
                        __syncthreads();
                        for (int i = tid; i < NC * 256; i += NT) { const int j = i >> 8, d = i & 255;
                            S[i] *= bm[2 * j] * __ldcg(gqp + d); S[2048 + i] *= bm[2 * j + 1] * __ldcg(gkp + d); }
                        __syncthreads();
                        for (int i = tid; i < NC * 32; i += NT) { const int j = i >> 5, p = i & 31; const u32 pj = pos + j;
                            float sn, cs; sincosf((float)(pj - g_rdel) * powf(1e7f, -(float)p * (1.f / 32.f)), &sn, &cs);
                            float* q = S + j * 256; float* k = S + 2048 + j * 256;
                            const float q0 = q[p], q1 = q[p + 32], k0 = k[p], k1 = k[p + 32];
                            q[p] = q0 * cs - q1 * sn; q[p + 32] = q0 * sn + q1 * cs; k[p] = k0 * cs - k1 * sn; k[p + 32] = k0 * sn + k1 * cs; }
                        __syncthreads();
                        if constexpr (!KQ) {
                            for (int i = tid; i < NC * 256; i += NT) { const int j = i >> 8, d = i & 255; const u32 pj = pos + j;
                                const __half kh = __float2half(S[2048 + i]); S[2048 + i] = __half2float(kh);
                                if (c == 0 && (g & 7) == 0) { K16[(size_t)pj * 256 + d] = kh; V16[(size_t)pj * 256 + d] = __float2half(__ldcg(SJ(j) + 512 + kvh * 256 + d)); } }
                        } else {   // q4_0: K da coluna j no warp j, as minhas 64 dims de V no warp 8 + j (rodados e quantizados)
                            void *KB = PTR(void*, st), *VB = PTR(void*, cst);
                            if (wid < NC) { const int j = wid; const u32 pj = pos + j; float* k = S + 2048 + j * 256; float r[8];
#pragma unroll
                                for (int i = 0; i < 8; i++) r[i] = k[lane * 8 + i];
                                if (rot) fwht_warp<8>(r, lane);
                                const bool w = c == 0 && (g & 7) == 0;
                                q4_warp<8>(r, lane, w ? kv_nib(KB, C.max_ctx, kvh, pj) : nullptr, kv_sc(KB, C.max_ctx, kvh, pj));
#pragma unroll
                                for (int i = 0; i < 8; i++) k[lane * 8 + i] = r[i];
                                if constexpr (!LG) { if (rot) {   // curto q4_0: o q da coluna rodado no lugar (o warp 1 do passo T = 1)
                                    float* q = S + j * 256;
#pragma unroll
                                    for (int i = 0; i < 8; i++) r[i] = q[lane * 8 + i];
                                    fwht_warp<8>(r, lane);
#pragma unroll
                                    for (int i = 0; i < 8; i++) q[lane * 8 + i] = r[i]; } } }
                            else if (wid >= 8 && wid < 8 + NC) { const int j = wid - 8; const u32 pj = pos + j; const float* VN = SJ(j) + 512 + kvh * 256;
                                float r[2] = {__ldcg(VN + c * 64 + 2 * lane), __ldcg(VN + c * 64 + 2 * lane + 1)};
                                if (rot) fwht_warp<2>(r, lane);
                                const bool w = (g & 7) == 0;
                                q4_warp<2>(r, lane, w ? kv_nib(VB, C.max_ctx, kvh, pj) + 32 * c : nullptr, kv_sc(VB, C.max_ctx, kvh, pj) + 2 * c);
                                if constexpr (!LG) { S[4096 + j * 64 + 2 * lane] = r[0]; S[4096 + j * 64 + 2 * lane + 1] = r[1]; } }   // curto: o v novo como o cache guarda
                        }
                        if constexpr (LG) {   // o q pronto da minha cabeca (rodado com KV q4_0) para o attn_gqa_part das colunas: scr da coluna
                                              // + 1024 + 256 g (o espaco dos scores do caminho curto); visivel depois da barreira EKV
                            __syncthreads();
                            if (wid < NC && c == 0) { const int j = wid; float r[8];
#pragma unroll
                                for (int i = 0; i < 8; i++) r[i] = S[j * 256 + lane * 8 + i];
                                if (rot) fwht_warp<8>(r, lane);
                                float* qd = SJ(j) + 1024 + g * 256 + lane * 8;
#pragma unroll
                                for (int i = 0; i < 8; i++) qd[i] = r[i]; }
                        }
                    }
                    // as celulas pos .. pos + NC - 2 que as colunas seguintes leem do cache: grade inteira (contador EKV da coluna 1)
                    arrive(A_ + CW + OC + 16 * EKV, true); wait(A_ + CW + OC + 16 * EKV, NWK);
                    if constexpr (LG) {   // longo: flash-decoding (e QSA) das NC colunas numa chamada; saida em S + 5120 + 64 j
                    ST(8);   // perfil: "espera do grupo" inclui a fase A e a barreira EKV; "scores" = QSA; "softmax + V" = partes + comb
                    qsa_nc<NC>(A_, lp, C.scr, C.sx, C.zs, C.err, L, n, g, c, xp, x64, C.flags & F_QSA, S);
                    ST(9);
                    attn_nc_part<KQ, NC>(A_, lp, C.scr, C.sx, C.zs, C.err, C.max_ctx, L, n, g, c, xp, x64, bm, rot, S);
                    } else {
                    for (int j = 0; j < NC; j++) {   // fase B: scores das n + j posicoes
                        const int nj = n + j, pj = (int)pos + j;
                        float* G3 = j ? C.sx + (NC - 1) * 1024 + ((j - 1) * 16 + g) * MAXP : C.scr + 1024 + g * MAXP;
                        if constexpr (KQ) {   // q4_0: a conta do passo T = 1 na posicao pj (q e k novo rodados em S)
                            const int qo = 32 * (lane >> 2) + 4 * (lane & 3);
                            const float4 q0 = ld4(S + j * 256 + qo), q1 = ld4(S + j * 256 + qo + 16);
                            const float sk = dot44(ld4(S + 2048 + j * 256 + qo), q0) + dot44(ld4(S + 2048 + j * 256 + qo + 16), q1);
                            const unsigned char* KN4 = kv_nib(PTR(void*, st), C.max_ctx, kvh, 0); const __half* KS4 = kv_sc(PTR(void*, st), C.max_ctx, kvh, 0);
                            for (int m = wid; 4 * m + c < nj; m += 4 * NWP) {
                                unsigned v[4]; unsigned short dv[4];
#pragma unroll
                                for (int b = 0; b < 4; b++) { const size_t i = 4 * (m + b * NWP) + c < nj ? 4 * (m + b * NWP) + c : pj;
                                    v[b] = __ldcs((const unsigned*)(KN4 + i * 128) + lane); dv[b] = __ldcs((const unsigned short*)KS4 + i * 8 + (lane >> 2)); }
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int i = 4 * (m + b * NWP) + c;
                                    if (i < nj) {
                                        const float kk[8] = {q4n(v[b], 0), q4n(v[b], 8), q4n(v[b], 16), q4n(v[b], 24), q4n(v[b], 4), q4n(v[b], 12), q4n(v[b], 20), q4n(v[b], 28)};
                                        float s = dot8(kk, q0, q1) * __half2float(__ushort_as_half(dv[b]));
                                        s = wsum(i == pj ? sk : s); if (lane == 0) G3[i] = s * 0.0625f; } }
                            }
                            continue;
                        }
                        const float4 q0 = ld4(S + j * 256 + lane * 8), q1 = ld4(S + j * 256 + lane * 8 + 4);
                        const float sk = dot44(ld4(S + 2048 + j * 256 + lane * 8), q0) + dot44(ld4(S + 2048 + j * 256 + lane * 8 + 4), q1);
                        for (int m = wid; 4 * m + c < nj; m += 4 * NWP) {
                            uint4 v[4];
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int i = 4 * (m + b * NWP) + c; v[b] = __ldcs((const uint4*)(K16 + (size_t)(i < nj ? i : pj) * 256) + lane); }
#pragma unroll
                            for (int b = 0; b < 4; b++) { const int i = 4 * (m + b * NWP) + c;
                                if (i < nj) {
                                    const float kk[8] = {hlo(v[b].x), hhi(v[b].x), hlo(v[b].y), hhi(v[b].y), hlo(v[b].z), hhi(v[b].z), hlo(v[b].w), hhi(v[b].w)};
                                    float s = dot8(kk, q0, q1);
                                    s = wsum(i == pj ? sk : s); if (lane == 0) G3[i] = s * 0.0625f; } }
                        }
                    }
                    arrive(A_ + OCS + g * 8, true); ST(9);
                    wait(A_ + OCS + g * 8, 4);
                    float* pr = xp; float* pa = x64 + 320;
                    for (int j = 0; j < NC; j++) {
                        const int nj = n + j, pj = (int)pos + j;
                        const float* G3 = j ? C.sx + (NC - 1) * 1024 + ((j - 1) * 16 + g) * MAXP : C.scr + 1024 + g * MAXP;
                        {   // softmax sobre as nj posicoes, replicado nos 4 SMs do grupo
                            float s[MAXP / NT], m = -3e38f, z = 0.f;
#pragma unroll
                            for (int i = 0; i < MAXP / NT; i++) { s[i] = i * NT + tid < nj ? __ldcg(G3 + i * NT + tid) : -3e38f; m = fmaxf(m, s[i]); }
                            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                            if (lane == 0) bm[wid] = m;
                            __syncthreads();
                            m = bm[0]; for (int w = 1; w < NWP; w++) m = fmaxf(m, bm[w]);
#pragma unroll
                            for (int i = 0; i < MAXP / NT; i++) { s[i] = i * NT + tid < nj ? __expf(s[i] - m) : 0.f; z += s[i]; }
                            z = wsum(z); if (lane == 0) bm[32 + wid] = z;
                            __syncthreads();
                            z = 0.f; for (int w = 0; w < NWP; w++) z += bm[32 + w];
                            z = 1.f / z;
#pragma unroll
                            for (int i = 0; i < MAXP / NT; i++) if (i * NT + tid < nj) pr[i * NT + tid] = s[i] * z;
                        }
                        __syncthreads();
                        if constexpr (KQ) {   // q4_0: o P*V do passo T = 1 na posicao pj; a celula pj vem da smem (S + 4096 + 64 j)
                            float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            const int sub = lane >> 3, l7 = lane & 7, do_ = 32 * (l7 >> 2) + 4 * (l7 & 3);
                            const unsigned char* VN4 = kv_nib(PTR(void*, cst), C.max_ctx, kvh, 0) + 32 * c + 4 * l7; const __half* VS4 = kv_sc(PTR(void*, cst), C.max_ctx, kvh, 0) + 2 * c + (l7 >> 2);
                            const float* vn = S + 4096 + j * 64 + do_;
                            for (int r = wid; 4 * r < nj; r += 4 * NWP) {
                                unsigned v[4]; unsigned short dv[4];
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int i = 4 * (r + b * NWP) + sub; const size_t ii = i < nj ? i : pj;
                                    v[b] = __ldcs((const unsigned*)(VN4 + ii * 128)); dv[b] = __ldcs((const unsigned short*)VS4 + ii * 8); }
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int i = 4 * (r + b * NWP) + sub; const float p = i < nj ? pr[i < nj ? i : 0] : 0.f; const bool nw = i == pj;
                                    const float pd = p * __half2float(__ushort_as_half(dv[b]));
#pragma unroll
                                    for (int k = 0; k < 4; k++) { a8[k] = nw ? FMA(p, vn[k], a8[k]) : FMA(pd, q4n(v[b], 8 * k), a8[k]); a8[4 + k] = nw ? FMA(p, vn[16 + k], a8[4 + k]) : FMA(pd, q4n(v[b], 8 * k + 4), a8[4 + k]); } }
                            }
#pragma unroll
                            for (int k = 0; k < 8; k++) { a8[k] += __shfl_xor_sync(0xffffffffu, a8[k], 8); a8[k] += __shfl_xor_sync(0xffffffffu, a8[k], 16); }
                            if (lane < 8)
#pragma unroll
                                for (int k = 0; k < 4; k++) { pa[wid * 64 + do_ + k] = a8[k]; pa[wid * 64 + do_ + 16 + k] = a8[4 + k]; }
                            __syncthreads();
                            float* o = S + 5120 + j * 64;
                            if (tid < 64) { float v = 0.f; for (int w = 0; w < NWP; w++) v += pa[w * 64 + tid]; o[tid] = v; }
                            if (rot) {   // desfaz a rotacao de V nas minhas 64 dims antes do gate
                                __syncthreads();
                                if (wid == 0) { float r2[2] = {o[2 * lane], o[2 * lane + 1]}; fwht_warp<2>(r2, lane); o[2 * lane] = r2[0]; o[2 * lane + 1] = r2[1]; }
                                __syncthreads();
                            }
                            if (tid < 64) o[tid] = o[tid] * sig(S[4608 + j * 64 + tid]);
                            __syncthreads();
                            continue;
                        }
                        {   // o[minhas 64 dims] = sum_i p_i V[i]; a celula pos + j vem da smem
                            float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            const int sub = lane >> 3, d8 = (lane & 7) * 8; const __half* vb = V16 + c * 64 + d8; const float* vn = S + 4096 + j * 64 + d8;
                            for (int r = wid; 4 * r < nj; r += 4 * NWP) {
                                uint4 v[4];
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int i = 4 * (r + b * NWP) + sub; v[b] = __ldcs((const uint4*)(vb + (size_t)(i < nj ? i : pj) * 256)); }
#pragma unroll
                                for (int b = 0; b < 4; b++) { const int i = 4 * (r + b * NWP) + sub; const float p = i < nj ? pr[i < nj ? i : 0] : 0.f; const bool nw = i == pj;
                                    a8[0] = FMA(p, nw ? vn[0] : hlo(v[b].x), a8[0]); a8[1] = FMA(p, nw ? vn[1] : hhi(v[b].x), a8[1]); a8[2] = FMA(p, nw ? vn[2] : hlo(v[b].y), a8[2]); a8[3] = FMA(p, nw ? vn[3] : hhi(v[b].y), a8[3]);
                                    a8[4] = FMA(p, nw ? vn[4] : hlo(v[b].z), a8[4]); a8[5] = FMA(p, nw ? vn[5] : hhi(v[b].z), a8[5]); a8[6] = FMA(p, nw ? vn[6] : hlo(v[b].w), a8[6]); a8[7] = FMA(p, nw ? vn[7] : hhi(v[b].w), a8[7]); }
                            }
#pragma unroll
                            for (int i = 0; i < 8; i++) { a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 8); a8[i] += __shfl_xor_sync(0xffffffffu, a8[i], 16); if (lane < 8) pa[wid * 64 + d8 + i] = a8[i]; }
                        }
                        __syncthreads();
                        if (tid < 64) { float o = 0.f; for (int w = 0; w < NWP; w++) o += pa[w * 64 + tid]; S[5120 + j * 64 + tid] = o * sig(S[4608 + j * 64 + tid]); }
                        __syncthreads();
                    }
                    }
                    ST(10);
                    for (int t = wid; t < 64; t += NWP) { float v[NC]; c8pn<NC>(oc, t, lane, S + 5120, 64, v);
#pragma unroll
                        for (int j = 0; j < NC; j++) red_s64((u64*)(A_ + j * CW + OY) + t * 32 + lane, fx(v[j])); }
                    __syncthreads(); stage(L, 1, 1);
                }
              }
              arrive(A_ + OC + 16 * E4, wk); ST(11);
            } else {   // ---------------- MoE: router (nsm SMs) -> shared expert (nsh SMs) -> top-k -> 64 colunas de um expert
                float* LG = (float*)(A_ + OLG); u64* Z = (u64*)(A_ + OZ);
                if constexpr (NC == 1) {
                    cp_wait_all(); rows<0, false, false>(hcb, nr * 16, 512, xp, la, wid, lane);
                    __syncthreads();
                    if (tid < nr) LG[r0 + tid] = la[tid];
                } else {   // um warp por coluna, as nr linhas em sequencia: o x da coluna (da L2; coluna 0 em xp) lido uma vez por SM
                           // para os registradores (antes cada (linha, coluna) relia os 8 KiB da L2). A conta do rows<0> com U = 512:
                           // 16 tiles da linha da smem, a mesma soma por lane e a mesma borboleta
                    cp_wait_all();
                    if (wid < NC) {
                        const int jc = wid;
                        const float4* xg = (const float4*)(A_ + jc * CW + OA + 2048);
                        float4 xv[16];
#pragma unroll
                        for (int it = 0; it < 16; it++) xv[it] = jc ? __ldcg(xg + it * 32 + lane) : ld4(xp + (it * 32 + lane) * 4);
                        for (int g = 0; g < nr; g++) {
                            float acc = 0.f;
#pragma unroll
                            for (int it = 0; it < 16; it++) {
                                const uint4 w = *((const uint4*)(hcb + (g * 16 + it) * 512) + lane); const float4 x = xv[it];
                                acc += FMA(__uint_as_float(w.w), x.w, FMA(__uint_as_float(w.z), x.z, FMA(__uint_as_float(w.y), x.y, __uint_as_float(w.x) * x.x)));
                            }
                            for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                            if (lane == 0) ((float*)(A_ + jc * CW + OLG))[r0 + g] = acc;
                        }
                    }
                }
                arrive(A_ + OC + 16 * E5, true); ST(18);
                // shared expert: blocos b = j, j + nsh, ... de 32 dims; o x de cada um (f32 e int8) no fim da hcb, que nos aux
                // so recebe o router adiantado (<= 4 x 8 KiB, no inicio)
                const int j = sm - NWK;
                float* sxo = (float*)(hcb + HCB - 4096); int* sq8 = (int*)(hcb + HCB - 4096 + NSH * 128); float* sds = (float*)(hcb + HCB - 4096 + NSH * 160);
                if constexpr (NC == 1) {
                if (sh) for (int b = j, k = 0; b < NSH; b += nsh, k++) {
                    const u8* sg = PTR(const u8*, sgu);
                    if (k) __syncthreads();   // la do bloco anterior ja consumido
                    ROWS8(true, sg + (size_t)(b * 32) * T8, 32, la, wid); ROWS8(true, sg + (size_t)(512 + b * 32) * T8, 32, la + 32, wid);   // gate e up das 32 dims
                    __syncthreads(); if (tid < 32) QXT(silu(la[tid]) * la[32 + tid], sxo + 32 * k, sq8 + 8 * k, sds + k); }
                } else if (sh) {   // nsh = 16 (s6.rs), um bloco por aux; gate/up de NC colunas com o peso lido uma vez, um x por coluna
                    const u8* sg = PTR(const u8*, sgu);
                    rowsm<8, NC, 4>(sg + (size_t)(j * 32) * T8, sg + (size_t)(512 + j * 32) * T8, 2, 4, X, ZS, la, x64, 64, (float*)hcb);   // troca: router ja lido
                    if (tid < 32) for (int jc = 0; jc < NC; jc++) { const float* gj = jc ? x64 + (jc - 1) * 64 : la; QXT(silu(gj[tid]) * gj[32 + tid], sxo + 32 * jc, sq8 + 8 * jc, sds + jc); }
                }
                ST(19);
                wait(A_ + OC + 16 * E5, nsm);
                if constexpr (NC > 1) {
                    moe_nc<NC>(C, lp, A_, hcb, xp, L, sm, nsm, nsh, sh, tl ? tls : nullptr);
                } else {
                if (wk) {
                    if (wid == 0) { topk8r(LG, ids, wts, lane); if (lane < 8) { const float e = __expf(wts[lane] - wts[0]); float z = e; for (int o = 4; o; o >>= 1) z += __shfl_xor_sync(0xffu, z, o); wts[lane] = e / z; } }
                    __syncthreads();
                    ST(20);
                    const int ex = ids[eb >> 3], p = eb & 7;
                    const u8* ew = PTR(const u8*, egu) + (size_t)ex * (256 * T23);
                    gu23(ew + (size_t)(16 * p) * T23, ew + (size_t)(128 + 16 * p) * T23, xi8, la, wid, lane);   // gate e up das minhas 64 dims ffn
                    __syncthreads();
                    if (tid < 64) {   // h local, ja com o peso do router; int8 por sub-bloco de 32 (um warp)
                        const float hv = silu(la[tid]) * la[64 + tid] * wts[eb >> 3];
                        const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(hv)))), d = am / 127.f, id = d ? 1.f / d : 0.f;
                        const int q = (int)roundf(hv * id), qs = __reduce_add_sync(0xffffffffu, q);
                        ((signed char*)hq8)[tid] = (signed char)q;
                        if (lane == 0) { hds[wid * 2] = d; hds[wid * 2 + 1] = d * (float)qs; }
                    }
                    __syncthreads(); ST(21);
                    const u8* dw = PTR(const u8*, edn) + (size_t)ex * (128 * T12);
                    for (int t = wid; t < 64; t += NWP) { const int tile = 2 * t + (lane >> 4), row = lane & 15; red_s64(Z + tile * 16 + row, fx(c4dot_r(dw + (size_t)tile * T12, row * 2 + (p >> 2), p & 3, hq8, hds))); }
                } else if (sh) {
                    const float sg = sig(__ldcg(LG + 256));
                    for (int b = j, k = 0; b < NSH; b += nsh, k++) {   // um red por (bloco, linha): a soma nao depende de nsh
                        const u8* sd = PTR(const u8*, sdn) + (size_t)b * (64 * TC8);
                        for (int t = wid; t < 64; t += NWP) red_s64(Z + t * 32 + lane, fx(sg * (x8c ? c8dot8(sd + (size_t)t * TC8, lane, sq8 + 8 * k, sds[k]) : c8dot<true>(sd + (size_t)t * TC8, lane, sxo + 32 * k))));
                    }
                }
                }
                arrive(A_ + OC + 16 * E6, true); ST(22);
                if (wk) stage(L + 1, 0, NC == 1 ? 2 : 0);   // o hc_down da proxima camada entra na espera do z (NC > 1: e o hc_up)
            }
        }
    }
    __syncthreads();
    if (tl) for (int i = tid; i < (NLAY + 1) * NST; i += NT) C.tl[(size_t)sm * (NLAY + 1) * NST + i] = tls[i];
}
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run(Cfg C) { s6_body<false, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long(Cfg C) { s6_body<true, false>(C); }   // s6.rs: pos >= S6_MAX_POS
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4(Cfg C) { s6_body<false, true>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4(Cfg C) { s6_body<true, true>(C); }
// Verificacao de NC colunas (decodificacao especulativa, s6.rs: verify_s6): as posicoes pos .. pos + NC - 1 num lancamento
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run2(Cfg C) { s6_body<false, false, 2>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run3(Cfg C) { s6_body<false, false, 3>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run4(Cfg C) { s6_body<false, false, 4>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run6(Cfg C) { s6_body<false, false, 6>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run8(Cfg C) { s6_body<false, false, 8>(C); }
// caminho curto (pos + NC <= MAXP) com KV q4_0: as contas do s6_run_q4 coluna a coluna
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4_2(Cfg C) { s6_body<false, true, 2>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4_3(Cfg C) { s6_body<false, true, 3>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4_4(Cfg C) { s6_body<false, true, 4>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4_6(Cfg C) { s6_body<false, true, 6>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_q4_8(Cfg C) { s6_body<false, true, 8>(C); }
// caminho longo (pos >= MAXP), KV f16 e q4_0
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long2(Cfg C) { s6_body<true, false, 2>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long3(Cfg C) { s6_body<true, false, 3>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long4(Cfg C) { s6_body<true, false, 4>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long6(Cfg C) { s6_body<true, false, 6>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long8(Cfg C) { s6_body<true, false, 8>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4_2(Cfg C) { s6_body<true, true, 2>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4_3(Cfg C) { s6_body<true, true, 3>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4_4(Cfg C) { s6_body<true, true, 4>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4_6(Cfg C) { s6_body<true, true, 6>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_run_long_q4_8(Cfg C) { s6_body<true, true, 8>(C); }

// ---------------- Rollback da verificacao (docs/mtp-plan.md, Fase 1: resultado)
// s6_accept: o passo greedy aceita os rascunhos enquanto o argmax da coluna j (ids[j]) for o token da coluna j + 1
// (tk[j + 1]); na[0] = a (rascunhos aceitos, 0 .. n - 1), na[1] = o bonus ids[a]. Com amostragem, ids sao as amostras.
extern "C" __global__ void s6_accept(const int* ids, const int* tk, int n, int* na) {
    if (threadIdx.x | blockIdx.x) return;
    int a = 0;
    while (a < n - 1 && ids[a] == tk[a + 1]) a++;
    na[0] = a; na[1] = ids[a];
}
// s6_commit: aplica as colunas 1 .. a (escolhido pelo host: o s6_accept ou menos, num stop no meio) que o s6_runN deixou pendentes (C.pend) ao estado que ele gravou depois da
// coluna 0. As contas sao as do s6_runN coluna a coluna, na mesma ordem (bit a bit com o passo T = 1 daqueles tokens).
// ph 0: S do GDN, um bloco por (camada GDN, cabeca v) = 30 x 32, le o estado da conv sem gravar. ph 1: estado da conv do GDN
// (8192 canais x 30 camadas, 32 blocos de 256 por camada) e o historico da PLE (32 blocos a mais).
extern "C" __global__ void __launch_bounds__(256) s6_commit(Cfg C, int a, int ph) {
    if (a <= 0) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.x;
    if (ph) {
        if (b >= 30 * 32) {   // PLE: deslizamento do historico pelos nrm das colunas aceitas
            const int cch = (b - 30 * 32) * 256 + tid;
            float hh[9];
#pragma unroll
            for (int k = 0; k < 9; k++) hh[k] = C.phist[k * 8192 + cch];
            for (int j = 1; j <= a; j++) {
#pragma unroll
                for (int k = 0; k < 8; k++) hh[k] = hh[k + 1];
                hh[8] = C.pend[PD_PLE(j) + cch];
            }
#pragma unroll
            for (int k = 0; k < 9; k++) C.phist[k * 8192 + cch] = hh[k];
            return;
        }
        const int gi = b >> 5, L = gi / 3 * 4 + gi % 3, ch = (b & 31) * 256 + tid;
        float* csp = (float*)C.lp[L].cst;
        float3 w = make_float3(csp[ch * 3], csp[ch * 3 + 1], csp[ch * 3 + 2]);
        for (int j = 1; j <= a; j++) w = make_float3(w.y, w.z, C.pend[PD_CONV(L, j) + ch]);
        csp[ch * 3] = w.x; csp[ch * 3 + 1] = w.y; csp[ch * 3 + 2] = w.z;
        return;
    }
    __shared__ float K[PD_NC][128], V[PD_NC][128], be[PD_NC], dd[PD_NC], rk[PD_NC];
    const int gi = b >> 5, L = gi / 3 * 4 + gi % 3, h = b & 31, g = h & 15;
    const LP* lp = C.lp + L;
    const float4* cwp = (const float4*)lp->cw; const float* csp = (const float*)lp->cst;
    {   // k da cabeca g (tid < 128) e v da cabeca h (tid >= 128): conv + silu das colunas 1 .. a a partir do estado da coluna 0
        const int ch = tid < 128 ? 2048 + g * 128 + tid : 4096 + h * 128 + tid - 128;
        const float4 cw = cwp[ch];
        float3 w = make_float3(csp[ch * 3], csp[ch * 3 + 1], csp[ch * 3 + 2]);
        float* o = tid < 128 ? &K[0][tid] : &V[0][tid - 128];
        for (int j = 1; j <= a; j++) {
            const float x = C.pend[PD_CONV(L, j) + ch];
            o[j * 128] = silu(FMA(cw.w, x, FMA(cw.z, w.z, FMA(cw.y, w.y, cw.x * w.x))));
            w = make_float3(w.y, w.z, x);
        }
    }
    if (tid >= 1 && tid <= a) { be[tid] = C.pend[PD_BD(L, tid) + h * 2]; dd[tid] = C.pend[PD_BD(L, tid) + h * 2 + 1]; }
    __syncthreads();
    if (wid >= 1 && wid <= a) { const float4 v = ld4(&K[wid][lane * 4]); const float s = wsum(dot44(v, v)); if (lane == 0) rk[wid] = rsqrtf(s + 1e-6f); }
    __syncthreads();
    void* st = (void*)lp->st; const size_t sb = (size_t)h * 128 * 32; const bool g16 = C.flags & F_G16;
    for (int col = wid; col < 128; col += 8) {
        float4 s = ld_s4(st, sb + col * 32 + lane, g16);
        for (int j = 1; j <= a; j++) {
            const float r = rk[j], e = dd[j];
            float4 k4 = ld4(&K[j][lane * 4]);
            k4.x *= r; k4.y *= r; k4.z *= r; k4.w *= r;
            const float kv = wsum(dot44(s, k4)), dl = FMA(-e, kv, V[j][col]) * be[j];
            s.x = FMA(k4.x, dl, e * s.x); s.y = FMA(k4.y, dl, e * s.y); s.z = FMA(k4.z, dl, e * s.z); s.w = FMA(k4.w, dl, e * s.w);
            if (g16) s = rn_s4(s);
        }
        st_s4(st, sb + col * 32 + lane, s, g16);
    }
}

// QSA abaixo de MAXP: o s6_run nao muda; depois dele, o k_raw do token (128 linhas BF16 sobre o `a` de cada camada de
// atencao, que ficou em A_ + OA) vai para o anel. Grade 10 camadas x 16 blocos de 8 warps (uma linha por warp).
extern "C" __global__ void __launch_bounds__(256) s6_idx(Cfg C) {
    __shared__ __align__(16) float x[2048];
    const int L = 4 * (blockIdx.x >> 4) + 3, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x & 15) * 8 + wid;
    const LP* lp = C.lp + L;
    const float* a = (const float*)(C.acc + (size_t)L * LW + OA);
    for (int i = threadIdx.x; i < 2048; i += 256) x[i] = __ldcg(a + i);
    __syncthreads();
    const float v = ix_row((const u8*)__ldcg(&lp->pad[0]) + (size_t)(512 + row) * 4096, x, lane);
    if (lane == 0) ((float*)__ldcg(&lp->pad[2]))[(C.pos & 3) * 128 + row] = h2f(v);
}
// ... e quando o token fecha um pool (pos & 3 == 3), o pooled: um warp por camada.
extern "C" __global__ void __launch_bounds__(32) s6_idx_pool(Cfg C) {
    const int L = 4 * blockIdx.x + 3, lane = threadIdx.x, pos = (int)C.pos;
    const LP* lp = C.lp + L;
    float* ring = (float*)__ldcg(&lp->pad[2]); __half* PK = (__half*)(ring + 512);
    const float* const rr[4] = {ring + ((pos - 3) & 3) * 128, ring + ((pos - 2) & 3) * 128, ring + ((pos - 1) & 3) * 128, ring + (pos & 3) * 128};
    float v[4]; ix_pool(rr, (const float*)__ldcg(&lp->pad[1]) + 128, pos - 3, lane, v);
    for (int i = 0; i < 4; i++) PK[(size_t)(pos >> 2) * 128 + lane + 32 * i] = __float2half(v[i]);
}
// Verificacao com QSA: o anel de 4 posicoes de cada camada de atencao. As colunas rejeitadas de um bloco gravam o anel
// nas posicoes delas, que caem por cima (mod 4) das ultimas posicoes aceitas e das de antes do bloco. mode 0 (antes do
// s6_runN): copia os 10 aneis para sv. mode 1 (commit): devolve de sv as entradas das posicoes [lo, hi) (as de antes do
// bloco); as das colunas aceitas o host regrava com o s6_idx sobre os acumuladores delas. Bloco = camada, 128 threads.
extern "C" __global__ void __launch_bounds__(128) s6_ring(Cfg C, float* sv, int lo, int hi, int mode) {
    const int L = 4 * blockIdx.x + 3, t = threadIdx.x;
    float* ring = (float*)__ldcg(&C.lp[L].pad[2]);
    float* s = sv + blockIdx.x * 512;
    if (mode == 0) { for (int i = t; i < 512; i += 128) s[i] = __ldcg(ring + i); return; }
    for (int p = max(lo, 0); p < hi; p++) ring[(p & 3) * 128 + t] = s[(p & 3) * 128 + t];
}
// Teste (s6.rs): o indexer de uma camada num bloco, sobre entradas sinteticas. IX = 640 saidas cruas das linhas, nw =
// normas, ring = anel com as 3 posicoes anteriores, PK = pooled [nv][128]; sai SC (chaves), a lista inteira de celulas
// (32 fatias concatenadas, cada uma em out + w * 72, tamanho em cnt[w]; nas impares a selecao pelo L2, sem a smem das
// chaves do bin), o q normado/rodado em qo e o histograma em HG (2048 u32).
extern "C" __global__ void __launch_bounds__(NT, 1) s6_qsa_test(const float* IX, const float* nw, float* ring, __half* PK, u32* SC, int n, int* out, int* cnt, float* qo, u32* HG) {
    __shared__ __align__(16) float xp[2048];
    __shared__ __align__(16) float x64[2176];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, pos = n - 1, nv = n >> 2;
    float *qi = x64 + 512, *kr = x64 + 1280, *pn = x64 + 1408; int *cl = (int*)(x64 + 1600), *tmp = (int*)(x64 + 1700);
    if (wid < 4) { float v[4];
        for (int i = 0; i < 4; i++) v[i] = IX[wid * 128 + lane + 32 * i];
        ix_norm_rope(v, nw, pos, lane);
        for (int i = 0; i < 4; i++) { qi[wid * 128 + lane + 32 * i] = v[i]; qo[wid * 128 + lane + 32 * i] = v[i]; } }
    else if (wid == 4) for (int i = 0; i < 4; i++) kr[lane + 32 * i] = h2f(IX[512 + lane + 32 * i]);
    __syncthreads();
    const bool np = (pos & 3) == 3;
    if (np && wid == 5) { const float* const rr[4] = {ring + ((pos - 3) & 3) * 128, ring + ((pos - 2) & 3) * 128, ring + ((pos - 1) & 3) * 128, kr};
        float v[4]; ix_pool(rr, nw + 128, pos - 3, lane, v);
        for (int i = 0; i < 4; i++) { const __half hv = __float2half(v[i]); pn[lane + 32 * i] = __half2float(hv); PK[(size_t)(pos >> 2) * 128 + lane + 32 * i] = hv; } }
    __syncthreads();
    for (int i = tid; i < 2048; i += NT) ((u32*)xp)[i] = 0u;
    __syncthreads();
    for (int p = 0; p < 64; p++) ix_scores(qi, PK, pn, nv, np ? nv - 1 : -1, SC, p, 64, wid, lane, (u32*)xp);
    __syncthreads();
    for (int i = tid; i < 2048; i += NT) HG[i] = ((u32*)xp)[i];
    __threadfence(); __syncthreads();
    for (int w = 0; w < 32; w++) {
        const int k = ix_select(SC, HG, nv, n, w, (u32*)xp, w & 1 ? 0 : 2048, (u32*)(x64 + 1792), (u32*)xp, tmp, cl, tid, wid, lane);   // w impar: pelo L2
        for (int i = tid; i < k; i += NT) out[w * 72 + i] = cl[i];
        if (tid == 0) cnt[w] = k;
        __syncthreads();
    }
}
