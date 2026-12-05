// S4 no modelo real: o motor desacoplado de tools/probe/s4_fifo.cu (por SM: NL carregadores enchem um anel de 64 KB em
// smem com cp.async, NC consumidores fazem dequant + dot a partir do anel, 1 mestre faz a sincronia) rodando o token do
// qwen4exp sobre os pesos repacked do caminho rapido (gemv_fast.rs), com a cola real nos pontos globais:
//   nivel 0/5  HC: (combine do sub-bloco anterior), depois rms_norm * g -> x do hc_down     (2 fases de 64 unidades)
//   nivel 1/6  split: silu(li/4) -> x do hc_up; inject = li[256..260]/4                      (local em cada SM)
//   nivel 2/7  pre: a[e] = 1/4 sum_s xn[s,e] sigmoid(gate[s,e]) -> x das projecoes / do MoE (64 unidades)
//   nivel 3    GDN: conv + silu + L2 de q/k, beta, d -> x do nivel de estado (S passa pelo anel e e regravado)
//              atencao: rms_norm + IMROPE de q, k; grava a celula do KV (sem pesos no nivel)
//   nivel 4    GDN: rms_norm(o) * sigmoid(z) -> x do ssm_out
//              atencao: scores + softmax parcial por (cabeca, faixa de celulas), depois combina -> x do attn_output
//   nivel 7    evento do roteador (top-8 + pesos) no meio do nivel; os experts so sao buscados depois dele
//   nivel 8    swiglu ja com o peso do expert (ou o gate do shared) -> x dos down; o combine seguinte so soma os 9 y
//   cabeca     HC (256 linhas, sem inject) -> output.weight; o argmax fica com o kernel argmax_mb.
// Uma "fase" de cola = unidades independentes (1 warp cada) espalhadas pelos SMs (unidade u -> SM u % 82, vaga
// (u / 82) % 12: vaga 0 = mestre, 1.. = consumidores parados esperando o x), entre duas barreiras globais.
#include "gemv_fast.cuh"

typedef unsigned long long u64;
typedef unsigned short u16;

#define NSM 82
#define NL 4            // carregadores por SM
#define MW NL           // warp mestre
#define NC (15 - NL)    // consumidores
#define NSLOT (NC + 1)
#define LB 8            // chunks de 512 B em voo por carregador antes de esperar
#define NLAY 40
#define SPL 13
#define NLV 9
#define NGL (NLAY * NLV + 3)
#define NQ (NLAY * SPL + 3)
#define XAREA 20480
#define HDRB 4096
#define CTLB 320
#define RING 65536
#define RMASK (RING - 1)
#define TIMEOUT_CYC 700000000ll
#define ACH 32          // faixas de celulas por cabeca na atencao
#define APW 264         // floats por parcial: acc[256], m, soma
// area de trabalho global (floats)
#define WS_XN 0
#define WS_INJ 8192
#define WS_CV 8208
#define WS_QR 12304
#define WS_GT 16400
#define WS_AP 20496
#define WS_SS (WS_AP + 16 * ACH * APW)
enum { K_GEMV = 0, K_STATE = 1 };
enum { P_HCA, P_HCB, P_PRE, P_GDN, P_GOUT, P_SWIGLU, P_APREP, P_ASCORE, P_ACOMB };

struct Seg { u32 groups, eb, rows, yoff, xoff, cols, gb; u16 U, xw; u8 ty, i8, kind, lgU, lgtpm, pool, lvl, ylog; };
static_assert(sizeof(Seg) == 40, "Seg");
struct Lv { u16 xb; u8 s0, ns; };
// ponteiros por camada: seg[j] = pesos do segmento j (seg[4] = estado S da GDN); o resto e a cola
struct LayerP { u64 seg[SPL]; u64 g[2]; u64 conv_w, dt, ssm_a, ssm_norm, conv_st, qn, kn, kc, vc; };
static_assert(sizeof(LayerP) == 192, "LayerP");
struct Hdr { Seg tmpl[3][SPL]; Lv lv[3][NLV]; u16 rtab[NQ + 1]; u64 lp, y, ximg, ws, R, logits; float eps; u32 max_ctx; };
static_assert(sizeof(Hdr) <= HDRB - CTLB, "Hdr");
struct Ctl { volatile u32 lp[NL]; volatile u32 fp[12]; volatile u32 cq[12]; volatile int xlv, idsL, dead; u32 claim;
             volatile u32 je; volatile int jk, jgl, jph; volatile u32 jdone[12]; int ids[8]; float wts[8]; };
static_assert(sizeof(Ctl) <= CTLB, "Ctl");
// niveis [lv0, lv1); comb0 = o primeiro HC do lancamento aplica o combine do MoE anterior; fin = materializa R no fim
struct Cfg { const Hdr* hdr; u32* ctr; int* err; long long* prof; int lv0, lv1, comb0, fin; u32 pos; };

__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

// espera ocupada; aborta o bloco (dead) por erro global ou timeout
#define WAIT(cond, code) do { if (!(cond)) { const long long c0_ = clock64(); int it_ = 0; \
    while (!(cond)) { if (ctl->dead) return; if ((++it_ & 1023) == 0 && (*(volatile int*)C.err || clock64() - c0_ > TIMEOUT_CYC)) { atomicCAS(C.err, 0, code); if (lane == 0) ctl->dead = 1; return; } } } } while (0)

__device__ __forceinline__ void lv_of(int gl, int& L, int& lvl, int& type) { L = gl >= NLAY * NLV ? NLAY : gl / NLV; lvl = gl - L * NLV; type = L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0); }
__device__ __forceinline__ void seg_of(const Hdr* H, int q, int& L, int& j, const Seg*& S) {
    L = q / SPL; j = q - L * SPL;
    S = &H->tmpl[L == NLAY ? 2 : ((L & 3) == 3 ? 1 : 0)][j];
}
__device__ __forceinline__ void slice(const Hdr* H, const Seg* S, int q, int sm, u32& g0, u32& n) {
    const u32 G = S->groups, r = H->rtab[q];
    g0 = ((u32)sm * G + r) / NSM; n = ((u32)(sm + 1) * G + r) / NSM - g0;
}
__device__ __forceinline__ u8* seg_base(const Hdr* H, int L, int j) { return (u8*)__ldcg(&((const LayerP*)H->lp)[L].seg[j]); }

// ---- carregador: um grupo (tpj tiles) para o anel
template <int TY>
__device__ __forceinline__ void load_grp(u8* ring, u32 p, const Seg* S, const u8* wb, u32 grp, int lane, const int* ids) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, TB = 32 * (NCH * 16 + TL);
    const int U = S->U, tpj = U >= 32 ? U >> 5 : 1;
    const u32 eb = S->eb, lgtpm = S->lgtpm;
    int cnt = 0;
    for (int it = 0; it < tpj; it++) {
        const u32 tt = grp * tpj + it;
        const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
        const u8* tp = wb + (u64)lt * TB + (eb ? (u64)(ids[j] & 255) * eb : 0);
        const u32 pt = p + it * TB;
#pragma unroll
        for (int k = 0; k < NCH; k++) cp16(ring + ((pt + k * 512 + lane * 16) & RMASK), tp + k * 512 + lane * 16);
        const u8* tq = tp + NCH * 512; const u32 pq = pt + NCH * 512;
        if (TL == 2) { const unsigned short v = __ldcs((const unsigned short*)tq + lane); *(unsigned short*)(ring + ((pq + lane * 2) & RMASK)) = v; }
        if (TL == 4) cp4(ring + ((pq + lane * 4) & RMASK), tq + lane * 4);
        if (TL == 8) cp8(ring + ((pq + lane * 8) & RMASK), tq + lane * 8);
        cnt += NCH;
        if (cnt >= LB) { cp_wait_all(); cnt = 0; }
    }
    if (cnt) cp_wait_all();
}
__device__ __forceinline__ void load_state(u8* ring, u32 p, const u8* wb, u32 grp, int lane) {
#pragma unroll
    for (int b = 0; b < 8; b++) cp16(ring + ((p + b * 512 + lane * 16) & RMASK), wb + (u64)grp * 4096 + b * 512 + lane * 16);
    cp_wait_all();
}

// ---- consumidor: um grupo a partir do anel
template <int TY, bool I8>
__device__ __forceinline__ void grp_run(const u8* ring, u32 p, const Seg* S, u32 grp, const float* xa, float* y, int lane) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NCH = Fm::NCH, NW = NCH * 4, TB = 32 * (NCH * 16 + TL);
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    const int U = S->U, lgU = S->lgU, tpj = U >= 32 ? U >> 5 : 1, span = U >= 32 ? 32 : U;
    const u32 eb = S->eb, rows = S->rows, lgtpm = S->lgtpm;
    float acc = 0.f;
    for (int it = 0; it < tpj; it++) {
        const u32 tt = grp * tpj + it, pt = p + it * TB;
        u32 c[NW];
#pragma unroll
        for (int k = 0; k < NCH; k++) { const uint4 v = *(const uint4*)(ring + ((pt + k * 512 + lane * 16) & RMASK)); c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w; }
        u32 ta = 0, tb = 0; const u32 pq = pt + NCH * 512;
        if (TL == 2) ta = *(const unsigned short*)(ring + ((pq + lane * 2) & RMASK));
        if (TL == 4) ta = *(const u32*)(ring + ((pq + lane * 4) & RMASK));
        if (TL == 8) { const uint2 v = *(const uint2*)(ring + ((pq + lane * 8) & RMASK)); ta = v.x; tb = v.y; }
        const u32 j = eb ? tt >> lgtpm : 0, lt = eb ? tt - (j << lgtpm) : tt;
        const int uu = U >= 32 ? it * 32 + lane : lane & (U - 1);
        const float* xv = xa + (S->xoff >> 2) + (size_t)j * S->xw;
        if (I8) {
            const float* xsum = xv + (U * (Fm::UEL + XPAD) + 3) / 4;
            acc += unit_dot8<TY>(c, ta, tb, (const int*)((const char*)xv + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
        } else {
            const float* xsum = xv + U * (Fm::UEL + Fm::PAD);
            acc += unit_dot<TY>(c, ta, tb, xv + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
        }
        if (it == tpj - 1) {
            for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            const u32 row = U >= 32 ? lt / tpj : (lt << (5 - lgU)) + (lane >> lgU);
            if ((lane & (span - 1)) == 0 && row < rows) y[(size_t)j * rows + row] = acc;
        }
    }
}
// estado da GDN: item = 8 colunas (512 B cada, lane = 4 linhas i) da cabeca h. x em smem: q [16][128], k [16][128], beta
// [32], d [32]; v vem da area global. delta = (v - d * S^T k) * beta; S = d*S + k (x) delta; o = S^T q / sqrt(128).
__device__ __forceinline__ void state_run(const u8* ring, u32 p, u8* wb, u32 grp, const float* xa, const float* cv, float* y, int lane) {
    const int h = grp >> 4, col0 = (grp & 15) * 8, hk = h & 15;
    const float4 q4 = *(const float4*)(xa + hk * 128 + lane * 4), k4 = *(const float4*)(xa + 2048 + hk * 128 + lane * 4);
    const float beta = xa[4096 + h], d = xa[4128 + h];
    const float vv = __ldcg(cv + h * 128 + col0 + (lane & 7));
#pragma unroll
    for (int b = 0; b < 8; b++) {
        const uint4 r = *(const uint4*)(ring + ((p + b * 512 + lane * 16) & RMASK));
        float4 sv = make_float4(__uint_as_float(r.x), __uint_as_float(r.y), __uint_as_float(r.z), __uint_as_float(r.w));
        const float kvs = wsum(sv.x * k4.x + sv.y * k4.y + sv.z * k4.z + sv.w * k4.w);
        const float delta = (__shfl_sync(0xffffffffu, vv, b) - d * kvs) * beta;
        sv.x = d * sv.x + k4.x * delta; sv.y = d * sv.y + k4.y * delta; sv.z = d * sv.z + k4.z * delta; sv.w = d * sv.w + k4.w * delta;
        *((float4*)(wb + (u64)grp * 4096 + b * 512) + lane) = sv;
        const float os = wsum(sv.x * q4.x + sv.y * q4.y + sv.z * q4.z + sv.w * q4.w);
        if (lane == 0) y[h * 128 + col0 + b] = os * 0.08838834764831845f;
    }
}

// um sub-bloco (32 elementos, um por lane) do x do segmento S (vetor jx), no formato que o consumidor le
__device__ __forceinline__ void xput(float* xi, const Seg* S, int jx, int sb, int lane, float v) {
    const int ty = S->ty, U = S->U;
    const int uel = ty == 0 ? 4 : ty == 8 ? 64 : 256, lguel = ty == 0 ? 2 : ty == 8 ? 6 : 8, pad = ty == 0 ? 0 : 4;
    const int nsbu = uel >= 32 ? uel >> 5 : 1, ds = 2 * nsbu + 1;
    const int e = sb * 32 + lane;
    float* xv = xi + (S->xoff >> 2) + (size_t)jx * S->xw;
    if (!(fabsf(v) <= 1e30f)) v = 0.f;
    if (S->i8) {
        const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v))));
        const float d = am / 127.f, id = d ? 1.f / d : 0.f;
        const int q = (int)roundf(v * id);
        const int qs = __reduce_add_sync(0xffffffffu, q);
        ((signed char*)xv)[(e >> lguel) * (uel + 16) + (e & (uel - 1))] = (signed char)q;
        if (lane == 0) { float* xsum = xv + (U * (uel + 16) + 3) / 4; const int uq = e >> lguel, ib = (e & (uel - 1)) >> 5; xsum[uq * ds + 2 * ib] = d; xsum[uq * ds + 2 * ib + 1] = d * (float)qs; }
    } else {
        xv[(e >> lguel) * (uel + pad) + (e & (uel - 1))] = v;
        if (ty == 12 || ty == 13) { const float s = wsum(v); if (lane == 0) xv[U * (uel + pad) + sb] = s; }
    }
}

// ---- fases de cola. Cada funcao trata UMA unidade com o warp inteiro.
// HC: stream s. comb 0 = R como esta; 1 = R += y_mixer * 2 sigmoid(inj); 2 = idem com y = shexp + sum dos 8 experts
// (ja pesados no x do down). Unidade u = s*16 + c: 4 sub-blocos do stream s; grava a soma dos quadrados parcial.
__device__ __forceinline__ void ph_hca(const Hdr* H, int comb, int u, int lane) {
    const int s = u >> 4, i0 = (u & 15) * 4;
    const float* Y = (const float*)H->y; float* ws = (float*)H->ws; float* R = (float*)H->R + s * 2048;
    const float* y1 = Y + H->tmpl[0][5].yoff; const float* ysh = Y + H->tmpl[0][11].yoff; const float* yex = Y + H->tmpl[0][12].yoff;
    const float f = comb ? 2.f * sigm(__ldcg(ws + WS_INJ + s)) : 0.f;
    float ss = 0.f, v[4], a[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { const int e = (i0 + k) * 32 + lane; v[k] = __ldcg(R + e); a[k] = 0.f;
        if (comb == 1) a[k] = __ldcg(y1 + e);
        if (comb == 2) { a[k] = __ldcg(ysh + e);
#pragma unroll
            for (int x = 0; x < 8; x++) a[k] += __ldcg(yex + x * 2048 + e); } }
#pragma unroll
    for (int k = 0; k < 4; k++) { const int e = (i0 + k) * 32 + lane; if (comb) { v[k] += a[k] * f; R[e] = v[k]; } ss += v[k] * v[k]; }
    ss = wsum(ss);
    if (lane == 0) ws[WS_SS + u] = ss;
}
// segunda fase do HC: rms_norm * g -> WS_XN e o x do hc_down (S)
__device__ __forceinline__ void ph_hcb(const Hdr* H, const Seg* S, const float* g, int u, int lane) {
    const int s = u >> 4, i0 = (u & 15) * 4;
    float* ws = (float*)H->ws; const float* R = (const float*)H->R + s * 2048; float* xi = (float*)H->ximg;
    const float k = rsqrtf(wsum(lane < 16 ? __ldcg(ws + WS_SS + s * 16 + lane) : 0.f) / 2048.f + 1e-6f);
    float v[4];
#pragma unroll
    for (int x = 0; x < 4; x++) { const int e = (i0 + x) * 32 + lane; v[x] = __ldcg(R + e) * k * __ldcg(g + s * 2048 + e); }
#pragma unroll
    for (int x = 0; x < 4; x++) { const int e = (i0 + x) * 32 + lane; ws[WS_XN + s * 2048 + e] = v[x]; xput(xi, S, 0, s * 64 + i0 + x, lane, v[x]); }
}
// O split e minusculo (256 valores): cada SM faz o seu direto na smem (xi = area de x local), sem fase, barreira nem copia.
__device__ __forceinline__ void ph_split(const Hdr* H, const Seg* Sd, const Seg* Su, bool inj, float* xi, int lane) {
    const float* li = (const float*)H->y + Sd->yoff; float* ws = (float*)H->ws;
    float v[8];
#pragma unroll
    for (int sb = 0; sb < 8; sb++) v[sb] = silu(__ldcg(li + sb * 32 + lane) * 0.25f);
#pragma unroll
    for (int sb = 0; sb < 8; sb++) xput(xi, Su, 0, sb, lane, v[sb]);
    if (inj && lane < 4) ws[WS_INJ + lane] = __ldcg(li + 256 + lane) * 0.25f;
}
// sub-bloco u (32 colunas e). gate = y do hc_up (ylog & 2: linhas permutadas e*4+s, como o caminho com graph). Escreve o x de todos os segmentos do nivel.
__device__ __forceinline__ void ph_pre(const Hdr* H, const Seg* T, const Lv V, const Seg* Su, int u, int lane) {
    const float* gate = (const float*)H->y + Su->yoff; const float* ws = (const float*)H->ws; float* xi = (float*)H->ximg;
    const int e = u * 32 + lane;
    float4 gt;
    if (Su->ylog & 2) gt = __ldcg((const float4*)gate + e);  // linhas permutadas (e*4+s)
    else gt = make_float4(__ldcg(gate + e), __ldcg(gate + 2048 + e), __ldcg(gate + 4096 + e), __ldcg(gate + 6144 + e));
    const float a = 0.25f * (__ldcg(ws + WS_XN + e) * sigm(gt.x) + __ldcg(ws + WS_XN + 2048 + e) * sigm(gt.y)
                           + __ldcg(ws + WS_XN + 4096 + e) * sigm(gt.z) + __ldcg(ws + WS_XN + 6144 + e) * sigm(gt.w));
    for (int j = V.s0; j < V.s0 + V.ns; j++) if (T[j].groups) xput(xi, &T[j], 0, u, lane, a);
}
// u < 64: 128 canais da conv (q 0..15, k 16..31, v 32..63); u == 64: beta e d das 32 cabecas
__device__ __forceinline__ void ph_gdn(const Hdr* H, const Seg* T, const LayerP* P, int u, int lane) {
    const float* Y = (const float*)H->y; float* ws = (float*)H->ws; float* xi = (float*)H->ximg;
    if (u == 64) {
        const float* ba = Y + T[3].yoff;
        const float beta = sigm(__ldcg(ba + lane));
        const float a = __ldcg(ba + 32 + lane) + __ldcg((const float*)P->dt + lane);
        const float sp = a > 20.f ? a : log1pf(expf(a));
        xi[4096 + lane] = beta; xi[4128 + lane] = expf(sp * __ldcg((const float*)P->ssm_a + lane));
        return;
    }
    const float* qkv = Y + T[2].yoff; float* cs = (float*)P->conv_st; const float* cw = (const float*)P->conv_w;
    float c[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int ch = u * 128 + i * 32 + lane;
        const float x0 = __ldcg(cs + ch * 3), x1 = __ldcg(cs + ch * 3 + 1), x2 = __ldcg(cs + ch * 3 + 2), x3 = __ldcg(qkv + ch);
        const float4 w = __ldcg((const float4*)cw + ch);
        c[i] = silu(w.x * x0 + w.y * x1 + w.z * x2 + w.w * x3);
        cs[ch * 3] = x1; cs[ch * 3 + 1] = x2; cs[ch * 3 + 2] = x3;
        ss += c[i] * c[i];
    }
    if (u < 32) {
        const float n = rsqrtf(wsum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; i++) xi[u * 128 + i * 32 + lane] = c[i] * n;
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++) ws[WS_CV + (u - 32) * 128 + i * 32 + lane] = c[i];
    }
}
// cabeca h: x do ssm_out = rms_norm(o) * w * sigmoid(z)
__device__ __forceinline__ void ph_gout(const Hdr* H, const Seg* T, const LayerP* P, int h, int lane) {
    const float* Y = (const float*)H->y; float* xi = (float*)H->ximg;
    const float* o = Y + T[4].yoff + h * 128; const float* z = Y + T[2].yoff + 8192 + h * 128; const float* w = (const float*)P->ssm_norm;
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = __ldcg(o + i * 32 + lane); ss += v[i] * v[i]; }
    const float r = rsqrtf(wsum(ss) / 128.f + H->eps);
#pragma unroll
    for (int i = 0; i < 4; i++) xput(xi, &T[5], 0, h * 4 + i, lane, v[i] * r * __ldcg(w + i * 32 + lane) * sigm(__ldcg(z + i * 32 + lane)));
}
// u = jx*16 + sb; jx 0 = shared (peso = sigmoid do logit 256 do router), 1..8 = experts (peso do top-k)
__device__ __forceinline__ void ph_swiglu(const Hdr* H, const Seg* T, const Ctl* ctl, int u, int lane) {
    const float* Y = (const float*)H->y; float* xi = (float*)H->ximg;
    const int jx = u >> 4, sb = u & 15, e = sb * 32 + lane;
    const float* src = jx ? Y + T[10].yoff + (jx - 1) * 1024 : Y + T[9].yoff;
    const float w = jx ? ctl->wts[jx - 1] : sigm(__ldcg(Y + T[8].yoff + 256));
    const float v = silu(__ldcg(src + e)) * __ldcg(src + 512 + e) * w;
    if (jx) xput(xi, &T[12], jx - 1, sb, lane, v); else xput(xi, &T[11], 0, sb, lane, v);
}
// atencao, u < 16: q da cabeca u (rms_norm * qn, IMROPE) -> ws; 16,17: k -> celula pos do cache; 18,19: v -> cache
__device__ __forceinline__ void ph_aprep(const Hdr* H, const Seg* T, const LayerP* P, u32 pos, int u, int lane) {
    const float* y = (const float*)H->y + T[2].yoff; float* ws = (float*)H->ws;
    if (u >= 18) {
        __half* vc = (__half*)P->vc + ((size_t)(u - 18) * H->max_ctx + pos) * 256;
#pragma unroll
        for (int i = 0; i < 8; i++) vc[i * 32 + lane] = __float2half(__ldcg(y + 8704 + (u - 18) * 256 + i * 32 + lane));
        return;
    }
    const bool isq = u < 16;
    const float* x = isq ? y + u * 512 : y + 8192 + (u - 16) * 256;
    const float* w = (const float*)(isq ? P->qn : P->kn);
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = __ldcg(x + i * 32 + lane); ss += v[i] * v[i]; }
    const float r = rsqrtf(wsum(ss) / 256.f + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = v[i] * r * __ldcg(w + i * 32 + lane);
    const float th = (float)pos * powf(1e7f, -(float)lane / 32.f);
    float sn, cs; sincosf(th, &sn, &cs);
    const float a = v[0] * cs - v[1] * sn, b = v[0] * sn + v[1] * cs;
    v[0] = a; v[1] = b;
    if (isq) {
#pragma unroll
        for (int i = 0; i < 8; i++) ws[WS_QR + u * 256 + i * 32 + lane] = v[i];
    } else {
        __half* kc = (__half*)P->kc + ((size_t)(u - 16) * H->max_ctx + pos) * 256;
#pragma unroll
        for (int i = 0; i < 8; i++) kc[i * 32 + lane] = __float2half(v[i]);
    }
}
__device__ __forceinline__ void h8(uint4 r, float* o) {
    o[0] = hlo(r.x); o[1] = hhi(r.x); o[2] = hlo(r.y); o[3] = hhi(r.y); o[4] = hlo(r.z); o[5] = hhi(r.z); o[6] = hlo(r.w); o[7] = hhi(r.w);
}
// u = h*ACH + c: cabeca h sobre as celulas [c*n/ACH, (c+1)*n/ACH). Softmax parcial em linha (m = maximo corrente):
// parcial = (acc[256] = sum exp(s - m) v, m, soma). A lane guarda 8 dimensoes consecutivas (um uint4 de f16 por celula).
__device__ __forceinline__ void ph_ascore(const Hdr* H, const LayerP* P, u32 pos, int u, int lane) {
    float* ws = (float*)H->ws;
    const int h = u / ACH, c = u - h * ACH; const u32 n = pos + 1;
    const u32 j0 = (u32)(((u64)c * n) / ACH), j1 = (u32)(((u64)(c + 1) * n) / ACH);
    const uint4* K = (const uint4*)((const u8*)P->kc + (size_t)(h >> 3) * H->max_ctx * 512) + lane;
    const uint4* V = (const uint4*)((const u8*)P->vc + (size_t)(h >> 3) * H->max_ctx * 512) + lane;
    float q[8], acc[8], m = -1e30f, sum = 0.f;
    { const float4 a = __ldcg((const float4*)(ws + WS_QR + h * 256 + lane * 8)), b = __ldcg((const float4*)(ws + WS_QR + h * 256 + lane * 8 + 4));
      q[0] = a.x; q[1] = a.y; q[2] = a.z; q[3] = a.w; q[4] = b.x; q[5] = b.y; q[6] = b.z; q[7] = b.w; }
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (u32 j = j0; j < j1; j++) {
        const uint4 kr = __ldcg(K + (size_t)j * 32), vr = __ldcg(V + (size_t)j * 32);
        float kf[8], vf[8]; h8(kr, kf); h8(vr, vf);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += q[i] * kf[i];
        s = wsum(s) * 0.0625f;
        if (s > m) { const float f = __expf(m - s); sum *= f;
#pragma unroll
            for (int i = 0; i < 8; i++) acc[i] *= f;
            m = s; }
        const float pr = __expf(s - m); sum += pr;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] += pr * vf[i];
    }
    float* o = ws + WS_AP + (size_t)u * APW;
    *(float4*)(o + lane * 8) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4*)(o + lane * 8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) { o[256] = m; o[257] = sum; }
}
// cabeca h: junta as ACH parciais, aplica o gate e escreve o x do attn_output (8 sub-blocos)
__device__ __forceinline__ void ph_acomb(const Hdr* H, const Seg* T, int h, int lane) {
    float* ws = (float*)H->ws; float* xi = (float*)H->ximg; const float* Y = (const float*)H->y;
    const float* pp = ws + WS_AP + (size_t)h * ACH * APW;
    const float m = __ldcg(pp + lane * APW + 256), sm = __ldcg(pp + lane * APW + 257);   // ACH == 32: uma parcial por lane
    float M = sm > 0.f ? m : -3e38f;
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float f = sm > 0.f ? __expf(m - M) : 0.f;
    const float tot = wsum(f * sm);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    for (int c = 0; c < ACH; c++) {
        const float fc = __shfl_sync(0xffffffffu, f, c);
        const float4 a = __ldcg((const float4*)(pp + c * APW + lane * 8)), b = __ldcg((const float4*)(pp + c * APW + lane * 8 + 4));
        acc[0] += fc * a.x; acc[1] += fc * a.y; acc[2] += fc * a.z; acc[3] += fc * a.w;
        acc[4] += fc * b.x; acc[5] += fc * b.y; acc[6] += fc * b.z; acc[7] += fc * b.w;
    }
    const float it = tot > 0.f ? 1.f / tot : 0.f;
    const float* g = Y + T[2].yoff + h * 512 + 256 + lane * 8;
    float* gt = ws + WS_GT + h * 256;
#pragma unroll
    for (int i = 0; i < 8; i++) gt[lane * 8 + i] = acc[i] * it * sigm(__ldcg(g + i));
    __syncwarp();
#pragma unroll
    for (int sb = 0; sb < 8; sb++) { const float v = *(volatile float*)(gt + sb * 32 + lane); xput(xi, &T[5], 0, h * 8 + sb, lane, v); }
}

// fases do nivel: tipo e numero de unidades (0 = nao ha)
__device__ __forceinline__ int phase_of(int type, int lvl, int ph, int& kind) {
    kind = -1;
    if ((lvl == 0 || lvl == 5) && (type != 2 || lvl == 0)) { kind = ph == 0 ? P_HCA : P_HCB; return ph < 2 ? 64 : 0; }
    if (lvl == 1 || lvl == 6) return 0;  // split: local, no mestre
    if (type == 2) { if (ph) return 0; kind = P_PRE; return 64; }
    if (lvl == 4 && type == 1) { kind = ph == 0 ? P_ASCORE : P_ACOMB; return ph == 0 ? 16 * ACH : ph == 1 ? 16 : 0; }
    if (ph) return 0;
    switch (lvl) {
        case 2: case 7: kind = P_PRE; return 64;
        case 3: kind = type ? P_APREP : P_GDN; return type ? 20 : 65;
        case 4: kind = P_GOUT; return 32;
        default: kind = P_SWIGLU; return 144;
    }
}
__device__ __forceinline__ void unit_run(const Cfg& C, const Hdr* H, const Ctl* ctl, int gl, int kind, int u, int lane) {
    int L, lvl, type; lv_of(gl, L, lvl, type);
    const Seg* T = H->tmpl[type]; const Lv V = H->lv[type][lvl];
    const LayerP* P = (const LayerP*)H->lp + L;
    switch (kind) {
        case P_HCA: ph_hca(H, lvl == 5 ? 1 : (gl == C.lv0 && !C.comb0) ? 0 : 2, u, lane); break;
        case P_HCB: ph_hcb(H, &T[V.s0], (const float*)__ldcg(&P->g[lvl == 5]), u, lane); break;
        case P_PRE: ph_pre(H, T, V, &T[H->lv[type][lvl - 1].s0], u, lane); break;
        case P_GDN: ph_gdn(H, T, P, u, lane); break;
        case P_GOUT: ph_gout(H, T, P, u, lane); break;
        case P_SWIGLU: ph_swiglu(H, T, ctl, u, lane); break;
        case P_APREP: ph_aprep(H, T, P, C.pos, u, lane); break;
        case P_ASCORE: ph_ascore(H, P, C.pos, u, lane); break;
        case P_ACOMB: ph_acomb(H, T, u, lane); break;
    }
}
// copia da imagem do x para a smem: o ajudante h (0..NC = mestre) copia os chunks h, h + 12, ...
__device__ __forceinline__ void xcopy_part(const Hdr* H, float* xa, int gl, int h, int lane) {
    int L, lvl, type; lv_of(gl, L, lvl, type);
    const int xb = H->lv[type][lvl].xb;
    const u8* xi = (const u8*)H->ximg;
    uint4 r[4];
#pragma unroll
    for (int b = 0; b < 4; b++) { const int ch = h + b * NSLOT; if (ch < xb) r[b] = __ldcg((const uint4*)(xi + ch * 512) + lane); }
#pragma unroll
    for (int b = 0; b < 4; b++) { const int ch = h + b * NSLOT; if (ch < xb) *((uint4*)((u8*)xa + ch * 512) + lane) = r[b]; }
}

// top-8 dos 256 logits (empate -> menor indice) e pesos = softmax renormalizado sobre os 8 (clamp f16-min)
__device__ __forceinline__ void topk8(const float* yp, int* ids, float* wts, int lane) {
    float v[8]; int bi[8];
#pragma unroll
    { const float4 a = __ldcg((const float4*)(yp + lane * 8)), b = __ldcg((const float4*)(yp + lane * 8 + 4));
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }
#pragma unroll
    for (int i = 0; i < 8; i++) { bi[i] = lane * 8 + i; if (!(fabsf(v[i]) <= 1e30f)) v[i] = -1e30f; }
    float mx = v[0];
#pragma unroll
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, v[i]);
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float se = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) se += expf(v[i] - mx);
    se = wsum(se);
    float pk[8], tot = 0.f;
    for (int rr = 0; rr < 8; rr++) {
        float bv = v[0]; int bx = bi[0], bk = 0;
#pragma unroll
        for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bx = bi[i]; bk = i; }
        float mv = bv; int mi = bx;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o); const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) ids[rr] = mi;
        pk[rr] = expf(mv - mx) / se; tot += pk[rr];
        if (mi == bx && bv == mv) {
#pragma unroll
            for (int i = 0; i < 8; i++) if (i == bk) v[i] = -3e38f;
        }
    }
    tot = fmaxf(tot, 6.103515625e-5f);
    if (lane == 0) for (int rr = 0; rr < 8; rr++) wts[rr] = pk[rr] / tot;
}

__device__ __forceinline__ void loader(const Cfg& C, const Hdr* H, Ctl* ctl, u8* ring, int i, int lane, int sm, int qb, int qe) {
    u32 k0 = 0, p0 = 0, minfp = 0;
    for (int q = qb; q < qe; q++) {
        int L, j; const Seg* S; seg_of(H, q, L, j, S);
        u32 g0, n; slice(H, S, q, sm, g0, n);
        if (!n) continue;
        const u32 gb = S->gb;
        const u8* wb = seg_base(H, L, j);
        for (u32 k = k0 + (i + NL - k0 % NL) % NL; k < k0 + n; k += NL) {
            const u32 grp = g0 + (k - k0), p = p0 + (k - k0) * gb;
            if ((int)(p + gb - minfp) > RING) {
                auto upd = [&]() { u32 m = ctl->fp[0]; for (int c = 1; c < NC; c++) { const u32 v = ctl->fp[c]; if ((int)(v - m) < 0) m = v; } minfp = m; return (int)(p + gb - m) <= RING; };
                WAIT(upd(), 2000 + i);
            }
            if (S->pool) WAIT(ctl->idsL >= L, 3000 + i);
            if (S->kind == K_STATE) load_state(ring, p, wb, grp, lane);
            else switch (S->ty) {
                case 0: load_grp<0>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 8: load_grp<8>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 12: load_grp<12>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 13: load_grp<13>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 14: load_grp<14>(ring, p, S, wb, grp, lane, ctl->ids); break;
                case 23: load_grp<23>(ring, p, S, wb, grp, lane, ctl->ids); break;
            }
            if (lane == 0) ctl->lp[i] = k + NL;
        }
        k0 += n; p0 += n * gb;
    }
}

__device__ __forceinline__ void consumer(const Cfg& C, const Hdr* H, Ctl* ctl, const u8* ring, float* xa, int c, int lane, int sm, int qb, int qe) {
    u32 k0 = 0, p0 = 0, g0 = 0, n = 0;
    int q = qb - 1, L = 0, j = 0; const Seg* S = nullptr;
    u32 mydone = 0;
    auto help = [&]() { const u32 e = ctl->je; if (e != mydone) { const int kd = ctl->jk, g = ctl->jgl, ph = ctl->jph;
            if (kd == 1) { int L2, lvl2, t2, kind; lv_of(g, L2, lvl2, t2); const int nu = phase_of(t2, lvl2, ph, kind);
                for (int u = sm + (c + 1) * NSM; u < nu; u += NSM * NSLOT) unit_run(C, H, ctl, g, kind, u, lane); }
            else xcopy_part(H, xa, g, c, lane);
            mydone = e; if (lane == 0) ctl->jdone[c] = e; } };
    for (;;) {
        u32 k = 0; if (lane == 0) k = atomicAdd(&ctl->claim, 1u);
        k = __shfl_sync(0xffffffffu, k, 0);
        while (k >= k0 + n) {  // avanca ate o segmento do item k
            k0 += n; if (S) p0 += n * S->gb;
            if (++q >= qe) break;
            seg_of(H, q, L, j, S); slice(H, S, q, sm, g0, n);
        }
        if (q >= qe) break;
        const u32 gb = S->gb, grp = g0 + (k - k0), p = p0 + (k - k0) * gb;
        const int gl = L * NLV + S->lvl;
        if (lane == 0) { ctl->fp[c] = p; ctl->cq[c] = k; }
        if (ctl->xlv < gl) {
            const long long c0 = clock64(); int it = 0;
            while (ctl->xlv < gl) {
                if (ctl->dead) return;
                if ((++it & 1023) == 0 && (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(C.err, 0, 4000 + c); if (lane == 0) ctl->dead = 1; return; }
                help();
            }
        }
        WAIT((int)(ctl->lp[k % NL] - k) > 0, 5000 + c);
        float* y = (S->ylog & 1) ? (float*)H->logits : (float*)H->y + S->yoff;
        if (S->kind == K_STATE) state_run(ring, p, seg_base(H, L, j), grp, xa, (const float*)H->ws + WS_CV, y, lane);
        else switch (S->ty * 2 + S->i8) {
            case 0: grp_run<0, false>(ring, p, S, grp, xa, y, lane); break;
            case 16: grp_run<8, false>(ring, p, S, grp, xa, y, lane); break;
            case 17: grp_run<8, true>(ring, p, S, grp, xa, y, lane); break;
            case 24: grp_run<12, false>(ring, p, S, grp, xa, y, lane); break;
            case 25: grp_run<12, true>(ring, p, S, grp, xa, y, lane); break;
            case 26: grp_run<13, false>(ring, p, S, grp, xa, y, lane); break;
            case 27: grp_run<13, true>(ring, p, S, grp, xa, y, lane); break;
            case 28: grp_run<14, false>(ring, p, S, grp, xa, y, lane); break;
            case 29: grp_run<14, true>(ring, p, S, grp, xa, y, lane); break;
            case 46: grp_run<23, false>(ring, p, S, grp, xa, y, lane); break;
            case 47: grp_run<23, true>(ring, p, S, grp, xa, y, lane); break;
        }
    }
    if (lane == 0) { ctl->fp[c] = p0; ctl->cq[c] = 0xFFFFFFFFu; }
    {   // fica ajudando na cola ate o ultimo nivel do lancamento ser liberado
        const long long c0 = clock64(); int it = 0;
        while (ctl->xlv < C.lv1 - 1) {
            if (ctl->dead) return;
            if ((++it & 1023) == 0 && (*(volatile int*)C.err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(C.err, 0, 4500 + c); if (lane == 0) ctl->dead = 1; return; }
            help();
        }
    }
}

// mestre, por nivel: barreira (y do nivel anterior completo) -> fases de cola, cada uma seguida de barreira -> copia do
// x para a smem -> libera o nivel
__device__ __forceinline__ void master(const Cfg& C, const Hdr* H, Ctl* ctl, float* xa, int lane, int sm, int qb) {
    const float* Y = (const float*)H->y;
    u32 nb = 0, epc = 0;
    auto barrier = [&]() -> bool {
        if (lane == 0) red_rel(C.ctr);
        const u32 target = (++nb) * NSM;
        const long long c0 = clock64();
        while ((int)(ld_acq(C.ctr) - target) < 0) {
            if (*(volatile int*)C.err) return false;
            if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1000); return false; }
        }
        return true;
    };
    auto cmin = [&]() { u32 m = ctl->cq[0]; for (int c = 1; c < NC; c++) { const u32 v = ctl->cq[c]; if (v < m) m = v; } return m; };
    auto wait_done = [&](u32 ep, int need, int code) -> bool {
        const long long c0 = clock64();
        for (;;) {
            bool ok = true; for (int c = 0; c < need; c++) ok = ok && ctl->jdone[c] == ep;
            if (ok) return true;
            if (ctl->dead || *(volatile int*)C.err) return false;
            if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, code); return false; }
        }
    };
    auto runph = [&](int gl, int ph, int kind, int nu) -> bool {
        int mine = nu > sm ? (nu - sm + NSM - 1) / NSM : 0;
        if (mine > NSLOT) mine = NSLOT;
        if (!mine) return true;
        const u32 ep = mine > 1 ? ++epc : 0;
        if (mine > 1) { if (lane == 0) { ctl->jk = 1; ctl->jgl = gl; ctl->jph = ph; ctl->je = ep; } __syncwarp(); }
        for (int u = sm; u < nu; u += NSM * NSLOT) unit_run(C, H, ctl, gl, kind, u, lane);
        return mine > 1 ? wait_done(ep, mine - 1, 8100) : true;
    };
    auto copyx = [&](int gl) -> bool {
        const u32 ep = ++epc;
        if (lane == 0) { ctl->jk = 0; ctl->jgl = gl; ctl->jph = 0; ctl->je = ep; }
        __syncwarp();
        xcopy_part(H, xa, gl, NC, lane);
        return wait_done(ep, NC, 8000);
    };
#define DIE() do { if (lane == 0) ctl->dead = 1; return; } while (0)
    // perfil (QR_MK_PROF=1): o mestre do SM 0 carimba 6 instantes por nivel
    auto st = [&](int gl, int k) { if (C.prof && sm == 0 && lane == 0) C.prof[gl * 6 + k] = clock64(); };
    u32 K = 0;  // itens do SM ate o fim do nivel corrente
    int q = qb;
    for (int gl = C.lv0; gl < C.lv1; gl++) {
        int L, lvl, type; lv_of(gl, L, lvl, type);
        const Lv V = H->lv[type][lvl];
        if (gl > C.lv0) {
            WAIT(cmin() >= K, 6000);
            st(gl, 0);
            if (!barrier()) DIE();
        }
        st(gl, 1);
        for (int ph = 0; ph < 2; ph++) {
            int kind; const int nu = phase_of(type, lvl, ph, kind);
            if (!nu) break;
            if (!runph(gl, ph, kind, nu)) DIE();
            if (!barrier()) DIE();
        }
        st(gl, 2);
        if (lvl == 1 || lvl == 6) { const Seg* T = H->tmpl[type]; ph_split(H, &T[V.s0 - 1], &T[V.s0], type != 2 && sm == 0, xa, lane); __syncwarp(); }
        else if (V.xb && !copyx(gl)) DIE();
        if (lane == 0) ctl->xlv = gl;
        st(gl, 3);
        // itens do nivel (e o evento do roteador, no meio do nivel 7)
        for (int j = V.s0; j < V.s0 + V.ns; j++, q++) {
            const Seg* S = &H->tmpl[type][j];
            u32 g0, n; slice(H, S, q, sm, g0, n);
            K += n;
            if (lvl == 7 && type != 2 && j == 8) {
                WAIT(cmin() >= K, 7000);
                st(gl, 4);
                if (!barrier()) DIE();
                topk8(Y + S->yoff, ctl->ids, ctl->wts, lane);
                __syncwarp();
                if (lane == 0) ctl->idsL = L;
                st(gl, 5);
            }
        }
    }
    if (C.fin) {  // R depois do ultimo MoE do lancamento (para a PLE / depuracao por camada)
        WAIT(cmin() >= K, 6500);
        if (!barrier()) DIE();
        if (sm < 64) ph_hca(H, 2, sm, lane);
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) s4_run(Cfg C) {
    extern __shared__ __align__(16) u8 smem[];
    Hdr* H = (Hdr*)smem;
    Ctl* ctl = (Ctl*)(smem + HDRB - CTLB);
    float* xa = (float*)(smem + HDRB);
    u8* ring = smem + HDRB + XAREA;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x;
    for (int i = tid; i < (HDRB - CTLB) / 4; i += 512) ((u32*)H)[i] = ((const u32*)C.hdr)[i];
    if (tid < CTLB / 4) ((u32*)ctl)[tid] = 0;
    __syncthreads();
    if (tid == 0) { ctl->xlv = C.lv0 - 1; ctl->idsL = -1; }
    __syncthreads();
    int L0, lvl0, t0, L1, lvl1, t1; lv_of(C.lv0, L0, lvl0, t0); lv_of(C.lv1 - 1, L1, lvl1, t1);
    const int qb = L0 * SPL + H->lv[t0][lvl0].s0, qe = L1 * SPL + H->lv[t1][lvl1].s0 + H->lv[t1][lvl1].ns;
    if (wid < NL) loader(C, H, ctl, ring, wid, lane, sm, qb, qe);
    else if (wid == MW) master(C, H, ctl, xa, lane, sm, qb);
    else consumer(C, H, ctl, ring, xa, wid - MW - 1, lane, sm, qb, qe);
}
