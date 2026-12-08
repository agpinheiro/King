// Cabeca com triagem (QR_HEAD=screen, s6.rs): o output.weight (Q6_K, 417 MB) lido inteiro so quando a triagem nao fecha.
// Incluido pelo s6.cu (usa LP, Cfg, rows<14>, red_rel / ld_acq e o layout dos tiles). Roda num lancamento cooperativo
// proprio logo depois do s6_run (s6_hscr / s6_hscr5, nsm x NT, a mesma particao de linhas), que entao pula a cabeca: dentro
// do s6_run a chamada custava registradores (spill) as 40 camadas. Tres barreiras de grade. Resultado EXATO: os logits das linhas reavaliadas sao os mesmos bits do
// rows<14> (mesma unit_dot<14>, mesma reducao em 8 lanes), e toda linha fora delas e provadamente pior que o k'-esimo.
//
// Formatos (montados na carga a partir do proprio Q6_K, hs_build): q = codigo Q6_K de 6 bits (peso = d * sc * (q - 32)).
//  - plano de 4 bits: k = q >> 2, nivel 4k + 1.5 - 32 (erro <= 1,5 passo do Q6_K), com as MESMAS escalas sc (int8) e d (f16)
//    do bloco: 128 B de nibbles + 16 B de sc + 2 B de d por bloco de 256 (146 B; 290 MB na cabeca de 248320 linhas).
//  - plano do 5o bit: b = (q >> 1) & 1, 32 B por bloco (62 MB). Com ele q5 = 2k + b, nivel 2 q5 + 0.5 - 32 (erro <= 0,5).
// Cota rigorosa por linha: |logit - triagem| <= e * sum_sub |d sc| * |x_sub|_1 (e = 1,5 ou 0,5; sub-blocos de 16), mais a
// folga de arredondamento do f32 (HS_SL, HS_EPS: a soma de ~40 niveis em f32 erra < 1e-4 da cota; analise em s6.rs).
// Com lo = S - B e hi = S + B: se L e o k'-esimo maior lo, ha k' linhas com logit >= L, e toda linha com hi < L tem logit
// < L: fica fora do top-k'. Conferido offline em 9579 passos reais (QR_HEAD_DUMP): nenhuma violacao da cota.
//
// Fluxo por token (k' = 1 no greedy; k' = top_k + 1 no sampling com top-k):
//  A. cada SM tria as SUAS linhas (as mesmas do rows<14>): S e B na smem, max de lo por warp em G1. Os logits das suas
//     linhas viram -inf (o argmax / sampler depois do lancamento leem o vetor inteiro). Barreira.
//  B. (so greedy) L1 = max G1; as linhas com hi >= L1 (media 1818 das 248320) ganham o 5o bit: S e B de 5 bits. Barreira.
//     (no sampling o passo A ja le os dois planos: com k' = 41 o refino pegaria 80 % das linhas)
//  C. L = k'-esimo maior lo (de G2 / G1); linhas com hi >= L vao para a lista global. Barreira.
//  D. a lista e reavaliada no Q6_K exato, 4 linhas por warp. Lista vazia ou maior que HS_CAP: cada SM faz a cabeca cheia
//     das suas linhas (o caminho antigo; contado em err[2]).
#pragma once

enum { TS4 = 9 * 512 + 64, TB1 = 2 * 512 };   // bytes por tile de 4 linhas: plano de 4 bits + sc + d | plano do 5o bit
enum { F_SCR = 32, F_SCR5 = 64 };              // flags: triagem ligada; passo A com 5 bits (sampling). k' em flags >> 16
#define HS_CAP 65536                           // s6.rs: HS_CAP (linhas na lista do passo D)
#define HS_G 8192                              // floats por area de maximos por warp (nsm * NWP <= 512 * 16)
#define HS_SL (1.f + 1.f / 512.f)
#define HS_EPS 1e-4f
// scratch (LP[NLAY].cst): G1 [HS_G] f32, G2 [HS_G] f32, lista [HS_CAP] i32. Contador da lista: A_ + OG2 (zerado no token).

__device__ __forceinline__ u32 hs_key(float v) { const u32 u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float hs_unkey(u32 k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
// 4 bits (bit j -> byte j, 0 ou 1)
__device__ __forceinline__ u32 hs_spread(u32 b) { return (b * 0x00204081u) & 0x01010101u; }

// Meia unidade (n = 0: pesos 0-127 da unidade, n = 1: 128-255) da triagem: soma em acc e cota (sem folga) em bnd contra o x
// da smem. xu = os 256 floats da unidade, xs / xl = soma e soma de |x| dos seus 16 sub-blocos. h = os 16 words de nibbles da
// metade (pedacos 4n .. 4n + 3 do tile), sc = os 4 words de escalas (pedaco 8), b4 = os 4 words do 5o bit da metade.
// Ordem dos nibbles: grupo g = (n * 2 + cc) * 4 + w da unit_dot<14>, words 2g = q[0] | q[2] << 4 e 2g + 1 = q[1] | q[3] << 4;
// o 5o bit do byte j do q[kq] do grupo g e o bit (g & 1) * 16 + 4 kq + j da word g >> 1.
template <bool B5>
__device__ __forceinline__ void half_scr(const u32* h, const u32* b4, const u32* sc, int n, float d, const float* xu, const float* xs, const float* xl, float& acc, float& bnd) {
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const int g = cc * 4 + w;   // grupo dentro da metade
            const u32 P = h[2 * g], Q = h[2 * g + 1];
            u32 k[4] = {P & 0x0F0F0F0Fu, Q & 0x0F0F0F0Fu, (P >> 4) & 0x0F0F0F0Fu, (Q >> 4) & 0x0F0F0F0Fu};
            if (B5) {
                const u32 hb = b4[g >> 1] >> ((g & 1) * 16);
#pragma unroll
                for (int kq = 0; kq < 4; kq++) k[kq] = (k[kq] << 1) | hs_spread((hb >> (4 * kq)) & 15u);
            }
#pragma unroll
            for (int kq = 0; kq < 4; kq++) a[kq] = dot4a(k[kq], ld4(xu + 128 * n + 32 * kq + 16 * cc + 4 * w), B5 ? B0 + 16.f : B0 + 8.f, a[kq]);
        }
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            const int sb = 8 * n + cc + 2 * kq;
            const float v = d * (float)sbyte(sc, sb);
            acc = FMA(v, B5 ? FMA(2.f, a[kq], 0.5f * xs[sb]) : FMA(4.f, a[kq], 1.5f * xs[sb]), acc);
            bnd = FMA(fabsf(v), xl[sb], bnd);
        }
    }
}

// Refino de uma unidade de 4 para 5 bits: o que somar a S (sum d sc (2 sum b x - sum x)) e a cota nova (sem folga).
__device__ __forceinline__ void unit_ref(const u32* sc, const u32* bt, float d, const float* xu, const float* xs, const float* xl, float& s, float& b) {
    float acc = 0.f, bnd = 0.f;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int w = 0; w < 4; w++) {
                const int g = (n * 2 + cc) * 4 + w;
                const u32 h = bt[g >> 1] >> ((g & 1) * 16);
#pragma unroll
                for (int kq = 0; kq < 4; kq++) a[kq] = dot4a(hs_spread((h >> (4 * kq)) & 15u), ld4(xu + 128 * n + 32 * kq + 16 * cc + 4 * w), B0, a[kq]);
            }
#pragma unroll
            for (int kq = 0; kq < 4; kq++) {
                const int sb = 8 * n + cc + 2 * kq;
                const float v = d * (float)sbyte(sc, sb);
                acc = FMA(v, FMA(2.f, a[kq], -xs[sb]), acc);
                bnd = FMA(fabsf(v), xl[sb], bnd);
            }
        }
    s = acc; b = 0.5f * bnd;
}

// Uma linha exata do Q6_K (layout do gemv_fast; 8 lanes por linha, 4 linhas por warp): os mesmos bits do rows<14, false, true>
// com U = 8 (mesma unit_dot<14> e a mesma reducao 4, 2, 1). Vale em todas as lanes do grupo de 8.
__device__ __forceinline__ float q6_row(const u8* mw, int row, int lane, const float* x64) {
    const int u = lane & 7, l = (row & 3) * 8 + u;
    const u8* tp = mw + (size_t)(row >> 2) * T14;
    u32 c[52];
#pragma unroll
    for (int i = 0; i < 13; i++) { const uint4 v = __ldcs((const uint4*)(tp + i * 512) + l); c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
    const u32 t0 = __ldcs((const unsigned short*)(tp + 13 * 512) + l);
    float acc = 0.f;
    acc += unit_dot<14>(c, t0, 0, x64 + u * 260, x64);
    for (int o = 4; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// Barreira de grade (contador zerado no inicio do token, um arrive por SM); erro / tempo esgotado como o poll do s6_body.
__device__ __forceinline__ void hs_sync(u32* c, int nsm, int* err, int L) {
    __syncthreads();
    if (threadIdx.x == 0) {
        red_rel(c);
        const long long c0 = clock64(); int it = 0;
        while ((int)(ld_acq(c) - (u32)nsm) < 0) if ((++it & 255) == 0 && (*(volatile int*)err || clock64() - c0 > TIMEOUT_CYC)) { atomicCAS(err, 0, 1 + L); break; }
    }
    __syncthreads();
}

// k-esimo maior de G[0, n) (k <= n), igual em todas as threads do bloco. k = 1: maximo; senao radix de 8 bits sobre a
// chave ordenada do f32 (4 passadas). hist: 256 u32 de smem, shv: 2.
__device__ float hs_kth(const float* G, int n, int k, u32* hist, u32* shv) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (k <= 1) {
        u32 m = 0;
        for (int i = tid; i < n; i += NT) m = max(m, hs_key(__ldcg(G + i)));
        m = __reduce_max_sync(0xffffffffu, m);
        if (lane == 0) hist[wid] = m;
        __syncthreads();
        if (wid == 0) { u32 v = lane < NWP ? hist[lane] : 0u; v = __reduce_max_sync(0xffffffffu, v); if (lane == 0) shv[0] = v; }
        __syncthreads();
        const u32 r = shv[0];
        __syncthreads();
        return hs_unkey(r);
    }
    u32 pre = 0, msk = 0, kk = (u32)k;
    for (int p = 3; p >= 0; p--) {
        for (int i = tid; i < 256; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += NT) { const u32 v = hs_key(__ldcg(G + i)); if ((v & msk) == pre) atomicAdd(hist + ((v >> (8 * p)) & 255u), 1u); }
        __syncthreads();
        if (wid == 0) {   // lane l: faixas 255 - 8l ... 248 - 8l, da maior para a menor
            u32 c[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) { c[j] = hist[255 - 8 * lane - j]; s += c[j]; }
            u32 inc = s;
            for (int o = 1; o < 32; o <<= 1) { const u32 t = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += t; }
            const unsigned m = __ballot_sync(0xffffffffu, inc >= kk);
            if (lane == __ffs(m) - 1) {
                u32 a = inc - s; int j = 0;
                for (; j < 7 && a + c[j] < kk; j++) a += c[j];
                shv[0] = 255 - 8 * lane - j; shv[1] = kk - a;
            }
        }
        __syncthreads();
        pre |= shv[0] << (8 * p); msk |= 255u << (8 * p); kk = shv[1];
        __syncthreads();
    }
    return hs_unkey(pre);
}

// A cabeca com triagem nas linhas [4 t0, 4 (t0 + nt)) deste SM (os tiles do rows<14>). mw = Q6_K (VRAM ou host mapeado),
// m4 / m1 = planos, scr = scratch, hcb = smem livre na fase da cabeca. B5: passo A com 5 bits (sem o passo B).
template <bool B5>
__device__ __forceinline__ void head_scr(const u8* mw, const u8* m4, const u8* m1, float* scr, float* logits, u32* A_, int* err, int L,
                                      int t0, int nt, int nsm, int kp, const float* x64, u8* hcb) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, u = lane & 7, nr = nt * 4;
    float *S = (float*)hcb, *Bd = S + nr, *xs = Bd + nr, *xl = xs + 128;
    u32 *hist = (u32*)(xl + 128), *shv = hist + 256, *nl = shv + 2; int* own = (int*)(nl + 2);
    float *G1 = scr, *G2 = scr + HS_G; int* cand = (int*)(scr + 2 * HS_G);
    u32* cnt = A_ + OG2;
    if (tid < 128) {
        float a = 0.f, b = 0.f;
        for (int j = 0; j < 16; j++) { const int i = tid * 16 + j; const float v = x64[(i >> 8) * 260 + (i & 255)]; a += v; b += fabsf(v); }
        xs[tid] = a; xl[tid] = b;
    }
    if (tid == 0) *nl = 0;
    for (int r = tid; r < nr; r += NT) logits[(size_t)t0 * 4 + r] = __int_as_float(0xff800000);
    __syncthreads();
    // ---- A: triagem das minhas linhas, em meias unidades: a metade 1 do tile sai da memoria durante a conta da metade 0, e a
    // metade 0 do proximo tile do warp durante a conta da metade 1 (nos registradores que a metade 0 liberou). Sem isso o
    // warp fica parado na conta com nada em voo e a triagem nao chega na banda da memoria.
    float wm = __int_as_float(0xff800000);
    u32 h0[16], h1[16], b0[4], b1[4], sc[4], dh = 0;
    auto ldh = [&](int k, int n, u32* hv, u32* bv) {
        const size_t t = (size_t)(t0 + k);
#pragma unroll
        for (int i = 0; i < 4; i++) { const uint4 v = __ldcs((const uint4*)(m4 + t * TS4 + (4 * n + i) * 512) + lane); hv[4 * i] = v.x; hv[4 * i + 1] = v.y; hv[4 * i + 2] = v.z; hv[4 * i + 3] = v.w; }
        if (B5) { const uint4 v = __ldcs((const uint4*)(m1 + t * TB1 + n * 512) + lane); bv[0] = v.x; bv[1] = v.y; bv[2] = v.z; bv[3] = v.w; }
    };
    auto ldm = [&](int k) {
        const u8* tp = m4 + (size_t)(t0 + k) * TS4;
        const uint4 v = __ldcs((const uint4*)(tp + 8 * 512) + lane); sc[0] = v.x; sc[1] = v.y; sc[2] = v.z; sc[3] = v.w;
        dh = __ldcs((const unsigned short*)(tp + 9 * 512) + lane);
    };
    if (wid < nt) { ldh(wid, 0, h0, b0); ldm(wid); }
    for (int k = wid; k < nt; k += NWP) {
        ldh(k, 1, h1, b1);
        const u32 scc[4] = {sc[0], sc[1], sc[2], sc[3]};
        const float d = hlo(dh);
        float s = 0.f, b = 0.f;
        half_scr<B5>(h0, b0, scc, 0, d, x64 + u * 260, xs + u * 16, xl + u * 16, s, b);
        if (k + NWP < nt) { ldh(k + NWP, 0, h0, b0); ldm(k + NWP); }
        half_scr<B5>(h1, b1, scc, 1, d, x64 + u * 260, xs + u * 16, xl + u * 16, s, b);
        b *= B5 ? 0.5f : 1.5f;
        for (int o = 4; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
        b = b * HS_SL + HS_EPS;
        if (u == 0) { const int r = k * 4 + (lane >> 3); S[r] = s; Bd[r] = b; wm = fmaxf(wm, s - b); }
    }
    for (int o = 16; o; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
    if (lane == 0) G1[sm * NWP + wid] = wm;
    hs_sync(A_ + OC + 16 * E4, nsm, err, L);
    float Lk = hs_kth(G1, nsm * NWP, kp, hist, shv);
    if (!B5) {
        // ---- B: as minhas linhas com hi >= L1 ganham o 5o bit (lista local na smem, 4 linhas por warp)
        for (int r0 = wid * 32; r0 < nr; r0 += NT) {
            const int r = r0 + lane;
            const bool p = r < nr && S[r] + Bd[r] >= Lk;
            const unsigned m = __ballot_sync(0xffffffffu, p);
            if (m) {
                u32 base = 0;
                if (lane == __ffs(m) - 1) base = atomicAdd(nl, (u32)__popc(m));
                base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
                if (p) own[base + __popc(m & ((1u << lane) - 1u))] = r;
            }
        }
        __syncthreads();
        const int no = (int)*nl;
        float wm2 = __int_as_float(0xff800000);
        for (int g = wid; 4 * g < no; g += NWP) {
            const int j = 4 * g + (lane >> 3);
            const bool ok = j < no;
            const int r = own[ok ? j : 4 * g];
            const size_t t = (size_t)(t0 + (r >> 2));
            const int l = (r & 3) * 8 + u;
            const uint4 sv = __ldcs((const uint4*)(m4 + t * TS4 + 8 * 512) + l);
            const u32 sc[4] = {sv.x, sv.y, sv.z, sv.w};
            u32 bt[8];
#pragma unroll
            for (int i = 0; i < 2; i++) { const uint4 v = __ldcs((const uint4*)(m1 + t * TB1 + i * 512) + l); bt[4 * i] = v.x; bt[4 * i + 1] = v.y; bt[4 * i + 2] = v.z; bt[4 * i + 3] = v.w; }
            const float d = hlo(__ldcs((const unsigned short*)(m4 + t * TS4 + 9 * 512) + l));
            float s, b;
            unit_ref(sc, bt, d, x64 + u * 260, xs + u * 16, xl + u * 16, s, b);
            for (int o = 4; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if (ok && u == 0) { const float s5 = S[r] + s, b5 = b * HS_SL + HS_EPS; S[r] = s5; Bd[r] = b5; wm2 = fmaxf(wm2, s5 - b5); }
        }
        for (int o = 16; o; o >>= 1) wm2 = fmaxf(wm2, __shfl_xor_sync(0xffffffffu, wm2, o));
        if (lane == 0) G2[sm * NWP + wid] = wm2;
        hs_sync(A_ + OC + 16 * E5, nsm, err, L);
        Lk = fmaxf(Lk, hs_kth(G2, nsm * NWP, kp, hist, shv));   // as linhas nao refinadas tem hi < L1 <= L: ficam fora
    }
    // ---- C: lista global das linhas com hi >= L
    for (int r0 = wid * 32; r0 < nr; r0 += NT) {
        const int r = r0 + lane;
        const bool p = r < nr && S[r] + Bd[r] >= Lk;
        const unsigned m = __ballot_sync(0xffffffffu, p);
        if (m) {
            u32 base = 0;
            if (lane == __ffs(m) - 1) base = atomicAdd(cnt, (u32)__popc(m));
            base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
            const u32 slot = base + __popc(m & ((1u << lane) - 1u));
            if (p && slot < HS_CAP) cand[slot] = t0 * 4 + r;
        }
    }
    hs_sync(A_ + OC + 16 * E6, nsm, err, L);
    // ---- D: Q6_K exato da lista (ou a cabeca cheia das minhas linhas)
    const u32 nc = __ldcg(cnt);
    if (nc && nc <= HS_CAP) {
        for (int g = sm * NWP + wid; 4 * g < (int)nc; g += nsm * NWP) {
            const int j = 4 * g + (lane >> 3);
            const bool ok = j < (int)nc;
            const int row = __ldcg(cand + (ok ? j : 4 * g));
            const float v = q6_row(mw, row, lane, x64);
            if (ok && u == 0) logits[row] = v;
        }
    } else rows<14, false, true>(mw + (size_t)t0 * T14, nt, 8, x64, logits + (size_t)t0 * 4, wid, lane);
    if (sm == 0 && tid == 0) { err[1] = (int)nc; err[2] = !(nc && nc <= HS_CAP); }
}

// A cabeca com triagem (F_SCR), depois do s6_run: x = o `a` da camada NLAY que ficou em acc + OA (o mesmo x64 do s6_run).
// Smem dinamica: x64 (8 x 260 f32) e a area do head_scr (s6/head.rs: hs_smem). Contadores de grade E4 / E5 / E6 e OG2 da
// regiao NLAY: zerados pelo s6_run deste token, sem outro uso na cabeca. QR_S6_PROF: o carimbo 6 da cabeca e o fim daqui.
template <bool B5>
__device__ __forceinline__ void hscr_body(const Cfg& C) {
    extern __shared__ __align__(16) u8 smem[];
    float* x64 = (float*)smem; u8* hcb = smem + 8 * 260 * 4;
    const int tid = threadIdx.x, sm = blockIdx.x, nsm = C.nsm;
    const LP* lp = C.lp + NLAY;
    u32* A_ = C.acc + (size_t)NLAY * LW;
    for (int i = tid; i < 2048; i += NT) x64[(i >> 8) * 260 + (i & 255)] = __ldcg((const float*)(A_ + OA) + i);
    __syncthreads();
    const int t0 = (int)((long long)sm * C.nht / nsm), nt_ = (int)((long long)(sm + 1) * C.nht / nsm) - t0;
    head_scr<B5>((const u8*)__ldcg(&lp->mw), (const u8*)__ldcg(&lp->mb), (const u8*)__ldcg(&lp->st), (float*)__ldcg(&lp->cst), C.logits, A_, C.err,
                 NLAY, t0, nt_, nsm, C.flags >> 16, x64, hcb);
    if (C.tl && tid == 0) C.tl[((size_t)sm * (NLAY + 1) + NLAY) * NST + 6] = (u32)gt();
}
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr(Cfg C) { hscr_body<false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5(Cfg C) { hscr_body<true>(C); }

// ---- Cabeca com triagem de NC colunas (verificacao): UM lancamento cooperativo que le os planos uma vez para as NC colunas
// (antes: NC lancamentos de s6_hscr, cada um lendo os 290 MB). Greedy (B5 = false, k' = 1): por coluna, a mesma conta do
// head_scr<false> bit a bit (mesma conversao do nibble, a mesma cadeia de FMA do dot4a e a mesma dobra em acc / bnd): S, B,
// L1, refino e L iguais aos do s6_hscr da coluna. Sampling (B5 = true, k' = top_k + 1 de C.flags >> 16): passo A com os dois
// planos, como o s6_hscr5, sem o passo B; a lista de cada coluna contem as k' maiores (cota rigorosa), entao o sorteio da
// coluna ve os mesmos top_k logits que o passo T = 1. Em ambos as linhas reavaliadas saem no Q6_K exato com os mesmos bits do
// rows<14>. S e B ficam na memoria global (NC x 3032 linhas por SM nao cabem na smem junto com os x das colunas).
// Scratch hv (s6/head.rs: HV_LEN): G1 [8][HS_GV], G2 [8][HS_GV] f32, listas [8][HS_CAP] i32, SB [8][4 nht] float2.
#define HX 2080   // floats por coluna na smem: 8 unidades x 260
#define HS_GV 2048
template <int NC, bool B5>
__device__ __forceinline__ void half_scrN(const u32* h, const u32* b4, const u32* sc, int n, float d, const float* xu, const float* xs, const float* xl, float* acc, float* bnd) {
#pragma unroll
    for (int cc = 0; cc < 2; cc++)
#pragma unroll
        for (int kq = 0; kq < 4; kq++) {
            float a[NC];
#pragma unroll
            for (int j = 0; j < NC; j++) a[j] = 0.f;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                const int g = cc * 4 + w;
                u32 k = ((kq & 1 ? h[2 * g + 1] : h[2 * g]) >> (kq & 2 ? 4 : 0)) & 0x0F0F0F0Fu;
                if (B5) k = (k << 1) | hs_spread((b4[g >> 1] >> ((g & 1) * 16 + 4 * kq)) & 15u);   // q5 = 2 k + b (half_scr<true>)
                const float bias = B5 ? B0 + 16.f : B0 + 8.f;
                const float f0 = ub(k, 0) - bias, f1 = ub(k, 1) - bias, f2 = ub(k, 2) - bias, f3 = ub(k, 3) - bias;
                const int o = 128 * n + 32 * kq + 16 * cc + 4 * w;
#pragma unroll
                for (int j = 0; j < NC; j++) { const float4 x = ld4(xu + j * HX + o); a[j] = a[j] + FMA(f3, x.w, FMA(f2, x.z, FMA(f1, x.y, f0 * x.x))); }
            }
            const int sb = 8 * n + cc + 2 * kq;
            const float v = d * (float)sbyte(sc, sb);
#pragma unroll
            for (int j = 0; j < NC; j++) {
                acc[j] = FMA(v, B5 ? FMA(2.f, a[j], 0.5f * xs[j * 128 + sb]) : FMA(4.f, a[j], 1.5f * xs[j * 128 + sb]), acc[j]);
                bnd[j] = FMA(fabsf(v), xl[j * 128 + sb], bnd[j]);
            }
        }
}

// Passo A do head_scrN (funcao propria: a alocacao de registradores do laco quente nao divide espaco com os passos B a D)
template <int NC, bool B5>
__device__ __noinline__ void hsN_a(const u8* m4, const u8* m1, float2* SB, size_t sbs, float* G1, int t0, int nt, const float* x64, const float* xs, const float* xl) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, u = lane & 7;
    // ---- A: as minhas linhas contra as NC colunas, meias unidades em voo como no head_scr
    float wm[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) wm[j] = __int_as_float(0xff800000);
    u32 h0[16], h1[16], b0[4], b1[4], sc[4], dh = 0;
    auto ldh = [&](int k, int n, u32* hq, u32* bq) {
        const size_t t = (size_t)(t0 + k);
#pragma unroll
        for (int i = 0; i < 4; i++) { const uint4 v = __ldcs((const uint4*)(m4 + t * TS4 + (4 * n + i) * 512) + lane); hq[4 * i] = v.x; hq[4 * i + 1] = v.y; hq[4 * i + 2] = v.z; hq[4 * i + 3] = v.w; }
        if (B5) { const uint4 v = __ldcs((const uint4*)(m1 + t * TB1 + n * 512) + lane); bq[0] = v.x; bq[1] = v.y; bq[2] = v.z; bq[3] = v.w; }
    };
    auto ldm = [&](int k) {
        const u8* tp = m4 + (size_t)(t0 + k) * TS4;
        const uint4 v = __ldcs((const uint4*)(tp + 8 * 512) + lane); sc[0] = v.x; sc[1] = v.y; sc[2] = v.z; sc[3] = v.w;
        dh = __ldcs((const unsigned short*)(tp + 9 * 512) + lane);
    };
    if (wid < nt) { ldh(wid, 0, h0, b0); ldm(wid); }
    for (int k = wid; k < nt; k += NWP) {
        ldh(k, 1, h1, b1);
        const u32 scc[4] = {sc[0], sc[1], sc[2], sc[3]};
        const float d = hlo(dh);
        float s[NC], b[NC];
#pragma unroll
        for (int j = 0; j < NC; j++) { s[j] = 0.f; b[j] = 0.f; }
        half_scrN<NC, B5>(h0, b0, scc, 0, d, x64 + u * 260, xs + u * 16, xl + u * 16, s, b);
        if (k + NWP < nt) { ldh(k + NWP, 0, h0, b0); ldm(k + NWP); }
        half_scrN<NC, B5>(h1, b1, scc, 1, d, x64 + u * 260, xs + u * 16, xl + u * 16, s, b);
        const int r = (t0 + k) * 4 + (lane >> 3);
#pragma unroll
        for (int j = 0; j < NC; j++) {
            float sj = s[j], bj = b[j] * (B5 ? 0.5f : 1.5f);
            for (int o = 4; o; o >>= 1) { sj += __shfl_xor_sync(0xffffffffu, sj, o); bj += __shfl_xor_sync(0xffffffffu, bj, o); }
            bj = bj * HS_SL + HS_EPS;
            if (u == 0) { __stcg(SB + j * sbs + r, make_float2(sj, bj)); wm[j] = fmaxf(wm[j], sj - bj); }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; j++) {
        float w = wm[j];
        for (int o = 16; o; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) G1[j * HS_GV + sm * NWP + wid] = w;
    }
}

template <int NC, bool B5>
__device__ __forceinline__ void head_scrN(const u8* mw, const u8* m4, const u8* m1, float* hv, float* logits, size_t lstr, u32* A0, int* err,
                                       int t0, int nt, int nsm, int nht, int kp, const float* x64, u8* hcb) {
    constexpr size_t CWH = (size_t)(NLAY + 1) * LW;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, u = lane & 7, nr = nt * 4;
    float *xs = (float*)hcb, *xl = xs + NC * 128;
    u32 *hist = (u32*)(xl + NC * 128), *shv = hist + 256, *nl = shv + 2; float* Ls = (float*)(nl + 2); int* own = (int*)(Ls + 8);
    float *G1 = hv, *G2 = hv + 8 * HS_GV; int* cand = (int*)(hv + 16 * HS_GV); float2* SB = (float2*)(cand + 8 * HS_CAP);
    const size_t sbs = (size_t)4 * nht;
    for (int i = tid; i < NC * 128; i += NT) {
        const int j = i >> 7, q = i & 127;
        float a = 0.f, b = 0.f;
        for (int l = 0; l < 16; l++) { const int e = q * 16 + l; const float v = x64[j * HX + (e >> 8) * 260 + (e & 255)]; a += v; b += fabsf(v); }
        xs[i] = a; xl[i] = b;
    }
    for (int j = 0; j < NC; j++) for (int r = tid; r < nr; r += NT) logits[j * lstr + (size_t)t0 * 4 + r] = __int_as_float(0xff800000);
    __syncthreads();
    hsN_a<NC, B5>(m4, m1, SB, sbs, G1, t0, nt, x64, xs, xl);
    hs_sync(A0 + OC + 16 * E4, nsm, err, NLAY);
    // ---- B: por coluna, as minhas linhas com hi >= L1 ganham o 5o bit (so greedy: no sampling o passo A ja tem 5 bits)
    for (int j = 0; j < (B5 ? 0 : NC); j++) {
        const float L1 = hs_kth(G1 + j * HS_GV, nsm * NWP, 1, hist, shv);
        if (tid == 0) { *nl = 0; Ls[j] = L1; }
        __syncthreads();
        float2* sbj = SB + j * sbs + (size_t)t0 * 4;
        for (int r0 = wid * 32; r0 < nr; r0 += NT) {
            const int r = r0 + lane;
            bool p = false;
            if (r < nr) { const float2 v = __ldcg(sbj + r); p = v.x + v.y >= L1; }
            const unsigned m = __ballot_sync(0xffffffffu, p);
            if (m) {
                u32 base = 0;
                if (lane == __ffs(m) - 1) base = atomicAdd(nl, (u32)__popc(m));
                base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
                if (p) own[base + __popc(m & ((1u << lane) - 1u))] = r;
            }
        }
        __syncthreads();
        const int no = (int)*nl;
        float wm2 = __int_as_float(0xff800000);
        for (int g = wid; 4 * g < no; g += NWP) {
            const int q = 4 * g + (lane >> 3);
            const bool ok = q < no;
            const int r = own[ok ? q : 4 * g];
            const size_t t = (size_t)(t0 + (r >> 2));
            const int l = (r & 3) * 8 + u;
            const uint4 sv = __ldcs((const uint4*)(m4 + t * TS4 + 8 * 512) + l);
            const u32 scq[4] = {sv.x, sv.y, sv.z, sv.w};
            u32 bt[8];
#pragma unroll
            for (int i = 0; i < 2; i++) { const uint4 v = __ldcs((const uint4*)(m1 + t * TB1 + i * 512) + l); bt[4 * i] = v.x; bt[4 * i + 1] = v.y; bt[4 * i + 2] = v.z; bt[4 * i + 3] = v.w; }
            const float d = hlo(__ldcs((const unsigned short*)(m4 + t * TS4 + 9 * 512) + l));
            float s, b;
            unit_ref(scq, bt, d, x64 + j * HX + u * 260, xs + j * 128 + u * 16, xl + j * 128 + u * 16, s, b);
            for (int o = 4; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if (ok && u == 0) { const float2 v = __ldcg(sbj + r); const float s5 = v.x + s, b5 = b * HS_SL + HS_EPS; __stcg(sbj + r, make_float2(s5, b5)); wm2 = fmaxf(wm2, s5 - b5); }
        }
        for (int o = 16; o; o >>= 1) wm2 = fmaxf(wm2, __shfl_xor_sync(0xffffffffu, wm2, o));
        if (lane == 0) G2[j * HS_GV + sm * NWP + wid] = wm2;
        __syncthreads();   // own / nl da proxima coluna
    }
    if (!B5) hs_sync(A0 + OC + 16 * E5, nsm, err, NLAY);
    // ---- C: por coluna, a lista global das linhas com hi >= L (L = o k'-esimo maior lo)
    for (int j = 0; j < NC; j++) {
        const float Lk = B5 ? hs_kth(G1 + j * HS_GV, nsm * NWP, kp, hist, shv) : fmaxf(Ls[j], hs_kth(G2 + j * HS_GV, nsm * NWP, 1, hist, shv));
        const float2* sbj = SB + j * sbs + (size_t)t0 * 4;
        u32* cnt = A0 + j * CWH + OG2;
        int* cj = cand + j * HS_CAP;
        for (int r0 = wid * 32; r0 < nr; r0 += NT) {
            const int r = r0 + lane;
            bool p = false;
            if (r < nr) { const float2 v = __ldcg(sbj + r); p = v.x + v.y >= Lk; }
            const unsigned m = __ballot_sync(0xffffffffu, p);
            if (m) {
                u32 base = 0;
                if (lane == __ffs(m) - 1) base = atomicAdd(cnt, (u32)__popc(m));
                base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
                const u32 slot = base + __popc(m & ((1u << lane) - 1u));
                if (p && slot < HS_CAP) cj[slot] = t0 * 4 + r;
            }
        }
    }
    hs_sync(A0 + OC + 16 * E6, nsm, err, NLAY);
    // ---- D: Q6_K exato das NC listas (grupos de 4 linhas espalhados pela grade), ou a cabeca cheia da coluna
    u32 ncs[NC]; int ng = 0, tot = 0, bad = 0;
#pragma unroll
    for (int j = 0; j < NC; j++) { ncs[j] = __ldcg(A0 + j * CWH + OG2); const bool ok = ncs[j] && ncs[j] <= HS_CAP; ng += ok ? (int)(ncs[j] + 3) / 4 : 0; tot += (int)ncs[j]; bad += !ok; }
    for (int gw = sm * NWP + wid; gw < ng; gw += nsm * NWP) {
        int j = 0, g = gw;   // coluna e grupo deste warp: busca linear (NC <= 8)
        u32 ncj = 0;
#pragma unroll
        for (int i = 0; i < NC; i++) {
            const int n = (ncs[i] && ncs[i] <= HS_CAP) ? (int)(ncs[i] + 3) / 4 : 0;
            if (i == j) { if (g >= n) { g -= n; j++; } else ncj = ncs[i]; }
        }
        const int q = 4 * g + (lane >> 3);
        const bool ok = q < (int)ncj;
        const int row = __ldcg(cand + j * HS_CAP + (ok ? q : 4 * g));
        const float v = q6_row(mw, row, lane, x64 + j * HX);
        if (ok && u == 0) logits[j * lstr + row] = v;
    }
#pragma unroll
    for (int j = 0; j < NC; j++) if (!(ncs[j] && ncs[j] <= HS_CAP)) rows<14, false, true>(mw + (size_t)t0 * T14, nt, 8, x64 + j * HX, logits + j * lstr + (size_t)t0 * 4, wid, lane);
    if (sm == 0 && tid == 0) { err[1] = tot; err[2] = bad; }
}

template <int NC, bool B5>
__device__ __forceinline__ void hscrN_body(const Cfg& C) {
    extern __shared__ __align__(16) u8 smem[];
    constexpr size_t CWH = (size_t)(NLAY + 1) * LW;
    float* x64 = (float*)smem; u8* hcb = smem + NC * HX * 4;
    const int tid = threadIdx.x, sm = blockIdx.x, nsm = C.nsm;
    const LP* lp = C.lp + NLAY;
    u32* A0 = C.acc + (size_t)NLAY * LW;
    for (int i = tid; i < NC * 2048; i += NT) { const int j = i >> 11, e = i & 2047; x64[j * HX + (e >> 8) * 260 + (e & 255)] = __ldcg((const float*)(A0 + j * CWH + OA) + e); }
    __syncthreads();
    const int t0 = (int)((long long)sm * C.nht / nsm), nt_ = (int)((long long)(sm + 1) * C.nht / nsm) - t0;
    head_scrN<NC, B5>((const u8*)__ldcg(&lp->mw), (const u8*)__ldcg(&lp->mb), (const u8*)__ldcg(&lp->st), C.scr, C.logits, (size_t)C.zs, A0, C.err,
                      t0, nt_, nsm, (int)C.nht, B5 ? C.flags >> 16 : 1, x64, hcb);
    if (C.tl && tid == 0) C.tl[((size_t)sm * (NLAY + 1) + NLAY) * NST + 6] = (u32)gt();
}
// s6/head.rs: HeadScr::launch_v. Cfg: acc = coluna 0, scr = hv, logits = coluna 0 com passo zs floats por coluna; no
// s6_hscr5_v{nc}, k' em flags >> 16.
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr_v2(Cfg C) { hscrN_body<2, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr_v3(Cfg C) { hscrN_body<3, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr_v4(Cfg C) { hscrN_body<4, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr_v6(Cfg C) { hscrN_body<6, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr_v8(Cfg C) { hscrN_body<8, false>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5_v2(Cfg C) { hscrN_body<2, true>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5_v3(Cfg C) { hscrN_body<3, true>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5_v4(Cfg C) { hscrN_body<4, true>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5_v6(Cfg C) { hscrN_body<6, true>(C); }
extern "C" __global__ void __launch_bounds__(NT, 1) s6_hscr5_v8(Cfg C) { hscrN_body<8, true>(C); }

// A cabeca inteira fora do s6_run (logits pedidos depois de um passo com triagem: `Model::logits`, o sampling do host):
// mesma particao e mesma conta do s6_run, x = o `a` da camada NLAY que ficou em acc + OA. Grade nsm x NT.
extern "C" __global__ void __launch_bounds__(NT, 1) s6_head(Cfg C) {
    __shared__ __align__(16) float x64[8 * 260];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, sm = blockIdx.x, nsm = C.nsm;
    const float* a = (const float*)(C.acc + (size_t)NLAY * LW + OA);
    for (int i = tid; i < 2048; i += NT) x64[(i >> 8) * 260 + (i & 255)] = __ldcg(a + i);
    __syncthreads();
    const int t0 = (int)((long long)sm * C.nht / nsm), nt_ = (int)((long long)(sm + 1) * C.nht / nsm) - t0;
    rows<14, false, true>((const u8*)__ldcg(&C.lp[NLAY].mw) + (size_t)t0 * T14, nt_, 8, x64, C.logits + (size_t)t0 * 4, wid, lane);
}

// Planos da triagem a partir do Q6_K re-arrumado (uma thread por unidade = tile x lane): nibbles k = q >> 2 e sc / d em m4,
// o 5o bit em m1. Mesma extracao de q da unit_dot<14>.
extern "C" __global__ void hs_build(const u8* q6, u8* m4, u8* m1, int nt) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= nt * 32) return;
    const int t = gi >> 5, l = gi & 31;
    const u8* tp = q6 + (size_t)t * T14;
    u32 c[52];
    for (int i = 0; i < 13; i++) { const uint4 v = ((const uint4*)(tp + i * 512))[l]; c[4 * i] = v.x; c[4 * i + 1] = v.y; c[4 * i + 2] = v.z; c[4 * i + 3] = v.w; }
    const unsigned short dd = ((const unsigned short*)(tp + 13 * 512))[l];
    const u32* ql = c; const u32* qh = c + 32;
    u32 o[32], bt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int n = 0; n < 2; n++)
        for (int cc = 0; cc < 2; cc++)
            for (int w = 0; w < 4; w++) {
                const u32 A = ql[(4 * n + cc) * 4 + w], Bq = ql[(4 * n + 2 + cc) * 4 + w], h = qh[(2 * n + cc) * 4 + w];
                u32 q[4];
                q[0] = (A & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4);
                q[1] = (Bq & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4);
                q[2] = ((A >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4);
                q[3] = ((Bq >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4);
                const int g = (n * 2 + cc) * 4 + w;
                u32 k[4];
                for (int kq = 0; kq < 4; kq++) {
                    k[kq] = (q[kq] >> 2) & 0x0F0F0F0Fu;
                    const u32 v = (q[kq] >> 1) & 0x01010101u;
                    bt[g >> 1] |= ((v | (v >> 7) | (v >> 14) | (v >> 21)) & 15u) << ((g & 1) * 16 + 4 * kq);
                }
                o[2 * g] = k[0] | (k[2] << 4); o[2 * g + 1] = k[1] | (k[3] << 4);
            }
    u8* sp = m4 + (size_t)t * TS4;
    for (int i = 0; i < 8; i++) ((uint4*)(sp + i * 512))[l] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    ((uint4*)(sp + 8 * 512))[l] = make_uint4(c[48], c[49], c[50], c[51]);
    ((unsigned short*)(sp + 9 * 512))[l] = dd;
    for (int i = 0; i < 2; i++) ((uint4*)(m1 + (size_t)t * TB1 + i * 512))[l] = make_uint4(bt[4 * i], bt[4 * i + 1], bt[4 * i + 2], bt[4 * i + 3]);
}
