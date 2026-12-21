// (F3) GEMV no teto de banda, sobre pesos RE-ARRUMADOS (gemv_fast.rs::repack). Layout, tipos e produtos parciais: gemv_fast.cuh.
#include "gemv_fast.cuh"
#include "xq8.cuh"


// Warps por bloco W e profundidade P do anel de prefetch (tiles em voo por warp, em smem). A smem do bloco =
// x (xwords) + W*P*TILE_BYTES e fica abaixo de 48 KiB (sem atributo de smem dinamica). Espelhado em gemv_fast.rs::cfg.
template <int TY> struct C;
template <> struct C<0>  { enum { W = 4, P = 6 }; };
template <> struct C<8>  { enum { W = 4, P = 3 }; };
template <> struct C<12> { enum { W = 4, P = 2 }; };
template <> struct C<13> { enum { W = 4, P = 1 }; };
template <> struct C<14> { enum { W = 4, P = 1 }; };
template <> struct C<23> { enum { W = 4, P = 2 }; };
template <> struct C<21> { enum { W = 4, P = 2 }; };


// grid = (ceil(njobs/(W*J)), nmat), block = W*32. Smem: [x | anel de W*P tiles].
// Um warp cuida de J "jobs" consecutivos; job: U >= 32 -> uma linha (U/32 tiles); U < 32 -> 32/U linhas (um tile),
// U lanes por linha. Cada warp puxa seus tiles com cp.async para o proprio trecho do anel, P na frente da conta:
// a memoria nunca espera a conta, e os registradores so guardam o tile em uso.
// Matriz do bloco y = ids ? ids[y] : y, em w + m*mat_bytes. x = x + y*x_stride (0 = compartilhado). y[blockIdx.y*rows + r].
__device__ __forceinline__ float hsigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// HU (so Q6_K f32, 1 unidade por linha, 8192 linhas = HC_UP): fusao de hc_split, hc_up e hc_pre.
//   x = li (260 f32 crus do hc_down): usa silu(li[i]/4) para i < 256 e escreve inject = li[256..260]/4;
//   as linhas estao permutadas (linha e*4+s = linha original s*2048+e), entao os 4 streams de um `e` caem em 4 lanes
//   vizinhas e a epilogue faz a[e] = 1/4 * sum_s hxn[s,e] * sigmoid(gate) sem escrever o gate.
// SW (matriz down do MoE): x e a linha [gate(cols) | up(cols)] do gate-up e o x montado e silu(gate) * up (fusao do swiglu).
// SEG (U nem multiplo nem divisor de 32, ex. 26 e 78 unidades do Muse Glimmer): o warp cuida das linhas [J*w, J*w + J),
// percorre os tiles que as cobrem (o primeiro e o ultimo podem ser lidos tambem pelo vizinho) e soma cada linha do tile
// com uma reducao de warp mascarada; a linha sai quando o tile que tem a sua ultima unidade termina.
// XQ (so int8, NT = 1): x ja e a imagem da smem feita por `gemv_fast_xq8` (x_stride em floats entre imagens); o bloco so a
// copia com cp.async, antes dos pesos. Sem XQ cada bloco quantiza o x inteiro atras dos pesos ja pedidos (no Muse,
// x de 6656-19968: 15-50 us por GEMV).
template <int TY, bool I8, int WO = 0, int PO = 0, bool HU = false, int NT = 1, bool SW = false, bool SEG = false, bool XQ = false>
__device__ __forceinline__ void body(const u8* __restrict__ w, const int* __restrict__ ids, const float* __restrict__ x,
                                     long long x_stride, float* __restrict__ y, int rows, int U, int J, long long mat_bytes,
                                     const float* __restrict__ hxn = nullptr, float* __restrict__ ha = nullptr, float* __restrict__ hinj = nullptr, int ydiv = 1) {
    typedef F<TY> Fm;
    constexpr int W = WO ? WO : C<TY>::W, P = PO ? PO : C<TY>::P;
    constexpr int TL = Fm::TL, NW = Fm::NCH * 4;
    constexpr int TILE_BYTES = 32 * (Fm::NCH * 16 + TL);
    constexpr bool KQ = TY == 12 || TY == 13;
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;               // bytes de folga por unidade
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;  // sub-blocos por unidade
    constexpr int DS = 2 * NSB + 1;                           // floats de (d, d*soma) por unidade (+1: sem conflito de banco)
    extern __shared__ __align__(16) float xs0[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int cols = U * Fm::UEL;
    const int xwords = I8 ? ((U * (Fm::UEL + XPAD) + 3) / 4 + U * DS + 3) / 4 * 4 : (U * (Fm::UEL + Fm::PAD) + cols / 32 + 3) / 4 * 4;
    u8* ring = (u8*)(xs0 + (long long)xwords * NT) + (long long)warp * P * TILE_BYTES;
    const int m = ids ? ids[blockIdx.y] : blockIdx.y;
    const u8* wm = w + (long long)m * mat_bytes;
    const int tpj = U >= 32 ? U / 32 : 1, rpj = U >= 32 ? 1 : 32 / U;
    const int jobs = (rows + rpj - 1) / rpj;
    const int job0 = (blockIdx.x * W + warp) * J;
    const int r0 = job0, r1 = SEG ? min(rows, r0 + J) : 0;  // SEG: linhas [r0, r1)
    const long long tile0 = SEG ? (r0 < r1 ? (long long)r0 * U / 32 : 0) : (long long)job0 * tpj;
    // tiles deste warp; <= 0: sem trabalho
    const int S = SEG ? (r0 < r1 ? (int)(((long long)r1 * U - 1) / 32 - tile0 + 1) : 0) : min(J, jobs - job0) * tpj;

    auto issue = [&](int s) {  // tile s -> slot s % P; sempre fecha um grupo (contagem uniforme)
        if (s < S) {
            const u8* tb = wm + (tile0 + s) * TILE_BYTES;
            u8* sl = ring + (s % P) * TILE_BYTES;
#pragma unroll
            for (int k = 0; k < Fm::NCH; k++) cp16(sl + k * 512 + lane * 16, tb + k * 512 + lane * 16);
            if (TL == 2) { if (!(lane & 1)) cp4(sl + Fm::NCH * 512 + lane * 2, tb + Fm::NCH * 512 + lane * 2); }  // 4 B cobrem 2 lanes
            if (TL == 4) cp4(sl + Fm::NCH * 512 + lane * 4, tb + Fm::NCH * 512 + lane * 4);
            if (TL == 8) cp8(sl + Fm::NCH * 512 + lane * 8, tb + Fm::NCH * 512 + lane * 8);
        }
        cp_commit();
    };
    static_assert(!XQ || (I8 && NT == 1 && !SW && !HU), "XQ: int8, 1 coluna");
    if constexpr (XQ) {  // grupo mais antigo: a imagem de x chega antes dos pesos
        const u8* xg = (const u8*)(x + (long long)(blockIdx.y / ydiv) * x_stride);
        for (int i = threadIdx.x; i < xwords / 4; i += W * 32) cp16((u8*)xs0 + i * 16, xg + i * 16);
        cp_commit();
    }
#pragma unroll
    for (int p = 0; p < P; p++) issue(p);  // os pesos saem antes de x ser preparado
    if constexpr (XQ) cp_wait<P>();

    // x -> smem com folga por unidade. f32: nos K-quants tambem as somas de cada sub-bloco de 32 (termo `min`).
    // int8: quantiza cada sub-bloco de 32 (d = amax/127) e guarda d e d*soma(q) (xsum).
    // NT colunas: coluna tc em x + (blockIdx.y*NT + tc)*x_stride (grupos de experts do prefill; densa: grid.y = 1);
    // NT == 1: x + (blockIdx.y/ydiv)*x_stride
#pragma unroll 1
    for (int tc = 0; tc < (XQ ? 0 : NT); tc++) {
    float* xs = xs0 + (long long)tc * xwords;
    const float* xg = NT == 1 ? x + (long long)(blockIdx.y / ydiv) * x_stride : x + ((long long)blockIdx.y * NT + tc) * x_stride;
    float* xsum = I8 ? xs + (U * (Fm::UEL + XPAD) + 3) / 4 : xs + U * (Fm::UEL + Fm::PAD);
    // SBU sub-blocos em voo por warp, com as cadeias de shuffle (amax, soma) intercaladas: uma volta por sub-bloco
    // esperava ~300 ns de L2 mais ~350 ciclos de reducao, e o prologo de um x de 8192 elementos passava de 20 us.
    constexpr int SBU = 8;
    const int nsb = cols / 32;
    // f32 sem somas por sub-bloco: carga vetorial (float4, 512 B por warp), 8 em voo por thread; o laco por sub-bloco
    // abaixo precisava de ~cols/(32*W*SBU) voltas de latencia de L2 (8 para o x de 8192 do hc_down).
    const bool vec = !I8 && !KQ && (((size_t)xg & 15) == 0);
    if (vec) {
        constexpr int V = 8;
        const int n4 = cols / 4, bd = W * 32;
        for (int i0 = threadIdx.x; i0 < n4; i0 += V * bd) {
            float4 v[V], u[V];
#pragma unroll
            for (int j = 0; j < V; j++) {
                int i = i0 + j * bd;
                v[j] = i < n4 ? ((const float4*)xg)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                if (SW) u[j] = i < n4 ? ((const float4*)(xg + cols))[i] : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int j = 0; j < V; j++) {
                int i = i0 + j * bd;
                if (i < n4) {
                    if (SW) {
                        v[j].x = v[j].x * hsigm(v[j].x) * u[j].x; v[j].y = v[j].y * hsigm(v[j].y) * u[j].y;
                        v[j].z = v[j].z * hsigm(v[j].z) * u[j].z; v[j].w = v[j].w * hsigm(v[j].w) * u[j].w;
                    }
                    if (HU) {
                        v[j].x *= 0.25f; v[j].x *= hsigm(v[j].x); v[j].y *= 0.25f; v[j].y *= hsigm(v[j].y);
                        v[j].z *= 0.25f; v[j].z *= hsigm(v[j].z); v[j].w *= 0.25f; v[j].w *= hsigm(v[j].w);
                    }
                    const int e = 4 * i;
                    *(float4*)&xs[(e / Fm::UEL) * (Fm::UEL + Fm::PAD) + e % Fm::UEL] = v[j];
                }
            }
        }
    }
    for (int sb0 = warp; sb0 < nsb && !vec; sb0 += SBU * W) {
        float vv[SBU];
#pragma unroll
        for (int j = 0; j < SBU; j++) {
            int sb = sb0 + j * W;
            float t = sb < nsb ? xg[sb * 32 + lane] : 0.f;
            if (HU) { t = t * 0.25f; t = t * hsigm(t); }
            if (SW) t = sb < nsb ? t * hsigm(t) * xg[cols + sb * 32 + lane] : 0.f;
            vv[j] = t;
        }
        if (I8) {
            float am[SBU]; int q[SBU], qs[SBU];
#pragma unroll
            for (int j = 0; j < SBU; j++) am[j] = fabsf(vv[j]);
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < SBU; j++) am[j] = fmaxf(am[j], __shfl_xor_sync(0xffffffffu, am[j], o));
#pragma unroll
            for (int j = 0; j < SBU; j++) { float d = am[j] / 127.f; q[j] = (int)roundf(vv[j] * (d ? 1.f / d : 0.f)); qs[j] = q[j]; am[j] = d; }
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int j = 0; j < SBU; j++) qs[j] += __shfl_xor_sync(0xffffffffu, qs[j], o);
#pragma unroll
            for (int j = 0; j < SBU; j++) {
                const int sb = sb0 + j * W, e = sb * 32 + lane;
                if (sb < nsb) {
                    ((signed char*)xs)[(e / Fm::UEL) * (Fm::UEL + XPAD) + e % Fm::UEL] = (signed char)q[j];
                    if (lane == 0) { int u = sb / NSB, ib = sb % NSB; xsum[u * DS + 2 * ib] = am[j]; xsum[u * DS + 2 * ib + 1] = am[j] * (float)qs[j]; }
                }
            }
        } else {
            float sm[SBU];
#pragma unroll
            for (int j = 0; j < SBU; j++) sm[j] = vv[j];
            if (KQ) {
#pragma unroll
                for (int o = 16; o; o >>= 1)
#pragma unroll
                    for (int j = 0; j < SBU; j++) sm[j] += __shfl_xor_sync(0xffffffffu, sm[j], o);
            }
#pragma unroll
            for (int j = 0; j < SBU; j++) {
                const int sb = sb0 + j * W, e = sb * 32 + lane;
                if (sb < nsb) {
                    xs[(e / Fm::UEL) * (Fm::UEL + Fm::PAD) + e % Fm::UEL] = vv[j];
                    if (KQ && lane == 0) xsum[sb] = sm[j];
                }
            }
        }
    }
    if (HU && blockIdx.x == 0 && threadIdx.x < 4) hinj[tc * 4 + threadIdx.x] = xg[256 + threadIdx.x] * 0.25f;
    }
    __syncthreads();
    if (S <= 0) return;

    if constexpr (SEG) {
        float run[NT];
#pragma unroll
        for (int tc = 0; tc < NT; tc++) run[tc] = 0.f;
        for (int s = 0; s < S; s++) {
            cp_wait<P - 1>();
            __syncwarp();
            const u8* sl = ring + (s % P) * TILE_BYTES;
            u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
            for (int k = 0; k < Fm::NCH; k++) {
                uint4 v = *((const uint4*)sl + k * 32 + lane);
                c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
            }
            const u8* tp = sl + Fm::NCH * 512;
            if (TL == 2) t0 = ((const unsigned short*)tp)[lane];
            if (TL == 4) t0 = ((const u32*)tp)[lane];
            if (TL == 8) { uint2 v = ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
            __syncwarp();
            issue(s + P);
            const long long tb = (tile0 + s) * 32, i = tb + lane;
            const int uu = (int)(i % U), row = (int)(i / U);  // unidade fora de [r0, r1): conta e descarta
            float p[NT];
#pragma unroll
            for (int tc = 0; tc < NT; tc++) {
                float* xs = xs0 + (long long)tc * xwords;
                float* xsum = I8 ? xs + (U * (Fm::UEL + XPAD) + 3) / 4 : xs + U * (Fm::UEL + Fm::PAD);
                if (I8) p[tc] = unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xs + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
                else p[tc] = unit_dot<TY>(c, t0, t1, xs + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
            }
            const int rlo = max(r0, (int)(tb / U)), rhi = min(r1 - 1, (int)((tb + 31) / U));
            for (int r = rlo; r <= rhi; r++) {
#pragma unroll
                for (int tc = 0; tc < NT; tc++) {
                    float v = row == r ? p[tc] : 0.f;
                    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    run[tc] += v;
                }
                if ((long long)(r + 1) * U - 1 <= tb + 31) {  // a linha r termina neste tile
#pragma unroll
                    for (int tc = 0; tc < NT; tc++) {
                        if (lane == 0) y[((long long)blockIdx.y * NT + tc) * rows + r] = run[tc];
                        run[tc] = 0.f;
                    }
                }
            }
        }
        return;
    }
    float acc[NT];
#pragma unroll
    for (int tc = 0; tc < NT; tc++) acc[tc] = 0.f;
    const int span = U >= 32 ? 32 : U;
    for (int s = 0; s < S; s++) {
        cp_wait<P - 1>();  // restam P-1 grupos em voo: o tile s ja chegou
        __syncwarp();
        const u8* sl = ring + (s % P) * TILE_BYTES;
        u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
        for (int k = 0; k < Fm::NCH; k++) {
            uint4 v = *((const uint4*)sl + k * 32 + lane);
            c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
        }
        const u8* tp = sl + Fm::NCH * 512;
        if (TL == 2) t0 = ((const unsigned short*)tp)[lane];
        if (TL == 4) t0 = ((const u32*)tp)[lane];
        if (TL == 8) { uint2 v = ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
        __syncwarp();  // todas as lanes leram o slot: pode reusar
        issue(s + P);
        int it = s % tpj;
        int uu = U >= 32 ? it * 32 + lane : lane % U;
#pragma unroll
        for (int tc = 0; tc < NT; tc++) {
            float* xs = xs0 + (long long)tc * xwords;
            float* xsum = I8 ? xs + (U * (Fm::UEL + XPAD) + 3) / 4 : xs + U * (Fm::UEL + Fm::PAD);
            if (I8) acc[tc] += unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xs + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
            else acc[tc] += unit_dot<TY>(c, t0, t1, xs + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
        }
        if (it == tpj - 1) {
#pragma unroll
            for (int tc = 0; tc < NT; tc++) {
                for (int o = span / 2; o; o >>= 1) acc[tc] += __shfl_xor_sync(0xffffffffu, acc[tc], o);
                int job = job0 + s / tpj;
                int row = job * rpj + (U >= 32 ? 0 : lane / U);
                if (HU) {
                    const int base = lane & ~3;
                    const float xv = row < rows ? hxn[tc * 8192 + (row & 3) * 2048 + (row >> 2)] : 0.f;
                    float sum = 0.f;
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float g = __shfl_sync(0xffffffffu, acc[tc], base + q), xq = __shfl_sync(0xffffffffu, xv, base + q);
                        sum += xq * hsigm(g);
                    }
                    if ((lane & 3) == 0 && row < rows) ha[tc * 2048 + (row >> 2)] = 0.25f * sum;
                } else if (lane % span == 0 && row < rows) y[((long long)blockIdx.y * NT + tc) * rows + row] = acc[tc];
                acc[tc] = 0.f;
            }
        }
    }
}

#define GEMV(NAME, TY, I8, SUF)                                                                                          \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME(                                    \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body<TY, I8>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv);                                                     \
    }
GEMV(f32, 0, false, )
GEMV(q8_0, 8, false, )
GEMV(q4_k, 12, false, )
GEMV(q5_k, 13, false, )
GEMV(q6_k, 14, false, )
GEMV(iq4_xs, 23, false, )
GEMV(q8_0, 8, true, 8)
GEMV(q4_k, 12, true, 8)
GEMV(q5_k, 13, true, 8)
GEMV(q6_k, 14, true, 8)
GEMV(iq4_xs, 23, true, 8)
GEMV(iq3_s, 21, false, )
GEMV(iq3_s, 21, true, 8)
// NT colunas de x (tokens) por lancamento: coluna tc do bloco y em x + (y*NT + tc)*x_stride, matriz ids[y] (ou y), saida
// y[(y*NT + tc)*rows + r]. Densa: ids = 0, grid.y = 1; prefill: um bloco y por grupo de ate NT tokens do mesmo expert.
#define GEMVN(NAME, TY, I8, SUF, N)                                                                                          extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME##_n##N(                                    const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) {         body<TY, I8, 0, 0, false, N>(w, ids, x, x_stride, y, rows, U, J, mat_bytes);                                        }
#define GEMVNS(N) GEMVN(f32, 0, false, , N) GEMVN(q8_0, 8, false, , N) GEMVN(q4_k, 12, false, , N) GEMVN(q5_k, 13, false, , N) GEMVN(q6_k, 14, false, , N) GEMVN(iq4_xs, 23, false, , N) GEMVN(q8_0, 8, true, 8, N) GEMVN(q4_k, 12, true, 8, N) GEMVN(q5_k, 13, true, 8, N) GEMVN(q6_k, 14, true, 8, N) GEMVN(iq4_xs, 23, true, 8, N) GEMVN(iq3_s, 21, false, , N) GEMVN(iq3_s, 21, true, 8, N)
GEMVNS(2) GEMVNS(3) GEMVNS(4) GEMVNS(8)

// Down do MoE com o swiglu no staging de x (SW): `_sw` (1 coluna, ids/ydiv como o GEMV normal) e `_sw_n{2,3,4}`.
#define GEMVSW(NAME, TY, I8, SUF)                                                                                            extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME##_sw(                                       const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) {         body<TY, I8, 0, 0, false, 1, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv);                  }
#define GEMVSWN(NAME, TY, I8, SUF, N)                                                                                        extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME##_sw_n##N(                                  const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) {         body<TY, I8, 0, 0, false, N, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes);                                                  }
#define GEMVSWS(NAME, TY, I8, SUF) GEMVSW(NAME, TY, I8, SUF) GEMVSWN(NAME, TY, I8, SUF, 2) GEMVSWN(NAME, TY, I8, SUF, 3) GEMVSWN(NAME, TY, I8, SUF, 4) GEMVSWN(NAME, TY, I8, SUF, 8)
GEMVSWS(q8_0, 8, false, ) GEMVSWS(q4_k, 12, false, ) GEMVSWS(q5_k, 13, false, ) GEMVSWS(q6_k, 14, false, ) GEMVSWS(iq4_xs, 23, false, ) GEMVSWS(iq3_s, 21, false, )
GEMVSWS(q8_0, 8, true, 8) GEMVSWS(q4_k, 12, true, 8) GEMVSWS(q5_k, 13, true, 8) GEMVSWS(q6_k, 14, true, 8) GEMVSWS(iq4_xs, 23, true, 8) GEMVSWS(iq3_s, 21, true, 8)

extern "C" __global__ void __launch_bounds__(C<14>::W * 32) gemv_fast_q6_k_hcup(
    const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes,
    const float* hxn, float* ha, float* hinj) {
    body<14, false, 0, 0, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, hxn, ha, hinj);
}
#define HCUPN(N)                                                                                                             extern "C" __global__ void __launch_bounds__(C<14>::W * 32) gemv_fast_q6_k_hcup_n##N(                                        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes,         const float* hxn, float* ha, float* hinj) {                                                                               body<14, false, 0, 0, true, N>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, hxn, ha, hinj);                        }
HCUPN(2) HCUPN(3) HCUPN(4) HCUPN(8)

// Variantes (W,P) so para varredura de configuracao (QR_WP=w,p no Rust).
#define GEMVWP(NAME, TY, I8, SUF, WO, PO)                                                                                    extern "C" __global__ void __launch_bounds__(WO * 32) gemv_fast##SUF##_##NAME##_w##WO##p##PO(                                const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes) {         body<TY, I8, WO, PO>(w, ids, x, x_stride, y, rows, U, J, mat_bytes);                                                 }
#define SWEEP(NAME, TY, I8, SUF)     GEMVWP(NAME, TY, I8, SUF, 2, 3) GEMVWP(NAME, TY, I8, SUF, 2, 6) GEMVWP(NAME, TY, I8, SUF, 3, 4) GEMVWP(NAME, TY, I8, SUF, 4, 2)     GEMVWP(NAME, TY, I8, SUF, 4, 3) GEMVWP(NAME, TY, I8, SUF, 6, 2) GEMVWP(NAME, TY, I8, SUF, 8, 1) GEMVWP(NAME, TY, I8, SUF, 8, 2)     GEMVWP(NAME, TY, I8, SUF, 4, 1) GEMVWP(NAME, TY, I8, SUF, 2, 2)
SWEEP(q8_0, 8, false, )
SWEEP(q8_0, 8, true, 8)

// SEG (linhas com U fora de {multiplos, divisores de 32}): `_seg` e `_sw_seg`, 1 coluna.
#define GEMVSEG(NAME, TY, I8, SUF)                                                                                           \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME##_seg(                                  \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body<TY, I8, 0, 0, false, 1, false, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv);   \
    }                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast##SUF##_##NAME##_sw_seg(                               \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body<TY, I8, 0, 0, false, 1, true, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv);    \
    }
GEMVSEG(q4_k, 12, false, ) GEMVSEG(q5_k, 13, false, ) GEMVSEG(q6_k, 14, false, ) GEMVSEG(iq4_xs, 23, false, ) GEMVSEG(iq3_s, 21, false, )
GEMVSEG(q4_k, 12, true, 8) GEMVSEG(q5_k, 13, true, 8) GEMVSEG(q6_k, 14, true, 8) GEMVSEG(iq4_xs, 23, true, 8) GEMVSEG(iq3_s, 21, true, 8)

// XQ (x pre-quantizado): `gemv_fast8_{tipo}_xq` (U multiplo/divisor de 32) e `_seg_xq`, 1 coluna.
#define GEMVXQ(NAME, TY)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast8_##NAME##_xq(                                     \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body<TY, true, 0, 0, false, 1, false, false, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv); \
    }                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast8_##NAME##_seg_xq(                                 \
        const u8* w, const int* ids, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body<TY, true, 0, 0, false, 1, false, true, true>(w, ids, x, x_stride, y, rows, U, J, mat_bytes, nullptr, nullptr, nullptr, ydiv); \
    }
GEMVXQ(q4_k, 12) GEMVXQ(q5_k, 13) GEMVXQ(q6_k, 14) GEMVXQ(iq4_xs, 23) GEMVXQ(iq3_s, 21)

// L16 (`repack_l16`): as unidades em blocos de 16 linhas, iu-major, entao o tile s do bloco tem as unidades iu = 2s e 2s+1 de
// 16 linhas e a lane l e a linha l % 16, iu 2s + l / 16: sem reducao segmentada, a lane soma a propria linha e so no fim do
// bloco as lanes l e l + 16 se juntam. O warp cuida de J blocos de 16 linhas seguidos (um trecho contiguo da matriz); x (xq) como
// no `_xq`. Matriz z = blockIdx.y em w + z * mat_bytes, saida y[z * rows + r]. U par.
template <int TY>
__device__ __forceinline__ void body16(const u8* __restrict__ w, const float* __restrict__ x, long long x_stride, float* __restrict__ y,
                                       int rows, int U, int J, long long mat_bytes, int ydiv) {
    typedef F<TY> Fm;
    constexpr int W = C<TY>::W, P = C<TY>::P, TL = Fm::TL, NW = Fm::NCH * 4;
    constexpr int TILE_BYTES = 32 * (Fm::NCH * 16 + TL), XPAD = 16, DS = 17;
    extern __shared__ __align__(16) float xs0[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int xwords = ((U * (256 + XPAD) + 3) / 4 + U * DS + 3) / 4 * 4;
    u8* ring = (u8*)(xs0 + xwords) + (long long)warp * P * TILE_BYTES;
    const u8* wm = w + (long long)blockIdx.y * mat_bytes;
    const int tpr = U / 2, rb0 = (blockIdx.x * W + warp) * J, rb1 = min(rows / 16, rb0 + J);
    const long long tile0 = (long long)rb0 * tpr;
    const int S = rb0 < rb1 ? (rb1 - rb0) * tpr : 0;
    auto issue = [&](int s) {
        if (s < S) {
            const u8* tb = wm + (tile0 + s) * TILE_BYTES;
            u8* sl = ring + (s % P) * TILE_BYTES;
#pragma unroll
            for (int k = 0; k < Fm::NCH; k++) cp16(sl + k * 512 + lane * 16, tb + k * 512 + lane * 16);
            if (TL == 2) { if (!(lane & 1)) cp4(sl + Fm::NCH * 512 + lane * 2, tb + Fm::NCH * 512 + lane * 2); }
            if (TL == 4) cp4(sl + Fm::NCH * 512 + lane * 4, tb + Fm::NCH * 512 + lane * 4);
            if (TL == 8) cp8(sl + Fm::NCH * 512 + lane * 8, tb + Fm::NCH * 512 + lane * 8);
        }
        cp_commit();
    };
    {
        const u8* xg = (const u8*)(x + (long long)(blockIdx.y / ydiv) * x_stride);
        for (int i = threadIdx.x; i < xwords / 4; i += W * 32) cp16((u8*)xs0 + i * 16, xg + i * 16);
        cp_commit();
    }
#pragma unroll
    for (int p = 0; p < P; p++) issue(p);
    cp_wait<P>();
    __syncthreads();
    if (S <= 0) return;
    const float* xsum = xs0 + (U * (256 + XPAD) + 3) / 4;
    double acc = 0.0;  // double: o erro da soma por unidades (26-130) fica abaixo do arredondamento final, a ordem pouco importa
    for (int s = 0; s < S; s++) {
        cp_wait<P - 1>();
        __syncwarp();
        const u8* sl = ring + (s % P) * TILE_BYTES;
        u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
        for (int k = 0; k < Fm::NCH; k++) {
            uint4 v = *((const uint4*)sl + k * 32 + lane);
            c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
        }
        const u8* tp = sl + Fm::NCH * 512;
        if (TL == 2) t0 = ((const unsigned short*)tp)[lane];
        if (TL == 4) t0 = ((const u32*)tp)[lane];
        if (TL == 8) { uint2 v = ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
        __syncwarp();
        issue(s + P);
        const int j = s % tpr, iu = 2 * j + (lane >> 4);
        acc += unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xs0 + iu * (256 + XPAD)), xsum + iu * DS);
        if (j == tpr - 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, 16);
            if (lane < 16) y[(long long)blockIdx.y * rows + (long long)(rb0 + s / tpr) * 16 + lane] = (float)acc;
            acc = 0.0;
        }
    }
}
#define GEMVL16(NAME, TY)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(C<TY>::W * 32) gemv_fast8_##NAME##_l16(                                    \
        const u8* w, const float* x, long long x_stride, float* y, int rows, int U, int J, long long mat_bytes, int ydiv) { \
        body16<TY>(w, x, x_stride, y, rows, U, J, mat_bytes, ydiv);                                                         \
    }
GEMVL16(q4_k, 12) GEMVL16(q5_k, 13) GEMVL16(q6_k, 14) GEMVL16(iq4_xs, 23) GEMVL16(iq3_s, 21)

// Imagem int8 de x (xq8.cuh) para os `_xq`: grid = (ceil(cols/32/8), nimg), 256 threads, um sub-bloco de 32 por warp.
// Imagem i: x + i*x_stride (sw: linha [gate | up], monta silu(gate)*up como o prologo) -> out + i*out_stride.
extern "C" __global__ void __launch_bounds__(256) gemv_fast_xq8(const float* __restrict__ x, long long x_stride, int cols, int sw,
                                                                float* __restrict__ out, long long out_stride) {
    const int lane = threadIdx.x & 31, sb = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (sb >= cols / 32) return;
    const float* xg = x + (long long)blockIdx.y * x_stride;
    const int e = sb * 32 + lane;
    float t = xg[e];
    if (sw) t = t * hsigm(t) * xg[cols + e];
    xq8_put(t, sb, cols / 256, out + (long long)blockIdx.y * out_stride);
}
