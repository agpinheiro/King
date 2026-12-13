// V0b (docs/fase-v/v0b-densos.md): GEMV denso de m = 1..8 colunas para a verificacao, sobre os pesos repacked do King
// (gemv_fast.rs::repack: tiles de 32 unidades, planos lane-major de 16 B). Escrito do zero para este fim; so reaproveita
// de gemv_fast.cuh os produtos parciais por unidade (`unit_dot8`, a mesma conta do T = 1) e o cp.async.
//
//  * Fusao horizontal: um lancamento = varias matrizes (segmentos) que leem o mesmo x. Cada bloco da grade pega uma fatia de
//    UM segmento (tabela de blocos montada no host, bytes iguais por bloco), entao a grade inteira trabalha qualquer que
//    seja o tamanho da matriz.
//  * Pesos: cp.async de 16 B por thread (planos de 512 B contiguos por warp) para um anel de tiles na smem, P na frente.
//  * x: quantizado ANTES (vd_quant: int8 por sub-bloco de 32, como o Q8_1) numa passada propria; o bloco copia o int8 para a
//    smem com cp.async, ja com folga por unidade; as m colunas reaproveitam o mesmo registrador de pesos decodificado.
//  * F32 (roteador) e BF16 (indexer) leem x em f32 direto do global (nao passam pela quantizacao).
#include "gemv_fast.cuh"

#ifndef VW
#define VW 8   // warps por bloco
#endif

struct VSeg {
    const u8* w;          // matriz repacked
    const void* x;        // int8 [col][K] (tipos quantizados) ou f32 [col][K] (F32/BF16)
    const float2* xds;    // (d, d*soma) por sub-bloco de 32: [col][K/32]
    float* y;             // y[col*ys + row]
    int ty, rows, U, ys;  // tipo ggml (8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 0 F32, 30 BF16), unidades por linha
    int xs;               // passo entre colunas de x, em elementos
    int ks, pad1, pad2;       // ks: fatias de K (cada bloco le K/ks; y recebe somas parciais: plano kslice em y + kslice*8*ys)
};

// anel: tiles em voo por warp
template <int TY> struct VP { enum { P = 1 }; };
template <> struct VP<8>  { enum { P = 2 }; };
template <> struct VP<0>  { enum { P = 3 }; };
template <> struct VP<30> { enum { P = 3 }; };
template <> struct VP<12> { enum { P = 2 }; };

template <> struct F<30> { enum { UEL = 8, NCH = 1, TL = 0, PAD = 0 }; };

__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }

// x em f32 direto do global (F32: 4 elementos por unidade; BF16: 8)
template <int TY> __device__ __forceinline__ float dot_direct(const u32* c, const float* xu);
template <> __device__ __forceinline__ float dot_direct<0>(const u32* c, const float* xu) {
    float4 x = *(const float4*)xu;
    return __uint_as_float(c[0]) * x.x + __uint_as_float(c[1]) * x.y + __uint_as_float(c[2]) * x.z + __uint_as_float(c[3]) * x.w;
}
template <> __device__ __forceinline__ float dot_direct<30>(const u32* c, const float* xu) {
    float4 a = *(const float4*)xu, b = *((const float4*)xu + 1);
    return bf_lo(c[0]) * a.x + bf_hi(c[0]) * a.y + bf_lo(c[1]) * a.z + bf_hi(c[1]) * a.w
         + bf_lo(c[2]) * b.x + bf_hi(c[2]) * b.y + bf_lo(c[3]) * b.z + bf_hi(c[3]) * b.w;
}


// Q6_K com NT colunas: a decodificacao do peso (6 bits -> s8) e feita uma vez e reaproveitada pelas colunas (unit_dot8<14> a refaz por coluna).
template <int NT>
__device__ __forceinline__ void q6_multi(const u32* c, u32 t0, const unsigned char* xb, int colb, int dsoff, int uu, float* acc) {
    constexpr int UEL = 256, DS = 17;
    const float d = hlo(t0);
    const u32* ql = c; const u32* qh = c + 32; const u32* sc = c + 48;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
            int a[NT][4];
#pragma unroll
            for (int tc = 0; tc < NT; tc++) { a[tc][0] = a[tc][1] = a[tc][2] = a[tc][3] = 0; }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int4 xv[NT];
#pragma unroll
                for (int tc = 0; tc < NT; tc++) xv[tc] = ldi4((const int*)(xb + (long long)tc * colb + uu * (UEL + 16)) + 32 * n + 8 * k + 4 * cc);
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    u32 A = ql[(4 * n + (k & 1 ? 2 : 0) + cc) * 4 + w], h = qh[(2 * n + cc) * 4 + w];
                    u32 q = (k < 2 ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu)) | (((h >> (2 * k)) & 0x03030303u) << 4);
                    const int qv = (int)__vsubss4(q, 0x20202020u);
#pragma unroll
                    for (int tc = 0; tc < NT; tc++) a[tc][k] = __dp4a(qv, ((const int*)&xv[tc])[w], a[tc][k]);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float sk = d * (float)sbyte(sc, 8 * n + cc + 2 * k);
#pragma unroll
                for (int tc = 0; tc < NT; tc++) {
                    const float* ds = (const float*)(xb + (long long)tc * colb + dsoff) + uu * DS;
                    acc[tc] += sk * ds[2 * (4 * n + k)] * (float)a[tc][k];
                }
            }
        }
}

template <int NT, int TY>
__device__ __forceinline__ void run_seg(const VSeg& s, int job0, int njobs, int kslice, int m, int rs, int stage) {
    typedef F<TY> Fm;
    constexpr int W = VW, P = VP<TY>::P;
    constexpr int TL = Fm::TL, NW = Fm::NCH * 4, UEL = Fm::UEL;
    constexpr int TILE = 32 * (Fm::NCH * 16 + TL);
    constexpr bool DIRECT = TY == 0 || TY == 30;
    constexpr int NSB = UEL / 32 > 0 ? UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    extern __shared__ __align__(16) unsigned char sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int Uf = s.U, ksp = s.ks > 0 ? s.ks : 1, U = Uf / ksp, K = U * UEL, rows = s.rows;
    const int colb = DIRECT ? K * 4 + 16 : ((U * (UEL + 16) + 4 * U * DS + 15) / 16) * 16;
    u8* ring = sm + (long long)warp * rs; u8* xa = sm + (long long)VW * rs;
    const int tpj = U >= 32 ? U / 32 : 1, rpj = U >= 32 ? 1 : 32 / U, tpr = tpj * ksp;
    const int wj = (njobs + W - 1) / W;
    const int j0 = job0 + warp * wj;
    const int S = max(0, min(wj, job0 + njobs - j0)) * tpj;
    auto tile_of = [&](int t) { return (long long)(j0 + t / tpj) * tpr + kslice * tpj + t % tpj; };

    const int dbg = s.pad1 & 15;   // diagnostico (VB_DBG): 1 = so cargas de peso e de x; 2 = so cargas de peso
    auto stagex = [&]() {
        if (dbg == 2) return;
        if (DIRECT) {   // x f32 para a smem (as leituras do global por tile eram a latencia dominante)
            const int nch = K / 4;
            for (int i = tid; i < NT * nch; i += W * 32) {
                const int col = i / nch, ch = i % nch;
                unsigned char* dst = xa + (long long)col * colb + ch * 16;
                if (col < m) cp16(dst, (const float*)s.x + (long long)col * s.xs + (long long)kslice * K + ch * 4);
                else *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        } else {
            const signed char* xq = (const signed char*)s.x;
            const int nch = K / 16;
            for (int i = tid; i < NT * nch; i += W * 32) {
                const int col = i / nch, ch = i % nch, u = ch / (UEL / 16), k = ch % (UEL / 16);
                unsigned char* dst = xa + (long long)col * colb + u * (UEL + 16) + 16 * k;
                if (col < m) cp16(dst, xq + (long long)col * s.xs + (long long)kslice * K + ch * 16);
                else *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
    };
    // stage 3: x e depois pesos (lancamento comum); 1: so os P primeiros tiles de peso (prefetch antes da barreira); 2: x, espera e conta
    if (stage == 3) { stagex(); cp_commit(); }
    auto issue = [&](int t) {
        if (t < S) {
            const u8* tb = s.w + tile_of(t) * TILE;
            u8* sl = ring + (t % P) * TILE;
#pragma unroll
            for (int k = 0; k < Fm::NCH; k++) cp16(sl + k * 512 + lane * 16, tb + k * 512 + lane * 16);
            if (TL == 2) { if (!(lane & 1)) cp4(sl + Fm::NCH * 512 + lane * 2, tb + Fm::NCH * 512 + lane * 2); }
            if (TL == 4) cp4(sl + Fm::NCH * 512 + lane * 4, tb + Fm::NCH * 512 + lane * 4);
            if (TL == 8) cp8(sl + Fm::NCH * 512 + lane * 8, tb + Fm::NCH * 512 + lane * 8);
        }
        cp_commit();
    };
    if (stage & 1) {
#pragma unroll
        for (int p = 0; p < P; p++) issue(p);
    }
    if (stage == 2) { stagex(); cp_commit(); }
    if (!(stage & 2)) return;
    if (dbg != 2) {   // escalas do x: (d, d*soma) -> ds da unidade; as colunas >= m ficam 0
        if (!DIRECT)
        for (int i = tid; i < NT * (K / 32); i += W * 32) {
            const int col = i / (K / 32), sb = i % (K / 32), u = sb / NSB, ib = sb % NSB;
            float2 v = col < m ? s.xds[(long long)col * (s.xs / 32) + kslice * (K / 32) + sb] : make_float2(0.f, 0.f);
            float* ds = (float*)(xa + (long long)col * colb + U * (UEL + 16)) + u * DS;
            ds[2 * ib] = v.x; ds[2 * ib + 1] = v.y;
        }
        if (stage == 3) cp_wait<P>(); else cp_wait<0>();   // o grupo do x completo
    }
    __syncthreads();
    if (S <= 0) return;

    float acc[NT];
#pragma unroll
    for (int tc = 0; tc < NT; tc++) acc[tc] = 0.f;
    const int span = U >= 32 ? 32 : U;
    for (int t = 0; t < S; t++) {
        cp_wait<P - 1>();
        __syncwarp();
        const u8* sl = ring + (t % P) * TILE;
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
        issue(t + P);
        const int it = t % tpj;
        const int uu = U >= 32 ? it * 32 + lane : lane % U;
if (TY == 14 && !dbg) { if constexpr (TY == 14) q6_multi<NT>(c, t0, xa, colb, U * (UEL + 16), uu, acc); }
        else
#pragma unroll
        for (int tc = 0; tc < NT; tc++) {
            if (dbg) acc[tc] += __uint_as_float(c[tc & 3]);
            else if (DIRECT) acc[tc] += dot_direct<TY>(c, (const float*)(xa + (long long)tc * colb) + (long long)uu * UEL);
            else {
                const unsigned char* xb = xa + (long long)tc * colb;
                acc[tc] += unit_dot8<TY>(c, t0, t1, (const int*)(xb + uu * (UEL + 16)), (const float*)(xb + U * (UEL + 16)) + uu * DS);
            }
        }
        if (it == tpj - 1) {
            const int row = (j0 + t / tpj) * rpj + (U >= 32 ? 0 : lane / U);
#pragma unroll
            for (int tc = 0; tc < NT; tc++) {
                for (int o = span / 2; o; o >>= 1) acc[tc] += __shfl_xor_sync(0xffffffffu, acc[tc], o);
                if (lane % span == 0 && row < rows && tc < m) s.y[(long long)kslice * 8 * s.ys + (long long)tc * s.ys + row] = acc[tc];
                acc[tc] = 0.f;
            }
        }
    }
}


// ---- IMMA (mma.sync m16n8k32 s8): o bloco k de 32 do formato K/Q8_0 casa com o k do mma. A = pesos (16 linhas x 32 k), B = x (32 k x 8 colunas).
// O peso e lido do repack SEM segunda copia: cada thread copia (cp.async 16 B) pedacos de unidades escolhidas (16 linhas x 2 unidades vizinhas = uma "fatia")
// para a smem, com o slot embaralhado (slot ^ ((vl>>3)&1)) para as leituras de 4 B dos fragmentos A nao baterem em banco.
__device__ __forceinline__ void mma_ss(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_us(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int TY>
__device__ __forceinline__ void run_mma(const VSeg& s, int job0, int njobs, int kslice, int m, int rs, int stage) {
    typedef F<TY> Fm;
    constexpr int W = VW, P = TY == 8 ? 2 : 1, NT = 8;
    constexpr int NCH = Fm::NCH, TL = Fm::TL, UEL = Fm::UEL;
    constexpr int TILE = 32 * (NCH * 16 + TL);
    constexpr int NSB = UEL / 32, DS = 2 * NSB + 1;
    extern __shared__ __align__(16) unsigned char sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int g = lane >> 2, tq = lane & 3;
    const int Uf = s.U, ksp = s.ks > 0 ? s.ks : 1, U = Uf / ksp, K = U * UEL, rows = s.rows;
    int colb = ((U * (UEL + 16) + 4 * U * DS + 15) / 16) * 16;
    if (!((colb >> 4) & 1)) colb += 16;   // colb = 16 mod 32: as 8 colunas caem em bancos distintos nas leituras de B
    u8* ring = sm + (long long)warp * rs; u8* xa = sm + (long long)VW * rs;
    const int wj = (njobs + W - 1) / W;
    const int j0 = job0 + warp * wj;
    const int nj = max(0, min(wj, job0 + njobs - j0));
    const int SPJ = U / 2, S = nj * SPJ;
    auto stagex = [&]() {
        const signed char* xq = (const signed char*)s.x;
        const int nch = K / 16;
        for (int i = tid; i < NT * nch; i += W * 32) {
            const int col = i / nch, ch = i % nch, u = ch / (UEL / 16), k = ch % (UEL / 16);
            unsigned char* dst = xa + (long long)col * colb + u * (UEL + 16) + 16 * k;
            if (col < m) cp16(dst, xq + (long long)col * s.xs + (long long)kslice * K + ch * 16);
            else *(uint4*)dst = make_uint4(0, 0, 0, 0);
        }
    };
    if (stage == 3) { stagex(); cp_commit(); }
    const int vl = lane, ukl_i = vl & 1, slot_i = vl ^ ((vl >> 3) & 1);
    auto issue = [&](int t) {
        if (t < S) {
            const int jj = j0 + t / SPJ, sp = t % SPJ;
            const int row = min(jj * 16 + (vl >> 1), rows - 1);
            const long long n = (long long)row * Uf + kslice * U + 2 * sp + ukl_i;
            const u8* tb = s.w + (n >> 5) * TILE;
            const int l = (int)(n & 31);
            u8* sl = ring + (t % P) * TILE;
#pragma unroll
            for (int k = 0; k < NCH; k++) cp16(sl + k * 512 + slot_i * 16, tb + k * 512 + l * 16);
            if (TL == 4) cp4(sl + NCH * 512 + slot_i * 4, tb + NCH * 512 + l * 4);
        }
        cp_commit();
    };
    if (stage & 1) {
#pragma unroll
        for (int p = 0; p < P; p++) issue(p);
    }
    if (stage == 2) { stagex(); cp_commit(); }
    if (!(stage & 2)) return;
    for (int i = tid; i < NT * (K / 32); i += W * 32) {
        const int col = i / (K / 32), sb = i % (K / 32), u = sb / NSB, ib = sb % NSB;
        float2 v = col < m ? s.xds[(long long)col * (s.xs / 32) + kslice * (K / 32) + sb] : make_float2(0.f, 0.f);
        float* ds = (float*)(xa + (long long)col * colb + U * (UEL + 16)) + u * DS;
        ds[2 * ib] = v.x; ds[2 * ib + 1] = v.y;
    }
    if (stage == 3) cp_wait<P>(); else cp_wait<0>();
    __syncthreads();
    if (S <= 0) return;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned char* xg = xa + (long long)g * colb;                      // coluna g (fragmento B)
    const float* d0 = (const float*)(xa + (long long)(2 * tq) * colb + U * (UEL + 16));      // escalas das colunas 2tq e 2tq+1 (fragmento C)
    const float* d1 = (const float*)(xa + (long long)(2 * tq + 1) * colb + U * (UEL + 16));
    for (int t = 0; t < S; t++) {
        cp_wait<P - 1>();
        __syncwarp();
        const u8* sl = ring + (t % P) * TILE;
        const int sp = t % SPJ;
        if (TY == 8) {
            u32 A[2][4][2], T[2][2];
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                    const int v = 2 * (g + 8 * rh) + ukl, slot = v ^ ((v >> 3) & 1);
#pragma unroll
                    for (int pl = 0; pl < 4; pl++) A[ukl][pl][rh] = *(const u32*)(sl + pl * 512 + slot * 16 + tq * 4);
                    T[ukl][rh] = *(const u32*)(sl + NCH * 512 + slot * 4);
                }
            __syncwarp();
            issue(t + P);
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const int ul = 2 * sp + ukl;
                    const unsigned char* xb = xg + ul * (UEL + 16) + b * 32 + 4 * tq;
                    int c[4] = {0, 0, 0, 0};
                    mma_ss(c, A[ukl][2 * b][0], A[ukl][2 * b][1], A[ukl][2 * b + 1][0], A[ukl][2 * b + 1][1], *(const u32*)xb, *(const u32*)(xb + 16));
                    const float w0 = b ? hhi(T[ukl][0]) : hlo(T[ukl][0]), w1 = b ? hhi(T[ukl][1]) : hlo(T[ukl][1]);
                    const float x0 = d0[ul * DS + 2 * b], x1 = d1[ul * DS + 2 * b];
                    acc[0] += w0 * x0 * (float)c[0]; acc[1] += w0 * x1 * (float)c[1];
                    acc[2] += w1 * x0 * (float)c[2]; acc[3] += w1 * x1 * (float)c[3];
                }
        } else {
            uint4 H[2][2]; u32 qh[2][2][2], ql[2][4][2][2];
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                    const int v = 2 * (g + 8 * rh) + ukl, slot = v ^ ((v >> 3) & 1);
                    const u8* p = sl + slot * 16 + tq * 4;
                    H[ukl][rh] = *(const uint4*)(sl + slot * 16);
                    qh[ukl][rh][0] = *(const u32*)(p + 512); qh[ukl][rh][1] = *(const u32*)(p + 1024);
#pragma unroll
                    for (int h = 0; h < 4; h++) { ql[ukl][h][0][rh] = *(const u32*)(p + (3 + 2 * h) * 512); ql[ukl][h][1][rh] = *(const u32*)(p + (4 + 2 * h) * 512); }
                }
            __syncwarp();
            issue(t + P);
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++) {
                const int ul = 2 * sp + ukl;
#pragma unroll
                for (int sb = 0; sb < 8; sb++) {
                    const int h = sb >> 1, hl = sb & 1;
                    float dsr[2], dmr[2]; u32 al[2], ah[2];
#pragma unroll
                    for (int rh = 0; rh < 2; rh++) {
                        const u32 hw[3] = {H[ukl][rh].y, H[ukl][rh].z, H[ukl][rh].w};
                        float sc, mn;
                        scale_min(sb, hw, sc, mn);
                        dsr[rh] = hlo(H[ukl][rh].x) * sc; dmr[rh] = hhi(H[ukl][rh].x) * mn;
                        al[rh] = ((ql[ukl][h][0][rh] >> (4 * hl)) & 0x0F0F0F0Fu) | (((qh[ukl][rh][0] >> sb) & 0x01010101u) << 4);
                        ah[rh] = ((ql[ukl][h][1][rh] >> (4 * hl)) & 0x0F0F0F0Fu) | (((qh[ukl][rh][1] >> sb) & 0x01010101u) << 4);
                    }
                    const unsigned char* xb = xg + ul * (UEL + 16) + sb * 32 + 4 * tq;
                    int c[4] = {0, 0, 0, 0};
                    mma_us(c, al[0], al[1], ah[0], ah[1], *(const u32*)xb, *(const u32*)(xb + 16));
                    const float x0 = d0[ul * DS + 2 * sb], s0 = d0[ul * DS + 2 * sb + 1], x1 = d1[ul * DS + 2 * sb], s1 = d1[ul * DS + 2 * sb + 1];
                    acc[0] += dsr[0] * x0 * (float)c[0] - dmr[0] * s0; acc[1] += dsr[0] * x1 * (float)c[1] - dmr[0] * s1;
                    acc[2] += dsr[1] * x0 * (float)c[2] - dmr[1] * s0; acc[3] += dsr[1] * x1 * (float)c[3] - dmr[1] * s1;
                }
            }
        }
        if (sp == SPJ - 1) {
            const int jj = j0 + t / SPJ;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = jj * 16 + g + 8 * (i >> 1), col = 2 * tq + (i & 1);
                if (row < rows && col < m) s.y[(long long)kslice * 8 * s.ys + (long long)col * s.ys + row] = acc[i];
                acc[i] = 0.f;
            }
        }
    }
}

// stage: 3 = tudo (x, depois pesos); 1 = so os primeiros tiles de peso (prefetch para a smem antes da barreira); 2 = x, espera e conta
template <int NT>
__device__ __forceinline__ void vd_do(const VSeg& s, int4 b, int m, int rs, int stage) {
    switch (s.ty) {
        case 8:  if (s.pad1 & 16) run_mma<8>(s, b.y, b.z, b.w, m, rs, stage); else run_seg<NT, 8>(s, b.y, b.z, b.w, m, rs, stage); break;
        case 12: run_seg<NT, 12>(s, b.y, b.z, b.w, m, rs, stage); break;
        case 13: if (s.pad1 & 16) run_mma<13>(s, b.y, b.z, b.w, m, rs, stage); else run_seg<NT, 13>(s, b.y, b.z, b.w, m, rs, stage); break;
        case 14: run_seg<NT, 14>(s, b.y, b.z, b.w, m, rs, stage); break;
        case 0:  run_seg<NT, 0>(s, b.y, b.z, b.w, m, rs, stage); break;
        case 30: run_seg<NT, 30>(s, b.y, b.z, b.w, m, rs, stage); break;
    }
}
#define VDK(N) extern "C" __global__ void __launch_bounds__(VW * 32, 1) vd_run_n##N(const VSeg* segs, const int4* bt, int m, int rs) { \
    const int4 b = bt[blockIdx.x]; vd_do<N>(segs[b.x], b, m, rs, 3); }

// barreira de grade (todos os blocos residentes: 1 por SM). O contador so cresce; cada lancamento soma um multiplo de nb.
__device__ __forceinline__ void vd_gbar(unsigned* ctr, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned old = atomicAdd(ctr, 1u), target = (old / nb + 1) * nb;
        while (*(volatile unsigned*)ctr < target) { }
        __threadfence();
    }
    __syncthreads();
}
// camada inteira num lancamento so: os grupos em sequencia, barreira de grade entre eles; os primeiros tiles de peso do grupo
// seguinte ja sao pedidos (cp.async) antes da barreira. gd[g] = (primeiro segmento, primeira entrada da tabela de blocos) do grupo g.
#define VLK(N) extern "C" __global__ void __launch_bounds__(VW * 32, 1) vd_layer_n##N(const VSeg* segs, const int4* bt, const int2* gd, int ng, int m, int rs, unsigned* bar) { \
    int4 b = bt[gd[0].y + blockIdx.x]; vd_do<N>(segs[gd[0].x + b.x], b, m, rs, 1); \
    for (int g = 0; g < ng; g++) { \
        b = bt[gd[g].y + blockIdx.x]; vd_do<N>(segs[gd[g].x + b.x], b, m, rs, 2); \
        if (g + 1 < ng) { const int4 nb = bt[gd[g + 1].y + blockIdx.x]; vd_do<N>(segs[gd[g + 1].x + nb.x], nb, m, rs, 1); } \
        vd_gbar(bar, gridDim.x); } }
VLK(1) VLK(2) VLK(4) VLK(8)
VDK(1) VDK(2) VDK(4) VDK(8)

// ---- quantizacao de x: um warp por sub-bloco de 32 (d = amax/127, q = round(v/d); xds = (d, d*soma(q))) ----
// x f32 [m][K] (passo xs), saida xq int8 [m][K] (passo qs) e xds [m][K/32]
extern "C" __global__ void vd_quant(const float* x, long long xs, signed char* xq, long long qs, float2* xds, int K, int m) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int nsb = K / 32;
    if (w >= m * nsb) return;
    const int col = w / nsb, sb = w % nsb;
    const float v = x[(long long)col * xs + sb * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.f;
    const int q = (int)roundf(v * (d ? 1.f / d : 0.f));
    int qsum = q;
#pragma unroll
    for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    xq[(long long)col * qs + sb * 32 + lane] = (signed char)q;
    if (lane == 0) xds[(long long)col * nsb + sb] = make_float2(d, d * (float)qsum);
}

// calibracao do custo fixo de um lancamento (grade cheia que nao faz nada util)
extern "C" __global__ void vd_nop(float* y) { if (threadIdx.x == 0 && blockIdx.x == 100000) y[0] = 1.f; }

// ---- V2opt (docs/fase-v/v2opt.md): colas do HC entre os GEMVs, m colunas. R = [m][4][2048] (fluxo-major), ys = passo das colunas de y. ----
__device__ __forceinline__ float vsig(float v) { return 1.f / (1.f + __expf(-v)); }
// HC_COMBINE da subcamada anterior + norma RMS por fluxo: rout = rin + (soma dos ny planos de y + sig(sg) * y2) * 2 sig(inj);
// xn = rout * rsqrt(media(rout^2) + 1e-6) * g. y = nullptr: so a norma. Um bloco por (coluna, fluxo): grade 4 m, 256 threads.
extern "C" __global__ void vg_norm(const float* rin, float* rout, const float* y, int ny, int ys, const float* y2, const float* sg,
                                   const float* inj, const float* g, float* xn) {
    __shared__ float red[8];
    const int c = blockIdx.x >> 2, st = blockIdx.x & 3, tid = threadIdx.x;
    const float w = y ? 2.f * vsig(inj[c * 4 + st]) : 0.f, s2 = y2 ? vsig(sg[c]) : 0.f;
    float r[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int e = i * 256 + tid;
        r[i] = rin[(c * 4 + st) * 2048 + e];
        if (y) {
            float v = 0.f;
            for (int p = 0; p < ny; p++) v += y[(long long)p * 8 * ys + (long long)c * ys + e];
            if (y2) v += s2 * y2[c * 2048 + e];
            r[i] += v * w;
        }
        ss += r[i] * r[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (!(tid & 31)) red[tid >> 5] = ss;
    __syncthreads();
    ss = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
    const float sc = rsqrtf(ss * (1.f / 2048.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int e = i * 256 + tid, o = (c * 4 + st) * 2048 + e;
        if (rout != rin || y) rout[o] = r[i];
        xn[o] = r[i] * sc * g[st * 2048 + e];
    }
}
// li = 1/4 da soma dos np planos do down_inject [m][ys]: lo = silu(li[0..256)), inj = li[256..260). grade m, 288 threads.
extern "C" __global__ void vg_silu(const float* li, int np, int ys, float* lo, float* inj) {
    const int c = blockIdx.x, i = threadIdx.x;
    if (i >= 260) return;
    float v = 0.f;
    for (int p = 0; p < np; p++) v += li[(long long)p * 8 * ys + (long long)c * ys + i];
    v *= 0.25f;
    if (i < 256) lo[c * 256 + i] = v * vsig(v); else if (inj) inj[c * 4 + i - 256] = v;
}
// a[c][e] = 1/4 soma_s xn[c][s][e] * sig(gate[c][s][e]). grade 8 m, 256 threads.
extern "C" __global__ void vg_mix(const float* xn, const float* gate, float* a) {
    const int c = blockIdx.x >> 3, e = (blockIdx.x & 7) * 256 + threadIdx.x;
    float v = 0.f;
#pragma unroll
    for (int st = 0; st < 4; st++) v += xn[(c * 4 + st) * 2048 + e] * vsig(gate[(c * 4 + st) * 2048 + e]);
    a[c * 2048 + e] = 0.25f * v;
}

// ---- HC_MIX inteiro num lancamento (V2opt): [combine anterior + norma + quantizacao] | down_inject Q8_0 (IMMA) | silu + up Q6_K +
// mistura + quantizacao de a. Duas barreiras de grade (todos os blocos co-residentes). Nada passa por lancamento proprio: o x do down
// e lido direto do global (acabou de ser escrito, esta na L2), o lo quantizado fica so na smem, e `a` sai em f32 e em int8 + escalas
// (o layout de vd_quant), pronto para o GEMV seguinte. As somas do down entram em `li` por atomicAdd, entao qualquer warp pega
// qualquer fatia (16 linhas x 2 unidades): 1088 fatias para toda a grade.
struct VHc {
    const float* rin; float* rout; const float* y; const float* y2; const float* sg; const float* injp; const float* g;
    float* xn; signed char* xq; float2* xds; float* li; const u8* dw; const u8* uw;
    float* a; signed char* aq; float2* ads; float* inj; int ny, ys;
    unsigned long long up_perm;   // != 0: as linhas do up na ordem do FHc (linha e * 4 + s guarda a original s * 2048 + e), o layout do decode
};
// barreira de grade com contador proprio por fase (bar[fase] conta os blocos que chegaram); espera com limite (~0,3 s): um bug
// de dependencia da resultado errado, nao TDR.
__device__ __forceinline__ void vh_bar(unsigned* ctr, unsigned nb) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(ctr, 1u);
        for (int i = 0; i < (1 << 22) && *(volatile unsigned*)ctr < nb; i++) { }
    }
    __syncthreads();
}
// quantiza os 32 valores do warp (um por lane): devolve q, e (d, d * soma q)
__device__ __forceinline__ int vq32(float v, float2& ds) {
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.f;
    const int q = (int)roundf(v * (d ? 1.f / d : 0.f));
    int qs = q;
#pragma unroll
    for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    ds = make_float2(d, d * (float)qs);
    return q;
}
// o mesmo para N grupos de 32 de uma vez, passo a passo: as N cadeias (shuffles, divisao, roundf) sao independentes e o warp as
// emite intercaladas; em serie cada uma espera a anterior (a latencia das instrucoes dependentes e o custo, nao a contagem)
template <int N>
__device__ __forceinline__ void vqn(const float* v, int* q, float2* ds) {
    float am[N], d[N]; int qs[N];
#pragma unroll
    for (int i = 0; i < N; i++) am[i] = fabsf(v[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        float t[N];
#pragma unroll
        for (int i = 0; i < N; i++) t[i] = __shfl_xor_sync(0xffffffffu, am[i], o);
#pragma unroll
        for (int i = 0; i < N; i++) am[i] = fmaxf(am[i], t[i]);
    }
#pragma unroll
    for (int i = 0; i < N; i++) d[i] = am[i] / 127.f;
#pragma unroll
    for (int i = 0; i < N; i++) { q[i] = (int)roundf(v[i] * (d[i] ? 1.f / d[i] : 0.f)); qs[i] = q[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        int t[N];
#pragma unroll
        for (int i = 0; i < N; i++) t[i] = __shfl_xor_sync(0xffffffffu, qs[i], o);
#pragma unroll
        for (int i = 0; i < N; i++) qs[i] += t[i];
    }
#pragma unroll
    for (int i = 0; i < N; i++) ds[i] = make_float2(d[i], d[i] * (float)qs[i]);
}
template <int NT>
__device__ __forceinline__ void hc_run(const VHc& h, int m, unsigned* bar) {
    constexpr int T8 = 2176, T6 = 6720, COLB = 352, XA = 4 * T6, PA = XA + 8 * COLB, RG = XA, RED = XA + 8 * T8, NS = 17 * 64;
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x, nb = gridDim.x;
    const int g = lane >> 2, tq = lane & 3;
    const int gw = b * 8 + warp, s0 = (int)((long long)gw * NS / (nb * 8)), s1 = (int)((long long)(gw + 1) * NS / (nb * 8));
    u8* ring = sm + RG + warp * T8;
    const int slot_i = lane ^ ((lane >> 3) & 1);
    auto issue = [&](int t) {   // fatia t do down: 16 linhas x 2 unidades, uma (linha, unidade) por lane
        if (t < s1) {
            const int n = min((t >> 6) * 16 + (lane >> 1), 259) * 128 + 2 * (t & 63) + (lane & 1);
            const u8* tb = h.dw + (long long)(n >> 5) * T8; const int l = n & 31;
#pragma unroll
            for (int k = 0; k < 4; k++) cp16(ring + k * 512 + slot_i * 16, tb + k * 512 + l * 16);
            cp4(ring + 2048 + slot_i * 4, tb + 2048 + l * 4);
        }
        cp_commit();
    };
    // os 4 tiles do up do bloco b (as linhas e = 32 b .. 32 b + 31 dos 4 fluxos) e a primeira fatia do down entram ja, por baixo da
    // fase 0. Ordem plana: warp = fluxo, lane = e. Ordem do FHc: o tile 4 b + warp tem e = 32 b + 8 warp + lane / 4, fluxo = lane & 3.
    const int ust = h.up_perm ? lane & 3 : warp, uel = h.up_perm ? 8 * warp + (lane >> 2) : lane;
    if (b < 64 && warp < 4) {
        const u8* tb = h.uw + (long long)(h.up_perm ? 4 * b + warp : warp * 64 + b) * T6; u8* sl = sm + warp * T6;
#pragma unroll
        for (int k = 0; k < 13; k++) cp16(sl + k * 512 + lane * 16, tb + k * 512 + lane * 16);
        if (!(lane & 1)) cp4(sl + 13 * 512 + lane * 2, tb + 13 * 512 + lane * 2);
    }
    issue(s0);
    // ---- fase 0: combine + norma + quantizacao, um bloco por (coluna, fluxo); o warp w cuida dos sub-blocos de 32 (8 i + w)
    if (b < 4 * m) {
        const int c = b >> 2, st = b & 3, base = (c * 4 + st) * 2048;
        const float w = h.y ? 2.f * vsig(h.injp[c * 4 + st]) : 0.f, s2 = h.y2 ? vsig(h.sg[c]) : 0.f;
        // as cargas de cada passo saem juntas (8 sub-blocos independentes); a soma dos planos so encadeia entre planos
        float r[8], gg[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) { const int e = (i * 8 + warp) * 32 + lane; r[i] = h.rin[base + e]; gg[i] = h.g[st * 2048 + e]; }
        if (h.y) {
            float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int p = 0; p < h.ny; p++) {
                const float* yp = h.y + (long long)p * 8 * h.ys + (long long)c * h.ys + warp * 32 + lane;
                float t[8];
#pragma unroll
                for (int i = 0; i < 8; i++) t[i] = yp[i * 256];
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] += t[i];
            }
            if (h.y2) {
                float t[8];
#pragma unroll
                for (int i = 0; i < 8; i++) t[i] = h.y2[c * 2048 + (i * 8 + warp) * 32 + lane];
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] += s2 * t[i];
            }
#pragma unroll
            for (int i = 0; i < 8; i++) r[i] += v[i] * w;
        }
#pragma unroll
        for (int i = 0; i < 8; i++) ss += r[i] * r[i];
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        float* red = (float*)(sm + RED);   // o anel do down mora sobre xa/pa (so usados na fase 2)
        if (!lane) red[warp] = ss;
        __syncthreads();
        ss = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
        const float sc = rsqrtf(ss * (1.f / 2048.f) + 1e-6f);
        float xv[8]; int q[8]; float2 ds[8];
#pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = r[i] * sc * gg[i];
        vqn<8>(xv, q, ds);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int e = (i * 8 + warp) * 32 + lane;
            if (h.rout != h.rin || h.y) h.rout[base + e] = r[i];
            h.xn[base + e] = xv[i]; h.xq[base + e] = (signed char)q[i];
            if (!lane) h.xds[c * 256 + st * 64 + i * 8 + warp] = ds[i];
        }
    }
    if (b == 0) for (int i = tid; i < m * 260; i += 256) h.li[i] = 0.f;
    vh_bar(bar, nb);
    // ---- fase 1: down_inject, mma s8 x s8 por fatia
    {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int t = s0; t < s1; t++) {
            const int jj = t >> 6, sp = t & 63;
            u32 xb[2][2][2]; float xd[2][2][2];
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int bb = 0; bb < 2; bb++) {
                    const int sb = (2 * sp + ukl) * 2 + bb;
                    const signed char* xp = h.xq + g * 8192 + sb * 32 + 4 * tq;
                    xb[ukl][bb][0] = g < m ? *(const u32*)xp : 0u; xb[ukl][bb][1] = g < m ? *(const u32*)(xp + 16) : 0u;
                    xd[ukl][bb][0] = 2 * tq < m ? h.xds[2 * tq * 256 + sb].x : 0.f; xd[ukl][bb][1] = 2 * tq + 1 < m ? h.xds[(2 * tq + 1) * 256 + sb].x : 0.f;
                }
            cp_wait<0>();
            __syncwarp();
            u32 A[2][4][2], T[2][2];
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                    const int v = 2 * (g + 8 * rh) + ukl, slot = v ^ ((v >> 3) & 1);
#pragma unroll
                    for (int pl = 0; pl < 4; pl++) A[ukl][pl][rh] = *(const u32*)(ring + pl * 512 + slot * 16 + tq * 4);
                    T[ukl][rh] = *(const u32*)(ring + 2048 + slot * 4);
                }
            __syncwarp();
            issue(t + 1);
#pragma unroll
            for (int ukl = 0; ukl < 2; ukl++)
#pragma unroll
                for (int bb = 0; bb < 2; bb++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_ss(c, A[ukl][2 * bb][0], A[ukl][2 * bb][1], A[ukl][2 * bb + 1][0], A[ukl][2 * bb + 1][1], xb[ukl][bb][0], xb[ukl][bb][1]);
                    const float w0 = bb ? hhi(T[ukl][0]) : hlo(T[ukl][0]), w1 = bb ? hhi(T[ukl][1]) : hlo(T[ukl][1]);
                    acc[0] += w0 * xd[ukl][bb][0] * (float)c[0]; acc[1] += w0 * xd[ukl][bb][1] * (float)c[1];
                    acc[2] += w1 * xd[ukl][bb][0] * (float)c[2]; acc[3] += w1 * xd[ukl][bb][1] * (float)c[3];
                }
            if (sp == 63 || t == s1 - 1) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int row = jj * 16 + g + 8 * (i >> 1), col = 2 * tq + (i & 1);
                    if (row < 260 && col < m) atomicAdd(&h.li[col * 260 + row], acc[i]);
                    acc[i] = 0.f;
                }
            }
        }
    }
    // xn da mistura (escrito na fase 0) ja vem a caminho enquanto a barreira espera
    float xm[NT];
    const bool up = b < 64 && warp < 4;
#pragma unroll
    for (int tc = 0; tc < NT; tc++) xm[tc] = up && tc < m ? h.xn[(tc * 4 + ust) * 2048 + b * 32 + uel] : 0.f;
    vh_bar(bar + 1, nb);
    // ---- fase 2: lo = silu(li / 4) quantizado na smem (warp = coluna), up Q6_K (o peso decodificado uma vez para as colunas), mistura
    if (b < 64) {
        unsigned char* xa = sm + XA; float* pa = (float*)(sm + PA);
        if (warp < NT) {
            float v[8];
#pragma unroll
            for (int sb = 0; sb < 8; sb++) v[sb] = warp < m ? h.li[warp * 260 + sb * 32 + lane] : 0.f;
            int q[8]; float2 ds[8];
#pragma unroll
            for (int sb = 0; sb < 8; sb++) v[sb] *= 0.25f;
#pragma unroll
            for (int sb = 0; sb < 8; sb++) v[sb] *= vsig(v[sb]);
            vqn<8>(v, q, ds);
#pragma unroll
            for (int sb = 0; sb < 8; sb++) {
                xa[warp * COLB + sb * 32 + lane] = (unsigned char)(signed char)q[sb];
                if (!lane) ((float*)(xa + warp * COLB + 272))[2 * sb] = ds[sb].x;
            }
        }
        if (b == 0 && tid < 4 * m && h.inj) h.inj[tid] = 0.25f * h.li[(tid >> 2) * 260 + 256 + (tid & 3)];
        __syncthreads();
        if (warp < 4) {
            cp_wait<0>();
            __syncwarp();
            const u8* sl = sm + warp * T6;
            u32 c[52];
#pragma unroll
            for (int k = 0; k < 13; k++) {
                uint4 v = *((const uint4*)sl + k * 32 + lane);
                c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
            }
            const u32 t0 = ((const unsigned short*)(sl + 13 * 512))[lane];
            float acc[NT];
#pragma unroll
            for (int tc = 0; tc < NT; tc++) acc[tc] = 0.f;
            q6_multi<NT>(c, t0, xa, COLB, 272, 0, acc);
#pragma unroll
            for (int tc = 0; tc < NT; tc++) pa[(ust * 8 + tc) * 32 + uel] = xm[tc] * vsig(acc[tc]);
        }
        __syncthreads();
        if (warp < m) {
            float v = 0.f;
#pragma unroll
            for (int st = 0; st < 4; st++) v += pa[(st * 8 + warp) * 32 + lane];
            v *= 0.25f;
            float2 ds;
            const int q = vq32(v, ds);
            const int o = warp * 2048 + b * 32 + lane;
            h.a[o] = v; h.aq[o] = (signed char)q;
            if (!lane) h.ads[warp * 64 + b] = ds;
        }
    }
    if (tid == 0 && atomicAdd(bar + 2, 1u) == (unsigned)nb - 1) { bar[0] = 0u; bar[1] = 0u; bar[2] = 0u; }   // o ultimo bloco rearma
}
#define VHK(N) extern "C" __global__ void __launch_bounds__(256, 2) vd_hc_n##N(VHc h, int m, unsigned* bar) { hc_run<N>(h, m, bar); }
VHK(2) VHK(4) VHK(8)
