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
    int ks, pad1;         // ks: fatias de K (cada bloco le K/ks; y recebe somas parciais: plano kslice em y + kslice*8*ys)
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
    float4 x = __ldg((const float4*)xu);
    return __uint_as_float(c[0]) * x.x + __uint_as_float(c[1]) * x.y + __uint_as_float(c[2]) * x.z + __uint_as_float(c[3]) * x.w;
}
template <> __device__ __forceinline__ float dot_direct<30>(const u32* c, const float* xu) {
    float4 a = __ldg((const float4*)xu), b = __ldg((const float4*)xu + 1);
    return bf_lo(c[0]) * a.x + bf_hi(c[0]) * a.y + bf_lo(c[1]) * a.z + bf_hi(c[1]) * a.w
         + bf_lo(c[2]) * b.x + bf_hi(c[2]) * b.y + bf_lo(c[3]) * b.z + bf_hi(c[3]) * b.w;
}

template <int NT, int TY>
__device__ __forceinline__ void run_seg(const VSeg& s, int job0, int njobs, int kslice, int m) {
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
    const int colb = DIRECT ? 0 : ((U * (UEL + 16) + 4 * U * DS + 15) / 16) * 16;
    u8* ring = sm + (long long)NT * colb + (long long)warp * P * TILE;
    const int tpj = U >= 32 ? U / 32 : 1, rpj = U >= 32 ? 1 : 32 / U, tpr = tpj * ksp;
    const int wj = (njobs + W - 1) / W;
    const int j0 = job0 + warp * wj;
    const int S = max(0, min(wj, job0 + njobs - j0)) * tpj;
    auto tile_of = [&](int t) { return (long long)(j0 + t / tpj) * tpr + kslice * tpj + t % tpj; };

    const int dbg = s.pad1;   // diagnostico (VB_DBG): 1 = so cargas de peso e de x; 2 = so cargas de peso
    if (!DIRECT && dbg != 2) {   // x primeiro (o mais antigo dos grupos), depois os tiles de peso
        const signed char* xq = (const signed char*)s.x;
        const int nch = K / 16;
        for (int i = tid; i < NT * nch; i += W * 32) {
            const int col = i / nch, ch = i % nch, u = ch / (UEL / 16), k = ch % (UEL / 16);
            unsigned char* dst = sm + (long long)col * colb + u * (UEL + 16) + 16 * k;
            if (col < m) cp16(dst, xq + (long long)col * s.xs + (long long)kslice * K + ch * 16);
            else *(uint4*)dst = make_uint4(0, 0, 0, 0);
        }
    }
    cp_commit();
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
#pragma unroll
    for (int p = 0; p < P; p++) issue(p);
    if (!DIRECT && dbg != 2) {   // escalas do x: (d, d*soma) -> ds da unidade; as colunas >= m ficam 0
        for (int i = tid; i < NT * (K / 32); i += W * 32) {
            const int col = i / (K / 32), sb = i % (K / 32), u = sb / NSB, ib = sb % NSB;
            float2 v = col < m ? s.xds[(long long)col * (s.xs / 32) + kslice * (K / 32) + sb] : make_float2(0.f, 0.f);
            float* ds = (float*)(sm + (long long)col * colb + U * (UEL + 16)) + u * DS;
            ds[2 * ib] = v.x; ds[2 * ib + 1] = v.y;
        }
        cp_wait<P>();   // o grupo do x (o mais antigo) completo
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
#pragma unroll
        for (int tc = 0; tc < NT; tc++) {
            if (dbg) acc[tc] += __uint_as_float(c[tc & 3]);
            else if (DIRECT) acc[tc] += dot_direct<TY>(c, (const float*)s.x + (long long)tc * s.xs + (long long)uu * UEL);
            else {
                const unsigned char* xb = sm + (long long)tc * colb;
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

template <int NT>
__device__ __forceinline__ void vd_body(const VSeg* segs, const int4* bt, int m) {
    const int4 b = bt[blockIdx.x];
    const VSeg s = segs[b.x];
    switch (s.ty) {
        case 8:  run_seg<NT, 8>(s, b.y, b.z, b.w, m); break;
        case 12: run_seg<NT, 12>(s, b.y, b.z, b.w, m); break;
        case 13: run_seg<NT, 13>(s, b.y, b.z, b.w, m); break;
        case 14: run_seg<NT, 14>(s, b.y, b.z, b.w, m); break;
        case 0:  run_seg<NT, 0>(s, b.y, b.z, b.w, m); break;
        case 30: run_seg<NT, 30>(s, b.y, b.z, b.w, m); break;
    }
}
#define VDK(N) extern "C" __global__ void __launch_bounds__(VW * 32, 1) vd_run_n##N(const VSeg* segs, const int4* bt, int m) { vd_body<N>(segs, bt, m); }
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
