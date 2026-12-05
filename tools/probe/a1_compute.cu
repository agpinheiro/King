// A1: taxa de calculo C (dequant + dot) sobre pesos JA em smem, sem DRAM no laco cronometrado.
// Usa o unit_dot / unit_dot8 reais de gemv_fast.cuh, com o mesmo layout (tile lane-major, x com folga por unidade).
// Cada warp cicla pelos slots de tile do bloco; a barreira de compilador impede de levantar as leituras da smem para fora do laco.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "gemv_fast.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

template <int TY, bool I8> struct Geo {
    typedef F<TY> Fm;
    enum { TILE = 32 * (Fm::NCH * 16 + Fm::TL), NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1, DS = 2 * NSB + 1, XPAD = I8 ? 16 : Fm::PAD * 4 };
};
template <int TY> __host__ __device__ constexpr int units() { return TY == 8 ? 32 : 16; }
// palavras de x (mesma conta de gemv_fast.cu / smem_nt)
template <int TY, bool I8> __host__ __device__ constexpr int xwords() {
    typedef Geo<TY, I8> G; constexpr int U = units<TY>(), UEL = F<TY>::UEL, PAD = F<TY>::PAD;
    return I8 ? ((U * (UEL + G::XPAD) + 3) / 4 + U * G::DS + 3) / 4 * 4 : (U * (UEL + PAD) + U * UEL / 32 + 3) / 4 * 4;
}

template <int TY, bool I8>
__global__ void __launch_bounds__(512, 1) a1(int nit, int tw, float* out) {
    typedef Geo<TY, I8> G; typedef F<TY> Fm;
    constexpr int U = units<TY>(), NW = Fm::NCH * 4, TL = Fm::TL, UEL = Fm::UEL;
    extern __shared__ __align__(16) float xs[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int XW = xwords<TY, I8>();
    // dados sinteticos: tiles e x preenchidos com bytes pseudo-aleatorios (finitos no x)
    u32* raw = (u32*)xs;
    u32 sd = 0x9e3779b9u * (blockIdx.x + 1) + threadIdx.x;
    const int total_w = XW + tw * G::TILE / 4;
    for (int i = threadIdx.x; i < total_w; i += blockDim.x) {
        sd = sd * 1664525u + 1013904223u;
        u32 v = sd;
        if (i < XW && !I8) v = __float_as_uint(((int)(v >> 9) - 4194304) * (1.f / 4194304.f));  // f32 em [-1,1)
        raw[i] = v;
    }
    if (I8) {  // d e d*soma de x: floats pequenos
        float* xsum = xs + (U * (UEL + G::XPAD) + 3) / 4;
        for (int i = threadIdx.x; i < U * G::DS; i += blockDim.x) xsum[i] = 0.01f * (1 + (i & 7));
    } else if (TY == 12 || TY == 13) {
        float* xsum = xs + U * (UEL + Fm::PAD);
        for (int i = threadIdx.x; i < U * UEL / 32; i += blockDim.x) xsum[i] = 0.1f * (i & 7);
    }
    __syncthreads();
    const u8* tiles = (const u8*)(xs + XW);
    const int span = U >= 32 ? 32 : U;
    float acc = 0.f, tot = 0.f;
    for (int s = 0; s < nit; s++) {
        asm volatile("" ::: "memory");  // as leituras de smem nao podem sair do laco
        const u8* sl = tiles + ((s + warp) % tw) * G::TILE;
        u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
        for (int k = 0; k < Fm::NCH; k++) { uint4 v = *((const uint4*)sl + k * 32 + lane); c[4*k] = v.x; c[4*k+1] = v.y; c[4*k+2] = v.z; c[4*k+3] = v.w; }
        const u8* tp = sl + Fm::NCH * 512;
        if (TL == 2) t0 = ((const unsigned short*)tp)[lane];
        if (TL == 4) t0 = ((const u32*)tp)[lane];
        if (TL == 8) { uint2 v = ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
        const int uu = U >= 32 ? lane : lane % U;
        if (I8) {
            const float* xsum = xs + (U * (UEL + G::XPAD) + 3) / 4;
            acc += unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xs + uu * (UEL + G::XPAD)), xsum + uu * G::DS);
        } else {
            const float* xsum = xs + U * (UEL + Fm::PAD);
            acc += unit_dot<TY>(c, t0, t1, xs + uu * (UEL + Fm::PAD), xsum + uu * (UEL / 32));
        }
        // fim de linha (1 tile = 1 linha se U>=32, 32/U linhas se U<32): reducao entre lanes como no kernel real
        for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        tot += acc; acc = 0.f;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = tot;
}

struct R { double gbs; float ms; int tw; };
template <int TY, bool I8> R run(int blocks, int threads, double target_ms, float* d_out) {
    typedef Geo<TY, I8> G;
    const size_t xb = (size_t)xwords<TY, I8>() * 4;
    int tw = (int)((96 * 1024 - xb) / G::TILE); if (tw > 16) tw = 16;
    const size_t smem = xb + (size_t)tw * G::TILE;
    CK(cudaFuncSetAttribute(a1<TY, I8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto go = [&](int nit) { float ms; cudaEventRecord(e0); a1<TY, I8><<<blocks, threads, smem>>>(nit, tw, d_out); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError()); cudaEventElapsedTime(&ms, e0, e1); return ms; };
    go(200);
    float ms = go(2000);
    int nit = (int)(2000.0 * target_ms / ms); if (nit < 2000) nit = 2000;
    float best = 1e30f;
    for (int r = 0; r < 3; r++) best = fminf(best, go(nit));
    double bytes = (double)blocks * (threads / 32) * nit * G::TILE;
    return { bytes / (best * 1e-3) / 1e9, best, tw };
}

int main(int argc, char** argv) {
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    float* d_out; CK(cudaMalloc(&d_out, (size_t)sms * 1024 * 4));
    const double target = argc > 1 ? atof(argv[1]) : 60.0;
    printf("# A1: C = bytes de peso (blocos quantizados + cauda) por segundo, dados em smem, %d SMs, 1 bloco/SM; razao com 884 GB/s\n", sms);
    printf("%-8s %-5s %8s %6s %10s %8s %8s\n", "tipo", "x", "thr", "slots", "C GB/s", "C/884", "ms");
    for (int threads : {512, 256}) {
#define ROW(NAME, TY, I8) { R r = run<TY, I8>(sms, threads, target, d_out); printf("%-8s %-5s %8d %6d %10.0f %8.2f %8.1f\n", NAME, I8 ? "int8" : "f32", threads, r.tw, r.gbs, r.gbs / 884.0, r.ms); fflush(stdout); }
        ROW("IQ4_XS", 23, false) ROW("IQ4_XS", 23, true)
        ROW("Q4_K", 12, false) ROW("Q4_K", 12, true)
        ROW("Q5_K", 13, false) ROW("Q5_K", 13, true)
        ROW("Q6_K", 14, false) ROW("Q6_K", 14, true)
        ROW("Q8_0", 8, false) ROW("Q8_0", 8, true)
    }
    float h[4]; cudaMemcpy(h, d_out, 16, cudaMemcpyDeviceToHost); printf("# sink %g %g\n", h[0], h[1]);
    return 0;
}
