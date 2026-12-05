// S6 (calibracao): o que o desenho "intermediario local" precisa saber antes de existir.
//  A) vazao de leitura com so N SMs ativos (16 warps cada): o teto por SM decide se o equilibrio de bytes por SM e obrigatorio.
//  B) custo de uma troca entre SMs com a DRAM parada: so barreira; all-reduce de 2048 valores por red.global.add (u32 e f32);
//     all-reduce por escaninho (cada SM grava a sua parcial, o dono soma 82 fatias); difusao de 2048 f32 para todos os SMs.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned char u8;
#define NSM 82
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void red_u32(u32* p, u32 v) { asm volatile("red.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_f32(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }

// A) cada SM ativo le a sua fatia de `bytes` (1/nact), chunks de 512 B por instrucao, 8 em voo por warp
__global__ void __launch_bounds__(512, 1) stream(const u8* w, u64 bytes, int nact, u32* sink) {
    extern __shared__ u8 pad[];
    const int sm = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (sm >= nact) return;
    const u64 per = bytes / nact / 16 / 4096 * 4096;
    const uint4* p = (const uint4*)(w + ((u64)sm * 16 + wid) * per);
    u32 s = 0;
    for (u64 c = 0; c < per / 512; c += 8) {
        uint4 v[8];
#pragma unroll
        for (int b = 0; b < 8; b++) v[b] = __ldcs(p + (c + b) * 32 + lane);
#pragma unroll
        for (int b = 0; b < 8; b++) s ^= v[b].x ^ v[b].w;
    }
    if (s == 0x12345678u) sink[0] = s;
}

// B) rodadas de troca. modo 0: so barreira; 1: RED u32 (2048 por SM); 2: RED f32; 3: escaninho + soma do dono; 4: barreira + difusao de 2048 f32
__global__ void __launch_bounds__(512, 1) exch(u32* acc, float* slot, u32* ctr, float* out, int mode, int rounds) {
    extern __shared__ float sh[];
    const int sm = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    float keep = 0.f;
    for (int r = 0; r < rounds; r++) {
        u32* a = acc + (r & 7) * 2048;
        if (mode == 1 || mode == 2 || mode == 3) for (int t = wid; t < 64; t += 16) {
            const int row = t * 32 + lane; const float v = (float)(row + sm + r) * 1e-3f;
            if (mode == 1) red_u32(a + row, (u32)(int)(v * 65536.f));
            else if (mode == 2) red_f32((float*)a + row, v);
            else slot[((size_t)(r & 7) * NSM + sm) * 2048 + row] = v;
        }
        __syncthreads();
        if (tid == 0) { red_rel(ctr); while ((int)(ld_acq(ctr) - (u32)(r + 1) * NSM) < 0) {} }
        __syncthreads();
        if (mode == 1 || mode == 2) { if (wid < 3) keep += (float)__ldcg(a + ((sm * 3 + wid) & 63) * 32 + lane); }  // o dono le as suas 3 fatias de 32
        else if (mode == 3) {  // o dono soma 82 parciais de cada uma das suas 3 fatias
            float s = 0.f;
            for (int u = 0; u < 3; u++) for (int p = wid; p < NSM; p += 16) s += __ldcg(slot + ((size_t)(r & 7) * NSM + p) * 2048 + ((sm * 3 + u) & 63) * 32 + lane);
            keep += s;
        } else if (mode == 4) { const float4 v = __ldcg((const float4*)a + tid); sh[tid] = v.x + v.w; keep += sh[tid]; }
    }
    if (tid == 0) out[sm] = keep;
}

int main() {
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    printf("# S6 calibracao; livre %.2f GiB\n", fr / 1073741824.0);
    const u64 bytes = 640ull << 20;
    u8* w; CK(cudaMalloc(&w, bytes)); CK(cudaMemset(w, 1, bytes));
    u32 *sink, *acc, *ctr; float *slot, *out;
    CK(cudaMalloc(&sink, 64)); CK(cudaMalloc(&acc, 8 * 2048 * 4)); CK(cudaMalloc(&ctr, 64)); CK(cudaMalloc(&slot, 8ull * NSM * 2048 * 4)); CK(cudaMalloc(&out, NSM * 4));
    CK(cudaMemset(acc, 0, 8 * 2048 * 4)); CK(cudaMemset(slot, 0, 8ull * NSM * 2048 * 4));
    CK(cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, 60000)); CK(cudaFuncSetAttribute(exch, cudaFuncAttributeMaxDynamicSharedMemorySize, 60000));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timed = [&](auto f) { std::vector<float> ts; for (int i = 0; i < 9; i++) { cudaEventRecord(e0); f(); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms); } std::sort(ts.begin(), ts.end()); return (double)ts[0]; };
    printf("# A) leitura com N SMs ativos (640 MiB, 16 warps por SM)\n%6s %9s %8s %7s %12s\n", "SMs", "ms", "GB/s", "%884", "GB/s por SM");
    for (int n : {82, 64, 48, 41, 32, 24, 16, 8, 4, 1}) {
        const u64 rd = bytes / n / 16 / 4096 * 4096 * 16 * n;
        double ms = timed([&] { stream<<<NSM, 512, 60000>>>(w, bytes, n, sink); });
        printf("%6d %9.3f %8.1f %6.1f%% %12.1f\n", n, ms, rd / ms / 1e6, rd / ms / 1e6 / 884 * 100, rd / ms / 1e6 / n);
    }
    printf("# B) troca entre SMs com a DRAM parada, 2000 rodadas; us por rodada\n");
    const char* nm[5] = {"so barreira", "all-reduce RED u32 (82 x 2048) + leitura do dono", "all-reduce RED f32 (82 x 2048) + leitura do dono", "escaninho (82 x 2048 stores) + soma do dono (82 x 96)", "barreira + difusao de 2048 f32 (todos leem 8 KB)"};
    for (int m = 0; m < 5; m++) {
        double ms = timed([&] { CK(cudaMemset(ctr, 0, 64)); exch<<<NSM, 512, 60000>>>(acc, slot, ctr, out, m, 2000); });
        printf("%-58s %7.2f\n", nm[m], ms * 1e3 / 2000);
    }
    return 0;
}
