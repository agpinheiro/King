// S0: transporte puro (xor dos bytes), fluxo continuo por warp. Mede GB/s contra a profundidade em voo por SM.
//  REG<J>   : J loads de 16 B por thread em registradores (ld.global.nc), como o self_stream do mk.cu
//  CPA<N,P> : anel em smem por warp, P slots de N chunks de 512 B (cp.async), P grupos em voo, como o gemv_fast
// W warps por bloco (runtime), 1 bloco por SM. Cada warp le uma faixa contigua propria.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned char u8;

__device__ __forceinline__ void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src)); }

template <int J>
__global__ void __launch_bounds__(512, 1) reg(const u8* buf, u64 per_warp, u32* out) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, W = blockDim.x >> 5;
    const u8* p = buf + (u64)(blockIdx.x * W + wid) * per_warp;
    const long long n = per_warp / 512;
    uint4 s = make_uint4(0, 0, 0, 0);
    for (long long c = 0; c < n; c += J) {
        uint4 r[J];
#pragma unroll
        for (int j = 0; j < J; j++) r[j] = c + j < n ? __ldcs((const uint4*)(p + (c + j) * 512) + lane) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < J; j++) { s.x ^= r[j].x; s.y ^= r[j].y; s.z ^= r[j].z; s.w ^= r[j].w; }
    }
    if (lane == 0) out[blockIdx.x * 16 + wid] = s.x ^ s.y ^ s.z ^ s.w;
}

// registradores com janela deslizante: J em voo SEMPRE (reemite um load a cada consumo), em vez de lotes de J
template <int J>
__global__ void __launch_bounds__(512, 1) regs(const u8* buf, u64 per_warp, u32* out) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, W = blockDim.x >> 5;
    const u8* p = buf + (u64)(blockIdx.x * W + wid) * per_warp;
    const long long n = per_warp / 512;
    uint4 s = make_uint4(0, 0, 0, 0);
    uint4 r[J];
#pragma unroll
    for (int j = 0; j < J; j++) r[j] = j < n ? __ldcs((const uint4*)(p + j * 512) + lane) : make_uint4(0, 0, 0, 0);
    for (long long c = 0; c < n; c += J) {
#pragma unroll
        for (int j = 0; j < J; j++) {
            s.x ^= r[j].x; s.y ^= r[j].y; s.z ^= r[j].z; s.w ^= r[j].w;
            r[j] = c + J + j < n ? __ldcs((const uint4*)(p + (c + J + j) * 512) + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    if (lane == 0) out[blockIdx.x * 16 + wid] = s.x ^ s.y ^ s.z ^ s.w;
}

template <int N, int P>
__global__ void __launch_bounds__(512, 1) cpa(const u8* buf, u64 per_warp, u32* out) {
    extern __shared__ __align__(16) u8 sm[];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, W = blockDim.x >> 5;
    const u8* p = buf + (u64)(blockIdx.x * W + wid) * per_warp;
    u8* ring = sm + wid * (P * N * 512);
    const long long n = per_warp / (512 * N);
    auto issue = [&](long long t) {
        if (t < n) {
            const u8* src = p + t * (N * 512); u8* dst = ring + (int)(t % P) * (N * 512);
#pragma unroll
            for (int k = 0; k < N; k++) cp16(dst + k * 512 + lane * 16, src + k * 512 + lane * 16);
        }
        asm volatile("cp.async.commit_group;");
    };
#pragma unroll
    for (int q = 0; q < P; q++) issue(q);
    uint4 s = make_uint4(0, 0, 0, 0);
    for (long long t = 0; t < n; t++) {
        asm volatile("cp.async.wait_group %0;" :: "n"(P - 1) : "memory");
        __syncwarp();
        const u8* sl = ring + (int)(t % P) * (N * 512);
        uint4 r[N];
#pragma unroll
        for (int k = 0; k < N; k++) r[k] = *((const uint4*)(sl + k * 512) + lane);
        __syncwarp();
        issue(t + P);
#pragma unroll
        for (int k = 0; k < N; k++) { s.x ^= r[k].x; s.y ^= r[k].y; s.z ^= r[k].z; s.w ^= r[k].w; }
    }
    if (lane == 0) out[blockIdx.x * 16 + wid] = s.x ^ s.y ^ s.z ^ s.w;
}

__global__ void fillpool(u8* p, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n / 4; i += (u64)gridDim.x * blockDim.x) {
        u32 h = (u32)i * 2654435761u ^ (u32)(i >> 32); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        ((u32*)p)[i] = h;
    }
}

int main() {
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    const u64 POOL = 2048ull << 20;
    if (fr < POOL + (1700ull << 20)) { printf("memoria livre insuficiente\n"); return 2; }
    u8* buf; CK(cudaMalloc(&buf, POOL)); fillpool<<<1024, 256>>>(buf, POOL);
    u32* out; CK(cudaMalloc(&out, nsm * 16 * 4)); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    printf("# S0: fluxo continuo, xor; %d SMs; pool %.0f MiB; melhor de 7\n", nsm, POOL / 1048576.0);
    printf("%-12s %3s %10s %8s %8s\n", "modo", "W", "voo/SM KB", "GB/s", "%884");
    auto rep = [&](const char* nm, int W, double fly, double bytes, std::vector<float>& ts) {
        std::sort(ts.begin(), ts.end());
        double g = bytes / (ts[0] * 1e-3) / 1e9;
        printf("%-12s %3d %10.1f %8.1f %7.1f%%\n", nm, W, fly, g, g / 884 * 100); fflush(stdout);
    };
#define T_REG(K, J, W) { u64 pw = (POOL / (nsm * W)) / (512 * 72) * (512 * 72); std::vector<float> ts; \
        for (int r = 0; r < 7; r++) { cudaEventRecord(a); K<J><<<nsm, W * 32>>>(buf, pw, out); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms); } \
        char nm[32]; snprintf(nm, 32, #K "%d", J); rep(nm, W, W * J * 512 / 1024.0, (double)pw * nsm * W, ts); }
#define T_CPA(N, P, W) { u64 pw = (POOL / (nsm * W)) / (512 * N) * (512 * N); std::vector<float> ts; size_t sm = (size_t)W * P * N * 512; \
        CK(cudaFuncSetAttribute(cpa<N, P>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)); \
        for (int r = 0; r < 7; r++) { cudaEventRecord(a); cpa<N, P><<<nsm, W * 32, sm>>>(buf, pw, out); cudaEventRecord(b); CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms); } \
        char nm[32]; snprintf(nm, 32, "cpa n%d p%d", N, P); rep(nm, W, sm / 1024.0, (double)pw * nsm * W, ts); }
    for (int W : {16, 8, 4, 2, 1}) { T_REG(reg, 1, W) T_REG(reg, 2, W) T_REG(reg, 4, W) T_REG(reg, 8, W) T_REG(reg, 18, W) }
    for (int W : {16, 8, 4}) { T_REG(regs, 4, W) T_REG(regs, 8, W) T_REG(regs, 18, W) }
    for (int W : {16, 8, 4, 2}) {
        T_CPA(8, 1, W) if (W <= 8) T_CPA(8, 2, W) if (W <= 4) T_CPA(8, 6, W)
        T_CPA(4, 1, W) T_CPA(4, 2, W) T_CPA(4, 3, W)
        T_CPA(2, 1, W) T_CPA(2, 2, W) T_CPA(2, 4, W)
        T_CPA(1, 1, W) T_CPA(1, 2, W) T_CPA(1, 4, W)
    }
    return 0;
}
