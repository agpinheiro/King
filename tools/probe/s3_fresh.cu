// S3: latencia de LER um dado recem-escrito por OUTRO SM (o caminho de toda dependencia entre niveis).
// 82 blocos; o warp 0 de cada bloco roda rodadas {escreve a sua fatia; barreira; le a fatia de outro SM (cronometrado); barreira}.
// Os warps 1..15 (opcional, bg) fazem streaming de um buffer grande (DRAM saturada, como no token real).
//  padrao de escrita: A = 4 B por setor de 32 B (parcial); B = 128 B contiguos por warp (4 B por lane); C = 512 B por warp (16 B por lane)
//  regiao: quente (a mesma a cada rodada) ou fria (uma regiao nova por rodada, fora da L2)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned char u8;
#define NSM 82
#define TIMEOUT_CYC 700000000ll
struct Cfg { u32* y; const u8* big; u64 bigb; u32* ctr; int* err; u64* out; int rounds, pat, cold, bg, self, ldk, epoch, bgw, bgd, bgodd; };
__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }

__global__ void __launch_bounds__(512, 1) s3(Cfg C) {
    __shared__ volatile int stop;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.x;
    if (tid == 0) stop = 0;
    __syncthreads();
    if (wid > 0) {
        if (!C.bg || wid > C.bgw || (C.bgodd && !(b & 1))) return;
        const u64 per = C.bigb / (NSM * 15) / 512 * 512;
        const u8* p = C.big + (u64)(b * 15 + wid - 1) * per;
        uint4 s = make_uint4(0, 0, 0, 0);
        if (C.bgd == 0) {  // fundo so de ALU, sem loads
            u32 h = tid + 1;
            while (!stop) { for (int k = 0; k < 64; k++) { h ^= h << 13; h ^= h >> 17; h ^= h << 5; } }
            if (h == 0x12345u && lane == 0) C.out[0] = 0;
            return;
        }
        u64 nch = 0;
        for (u64 c = 0; !stop; c = (c + 8 * 512) % per, nch += 8) {
            uint4 r[8];
#pragma unroll
            for (int j = 0; j < 8; j++) { r[j] = __ldcs((const uint4*)(p + c + j * 512) + lane); if (j % C.bgd == C.bgd - 1) { s.x ^= r[j].x; if (s.x == 0x1234567u) s.y++; } }
#pragma unroll
            for (int j = 0; j < 8; j++) { s.x ^= r[j].x; s.y ^= r[j].y; }
        }
        if (s.x == 0x12345u && lane == 0) C.out[0] = 0;
        if (lane == 0) atomicAdd(&C.out[NSM * 4], nch);
        return;
    }
    const int stride = C.pat == 0 ? 32 : C.pat == 1 ? 4 : 16;  // bytes por lane
    const u64 rb = (u64)NSM * 32 * stride;                     // bytes por rodada
    u64 lat = 0, bar = 0, wr = 0; int bad = 0;
    bool dead = false;
    for (int r = 0; r < C.rounds && !dead; r++) {
        u8* base = (u8*)C.y + (C.cold ? (u64)r * (rb + 65536) : 0);
        const u32 val = (u32)(C.epoch * 1000003 + r * 131 + 7);
        const u64 tw = gt();
        if (C.pat == 2) *(uint4*)(base + (u64)(b * 32 + lane) * stride) = make_uint4(val + b * 32 + lane, r, b, lane);
        else *(u32*)(base + (u64)(b * 32 + lane) * stride) = val + b * 32 + lane;
        const u64 t0 = gt();
        for (int ph = 0; ph < 2; ph++) {
            if (ph == 1) {  // leitura cronometrada
                const int sb = C.self ? b : (b + 41) % NSM;
                const u8* q = base + (u64)(sb * 32 + lane) * stride;
                const u64 a = gt();
                u32 v;
                if (C.ldk == 0) v = __ldcg((const u32*)q); else if (C.ldk == 1) v = *(volatile const u32*)q; else v = __ldcs((const u32*)q);
                if (v != val + sb * 32 + lane) bad++;
                const u64 e = gt();
                if (r >= 8) lat += e - a;
            }
            if (lane == 0) {
                red_rel(C.ctr);
                const u32 target = (u32)(2 * r + ph + 1) * NSM;
                const long long c0 = clock64();
                while ((int)(ld_acq(C.ctr) - target) < 0) { if (clock64() - c0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1 + r); dead = true; break; } if (*(volatile int*)C.err) { dead = true; break; } }
            }
            dead = __shfl_sync(0xffffffffu, (int)dead, 0);
            if (dead) break;
            if (ph == 0 && r >= 8) bar += gt() - t0;
        }
        if (r >= 8) wr += t0 - tw;
    }
    if (lane == 0) { C.out[b * 4] = lat; C.out[b * 4 + 1] = bar; C.out[b * 4 + 2] = wr; }
    bad = __reduce_add_sync(0xffffffffu, bad);
    if (lane == 0) { C.out[b * 4 + 3] = bad; stop = 1; }
}

__global__ void fill(u32* p, u64 n) { for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) p[i] = (u32)i * 2654435761u; }

int main() {
    const u64 BIG = 1024ull << 20, YB = 256ull << 20;
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    if (fr < BIG + YB + (1700ull << 20)) { printf("memoria livre insuficiente\n"); return 2; }
    u8* big; u32* y; u32* ctr; int* err; u64* out;
    CK(cudaMalloc(&big, BIG)); CK(cudaMalloc(&y, YB)); CK(cudaMalloc(&ctr, 4)); CK(cudaMalloc(&err, 4)); CK(cudaMalloc(&out, NSM * 4 * 8 + 8)); cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);
    fill<<<1024, 256>>>((u32*)big, BIG / 4); fill<<<1024, 256>>>(y, YB / 4); CK(cudaMemset(err, 0, 4)); CK(cudaDeviceSynchronize());
    const char* pn[3] = {"A 4B/setor", "B 128B/warp", "C 512B/warp"}; const char* ln[3] = {"ldcg", "ld", "ldcs"};
    printf("# S3: leitura de dado recem-escrito por outro SM, depois de uma barreira; us, media sobre SMs e rodadas\n");
    printf("%-12s %-7s %-4s %-6s %-5s | %8s %8s %8s %5s\n", "escrita", "regiao", "bg", "fonte", "load", "leitura", "barreira", "escrita", "erros");
    int epoch = 0;
    printf("%-12s %-7s %-22s | %10s %10s | %10s %10s\n", "escrita", "regiao", "fundo (warps x chunks)", "leit. par", "leit. impar", "barr. par", "barr. impar");
    auto run = [&](int pat, int cold, int bgw, int bgd, int bgodd) {
        Cfg C; C.y = y; C.big = big; C.bigb = BIG; C.ctr = ctr; C.err = err; C.out = out; C.rounds = 400; C.pat = pat; C.cold = cold; C.bg = bgw > 0; C.self = 0; C.ldk = 0; C.bgw = bgw; C.bgd = bgd; C.bgodd = bgodd;
        double best[4] = {1e300, 1e300, 1e300, 1e300}; u64 bad = 0; double gbs = 0;
        for (int rep = 0; rep < 3; rep++) {
            C.epoch = ++epoch; CK(cudaMemset(ctr, 0, 4)); CK(cudaMemset(out + NSM * 4, 0, 8));
            void* args[] = {&C};
            cudaEventRecord(ea); CK(cudaLaunchCooperativeKernel((void*)s3, dim3(NSM), dim3(512), args, 0, 0)); cudaEventRecord(eb); CK(cudaEventSynchronize(eb)); float ms; cudaEventElapsedTime(&ms, ea, eb);
            int he; CK(cudaMemcpy(&he, err, 4, cudaMemcpyDeviceToHost)); if (he) { printf("timeout %d\n", he); CK(cudaMemset(err, 0, 4)); return; }
            std::vector<u64> o(NSM * 4 + 1); CK(cudaMemcpy(o.data(), out, NSM * 32 + 8, cudaMemcpyDeviceToHost)); gbs = std::max(gbs, (double)o[NSM * 4] * 512 / (ms * 1e-3) / 1e9);
            double s[4] = {0, 0, 0, 0}; for (int b = 0; b < NSM; b++) { s[b & 1] += (double)o[b * 4]; s[2 + (b & 1)] += (double)o[b * 4 + 1]; bad += o[b * 4 + 3]; }
            for (int k = 0; k < 4; k++) best[k] = std::min(best[k], s[k] / (NSM / 2) / (C.rounds - 8) / 1e3);
        }
        char bgs[40]; snprintf(bgs, 40, "%d x %d%s", bgw, bgd, bgodd ? " so SMs impares" : "");
        printf("%-12s %-7s %-22s | %10.2f %10.2f | %10.2f %10.2f %s\n", pn[pat], cold ? "fria" : "quente", bgs, best[0], best[1], best[2], best[3], bad ? "ERROS" : ""); printf("      fundo: %.0f GB/s = %.1f%% de 884\n", gbs, gbs / 884 * 100); fflush(stdout);
    };
    run(1, 0, 0, 8, 0);
    for (int bgw : {15, 8, 6, 4, 2}) for (int bgd : {8, 2, 1, 0}) run(1, 0, bgw, bgd, 0);
    for (int bgd : {8, 1}) run(1, 0, 15, bgd, 1);
    run(1, 1, 15, 1, 0); run(1, 1, 4, 8, 0);
    return 0;
}
