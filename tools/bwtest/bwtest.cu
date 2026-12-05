// Teto de banda de leitura da GPU: a regua do "95% da banda".
// Mede leitura pura (como um GEMV de decode faz) com varios tamanhos de bloco contiguo,
// porque um token le pedacos de ~0,1-6 MiB (experts, projecoes), nao um buffer enorme.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

// cada bloco le `chunk` bytes contiguos a partir de offs[blockIdx.x % nchunks]; soma para o compilador nao descartar
template <int UNROLL>
__global__ void read_chunks(const uint4* __restrict__ base, const uint64_t* __restrict__ offs, int nchunks,
                            uint64_t chunk_vec, int blocks_per_chunk, unsigned* __restrict__ sink) {
    int c = blockIdx.x / blocks_per_chunk, part = blockIdx.x % blocks_per_chunk;
    if (c >= nchunks) return;
    const uint4* p = base + offs[c];
    uint64_t per = (chunk_vec + blocks_per_chunk - 1) / blocks_per_chunk;
    uint64_t lo = part * per, hi = lo + per < chunk_vec ? lo + per : chunk_vec;
    unsigned acc = 0;
    // UNROLL leituras independentes em voo por thread antes de usar qualquer uma
    uint64_t i = lo + threadIdx.x;
    for (; i + (UNROLL - 1) * blockDim.x < hi; i += UNROLL * blockDim.x) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) v[u] = __ldg(p + i + u * blockDim.x);
#pragma unroll
        for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < hi; i += blockDim.x) { uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}

int main() {
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int memclk_khz = 0, busw = 0;
    cudaDeviceGetAttribute(&memclk_khz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0);
    double peak = 2.0 * memclk_khz * 1e3 * (busw / 8) / 1e9;  // GDDR6X: 2 transferencias por clock reportado
    printf("%s, %d SMs, L2 %d MiB, barramento %d bits, pico teorico %.0f GB/s\n",
           pr.name, pr.multiProcessorCount, pr.l2CacheSize >> 20, busw, peak);

    // 640 MiB: 100x o L2 (6 MiB) e cabe ao lado do llama-server deixando ~1,5 GiB livres
    const size_t total = 640ull << 20;
    uint4* buf; CK(cudaMalloc(&buf, total));
    CK(cudaMemset(buf, 1, total));
    unsigned* sink; CK(cudaMalloc(&sink, 4));
    uint64_t* d_offs; CK(cudaMalloc(&d_offs, (total / 4096) * sizeof(uint64_t)));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);

    const size_t chunks[] = {64 << 10, 256 << 10, 576 << 10, 1 << 20, 4 << 20, 16 << 20, 128 << 20, 640ull << 20};
    printf("%10s %8s %10s %8s\n", "bloco", "n", "GB/s", "%pico");
    for (size_t ch : chunks) {
        int n = (int)(total / ch);
        // ordem embaralhada: o decode pula entre experts, nao varre sequencialmente
        std::vector<uint64_t> offs(n);
        for (int i = 0; i < n; i++) offs[i] = ((uint64_t)i * 7919 % n) * (ch / 16);  // 7919 primo, nao divide n: permutacao
        CK(cudaMemcpy(d_offs, offs.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        int bpc = (int)((ch + (256 << 10) - 1) / (256 << 10));  // ~256 KiB por bloco de threads
        if (bpc < 1) bpc = 1;
        int grid = n * bpc;
        double best[3] = {0, 0, 0};
        for (int k = 0; k < 3; k++)
        for (int threads : {256, 512, 1024}) {
            auto kern = k == 0 ? read_chunks<1> : k == 1 ? read_chunks<4> : read_chunks<8>;
            kern<<<grid, threads>>>(buf, d_offs, n, ch / 16, bpc, sink);  // aquece
            CK(cudaDeviceSynchronize());
            float ms = 1e30f;
            for (int r = 0; r < 10; r++) {
                cudaEventRecord(a);
                kern<<<grid, threads>>>(buf, d_offs, n, ch / 16, bpc, sink);
                cudaEventRecord(b); cudaEventSynchronize(b);
                float t; cudaEventElapsedTime(&t, a, b); if (t < ms) ms = t;
            }
            double gbs = (double)n * ch / (ms * 1e-3) / 1e9;
            if (gbs > best[k]) best[k] = gbs;
        }
        printf("%9zuK %8d %10.1f %10.1f %10.1f  (%.1f%% do pico)\n", ch >> 10, n, best[0], best[1], best[2],
               100 * fmax(best[0], fmax(best[1], best[2])) / peak);
    }
    float ms; size_t half = total / 2;
    cudaEventRecord(a); CK(cudaMemcpy((char*)buf + half, buf, half, cudaMemcpyDeviceToDevice)); cudaEventRecord(b);
    cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    printf("memcpy D2D: %.1f GB/s (leitura+escrita)\n", 2.0 * half / (ms * 1e-3) / 1e9);
    return 0;
}
