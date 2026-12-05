// Custo de uma fronteira de dependencia no decode, neste Windows (WDDM):
//  1) kernels vazios em sequencia no stream     2) os mesmos dentro de um CUDA graph
//  3) grid sync dentro de um kernel persistente (cooperative groups)
//  4) flag por contador global (barreira feita a mao, so atomics)
// O orcamento: ~3 ms por token e ~400 fronteiras -> cada us de fronteira custa ~13% de banda.
#include <cstdio>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void empty_k(int* p) { if (p && threadIdx.x == 9999) p[0] = 1; }

__global__ void coop_sync(int iters, int* p) {
    cg::grid_group g = cg::this_grid();
    for (int i = 0; i < iters; i++) g.sync();
    if (p && threadIdx.x == 9999) p[0] = 1;
}

// barreira com contador monotono: cada bloco incrementa e espera o contador chegar a (i+1)*nblocks
__global__ void flag_sync(int iters, unsigned* ctr) {
    unsigned nb = gridDim.x;
    for (int i = 0; i < iters; i++) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(ctr, 1u);
            unsigned target = (i + 1) * nb;
            while (atomicAdd(ctr, 0u) < target) { }
        }
        __syncthreads();
    }
}

int main() {
    const int N = 400;  // fronteiras por token
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float ms;
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);

    // 1) stream
    for (int w = 0; w < 3; w++) {
        cudaEventRecord(a, s);
        for (int i = 0; i < N; i++) empty_k<<<sms, 256, 0, s>>>(nullptr);
        cudaEventRecord(b, s); CK(cudaEventSynchronize(b));
    }
    cudaEventElapsedTime(&ms, a, b);
    printf("stream:      %d kernels %.3f ms -> %.2f us/fronteira\n", N, ms, 1000 * ms / N);

    // 2) graph
    cudaGraph_t gr; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < N; i++) empty_k<<<sms, 256, 0, s>>>(nullptr);
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    float best = 1e9f;
    for (int w = 0; w < 20; w++) {
        cudaEventRecord(a, s); CK(cudaGraphLaunch(ge, s)); cudaEventRecord(b, s); CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
    }
    printf("graph:       %d kernels %.3f ms -> %.2f us/fronteira\n", N, best, 1000 * best / N);

    // 3) cooperative grid sync, 1 e 2 blocos por SM
    for (int bps : {1, 2}) {
        int iters = N; void* args[] = {&iters, nullptr};
        int* nul = nullptr; args[1] = &nul;
        best = 1e9f;
        for (int w = 0; w < 10; w++) {
            cudaEventRecord(a, s);
            CK(cudaLaunchCooperativeKernel((void*)coop_sync, sms * bps, 256, args, 0, s));
            cudaEventRecord(b, s); CK(cudaEventSynchronize(b));
            cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
        }
        printf("grid.sync:   %d blocos, %d syncs %.3f ms -> %.2f us/fronteira\n", sms * bps, N, best, 1000 * best / N);
    }

    // 4) barreira com atomics (persistente, 1 bloco/SM)
    unsigned* ctr; CK(cudaMalloc(&ctr, 4));
    best = 1e9f;
    for (int w = 0; w < 10; w++) {
        CK(cudaMemsetAsync(ctr, 0, 4, s));
        int iters = N; unsigned* c = ctr; void* args[] = {&iters, &c};
        cudaEventRecord(a, s);
        CK(cudaLaunchCooperativeKernel((void*)flag_sync, sms, 256, args, 0, s));  // cooperativo so p/ garantir residencia
        cudaEventRecord(b, s); CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
    }
    printf("atomic flag: %d blocos, %d syncs %.3f ms -> %.2f us/fronteira\n", sms, N, best, 1000 * best / N);

    // 5) custo fixo de 1 launch + sync do host (o que sobra por token num desenho de kernel unico)
    best = 1e9f;
    for (int w = 0; w < 50; w++) {
        cudaEventRecord(a, s); empty_k<<<1, 32, 0, s>>>(nullptr); cudaEventRecord(b, s); CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
    }
    printf("1 launch (GPU, evento a evento): %.2f us\n", 1000 * best);
    return 0;
}
