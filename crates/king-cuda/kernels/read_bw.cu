#include <cstdint>

// Pure read of one contiguous chunk (port of tools/bwtest read_chunks, UNROLL=8, single chunk).
// Each block takes `per` uint4 of the chunk; 8 independent loads in flight per thread.
extern "C" __global__ void read_bw(const uint4* __restrict__ p, uint64_t chunk_vec,
                                   unsigned* __restrict__ sink) {
    constexpr int UNROLL = 8;
    uint64_t per = (chunk_vec + gridDim.x - 1) / gridDim.x;
    uint64_t lo = (uint64_t)blockIdx.x * per, hi = lo + per < chunk_vec ? lo + per : chunk_vec;
    unsigned acc = 0;
    uint64_t i = lo + threadIdx.x;
    for (; i + (UNROLL - 1) * blockDim.x < hi; i += UNROLL * blockDim.x) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) v[u] = __ldg(p + i + u * blockDim.x);
#pragma unroll
        for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < hi; i += blockDim.x) { uint4 v = __ldg(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;  // keeps the loads alive
}
