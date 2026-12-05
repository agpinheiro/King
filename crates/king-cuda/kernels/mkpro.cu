// Microbench do prologo HCN + int8 de x (8192 floats = 4 streams x 2048): onde vai o tempo? 82 blocos x 512 threads, dados em L2.
#include <cstdint>
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

// V0: estilo mk.cu: NW warps, 1 bloco de 32 por warp-iteracao, loads escalares, amax/soma por shuffle de 32 lanes
// V1: float4: cada thread 16 elementos (4 float4), ssq por stream via shuffle+smem, amax por bloco de 32 = 8 threads (3 shuffles)
extern "C" __global__ void __launch_bounds__(512) pro_micro(const float* r, const float* wn, signed char* xq, float* sc, long long* cyc, int var, int nw, int reps) {
    __shared__ float ss[4];
    __shared__ float red[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    long long t0 = clock64();
    for (int rep = 0; rep < reps; rep++) {
        if (var == 0) {
            if (tid < 4) ss[tid] = 0;
            __syncthreads();
            for (int u = warp; u < 16 && warp < nw; u += nw) {
                float a = 0;
                for (int k = 0; k < 16; k++) { float v = r[u * 512 + k * 32 + lane]; a += v * v; }
                a = wsum(a);
                if (lane == 0) atomicAdd(&ss[u >> 2], a);
            }
            __syncthreads();
            if (warp < nw)
            for (int sb = warp; sb < 256; sb += nw) {
                int e = sb * 32 + lane;
                float v = r[e] * rsqrtf(ss[e >> 11] * (1.f / 2048.f) + 1e-6f) * wn[e];
                float am = fabsf(v);
                for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                float d = am / 127.f, id = d ? 1.f / d : 0.f;
                xq[e] = (signed char)roundf(v * id);
                if (lane == 0) sc[sb] = d;
            }
            __syncthreads();
        } else {
            // thread t: elementos [t*16, t*16+16): 4 float4 de r e de wn, todos emitidos antes de usar
            const float4* r4 = (const float4*)r + tid * 4;
            const float4* w4 = (const float4*)wn + tid * 4;
            float4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = __ldcg(r4 + i); b[i] = __ldcg(w4 + i); }
            float s = 0;
#pragma unroll
            for (int i = 0; i < 4; i++) s += a[i].x * a[i].x + a[i].y * a[i].y + a[i].z * a[i].z + a[i].w * a[i].w;
            s = wsum(s);                       // 1 warp = 512 elementos; 4 warps = 1 stream
            if (lane == 0) red[warp] = s;
            __syncthreads();
            const int st = tid >> 7;           // stream (128 threads = 2048 elementos)
            float tot = red[st * 4] + red[st * 4 + 1] + red[st * 4 + 2] + red[st * 4 + 3];
            float rs = rsqrtf(tot * (1.f / 2048.f) + 1e-6f);
            float v[16];
#pragma unroll
            for (int i = 0; i < 4; i++) { v[4*i] = a[i].x * rs * b[i].x; v[4*i+1] = a[i].y * rs * b[i].y; v[4*i+2] = a[i].z * rs * b[i].z; v[4*i+3] = a[i].w * rs * b[i].w; }
            // bloco de 32 = 2 threads (16 elementos cada)
            float am = 0;
#pragma unroll
            for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            float d = am / 127.f, id = d ? 1.f / d : 0.f;
            uint32_t pk[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                pk[i] = (uint32_t)(uint8_t)(signed char)roundf(v[4*i] * id) | (uint32_t)(uint8_t)(signed char)roundf(v[4*i+1] * id) << 8 |
                        (uint32_t)(uint8_t)(signed char)roundf(v[4*i+2] * id) << 16 | (uint32_t)(uint8_t)(signed char)roundf(v[4*i+3] * id) << 24;
            }
            ((uint4*)xq)[tid] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if ((tid & 1) == 0) sc[tid >> 1] = d;
            __syncthreads();
        }
    }
    if (tid == 0) cyc[blockIdx.x] = (clock64() - t0) / reps;
}
