// A3: cadeia de GEMVs (niveis de dependencia) com pesos de 4 bits e calculo real, para medir o custo EXPOSTO por dependencia.
//  Todos os motores rodam o mesmo programa (lista de niveis) e produzem a mesma saida bit a bit:
//   BAR  : barreira de grade estilo mk4 (red.release + spin, __syncthreads), x copiado por todos os threads depois da barreira
//   LL   : dataflow sem barreira e sem fence: o produtor grava (tag,valor) em 8 B, o consumidor faz poll nos PROPRIOS dados
//          (o dado e o flag) e so espera os produtores de que precisa (glue por truncamento nao espera os outros)
//  Opcoes: LOOK = lookahead dos pesos do nivel seguinte em registradores, emitido logo apos gravar a saida (ordem "LATE" do A2)
// Nivel l: y = sc * W_l x_l, W 4 bits (nibble n -> n-8), x_l = glue(y_{l-1}): glue 0 = tanh(y[i % out]) (tanh aplicado pelo produtor),
//   glue 1 = swiglu(y[2i], y[2i+1]). Linhas de um nivel em blocos contiguos por SM; 16 warps por SM, uma linha por warp.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define MAXIN 8192
#define MAXCPR (MAXIN / 32)
#define XSTR 36            // floats por chunk de x na smem (32 + 4 de folga: sem conflito de banco nas leituras float4)
#define NSLOT 8            // buffers de saida por nivel (l % NSLOT)
#define LK 16              // itens (uint4) de lookahead por lane
#define TIMEOUT_CYC 800000000ll
enum { E_BAR = 0, E_LL = 1, E_NONE = 2 };

struct Lv { u64 woff; u32 in, out, cpr, cpl, rstride, glue, post, pair; float sc; u32 pad[3]; };  // pair: as fronteiras de linha do produtor sao pares (glue 1 do proximo)

struct Cfg {
    const Lv* lv; int nl, engine, look, backoff; u32 epoch, pad0;
    const u8* pool; const float* x0; float* yf; u64* yl; u32* ctr; int* err; int maxout, nblk;
};

__device__ __forceinline__ u32 rb(u32 out, u32 b, u32 nblk, u32 pair) {  // primeira linha do bloco b
    if (b >= nblk) return out;
    return pair ? 2u * (u32)(((u64)(out / 2) * b) / nblk) : (u32)(((u64)out * b) / nblk);
}
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ u64 ld_rlx64(const u64* p) { u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx64(u64* p, u64 v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ float ub(u32 w, int k) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | k)); }  // byte k + 2^23
#define B8 8388616.f  // 2^23 + 8

// produto de um chunk (32 pesos de 4 bits, 16 B) por 32 x (floats). Palavra k: nibbles baixos = elementos 8k..8k+3, altos = 8k+4..8k+7.
// 4 cadeias independentes (uma por palavra), somadas em ordem fixa -> resultado independente da ordem de chegada
__device__ __forceinline__ float chunk_dot(const uint4 w, const float* x) {
    const u32 ws[4] = {w.x, w.y, w.z, w.w};
    float p[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float4 a = *(const float4*)(x + 8 * k), b = *(const float4*)(x + 8 * k + 4);
        const u32 lo = ws[k] & 0x0F0F0F0Fu, hi = (ws[k] >> 4) & 0x0F0F0F0Fu;
        float q = __fmul_rn(ub(lo, 0) - B8, a.x);
        q = __fmaf_rn(ub(lo, 1) - B8, a.y, q); q = __fmaf_rn(ub(lo, 2) - B8, a.z, q); q = __fmaf_rn(ub(lo, 3) - B8, a.w, q);
        q = __fmaf_rn(ub(hi, 0) - B8, b.x, q); q = __fmaf_rn(ub(hi, 1) - B8, b.y, q); q = __fmaf_rn(ub(hi, 2) - B8, b.z, q); q = __fmaf_rn(ub(hi, 3) - B8, b.w, q);
        p[k] = q;
    }
    return __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
}

// linhas do warp wid no bloco b: r = lo + wid + 16*rr < hi
__device__ __forceinline__ int nrows(u32 lo, u32 hi, int wid) { return (int)hi - (int)lo > wid ? ((int)(hi - lo) - wid + 15) / 16 : 0; }

template <int CPL> struct Look { uint4 R[LK]; };

// emite os loads de lookahead do nivel L (itens 0..LK-1 do warp), em registradores
template <int CPL>
__device__ __forceinline__ void issue_look(Look<CPL>& K, const Lv& L, const u8* pool, u32 lo, u32 hi, int wid, int lane) {
    const int nr = nrows(lo, hi, wid);
#pragma unroll
    for (int t = 0; t < LK; t++) {
        const int rr = t / CPL, i = t % CPL, c = lane + 32 * i;
        K.R[t] = make_uint4(0, 0, 0, 0);
        if (rr < nr && c < (int)L.cpr) K.R[t] = __ldcs((const uint4*)(pool + L.woff + (u64)(lo + wid + 16 * rr) * L.rstride + (u64)c * 16));
    }
}

// calcula as linhas do warp; devolve para cada linha y (so lane 0 grava). `y_out(r, v)` e chamado em lane 0
template <int CPL, class F>
__device__ __forceinline__ void do_rows(Look<CPL>& K, const Lv& L, const u8* pool, const float* xs, u32 lo, u32 hi, int wid, int lane, bool look, F&& y_out) {
    const int nr = nrows(lo, hi, wid);
    constexpr int LKR = LK / CPL;  // linhas inteiras no lookahead
    constexpr int GB = (8 / CPL) > 0 ? 8 / CPL : 1;
#pragma unroll
    for (int rr = 0; rr < LKR; rr++) {
        if (rr < nr) {
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < CPL; i++) {
                const int c = lane + 32 * i;
                uint4 w = K.R[rr * CPL + i];
                if (!look && c < (int)L.cpr) w = __ldcs((const uint4*)(pool + L.woff + (u64)(lo + wid + 16 * rr) * L.rstride + (u64)c * 16));
                if (c < (int)L.cpr) acc = __fadd_rn(acc, chunk_dot(w, xs + c * XSTR));
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
            if (lane == 0) y_out(lo + wid + 16 * rr, __fmul_rn(acc, L.sc));
        }
    }
    for (int rr0 = LKR; rr0 < nr; rr0 += GB) {  // o resto da fatia: GB linhas por vez, GB*CPL loads em voo
        uint4 w[GB][CPL];
#pragma unroll
        for (int g = 0; g < GB; g++)
#pragma unroll
            for (int i = 0; i < CPL; i++) {
                const int c = lane + 32 * i, rr = rr0 + g;
                w[g][i] = make_uint4(0, 0, 0, 0);
                if (rr < nr && c < (int)L.cpr) w[g][i] = __ldcs((const uint4*)(pool + L.woff + (u64)(lo + wid + 16 * rr) * L.rstride + (u64)c * 16));
            }
#pragma unroll
        for (int g = 0; g < GB; g++) {
            const int rr = rr0 + g;
            if (rr < nr) {
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < CPL; i++) { const int c = lane + 32 * i; if (c < (int)L.cpr) acc = __fadd_rn(acc, chunk_dot(w[g][i], xs + c * XSTR)); }
#pragma unroll
                for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
                if (lane == 0) y_out(lo + wid + 16 * rr, __fmul_rn(acc, L.sc));
            }
        }
    }
}

template <int CPL>
__device__ void run_chain(const Cfg& C, float* xs) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, b = blockIdx.x, nblk = gridDim.x, nl = C.nl;
    const int engine = C.engine;
    Look<CPL> K;
    const u32 tagbase = C.epoch * 1024u;
    const u32 base_t = 0;  // ctr zerado pelo host antes de cada lancamento
    // x do nivel 0
    {
        const Lv L0 = C.lv[0];
        for (int i = tid; i < (int)L0.cpr * 32; i += blockDim.x) xs[(i >> 5) * XSTR + (i & 31)] = i < (int)L0.in ? C.x0[i] : 0.f;
        __syncthreads();
    }
    {
        const Lv L0 = C.lv[0];
        const u32 lo = rb(L0.out, b, nblk, L0.pair), hi = rb(L0.out, b + 1, nblk, L0.pair);
        if (C.look) issue_look<CPL>(K, L0, C.pool, lo, hi, wid, lane);
    }
    for (int l = 0; l < nl; l++) {
        const Lv L = C.lv[l];
        const u32 lo = rb(L.out, b, nblk, L.pair), hi = rb(L.out, b + 1, nblk, L.pair);
        float* yf = C.yf + (size_t)(l % NSLOT) * C.maxout;
        u64* yl = C.yl + (size_t)(l % NSLOT) * C.maxout;
        const u32 tag = tagbase + l + 1;
        auto y_out = [&](u32 r, float v) {
            if (L.post) v = tanhf(v);
            if (engine == E_LL) st_rlx64(yl + r, ((u64)tag << 32) | __float_as_uint(v));
            else yf[r] = v;
        };
        do_rows<CPL>(K, L, C.pool, xs, lo, hi, wid, lane, C.look != 0, y_out);
        if (l == nl - 1) break;
        const Lv Ln = C.lv[l + 1];
        const u32 lon = rb(Ln.out, b, nblk, Ln.pair), hin = rb(Ln.out, b + 1, nblk, Ln.pair);
        if (engine == E_NONE) { if (C.look) issue_look<CPL>(K, Ln, C.pool, lon, hin, wid, lane); continue; }  // piso: mesmo pipeline, sem sync nem glue
        __syncthreads();  // x do nivel l ja foi lido por todos os warps; saidas do bloco escritas
        if (engine == E_BAR) {
            if (tid == 0) red_rel(C.ctr);
            if (C.look) issue_look<CPL>(K, Ln, C.pool, lon, hin, wid, lane);  // depois do arrive (A2: ordem LATE)
            if (tid == 0) {
                const u32 target = base_t + (u32)(l + 1) * nblk;
                const long long t0 = clock64();
                while ((int)(ld_acq(C.ctr) - target) < 0) {
                    if (*(volatile int*)C.err) break;
                    if (clock64() - t0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1000 + l); break; }
                }
            }
            __syncthreads();
            // x do nivel l+1 (todos os threads): glue sobre y_l
            const float* yp = C.yf + (size_t)(l % NSLOT) * C.maxout;
            for (int i = tid; i < (int)Ln.cpr * 32; i += blockDim.x) {
                float v = 0.f;
                if (i < (int)Ln.in) {
                    if (Ln.glue == 0) v = __ldcg(yp + (i % L.out));
                    else { const float g = __ldcg(yp + 2 * i), u = __ldcg(yp + 2 * i + 1); v = __fmul_rn(g / (1.f + expf(-g)), u); }
                }
                xs[(i >> 5) * XSTR + (i & 31)] = v;
            }
        } else {
            if (C.look) issue_look<CPL>(K, Ln, C.pool, lon, hin, wid, lane);
            const u64* yp = C.yl + (size_t)(l % NSLOT) * C.maxout;
            const long long t0 = clock64();
            // cada thread busca os seus elementos de x; cada (tag,valor) so vale com a tag deste nivel
            for (int i0 = tid; i0 < (int)Ln.cpr * 32; i0 += blockDim.x * 8) {
                float vv[8];
                bool pend = true;
                while (pend) {
                    pend = false;
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const int i = i0 + k * blockDim.x;
                        float v = 0.f;
                        if (i < (int)Ln.in) {
                            if (Ln.glue == 0) {
                                const u64 w = ld_rlx64(yp + (i % L.out));
                                if ((u32)(w >> 32) != tag) pend = true; else v = __uint_as_float((u32)w);
                            } else {
                                const u64 wg = ld_rlx64(yp + 2 * i), wu = ld_rlx64(yp + 2 * i + 1);
                                if ((u32)(wg >> 32) != tag || (u32)(wu >> 32) != tag) pend = true;
                                else { const float g = __uint_as_float((u32)wg), u = __uint_as_float((u32)wu); v = __fmul_rn(g / (1.f + expf(-g)), u); }
                            }
                        }
                        vv[k] = v;
                    }
                    if (pend) {
                        if (C.backoff) __nanosleep(C.backoff);
                        if (clock64() - t0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 2000 + l); break; }
                        if (*(volatile int*)C.err) break;
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) { const int i = i0 + k * blockDim.x; if (i < (int)Ln.cpr * 32) xs[(i >> 5) * XSTR + (i & 31)] = vv[k]; }
            }
        }
        __syncthreads();
        if (*(volatile int*)C.err) return;
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) chain(Cfg C) {
    extern __shared__ __align__(16) float xs[];
    // CPL do nivel 0 e dos demais: um kernel por CPL nao serve (niveis misturam); despacha por nivel dentro de run_chain -> aqui CPL fixo = 8 e
    // as linhas curtas simplesmente deixam as lanes ociosas. (shortcut: CPL=8 e o pior caso de registradores; ver do_rows)
    run_chain<8>(C, xs);
}

// ---------------------------------------------------------------- host
static std::vector<Lv> g_lv;
static u64 g_cum = 0;
static const u64 POOL = 512ull << 20;
static void add(int in, int out, int glue, int post) {
    Lv L; memset(&L, 0, sizeof L);
    L.in = in; L.out = out; L.cpr = (in + 31) / 32; L.rstride = L.cpr * 16; L.glue = glue; L.post = post; L.pair = 0;
    L.sc = 1.f / (4.6f * sqrtf((float)in));
    u64 bytes = (u64)out * L.rstride;
    if (g_cum + bytes > POOL) g_cum = 0;
    L.woff = g_cum; g_cum += (bytes + 255) & ~255ull;
    g_lv.push_back(L);
}
static double bytes_of(const std::vector<Lv>& v) { double b = 0; for (auto& L : v) b += (double)L.out * L.rstride; return b; }

__global__ void fillpool(u8* p, u64 n) {
    for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n / 4; i += (u64)gridDim.x * blockDim.x) {
        u32 h = (u32)i * 2654435761u ^ (u32)(i >> 32); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        ((u32*)p)[i] = h;
    }
}

static void build(const char* name, int reps) {
    g_lv.clear(); g_cum = 0;
    std::string n = name;
    if (n == "X") { for (int r = 0; r < reps; r++) { add(2048, 8192, 0, r ? 1 : 0); add(4096, 2048, 1, 0); } }
    else if (n == "O") { for (int r = 0; r < reps; r++) { add(4096, 2048, 0, 1); add(8192, 260, 0, 1); } }
    else {
        for (int l = 0; l < 40 * reps / 40 + 0; l++) {}
        int layers = reps;
        for (int l = 0; l < layers; l++) {
            add(8192, 260, 0, 1); add(260, 8192, 0, 1); add(2048, 17408, 0, 1); add(2048, 2048, 0, 1); add(8192, 2048, 0, 1);
            add(8192, 260, 0, 1); add(260, 8192, 0, 1); add(2048, 4096, 0, 1); add(2048, 8192, 0, 0); add(4096, 2048, 1, 0);
        }
        add(8192, 260, 0, 1); add(260, 8192, 0, 1); add(2048, 248320, 0, 1);
    }
}

int main(int argc, char** argv) {
    int dev = 0; CK(cudaSetDevice(dev));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
    int nblk = pr.multiProcessorCount;
    size_t freeb, totb; CK(cudaMemGetInfo(&freeb, &totb));
    printf("SMs %d, free %.2f GiB\n", nblk, freeb / 1073741824.0);
    if (freeb < (POOL + (1ull << 30) + (1500ull << 20))) { printf("memoria livre insuficiente\n"); return 2; }
    size_t smem = (size_t)MAXCPR * XSTR * 4;
    CK(cudaFuncSetAttribute(chain, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    u8* pool; CK(cudaMalloc(&pool, POOL)); fillpool<<<1024, 256>>>(pool, POOL);
    float* x0; CK(cudaMalloc(&x0, MAXIN * 4));
    std::vector<float> hx(MAXIN); for (int i = 0; i < MAXIN; i++) hx[i] = sinf(0.37f * i) * 0.8f + 0.1f;
    CK(cudaMemcpy(x0, hx.data(), MAXIN * 4, cudaMemcpyHostToDevice));
    const int MAXOUT = 248320;
    float* yf; u64* yl; u32* ctr; int* err; Lv* dlv;
    CK(cudaMalloc(&yf, (size_t)NSLOT * MAXOUT * 4)); CK(cudaMalloc(&yl, (size_t)NSLOT * MAXOUT * 8)); CK(cudaMemset(yl, 0, (size_t)NSLOT * MAXOUT * 8));
    CK(cudaMalloc(&ctr, 4)); CK(cudaMalloc(&err, 4)); CK(cudaMalloc(&dlv, 1024 * sizeof(Lv)));
    CK(cudaDeviceSynchronize());
    u32 epoch = 0;
    auto run = [&](int engine, int look, int nl, std::vector<float>* last, int reps_t) -> double {
        Cfg C; memset(&C, 0, sizeof C);
        C.lv = dlv; C.nl = nl; C.engine = engine; C.look = look; C.backoff = 0; C.pool = pool; C.x0 = x0; C.yf = yf; C.yl = yl; C.ctr = ctr; C.err = err; C.maxout = MAXOUT; C.nblk = nblk;
        std::vector<double> ts;
        for (int r = 0; r < reps_t; r++) {
            C.epoch = ++epoch; CK(cudaMemset(ctr, 0, 4)); CK(cudaMemset(err, 0, 4));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            void* args[] = {&C};
            cudaEventRecord(a);
            CK(cudaLaunchCooperativeKernel((void*)chain, dim3(nblk), dim3(512), args, smem, 0));
            cudaEventRecord(b);
            cudaError_t e = cudaEventSynchronize(b);
            if (e != cudaSuccess) { printf("kernel falhou: %s\n", cudaGetErrorString(e)); exit(1); }
            int he; CK(cudaMemcpy(&he, err, 4, cudaMemcpyDeviceToHost));
            if (he) { printf("TIMEOUT/erro %d (engine %d)\n", he, engine); return -1; }
            float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms);
        }
        if (last && engine != E_NONE) {
            int lastl = (nl - 1);
            const Lv& L = g_lv[lastl]; last->resize(L.out);
            if (engine == E_BAR) CK(cudaMemcpy(last->data(), yf + (size_t)(lastl % NSLOT) * MAXOUT, (size_t)L.out * 4, cudaMemcpyDeviceToHost));
            else { std::vector<u64> t(L.out); CK(cudaMemcpy(t.data(), yl + (size_t)(lastl % NSLOT) * MAXOUT, (size_t)L.out * 8, cudaMemcpyDeviceToHost)); for (u32 i = 0; i < L.out; i++) { u32 w = (u32)t[i]; memcpy(&(*last)[i], &w, 4); } }
        }
        std::sort(ts.begin(), ts.end());
        return ts[0];
    };

    auto upload = [&]() { CK(cudaMemcpy(dlv, g_lv.data(), g_lv.size() * sizeof(Lv), cudaMemcpyHostToDevice)); };
    // ---- corretude contra referencia em double no host
    std::vector<u8> hp;
    auto reference = [&](std::vector<double>& out) {
        hp.resize(POOL); CK(cudaMemcpy(hp.data(), pool, POOL, cudaMemcpyDeviceToHost));
        std::vector<double> x(hx.begin(), hx.end()), y;
        for (size_t l = 0; l < g_lv.size(); l++) {
            const Lv& L = g_lv[l];
            if (l > 0) {  // glue sobre y anterior
                const Lv& P = g_lv[l - 1]; std::vector<double> nx(L.in);
                for (u32 i = 0; i < L.in; i++) {
                    if (L.glue == 0) nx[i] = y[i % P.out];
                    else { double g = y[2 * i], u = y[2 * i + 1]; nx[i] = g / (1 + exp(-g)) * u; }
                }
                x = nx;
            }
            y.assign(L.out, 0);
            for (u32 r = 0; r < L.out; r++) {
                double acc = 0;
                for (u32 c = 0; c < L.cpr; c++) {
                    const u8* w = hp.data() + L.woff + (u64)r * L.rstride + (u64)c * 16;
                    for (int k = 0; k < 4; k++) for (int b = 0; b < 4; b++) {
                        u8 by = w[4 * k + b]; int e0 = c * 32 + 8 * k + b, e1 = e0 + 4;
                        if (e0 < (int)L.in) acc += (double)((by & 15) - 8) * x[e0];
                        if (e1 < (int)L.in) acc += (double)((by >> 4) - 8) * x[e1];
                    }
                }
                double v = acc * L.sc; if (L.post) v = tanh(v); y[r] = v;
            }
        }
        out = y;
    };
    const char* modes = argc > 1 ? argv[1] : "all";
    // corretude
    {
        const char* nm[3] = {"X", "O", "L"};
        for (int k = 0; k < 3; k++) {
            build(nm[k], k == 2 ? 1 : 2);
            if (k == 2) { g_lv.resize(10); }  // so um pedaco da camada longa (10 niveis), para a referencia host nao demorar
            upload();
            std::vector<float> a, b; int nl = (int)g_lv.size();
            run(E_BAR, 0, nl, &a, 1); run(E_LL, 0, nl, &b, 1);
            std::vector<float> a2, b2; run(E_BAR, 1, nl, &a2, 1); run(E_LL, 1, nl, &b2, 1);
            std::vector<double> ref; reference(ref);
            // o ultimo nivel BAR/LL grava post=tanh na saida; ref idem
            double maxd = 0, maxbl = 0; size_t nbad = 0;
            for (size_t i = 0; i < ref.size(); i++) { maxd = std::max(maxd, fabs(a[i] - ref[i])); if (a[i] != b[i] || a[i] != a2[i] || a[i] != b2[i]) nbad++; }
            printf("corretude %s (%d niveis, %zu saidas): max|dev-ref| = %.3e, BAR/LL/LOOK divergentes bit a bit = %zu\n", nm[k], nl, ref.size(), maxd, nbad);
            (void)maxbl;
        }
    }
    // ---- tempo
    struct Cs { const char* n; int reps; };
    Cs cs[3] = {{"X", 50}, {"O", 50}, {"L", 40}};
    for (auto& c : cs) {
        build(c.n, c.reps); upload();
        int nl = (int)g_lv.size(); double MB = bytes_of(g_lv);
        double floor_ms = MB / 884e9 * 1e3;
        printf("\ncadeia %s: %d niveis, %.1f MiB de pesos, minimo a 884 GB/s = %.3f ms\n", c.n, nl, MB / 1048576, floor_ms);
        printf("  %-14s %9s %9s %8s %9s\n", "engine", "ms", "GB/s", "%884", "d(us)");
        double tn[2];
        for (int look = 0; look < 2; look++) {
            tn[look] = run(E_NONE, look, nl, nullptr, 5);
            printf("  %-14s %9.3f %9.1f %7.1f%%\n", look ? "none+look" : "none", tn[look], MB / (tn[look] * 1e-3) / 1e9, MB / (tn[look] * 1e-3) / 884e9 * 100);
        }
        for (int eng = 0; eng < 2; eng++) for (int look = 0; look < 2; look++) {
            double t = run(eng, look, nl, nullptr, 5);
            if (t < 0) continue;
            printf("  %-14s %9.3f %9.1f %7.1f%% %9.2f  (vs piso mesmo pipeline)\n", (std::string(eng ? "LL" : "BAR") + (look ? "+look" : "")).c_str(), t, MB / (t * 1e-3) / 1e9, MB / (t * 1e-3) / 884e9 * 100, (t - tn[look]) * 1e3 / (nl - 1));
        }
    }
    (void)modes;
    return 0;
}
