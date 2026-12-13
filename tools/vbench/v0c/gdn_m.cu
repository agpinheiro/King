// V0c: GDN de m passos (verificacao) com o estado S em registradores, e as estrategias de rollback. Microbench sintetico no
// layout do King (gdn.cu / s6.cu): S [32 h][128 col][128 i] f32, conv [8192][3], tudo entre as saidas das projecoes e o ssm_out.
//
// Por camada GDN: gdn_pre (conv curta + silu + l2norm de q/k + beta/decaimento das m colunas) -> gdn_delta (m passos da regra delta
// por coluna de S, S lido uma vez) -> gdn_post (rms_norm * silu(z)). Rollback, a verificacao aceita as colunas 0..a (a < m):
//   MODE 0  sem rollback: grava S depois da coluna m - 1 (so o piso de uma passagem)
//   MODE 1  "s6": grava S depois da coluna 0; gdn_commit_chain refaz a cadeia das colunas 1..a no commit (o desenho do s6_commit)
//   MODE 2  "lazy": o passo guarda delta_j (m x 128 por cabeca) e nao grava S; o commit entra no PROLOGO do passo seguinte
//           (S_a = cadeia de atualizacoes de posto 1 sobre o S lido), que grava S uma vez. Uma leitura e uma gravacao por rodada.
//   MODE 3  grava o S de cada coluna (m checkpoints); o rollback e escolher o checkpoint
//   MODE 4  como 2, mas o commit e um kernel proprio (gdn_apply: le S, aplica as atualizacoes de posto 1, grava)
// Uso: gdn_m [m=8] [camadas=30] [iters=20] [a=3] [check=1]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NCH 8192
#define NHD 32
#define D 128
#define SZ ((size_t)NHD * D * D)

__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }

// ---- conv + l2norm + beta/decaimento. wr: onde grava o estado da conv: 0 nao, 1 depois da coluna 0, 2 antes das colunas (depois do pendente), 3 depois da ultima
__global__ void __launch_bounds__(128) gdn_pre(const float* __restrict__ qkv, float* cst, const float* __restrict__ cw, const float* __restrict__ ba, const float* __restrict__ dtb,
                                               const float* __restrict__ ssa, float* __restrict__ cvq, float* __restrict__ bd,
                                               const float* __restrict__ pqkv, const int* __restrict__ prevA, int m, int wr) {
    __shared__ float red[4];
    const int b = blockIdx.x, c = threadIdx.x, ch = b * 128 + c;
    float3 w = make_float3(cst[ch * 3], cst[ch * 3 + 1], cst[ch * 3 + 2]);
    if (prevA) { const int a = prevA[0]; for (int j = 0; j <= a; j++) w = make_float3(w.y, w.z, pqkv[(size_t)j * 12288 + ch]); }   // commit lazy da conv
    const float4 k4 = *(const float4*)(cw + ch * 4);
    if (wr == 2) { cst[ch * 3] = w.x; cst[ch * 3 + 1] = w.y; cst[ch * 3 + 2] = w.z; }
    for (int j = 0; j < m; j++) {
        const float x = qkv[(size_t)j * 12288 + ch];
        float cc = silu(fmaf(k4.w, x, fmaf(k4.z, w.z, fmaf(k4.y, w.y, k4.x * w.x))));
        w = make_float3(w.y, w.z, x);
        if (b < 32) {
            float s = wsum(cc * cc);
            __syncthreads();
            if ((c & 31) == 0) red[c >> 5] = s;
            __syncthreads();
            cc *= rsqrtf(red[0] + red[1] + red[2] + red[3] + 1e-6f);
        }
        cvq[(size_t)j * NCH + ch] = cc;
        if (wr == 1 && j == 0) { cst[ch * 3] = w.x; cst[ch * 3 + 1] = w.y; cst[ch * 3 + 2] = w.z; }
    }
    if (wr == 3) { cst[ch * 3] = w.x; cst[ch * 3 + 1] = w.y; cst[ch * 3 + 2] = w.z; }
    if (b >= 32 && c < m) { const int h = b - 32;
        const float beta = sigm(ba[c * 64 + h]); const float a = ba[c * 64 + 32 + h] + dtb[h];
        bd[(c * NHD + h) * 2] = beta; bd[(c * NHD + h) * 2 + 1] = expf((a > 20.f ? a : log1pf(expf(a))) * ssa[h]); }
}
__global__ void gdn_conv_commit(const float* qkv, float* cst, int a) {   // MODE 1 / 4: estado da conv depois das colunas 1..a
    const int ch = blockIdx.x * 256 + threadIdx.x;
    float3 w = make_float3(cst[ch * 3], cst[ch * 3 + 1], cst[ch * 3 + 2]);
    for (int j = 1; j <= a; j++) w = make_float3(w.y, w.z, qkv[(size_t)j * 12288 + ch]);
    cst[ch * 3] = w.x; cst[ch * 3 + 1] = w.y; cst[ch * 3 + 2] = w.z;
}

// ---- S: um warp por coluna (a lane tem S[col][4 lane .. 4 lane + 3]); grade (8, 32 cabecas), bloco 128 = 4 warps x 4 colunas
// Atualizacao de posto 1 do passo j: S <- d S + k (x) delta, delta[col] = (v[col] - d (S k)[col]) beta. Pendente = os (k, d, delta) das colunas 0..a.
__device__ __forceinline__ float4 apply_pend(float4 s, const float* pcv, const float* pbd, const float* pdl, int h, int col, int lane, int a) {
    const int hk = h & 15;
    for (int j = 0; j <= a; j++) {
        const float4 k = *(const float4*)(pcv + (size_t)j * NCH + 2048 + hk * D + lane * 4);
        const float d = pbd[(j * NHD + h) * 2 + 1], dl = pdl[((size_t)j * NHD + h) * D + col];
        s.x = fmaf(k.x, dl, d * s.x); s.y = fmaf(k.y, dl, d * s.y); s.z = fmaf(k.z, dl, d * s.z); s.w = fmaf(k.w, dl, d * s.w);
    }
    return s;
}
template <int MODE>
__global__ void __launch_bounds__(128) gdn_delta(const float* __restrict__ cvq, const float* __restrict__ bd, float* S, float* Sck, float* __restrict__ o, float* __restrict__ dl,
                                                 const float* __restrict__ pcv, const float* __restrict__ pbd, const float* __restrict__ pdl, const int* __restrict__ prevA, int m) {
    __shared__ float4 kq[8][2][32];   // [coluna j][k,q][lane]
    const int h = blockIdx.y, hk = h & 15, t = threadIdx.x, w = t >> 5, lane = t & 31;
    for (int i = t; i < m * 64; i += 128) { const int j = i >> 6, r = i & 63; kq[j][r >> 5][r & 31] = *(const float4*)(cvq + (size_t)j * NCH + (r < 32 ? 2048 : 0) + hk * D + (r & 31) * 4); }
    __syncthreads();
    int a = -1; if (MODE == 2 && prevA) a = prevA[0];
    for (int cc = 0; cc < 4; cc++) {
        const int col = blockIdx.x * 16 + w * 4 + cc;
        float* sp = S + ((size_t)h * D + col) * D;
        float4 s = *((const float4*)sp + lane);
        if (MODE == 2) { s = apply_pend(s, pcv, pbd, pdl, h, col, lane, a); *((float4*)sp + lane) = s; }   // commit do rollback + base desta rodada
#pragma unroll 1
        for (int j = 0; j < m; j++) {
            const float4 k4 = kq[j][0][lane], q4 = kq[j][1][lane];
            const float beta = bd[(j * NHD + h) * 2], d = bd[(j * NHD + h) * 2 + 1], v = cvq[(size_t)j * NCH + 4096 + h * D + col];
            const float kv = wsum(dot4(s, k4)), dlt = fmaf(-d, kv, v) * beta;
            s.x = fmaf(k4.x, dlt, d * s.x); s.y = fmaf(k4.y, dlt, d * s.y); s.z = fmaf(k4.z, dlt, d * s.z); s.w = fmaf(k4.w, dlt, d * s.w);
            const float os = wsum(dot4(s, q4));
            if (lane == 0) { o[(size_t)j * 4096 + h * D + col] = os * 0.08838834764831845f; if (MODE == 2 || MODE == 4) dl[((size_t)j * NHD + h) * D + col] = dlt; }
            if (MODE == 1 && j == 0) *((float4*)sp + lane) = s;
            if (MODE == 3) *((float4*)(Sck + (size_t)j * SZ + ((size_t)h * D + col) * D) + lane) = s;
        }
        if (MODE == 0) *((float4*)sp + lane) = s;
    }
}
// commit do MODE 1 (o do s6_commit): refaz as colunas 1..a a partir do S depois da coluna 0
__global__ void __launch_bounds__(128) gdn_commit_chain(const float* __restrict__ cvq, const float* __restrict__ bd, float* S, int a) {
    __shared__ float4 kq[8][32];
    const int h = blockIdx.y, hk = h & 15, t = threadIdx.x, w = t >> 5, lane = t & 31;
    for (int i = t; i < 8 * 32; i += 128) { const int j = i >> 5; if (j >= 1 && j <= a) kq[j][i & 31] = *(const float4*)(cvq + (size_t)j * NCH + 2048 + hk * D + (i & 31) * 4); }
    __syncthreads();
    for (int cc = 0; cc < 4; cc++) {
        const int col = blockIdx.x * 16 + w * 4 + cc;
        float* sp = S + ((size_t)h * D + col) * D;
        float4 s = *((const float4*)sp + lane);
        for (int j = 1; j <= a; j++) {
            const float4 k4 = kq[j][lane]; const float beta = bd[(j * NHD + h) * 2], d = bd[(j * NHD + h) * 2 + 1], v = cvq[(size_t)j * NCH + 4096 + h * D + col];
            const float kv = wsum(dot4(s, k4)), dlt = fmaf(-d, kv, v) * beta;
            s.x = fmaf(k4.x, dlt, d * s.x); s.y = fmaf(k4.y, dlt, d * s.y); s.z = fmaf(k4.z, dlt, d * s.z); s.w = fmaf(k4.w, dlt, d * s.w);
        }
        *((float4*)sp + lane) = s;
    }
}
// commit do MODE 4: S <- atualizacoes de posto 1 das colunas 1..a (a coluna 0 ja esta aplicada? nao: aqui o passo nao gravou S, entao 0..a)
__global__ void __launch_bounds__(128) gdn_apply(const float* __restrict__ cvq, const float* __restrict__ bd, const float* __restrict__ dl, float* S, int a) {
    const int h = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31;
    for (int cc = 0; cc < 4; cc++) {
        const int col = blockIdx.x * 16 + w * 4 + cc;
        float* sp = S + ((size_t)h * D + col) * D;
        *((float4*)sp + lane) = apply_pend(*((const float4*)sp + lane), cvq, bd, dl, h, col, lane, a);
    }
}
__global__ void __launch_bounds__(128) gdn_post(const float* __restrict__ o, const float* __restrict__ qkvz, const float* __restrict__ nw, float* __restrict__ y) {
    __shared__ float red[4];
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float v = o[(size_t)j * 4096 + h * D + t];
    float s = wsum(v * v); if ((t & 31) == 0) red[t >> 5] = s; __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-6f);
    y[(size_t)j * 4096 + h * D + t] = v * r * nw[t] * sigm(qkvz[(size_t)j * 12288 + 8192 + h * D + t]);
}
__global__ void empty_k() {}
__global__ void fillr(float* p, size_t n, unsigned seed, float sc, float off) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned x = (unsigned)i * 2654435761u + seed; x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
        p[i] = off + sc * ((x & 0xffffff) / 16777215.f * 2.f - 1.f);
    }
}

struct Set { float *qkv, *ba, *cvq, *bd, *dl, *o, *y; };   // um conjunto de buffers de uma rodada
struct Wt { float *cst, *cw, *dtb, *ssa, *nw; };

int main(int argc, char** argv) {
    const int m = argc > 1 ? atoi(argv[1]) : 8, NL = argc > 2 ? atoi(argv[2]) : 30, iters = argc > 3 ? atoi(argv[3]) : 20, A = argc > 4 ? atoi(argv[4]) : 3, check = argc > 5 ? atoi(argv[5]) : 1;
    auto fl = [](size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); return p; };
    auto mkset = [&](unsigned sd) { Set s; s.qkv = fl((size_t)8 * 12288); s.ba = fl(8 * 64); s.cvq = fl((size_t)8 * NCH); s.bd = fl(8 * NHD * 2); s.dl = fl((size_t)8 * NHD * D); s.o = fl((size_t)8 * 4096); s.y = fl((size_t)8 * 4096);
        fillr<<<256, 256>>>(s.qkv, (size_t)8 * 12288, sd, 1.f, 0.f); fillr<<<4, 256>>>(s.ba, 8 * 64, sd + 1, 1.5f, 0.f); return s; };
    auto mkwt = [&](unsigned sd) { Wt w; w.cst = fl(NCH * 3); w.cw = fl(NCH * 4); w.dtb = fl(NHD); w.ssa = fl(NHD); w.nw = fl(D);
        fillr<<<32, 256>>>(w.cst, NCH * 3, sd, 1.f, 0.f); fillr<<<32, 256>>>(w.cw, NCH * 4, sd + 1, 0.4f, 0.1f); fillr<<<1, 32>>>(w.dtb, NHD, sd + 2, 0.5f, 0.f);
        fillr<<<1, 32>>>(w.ssa, NHD, sd + 3, 0.3f, -0.7f); fillr<<<1, 128>>>(w.nw, D, sd + 4, 0.2f, 1.f); return w; };
    // dados por camada: so S e conv sao por camada; os pesos pequenos e as entradas se repetem (o custo e o do S, 2 MiB por camada)
    std::vector<float*> S(NL); std::vector<Wt> W(NL);
    for (int l = 0; l < NL; l++) { S[l] = fl(SZ); fillr<<<512, 256>>>(S[l], SZ, 1000 + l, 0.5f, 0.f); W[l] = mkwt(77 + l); }
    Set A1 = mkset(11), B1 = mkset(23);
    float* Sck = fl(SZ * 8); float* Sref = fl(SZ); int* pA; CK(cudaMalloc(&pA, 4)); int a_h = A; CK(cudaMemcpy(pA, &a_h, 4, cudaMemcpyHostToDevice));
    int* pNone; CK(cudaMalloc(&pNone, 4)); a_h = -1; CK(cudaMemcpy(pNone, &a_h, 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const dim3 gd(8, NHD);
    // uma rodada de uma camada. pend = conjunto da rodada anterior (MODE 2), a = colunas aceitas - 1 do commit (MODE 1/4)
    auto round = [&](int mode, int l, const Set& cur, const Set* pend, int mm, int acommit, bool commit) {
        const bool lazy = mode == 2;
        gdn_pre<<<64, 128, 0, st>>>(cur.qkv, W[l].cst, W[l].cw, cur.ba, W[l].dtb, W[l].ssa, cur.cvq, cur.bd, pend ? pend->qkv : nullptr, lazy && pend ? pA : nullptr, mm,
                                    mode == 0 || mode == 3 ? 3 : mode == 2 ? 2 : 1);
        const float *pc = pend ? pend->cvq : nullptr, *pb = pend ? pend->bd : nullptr, *pd = pend ? pend->dl : nullptr; const int* pa = lazy && pend ? pA : nullptr;
        switch (mode) {
            case 0: gdn_delta<0><<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], Sck, cur.o, cur.dl, pc, pb, pd, pa, mm); break;
            case 1: gdn_delta<1><<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], Sck, cur.o, cur.dl, pc, pb, pd, pa, mm); break;
            case 2: gdn_delta<2><<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], Sck, cur.o, cur.dl, pc, pb, pd, pa, mm); break;
            case 3: gdn_delta<3><<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], Sck, cur.o, cur.dl, pc, pb, pd, pa, mm); break;
            case 4: gdn_delta<4><<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], Sck, cur.o, cur.dl, pc, pb, pd, pa, mm); break;
        }
        gdn_post<<<dim3(NHD, mm), 128, 0, st>>>(cur.o, cur.qkv, W[l].nw, cur.y);
        if (commit) {
            if (mode == 1) { gdn_commit_chain<<<gd, 128, 0, st>>>(cur.cvq, cur.bd, S[l], acommit); gdn_conv_commit<<<NCH / 256, 256, 0, st>>>(cur.qkv, W[l].cst, acommit); }
            if (mode == 4) { gdn_apply<<<gd, 128, 0, st>>>(cur.cvq, cur.bd, cur.dl, S[l], acommit); gdn_conv_commit<<<NCH / 256, 256, 0, st>>>(cur.qkv, W[l].cst, acommit); }
        }
    };
    if (check) {   // 2 rodadas de m colunas, aceitando a1 + 1 e a2 + 1 colunas; contra a cadeia coluna a coluna (m = 1)
        const int a1 = 2, a2 = 4; if (m <= a2) { printf("check precisa de m > 4\n"); return 1; }
        auto snap = [&](float* dst, int l) { CK(cudaMemcpy(dst, S[l], SZ * 4, cudaMemcpyDeviceToDevice)); };
        float *S0 = fl(SZ), *c0 = fl(NCH * 3); snap(S0, 0); CK(cudaMemcpy(c0, W[0].cst, NCH * 12, cudaMemcpyDeviceToDevice));
        auto restore = [&]() { CK(cudaMemcpy(S[0], S0, SZ * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(W[0].cst, c0, NCH * 12, cudaMemcpyDeviceToDevice)); };
        // referencia: passos m = 1 (MODE 0) sobre as colunas j das entradas (ponteiros deslocados)
        auto step = [&](const Set& s, int j) { Set t = s; t.qkv = s.qkv + (size_t)j * 12288; t.ba = s.ba + j * 64; t.cvq = s.cvq; t.bd = s.bd; t.o = s.o + (size_t)j * 4096; t.y = s.y + (size_t)j * 4096; round(0, 0, t, nullptr, 1, 0, false); };
        std::vector<float> y2ref((size_t)m * 4096), y1ref((size_t)m * 4096);
        Set R1 = mkset(11), R2 = mkset(23);   // iguais a A1 / B1 (mesma semente), saidas proprias
        for (int j = 0; j <= a1; j++) step(R1, j);
        CK(cudaStreamSynchronize(st));
        float *S1 = fl(SZ), *c1 = fl(NCH * 3); snap(S1, 0); CK(cudaMemcpy(c1, W[0].cst, NCH * 12, cudaMemcpyDeviceToDevice));
        for (int j = 0; j < m; j++) step(R2, j);
        CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(y2ref.data(), R2.y, y2ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(S[0], S1, SZ * 4, cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(W[0].cst, c1, NCH * 12, cudaMemcpyDeviceToDevice));
        for (int j = 0; j <= a2; j++) step(R2, j);
        CK(cudaStreamSynchronize(st)); snap(Sref, 0);
        std::vector<float> cref(NCH * 3); CK(cudaMemcpy(cref.data(), W[0].cst, NCH * 12, cudaMemcpyDeviceToHost));
        auto cmp = [&](const char* nm, const float* ya, float* Sx) {
            std::vector<float> y((size_t)m * 4096), s1(SZ), s2(SZ); CK(cudaMemcpy(y.data(), ya, y.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s1.data(), Sx, SZ * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s2.data(), Sref, SZ * 4, cudaMemcpyDeviceToHost));
            double ey = 0, es = 0, ry = 0, rs = 0; for (size_t i = 0; i < y.size(); i++) { ey = std::max(ey, (double)fabsf(y[i] - y2ref[i])); ry = std::max(ry, (double)fabsf(y2ref[i])); }
            for (size_t i = 0; i < SZ; i++) { es = std::max(es, (double)fabsf(s1[i] - s2[i])); rs = std::max(rs, (double)fabsf(s2[i])); }
            printf("check %-8s: y2 erro max %.3e (|y| max %.3f), S depois de 2 rodadas erro max %.3e (|S| max %.3f)\n", nm, ey, ry, es, rs);
        };
        // MODE 1: commit explicito entre as rodadas
        for (int mode : {1, 2, 4}) {
            restore();
            int h_ = a1; CK(cudaMemcpy(pA, &h_, 4, cudaMemcpyHostToDevice));
            round(mode, 0, A1, nullptr, m, a1, true);
            if (mode == 2) { round(2, 0, B1, &A1, m, 0, false); h_ = a2; CK(cudaMemcpy(pA, &h_, 4, cudaMemcpyHostToDevice));
                // fecha a rodada 2: commit lazy sozinho (gdn_apply com o pendente da rodada 2 + commit da conv)
                gdn_apply<<<gd, 128, 0, st>>>(B1.cvq, B1.bd, B1.dl, S[0], a2); gdn_conv_commit<<<NCH / 256, 256, 0, st>>>(B1.qkv, W[0].cst, a2); }
            else round(mode, 0, B1, nullptr, m, a2, true);
            CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
            cmp(mode == 1 ? "s6" : mode == 2 ? "lazy" : "apply", B1.y, S[0]);
        }
        // conv: o estado depois das 2 rodadas, comparado so no ultimo modo executado (apply) -> mesma logica de commit do s6
        std::vector<float> cc(NCH * 3); CK(cudaMemcpy(cc.data(), W[0].cst, NCH * 12, cudaMemcpyDeviceToHost)); double ec = 0; for (int i = 0; i < NCH * 3; i++) ec = std::max(ec, (double)fabsf(cc[i] - cref[i]));
        printf("check conv (apply): erro max do estado %.3e\n", ec);
        restore();
    }
    // ---- tempo: grafo de NL camadas
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timeg = [&](int mode, int mm, int acommit, bool commit, bool onlydelta) {
        cudaGraph_t gr; cudaGraphExec_t ex; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int l = 0; l < NL; l++) {
            if (onlydelta) {
                const float* pc = B1.cvq; 
                if (mode == 0) gdn_delta<0><<<gd, 128, 0, st>>>(A1.cvq, A1.bd, S[l], Sck, A1.o, A1.dl, pc, B1.bd, B1.dl, nullptr, mm);
            } else round(mode, l, A1, mode == 2 ? &B1 : nullptr, mm, acommit, commit);
        }
        CK(cudaStreamEndCapture(st, &gr)); CK(cudaGraphInstantiate(&ex, gr, 0));
        for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());
        std::vector<float> ts;
        for (int i = 0; i < iters; i++) { cudaEventRecord(e0, st); CK(cudaGraphLaunch(ex, st)); cudaEventRecord(e1, st); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms); }
        std::sort(ts.begin(), ts.end()); cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
        return (double)ts[ts.size() / 2];   // ms por passo (NL camadas)
    };
    printf("TABELA gdn m=%d camadas=%d (ms no passo; us por camada = ms*1000/%d)\n", m, NL, NL);
    printf("  T=1 (m=1, MODE 0)            : %.4f ms  %.2f us/camada\n", timeg(0, 1, 0, false, false), timeg(0, 1, 0, false, false) * 1000 / NL);
    printf("  MODE 0 sem rollback m=%d      : %.4f ms  %.2f us/camada\n", m, timeg(0, m, 0, false, false), timeg(0, m, 0, false, false) * 1000 / NL);
    for (int a : {0, 1, 3, 7}) if (a < m) {
        const double t1 = timeg(1, m, a, true, false), t4 = timeg(4, m, a, true, false);
        printf("  a=%d  MODE 1 (s6: grava col 0 + commit em cadeia): %.4f ms | MODE 4 (posto 1 + gdn_apply): %.4f ms\n", a, t1, t4);
    }
    printf("  MODE 2 lazy (sem commit proprio, vale para qualquer a): %.4f ms  %.2f us/camada\n", timeg(2, m, 0, false, false), timeg(2, m, 0, false, false) * 1000 / NL);
    printf("  MODE 3 grava os m checkpoints: %.4f ms  %.2f us/camada\n", timeg(3, m, 0, false, false), timeg(3, m, 0, false, false) * 1000 / NL);
    return 0;
}
