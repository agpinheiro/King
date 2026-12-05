// (F4b, rodada 4) Megakernel de decode com outro modelo de sincronizacao: 1 bloco por SM, 16 warps, TODOS leem pesos
// (ld.global.nc, sem anel, sem produtor/consumidor); estagios = niveis de dependencia, uma barreira de grade entre eles.
//  - o byte-range de cada estagio e dividido IGUALMENTE entre os 82x16 warps (granularidade de tile, atravessa matrizes);
//  - lookahead: antes de chegar na barreira do estagio s, cada warp ja pediu a sua fatia do s+1 (registradores) e deu
//    prefetch.global.L2 (evict_last) nas fatias de s+2.. dentro de um orcamento de bytes;
//  - experts: ponteiros so depois do top-k (calculado redundante em cada bloco apos a barreira); o resto do estagio vem antes.
// Esta versao tem a conta STUBADA (xor dos bytes lidos): mede so o que a sincronizacao e o streaming custam.
#include <stdint.h>
typedef unsigned long long u64;
typedef unsigned int u32;

#define NSEG 12
#define RING 8
#define LOADAHEAD 6
#define NREG 16
#define TIMEOUT_CYC 700000000ll  // ~0.4 s: deadlock vira erro, nao TDR
// sonda A2 (f4-probe): NOFENCE = arrive/espera relaxed (sem release/acquire, incorreto, so o limite); CTRL = o warp 0 nao le pesos
// (a thread que faz o arrive nao tem carga pendente); CPA = lookahead por cp.async para smem em vez de registradores;
// LATE = o lookahead sai DEPOIS do arrive (durante a espera da barreira), nao antes.
enum { M_NOSTREAM = 1, M_NOX = 2, M_NOLOOK = 4, M_TL = 8, M_LDG = 16, M_NOEVL = 32, M_NOBAR = 64, M_NOFENCE = 128, M_CTRL = 256, M_CPA = 512, M_LATE = 1024, M_CPA2 = 2048 };  // CPA2: lookahead cp.async de DOIS niveis (s+1 e s+2 em voo), 2 buffers por warp
#define LACH 4  // chunks de 512 B por warp no lookahead cp.async (smem: 16 x LACH x 512 B apos o WS)
enum { SF_TOPK = 1 };

struct Seg { u64 ptr; u32 tiles, tb, pool_eb, pool_rs; int j; u32 wr; };  // 32 B; pool_eb != 0: ptr += ids[j] % pool_rs * pool_eb
struct Stage { u32 nseg, flags; u64 bytes; u64 pad[2]; Seg seg[NSEG]; };  // 416 B = 26 x uint4
static_assert(sizeof(Seg) == 32 && sizeof(Stage) == 416, "layout");

struct Cfg4 {
    const Stage* st; int nst, mode; unsigned epoch; int pfr, pfb, xr, pad;
    u32* ctr; int* err; u64* tl; float* y;
};
struct WS { u64 base[NSEG]; u32 o0[NSEG], o1[NSEG]; int n, pad[3]; };

__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ u32 ld_rlx(const u32* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rlx(u32* p) { asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src)); }
__device__ __forceinline__ void pf_l2(const void* p, bool last) {
    if (last) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
    else asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
__device__ __forceinline__ u64 gt() { u64 g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); return g; }

// fatia do warp g (de nw) no estagio D -> w. `full`: resolve os ponteiros dos experts com ids.
// Aritmetica de 32 bits (estagio < 4 GB): divisao de 64 bits custava ~1 us por chamada. Os limites vem de uma funcao
// monotona de g com f(0)=0, f(nw)=bytes; a mesma para o fim de g e o inicio de g+1, entao as fatias particionam o estagio.
__device__ __forceinline__ u32 cutb(u32 bytes, int g, int nw) {
    if (g <= 0) return 0;
    if (g >= nw) return bytes;
    return min(bytes, (u32)((float)bytes * ((float)g * (1.f / (float)nw))));
}
__device__ __forceinline__ void plan(const Stage& D, int g, int nw, WS* w, const int* ids, bool full) {
    const int lane = threadIdx.x & 31;
    const u32 B = (u32)D.bytes, lo = cutb(B, g, nw), hi = cutb(B, g + 1, nw);
    if (lane < NSEG) {
        u64 b = 0; u32 o0 = 0, o1 = 0;
        if (lane < D.nseg) {
            u32 c0 = 0;
            for (int m = 0; m < lane; m++) c0 += D.seg[m].tiles * D.seg[m].tb;
            const Seg& S = D.seg[lane];
            const u32 tb = S.tb, tl = S.tiles;
            u32 t0 = lo > c0 ? (lo - c0 + tb - 1) / tb : 0, t1 = hi > c0 ? (hi - c0 + tb - 1) / tb : 0;
            t0 = min(t0, tl); t1 = min(t1, tl);
            o0 = t0 * tb; o1 = t1 * tb;
            if (S.pool_eb == 0) b = S.ptr; else if (full) b = S.ptr + (u64)(ids[S.j] % S.pool_rs) * S.pool_eb;
        }
        w->base[lane] = b; w->o0[lane] = o0; w->o1[lane] = o1;
    }
    if (lane == 0) w->n = D.nseg;
    __syncwarp();
}

struct Cur { int m; u32 off; };
__device__ __forceinline__ Cur cur0(const WS* w) { Cur c; c.m = 0; c.off = w->n ? w->o0[0] : 0; return c; }

// completa R[nb..NREG) com os proximos chunks de 512 B da fatia; devolve quantos ha em R
template <bool NC>
__device__ __forceinline__ int fill(uint4* R, int nb, const WS* w, Cur& cu, int lane) {
    int m = cu.m; u32 off = cu.off; bool alive = true;
#pragma unroll
    for (int c = 0; c < NREG; c++) {
        if (c < nb) continue;
        while (alive && m < w->n && off >= w->o1[m]) { ++m; if (m < w->n) off = w->o0[m]; }
        if (alive && m < w->n && w->base[m]) {
            const u32 o = off + lane * 16;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (o + 16 <= w->o1[m]) { const uint4* p = (const uint4*)(w->base[m] + o); v = NC ? __ldcs(p) : __ldg(p); }
            R[c] = v; nb = c + 1; off += 512;
        } else alive = false;
    }
    cu.m = m; cu.off = off;
    return nb;
}

// lookahead por cp.async: pede ate LACH chunks da fatia para a smem do warp; devolve a mascara (por lane) dos chunks pedidos
__device__ __forceinline__ u32 fill_cpa(unsigned char* la, const WS* w, Cur& cu, int lane) {
    int m = cu.m; u32 off = cu.off, msk = 0; bool alive = true;
#pragma unroll
    for (int c = 0; c < LACH; c++) {
        while (alive && m < w->n && off >= w->o1[m]) { ++m; if (m < w->n) off = w->o0[m]; }
        if (alive && m < w->n && w->base[m]) {
            const u32 o = off + lane * 16;
            if (o + 16 <= w->o1[m]) { cp16(la + c * 512 + lane * 16, (const void*)(w->base[m] + o)); msk |= 1u << c; }
            off += 512;
        } else alive = false;
    }
    cu.m = m; cu.off = off;
    asm volatile("cp.async.commit_group;");
    return msk;
}

__device__ __forceinline__ bool err_set(const Cfg4& C) { return *(volatile int*)C.err != 0; }

extern "C" __global__ void __launch_bounds__(512, 1) mk4_run(Cfg4 C) {
    extern __shared__ __align__(16) unsigned char smem[];
    Stage* ring = (Stage*)smem;
    WS* wsc = (WS*)(smem + RING * sizeof(Stage)) + (threadIdx.x >> 5);
    WS* wsp = wsc + 16;
    int* ids = (int*)(smem + RING * sizeof(Stage) + 32 * sizeof(WS));
    const int ctrl = (C.mode & M_CTRL) ? 1 : 0;  // warp 0 so sincroniza
    unsigned char* la = smem + RING * sizeof(Stage) + 32 * sizeof(WS) + 64 + (threadIdx.x >> 5) * (2 * LACH * 512);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nblk = gridDim.x, nw = nblk * (16 - ctrl), g = ctrl ? (wid ? (wid - 1) * gridDim.x + blockIdx.x : nw) : wid * gridDim.x + blockIdx.x;  // fatias vizinhas em SMs diferentes: estagios pequenos usam todas as SMs
    const int nst = C.nst, mode = C.mode;
    const u32 base_t = (C.epoch - 1) * (u32)nst * nblk;
    for (int i = tid; i < LOADAHEAD * 26; i += 512) if (i / 26 < nst) ((uint4*)ring)[i] = ((const uint4*)(C.st + i / 26))[i % 26];
    __syncthreads();

    uint4 R[NREG];
    Cur cu = cur0(wsc);
    int nb = 0;
    u32 acc = 0;
    int pfq = 2;  // proximo estagio ainda sem prefetch L2
    const bool cpa2 = mode & M_CPA2, nostream = mode & M_NOSTREAM, cpa = (mode & M_CPA) || cpa2, late = mode & M_LATE, nofence = mode & M_NOFENCE;
    u32 lmsk = 0, qmsk[2] = {0, 0};
    Cur qcu[2];
    qcu[0] = qcu[1] = cu;
    plan(ring[0], g, nw, wsc, ids, false); cu = cur0(wsc);
    if (cpa2 && !nostream) {  // prologo: grupos dos estagios 0 e 1
        qcu[0] = cu; qmsk[0] = fill_cpa(la, wsc, qcu[0], lane);
        if (nst > 1) { plan(ring[1], g, nw, wsp, ids, false); qcu[1] = cur0(wsp); qmsk[1] = fill_cpa(la + LACH * 512, wsp, qcu[1], lane); }
        else asm volatile("cp.async.commit_group;");
    } else
    if (!nostream && !(mode & M_NOLOOK)) { if (cpa) lmsk = fill_cpa(la, wsc, cu, lane); else nb = (mode & M_LDG) ? fill<false>(R, 0, wsc, cu, lane) : fill<true>(R, 0, wsc, cu, lane); }

    for (int s = 0; s < nst; s++) {
        const Stage& D = ring[s % RING];
        const float* yp = C.y + ((s - 1) & 1) * 16384;
        float* yc = C.y + (s & 1) * 16384;
        uint4 dv = make_uint4(0, 0, 0, 0);
        if (wid == 0 && lane < 26 && s + LOADAHEAD < nst) dv = ((const uint4*)(C.st + s + LOADAHEAD))[lane];
        // x do estagio (stub): le o y do estagio anterior na L2; xr leituras dependentes
        if (!(mode & M_NOX) && s > 0) {
            float a = 0.f;
            const int xf4 = (int)(D.pad[0] >> 2);
            for (int r = 0; r < C.xr; r++) {
                const int o = (a < -1e30f) ? 1 : 0;
#pragma unroll 5
                for (int i = tid; i < xf4; i += 512) { const float4 v = __ldcg((const float4*)yp + i + o); a += v.x + v.y + v.z + v.w; }
            }
            acc ^= __float_as_uint(a);
        }
        if (D.flags & SF_TOPK) {
            if (wid == 0) {  // top-8 de 256 logits, redundante em cada bloco
                float v[8]; int bi[8];
#pragma unroll
                for (int i = 0; i < 8; i++) { v[i] = __ldcg(yp + lane * 8 + i); bi[i] = lane * 8 + i; }
                for (int r = 0; r < 8; r++) {
                    float bv = v[0]; int bx = bi[0], bk = 0;
#pragma unroll
                    for (int i = 1; i < 8; i++) if (v[i] > bv) { bv = v[i]; bx = bi[i]; bk = i; }
                    float mv = bv; int mi = bx;
                    for (int o = 16; o; o >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffffu, mv, o); int oi = __shfl_xor_sync(0xffffffffu, mi, o);
                        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                    }
                    if (lane == 0) ids[r] = mi;
                    if (mi == bx && bv == mv) {
#pragma unroll
                        for (int i = 0; i < 8; i++) if (i == bk) v[i] = -3e38f; }
                }
            }
            __syncthreads();
            if (!nostream) plan(D, g, nw, wsc, ids, true);
        }
        if (!nostream) {
            if (cpa2) {
                plan(ring[s % RING], g, nw, wsc, ids, false); cu = qcu[s & 1]; nb = 0;
                asm volatile("cp.async.wait_group 1;" ::: "memory");  // restam em voo so os chunks de s+1
                __syncwarp();
                const unsigned char* lb = la + (s & 1) * (LACH * 512);
#pragma unroll
                for (int c = 0; c < LACH; c++) if (qmsk[s & 1] >> c & 1) { const uint4 v = *(const uint4*)(lb + c * 512 + lane * 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
                __syncwarp();
            } else if (cpa) {  // chunks do lookahead: espera so aqui, depois da barreira
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncwarp();
#pragma unroll
                for (int c = 0; c < LACH; c++) if (lmsk >> c & 1) { const uint4 v = *(const uint4*)(la + c * 512 + lane * 16); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
                lmsk = 0;
            }
            for (;;) {
                nb = (mode & M_LDG) ? fill<false>(R, nb, wsc, cu, lane) : fill<true>(R, nb, wsc, cu, lane);
                if (nb == 0) break;
#pragma unroll
                for (int c = 0; c < NREG; c++) if (c < nb) acc ^= R[c].x ^ R[c].y ^ R[c].z ^ R[c].w;
                nb = 0;
            }
            // write-back do estado (tarefa GDN): mesmo trafego de escrita, sem dados reais
            for (int m = 0; m < (int)D.nseg; m++) {
                if (!D.seg[m].wr) continue;
                for (u32 o = wsc->o0[m] + lane * 16; o + 16 <= wsc->o1[m]; o += 512) *(uint4*)(wsc->base[m] + o) = make_uint4(acc, acc, acc, acc);
            }
        }
        const u32 sx = __reduce_xor_sync(0xffffffffu, acc);
        if (lane == 0) yc[g & 8191] = (float)(sx & 0xffff) * 1e-3f - 30.f;
        auto look = [&]() {
        if (cpa2) {
            if (!nostream && s + 2 < nst) {  // grupo do estagio s+2 no buffer que o estagio s acabou de consumir
                plan(ring[(s + 2) % RING], g, nw, wsp, ids, false);
                qcu[s & 1] = cur0(wsp);
                qmsk[s & 1] = fill_cpa(la + (s & 1) * (LACH * 512), wsp, qcu[s & 1], lane);
            } else asm volatile("cp.async.commit_group;");
        } else
        if (!nostream && s + 1 < nst) {
            plan(ring[(s + 1) % RING], g, nw, wsc, ids, false);
            cu = cur0(wsc);
            nb = 0;
            if (!(mode & M_NOLOOK)) { if (cpa) lmsk = fill_cpa(la, wsc, cu, lane); else nb = (mode & M_LDG) ? fill<false>(R, 0, wsc, cu, lane) : fill<true>(R, 0, wsc, cu, lane); }
            // prefetch L2 de s+2.. dentro do orcamento de bytes
            if (pfq < s + 2) pfq = s + 2;
            u64 cum = 0;
            for (int q = s + 2; q < pfq && q < nst; q++) cum += ring[q % RING].bytes;
            while (pfq < nst && pfq <= s + 1 + C.pfr && cum + ring[pfq % RING].bytes <= (u64)C.pfb) {
                const Stage& Q = ring[pfq % RING];
                plan(Q, g, nw, wsp, ids, false);
                for (int m = 0; m < wsp->n; m++) {
                    if (!wsp->base[m]) continue;
                    for (u32 o = wsp->o0[m] + lane * 128; o < wsp->o1[m]; o += 4096) pf_l2((const void*)(wsp->base[m] + o), !(mode & M_NOEVL));
                }
                cum += Q.bytes; pfq++;
            }
        }
        };
        if (!late) look();
        if (wid == 0 && lane < 26 && s + LOADAHEAD < nst) ((uint4*)&ring[(s + LOADAHEAD) % RING])[lane] = dv;
        __syncthreads();
        if (tid == 0 && !(mode & M_NOBAR)) {
            if (mode & M_TL) C.tl[((long long)blockIdx.x * nst + s) * 2] = gt();
            if (nofence) red_rlx(C.ctr); else red_rel(C.ctr);
        }
        if (late) look();  // o lookahead sai com o arrive ja feito: a espera da barreira cobre a latencia das cargas
        if (tid == 0 && !(mode & M_NOBAR)) {
            const u32 target = base_t + (u32)(s + 1) * nblk;
            const long long t0 = clock64();
            while ((int)((nofence ? ld_rlx(C.ctr) : ld_acq(C.ctr)) - target) < 0) {
                if (err_set(C)) break;
                if (clock64() - t0 > TIMEOUT_CYC) { atomicCAS(C.err, 0, 1000 + s); C.err[1] = blockIdx.x; break; }
            }
            if (mode & M_TL) C.tl[((long long)blockIdx.x * nst + s) * 2 + 1] = gt();
        }
        __syncthreads();
        if (err_set(C)) return;
    }
    if (acc == 0x9e3779b9u) C.err[5] = 1;
}
