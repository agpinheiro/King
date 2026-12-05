// (F4, prototipo) Megakernel de decode: 1 bloco por SM, UM lancamento por token.
//
// Papeis por bloco (warps): CW consumidoras | PW produtoras | 1 auxiliar.
//  - produtoras: seguem a agenda estatica (lista de tarefas x estagios) e puxam bytes de peso/estado para um anel de
//    estagios em smem (cp.async + mbarrier). Nunca esperam ativacao; so esperam slot livre e, nos experts, os ids do top-k.
//  - consumidoras: por tarefa esperam so os contadores de dependencia (flags globais, sem barreira global), preparam x
//    na smem (prologo redundante por SM, le so L2), consomem os estagios que lhes cabem e sinalizam a tarefa.
//  - auxiliar: top-k do roteador (calculado no SM, ids ficam em smem para as produtoras) e lookahead de prefetch no L2.
// Tarefa = GEMV (fatia de estagios de uma matriz repacked, gemv_fast.cuh), recorrencia GDN (estado f32 2 MiB entra pelo
// anel), atencao curta (KV f16 entra pelo anel) ou TOPK (so a auxiliar). Estagio = <= 9216 B contiguos.
#include "gemv_fast.cuh"
typedef unsigned long long u64;

#define SLOT 9216
#define MAXNS 16
#define XGS 24576
#define TIMEOUT_CYC 700000000ll  // ~0.4 s: deadlock vira erro, nao TDR

enum { K_GEMV = 0, K_GDN = 1, K_ATTN = 2, K_TOPK = 3 };
enum { P_LOAD = 0, P_HCN, P_HCN_C1, P_HCN_C2, P_PRE, P_SILU, P_GDNOUT, P_SWIGLU };
enum { FL_EXPERT = 1, FL_STORE = 2, FL_ARGMAX = 4, FL_STORETOPK = 8, FL_XP = 16 };
enum { M_NODEPS = 1, M_NOPRO = 2, M_NOCOMP = 4, M_DBG = 8, M_EXPPF_OFF = 16, M_L2ONLY = 32, M_NOPF_NEXT = 64, M_PROF = 128, M_NOSTREAM = 256, M_XOLD = 512, M_XGEN = 1024, M_TL = 2048, M_SELF = 4096, M_PSLEEP = 8192, M_XSTG = 16384 };

// Espelhado em mk.rs::Task (repr(C), 192 B).
struct Task {
    int kind, ty, pro, i8;
    int dep[3], topk_task;
    int rows, cols, tpj, n;
    int tpm, nmat, nstages, nx;
    int flags, rot, need, tb;
    float scale;
    int xwords, pool_rs, pool_eb;
    u64 w, y;
    u64 p[10];
};
static_assert(sizeof(Task) == 192, "Task layout");

#define TLN 640
struct Cfg {
    int cw, pw, ns, mode, poll, l2_ahead, t_lo, t_hi, xbytes, t_only;  // t_only >= 0: so essa tarefa corre (as de t_lo..t_only-1 so servem ao TOPK)
    unsigned epoch;
    const Task* tasks;
    u32* done;       // contadores por tarefa, stride 32 u32 (128 B)
    int* err;        // != 0: abortou (timeout)
    unsigned long long* best;  // [2]: argmax do token (epoch&1)
    const int* listen;         // [tarefa*4+i]: tarefas GEMV cujo x e montado quando esta termina (-1 = fim)
    unsigned char* xg;         // x pronto por tarefa (layout da smem), stride XGS
    unsigned long long* tl;    // linha do tempo (M_TL): [sm][TLN tarefas][16] globaltimer ns
};

struct Hdr {
    u64 full[MAXNS], empty[MAXNS];
    volatile int ready, started, consumed;
    volatile int xrun[4];
    volatile int issued[MAXNS];  // fases de `full` ja disparadas por slot (ordena os produtores: test_wait.parity so vale em ordem)
    int ids[8];
    float tw[8];
    float stats[64];
    unsigned long long* tlp;  // M_TL: log (ou nulo) e linha corrente, para as sub-etapas de run_x
    int tlrow;
};
static_assert(sizeof(Hdr) <= 1024, "Hdr");
__device__ __forceinline__ void tlh(Hdr* h, int e) {
    if (h->tlp) { unsigned long long g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); h->tlp[((long long)blockIdx.x * TLN + h->tlrow) * 32 + e] = g; }
}

// linha do tempo: 1 store de 8 B por evento por SM (M_TL). Eventos: 0 pedido do 1o cp.async, 1 1o tile chegou, 2 comeca a esperar, 3 x visto pronto,
// 4 prologo feito, 5 estagios feitos, 6 release feito, 7 listeners feitos, 8 ultimo a chegar (na linha da dependente), 9 run_x inicio, 10 run_x fim (flag), 11 fim do pos-tarefa
__device__ __forceinline__ void tls(const Cfg& C, int t, int e) {
    if (C.mode & M_TL) { unsigned long long g; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g)); C.tl[((long long)blockIdx.x * TLN + t) * 32 + e] = g; }
}

// ---------------- primitivas ----------------
__device__ __forceinline__ u32 ld_acq(const u32* p) { u32 v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(u32* p) { asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory"); }
__device__ __forceinline__ void mb_init(u64* b, u32 n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(u64* b) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; }" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void cp_arrive(u64* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ bool mb_try(u64* b, u32 parity) {
    u32 ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    return ok;
}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__device__ __forceinline__ void cbar(int cw) { asm volatile("bar.sync 1, %0;" :: "r"(cw * 32) : "memory"); }
__device__ __forceinline__ bool is_bad(const Cfg& C) { return *(volatile int*)C.err != 0; }
__device__ __forceinline__ void fail(const Cfg& C, int code, int info = 0) {
    if (atomicCAS(C.err, 0, code) == 0) { C.err[1] = blockIdx.x; C.err[2] = threadIdx.x >> 5; C.err[3] = info; }
}

#define DBGW(a, b, c) do { if ((C.mode & M_DBG) && lane == 0 && *(volatile int*)C.err == 0) { volatile int* d_ = C.err + 16 + (blockIdx.x * 16 + (threadIdx.x >> 5)) * 4; d_[0] = (a); d_[1] = (b); d_[2] = (c); } } while (0)
// espera done[t] >= target (acquire); false se abortou/timeout
__device__ bool wait_done(const Cfg& C, int t, u32 target) {
    const u32* p = C.done + (long long)t * 32;
    long long t0 = clock64();
    unsigned ns = 32;
    while (ld_acq(p) < target) {
        if (is_bad(C)) return false;
        if (clock64() - t0 > TIMEOUT_CYC) { fail(C, 1000 + t); return false; }
        if (C.poll) { __nanosleep(ns); if (ns < 256) ns <<= 1; }
    }
    return true;
}
__device__ __forceinline__ u32 atom_add_acqrel(u32* p) { u32 o; asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(o) : "l"(p) : "memory"); return o; }
__device__ bool wait_done_at(const Cfg& C, const u32* p, u32 target, int t) {
    long long t0 = clock64();
    while (ld_acq(p) < target) {
        if (is_bad(C)) return false;
        if (clock64() - t0 > TIMEOUT_CYC) { fail(C, 1000 + t); return false; }
        if (C.poll) __nanosleep(64);
    }
    return true;
}
__device__ bool mb_wait(const Cfg& C, u64* b, u32 parity, int code, int info = 0) {
    if (mb_try(b, parity)) return true;
    long long t0 = clock64();
    for (int it = 0;; it++) {
        if (mb_try(b, parity)) return true;
        if (C.mode & M_PSLEEP) __nanosleep(40);
        if ((it & 63) == 63) {
            if (is_bad(C)) return false;
            if (clock64() - t0 > TIMEOUT_CYC) { fail(C, code, info); return false; }
        }
    }
}
__device__ bool smem_ge(const Cfg& C, volatile int* p, int target, int code) {
    long long t0 = clock64();
    for (int it = 0; *p < target; it++) {
        if (C.mode & M_PSLEEP) __nanosleep(40);
        if ((it & 63) == 63) {
            if (is_bad(C)) return false;
            if (clock64() - t0 > TIMEOUT_CYC) { fail(C, code); return false; }
        }
    }
    return true;
}

__device__ __forceinline__ float ldf(u64 p, int i) { return __ldcg((const float*)p + i); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }

// faixa de estagios [s0,s1) da tarefa para o SM `sm` (espelhado em mk.rs::stage_range)
__device__ __forceinline__ void stage_range(const Task& T, int sm, int nsm, int& s0, int& s1) {
    int v = (sm - T.rot + nsm) % nsm;
    if (T.kind == K_ATTN) { s0 = v < 16 ? 4 * v : 0; s1 = v < 16 ? 4 * v + 4 : 0; return; }
    int N = T.nstages, b = N / nsm, r = N % nsm;
    s0 = v * b + min(v, r);
    s1 = s0 + b + (v < r ? 1 : 0);
}

// origem global e tamanho do estagio g
__device__ __forceinline__ const u8* stage_src(const Task& T, int g, const volatile int* ids, int& nbytes) {
    if (T.kind == K_GDN) { nbytes = 8192; return (const u8*)T.w + (long long)g * 8192; }
    if (T.kind == K_ATTN) { nbytes = 8192; return (const u8*)T.w + (long long)((g >> 2) >> 3) * 32768 + (g & 3) * 8192; }
    int gt0 = g * T.n;
    int tiles = min(T.n, T.nmat * T.tpm - gt0);
    nbytes = tiles * T.tb;
    if (T.flags & FL_EXPERT) {
        int j = gt0 / T.tpm, lt = gt0 - j * T.tpm;
        int slot = ids[j] % T.pool_rs;
        return (const u8*)T.w + (long long)slot * T.pool_eb + (long long)lt * T.tb;
    }
    return (const u8*)T.w + (long long)gt0 * T.tb;
}

// ---------------- prologo: x na smem ----------------
// R(s,e) = o residuo (por stream s=e/2048, e%2048) conforme o modo
struct Pv { u64 p0, p1, p2, p3, p4; };  // ponteiros da tarefa em registradores: ler T.p[] apos cada store generico forcava recarga da pilha
__device__ __forceinline__ Pv mkpv(const Task& T) { Pv v; v.p0 = T.p[0]; v.p1 = T.p[1]; v.p2 = T.p[2]; v.p3 = T.p[3]; v.p4 = T.p[4]; return v; }

template <int PRO> __device__ __forceinline__ float rval(const Pv& T, const float* zs, int i) {
    int s = i >> 11, e = i & 2047;
    float r = ldf(T.p0, i);
    if (PRO == P_HCN_C1) r += ldf(T.p2, e) * 2.f * sigm(ldf(T.p3, s));
    if (PRO == P_HCN_C2) r += zs[e] * 2.f * sigm(ldf(T.p3, s));
    return r;
}

// estatisticas (ssq por stream / por head) e, no C2, z = moe do roteador. Termina com barreira.
__device__ void pre_pass(const Task& T, Hdr* h, float* zs, int tid, int cwid, int cw, int lane, bool zonly = false) {
    float* ss = h->stats + 16;
    if (tid < 32) ss[tid] = 0.f;
    if (tid == 0) h->stats[8] = 0.f;
    const int nthr = cw * 32;
    const Pv pv = mkpv(T);
    long long k0 = clock64();
    cbar(cw);
    long long k1 = clock64();
    if (T.pro == P_HCN_C2) {
        float a = 0.f;
#pragma unroll
        for (int e = tid; e < 2048; e += nthr) a += ldf(T.p[6], e) * ldf(T.p[7], e);
        a = wsum(a);
        if (lane == 0) atomicAdd(&h->stats[8], a);
        cbar(cw);
        const float sg = sigm(h->stats[8]);
        const float* tw = (const float*)T.p[8] + 8;
        float w[8];
        for (int j = 0; j < 8; j++) w[j] = __ldcg(tw + j);
#pragma unroll 2
        for (int e = tid; e < 2048; e += nthr) {
            float z = sg * ldf(T.p[5], e);
            for (int j = 0; j < 8; j++) z += w[j] * ldf(pv.p2, j * 2048 + e);
            zs[e] = z;
        }
        cbar(cw);
    }
    if (zonly) return;
    if (T.pro == P_HCN || T.pro == P_HCN_C1 || T.pro == P_HCN_C2 || T.pro == P_PRE) {
        const int rot = blockIdx.x;  // cada SM comeca num ponto diferente (as 82 SMs leem o mesmo x)
        for (int uu = cwid; uu < 16; uu += cw) {  // 4 streams x 4 pedacos de 512
            const int u = (uu + rot) & 15;
            float a = 0.f;
#define PRE_LOOP(EXPR) _Pragma("unroll") for (int k = 0; k < 16; k++) { int i = u * 512 + ((k + rot) & 15) * 32 + lane; float r = (EXPR); a += r * r; }
            if (T.pro == P_HCN || T.pro == P_PRE) { PRE_LOOP(ldf(pv.p0, i)) }
            else if (T.pro == P_HCN_C1) { PRE_LOOP((rval<P_HCN_C1>(pv, zs, i))) }
            else { PRE_LOOP((rval<P_HCN_C2>(pv, zs, i))) }
#undef PRE_LOOP
            a = wsum(a);
            if (lane == 0) atomicAdd(&ss[u >> 2], a);
        }
        if (tid == 0) ((volatile int*)h->stats)[57] = (int)(clock64() - k1);
    } else if (T.pro == P_GDNOUT) {
        for (int hd = cwid; hd < 32; hd += cw) {
            float a = 0.f;
            for (int k = 0; k < 4; k++) { float o = ldf(pv.p0, hd * 128 + k * 32 + lane); a += o * o; }
            a = wsum(a);
            if (lane == 0) ss[hd] = a;
        }
    }
    long long k2 = clock64();
    cbar(cw);
    if (tid == 0) { ((volatile int*)h->stats)[56] = (int)(k1 - k0); ((volatile int*)h->stats)[58] = (int)(clock64() - k2); }
}

template <int PRO> __device__ __forceinline__ float pro_elem(const Pv& T, const float* ss, const float* zs, int j, int e, float& raw) {
    switch (PRO) {
    case P_LOAD: return ldf(T.p0, e);
    case P_HCN: return ldf(T.p0, e) * rsqrtf(ss[e >> 11] * (1.f / 2048.f) + 1e-6f) * ldf(T.p1, e);
    case P_HCN_C1:
    case P_HCN_C2: {
        float r = rval<PRO>(T, zs, e);
        raw = r;
        return r * rsqrtf(ss[e >> 11] * (1.f / 2048.f) + 1e-6f) * ldf(T.p1, e);
    }
    case P_PRE: {
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
            int i = s * 2048 + e;
            a += ldf(T.p0, i) * rsqrtf(ss[s] * (1.f / 2048.f) + 1e-6f) * ldf(T.p1, i) * sigm(ldf(T.p2, i));
        }
        a *= 0.25f;
        raw = a;
        return a;
    }
    case P_SILU: { float a = ldf(T.p0, e); return a * sigm(a); }
    case P_GDNOUT: return ldf(T.p0, e) * rsqrtf(ss[e >> 7] * (1.f / 128.f) + 1e-6f) * ldf(T.p2, e & 127) * sigm(ldf(T.p1, e));
    default: {  // P_SWIGLU: x_j[e] = silu(gate_j[e]) * up_j[e]
        const u64 gu = T.p0 + (u64)j * 1024 * 4;
        float g = ldf(gu, e), u = ldf(gu, 512 + e);
        return g * sigm(g) * u;
    }
    }
}

template <int TY, bool I8, int PRO>
__device__ __forceinline__ void xprep_p(const Task& T, const float* ss, const float* zs, float* xs, int cwid, int cw, int lane, bool wr, float* dbg) {
    typedef F<TY> Fm;
    constexpr bool KQ = TY == 12 || TY == 13;
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    const int cols = T.cols, U = cols / Fm::UEL, nx = T.nx, xwd = T.xwords;
    const Pv pv = mkpv(T);
    float* const out4 = (float*)T.p[4];
    for (int j = 0; j < nx; j++) {
        float* xv = xs + (long long)j * xwd;
        float* xsum = I8 ? xv + (U * (Fm::UEL + XPAD) + 3) / 4 : xv + U * (Fm::UEL + Fm::PAD);
        // UN blocos de 32 por vez: todas as leituras globais saem antes da conta (a latencia de L2 dominava o prologo)
        constexpr int UN = 4;
        const int nsbt = cols / 32, rotsb = (blockIdx.x * 7) % nsbt;
        for (int sb0 = cwid; sb0 < nsbt; sb0 += cw * UN) {
            float v[UN], rw[UN];
#pragma unroll
            for (int u = 0; u < UN; u++) {
                const int sb = (sb0 + u * cw + rotsb) % nsbt;
                rw[u] = 0.f;
                v[u] = sb0 + u * cw < nsbt ? pro_elem<PRO>(pv, ss, zs, j, sb * 32 + lane, rw[u]) : 0.f;
            }
#pragma unroll
            for (int u = 0; u < UN; u++) {
                if (sb0 + u * cw >= nsbt) break;
                const int sb = (sb0 + u * cw + rotsb) % nsbt;
                const int e = sb * 32 + lane;
                float x = v[u];
                if (PRO == P_HCN_C1 || PRO == P_HCN_C2 || PRO == P_PRE) { if (wr) out4[e] = rw[u]; }
                if (dbg) dbg[j * cols + e] = x;
                if (I8) {
                    float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(x))));
                    float d = am / 127.f, id = d ? 1.f / d : 0.f;
                    int q = (int)roundf(x * id);
                    int qs = __reduce_add_sync(0xffffffffu, q);
                    ((signed char*)xv)[(e / Fm::UEL) * (Fm::UEL + XPAD) + e % Fm::UEL] = (signed char)q;
                    if (lane == 0) { int uq = sb / NSB, ib = sb % NSB; xsum[uq * DS + 2 * ib] = d; xsum[uq * DS + 2 * ib + 1] = d * (float)qs; }
                } else {
                    xv[(e / Fm::UEL) * (Fm::UEL + Fm::PAD) + e % Fm::UEL] = x;
                    if (KQ) {
                        for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
                        if (lane == 0) xsum[sb] = x;
                    }
                }
            }
        }
    }
}

// ---------------- consumo de um estagio GEMV ----------------
template <bool G> __device__ __forceinline__ uint4 ld16(const uint4* p) { if (G) return __ldcg(p); return *p; }

template <int TY, bool I8, bool G>
__device__ __forceinline__ void gemv_stage(const Task& T, int g, const u8* sl, const float* xs, int lane, bool argmax, u64& bk) {
    typedef F<TY> Fm;
    constexpr int TL = Fm::TL, NW = Fm::NCH * 4, TB = 32 * (Fm::NCH * 16 + TL);
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    const int U = T.cols / Fm::UEL;
    const int tpj = U >= 32 ? U / 32 : 1, rpj = U >= 32 ? 1 : 32 / U, span = U >= 32 ? 32 : U;
    const int tiles = min(T.n, T.nmat * T.tpm - g * T.n);
    float* y = (float*)T.y;
    float acc = 0.f;
    for (int t = 0; t < tiles; t++) {
        const int gt = g * T.n + t;
        const int j = T.nmat > 1 ? gt / T.tpm : 0;
        const int lt = gt - j * T.tpm;
        const float* xv = xs + (long long)(T.nx > 1 ? j : 0) * T.xwords;
        const float* xsum = I8 ? xv + (U * (Fm::UEL + XPAD) + 3) / 4 : xv + U * (Fm::UEL + Fm::PAD);
        const u8* tp0 = sl + t * TB;
        u32 c[NW], t0 = 0, t1 = 0;
#pragma unroll
        for (int k = 0; k < Fm::NCH; k++) {
            uint4 v = ld16<G>((const uint4*)tp0 + k * 32 + lane);
            c[4 * k] = v.x; c[4 * k + 1] = v.y; c[4 * k + 2] = v.z; c[4 * k + 3] = v.w;
        }
        const u8* tp = tp0 + Fm::NCH * 512;
        if (TL == 2) t0 = G ? __ldcg((const unsigned short*)tp + lane) : ((const unsigned short*)tp)[lane];
        if (TL == 4) t0 = G ? __ldcg((const u32*)tp + lane) : ((const u32*)tp)[lane];
        if (TL == 8) { uint2 v = G ? __ldcg((const uint2*)tp + lane) : ((const uint2*)tp)[lane]; t0 = v.x; t1 = v.y; }
        const int it = lt % tpj;
        const int uu = U >= 32 ? it * 32 + lane : lane % U;
        if (I8) acc += unit_dot8<TY>(c, t0, t1, (const int*)((const char*)xv + uu * (Fm::UEL + XPAD)), xsum + uu * DS);
        else acc += unit_dot<TY>(c, t0, t1, xv + uu * (Fm::UEL + Fm::PAD), xsum + uu * (Fm::UEL / 32));
        if (it == tpj - 1) {
            for (int o = span / 2; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            const int job = lt / tpj;
            const int row = job * rpj + (U >= 32 ? 0 : lane / U);
            if (lane % span == 0 && row < T.rows) {
                float val = acc * T.scale;
                y[(long long)j * T.rows + row] = val;
                if (argmax) {
                    u32 b = __float_as_uint(val);
                    b ^= (b >> 31) ? 0xFFFFFFFFu : 0x80000000u;
                    u64 key = ((u64)b << 32) | (0xFFFFFFFFu - (u32)row);
                    bk = max(bk, key);
                }
            }
            acc = 0.f;
        }
    }
}

template <bool G>
__device__ __forceinline__ void gemv_dispatch(const Task& T, int g, const u8* sl, const float* xs, int lane, bool argmax, u64& bk) {
    switch (T.ty * 2 + T.i8) {
    case 0: gemv_stage<0, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 16: gemv_stage<8, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 17: gemv_stage<8, true, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 24: gemv_stage<12, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 25: gemv_stage<12, true, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 26: gemv_stage<13, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 27: gemv_stage<13, true, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 28: gemv_stage<14, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 29: gemv_stage<14, true, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 46: gemv_stage<23, false, G>(T, g, sl, xs, lane, argmax, bk); break;
    case 47: gemv_stage<23, true, G>(T, g, sl, xs, lane, argmax, bk); break;
    }
}

template <int TY, bool I8>
__device__ __forceinline__ void xprep(const Task& T, const float* ss, const float* zs, float* xs, int cwid, int cw, int lane, bool wr, float* dbg) {
    switch (T.pro) {  // um laco por modo de prologo: sem ramo no corpo desenrolado, as leituras globais saem juntas
    case P_HCN: xprep_p<TY, I8, P_HCN>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_HCN_C1: xprep_p<TY, I8, P_HCN_C1>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_HCN_C2: xprep_p<TY, I8, P_HCN_C2>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_PRE: xprep_p<TY, I8, P_PRE>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_SILU: xprep_p<TY, I8, P_SILU>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_GDNOUT: xprep_p<TY, I8, P_GDNOUT>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case P_SWIGLU: xprep_p<TY, I8, P_SWIGLU>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    default: xprep_p<TY, I8, P_LOAD>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    }
}

__device__ __forceinline__ void xprep_dispatch(const Task& T, const float* ss, const float* zs, float* xs, int cwid, int cw, int lane, bool wr, float* dbg) {
    switch (T.ty * 2 + T.i8) {
    case 0: xprep<0, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 16: xprep<8, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 17: xprep<8, true>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 24: xprep<12, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 25: xprep<12, true>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 26: xprep<13, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 27: xprep<13, true>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 28: xprep<14, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 29: xprep<14, true>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 46: xprep<23, false>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    case 47: xprep<23, true>(T, ss, zs, xs, cwid, cw, lane, wr, dbg); break;
    }
}

// ---------------- GDN: prologo (conv+silu+l2norm de q,k do(s) head(s) tocado(s), v das colunas do SM) e estagio ----------------
// p0 qkvz[12288], p1 ba[64], p2 conv w [ch*4+k], p3/p4 conv state (ch*3+k) par/impar, p5 dt_bias, p6 ssm_a. w = S, y = o[4096].
// smem: qn[2][128] | kn[2][128] | vv[64] | hb[2][2]
__device__ void gdn_pro(const Task& T, float* xb, unsigned epoch, int s0, int s1, int tid, int cwid, int cw, int lane) {
    const int f0 = 16 * s0, f1 = 16 * s1, hA = f0 >> 7, nh = ((f1 - 1) >> 7) - hA + 1;
    float* qn = xb; float* kn = xb + 256; float* vv = xb + 512; float* hb = xb + 576;
    const float* cin = (const float*)((epoch & 1) ? T.p[4] : T.p[3]);
    float* cout = (float*)((epoch & 1) ? T.p[3] : T.p[4]);
    const float* cw_ = (const float*)T.p[2];
    auto conv = [&](int ch, float cur) {
        float x0 = __ldcg(cin + ch * 3), x1 = __ldcg(cin + ch * 3 + 1), x2 = __ldcg(cin + ch * 3 + 2);
        float4 w = __ldcg((const float4*)cw_ + ch);
        cout[ch * 3] = x1; cout[ch * 3 + 1] = x2; cout[ch * 3 + 2] = cur;
        float z = w.x * x0 + w.y * x1 + w.z * x2 + w.w * cur;
        return z * sigm(z);
    };
    for (int item = cwid; item < nh * 2; item += cw) {
        int hi = item >> 1, which = item & 1, hk = (hA + hi) & 15;
        int base = which * 2048 + hk * 128;
        float v[4], ssq = 0.f;
        for (int i = 0; i < 4; i++) { int ch = base + lane * 4 + i; v[i] = conv(ch, ldf(T.p[0], ch)); ssq += v[i] * v[i]; }
        ssq = wsum(ssq);
        float inv = rsqrtf(ssq + 1e-6f);
        float* dst = (which ? kn : qn) + hi * 128 + lane * 4;
        for (int i = 0; i < 4; i++) dst[i] = v[i] * inv;
    }
    for (int i = tid; i < f1 - f0; i += cw * 32) { int ch = 4096 + f0 + i; vv[i] = conv(ch, ldf(T.p[0], ch)); }
    if (tid < nh) {
        int hd = hA + tid;
        float beta = sigm(ldf(T.p[1], hd)), x = ldf(T.p[1], 32 + hd) + ldf(T.p[5], hd);
        float sp = x > 20.f ? x : log1pf(expf(x));
        hb[tid * 2] = beta; hb[tid * 2 + 1] = expf(sp * ldf(T.p[6], hd));
    }
}

__device__ __forceinline__ void gdn_stage(const Task& T, int g, int f0, const u8* sl, const float* xb, int lane) {
    const float* qn = xb; const float* kn = xb + 256; const float* vv = xb + 512; const float* hb = xb + 576;
    const int hA = f0 >> 7;
    float* o = (float*)T.y;
    for (int c = 0; c < 16; c++) {
        const int f = g * 16 + c, hi = (f >> 7) - hA;
        float4 s = *((const float4*)(sl + c * 512) + lane);
        float4 k = *((const float4*)(kn + hi * 128) + lane), q = *((const float4*)(qn + hi * 128) + lane);
        float kv = wsum(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w);
        float d = hb[hi * 2 + 1], delta = (vv[f - f0] - d * kv) * hb[hi * 2];
        s.x = d * s.x + k.x * delta; s.y = d * s.y + k.y * delta; s.z = d * s.z + k.z * delta; s.w = d * s.w + k.w * delta;
        __stcg((float4*)((u8*)T.w + (long long)f * 512) + lane, s);
        float r = wsum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
        if (lane == 0) o[f] = r * 0.08838834764831845f;
    }
}

// ---------------- Atencao curta: 1 head de q por SM (v<16); KV f16 [kvh][K|V][32 pos][256] vem pelo anel (K0,K1,V0,V1) ----------------
// p0 q[8192] (por head: 256 q | 256 gate), p1 k[512], p2 v[512]. smem: qs[256] | gt[256] | kc[256] | vc[256] | sc[48]
__device__ void attn_pro(const Task& T, float* xb, int hq, int tid, int cw) {
    const int kvh = hq >> 3;
    for (int i = tid; i < 256; i += cw * 32) {
        xb[i] = ldf(T.p[0], hq * 512 + i);
        xb[256 + i] = ldf(T.p[0], hq * 512 + 256 + i);
        xb[512 + i] = ldf(T.p[1], kvh * 256 + i);
        xb[768 + i] = ldf(T.p[2], kvh * 256 + i);
    }
}
__device__ __forceinline__ void attn_stage(const Task& T, int g, const u8* sl, float* xb, int lane, float* av) {
    const int i = g & 3, hq = g >> 2;
    float* sc = xb + 1024;
    const float* qs = xb;
    if (i < 2) {
        for (int p = 0; p < 16; p++) {
            uint4 v = *((const uint4*)(sl + p * 512) + lane);
            const __half2* hh = (const __half2*)&v;
            float a = 0.f;
            for (int k = 0; k < 4; k++) { float2 f = __half22float2(hh[k]); a += f.x * qs[lane * 8 + 2 * k] + f.y * qs[lane * 8 + 2 * k + 1]; }
            a = wsum(a) * 0.0625f;
            if (lane == 0) sc[i * 16 + p] = a;
        }
        if (i == 1) {
            __syncwarp();
            float a = 0.f;
            for (int k = 0; k < 8; k++) a += xb[512 + lane * 8 + k] * qs[lane * 8 + k];
            a = wsum(a) * 0.0625f;
            if (lane == 0) sc[32] = a;
            __syncwarp();
            float m = -1e30f;
            for (int k = lane; k < 33; k += 32) m = fmaxf(m, sc[k]);
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float e0 = lane < 33 ? expf(sc[lane] - m) : 0.f, e1 = lane == 0 ? expf(sc[32] - m) : 0.f;
            float sum = wsum(e0 + (lane == 0 ? e1 : 0.f));
            __syncwarp();
            if (lane < 32) sc[lane] = e0 / sum;
            if (lane == 0) sc[32] = e1 / sum;
            __syncwarp();
        }
    } else {
        for (int p = 0; p < 16; p++) {
            uint4 v = *((const uint4*)(sl + p * 512) + lane);
            const __half2* hh = (const __half2*)&v;
            float w = sc[(i - 2) * 16 + p];
            for (int k = 0; k < 4; k++) { float2 f = __half22float2(hh[k]); av[2 * k] += w * f.x; av[2 * k + 1] += w * f.y; }
        }
        if (i == 3) {
            float w = sc[32];
            for (int k = 0; k < 8; k++) {
                float o = av[k] + w * xb[768 + lane * 8 + k];
                ((float*)T.y)[hq * 256 + lane * 8 + k] = o * sigm(xb[256 + lane * 8 + k]);
            }
        }
    }
}

// ---------------- top-k (auxiliar): softmax dos 256 logits, 8 maiores (desempate: menor indice), pesos renormalizados ----------------
__device__ void do_topk(const Task& T, Hdr* h, int lane) {
    float v[8];
    for (int i = 0; i < 8; i++) v[i] = ldf(T.p[0], lane + 32 * i);
    float m = v[0];
    for (int i = 1; i < 8; i++) m = fmaxf(m, v[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
    for (int i = 0; i < 8; i++) sum += expf(v[i] - m);
    sum = wsum(sum);
    unsigned taken = 0;
    float ptop[8], tot = 0.f;
    int ids[8];
    for (int k = 0; k < 8; k++) {
        float bv = -3e38f; int bi = 1 << 30;
        for (int i = 0; i < 8; i++) if (!(taken >> i & 1) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        ids[k] = bi; ptop[k] = expf(bv - m) / sum; tot += ptop[k];
    }
    if (lane < 8) { h->ids[lane] = ids[lane]; h->tw[lane] = ptop[lane] / tot; }
    __syncwarp();
    __threadfence_block();
}


// x de uma tarefa montado por UM SM (nx == 1). Duas passadas em pedacos de CH sub-blocos: a 1a so acumula a soma de quadrados
// (os valores nao sobrevivem a passada: nada vai para a pilha, que com a L1 quase toda cedida a smem custava ~0,6 us por reload),
// a 2a rele (L2) e normaliza/quantiza. amax/soma int8 por redux.sync.
template <int PRO> struct XL { static constexpr int NS = PRO == P_PRE ? 4 : 1; static constexpr int CH = PRO == P_PRE ? 2 : 8; static constexpr bool RED = PRO == P_PRE || PRO == P_HCN || PRO == P_HCN_C1 || PRO == P_HCN_C2; };

template <int PRO>
__device__ __forceinline__ void xload(const Pv& pv, const float* zs, int e, float (&o0)[XL<PRO>::NS], float (&o1)[XL<PRO>::NS], float (&o2)[XL<PRO>::NS]) {
    if (PRO == P_PRE) {
#pragma unroll
        for (int q = 0; q < 4; q++) { o0[q] = ldf(pv.p0, q * 2048 + e); o1[q] = ldf(pv.p1, q * 2048 + e); o2[q] = ldf(pv.p2, q * 2048 + e); }
    } else if (PRO == P_HCN || PRO == P_HCN_C1 || PRO == P_HCN_C2) {
        float r = ldf(pv.p0, e);
        if (PRO == P_HCN_C1) r += ldf(pv.p2, e & 2047) * 2.f * sigm(ldf(pv.p3, e >> 11));
        if (PRO == P_HCN_C2) r += zs[e & 2047] * 2.f * sigm(ldf(pv.p3, e >> 11));
        o0[0] = r; o1[0] = ldf(pv.p1, e);
    } else o0[0] = ldf(pv.p0, e);
}

template <int TY, bool I8, int PRO>
__device__ void xfast_p(const Task& T, Hdr* h, float* zs, float* xs, int cwid, int cw, int lane, bool wr, int tid) {
    typedef F<TY> Fm;
    constexpr bool KQ = TY == 12 || TY == 13;
    constexpr int XPAD = I8 ? 16 : Fm::PAD * 4;
    constexpr int NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1;
    constexpr int DS = 2 * NSB + 1;
    constexpr int UN = PRO == P_PRE ? 8 : (PRO == P_HCN || PRO == P_HCN_C1 || PRO == P_HCN_C2) ? 32 : 8;
    constexpr int NS = XL<PRO>::NS, CH = XL<PRO>::CH;
    const int cols = T.cols, nsbt = cols / 32;
    const Pv pv = mkpv(T);
    float* const out4 = (float*)T.p[4];
    float* ss = h->stats + 16;
    float* xsum = I8 ? xs + ((cols / Fm::UEL) * (Fm::UEL + XPAD) + 3) / 4 : xs + (cols / Fm::UEL) * (Fm::UEL + Fm::PAD);
    if (XL<PRO>::RED) {
        float acc[4] = {0, 0, 0, 0};
#pragma unroll 1
        for (int c = 0; c < UN; c += CH) {
            float o0[CH][NS], o1[CH][NS], o2[CH][NS];
#pragma unroll
            for (int j = 0; j < CH; j++) {
                const int sb = cwid + (c + j) * cw;
                if (sb < nsbt) xload<PRO>(pv, zs, sb * 32 + lane, o0[j], o1[j], o2[j]);
            }
#pragma unroll
            for (int j = 0; j < CH; j++) {
                const int sb = cwid + (c + j) * cw;
                if (sb < nsbt) {
                    const int st = (sb * 32 + lane) >> 11;
#pragma unroll
                    for (int q = 0; q < 4; q++) acc[q] += PRO == P_PRE ? o0[j][q] * o0[j][q] : (q == st ? o0[j][0] * o0[j][0] : 0.f);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++) { const float a = wsum(acc[q]); if (lane == 0) atomicAdd(&ss[q], a); }
        cbar(cw);
        if (tid == 0) tlh(h, 13);
    }
#pragma unroll 1
    for (int c = 0; c < UN; c += CH) {
        float o0[CH][NS], o1[CH][NS], o2[CH][NS];
#pragma unroll
        for (int j = 0; j < CH; j++) {
            const int sb = cwid + (c + j) * cw;
            if (sb < nsbt) xload<PRO>(pv, zs, sb * 32 + lane, o0[j], o1[j], o2[j]);
        }
#pragma unroll
        for (int j = 0; j < CH; j++) {
            const int sb = cwid + (c + j) * cw;
            if (sb < nsbt) {
                const int e = sb * 32 + lane;
                float x, raw = 0.f;
                if (PRO == P_PRE) {
                    float a = 0.f;
#pragma unroll
                    for (int q = 0; q < 4; q++) a += o0[j][q] * rsqrtf(ss[q] * (1.f / 2048.f) + 1e-6f) * o1[j][q] * sigm(o2[j][q]);
                    x = a * 0.25f; raw = x;
                } else if (PRO == P_HCN || PRO == P_HCN_C1 || PRO == P_HCN_C2) {
                    x = o0[j][0] * rsqrtf(ss[e >> 11] * (1.f / 2048.f) + 1e-6f) * o1[j][0]; raw = o0[j][0];
                } else x = PRO == P_SILU ? o0[j][0] * sigm(o0[j][0]) : o0[j][0];
                if (wr && (PRO == P_HCN_C1 || PRO == P_HCN_C2 || PRO == P_PRE)) out4[e] = raw;
                if (I8) {
                    float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(x))));
                    float d = am / 127.f, id = d ? 1.f / d : 0.f;
                    int q = (int)roundf(x * id);
                    int qs = __reduce_add_sync(0xffffffffu, q);
                    ((signed char*)xs)[(e / Fm::UEL) * (Fm::UEL + XPAD) + e % Fm::UEL] = (signed char)q;
                    if (lane == 0) { int uq = sb / NSB, ib = sb % NSB; xsum[uq * DS + 2 * ib] = d; xsum[uq * DS + 2 * ib + 1] = d * (float)qs; }
                } else {
                    xs[(e / Fm::UEL) * (Fm::UEL + Fm::PAD) + e % Fm::UEL] = x;
                    if (KQ) {
                        float t = x;
                        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
                        if (lane == 0) xsum[sb] = t;
                    }
                }
            }
        }
    }
}

// Mistura HC (4 streams x 2048 = 8192) em int8, 256 threads: cada thread 8 float4 (coalescidos), tudo emitido de uma vez; soma de quadrados por
// stream por warp + atomico de smem; 1 so cbar; amax/soma por bloco de 32 = 8 threads vizinhas (3 shuffles); saidas em palavras de 4 int8.
template <int TY, int PRO>
__device__ void xhc(const Task& T, Hdr* h, const float* zs, float* xs, int cw, int lane, bool wr, int tid) {
    typedef F<TY> Fm;
    constexpr int XPAD = 16, NSB = Fm::UEL / 32 > 0 ? Fm::UEL / 32 : 1, DS = 2 * NSB + 1;
    const Pv pv = mkpv(T);
    float* const out4 = (float*)T.p[4];
    float* ss = h->stats + 16;
    float* xsum = xs + ((8192 / Fm::UEL) * (Fm::UEL + XPAD) + 3) / 4;
    float4 r[8], w[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { const int e = (j * 256 + tid) * 4; r[j] = __ldcg((const float4*)((const float*)pv.p0 + e)); w[j] = __ldcg((const float4*)((const float*)pv.p1 + e)); }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int e = (j * 256 + tid) * 4;
        if (PRO == P_HCN_C1 || PRO == P_HCN_C2) {
            float4 q;
            if (PRO == P_HCN_C1) q = __ldcg((const float4*)((const float*)pv.p2 + (e & 2047)));
            else q = *(const float4*)(zs + (e & 2047));
            const float g = 2.f * sigm(ldf(pv.p3, j >> 1));
            r[j].x += q.x * g; r[j].y += q.y * g; r[j].z += q.z * g; r[j].w += q.w * g;
            if (wr) ((float4*)out4)[e >> 2] = r[j];
        }
    }
    float acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j >> 1] += r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
#pragma unroll
    for (int q = 0; q < 4; q++) { const float a = wsum(acc[q]); if (lane == 0) atomicAdd(&ss[q], a); }
    cbar(cw);
    if (tid == 0) tlh(h, 13);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int e = (j * 256 + tid) * 4;
        const float rs = rsqrtf(ss[j >> 1] * (1.f / 2048.f) + 1e-6f);
        const float v0 = r[j].x * rs * w[j].x, v1 = r[j].y * rs * w[j].y, v2 = r[j].z * rs * w[j].z, v3 = r[j].w * rs * w[j].w;
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1)); am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2)); am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const float d = am / 127.f, id = d ? 1.f / d : 0.f;
        const int q0 = (int)roundf(v0 * id), q1 = (int)roundf(v1 * id), q2 = (int)roundf(v2 * id), q3 = (int)roundf(v3 * id);
        int qs = q0 + q1 + q2 + q3;
        qs += __shfl_xor_sync(0xffffffffu, qs, 1); qs += __shfl_xor_sync(0xffffffffu, qs, 2); qs += __shfl_xor_sync(0xffffffffu, qs, 4);
        const unsigned pk = (unsigned)(q0 & 255) | (unsigned)(q1 & 255) << 8 | (unsigned)(q2 & 255) << 16 | (unsigned)(q3 & 255) << 24;
        *(unsigned*)((signed char*)xs + (e / Fm::UEL) * (Fm::UEL + XPAD) + e % Fm::UEL) = pk;
        if ((tid & 7) == 0) { const int sb = e >> 5, uq = sb / NSB, ib = sb % NSB; xsum[uq * DS + 2 * ib] = d; xsum[uq * DS + 2 * ib + 1] = d * (float)qs; }
    }
}

template <int TY, bool I8>
__device__ __forceinline__ bool xfast(const Task& T, Hdr* h, float* zs, float* xs, int cwid, int cw, int lane, bool wr, int tid) {
    const int nsbt = T.cols / 32;
    switch (T.pro) {
    case P_HCN: if constexpr (I8) if (cw == 8 && T.cols == 8192) { xhc<TY, P_HCN>(T, h, zs, xs, cw, lane, wr, tid); return true; }
        if (nsbt > 32 * cw) return false; xfast_p<TY, I8, P_HCN>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    case P_HCN_C1: if constexpr (I8) if (cw == 8 && T.cols == 8192) { xhc<TY, P_HCN_C1>(T, h, zs, xs, cw, lane, wr, tid); return true; }
        if (nsbt > 32 * cw) return false; xfast_p<TY, I8, P_HCN_C1>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    case P_HCN_C2: if constexpr (I8) if (cw == 8 && T.cols == 8192) { xhc<TY, P_HCN_C2>(T, h, zs, xs, cw, lane, wr, tid); return true; }
        if (nsbt > 32 * cw) return false; xfast_p<TY, I8, P_HCN_C2>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    case P_PRE: if (nsbt > 8 * cw) return false; xfast_p<TY, I8, P_PRE>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    case P_SILU: if (nsbt > 8 * cw) return false; xfast_p<TY, I8, P_SILU>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    case P_LOAD: if (nsbt > 8 * cw) return false; xfast_p<TY, I8, P_LOAD>(T, h, zs, xs, cwid, cw, lane, wr, tid); return true;
    default: return false;
    }
}

__device__ bool xfast_dispatch(const Task& T, Hdr* h, float* zs, float* xs, int cwid, int cw, int lane, bool wr, int tid) {
    if (T.nx != 1) return false;
    switch (T.ty * 2 + T.i8) {
    case 0: return xfast<0, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 16: return xfast<8, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 17: return xfast<8, true>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 24: return xfast<12, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 25: return xfast<12, true>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 26: return xfast<13, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 27: return xfast<13, true>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 28: return xfast<14, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 29: return xfast<14, true>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 46: return xfast<23, false>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    case 47: return xfast<23, true>(T, h, zs, xs, cwid, cw, lane, wr, tid);
    }
    return false;
}

// monta o x da tarefa L (GEMV) a partir das saidas das dependencias e publica em C.xg (layout da smem)
__device__ void run_x(const Cfg& C, Hdr* h, int L, float* zs, int tid, int wid, int cw, int lane) {
    const Task TL = C.tasks[L];
    float* xs = (float*)(C.xg + (long long)L * XGS);
    if (tid == 0) h->tlrow = L;
    if (!(C.mode & M_XGEN)) {
        if (tid < 32) h->stats[16 + tid] = 0.f;
        if (TL.pro == P_HCN_C2) pre_pass(TL, h, zs, tid, wid, cw, lane, true);  // so o z do roteador
        else cbar(cw);
        if (tid == 0) { tlh(h, 12); float v0 = ldf(TL.p[0], 0); asm volatile("" :: "f"(v0) : "memory"); tlh(h, 17); }
        // x montado na smem (xb esta livre: os estagios desta SM ja acabaram) e publicado de uma vez em rajadas de 16 B
        float* xl = (C.mode & M_XSTG) ? zs - (C.xbytes / 4 - 2048) : xs;
        if (xfast_dispatch(TL, h, zs, xl, wid, cw, lane, TL.flags & FL_STORE, tid)) {
            if (tid == 0) tlh(h, 16);
            cbar(cw);
            if (C.mode & M_XSTG) {
                const uint4* sx = (const uint4*)xl; uint4* gx = (uint4*)xs;
                for (int i = tid; i < TL.xwords / 4; i += cw * 32) __stcg(gx + i, sx[i]);
                cbar(cw);
            }
            if (tid == 0) { tlh(h, 14); __threadfence(); tlh(h, 18); red_rel(C.done + (long long)L * 32 + 2); }
            return;
        }
    }
    pre_pass(TL, h, zs, tid, wid, cw, lane);
    if (tid == 0) tlh(h, 15);
    xprep_dispatch(TL, h->stats + 16, zs, xs, wid, cw, lane, TL.flags & FL_STORE, nullptr);
    cbar(cw);
    if (tid == 0) tlh(h, 14);
    if (tid == 0) { __threadfence(); red_rel(C.done + (long long)L * 32 + 2); }
}

// ---------------- papeis ----------------
__device__ void consumer(const Cfg& C, Hdr* h, float* xb, u8* ring, int wid, int lane, int sm, int nsm) {
    const int cw = C.cw, tid = threadIdx.x, ns = C.ns;
    const bool nodeps = C.mode & M_NODEPS, nopro = C.mode & M_NOPRO, nocomp = C.mode & M_NOCOMP, l2only = C.mode & M_L2ONLY;
    float* zs = xb + (C.xbytes / 4) - 2048;  // z do C2 no fim da regiao de x
    long q0 = 0;
    for (int t = C.t_lo; t < C.t_hi; t++) {
        const Task T = C.tasks[t];
        if (T.kind == K_TOPK || (C.t_only >= 0 && t != C.t_only)) continue;
        int s0, s1;
        stage_range(T, sm, nsm, s0, s1);
        const int cnt = s1 - s0;
        if (cnt <= 0) continue;
        const bool prof = (C.mode & M_PROF) && sm == 0 && tid == 0;  // ciclos por fase na SM 0: [espera deps, prologo, estagios, cauda]
        long long pa = prof ? clock64() : 0, pb = 0, pc = 0, pd = 0, pp = 0;
        const int v = (sm - T.rot + nsm) % nsm;
        // 1. dependencias (so a thread 0; as demais esperam na barreira)
        const bool xmode = !nodeps && !(C.mode & M_XOLD) && C.t_only < 0;
        const bool xp = xmode && (T.flags & FL_XP);  // x montado uma vez pelo ultimo SM a chegar (run_x)
        if (tid == 0) tls(C, t, 2);
        if (!nodeps && tid == 0) {
            if (xp) wait_done_at(C, C.done + (long long)t * 32 + 2, C.epoch, t);
            else for (int d = 0; d < 3; d++) if (T.dep[d] >= 0) wait_done(C, T.dep[d], (u32)C.tasks[T.dep[d]].need * C.epoch);
        }
        if (tid == 0) tls(C, t, 3);
        cbar(cw);
        if (prof) pb = clock64();
        if (tid == 0) h->started = t + 1;
        const bool bad = is_bad(C);
        // 2. prologo
        float* dbg = (C.mode & M_DBG) && v == 0 && T.p[9] ? (float*)T.p[9] : nullptr;
        const int f0 = 16 * s0;  // GDN: primeira coluna deste SM
        if (!bad && !nopro) {
            if (T.kind == K_GEMV) {
                if (T.flags & FL_STORETOPK) {
                    if (v == 0 && wid == 0) {
                        if (smem_ge(C, &h->ready, T.topk_task + 1, 2000 + t) && lane < 8) {
                            ((int*)T.p[8])[lane] = h->ids[lane];
                            ((float*)T.p[8])[8 + lane] = h->tw[lane];
                        }
                    }
                }
                if (xp) {  // x final (2-24 KB) -> smem
                    const uint4* src = (const uint4*)(C.xg + (long long)t * XGS);
                    for (int i = tid; i < T.nx * T.xwords / 4; i += cw * 32) ((uint4*)xb)[i] = __ldcg(src + i);
                } else {
                    pre_pass(T, h, zs, tid, wid, cw, lane);
                    if (prof) pp = clock64();
                    xprep_dispatch(T, h->stats + 16, zs, xb, wid, cw, lane, v == 0 && (T.flags & FL_STORE), dbg);
                }
            } else if (T.kind == K_GDN) {
                gdn_pro(T, xb, C.epoch, s0, s1, tid, wid, cw, lane);
            } else {
                attn_pro(T, xb, v, tid, cw);
            }
        }
        cbar(cw);
        if (tid == 0) tls(C, t, 4);
        if (prof) pc = clock64();
        // 3. estagios
        u64 bk = 0;
        float av[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool exp_ = T.flags & FL_EXPERT;
        if (exp_ && l2only && !bad) smem_ge(C, &h->ready, T.topk_task + 1, 2100 + t);
        for (int k = 0; k < cnt; k++) {
            const long q = q0 + k;
            const int owner = T.kind == K_ATTN ? 0 : (int)((q % ns) % cw);  // 1 dono por slot: mbarrier test_wait.parity so e valido em ordem
            if (owner != wid) continue;
            const int g = s0 + k;
            const u8* sl;
            const int slot = (int)(q % ns);
            DBGW(t, (int)q, 1);
            if (l2only) { int nb; sl = stage_src(T, g, h->ids, nb); }
            else {
                if (!(C.mode & M_NOSTREAM) && !mb_wait(C, &h->full[slot], (u32)((q / ns) & 1), 3000 + t, (int)q)) continue;
                if (k == 0 && lane == 0) tls(C, t, 1);
                sl = ring + (long long)slot * SLOT;
            }
            DBGW(t, (int)q, 2);
            if (!nocomp && !bad) {
                if (T.kind == K_GEMV) {
                    if (l2only) gemv_dispatch<true>(T, g, sl, xb, lane, T.flags & FL_ARGMAX, bk);
                    else gemv_dispatch<false>(T, g, sl, xb, lane, T.flags & FL_ARGMAX, bk);
                } else if (T.kind == K_GDN) gdn_stage(T, g, f0, sl, xb, lane);
                else attn_stage(T, g, sl, xb, lane, av);
            }
            __syncwarp();
            DBGW(t, (int)q, 3);
            if (lane == 0) {
                if (!l2only && !(C.mode & M_NOSTREAM)) mb_arrive(&h->empty[slot]);
                atomicAdd((int*)&h->consumed, 1);
            }
        }
        q0 += cnt;
        if (T.flags & FL_ARGMAX) {
            for (int o = 16; o; o >>= 1) { u64 ob = __shfl_xor_sync(0xffffffffu, bk, o); bk = max(bk, ob); }
            if (lane == 0 && bk) atomicMax(C.best + (C.epoch & 1), bk);
        }
        // 4. sinaliza a tarefa (um incremento por SM)
        if (prof) pd = clock64();
        cbar(cw);
        if (tid == 0) tls(C, t, 5);
        if (!nodeps && tid == 0) red_rel(C.done + (long long)t * 32);
        if (tid == 0) tls(C, t, 6);
        if (xmode) {  // ultimo SM a terminar esta tarefa monta o x dos dependentes (todas as warps consumidoras)
            if (tid == 0) {
                int k = 0;
                for (int i = 0; i < 4; i++) {
                    const int L = C.listen[t * 4 + i];
                    if (L < 0) break;
                    if (L >= C.t_hi) continue;
                    unsigned tot = 0;
                    for (int d = 0; d < 3; d++) { const int dd = C.tasks[L].dep[d]; if (dd >= 0) tot += (unsigned)C.tasks[dd].need; }
                    if (atom_add_acqrel(C.done + (long long)L * 32 + 1) + 1 == tot * C.epoch) h->xrun[k++] = L;
                }
                for (; k < 4; k++) h->xrun[k] = -1;
                tls(C, t, 7);
                for (int i = 0; i < k; i++) tls(C, h->xrun[i], 8);
            }
            cbar(cw);
            for (int i = 0; i < 4; i++) {
                const int L = h->xrun[i];
                if (L < 0) break;
                if (tid == 0) tls(C, L, 9);
                run_x(C, h, L, zs, tid, wid, cw, lane);
                if (tid == 0) tls(C, L, 10);
            }
            if (cw > 0) cbar(cw);  // xrun reutilizado na proxima tarefa
        }
        if (tid == 0) tls(C, t, 11);
        if (prof) { int* d_ = C.err + 8000 + t * 8; d_[0] = (int)(pb - pa); d_[1] = (int)(pc - pb); d_[2] = (int)(pd - pc); d_[3] = (int)(clock64() - pd); d_[4] = pp ? (int)(pp - pb) : 0; d_[5] = ((volatile int*)h->stats)[56]; d_[6] = ((volatile int*)h->stats)[57]; d_[7] = ((volatile int*)h->stats)[58]; }
    }
}

__device__ void producer(const Cfg& C, Hdr* h, u8* ring, int p, int lane, int sm, int nsm) {
    const int ns = C.ns, pw = C.pw;
    const bool l2only = C.mode & M_L2ONLY;
    long q = 0;
    if (C.mode & M_NOSTREAM) return;
    for (int t = C.t_lo; t < C.t_hi; t++) {
        const Task T = C.tasks[t];
        if (T.kind == K_TOPK || (C.t_only >= 0 && t != C.t_only)) continue;
        int s0, s1;
        stage_range(T, sm, nsm, s0, s1);
        for (int k = 0; k < s1 - s0; k++, q++) {
            if (q % pw != p) continue;
            if (is_bad(C)) return;
            DBGW(t, (int)q, 11);
            if (T.flags & FL_EXPERT) {
                if (!smem_ge(C, &h->ready, T.topk_task + 1, 4000 + t)) return;
                if ((C.mode & M_EXPPF_OFF) && !smem_ge(C, &h->started, t + 1, 4100 + t)) return;
            }
            int nb;
            const u8* src = stage_src(T, s0 + k, h->ids, nb);
            if (!l2only) {
                const int slot = (int)(q % ns);
                if (q >= ns) {  // so testa a fase k-1 do `empty` depois de o `full` k-1 ter completado (senao a paridade confunde fases k-2/k)
                    if (!smem_ge(C, &h->issued[slot], (int)(q / ns), 5200 + t)) return;
                    if (!mb_wait(C, &h->full[slot], (u32)(((q / ns) - 1) & 1), 5100 + t, (int)q)) return;
                    if (!mb_wait(C, &h->empty[slot], (u32)(((q / ns) - 1) & 1), 5000 + t, (int)q)) return;
                }
                DBGW(t, (int)q, 12);
                u8* dst = ring + (long long)slot * SLOT;
                if (k == 0 && lane == 0) tls(C, t, 0);
                for (int i = lane * 16; i < nb; i += 512) cp16(dst + i, src + i);
                cp_arrive(&h->full[slot]);
                __syncwarp();
                if (lane == 0) h->issued[slot] = (int)(q / ns) + 1;
            } else {
                if (!smem_ge(C, &h->consumed, (int)(q - ns + 1), 5500 + t)) return;
                for (int i = lane * 128; i < nb; i += 4096) pf_l2(src + i);
            }
        }
    }
}

__device__ void aux(const Cfg& C, Hdr* h, int lane, int sm, int nsm) {
    const bool nodeps = C.mode & M_NODEPS;
    // lookahead de L2 (opcional): estagios ate consumed + ns + l2_ahead, pulando os dependentes de dado (experts)
    long q = 0;
    int t = C.t_lo, k = 0;
    int ts0 = 0, ts1 = 0;
    bool have = false;
    for (int tt = C.t_lo; tt < C.t_hi; tt++) {
        const Task T = C.tasks[tt];
        if (T.kind != K_TOPK) continue;
        // chega ate o top-k; durante a espera, faz o lookahead
        if (!nodeps) {
            const long limit0 = 0; (void)limit0;
            long tgt = (long)C.tasks[T.dep[0]].need * C.epoch;
            const u32* dp = C.done + (long long)T.dep[0] * 32;
            long long t0 = clock64();
            while ((long)ld_acq(dp) < tgt) {
                if (C.mode & M_PSLEEP) __nanosleep(100);
                if (is_bad(C)) return;
                if (clock64() - t0 > 2 * TIMEOUT_CYC) { fail(C, 6000 + tt); return; }  // maior que as demais: o erro que importa e o da espera que travou
                if (C.l2_ahead > 0) {
                    // avanca o cursor de prefetch enquanto couber na janela
                    for (;;) {
                        if (t >= C.t_hi) break;
                        const Task U = C.tasks[t];
                        if (!have) { if (U.kind == K_TOPK) { t++; continue; } stage_range(U, sm, nsm, ts0, ts1); have = true; k = 0; }
                        if (k >= ts1 - ts0) { t++; have = false; continue; }
                        if (q > h->consumed + C.ns + C.l2_ahead) break;
                        if (!(U.flags & FL_EXPERT)) { int nb; const u8* src = stage_src(U, ts0 + k, h->ids, nb); for (int i = lane * 128; i < nb; i += 4096) pf_l2(src + i); }
                        k++; q++;
                        break;
                    }
                }
            }
        }
        if (lane == 0) tls(C, tt, 4);
        do_topk(T, h, lane);
        if (lane == 0) { h->ready = tt + 1; tls(C, tt, 5); }
    }
}

// (a) sem divisao produtor/consumidor: as 16 warps leem seus proprios estagios com ld.global.nc, 18 loads de 16 B em voo por thread
__device__ void self_stream(const Cfg& C, Hdr* h, int gw, int lane, int sm, int nsm) {
    long q = 0;
    uint4 sink = make_uint4(0, 0, 0, 0);
    for (int t = C.t_lo; t < C.t_hi; t++) {
        const Task T = C.tasks[t];
        if (T.kind == K_TOPK) continue;
        int s0, s1;
        stage_range(T, sm, nsm, s0, s1);
        for (int k = 0; k < s1 - s0; k++, q++) {
            if ((q & 15) != gw) continue;
            int nb;
            const u8* src = stage_src(T, s0 + k, h->ids, nb);
            uint4 r[18];
#pragma unroll
            for (int j = 0; j < 18; j++) { const int i = (j * 32 + lane) * 16; r[j] = i < nb ? __ldcs((const uint4*)(src + i)) : make_uint4(0, 0, 0, 0); }
#pragma unroll
            for (int j = 0; j < 18; j++) { sink.x ^= r[j].x; sink.y ^= r[j].y; sink.z ^= r[j].z; sink.w ^= r[j].w; }
        }
    }
    if ((sink.x ^ sink.y ^ sink.z ^ sink.w) == 0x9e3779b9u) C.err[5] = 1;
}

extern "C" __global__ void __launch_bounds__(512, 1) mk_run(Cfg C) {
    extern __shared__ __align__(128) u8 smem[];
    Hdr* h = (Hdr*)smem;
    float* xb = (float*)(smem + 1024);
    u8* ring = smem + 1024 + C.xbytes;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, sm = blockIdx.x, nsm = gridDim.x;
    if (threadIdx.x == 0) {
        for (int i = 0; i < C.ns; i++) { mb_init(&h->full[i], 32); mb_init(&h->empty[i], 1); }
        h->ready = 0; h->started = 0; h->consumed = 0; h->tlp = (C.mode & M_TL) ? C.tl : nullptr; h->tlrow = 0;
        for (int i = 0; i < C.ns; i++) h->issued[i] = 0;
        if (sm == 0 && C.t_lo == 0) C.best[(C.epoch + 1) & 1] = 0;
    }
    __syncthreads();
    if (C.mode & M_SELF) { self_stream(C, h, wid, lane, sm, nsm); return; }
    if (wid < C.cw) consumer(C, h, xb, ring, wid, lane, sm, nsm);
    else if (wid < C.cw + C.pw) producer(C, h, ring, wid - C.cw, lane, sm, nsm);
    else aux(C, h, lane, sm, nsm);
}
