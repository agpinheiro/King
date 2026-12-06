// Sampling na GPU do servidor (king-server, temperatura > 0 e/ou penalidade de repeticao). Mesma semantica do
// `sample.rs` do host, na mesma ordem: penalidade -> temperatura -> top-k -> softmax -> min-p -> top-p, com o mesmo corte
// de candidatos (logit/T ate 25 abaixo do maximo) e a mesma ordem total (valor decrescente, empate -> menor indice).
// As contas em f32 sao as do host com arredondamento explicito (sem FMA); exp em f64 arredondado para f32 (o `f32::exp`
// do host, na pratica bit a bit); as somas sao em f64 como la, so que em outra ordem (diferenca na casa de 1e-16). O
// uniforme `u` vem do host (o mesmo splitmix64 semeado), entao a semente continua reproduzindo a geracao.
//
// Sequencia por passo: samp_pen (opcional) -> argmax_mb (forward.cu; deixa o argmax em *tok) -> samp_hist -> samp_pick.
// Os candidatos podem ser o vocabulario inteiro (T alto, logits planos), mas o que sobra depois de top-k / min-p / top-p
// e um prefixo da ordem e quase sempre pequeno. samp_hist conta candidatos e soma exp por faixa de valor (NB faixas de
// 25/NB em (l - mx)/T: a ordem das faixas e a ordem dos valores) e escolhe a ultima faixa B que pode conter o que sobra;
// samp_pick junta so as faixas <= B (no maximo SAMP_CAP), ordena e sorteia. Acima de SAMP_CAP o token sai -1 e o host
// sorteia sobre a copia dos logits (ja penalizados), como antes.
#include <math.h>

#define SAMP_CUT 25.0f
#define SAMP_NB 2048
#define SAMP_CAP 8192
#define SAMP_T 1024
#define SAMP_E (SAMP_CAP / SAMP_T)
// ctl: [0] blocos do hist, [1] blocos do pick, [2] candidatos juntados, [3] candidatos (nc), [4] B (-1 = demais),
// [5] candidatos ate B (diagnostico: o que o pick ordena)
#define C_DONE_H 0
#define C_DONE_P 1
#define C_APP 2
#define C_NC 3
#define C_B 4
#define C_L 5

// Penalidade de repeticao no lugar (como o llama.cpp): logit > 0 divide, senao multiplica. `ids` sem repeticao.
extern "C" __global__ void samp_pen(float* x, const int* ids, int n, float pen) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float l = x[ids[i]];
    x[ids[i]] = l > 0.0f ? __fdiv_rn(l, pen) : __fmul_rn(l, pen);
}

// Chave crescente = valor decrescente (ordem total do f32, como `total_cmp`) e, no empate, indice crescente.
__device__ __forceinline__ unsigned long long samp_key(float s, int i) {
    const unsigned u = __float_as_uint(s);
    const unsigned ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)(~ord) << 32) | (unsigned)i;
}
__device__ __forceinline__ float samp_val(unsigned long long k) {
    const unsigned ord = ~(unsigned)(k >> 32);
    return __uint_as_float((ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord);
}
// Faixa de s = (l - mx)/T <= 0: monotona (s maior -> faixa menor ou igual).
__device__ __forceinline__ int samp_bin(float s) {
    const int b = (int)__fmul_rn(-s, SAMP_NB / SAMP_CUT);
    return b < SAMP_NB - 1 ? b : SAMP_NB - 1;
}
// e = exp(s) como o host: f64 arredondado para f32
__device__ __forceinline__ float samp_exp(float s) { return (float)exp((double)s); }

// Soma inclusiva em f64 entre as threads do bloco; `tot` = soma do bloco.
__device__ double samp_scan(double v, double& tot) {
    __shared__ double ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int d = 1; d < 32; d <<= 1) { const double o = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += o; }
    if (lane == 31) ws[w] = v;
    __syncthreads();
    if (w == 0) {
        double t = lane < (blockDim.x >> 5) ? ws[lane] : 0.0;
        for (int d = 1; d < 32; d <<= 1) { const double o = __shfl_up_sync(0xffffffffu, t, d); if (lane >= d) t += o; }
        ws[lane] = t;
    }
    __syncthreads();
    if (w > 0) v += ws[w - 1];
    tot = ws[(blockDim.x >> 5) - 1];
    __syncthreads();
    return v;
}

// Ultimo bloco a chegar (contador em *done, zerado por ele).
__device__ bool samp_last(unsigned* done) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) { last = atomicAdd(done, 1u) == gridDim.x - 1; if (last) *done = 0; }
    __syncthreads();
    if (last) __threadfence();
    return last;
}

// Grid de G blocos x SAMP_T threads, smem dinamica SAMP_NB * 12. Histograma (contagem, soma de e) por faixa em hcnt/hsum
// (o ultimo bloco devolve zerados), total de e em *stot e a faixa B em ctl.
extern "C" __global__ void __launch_bounds__(SAMP_T) samp_hist(const float* x, int n, const int* tok, unsigned* hcnt,
        double* hsum, unsigned* ctl, double* stot, float temp, float inv_t, int top_k, float top_p, float min_p) {
    extern __shared__ double hs[];
    unsigned* hc = (unsigned*)(hs + SAMP_NB);
    for (int i = threadIdx.x; i < SAMP_NB; i += blockDim.x) { hs[i] = 0.0; hc[i] = 0; }
    __syncthreads();
    const float mx = x[*tok];
    const float cut = __fsub_rn(mx, __fmul_rn(SAMP_CUT, temp));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float l = x[i];
        if (l >= cut) {
            const float s = __fmul_rn(__fsub_rn(l, mx), inv_t);
            const int b = samp_bin(s);
            atomicAdd(hc + b, 1u);
            atomicAdd(hs + b, (double)samp_exp(s));
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < SAMP_NB; i += blockDim.x)
        if (hc[i]) { atomicAdd(hcnt + i, hc[i]); atomicAdd(hsum + i, hs[i]); }
    if (!samp_last(ctl + C_DONE_H)) return;
    // ultimo bloco: o histograma inteiro, devolvido zerado para o proximo passo
    for (int i = threadIdx.x; i < SAMP_NB; i += blockDim.x) {
        hc[i] = __ldcg(hcnt + i); hs[i] = __ldcg(hsum + i);
        hcnt[i] = 0; hsum[i] = 0.0;
    }
    __syncthreads();
    // cada thread com SAMP_NB / SAMP_T faixas consecutivas: somas acumuladas de contagem e de e
    const int per = SAMP_NB / SAMP_T, f0 = threadIdx.x * per;
    double lc = 0.0, le = 0.0;
    for (int q = 0; q < per; q++) { lc += hc[f0 + q]; le += hs[f0 + q]; }
    double nc, tot;
    double ic = samp_scan(lc, nc);
    double ie = samp_scan(le, tot);
    __shared__ int sb;
    if (threadIdx.x == 0) sb = SAMP_NB - 1;
    __syncthreads();
    // B = a ultima faixa que pode ter o que sobra. Com top-k ativo: a faixa do k-esimo (o pick precisa dos k para a soma).
    // Sem: a menor entre a faixa do limite do min-p (e >= ~min_p, uma faixa de folga) e a faixa onde a soma passa de
    // top_p * total (com folga relativa de 1e-9 contra a soma em outra ordem).
    const bool tk = top_k > 0 && nc > (double)top_k;
    int bound = SAMP_NB - 1;
    if (!tk && min_p > 0.0f) {
        const double lm = -log((double)min_p) * (SAMP_NB / (double)SAMP_CUT);
        bound = lm < SAMP_NB - 2 ? (lm > 0.0 ? (int)lm : 0) + 1 : SAMP_NB - 1;
    }
    {
        double c = ic - lc, e = ie - le;
        for (int q = 0; q < per; q++) {
            c += hc[f0 + q]; e += hs[f0 + q];
            if ((tk && c >= (double)top_k) || (!tk && top_p < 1.0f && e >= (double)top_p * tot * (1.0 + 1e-9))) { atomicMin(&sb, f0 + q); break; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bound = min(bound, sb);
        ctl[C_NC] = (unsigned)nc;
        *stot = tot;
    }
    // candidatos ate a faixa B
    double cb = 0.0;
    for (int q = 0; q < per; q++) if (f0 + q <= min(bound, sb)) cb += hc[f0 + q];
    double lt;
    samp_scan(cb, lt);
    if (threadIdx.x == 0) { ctl[C_L] = (unsigned)lt; ctl[C_B] = lt <= SAMP_CAP ? (unsigned)min(bound, sb) : 0xffffffffu; }
}

// Grid de G blocos x SAMP_T threads, smem dinamica SAMP_CAP * 8. Junta os candidatos das faixas <= B; o ultimo bloco
// ordena, corta e sorteia. `tok`: entra o argmax de x, sai o token sorteado (-1 = candidatos demais, o host decide).
extern "C" __global__ void __launch_bounds__(SAMP_T) samp_pick(const float* x, int n, int* tok, unsigned long long* cand,
        unsigned* ctl, const double* stot, float temp, float inv_t, int top_k, float top_p, float min_p, double u) {
    extern __shared__ unsigned long long key[];
    __shared__ int sh_keep, sh_pick, s_c;
    __shared__ double s_tot;
    const unsigned bsel = __ldcg(ctl + C_B);
    const float mx = x[*tok];
    if (bsel != 0xffffffffu) {
        const float cut = __fsub_rn(mx, __fmul_rn(SAMP_CUT, temp));
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            const float l = x[i];
            if (l >= cut) {
                const float s = __fmul_rn(__fsub_rn(l, mx), inv_t);
                if (samp_bin(s) <= (int)bsel) {
                    const unsigned slot = atomicAdd(ctl + C_APP, 1u);
                    if (slot < SAMP_CAP) cand[slot] = samp_key(s, i);
                }
            }
        }
    }
    if (!samp_last(ctl + C_DONE_P)) return;
    // ultimo bloco
    const unsigned nl = __ldcg(ctl + C_APP), nc = __ldcg(ctl + C_NC);
    __syncthreads();
    if (threadIdx.x == 0) ctl[C_APP] = 0;
    if (bsel == 0xffffffffu || nl > SAMP_CAP) {
        if (threadIdx.x == 0) *tok = -1;
        return;
    }
    unsigned p = 32;
    while (p < nl) p <<= 1;
    for (unsigned i = threadIdx.x; i < p; i += blockDim.x) key[i] = i < nl ? __ldcg(cand + i) : ~0ull;
    __syncthreads();
    // bitonic crescente sobre p (potencia de 2) chaves
    for (unsigned k = 2; k <= p; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            for (unsigned i = threadIdx.x; i < p; i += blockDim.x) {
                const unsigned o = i ^ j;
                if (o > i) {
                    const unsigned long long a = key[i], b = key[o];
                    if ((a > b) == ((i & k) == 0)) { key[i] = b; key[o] = a; }
                }
            }
            __syncthreads();
        }
    }
    // top-k: m primeiros da ordem (todos na lista quando o top-k corta; senao a lista e um prefixo de m)
    const bool tk = top_k > 0 && (int)nc > top_k;
    const int m = tk ? top_k : (int)nl;
    const int i0 = threadIdx.x * SAMP_E;
    float ev[SAMP_E];
    double loc = 0.0;
    for (int q = 0; q < SAMP_E; q++) {
        const int i = i0 + q;
        ev[q] = i < m ? samp_exp(samp_val(key[i])) : 0.0f;
        loc += (double)ev[q];
    }
    double lsum;
    const double base = samp_scan(loc, lsum) - loc;
    // a soma do softmax: dos k quando o top-k corta, senao de todos os candidatos (o histograma)
    const double sum = tk ? lsum : *stot;
    if (threadIdx.x == 0) { sh_keep = m; sh_pick = 0x7fffffff; s_c = 0; }
    __syncthreads();
    // min-p: os e >= min_p * pmax * sum, na mesma ordem de operacoes do host (o primeiro e e^0 = 1); e decresce, entao e
    // um prefixo
    int keep = m;
    if (min_p > 0.0f) {
        const double pmax = 1.0 / sum;
        const double lim = (double)min_p * pmax * sum;
        int c = 0;
        for (int q = 0; q < SAMP_E; q++) c += (i0 + q < m && (double)ev[q] >= lim);
        if (c) atomicAdd(&s_c, c);
        __syncthreads();
        keep = max(s_c, 1);
    }
    // top-p: o menor prefixo de keep cuja soma passa de top_p * sum
    if (top_p < 1.0f) {
        const double lim = (double)top_p * sum;
        double acc = base;
        for (int q = 0; q < SAMP_E; q++) {
            const int i = i0 + q;
            acc += (double)ev[q];
            if (i < keep && acc >= lim) { atomicMin(&sh_keep, i + 1); break; }
        }
        __syncthreads();
        keep = min(keep, sh_keep);
    }
    // sorteio: o primeiro i < keep com soma inclusiva > u * total (o laco do host que subtrai ate ficar negativo)
    {
        double acc = base;
        for (int q = 0; q < SAMP_E; q++) { acc += (double)ev[q]; if (i0 + q == keep - 1) s_tot = acc; }
    }
    __syncthreads();
    const double ut = u * s_tot;
    {
        double acc = base;
        for (int q = 0; q < SAMP_E; q++) {
            const int i = i0 + q;
            acc += (double)ev[q];
            if (i < keep && acc > ut) { atomicMin(&sh_pick, i); break; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *tok = (int)(unsigned)key[sh_pick < keep ? sh_pick : keep - 1];
}
