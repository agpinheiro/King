// Colas do caminho de verificacao fora do S6 (forward/fast/verify.rs, docs/fase-v/v1-esqueleto.md): os kernels do prefill
// rodam com T colunas e estes poucos deixam o estado no contrato que o s6_commit / a cabeca / o anel do QSA esperam:
// o S6 de T colunas deixa o estado DEPOIS DA COLUNA 0 e guarda em `pend` as entradas das colunas 1 .. T - 1.
// Constantes espelhadas de s6.cu (o teste `glue_constants_match_s6` em verify.rs confere).
typedef unsigned int u32;
enum { NLAY = 40, PD_NC = 8, LW = 21728, OA = 13120, LZ = 13120, CW = (NLAY + 1) * LW, N_EMBD = 2048, HC = 4, CH = 8192 };
#define PD_CONV(L, j) ((size_t)((L) * PD_NC + (j)) * 8192)
#define PD_BD(L, j) ((size_t)NLAY * PD_NC * 8192 + (size_t)((L) * PD_NC + (j)) * 64)
#define PD_PLE(j) ((size_t)NLAY * PD_NC * (8192 + 64) + (size_t)(j) * 8192)

// Camada GDN `il`: depois de gdn_decode_t (prep_t trocou ba por beta | decaimento), as entradas das colunas 1 .. t - 1:
// qkv cru (antes da conv) [t][12288] -> PD_CONV, e (beta, decaimento) por cabeca v -> PD_BD (intercalados, como o s6_run).
// grid (32, t - 1), 256 threads.
extern "C" __global__ void v1_gdn_pend(const float* qkv, const float* ba, float* pend, int il) {
    const int j = blockIdx.y + 1, ch = blockIdx.x * 256 + threadIdx.x;
    pend[PD_CONV(il, j) + ch] = qkv[(size_t)j * 12288 + ch];
    if (blockIdx.x == 0 && threadIdx.x < 64) {
        const int h = threadIdx.x & 31, k = threadIdx.x >> 5;   // k = 0: beta, 1: decaimento
        pend[PD_BD(il, j) + h * 2 + k] = ba[(size_t)j * 64 + k * 32 + h];
    }
}

// PLE: o nrm de cada coluna 1 .. t - 1 (o que o ple_hist_t poria no historico) -> PD_PLE. Mesma conta do ple_nrm de ple.cu.
// value [t][2048], G [t][HC][2] (gate, rg). grid (32, t - 1), 256 threads.
extern "C" __global__ void v1_ple_pend(const float* value, const float* G, const float* norm_conv, float* pend) {
    const int j = blockIdx.y + 1, c = blockIdx.x * 256 + threadIdx.x, st = c / N_EMBD;
    const float gated = value[(size_t)j * N_EMBD + c % N_EMBD] * G[(j * HC + st) * 2];
    pend[PD_PLE(j) + c] = gated * G[(j * HC + st) * 2 + 1] * norm_conv[c];
}

// A entrada do misturador (hc_pre) de cada coluna de uma camada de atencao -> A_ + OA do acumulador da coluna: o que o
// s6_idx do commit (anel do QSA) e o gancho leem. `dst` = acc + L * LW + OA (palavras), grid t, 256 threads.
extern "C" __global__ void v1_stash_a(float* dst, const float* a) {
    const int j = blockIdx.x;
    for (int i = threadIdx.x; i < N_EMBD; i += 256) dst[(size_t)j * CW + i] = a[(size_t)j * N_EMBD + i];
}

// Entrada da cabeca de cada coluna -> acumulador da coluna, regiao NLAY, em OA; os contadores de grade da cabeca (a
// regiao antes de OA) voltam a zero, como o s6_run faz no inicio. c [t][2048]. grid t, 256 threads.
extern "C" __global__ void v1_head_in(u32* acc, const float* c) {
    const int j = blockIdx.x;
    u32* A0 = acc + (size_t)j * CW + (size_t)NLAY * LW;
    for (int i = threadIdx.x; i < LZ; i += 256) A0[i] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < N_EMBD; i += 256) ((float*)(A0 + OA))[i] = c[(size_t)j * N_EMBD + i];
}

// Saida do MoE fundido da V0a: ffn[c][e] = y[c][e] + sigmoide(sgate[c]) * ysh[c][e] (y ja leva os pesos do roteador; a mesma conta do
// `moe_out`: acc + sigm(sg) * shexp). grid (8, t), 256 threads.
extern "C" __global__ void v2_moe_comb(const float* y, const float* ysh, const float* sgate, float* ffn) {
    const size_t i = (size_t)blockIdx.y * N_EMBD + blockIdx.x * 256 + threadIdx.x;
    ffn[i] = y[i] + (1.0f / (1.0f + expf(-sgate[blockIdx.y]))) * ysh[i];
}

// Soma dos `ks` planos parciais do K-split da V0b (plano j em part + j*8*rows): y[c][r] = sum_j part[j][c][r]. grade ceil(rows*m/256) x 256.
extern "C" __global__ void v2_ksum(const float* part, float* y, int rows, int ks, int m) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows * m) return;
    float a = 0.f;
    for (int j = 0; j < ks; j++) a += part[(size_t)j * 8 * rows + i];
    y[i] = a;
}
