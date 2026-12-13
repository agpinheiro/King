// Gancho do DFlash2 (crates/king-model/src/dflash/mod.rs): o alvo escreve no anel bf16 [2048 slots][5][2048], slot =
// posicao % 2048, a saida do HC_MIX de atencao (mistura 0, `a`) das camadas 20, 24, 28, 32 e 36.
// hook_acc: do King Engine (s6.cu), regiao de acumuladores da coluna j em acc + j cw (u32), camada L em + L LW, `a` da
//           mistura 0 em + OA (f32 [2048]); grade (ncol, 5) x 256.
// hook_rows: do prefill (`w.a`, f32 [t][2048] linha i = posicao pos0 + i), so as linhas i >= from; grade (t - from) x 256.
typedef unsigned int u32;
typedef unsigned short u16;

#define LW 21728
#define OA 13120
#define ROW (5 * 2048)

__device__ __forceinline__ u16 bf16(float f) {   // arredonda ao par mais proximo (NaN fica NaN)
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void __launch_bounds__(256) hook_acc(const u32* acc, unsigned long long cw, int pos, u16* ring) {
    const int j = blockIdx.x, l = blockIdx.y, L = 20 + 4 * l;
    const float* a = (const float*)(acc + (size_t)j * cw + (size_t)L * LW + OA);
    u16* o = ring + (size_t)((pos + j) & 2047) * ROW + l * 2048;
    for (int i = threadIdx.x; i < 2048; i += 256) o[i] = bf16(__ldcg(a + i));
}

extern "C" __global__ void __launch_bounds__(256) hook_rows(const float* a, int from, int pos0, int l, u16* ring) {
    const int i = from + blockIdx.x;
    const float* x = a + (size_t)i * 2048;
    u16* o = ring + (size_t)((pos0 + i) & 2047) * ROW + l * 2048;
    for (int c = threadIdx.x; c < 2048; c += 256) o[c] = bf16(x[c]);
}

// idem com a posicao da coluna 0 no dispositivo (posp[0]): a verificacao fora do S6 roda num CUDA graph (verify.rs).
extern "C" __global__ void __launch_bounds__(256) hook_rows_d(const float* a, int from, const unsigned* posp, int l, u16* ring) {
    const int i = from + blockIdx.x;
    const float* x = a + (size_t)i * 2048;
    u16* o = ring + (size_t)((posp[0] + i) & 2047) * ROW + l * 2048;
    for (int c = threadIdx.x; c < 2048; c += 256) o[c] = bf16(x[c]);
}
