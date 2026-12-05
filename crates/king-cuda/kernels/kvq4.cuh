// KV cache q4_0 (attn.cu e s6.cu). Bloco do ggml: 32 valores, escala f16 d e 16 bytes, valor = (q - 8) * d,
// byte j = q[j] | q[j + 16] << 4, quantizacao igual a quantize_row_q4_0_ref (d = max / -8 com o sinal do maior |x|).
// No cache os nibbles e as escalas ficam em regioes separadas, para a leitura coalescida:
//   [kv_head][cell][128 B de nibbles] e, depois de todas as celulas, [kv_head][cell][8 x f16 d]   (144 B por celula e cabeca).
// Rotacao (a do llama.cpp com KV quantizado, llama-kv-cache.cpp): q e K por Walsh-Hadamard de 256 depois do RoPE, V por
// blocos de 64; a saida da atencao volta pela mesma de 64. H e ortonormal e simetrica (H H = I): q.k e a soma p V nao mudam.
#pragma once
#include <cuda_fp16.h>

#define KV_NIB 128   // bytes de nibbles por celula e cabeca kv
#define KV_NSC 8     // escalas por celula e cabeca kv

__device__ __forceinline__ unsigned char* kv_nib(void* base, unsigned max_ctx, int kvh, unsigned cell) {
    return (unsigned char*)base + ((size_t)kvh * max_ctx + cell) * KV_NIB; }
__device__ __forceinline__ __half* kv_sc(void* base, unsigned max_ctx, int kvh, unsigned cell) {
    return (__half*)((unsigned char*)base + (size_t)2 * max_ctx * KV_NIB) + ((size_t)kvh * max_ctx + cell) * KV_NSC; }

// nibble s..s+3 de w menos 8, exato (2^23 + n na mantissa)
__device__ __forceinline__ float q4n(unsigned w, int s) { return __uint_as_float(((w >> s) & 15u) | 0x4B000000u) - 8388616.f; }

// Walsh-Hadamard ortonormal de n = 32 E num warp; a lane l tem os elementos [E l, E l + E). Ordem natural (Sylvester),
// a mesma matriz de ggml_gen_hadamard.
template <int E> __device__ __forceinline__ void fwht_warp(float (&v)[E], int lane) {
    static_assert(E == 2 || E == 8, "n = 64 ou 256");
#pragma unroll
    for (int h = 1; h < E; h <<= 1)
#pragma unroll
        for (int i = 0; i < E; i++) if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = lane & m;
#pragma unroll
        for (int i = 0; i < E; i++) { const float o = __shfl_xor_sync(0xffffffffu, v[i], m); v[i] = hi ? o - v[i] : v[i] + o; }
    }
    constexpr float s = E == 8 ? 0.0625f : 0.125f;
#pragma unroll
    for (int i = 0; i < E; i++) v[i] *= s;
}

// q4_0 dos 32 E valores de um warp (E por lane, bloco = 32 / E lanes). v volta dequantizado (o que o cache guarda); com nib
// != nullptr grava os 16 E bytes de nibbles (nib = inicio do 1o bloco do warp) e as E escalas em sc.
template <int E> __device__ __forceinline__ void q4_warp(float (&v)[E], int lane, unsigned char* nib, __half* sc) {
    constexpr int LB = 32 / E;
    float am = 0.f, mx = 0.f; int ix = 1 << 30;   // o 1o elemento com o maior |x| (ggml: comparacao estrita)
#pragma unroll
    for (int i = 0; i < E; i++) if (fabsf(v[i]) > am) { am = fabsf(v[i]); mx = v[i]; ix = lane * E + i; }
#pragma unroll
    for (int o = 1; o < LB; o <<= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, am, o), m2 = __shfl_xor_sync(0xffffffffu, mx, o); const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
        if (a2 > am || (a2 == am && i2 < ix)) { am = a2; mx = m2; ix = i2; }
    }
    const float d = mx / -8.f, id = d != 0.f ? 1.f / d : 0.f;
    const __half dh = __float2half(d); const float dq = __half2float(dh);
    unsigned qw = 0;
#pragma unroll
    for (int i = 0; i < E; i++) { const int q = min(15, (int)(v[i] * id + 8.5f)); qw |= (unsigned)q << (4 * i); v[i] = (float)(q - 8) * dq; }
    const unsigned hw = __shfl_down_sync(0xffffffffu, qw, LB / 2);   // nibbles da lane com os elementos j + 16
    const int lb = lane % LB, b = lane / LB;
    if (nib && lb < LB / 2)
#pragma unroll
        for (int i = 0; i < E; i++) nib[16 * b + E * lb + i] = (unsigned char)(((qw >> (4 * i)) & 15u) | (((hw >> (4 * i)) & 15u) << 4));
    if (nib && lb == 0) sc[b] = dh;
}
