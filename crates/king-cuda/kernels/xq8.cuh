// Imagem int8 de x para os GEMV `_xq` de gemv_fast.cu (unidades de 256: K-quants, IQ4_XS, IQ3_S): o warp inteiro entrega
// o sub-bloco `sb` (a lane tem o elemento sb*32 + lane). Mesma conta e mesmo layout do prologo int8 do `body`: os bytes
// da unidade u em u*(256+16), depois (d, d*soma) do sub-bloco ib da unidade u em xsum[u*17 + 2*ib].
#pragma once
__device__ __forceinline__ void xq8_put(float t, int sb, int U, float* __restrict__ xs) {
    constexpr int UEL = 256, XPAD = 16, DS = 2 * (UEL / 32) + 1;
    const int lane = threadIdx.x & 31, e = sb * 32 + lane;
    float am = fabsf(t);
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.f;
    const int q = (int)roundf(t * (d ? 1.f / d : 0.f));
    int qs = q;
    for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    ((signed char*)xs)[(e / UEL) * (UEL + XPAD) + e % UEL] = (signed char)q;
    if (lane == 0) {
        float* xsum = xs + (U * (UEL + XPAD) + 3) / 4;
        const int u = sb / (UEL / 32), ib = sb % (UEL / 32);
        xsum[u * DS + 2 * ib] = d; xsum[u * DS + 2 * ib + 1] = d * (float)qs;
    }
}
