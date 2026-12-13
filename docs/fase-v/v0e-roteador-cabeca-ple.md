# V0e: roteador, cabeca triada e PLE de m colunas

Microbenchmark com pesos reais do GGUF (`crates/king-model/examples/v0e_bench.rs`, kernels em
`crates/king-cuda/kernels/v0e.cu`, wrapper `crates/king-model/src/v0e.rs`). Nada disto entra no forward: a V2 integra.
Medida: grafo CUDA de 40 lancamentos com pesos distintos por camada (> L2), mediana de 21 lotes de 8. RTX 3090, teto 884 GB/s.

## Resultado (portao: soma em m = 8 <= 1,2 ms) - NAO PASSOU

| peca (m = 8)                         | piso    | medido       | barra seppia |
|--------------------------------------|---------|--------------|--------------|
| roteador, 40 camadas                 | 0,095 ms| **0,505 ms** | 0,32         |
| cabeca triada greedy (vocab inteiro, extrapolado) | 0,33 ms (plano 4 bits) | **0,979 ms** | 0,53 |
| PLE (ple_key + ple_value, 1 camada)  | 0,047 ms| **0,058 ms** (+ 8 us de injecao) | 0,06 |
| soma                                 |         | **~1,54 ms** | 0,9          |

Com m = 1 a soma e 0,236 + 0,371 + 0,051 = 0,66 ms; m = 4: 0,318 + 0,592 + 0,052 = 0,96 ms (passa); m = 8 estoura por causa da cabeca
(computacao, nao banda) e do roteador (leitura do x por coluna).

## 1. Roteador (m colunas, 1 lancamento)

GEMV F32 das 256 linhas do `ffn_gate_inp` mais a linha do `ffn_gate_inp_shexp` (257 linhas, 4 warps por bloco, `rpw` linhas por warp), o
ultimo bloco (threadfence + atomicAdd) faz o top-8 e os pesos (exp(l - l0) / soma dos 8, empate -> menor indice, a conta do S6).
Saida (o layout do `moe_route_t`): `ids int[m][8]`, `wts f32[m][8]`, `sgate f32[m]` (dot cru; a sigmoide fica com o consumidor).

| m | us/camada (rpw 1) | ms/40 camadas | GB/s | rpw 2 | rpw 4 |
|---|------|-------|------|-------|-------|
| 1 | 5,91 | 0,236 | 356 | 6,85  | 14,25 |
| 2 | 6,62 | 0,265 | 318 | 8,53  | 19,13 |
| 4 | 7,94 | 0,318 | 265 | 8,78  | 19,56 |
| 8 | 12,64| 0,505 | 167 | 16,03 | 26,46 |

Numerica (camadas 0, 13, 39, todas as m, contra f64): ids iguais em todas as colunas, max |dw| <= 1,8e-7, erro relativo do sgate <= 2e-7.
Melhor rpw = 1 em todas as m. O piso de 2,4 us/camada e o peso (2 MiB); o tempo real e a latencia de um lancamento mais a cauda do ultimo
bloco, e em m = 8 o custo de ler 8 float4 de x por iteracao. Um bug de v0e.cu (colunas 4..7 nao entravam no top-8 com so 4 warps) foi achado
pela numerica e corrigido.

## 2. Cabeca triada greedy (m colunas)

Mesmo algoritmo do S6 (plano de 4 bits do Q6_K, cota rigorosa por linha, lista de candidatas reavaliadas no Q6_K exato com a mesma
`unit_dot<14>`), mas o plano e lido uma vez para as m colunas, com o x em int8 + dp4a:

- A (`v0e_hscr_n*`): S e B por linha e coluna (x quantizado em int8 por grupo de 16 em DOIS termos, grosso e residuo em 1/254, para que o
  erro da quantizacao do x caiba na cota sem inflar a lista), `SB float2 [m][nrows]`, max de S - B por bloco.
- B (`v0e_cand_n*`): L = max (S - B); entra na lista a linha com S + B >= L (ate VH_CAP = 32768 por coluna).
- C (`v0e_exact_n*`): Q6_K exato das candidatas e argmax por coluna (atomicMax de (chave, ~linha)); saida `id int[m]` (-1 sem candidata),
  `val f32[m]` (o logit exato), `n int[m]` (tamanho da lista; **n > 32768 = estouro: o chamador usa a cabeca cheia**).

Medida em 150000 das 248320 linhas (fatia de 240 MiB + plano 167 MiB; o vocabulario inteiro estoura os 640 MiB), x REAIS (64 passos
de `QR_HEAD_DUMP`), extrapolado linearmente (x1,655):

| m | A us (fatia) | total us (fatia) | total ms (vocab inteiro) | GB/s do plano na triagem |
|---|-----|-----|-------|-----|
| 1 | 210 | 224 | 0,371 | 833 |
| 2 | 222 | 239 | 0,395 | 790 |
| 4 | 328 | 358 | 0,592 | 533 |
| 8 | 536 | 591 | **0,979** | 327 |

Numerica contra o T = 1 (`Fast::gemv` Q6_K): argmax igual em 64/64 colunas, para todas as m; o logit e igual ao bit em 58/64 (nas outras
a diferenca e de ULP da ordem da dobra; nenhum argmax muda). Candidatas por coluna: mediana ~6900 de 150000, max 83640; 4 de 64 colunas
estouram a lista (voltam para a cabeca cheia).

Onde vai o tempo: m <= 2 e banda (plano de 4 bits, 833 GB/s). A partir de m = 4 e computacao: 8 colunas x 2 termos x 4 dp4a por grupo de 16
elementos; o piso de banda seria 0,33 ms. Dois achados no caminho:

1. A cota com o x em int8 de UM termo (erro 245 xd) deixava ~39000 candidatas (26 %) com x reais: o x tem outliers (xd = amax / 127 grande), e o
   termo de quantizacao vira o dobro da cota do plano. Dois termos de int8 baixam para ~6900 ao custo de 40 % a mais na triagem em m = 8.
2. O S6 chega a 1818 candidatas de 248320 porque tem o passo B (5o bit, erro 0,5 em vez de 1,5). **Nao implementado aqui**: com ele a lista
   cairia 3 a 10x e as estouradas sumiriam, mas e um passo a mais lendo o plano de 5o bit das candidatas (62 MB inteiro, ou gather).

Limites: so greedy (k' = 1). Sampling (k' = top_k + 1, plano de 5 bits no passo A, como o `s6_hscr5`) nao esta feito. Os logits fora da
lista nao existem (so os das candidatas, `clog [m][32768]`); o `--vcheck` que precisa do vetor inteiro ainda cai na cabeca cheia.

## 3. PLE (m colunas)

`blk.1.ple_key` BF16 [2048 -> 8192] e `ple_value` BF16 [2048 -> 2048], 40 MiB, piso 47,4 us, um lancamento de 82 blocos de 512 threads (x em smem).
Saida `key f32[m][8192]`, `value f32[m][2048]`; erro relativo contra f64 <= 5,8e-7.

| m | us | GB/s |
|---|-----|-----|
| 1 | 51,0 | 823 |
| 2 | 51,0 | 822 |
| 4 | 52,4 | 801 |
| 8 | 57,9 | 724 |

A injecao (`ple_gate_t` + `ple_conv_t` + `ple_hist_t`, 3 lancamentos) custa 7,2 / 7,3 / 7,5 / 8,3 us em m = 1 / 2 / 4 / 8.
Em m = 8 o PLE (58 us) so passa a barra de 0,06 ms contando sem a injecao.

## O que a V2 precisa

- `V0e::new()`, `route(s, m, 1, w, wg, x, sx, lg, ids, wts, sgate, done)`: `w` = F32 [256][2048] do GGUF, `wg` = F32 [2048], `x` f32 [m][sx];
  `lg` f32 [m][260] de scratch, `done` u32 zerado (o ultimo bloco o devolve a 0). m = 3 usa o kernel de 4 colunas; m = 5..7, o de 8.
- `ple(s, m, 82, wk, wv, x, sx, key, value)`.
- Cabeca: `hs_build` monta os planos na carga (o S6 ja os tem em LP); `head(nt, nsm)` -> `VHead::run(s, m, m4, mw, x, sx, stages)`; saidas
  `id`, `val`, `n`, `clog`. Contrato: `n[col] > 32768` ou `id < 0` -> cabeca cheia.
- Proximos passos para fechar o portao: (a) passo B de 5 bits no M = 8 (corta a lista e o custo da lista, nao a triagem), (b) triagem do m = 8
  em duas passadas de 4 colunas ou x em f16/dp4a com 1 termo fora dos grupos com outlier, (c) roteador: x em smem por bloco em vez de float4 por
  iteracao no L1.

## Reproduzir

```
QR_CUDA_ARCHS=86 cargo build --release -p king-model --example v0e_bench --example king
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
G="env KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh"
$G target/release/examples/v0e_bench.exe route  > logs/v0e_route.txt
QR_HEAD_DUMP=logs/hx.bin $G target/release/examples/king.exe --prompt logs/p.txt -n 100 > logs/v0e_dump.txt   # x reais da cabeca
VE_X=logs/hx.bin $G target/release/examples/v0e_bench.exe head > logs/v0e_head.txt                           # VE_ROWS=150000 por padrao
$G target/release/examples/v0e_bench.exe ple    > logs/v0e_ple.txt
```
