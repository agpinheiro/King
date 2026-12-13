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

## Rodada 2 (refino de 5 bits, 2 passadas, x do roteador na smem)

Resultado: **soma em m = 8 = 0,380 + 1,057 + 0,058 = 1,50 ms; o portao (1,2 ms) continua sem passar**, e as duas metas parciais
(cabeca <= 0,6 ms, roteador <= 0,35 ms) tambem nao. O que fechou: a lista nunca mais estoura.

### Cabeca (m = 8, vocabulario inteiro por extrapolacao x1,655; tempo medio sobre os 8 blocos de 8 colunas reais, nao so o primeiro)

Passa a ser 5 etapas: A triagem de 4 bits, B lista (S + B >= L), **B2 refino de 5 bits** (`v0e_ref_n*`: S5 = S + corr com o plano m1,
cota 0,5 em vez de 1,5; L2 = max (S5 - B5) por atomicMax), **B3 lista final** (`v0e_cand2_n*`), C Q6_K exato (`v0e_exact_n*`). VH_CAP = 262144
(>= nrows: a lista nao estoura por construcao). O refino le so ~280 B por linha candidata (m1 + escalas), contra 1680 B do Q6_K.

| config | lista 4 bits (media) | lista final (media / max) | estouro | A (fatia) | ate B3 | total medio (fatia) | **total, vocab inteiro** |
|---|---|---|---|---|---|---|---|
| dois termos, 1 passada, refino (`d2r`, padrao) | 6894 | 5 / 32 | **0 de 64** | 547 us | 572 us | 639 us | **1,057 ms** |
| dois termos, sem refino (`d2n`) | 6894 | 6894 / 83640 | 0 (cap alto) | 547 | 569 | 704 | 1,165 ms |
| um termo int8, refino (`d1r`) | 39059 | 58 / 873 | 0 | 370 | 618 | 700 | 1,158 ms |
| dois termos, 2 passadas de 4 colunas (`d2p`) | 6894 | 5 / 32 | 0 | 674 | 708 | 758 | 1,255 ms |

Para m = 1 / 2 / 4 (`d2r`): 0,377 / 0,416 / 0,637 ms. Numerica: argmax igual ao T = 1 em 64/64 colunas, logit igual ao bit em 58/64
(mesmas 6 de antes, diferenca de ULP). A lista final de mediana 5 (max 32) confirma a media de 1818 do S6 como ordem de grandeza (a fatia tem
0,6 do vocabulario).

Leituras:
- O refino faz o que o S6 faz: tira ~7000 candidatas para ~5 e zera os estouros. Mas candidatas nunca foram o gargalo: a exata em si e barata,
  e o refino ganha so ~0,11 ms (d2n -> d2r) e a garantia de nao estourar.
- **O custo e a triagem A, que em m = 8 e de computacao (320 GB/s do plano, piso 840)**: por (grupo de 16, coluna) cada lane faz 8 dp4a
  (dois termos) e 3 leituras de smem de 16 B. Um termo int8 deixa a triagem 33 % mais rapida (370 us), mas a cota 245 xd (x com outliers) enche a
  lista (39 mil) e o refino, que herda o erro de quantizacao do x, nao a recupera: perde no total. Duas passadas de 4 colunas leem o plano
  duas vezes e o A de 4 colunas ja nao e de banda (337 us cada): pior.
- O que sobra para a V2 / proxima rodada: reduzir o custo por (grupo, coluna) da triagem, que e o unico item que importa (A = 547 de 639 us). Candidatos:
  processar 2 tiles por leitura de x da smem (divide as 3 leituras por tile; precisa de registradores, hoje 120), ou trocar dp4a por mma
  m16n8k16 s8 (8 colunas = n8 de graca; a escala d sc por grupo exige um acumulador por g16).

### Roteador (x na smem)

`v0e_routes_n*_w*` (`V0e::route_s`): o x de todas as colunas vai uma vez para a smem do bloco, uma linha por warp, `nw` warps por bloco, e o top-8 se
reparte entre os warps.

| m | rpw 1 (antes) | smem nw = 4 | smem nw = 8 | smem nw = 16 |
|---|------|------|------|------|
| 1 | 5,86 us | 6,07 | 6,16 | 6,36 |
| 2 | 6,56 | 6,78 | 6,36 | 6,64 |
| 4 | 7,89 | 7,90 | 6,99 | 7,59 |
| 8 | 12,59 us (0,503 ms) | 11,57 | **9,50 us (0,380 ms)** | 10,85 |

Melhor: nw = 8 (0,380 ms em m = 8; 0,247 / 0,255 / 0,279 ms em m = 1 / 2 / 4, igual ao antes em m <= 2). Numerica igual (ids iguais, max|dw| 1,6e-7).
Falta 0,03 ms para a meta de 0,35 ms: o resto e latencia (carga de 64 KB de x por bloco antes da primeira FMA e a cauda do ultimo bloco).

### Soma em m = 8

| peca | antes | rodada 2 |
|---|---|---|
| roteador | 0,505 | 0,380 |
| cabeca | 0,979 | 1,057 (medida honesta: media dos 8 blocos; a de antes media so o primeiro bloco, de listas pequenas) |
| PLE | 0,058 | 0,058 |
| soma | 1,54 | **1,50** |

Reproduzir a cabeca: `VE_CFG=d2r|d1r|d2p|d2n VE_X=logs/hx.bin ... v0e_bench.exe head`; o roteador mede as variantes smem (`rpw` 104, 108, 116 na tabela do bench).
Assinatura nova: `VHead::run(s, m, m4, m1, mw, x, sx, stages)` (m1 = plano do 5o bit de `hs_build`; stages 1 A, 2 + lista, 3 + refino e lista final, 4 tudo);
campos `two_term`, `two_pass`, `refine`; `n` tem 16 inteiros: [0..8) lista final, [8..16) lista de 4 bits.
