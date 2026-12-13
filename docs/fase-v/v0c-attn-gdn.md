# V0c: atencao de m colunas e GDN de m passos (microbench)

Dados sinteticos (KV q4_0, PK e q aleatorios; a sobreposicao da selecao entre colunas e controlada por `sigma`). Sem projecoes qkv/indexador e sem
escrita/quantizacao do K/V novo (isso e V0b). Caminho denso (<2k) nao coberto. Exatidao relaxada (D1). Camadas com buffers distintos (L2 fria), grafo CUDA de 10 (atencao) ou 30 (GDN) camadas.

## Pisos de bytes

- Atencao: 576 B de KV por celula e camada (K+V, 2 cabecas). Uma coluna a 29k: 2048 celulas = 1,13 MiB; PK (indexador) 1,77 MiB. Piso a 884 GB/s: 1,77+1,13 MiB ~ 3,3 us por camada com m=1; com m colunas, 1,77 MiB + uniao dos pools (1,29x em m=2, ~1,0x a 3,9x em m=8 conforme sigma 0..1) ~ 3,8 a 11 us. 10 camadas: 0,04 a 0,11 ms.
- GDN: S f32 = 2 MiB por camada. Ler+gravar = 4 MiB = 4,7 us/camada (0,14 ms nas 30). Gravar S das m colunas (checkpoints) = (m+1)x2 MiB.

## Medido (us por camada; ms por passo = 10 camadas de atencao, 30 de GDN)

Atencao (indexador scores + select + atn parcial + juncao; cadeia em grafo, S=16 fatias):

| ctx | m | cadeia us/camada | ms/passo (x10) | part us |
|---|---|---|---|---|
| 29000 | 1 | 38,7 | 0,39 | 13,7 |
| 29000 | 2 | 41,7 | 0,42 | 16,6 |
| 29000 | 4 | 47,7 | 0,48 | 20,8 |
| 29000 | 8 | 67,2 | 0,67 | 37,6 |
| 4100 | 1 | 26,7 | 0,27 | 11,5 |
| 4100 | 2 | 25,1 | 0,25 | 11,9 |
| 4100 | 4 | 35,0 | 0,35 | 20,9 |
| 4100 | 8 | 54,3 | 0,54 | 37,7 |

m=8, 29k, por sigma (uniao 1,0x / 3,9x / 6,1x de uma coluna): 67,0 / 68,0 / 71,9 us. S=32 e pior que S=16. Seletor: 17 us fixos (a 29k), 8 us a 4k. Nos de grafo vazios: ~0,75 a 1,2 us.
Referencia: S6 gasta ~45 us por coluna e camada (m=8: ~360 us/camada, ~3,6 ms/passo); seppia (V0d, m=8 29k): ~68+35 = ~100 us/camada, ~1,03 ms/passo. O caminho novo e 5x mais rapido que o S6 e ~1,5x mais rapido que o seppia, mas ~6x acima do piso de bytes.

GDN (30 camadas, f32; todas as variantes conferidas contra a cadeia m=1: erro 0 em y e S, duas rodadas, a=2 e 4):

| m | T=1 | m passos sem rollback | S6 (grava col 0 + commit) a=3 | preguicoso (lazy) | checkpoints (m gravacoes) |
|---|---|---|---|---|---|
| 2 | 0,32 | 0,34 | 0,46 (a=1) | 0,38 | 0,38 |
| 4 | 0,32 | 0,41 | 0,59 | 0,48 | 0,63 |
| 8 | 0,35 | 0,65 | 0,82 (0,72..0,89) | 0,75 | 1,10 |

(ms por passo.) m=8 lazy = 24,4 us/camada; seppia 19,8 us/camada (sem rollback). O "m=1 checkpoints 0,26" e artefato do modo (nao escreve S de fato).

## Rollback escolhido: commit preguicoso (MODE 2)

A regra delta e posto 1: S_j = d_j S_{j-1} + k_j (x) delta_j. O passo guarda por coluna k_j, d_j, delta_j (m x 128 por cabeca) e **nao grava S**; o prologo da proxima rodada le o `a` aceito (device) e aplica as atualizacoes pendentes 0..a ao carregar S, depois grava S uma vez; o estado do conv e igual (reaplica das entradas da rodada anterior). Custo: uma leitura e uma escrita de S por rodada (= T=1), sem passada de recomputo, mesma ordem aritmetica da cadeia (exato, erro 0 medido), independente de `a`. Contra o S6: ele grava S depois da coluna 0 e faz segunda passada de leitura+escrita no commit (0,72 a 0,89 ms conforme a); contra checkpoints: 1,10 ms. O lazy fica em 0,75 ms, constante.

## Portao

- GDN m=8 + rollback <= 1,0 ms: **passa** (0,75 ms; piso ~0,14 ms de S + 8 passos sequenciais; limitado pela latencia da cadeia, ~217 GB/s efetivos, como o seppia).
- Atencao m=8 a 29k <= 1,3x piso + fixo: **nao passa**. 67 us/camada contra piso ~4 a 11 us; custo fixo razoavel ~4 nos x ~1,2 us + pre-atencao ~ 6 a 8 us. Diagnostico: `attn_part` cresce quase linear em m (13,7 -> 37,6 us) porque cada bloco (fatia, cabeca kv, coluna) refaz os tiles e usa so 8 das 16 linhas do tile mma; o KV vem da L2, entao nao e banda de DRAM. `ix_select` (17 us) e custo fixo grande por radix com atomicos na smem. Proximos passos (V2/otimizacao): variante B (lista uniao + mascaras, duas colunas por tile M=16, ~2x menos tiles), top-k em varios blocos, fundir scores+select. Mesmo assim a meta de ms/passo (0,67 ms a 29k m=8) ja cabe em V(8) <= 9,5 ms com folga.

## Integracao em V2

Buffers pendentes por camada GDN (k, d, delta, m colunas) e `a` em device; flush do estado antes de snapshots do cache de prompt ou troca para T=1; grafo CUDA por largura m; selecao por coluna: sel[col][516] (512 pools + pool da cauda), PK f16 [pool][128]; atencao em 4 nos (scores, select, part, comb).

## Reproduzir

```
tools/vbench/v0c/build.sh attn_m ; tools/vbench/v0c/build.sh gdn_m
tools/vbench/v0c/run.sh logs/v0c/all.log sh tools/vbench/v0c/all.sh
```
Log completo da medicao: `logs/v0c/all.log`. Argumentos: `attn_m [ctx m sigma S camadas iters check]`, `gdn_m [m camadas iters a check]`.
