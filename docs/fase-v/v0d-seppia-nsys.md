# V0d: orçamento por etapa da rodada do seppia (nsys, 2026-12-13)

Medida do **seppia v0.6.4 (`cu134`)** nesta RTX 3090, com Nsight Systems, para quem for escrever os kernels de verificação
da Fase V (`docs/seppia-estudo.md` §3, §7). Só se estuda e se mede; nenhum código do seppia entra no King (BUSL).

Convenções: **medido** = saiu do trace; **estimado** = conta de bytes ou hipótese, e diz qual. Todos os tempos são de
kernel no trace do nsys (que adiciona algum custo: o ciclo da rodada deu 10,7 ms aqui contra 9,2–11,2 ms medidos sem nsys
no estudo, mas o tempo dos kernels em si não muda de forma relevante; o T=1 do trace, 6,0–6,3 ms, bate com os 157 t/s do
estudo).

## 0. Achados mais úteis

1. **O V(8) do seppia é 9,1 ms (curto) a 9,8 ms (29k); o T=1 dele é 6,0–6,3 ms.** Os 3,1–3,5 ms extras de 8 colunas
   vêm de poucas etapas: MoE gate/up (+1,5 a +1,6 ms), MoE down (+0,7), recorrência GDN (+0,45) e HC (+0,2). Atenção,
   densos e cabeça praticamente não crescem com m. O King gasta 17,5–19,6 ms nesse mesmo V(8).
2. **O MoE de 8 colunas lê ~38 experts únicos por camada, e roda a ~800 GB/s.** O tempo (2,12 ms gate/up, 1,11 ms down,
   a 800 GB/s) implica U≈38 de 64 slots; os dois kernels dão o mesmo U, o que confere. Isso é o piso do MoE: ~2,6 GB de
   experts por V(8). Somado aos ~2,1 GB densos, a rodada lê ~4,7 GB: **piso de ~5,3 ms a 884 GB/s**, e o seppia faz 9,1.
3. **~3,4 ms dos 9,1 ms são kernels pequenos limitados por latência, não por bytes:** HC (160 kernels, 1,24 ms, 262
   GB/s), recorrência GDN (0,75 ms; 7,4 µs/camada em T=1 vira 19,8 µs com 8 passos sequenciais), roteador, expert
   compartilhado, gates, hc_post, quantiza-x do MoE. Os kernels de peso grande (qkv, saída, cabeça, MoE) já estão em
   550–800 GB/s. Quem reescrever a verificação ganha mais fundindo/paralelizando essas etapas pequenas do que apertando os
   gemv grandes.
4. **Larguras 2 e 3 são as ruins** (8,0 e 8,8 ms, contra 7,2 ms em m=4): os densos caem num caminho dp4a (proj. GDN
   1,5 ms contra 0,8 ms, cabeça 0,9 ms contra 0,5 ms, HC 1,5 ms). Do m=4 em diante é o caminho MMA e o custo cresce
   ~0,45 ms por coluna.
5. **Verificação em árvore: desligada.** O KV fp8 não muda quase nada na atenção (§4).

## 1. Método

- `seppia serve ... --drafter dflash2 --quant kv=int8 --ctx 65536` (e `--drafter none` para o T=1), exatamente como em
  `docs/seppia-estudo.md` §2, sob `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`, **sob o lock da GPU**. Um
  servidor por vez, ~21 GiB; ≥ 1,5 GiB livres conferidos antes (livre: 2,9–3,5 GiB com o servidor no ar).
- Pedidos: `warmup` (32 tokens), `new` (63 tokens de prompt, 400 gerados com DFlash2 / 200 sem) e `deep-new` (29.115 de
  prompt, 300 / 200 gerados), greedy, sem raciocínio. 4 s de pausa entre eles, para separar os pedidos no trace.
- Traces (gitignored): `logs/v0d/dflash2.nsys-rep` (10 MB) e `plain.nsys-rep` (12 MB), exportados para `.sqlite` (28 e 39 MB).
- Rodada de verificação = um lançamento de CUDA graph com ≥ 80 `hc_post_combine`; a **largura m é a grade do
  `hc_post_combine` dividida por 4** (confere com a grade z do `gqa_decode_tc_split`). Cada lançamento tem o próprio
  `correlationId`; os nós de kernel aparecem um a um (`--cuda-graph-trace=node`). Os grafos de memcpy/memset não existem:
  os grafos só têm kernels.
- Categoria = nome do kernel + papel dentro do bloco (blocos entre dois `hc_post_combine`): um `gemv` genérico é "proj.
  entrada" ou "gates" no bloco GDN, "QKV" ou "indexador" no bloco de atenção, "expert compartilhado" depois do swiglu, etc.
- Bytes para GB/s: tamanhos dos tensores do GGUF (`tools/seppia/gguf_sizes.py`, leitor mínimo de cabeçalho). Regras:
  tensores BF16 contam como int8 (o seppia requantiza o denso para int8: o gemv do `ple_key` daria 1,5 TB/s com BF16, o
  que é impossível); os outros contam no tamanho nativo do GGUF (Q5_K, Q6_K, Q8_0, IQ4_XS, Q4_K).
- A tabela cobre o último pedido de cada tipo; o primeiro lançamento de cada largura inclui efeito de aquecimento, o que
  pesa pouco nas larguras com dezenas de lançamentos.

## 2. Orçamento por etapa

Tempo de kernel em µs **por lançamento do grafo de verificação** (as 40 camadas somadas). T=1 vem do `--drafter none`
(199 lançamentos por pedido); m=8 vem do DFlash2 (`new`: 34 lançamentos de m=8; `deep-new`: 18). "Curto" = contexto
< 2.048 tokens (atenção densa, 686 nós em T=1 e 726 em m=8); "29k" = 29 mil tokens (QSA esparso, 726 e 766 nós).

| categoria | kernels (T=1 / m=8) | T=1 curto | T=1 29k | m=8 curto | m=8 29k | marginal curto | marginal 29k |
|---|---|---|---|---|---|---|---|
| MoE: gate/up | 40 / 40 | 614 | 616 | 2123 | 2220 | +1509 | +1604 |
| HC pré (silu + mistura) | 160 / 160 | 1029 | 1021 | 1240 | 1217 | +211 | +196 |
| MoE: down | 40 / 40 | 421 | 414 | 1107 | 1169 | +686 | +755 |
| GDN: proj. entrada (qkvz) | 30 / 30 | 978 | 960 | 930 | 921 | -48 | -39 |
| GDN: conv1d + recorrência | 60 / 60 | 280 | 278 | 747 | 732 | +467 | +454 |
| Atenção: núcleo (prep, KV, decode, reduce) | 50 / 50 | 338 | 333 | 379 | 683 | +41 | +350 |
| Cabeça: HC final + LM head | 4 / 4 | 612 | 610 | 528 | 523 | -85 | -87 |
| Expert compartilhado (gate/up + down) | 80 / 80 | 357 | 357 | 420 | 413 | +63 | +56 |
| GDN: proj. saída | 30 / 30 | 409 | 407 | 405 | 403 | -4 | -4 |
| Indexador QSA | 10 / 10 (50 em 29k) | 33 | 355 | 41 | 349 | +8 | -6 |
| MoE: roteador | 40 / 40 | 253 | 251 | 319 | 312 | +67 | +61 |
| Atenção: proj. QKV | 10 / 10 | 268 | 266 | 268 | 266 | 0 | 0 |
| HC pós (combine) | 80 / 80 | 190 | 190 | 212 | 209 | +22 | +19 |
| GDN: gates (beta/alpha) | 30 / 30 | 73 | 73 | 147 | 144 | +74 | +71 |
| Atenção: proj. saída | 10 / 10 | 126 | 132 | 130 | 129 | +5 | -2 |
| MoE: quantiza x | 0 / 40 | 0 | 0 | 78 | 76 | +78 | +76 |
| PLE / embedding / norma | 12 / 12 | 52 | 51 | 61 | 60 | +9 | +9 |
| **total (soma dos kernels)** | 686 / 726 (726 / 766 em 29k) | **6033** | **6314** | **9133** | **9825** | +3100 | +3511 |

Notas: (a) a "Atenção núcleo" e o "Indexador" em 29k mudam de kernel: o QSA esparso (`qsa_idx_prep`, `qsa_score_blocks`,
`qsa_select_topk_fused`, mais 2 `gemv` do indexador) soma +40 nós, e o `gqa_decode_tc_dense_m` vira `gqa_decode_tc_split`
(45 µs por camada em m=8, 18 µs em T=1). O orçamento de índice é fixo (2.048 tokens, blocos de 4), então a atenção a 29k
custa +0,35 ms por rodada e **não cresce com o contexto depois disso**. (b) "Cabeça" em T=1 usa `gemv_dp4a` (598 µs) e em
m=8 `gemv_mma_q6k_cpasync` (508 µs); o LM head Q6_K de 417 MB é lido uma vez para as 8 colunas.

Kernels individuais (m=8, 29k; µs por lançamento / µs por chamada): `moe_up_q8_multi_cpasync` 2220 / 55,5;
`moe_down_q4k_s8_sb_db` 1169 / 29,2; `gemv_mma_q5k_cpasync` (proj. GDN) 921 / 30,7; `gemv_silu_q8_mma_16` 630 / 7,9;
`gemv_gated_mix_mma_q6k_16col` 587 / 7,3; `recurrent_step_norm_gated_128_q8` 581 / 19,4; `gemv_mma_q6k_cpasync` (LM head)
508; `gqa_decode_tc_split` 454 / 45; `gemv_mma_q8_split` (saída GDN) 403 / 13,4; `router_softmax_256_fused` 312 / 7,8;
`gemv_swiglu_q8_mma_split` 270 / 6,7; `qsa_select_topk_fused` 186 / 18,6; `hc_post_combine_vec8` 209 / 2,6.
Lista completa em `logs/v0d/dflash2-rounds.txt` e `plain-rounds.txt`.

### 2.1 Custo por largura (verificação, µs por lançamento)

| m | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| curto | 6082 | 7639 | 8527 | 7202 | 7828 | 8212 | 8691 | 9133 |
| 29k | 6375 | 8164 | 9012 | 7804 | 8381 | 8853 | 9218 | 9825 |
| lançamentos (curto / 29k) | 1 / 1 | 1 / 8 | 8 / 14 | 17 / 11 | 13 / 11 | 21 / 4 | 10 / 10 | 34 / 18 |

(m=1 do DFlash2 é 1 lançamento; o T=1 de verdade é a coluna "T=1" da tabela acima.) Por categoria, o que sobe de m=4 para
m=8 (curto): MoE gate/up +770, MoE down +370, recorrência +280, atenção +100; o resto fica quase parado. O que explica
m=2 e m=3: proj. GDN 1486 / 1401 (m=4: 811), cabeça 915 / 907 (507), HC 1200 / 1514 (1096), MoE down 759 / 998 (739).

### 2.2 Ciclo da rodada com o DFlash2 (m=8, µs por rodada, média; entre parênteses, mediana)

| etapa | curto | 29k |
|---|---|---|
| verificação (grafo do alvo) | 9133 | 9825 |
| rascunhador DFlash2 (grafo de 77 nós) | 898 | 1001 |
| DFlash2: KV do contexto (grafo de 12 nós) | 64 | 63 |
| kernels fora de grafo (rollback GDN, argmax, aceitação, set_params) | 83 (rollback só nas rodadas com rejeição) | 65 |
| cópias (3 H2D ~6 KB, 3 D2H ~40 B, 1 D2D ~80 KB) | 12 | 12 |
| vazio da GPU na rodada (CPU lendo o resultado e lançando o próximo) | 560 (539) | 2594 (668) |
| **ciclo, início a início** | **10740** | **13548 (mediana 11786)** |

A média de 29k tem poucas rodadas com parada longa de CPU (as primeiras depois do prefill); a mediana é o número a usar.
Com o rascunhador, o ciclo do trace fica ~1,6 ms acima da verificação; sem nsys o estudo mediu 9,2–11,2 ms por rodada
(`docs/seppia-estudo.md` §2), então o custo de rascunho + vazio é ~1,5–2 ms por rodada.

## 3. GB/s estimado

Bytes de peso por lançamento ÷ tempo (`tools/seppia/nsys_bw.py`; bytes iguais em T=1 e m=8, porque o peso é lido uma vez
para todas as colunas). Curto, `new`:

| categoria | MB lidos | µs T=1 | GB/s T=1 | µs m=8 | GB/s m=8 |
|---|---|---|---|---|---|
| Cabeça (LM head Q6_K + HC final) | 422 | 612 | 689 | 528 | **799** |
| Atenção: proj. QKV (Q8_0) | 214 | 268 | **797** | 268 | **798** |
| Atenção: proj. saída (Q8_0) | 95 | 126 | 755 | 130 | 728 |
| GDN: proj. saída (Q8_0) | 267 | 409 | 654 | 405 | 661 |
| GDN: proj. entrada (Q5_K) | 519 | 978 | 531 | 930 | 558 |
| MoE gate/up (IQ4_XS), T=1: 8 experts | 357 | 614 | 581 | 2123 | U≈38 a 800 GB/s |
| MoE down (Q4_K), T=1: 8 experts | 189 | 421 | 449 | 1107 | U≈38 a 800 GB/s |
| HC pré (down_inject Q8_0 + up Q6_K) | 324 | 1029 | 315 | 1240 | 262 |
| Expert compartilhado (Q8_0) | 136 | 357 | 381 | 420 | 324 |
| Roteador (F32) | 86 | 253 | 340 | 319 | 269 |
| Indexador QSA (BF16 como int8) | 14 | 33 | 434 | 41 | 353 |
| PLE (ple_key/value como int8) | 21 | 52 | 404 | 61 | 346 |
| GDN: gates | 4 | 73 | 57 | 147 | 28 |

O resto (recorrência GDN: o estado f32 de 32×128×128 é 2,1 MB por camada, ~126 MB lidos e escritos por rodada: 568 GB/s em T=1,
**217 GB/s em m=8**; `hc_post`, `quantiza x`, atenção) não é banda. Conta de piso para m=8: ~2,1 GB densos + ~2,6 GB de
experts (U≈38) = ~4,7 GB, ou ~5,3 ms a 884 GB/s e ~5,9 ms a 800 GB/s. Somando o que cada categoria perde para 884 GB/s
(curto): HC 0,87 ms, recorrência ~0,6, proj. GDN 0,34, expert compartilhado 0,27, roteador 0,22, gates 0,14, hc_post 0,21,
quantiza-x 0,08, atenção/indexador ~0,4 (29k: ~1,0): **~3,4 ms de perda**, e é essa a conta do 9,1 ms contra o piso de 5,3.

Ressalvas: (1) o U do MoE com m=8 é inferido pelo tempo, não medido (o trace não tem o número de experts); os dois kernels
dão U=38 e U=40 (29k) a 800 GB/s, e a 700 GB/s seria U=33–35. (2) Não sei se o seppia lê o denso Q5_K/Q8_0 nativo ou
requantizado; o tempo igual de `gemv_dp4a` (T=1) e `gemv_mma_q5k_cpasync` (m=8) na proj. GDN (31–32 µs) sugere o mesmo
tamanho de leitura. Em int8 (25 MB em vez de 17,3 MB por camada), a proj. GDN iria a 780 GB/s.

## 4. Respostas

**A verificação em árvore estava ligada?** Não. O trace não tem nenhum kernel de árvore (`selector_tree_kernel`,
`verify_accept_tree_*`, máscara de árvore); só `selector_walk_kernel`, `greedy_accept_kernel` e `gqa_decode_tc_*` lineares, e
cada largura m usa um grafo próprio de 726 nós (não há grafos por forma de árvore). Os 9–11 ms do estudo são de
**verificação linear de blocos de 8**. O código (`src/models/qwen4/spec.cpp:473`) exige `!embed_on_host`, PLE por UVA
(`ple_uva_dev_ptr`) e KV fp8/bf16/sealed. A hipótese mais provável é o PLE: o trace mostra 3 cópias H2D pequenas por rodada
(o `stage_ple_from_history`, 6–7 KB) em vez de UVA, e o log do estudo traz `host_pin_pageable(low_host_ram)`, ou seja, a
memória pinada não coube. Isso é inferência: o log do seppia sob o nsys foi perdido (o nsys engole a saída), então não há a
linha explícita. Fica a ressalva de que, com árvore (Linux, RAM pinada), o seppia pode fazer mais.

**O KV saiu fp8 apesar de pedir int8, o que muda na atenção?** Não é falha: `resolve_kv_format`
(`src/models/qwen4/arch.h:79`) mapeia `int8` e `k8v4` para `fp8` de propósito (e `int4/fp4/tq4` para `seal4`). Na atenção:
só 10 das 40 camadas têm atenção (as outras 30 são GDN, com estado f32 e sem KV), são 2 cabeças KV de 256, ou 1 KB por
token por camada em fp8 (K+V). A atenção densa nunca passa de 2.048 tokens e o QSA esparso lê no máximo 2.048 tokens, então
**o KV lido por rodada tem teto de ~20 MB** (~25 µs a 800 GB/s), e o `gqa_decode_tc_split` leva 18 µs (T=1) a 45 µs (m=8) por
camada: é limitado por latência/computação, não por banda de KV. O formato fp8 pesa na decodificação (Ampere não tem
conversão fp8 em hardware, sm_86) e na VRAM (660 MiB a 64k), não na banda. Para o King (q4_0, 0,56 B/elemento), isso diz
que o formato do KV não é o gargalo da verificação; o que custa é a quantidade de kernels e a divisão do trabalho.

**Quantos nós de grafo, e quanto de vazio entre kernels por rodada?** Uma rodada com DFlash2 = **3 lançamentos de grafo
sem nós de memcpy**: verificação de 726 nós (curto) ou 766 (29k), rascunhador de 77 nós, KV do contexto de 12 nós, mais ~4
kernels fora de grafo (`rollback_recurrent_batched`, `argmax_fast`, `greedy_accept`, `set_params`) e 7 cópias pequenas:
**~820 nós de kernel por rodada (curto), ~860 (29k)**. O T=1 sem rascunhador é 1 grafo de 686 (curto) ou 726 (29k) nós.
Dentro do grafo de verificação (m=8, 29k, 54 lançamentos): soma dos vazios positivos **197 µs por lançamento (2,0 %)**; 485
transições têm < 0,5 µs (total 37 µs), 45 têm ~3,3 µs (149 µs, onde o PDL não encadeia: `silu`→`gated_mix`, `hc_post` e o
anterior, `quantiza`→`moe_down`, proj. GDN→gates, roteador→`moe_up`, swiglu→down) e 207 se sobrepõem em -12 µs no total.
Entre grafos na rodada, a GPU fica parada ~0,54 ms (curto, 5 %) a 0,67 ms (29k, mediana): a CPU lê a aceitação e lança a
próxima. Em resumo: o seppia não ganha por ter pouco vazio; ele ganha porque cada etapa é grade cheia e o MoE lê a união
dos experts uma vez.

## 5. Reproduzir

```sh
cd E:/DEV/King-wt/ke-v0d   # ou qualquer worktree com tools/seppia
export KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock
M=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf; SEPPIA=<seppia.exe do release v0.6.4 cu134>
sh tools/gpulock.sh sh tools/seppia/prof_srv.sh dflash2 8098 "warmup:32 new:400 deep-new:300" $SEPPIA serve $M \
  --drafter dflash2 --drafter-path E:/models/Qwen4-35B-A3B-Dflash2 --quant kv=int8 --ctx 65536 --port 8098
sh tools/gpulock.sh sh tools/seppia/prof_srv.sh plain 8098 "warmup:32 new:200 deep-new:200" $SEPPIA serve $M \
  --drafter none --quant kv=int8 --ctx 65536 --port 8098
NSYS="C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
for t in dflash2 plain; do "$NSYS" export --type sqlite --force-overwrite true -o logs/v0d/$t.sqlite logs/v0d/$t.nsys-rep; done
python tools/seppia/nsys_rounds.py logs/v0d/dflash2.sqlite warmup,new,deep-new --kernels 8 > logs/v0d/dflash2-rounds.txt
python tools/seppia/nsys_rounds.py logs/v0d/plain.sqlite warmup,new,deep-new --kernels 1 > logs/v0d/plain-rounds.txt
python tools/seppia/nsys_table.py logs/v0d/plain-summary.json logs/v0d/dflash2-summary.json
python tools/seppia/nsys_bw.py $M logs/v0d/dflash2-summary.json new logs/v0d/plain-summary.json
python tools/seppia/nsys_gaps.py logs/v0d/dflash2.sqlite 80 200 8
```

Scripts: `prof_srv.sh` (sobe sob nsys, manda os pedidos, para; confere ≥ 1,5 GiB livres), `prof_client.py`, `nsys_rounds.py`
(rodadas, categorias, ciclo, cópias), `nsys_table.py`, `nsys_bw.py`, `nsys_gaps.py`, `gguf_sizes.py`. A rodada inteira
(subida + 3 pedidos + parada) leva ~2 min com o lock seguro. `cmp_client.py`, `run_srv.sh` e `report.py` são os do estudo.

## 6. Limites desta medida

- Um trace por modo, com 400/300 tokens por pedido: as larguras raras (m=1, 2, 6) têm poucos lançamentos.
- O nsys no Windows/WDDM não coleta CPU; o vazio entre rodadas inclui tempo de CPU + sincronização, sem separá-los.
- O release v0.6.4 roda sem as dicas de L2 (`l2_hints=OFF`), sem árvore e com KV fp8; o `main` do seppia é ~5 % mais rápido
  segundo o laboratório.
- `ncu` não funciona aqui (ERR_NVGPUCTRPERM), então não há ocupação nem bytes lidos reais por kernel: os GB/s são
  estimativas de bytes do GGUF ÷ tempo.
