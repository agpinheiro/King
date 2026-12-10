# Prefill: GDN em chunks, HC fundido e bloco de 2048 (branch `ke-pf`, 2026-12-08)

Objetivo: acelerar o prefill em lote do King (Qwen4-35B-A3B UD-IQ4_XS, RTX 3090) a partir dos ~3,5–3,9k t/s do `main`
`140d075`. O QEngine chega a ~10k t/s na mesma placa. Quatro mudanças, uma por commit, cada uma medida:

| commit | o que | desliga com |
|---|---|---|
| `80f3e4c` | GDN em chunks de 64 (forma WY/UT em tensor cores, portada do QEngine, MIT) | `QR_PF_GDN=0` |
| `d039f6a` | `hc_pre` fundido no write-back do MMQ Q6_K do `hc_up` | `QR_PF_HCE=0` |
| `df5296a` | o `post_norm` grava o `xn` já quantizado (q8_1 D4) para o MMQ do `hc_down` | `QR_PF_HCQ=0` |
| `0e30986` | bloco de até 2048 colunas; o `king-server` sobe para 2048 se a VRAM deixa | `QR_PREFILL_T=1024` |

## Resultado

A/B intercalado, 2 rodadas por variante, mesma sessão, KV q4_0, `king --pfbench warpeace.txt --ctx 40960`; t/s, média das
rodadas (as duas rodadas ficam a menos de 2 % uma da outra, exceto 32k em T 2048: 4273 / 4112):

| prompt | `main` 140d075 | ke-pf, T 1024 | ke-pf, T 2048 | ganho (T 2048) |
|---|---|---|---|---|
| 512 | 3352 | 3653 | 3643 | +9 % |
| 4096 | 3803 | 4358 | **4658** | +22 % |
| 16k | 3606 | 4099 | **4452** | +23 % |
| 32k | 3466 | 3929 | **4193** | +21 % |
| sessão: 16k no cache + 8k novos | 3374 | 3830 | **4124** | +22 % |

A linha de sessão (`--pfprefix 16384 --pflen 8192`) mede o pedido que volta ao cache do `king-server` com 8k tokens
novos. O `main` não tem `--pfprefix`; a coluna dele foi medida com o binário novo e as três opções desligadas
(`QR_PF_GDN=0 QR_PF_HCE=0 QR_PF_HCQ=0`, T 1024), que é a aritmética do `main`.

512 tokens ficam abaixo de 1024 colunas, então T 2048 não muda nada ali. O ganho do GDN em chunks vale a partir de 64
tokens no bloco.

## Perfil antes e depois

`QR_PF_PROF=1` (com sincronização por categoria, por isso o total fica ~15 % acima do tempo sem perfil), 4096 tokens:

| categoria | `main` | ke-pf T 1024 |
|---|---|---|
| hc (mix/norm/post) | 0,275 s · 24,7 % | 0,257 s · 26,0 % |
| densos | 0,150 s · 13,5 % | 0,152 s · 15,4 % |
| GDN | **0,202 s · 18,2 %** | **0,085 s · 8,6 %** |
| atenção | 0,101 s · 9,1 % | 0,105 s · 10,6 % |
| indexer QSA | 0,035 s · 3,2 % | 0,036 s · 3,6 % |
| roteador | 0,040 s · 3,6 % | 0,041 s · 4,2 % |
| experts | 0,253 s · 22,8 % | 0,259 s · 26,2 % |
| shared + PLE + cabeça | 0,051 s · 4,6 % | 0,051 s · 5,2 % |
| **total** | **1,110 s** | **0,987 s** |

O GDN cai de 18 % para 9 % (0,20 → 0,085 s em 4k). O HC perde as duas passadas extras sobre o `[T][8192]` por mix
(o `hc_pre_t` relendo o gate e o `mmq_quant_d4` relendo o `xn`), em 81 mixes por bloco. Pelo perfil por categoria o
ganho do HC é pequeno (0,275 → 0,257 s). No nsys, o `xn` quantizado tira 16,6 ms de `mmq_quant_d4` e põe 12,1 ms nos
`post_norm` (que agora gravam o q8_1), então o líquido é ~4 ms por 4k.

nsys, um prefill de 4096 tokens, T 1024 (soma por kernel):

| kernel | ms | % | chamadas × µs |
|---|---|---|---|
| `mmq_iq4_xs_m64` (experts gate/up) | 151,8 | 17,3 | 160 × 948 |
| `mmq_q8_0_j128` (densos) | 100,5 | 11,5 | 968 × 104 |
| `pf_fa` (atenção) | 99,0 | 11,3 | 40 × 2474 |
| `mmq_q4_k_m64` (experts down) | 88,5 | 10,1 | 160 × 553 |
| `mmq_q5_k_j128` (densos) | 81,5 | 9,3 | 120 × 679 |
| `mmq_q6_k_h128` (`hc_up` + `hc_pre`) | 64,8 | 7,4 | 320 × 202 |
| `gdn_chunk_scan` | 48,6 | 5,6 | 120 × 405 |
| `moe_post_norm_t` | 48,5 | 5,5 | 156 × 311 |
| `pf_sgemm_bf16` (PLE, indexer) | 37,5 | 4,3 | 48 × 782 |
| `pf_sgemm_nt` (roteador) | 35,6 | 4,1 | 160 × 222 |
| `hc_post_norm_t` | 24,6 | 2,8 | 160 × 154 |
| `mmq_quant_d4` | 18,9 | 2,2 | 1132 × 17 |
| resto (GDN conv/norm/prep, indexer, quant ds4, ...) | 74,9 | 8,6 | |
| **soma** (span 929,6 ms; o nsys pesa ~8 %) | **874,7** | | |

## Como cada mudança funciona

**GDN em chunks (`kernels/gdn_chunk.cu`, `gdn.rs`).** A recorrência token a token do `gdn_decode_t` vira a forma em
chunks de 64 do QEngine (`dn_chunk.cu`). `gdn_chunk_prep` calcula, para todos os chunks em paralelo,
`T = (I + L)^-1` (inversa triangular em blocos) e `A = M ∘ QKᵀ` com `mma` f16 e acumulação f32. `gdn_chunk_scan` percorre
os chunks de cada cabeça com a fatia do estado nos acumuladores do `mma`:

- `U = T R`, com `R = b (V − γ K S0ᵀ)` (forma residual);
- `O = γ Q S0ᵀ + (M ∘ QKᵀ) U`;
- `S_C = γ_C S0 + Uᵀ diag(γ_C / γ) K`.

O porte direto (`U = Ũ − W S0ᵀ`, com `W`, `Ũ` e `S0` em f16) piorava a PPL em ~1 %. A versão final parte K, Q, S0, R e U
em f16 alto + baixo (3 `mma` onde importa); só T e A ficam em f16. O teste `gdn_chunk_matches`, contra a recorrência
com estado inicial aleatório e até 1024 tokens, dá erro relativo 3e-5 no estado e 7e-4 na saída. O rascunho (8 KiB +
392 B por token) mora no `xn` e no `logits_r`, então não há VRAM nova. São 235 registradores, sem spill.

**`hc_pre` no MMQ do `hc_up` (`mmq_q6_k_h<J>`).** O `hc_up` gravava o gate `[T][8192]` e o `hc_pre_t` relia gate e `xn`
para `a[e] = ¼ Σ_s xn[s][e] · sigmoid(gate[s][e])`. Agora o write-back do MMQ faz isso. Com a permutação `perm4`, as
4 correntes de um `e` caem em lanes que diferem nos bits 2–3, e 4 shuffles juntam os termos na mesma ordem `s = 0..3`.
O resultado é bit a bit igual: pfcheck `QR_PF_HCE=0` contra `1` dá logits max|d| 0 e greedy 50/50. Variar a largura do
tile (J 128 / 64 / 32) não muda nada: 4341 / 4374 / 4315 t/s em 4k.

**`xn` quantizado no `post_norm`.** `hc_post_norm_t` e `moe_post_norm_t` gravam também o `block_q8_1_mmq` (D4) que o
`mmq_quant_d4` do `hc_down` produziria:

- um warp por grupo de 32 valores;
- amax por shuffle;
- a mesma conta de arredondamento.

Isso tira uma leitura de 32 KiB por token em 80 dos 81 mixes. Também é bit a bit igual (logits max|d| 0, greedy 50/50).

**Bloco de 2048.** `PREFILL_T_MAX = 2048`; o padrão do `Model` segue 1024. O workspace vai de 332 para 644 MiB (ele é
alocado por prefill e solto no fim). O `king-server` decide depois de carregar tudo, incluindo o retrato do estado e o
DFlash2. Se o workspace de 2048 mais 32 MiB de arena ainda deixa 1,5 GiB livres, ele sobe para 2048; senão fica em 1024.
No ctx 131072 + DFlash2 (~2,0 GiB livres depois da carga) fica em 1024. `QR_PREFILL_T` fixa o bloco.

## Qualidade

O modelo amplifica qualquer arredondamento. O roteador troca um expert, e a trajetória muda daí em diante. Um
experimento isola isso: trocar só a ordem da soma do GEMM f32 do roteador (`QR_PF_SGEMM=0`, GDN igual) dá o mesmo
afastamento que os chunks:

- pfcheck: logits cos 0,962–0,995, estado S cos 0,97;
- o mesmo greedy divergente depois de alguns tokens.

Entre quaisquer dois caminhos aritméticos o |ΔNLL| médio por token é ~0,16, e a PPL varia ~0,5 % de um para outro.
Por isso o critério é a PPL no ruído, não bits iguais.

| medida | resultado |
|---|---|
| PPL novel ctx 4096, 5 chunks (10235 tokens), KV q4_0 | GDN recorrência 4,5025 · **chunks 4,5053 (+0,06 %)** · decode token a token 4,5199 |
| HC fundido e xn quantizado | bit a bit iguais (logits max\|d\| 0) |
| T 2048 contra 1024 (pfcheck 4096) | top-1 igual, logits cos 0,997, S cos 0,995 |
| PPL warpeace ctx 4096, 24 chunks (49128 tokens), cada etapa sozinha contra o `140d075` | ver a tabela abaixo |
| golden `greedy1000` (decode; o prefill não entra) | 906/1000, greedy livre diverge no token 7, **igual ao `140d075`** (906/1000, token 7) |
| teste `gdn_chunk_matches` | estado rel 3e-5, saída rel 7e-4 |

PPL por etapa, warpeace ctx 4096, 24 chunks (49128 tokens pareados), KV q4_0. ΔPPL vem do ΔNLL médio pareado, com
1 erro-padrão:

| variante | PPL | ΔPPL | mean\|ΔNLL\| | top-1 igual |
|---|---|---|---|---|
| `140d075` | 5,1150 | — | — | — |
| binário novo, tudo desligado | 5,1150 | 0 | 0 | 100 % |
| só GDN em chunks | 5,1142 | −0,015 % ± 0,23 % | 0,250 | 88,3 % |
| só `hc_pre` fundido | 5,1150 | 0 (bit a bit) | 0 | 100 % |
| só `xn` quantizado | 5,1150 | 0 (bit a bit) | 0 | 100 % |
| só bloco 2048 | 5,1086 | −0,12 % ± 0,23 % | 0,252 | 88,6 % |
| tudo ligado, bloco 1024 | 5,1142 | −0,015 % ± 0,23 % | 0,250 | 88,3 % |
| tudo ligado, bloco 2048 | 5,1168 | +0,03 % ± 0,23 % | 0,252 | 88,4 % |
| **piso:** só a ordem da soma do roteador (`QR_PF_SGEMM=0`) | 5,1057 | −0,18 % ± 0,23 % | 0,249 | 88,4 % |
| decode token a token (`QR_PREFILL=0`, referência sem lote) | 5,1198 | +0,09 % contra o `140d075` | 0,262 | — |

Contra o token a token, o `140d075` fica em −0,09 %, tudo ligado com bloco 1024 em −0,11 % e com bloco 2048 em −0,06 %.
Trocar só a ordem da soma do GEMM f32 do roteador já afasta 0,25 de NLL por token e 12 % do top-1. Esse é o piso de
qualquer mudança de arredondamento neste modelo, e o GDN em chunks e o bloco de 2048 ficam exatamente nele. Nenhuma
etapa introduz erro sistemático: o ΔPPL de todas fica dentro de 1 erro-padrão, com sinais misturados.

A referência 4,4626 do README é de outra contagem de chunks. Os números acima são todos da mesma ferramenta e do mesmo
texto.

## VRAM

| | workspace do prefill (por chamada, solto no fim) |
|---|---|
| T 1024 (padrão) | 332 MiB, igual ao `main` |
| T 2048 (automático no `king-server` se sobram ≥ 1,5 GiB) | 644 MiB |

O GDN em chunks e o HC fundido não alocam nada novo.

`king-server` medido (ctx 32768, KV q4_0, sem DFlash2): 2883 MiB livres depois da carga, então ele sobe e loga
`VRAM: prefill em blocos de 2048 colunas (311 MiB a mais de workspace)`. Durante o maior prefill sobram ~2,2 GiB.
Com ctx 131072 + DFlash2 (~2,0 GiB livres) a conta é 1536 + 676 > ~2050 MiB, então fica em 1024 como antes.

## O que falta (distância até ~10k t/s)

Em 4k o prefill leva ~0,88 s (T 2048); 10k t/s pediria ~0,41 s. Pelo nsys acima, o que sobra é:

1. **Experts** (MMQ iq4_xs / q4_k, ~30 %): o maior bloco. Num bloco de 1024 tokens cada um dos 256 experts recebe em
   média 32 tokens (8 por token), então os tiles de 64 colunas do `m64` ficam pela metade. T 2048 ajuda exatamente
   por isso; tile de 32 colunas ou blocos de 4096 seriam o próximo passo, este último com ~1,3 GiB de workspace.
2. **Atenção** (`pf_fa`, ~11 %, cresce com a posição): 2,5 ms por camada em 4k.
3. **Densos q8_0 / q5_k** (~20 %): já em MMQ int8. Falta trocar a fila de lançamentos (968 chamadas de `q8_0` por 4k) por
   lotes maiores.
4. **HC**: `hc_up` fundido a ~200 µs por chamada, limitado por latência com 1 bloco por SM (o J não muda nada).
   `hc_down` desperdiça a terceira faixa de linhas nas 4 linhas do inject.
5. **Roteador e PLE/indexer em f32** (~8 %): `pf_sgemm_nt` usa 80 blocos para 257×2048×1024. Um microtile maior com a mesma
   ordem de soma por saída manteria o bit a bit.

Nada disso é uma troca pequena; o ganho fácil (GDN, passadas extras do HC, bloco maior) já entrou.

## Reproduzir

```sh
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock QR_KV=q4_0
# velocidade (o primeiro de cada tamanho é aquecimento)
sh tools/gpulock.sh target/release/examples/king --pfbench E:/DEV/turboquant/data/warpeace.txt --pflen 512,4096,16384,32768 --ctx 40960
QR_PREFILL_T=2048 sh tools/gpulock.sh target/release/examples/king --pfbench E:/DEV/turboquant/data/warpeace.txt --pflen 4096,32768 --ctx 40960
# sessao: 16k no cache, 8k novos
sh tools/gpulock.sh target/release/examples/king --pfbench E:/DEV/turboquant/data/warpeace.txt --pfprefix 16384 --pflen 8192 --ctx 40960
# perfil por categoria
QR_PF_PROF=1 sh tools/gpulock.sh target/release/examples/king --pfbench E:/DEV/turboquant/data/warpeace.txt --pflen 4096 --ctx 8192
# prefill contra o caminho antigo (logits, estado do GDN, greedy)
QR_PFCHECK_T="QR_PF_GDN=0,QR_PF_GDN=64" sh tools/gpulock.sh target/release/examples/king --pfcheck E:/DEV/turboquant/data/warpeace.txt --pflen 4096 -n 100 --ctx 8192
QR_PFCHECK_T="1024,2048" sh tools/gpulock.sh target/release/examples/king --pfcheck E:/DEV/turboquant/data/warpeace.txt --pflen 4096 -n 100 --ctx 8192
# PPL (novel, ctx 4096, 5 chunks)
sh tools/gpulock.sh target/release/examples/king --ppl E:/DEV/King/logs/novel.txt --ctx 4096 --chunks 5
# teste do GDN em chunks contra a recorrencia
cargo test --release -p king-model gdn_chunk   # (na GPU: --no-run e o exe sob o tools/gpulock.sh)
```

## Rodada 2: fusão do HC (branch ke-hcf)

Ponto de partida: main depois do ke-pf/ke-pf2. O `hc_pre` já estava fundido no epílogo do `hc_up`, o `post_norm` já
saía quantizado e só gravava a escala `kout`; sobrou medir de novo a cadeia do HC e atacar o que estava longe do teto.

### Contabilidade das passadas (nsys, T=2048, por chamada)

| passada | antes | depois | nota |
|---|---|---|---|
| `hc_post_norm_t` | 204 us | 204 us | ~832 GB/s, no teto |
| `moe_post_norm_t` | 520 us (~585 GB/s) | 362 us (`moe_post_norm4_t`, ~840 GB/s) | 4 blocos por token releiam o mesmo `down` [8][2048] do L2 |
| hc_down + `mmq_reduce` | 148 + 17 us | igual | MMQ q8_0, uma tile de 4 linhas desperdiçada |
| `hc_split_t` + quant do lo | 5,5 + 3,5 us | igual | |
| hc_up (`mmq_q6_k_h128`) | 255 us | igual | 255 regs, 1 bloco/SM; a sigmoide (expf + divisão IEEE) custa ~66 us |
| quant `a` do MoE para os pares | 120 us (gather-quant) + 28 us (shared) | 53 us (`mmq_gather_y`) + 26 us (`mmq_quant_d4`) | |

A cadeia do HC era ~1580 us por camada (~16-19% do prefill; `QR_PF_PROF=1`: 0,156 s de 0,814 s a 4096).

### Mudanças

| # | mudança | chave | bit-exato | 4096 | 16k | 32k | sessão 16k+8k |
|---|---|---|---|---|---|---|---|
| 0 | main | | | 5139 | 4867 | 4615 | 4363 |
| 1 | `moe_post_norm4_t`: um bloco de 1024 por token, o ffn sai uma vez (smem), mesma ordem de soma | `QR_PF_HCM=0` volta | sim (logits 0, S igual, greedy 50/50) | 5158 | 4878 | 4628 | 4541 |
| 2 | o `a` do MoE é quantizado uma vez por token e `mmq_gather_y` copia os blocos q8_1 para as colunas dos pares; o shared reaproveita | `QR_PF_GQ=0` volta | sim (idem) | 5274 | 4958 | 4732 | 4568 |

t/s, T=2048, KV q4_0, 2 rodadas intercaladas por variante (ruído ~2%). Ganho total: +2,6% a 4k, +1,9% a 16k, +2,5% a
32k, +4,7% na linha de sessão. O caso 512 ficou dentro do ruído (uma rodada do e4 caiu para 3337).
PPL warpeace ctx 4096, 24 chunks: 5,0839 +/- 0,0522, idêntico à main (mesmo binário de referência). Workspace igual
(642,7 MiB a T=2048): sem VRAM nova. `cargo test --release --workspace` verde. O decode não mudou: só os kernels do
prefill foram tocados e o fatbin do `s6.cu` nem foi recompilado.

### O que falhou e foi revertido

- `__launch_bounds__(256,3)` no `moe_post_norm_t`: 520 -> 642 us (spills).
- Ler o y dos pares por índice dentro do MMQ gate/up: bit-exato, mas `mmq_iq4_xs_m64` foi de 1536 para 2506 us (leituras
  de 144 B espalhadas). Trocado pela cópia `mmq_gather_y`.
- hc_up com J=64/32 e `__launch_bounds__(256,2)`: 260/241 us contra 255, sem ganho real. Tirar os loads de R do
  epílogo também não mudou nada (259 us).

### O que sobra no balde do HC

`hc_post_norm` está no teto de banda; hc_down é taxa de MMQ; o hc_up (255 us) é limitado pela sigmoide exata e por 1
bloco/SM. Fundir `mmq_reduce` + `hc_split` + quant do lo daria ~0,3%; guardar `down` em bf16 não é bit-exato.

### Reproduzir

```
# bit-exato
QR_PFCHECK_T="QR_PF_HCM=0,QR_PF_HCM=1" sh tools/gpulock.sh target/release/examples/king --pfcheck E:/DEV/turboquant/data/warpeace.txt --pflen 4096 -n 50 --ctx 8192
QR_PFCHECK_T="QR_PF_GQ=0,QR_PF_GQ=1"   sh tools/gpulock.sh target/release/examples/king --pfcheck E:/DEV/turboquant/data/warpeace.txt --pflen 4096 -n 50 --ctx 8192
# velocidade: os mesmos comandos acima com QR_PREFILL_T=2048, alternando QR_PF_HCM=0 QR_PF_GQ=0 (main) e o padrão
# PPL
sh tools/gpulock.sh target/release/examples/king --ppl E:/DEV/turboquant/data/warpeace.txt --ctx 4096 --chunks 24
```
