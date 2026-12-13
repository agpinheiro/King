# V0b: GEMVs densos de m colunas (m = 1, 2, 3, 4, 8) com pesos reais

Resultado: **o gate FALHA**. O melhor caso (m = 2, x ja quantizado) chega a 3,89 ms nas 40 camadas, 48 % do piso de
1,86 ms, contra os 80 % exigidos (<= 2,32 ms). Mesmo com so os loads dos pesos (sem decodificar nada), o caminho fica em
3,24 ms (57 %): o teto aqui e o custo fixo dos grupos pequenos, nao a conta do GEMV grande.

## Tensores densos e pisos (884 GB/s)

Lidos do GGUF real (`examples/v0b_inv.rs`, so o cabecalho; saida em `logs/v0b_inv.txt`).

| Grupo (leem o mesmo x) | tipo | MiB/camada | piso us |
|---|---|---|---|
| hc_attn_down_inject, hc_ffn_down_inject [8192x260] | Q8_0 | 2,16 cada | 2,6 cada |
| hc_attn_up, hc_ffn_up [256x8192] | Q6_K | 1,64 cada | 1,9 cada |
| GDN: attn_qkv_gate [2048x12288] + ssm_beta_alpha | Q5_K + Q8_0 | 16,63 | 19,7 |
| GDN: ssm_out [4096x2048] | Q8_0 | 8,50 | 10,1 |
| ATN: attn_q + k + v + indexer q/k | Q8_0 + BF16 | 21,62 | 25,7 |
| ATN: attn_output [4096x2048] | Q8_0 | 8,50 | 10,1 |
| router ffn_gate_inp [2048x256] + shexp gate/up + vetor shexp-gate | F32 + Q8_0 | 4,13 | 4,9 |
| shexp down [512x2048] | Q8_0 | 1,06 | 1,3 |
| cabeca output.weight [2048x248320] (inteira) | Q6_K | 397,9 | 471,9 |
| output_hc_down/up | Q8_0 | 4,2 | 5,0 |
| PLE (so il = 1) | BF16 | 40,0 | 47,4 |

- Camada GDN: 37,93 MiB = 45,0 us. Camada de atencao: 42,92 MiB = 50,9 us. 40 camadas: **1,859 ms**.
- Passo inteiro (40 camadas + cabeca inteira + HC da cabeca + PLE): 2009 MiB = **2,383 ms**. O King usa cabeca
  triada (`s6/head.rs`), entao o numero real de cabeca e menor; aqui a cabeca inteira e o limite superior.
- Alvo do gate (80 %): 40 camadas <= 2,32 ms; passo <= 2,98 ms.

## O que foi escrito

- `crates/king-cuda/kernels/vdense.cu`: GEMV de m colunas, kernels `vd_run_n{1,2,4,8}` (m = 3 usa n4, m = 5..7 usa n8),
  `vd_quant` (x f32 -> int8 por sub-bloco de 32 + `float2 (d, d*soma q)`), `vd_nop` (calibracao de lancamento).
  O peso e lido uma vez da DRAM por cp.async de 16 B/thread em aneis de tiles por warp (layout repack do King, sem
  segunda copia). A conta e a mesma do T=1 int8 do King (`unit_dot8`). Os tipos F32 (router) e BF16 (indexer) leem x f32
  direto do global.
- Fusao horizontal: uma tabela de segmentos (matrizes) e uma tabela de blocos `{seg, job0, njobs, kslice}`; os blocos
  se dividem pelas tiles de cada matriz. K-split (`ks`) para K grande: cada bloco precisa so de K/ks do x (<= 24 KB).
- `crates/king-model/src/vdense.rs`: `Vdense::{new, quant, plan, run, nop, launches}`, `Seg`, `Plan`.
- `examples/v0b_bench.rs` (modos `num`, `base`, `time`, `head`, `lat`) e `examples/v0b_inv.rs`.

## Numerica (`logs/v0b_num2.txt`)

Contra f64: erro medio relativo ~5e-3 nos tipos com x int8 (Q8_0, Q5_K, Q6_K); ~1,4e-7 em F32 e BF16.
Q5_K e Q4_K saem identicos ao T=1 do King (mesma conta). Em Q8_0 e Q6_K o T=1 usa x f32; o novo caminho usa x int8
(mais impreciso, ~5e-3). As colunas m = 1..8 batem com m = 1 (~1e-7, reordenacao do K-split).

## Medida (grafo de 8 camadas GDN + 4 de atencao, pesos distintos, 475 MiB; aquecimento + mediana de 21 lotes)

Base = `Fast::gemv_t` do King, uma matriz por lancamento (`logs/v0b_base1.txt`). Novo = vdense fundido
(`logs/v0b_time2.txt`). "Sem quant" = x ja quantizado (o que sobra se a quantizacao fundir no produtor).

| 40 camadas, ms | m=1 | m=2 | m=3 | m=4 | m=8 |
|---|---|---|---|---|---|
| piso | 1,859 | 1,859 | 1,859 | 1,859 | 1,859 |
| base gemv_t | 3,688 | 4,655 | - | 7,212 | 13,527 |
| vdense com vd_quant | 4,115 | 4,374 | 5,372 | 5,414 | 8,115 |
| vdense sem quant | 3,661 | 3,889 | 4,791 | 4,843 | 7,510 |
| so loads dos pesos + x (VB_DBG=1, sem quant) | 3,344 | 3,443 | 3,765 | 3,804 | 4,471 |
| so loads dos pesos (VB_DBG=2, sem quant) | 3,242 | 3,298 | 3,575 | 3,581 | 4,105 |
| % do piso, sem quant | 51 | 48 | 39 | 38 | 25 |

Por camada, sem quant (us; piso GDN 45,0 / ATN 50,9): GDN 89,8 / 95,2 / 117,0 / 117,8 / 184,4; atencao 96,6 / 103,3 /
128,2 / 130,8 / 197,9 (m = 1/2/3/4/8). Lancamentos por camada: **8** sem quant, **16** com quant (m = 8; a 3a e a 4a
passada de colunas sumiram com o K-split). Por grupo (GDN, sem quant, us, m = 1 / 4 / 8): hc_down 8,4 / 9,1 / 10,9;
hc_up 5,7 / 11,1 / 24,7; qkv_gate+beta_alpha 25,1 / 29,7 / 56,4; ssm_out 14,3 / 20,6 / 24,4; router+shexp 16,3 /
20,1 / 23,8; shexp_down 5,7 / 7,2 / 9,1. Tabelas completas nos logs.

Cabeca (`logs/v0b_head.txt`, 100 mil linhas de 248320 extrapoladas): 0,517 / 0,560 / 0,930 / 0,927 / 1,830 ms
(m = 1/2/3/4/8; piso 0,472 ms; 808 GB/s em m = 1). Passo estimado (40 camadas sem quant + cabeca inteira, sem
PLE/HC da cabeca): m=1 4,18 ms, m=2 4,45, m=4 5,77, m=8 9,34 (piso 2,38).

## Onde vai o tempo

1. **Custo fixo por grupo pequeno (o principal).** Cinco dos oito grupos tem 1 a 4 MiB (piso 1,3 a 4,9 us) e levam 5 a
   17 us mesmo so com loads (VB_DBG=2: hc_up 4,7 us para piso de 1,9). `vd_nop` mede 0,85 us por lancamento num grafo,
   entao o resto (~3 a 4 us) e rampa do grupo: latencia de DRAM, cauda do ultimo tile, fim do grid antes do proximo
   grupo comecar. Sem PDL no sm_86 essa rampa nao se esconde. Esses grupos somam ~32 us por camada, o piso deles e ~13 us.
2. **Grupos grandes ficam perto da DRAM so ate m = 4**: qkv_gate+beta_alpha 696 GB/s em m = 1, 588 em m = 4; em m = 8
   cai a 309 GB/s (a conta dp4a com 8 colunas e as leituras de x da smem passam da banda). ssm_out 625 -> 366 GB/s.
3. **hc_up (Q6_K, K = 256, 1 unidade por linha) e o pior caso de m**: so 256 tiles em toda a grade (~3 warps por SM),
   entao a latencia da decodificacao por coluna aparece inteira: 5,7 us (m=1), 11,1 (m>=3), 24,7 (m=8). Pede outra
   particao (varias lanes por unidade) ou decodificar o peso uma vez para todas as colunas.
4. **vd_quant** custa ~1,4 us por grupo (+0,45 ms nas 40 camadas); so some se a quantizacao fundir no epilogo do produtor.
5. **m = 3**: cai em NT 4, custo igual a m = 4; nao ha a penalidade 2x da seppia, mas tambem nao ha ganho.
6. A fusao horizontal ja ajuda (gemv_t 3,69 ms vs 3,66 sem quant em m = 1 e 13,5 vs 7,5 ms em m = 8), mas o ganho
   grande vem de ter uma passagem so sobre o peso para as m colunas. O modo `VB_SPLIT=1` (uma matriz por lancamento)
   deu "invalid argument" e nao foi medido; a comparacao sem fusao ficou com o gemv_t.

## O que nao foi feito e o que fecharia o gap

Para chegar a 80 % faltam ~1,5 ms em m = 2 sobre as 40 camadas. Cabe: (a) fundir hc_up no consumidor do hc_down e
shexp_down no grupo anterior (menos grupos; hc_up depende de hc_down, entao so com sincronismo de grade ou kernel
persistente, o que o S6 do King ja tem); (b) quantizacao no epilogo do produtor; (c) IMMA int8 (m16n8k32) para o custo
nao crescer com m; (d) reparticionar o Q6_K do hc_up. Nenhuma foi implementada.

## Para a V2 integrar

- `Vdense::new()`; `quant(s, x_f32, xs, xq, qs, xds, k, m)`; `plan(&[Seg], m, nblk) -> Plan` (nblk = 0: automatico,
  82 * clamp(100 KB/(smem+1 KB), 1, 4)); `run(s, &Plan)`; o plano e feito uma vez (tabelas de segmentos e de blocos ficam
  na GPU). `Seg { w, ty, rows, k, x, xds, xs, y, ys }`: `w` e o peso ja em repack do King, `x` e int8 `[m][K]`
  (passo `xs`) com `xds` `float2 [m][K/32]`; F32 e BF16 leem x f32 direto (`x` aponta para o f32).
- Saida: `y[tc*ys + linha]`; com K-split `ks > 1` (`plan.ks[i]`) `y` recebe `ks` planos de somas parciais, plano j em
  `y + j*8*ys` floats, e o consumidor soma.
- smem maxima 99 KB por bloco (x int8 com folga + escalas + anel de tiles); acima disso o plano divide em passadas de
  colunas (relendo o peso), o K-split evita isso nas matrizes do modelo ate m = 8.
- Estrutura por camada: hc_down -> hc_up -> [qkv_gate+beta_alpha | q+k+v+indexer] -> [ssm_out | attn_output] ->
  hc_down -> hc_up -> router+shexp gate/up -> shexp_down. O x entre os estagios tem que ser quantizado pelo produtor.

## Como reproduzir

```
QR_CUDA_ARCHS=86 cargo build --release -p king-model --examples
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh target/release/examples/v0b_bench.exe {num|base|time|head|lat}
# VB_DBG=1|2 (so loads), VB_NBLK=n, VB_OUT=1 (outliers em x); v0b_inv.exe imprime o inventario
```

## Rodada 2: IMMA, custo fixo dos grupos pequenos, VB_SPLIT

Mesmo banco, mesmas regras (40 camadas = 30 GDN + 10 ATN, so densos, sem cabeca, x ja quantizado, piso 1,859 ms a 884 GB/s).
Referencia da rodada 1 (v2): m=1/2/3/4/8 = 3,661 / 3,889 / 4,791 / 4,843 / 7,510 ms.

### O que entrou

- **IMMA int8** (`mma.sync m16n8k32`, k=32 = um bloco K/IQ, uma mma por bloco, escala aplicada no acumulador s32 -> f32 por bloco)
  para Q8_0 e Q5_K (`u8 x s8` com o termo de min por `xds.y`). A = 16 linhas x 2 unidades vizinhas ("slab", cp.async de 16 B
  por thread, slot com swizzle `vl ^ ((vl>>3)&1)` para as leituras de 4 B sem conflito); B = x (8 colunas, as >= m zeradas),
  com `colb` = multiplo impar de 16 B para ler sem conflito. Job = 16 linhas; `VB_MMA_MIN` (padrao 3) escolhe a largura minima.
  Numerica igual ao dp4a (~1e-6, so ordem de soma); erro contra f64 inalterado.
- **Q6_K multi-coluna** (`q6_multi<NT>`): decodifica o peso de 6 bits uma vez e reusa nas NT colunas. hc_up (Q6_K, K=256) foi de
  24,5 para ~6,6 us em m=8; a cabeca de 0,93/1,83 ms (m=3/8) para 0,585/0,702.
- **F32/BF16 (router, indexer)**: x f32 em smem (cp.async) e K-split ks=4 quando `(K/uel)%128==0`.
- **Kernel persistente por camada** (`vd_layer_n{1,2,4,8}`, `Vdense::layer(&[&Plan])` + `run_layer`): um bloco por SM, barreira
  global por software entre os 8 grupos, o anel do proximo grupo ja emitido antes da barreira. Bit-exato contra lancamentos
  separados (diff 0) em GDN e ATN, m = 1, 2, 3, 4, 8.
- **VB_SPLIT corrigido**: `set_max_dynamic_smem` e atributo da funcao, nao do plano; um plano menor derrubava o limite dos
  anteriores ("invalid argument"). Agora e sempre `SMEM_MAX`.
- Resultado negativo: `prefetch.global.L2` dos pesos do proximo grupo (no inicio ou no fim do bloco) piorou a camada em 0,1 a 0,5 ms.
  Removido.

### Medidas (40 camadas, so densos, x quantizado, ms)

| m | piso | grafo por grupo, soma isolada | camada inteira, lancamentos separados | kernel persistente | dp4a so | IMMA em todo m |
|---|---|---|---|---|---|---|
| 1 | 1,859 | 3,462 | 3,489 | **3,155** | 3,486 | 3,949 |
| 2 | 1,859 | 3,714 | 3,849 | **3,730** | 3,848 | 4,097 |
| 3 | 1,859 | 4,025 | 4,184 | 4,340 | 4,967 | 4,196 |
| 4 | 1,859 | 4,052 | 4,220 | 4,327 | 5,067 | 4,208 |
| 8 | 1,859 | 4,366 | 4,933 | 5,038 | 7,662 | 4,943 |

- dp4a ganha em m=1 e 2; IMMA em m>=3 e seu custo e quase plano em m. O padrao (IMMA a partir de 3) pega o melhor de cada largura.
- A soma isolada subestima: grupos diferentes em sequencia custam 0,1 a 0,6 ms a mais (transicao de kernel, L2 frio). O numero
  honesto e a camada inteira num grafo so.
- O persistente ganha em m=1 e 2 (3,155 / 3,730) e perde em m>=3: um bloco por SM com 8 warps esconde pouca latencia, e VW=16
  nao cabe nos 99 KB do Q5_K.
- Por grupo, camada GDN (us, piso total 45,0): m=1 84,2; m=2 90,2; m=4 96,7; m=8 102,0 (hc_down ~9, hc_up ~6, qkv+beta_alpha
  25-30, ssm_out 14-18, router+shexp gate/up 10-13, shexp_down 6-7,6). Camada ATN (piso 50,9): 93,5 / 100,9 / 115,0 / 130,6;
  o q+k+v+indexer a m=8 e 57,5 us contra 25,7 de piso (suspeito: indexer BF16 com 8 colunas diretas).
- Cabeca (Q6_K 100k linhas extrapolada a 248320; piso 0,472 ms): 0,521 / 0,529 / 0,585 / 0,556 / 0,702 ms (m=1/2/3/4/8).
- Quantizacao: o `vd_quant` separado custa ~0,57 a 0,74 ms nas 40 camadas (1,4 a 1,9 us por grupo; 4,012 vs 3,445 em m=1,
  5,429 vs 4,693 em m=8). Dentro do produtor (epilogo da camada anterior) estimo 0,10 a 0,15 ms; nao medido.
- VB_SPLIT=1 (uma matriz por lancamento, soma isolada): 4,515 / 4,894 / 5,673 / 5,740 / 6,150 ms. A fusao horizontal poupa
  1,0 a 1,8 ms.

### Metas da rodada 2: NAO atingidas

| m | meta | camada inteira (melhor) | soma isolada |
|---|---|---|---|
| 2 | <= 3,4 | 3,73 | 3,71 |
| 4 | <= 3,6 | 4,22 | 4,05 |
| 8 | <= 4,0 | 4,93 | 4,37 |

O gate de 80% do piso (<= 2,32 ms) tambem segue falhando (melhor ~54 a 59%). Ganho sobre a rodada 1: m=8 7,51 -> 4,93 (4,37
isolado), m=4 4,84 -> 4,22, m=2 3,89 -> 3,73, m=1 3,66 -> 3,16.

### Gargalos restantes e ideias

- Custo fixo dos grupos pequenos (hc_down ~9 us, hc_up ~6, shexp_down ~6-7, router ~12 contra pisos de 1,3 a 4,9 us) e a
  transicao entre kernels: ~0,3 a 0,9 ms. Caminho: persistente com mais ocupacao, ou fundir hc_up/router/shexp num so grupo.
- Os grupos IMMA rodam a ~500-600 GB/s; falta ocupacao (smem do anel) e o indexer BF16 com `mma.m16n8k16` bf16 (~0,1 a 0,2 ms).
- IMMA para Q6_K (cabeca e hc_up); quantizacao fundida no epilogo do produtor (~0,6 ms de ida).
- Nao li `src/kernels/dense/` do seppia (so ideias, BUSL).

### Para a V2 (integracao), atualizado

- API: `Vdense::{new, quant, plan, run, layer, run_layer, nop, launches, col0}`; `Seg { w, ty, rows, k, x, xds, xs, y, ys }`.
  `layer(&[&Plan])` junta os 8 grupos de uma camada (mesmo m e mesmo ntk, uma passada cada, smem <= 99 KB) e exige um bloco por SM
  co-residente (barreira por software); `run_layer(s, &LayerPlan)`.
- O kernel recebe `rs` (bytes do anel por warp = max dos segmentos de P*TILE); smem = `VW*rs + xmax`.
- Layout de x entre estagios: int8 `[m][K]` passo `xs`, `xds` float2 `[m][K/32]` = (d, d*soma q). Segmentos IMMA preparam x com NT=8
  e `colb` = multiplo impar de 16 B; as colunas >= m sao zeradas no kernel. F32/BF16: x f32 direto.
- Saida: planos parciais de K-split em `y + j*8*ys` (incluindo F32/BF16 com ks=4); o consumidor soma.
- Reproduzir: `VB_MMA_MIN=n`, `VB_NOQ=1` (sem a passada com quant), `VB_SPLIT=1`, `VB_DBG`; logs `logs/v0b_r2_*.txt`.
