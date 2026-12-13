# V0a: MoE da verificacao de m colunas (kernel novo, pesos reais)

Resultado: **o portao FALHOU.** Uniao de experts a 1,62-2,08x o piso de bytes em m = 2, 4, 8
(portao: <= 1,33x, ou seja >= 75 % de 884 GB/s). Medido: 424-546 GB/s sobre os bytes da uniao
(48-62 % do teto). A barra da seppia (~2,07 us por expert) tambem nao foi igualada (~3,4-3,8 us por expert).

## O que foi feito

- `crates/king-cuda/kernels/vmoe.cu`: kernels novos, do zero, lendo o repack existente de `gemv_fast`
  (sem segunda copia dos pesos). Uniao dedup no proprio kernel (cada bloco refaz em smem); trabalho =
  (expert unico, tile de linhas) = nu x 128 tiles, repartido igualmente entre todos os warps; a lane l
  e dona da unidade l do tile e consome os 16 B que carrega (512 B contiguos por instrucao, `__ldcs`
  direto em registrador, um tile a frente em voo; nao e cp.async em smem); x quantizado em int8 por
  32 em smem; dp4a por coluna da mascara da uniao; gate+up+SwiGLU+peso de roteamento fundidos (gate e up
  das mesmas linhas no mesmo warp); down quantiza h*peso por warp, soma entre experts por atomicAdd
  (modo 0) ou parciais + `vo_red` (modo 1). Expert compartilhado (Q8_0) em `vo_sh_gu` / `vo_sh_dn`.
  Flags `diag` 1/2/3: so cargas / sem LDS de x / so decodificacao.
- `crates/king-model/src/vmoe.rs`: lancadores, constantes de layout, leitores do dump.
- `crates/king-model/examples/vmoe_bench.rs`: `union | numerics | time`.
- `forward.rs`: `QR_MOE_DUMP=PREFIXO` (e `QR_MOE_DUMP_LAYERS=a,b`) grava roteamento
  (`.route`, 72 B/registro) e entradas/saidas do MoE (`.vec`) no caminho lento (`QR_SLOW=1`).

## Uniao real de experts (roteamento real, 40 camadas)

Prompt de geracao de codigo Python (50 tokens de prompt + 150 gerados; so posicoes geradas >= 50,
~5700-6000 janelas por T). So esse prompt foi despejado (o caminho lento nao viabiliza o de 20k tokens).

| T | media | min | max | p10 | p90 |
|---|---|---|---|---|---|
| 1 | 8,00 | 8 | 8 | 8 | 8 |
| 2 | 12,67 | 8 | 16 | 10 | 15 |
| 3 | 16,57 | 8 | 24 | 13 | 21 |
| 4 | 20,04 | 8 | 32 | 15 | 25 |
| 5 | 23,19 | 9 | 40 | 17 | 30 |
| 6 | 26,11 | 10 | 46 | 19 | 34 |
| 7 | 28,85 | 11 | 51 | 21 | 37 |
| 8 | 31,44 | 11 | 58 | 23 | 41 |

Bate com a Fase 1e (12,3/16/~22) e corrige a extrapolacao do estudo (~33 em T=8) para 31,4 neste
prompt. A inferencia da V0d para a seppia (~38-40 em m=8) e maior; este despejo nao a confirma
(prompts diferentes; p90 = 41).

## Numerica (camadas 2, 9, 17, 25, 33, 39; m = 1, 2, 4, 8)

Contra a referencia f64 dos pesos dequantizados e contra a saida T=1 do King (o dump f32 coincide com a
f64 a ~2e-7, entao as duas colunas se confundem). Atomico e 2 fases dao o mesmo resultado.

- MoE roteado: erro max/ref 3,7e-3 a 1,6e-2, medio/ref 9e-3 a 1,2e-2.
- Expert compartilhado: max 6e-3 a 1,6e-2.

Acima dos ~1e-3 esperados, mas intrinseco a x e h em int8 por bloco de 32 (~0,8 % por dot); o teste do
King para o T=1 int8 (`fast_experts_int8`) usa tolerancia 1e-2. Nao ha comparacao com x em f16/f32.

## Tempo (8 camadas distintas, 387 MiB, janelas reais; mediana de 21, CUDA graph, aquecimento 300 ms)

Uniao media das janelas medidas: 8,00 / 12,00 / 19,50 / 27,88 para m = 1/2/4/8. us por camada.
Piso = bytes da uniao / 884 GB/s. `ms/40` = 40 x (total + expert compartilhado).

Rodada 1 (a mais limpa), 2 blocos por SM (164 blocos x 256 threads):

| m | uniao | total (atomico) | 2 fases | gu | dn | piso | GB/s | x piso | so cargas (x piso) | compartilhado | ms/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8,00 | 28,9 | 30,3 | 19,7 | 9,6 | 15,4 | 472 | 1,87 | 21,7 (1,41) | 8,6 | 1,50 |
| 2 | 12,00 | 41,5 | 43,9 | 26,9 | 14,4 | 23,1 | 492 | 1,80 | 31,2 (1,35) | 9,6 | 2,04 |
| 4 | 19,50 | 60,9 | 65,0 | 39,0 | 21,9 | 37,6 | 546 | 1,62 | 47,5 (1,26) | 12,2 | 2,92 |
| 8 | 27,88 | 94,1 | 99,6 | 59,7 | 33,2 | 53,7 | 505 | 1,75 | 70,3 (1,31) | 17,9 | 4,48 |

A rodada 2 (GPU dividida com outras frentes) deu 10-15 % mais lento: m=8 total 105,2 (BPS=2), 130,8 (BPS=1),
106,3 (BPS=3); m=2 47,1 / - / 48,2. Dois blocos por SM e o melhor. Atomico vence 2 fases em 5-6 %.

Diagnosticos (rodada 2, BPS=2, us): m=8 total 105,2; so cargas gu 45,6 + dn 24,2; sem LDS de x 99,8;
so decodifica 93,6. m=2: total 47,1; so cargas 19,8 + 11,6; sem LDS 46,4; so decodifica 45,0.

## Onde vai o tempo

- Lado memoria: so as cargas (os mesmos dois kernels, sem conta, incluindo lancamento, uniao, quantizacao
  de x e caudas) ja estao em 1,26-1,36x o piso. O padrao de acesso (lane-major, 16 B por lane, 512 B por
  instrucao) funciona; ao contrario das cargas de 4 B da Fase 2a-b (~550-600 GB/s), aqui as cargas
  sozinhas passam do portao por pouco.
- Calculo: soma ~24 us em m=8 e ~10 us em m=2 por cima das cargas. O LDS de x e o dp4a NAO sao o
  gargalo (sem LDS ~ igual ao total). So decodificar (LUT iq4s, escalas/minimos, sem x nem dp4a) fica
  apenas 5-10 % abaixo do total: o custo e a decodificacao do peso e o mau overlap dela com as cargas.
- Custos fixos por kernel (~3 us de uniao + quantizacao de x + primeira latencia, 2 lancamentos) pesam em
  m=2, onde o piso e 23 us.
- Expert compartilhado: 8,6-17,9 us por camada, dominado por lancamento (piso 3,8 us para 3,3 MB).
- Contra a seppia (V0d): ~(2123+1107)/40 = 80,8 us por camada em m=8, ~2,07 us/expert se a uniao for 38-40.
  Aqui 94-105 us para 27,9 experts = 3,4-3,8 us/expert. Nao igualou. Mesmo normalizando pela uniao, o
  kernel nao chega la; se a uniao dela for ~28 (a inferencia e incerta), a distancia e maior ainda.

## Proximos passos (nao feitos)

1. Fundir gu+dn num kernel persistente ou usar PDL: tira 1 lancamento e as caudas.
2. Prefetch mais fundo (2 tiles a frente) ou cp.async em smem para desacoplar carga e decodificacao.
3. Decodificacao mais barata (LUT em smem/registrador, ajustar extracao de escalas).
4. IMMA so se a decodificacao deixar de dominar.
5. Fundir o expert compartilhado nos mesmos lancamentos.

## Para a V2 integrar

- Le o repack existente: gate+up por expert = 1024 linhas x 2048 IQ4_XS = 256 tiles x 4352 B
  (`estride` 1.114.112 B); down Q4_K 2048 x 512 = 128 tiles x 4608 B (`estride` 589.824 B);
  compartilhado Q8_0 gate+up 1024 x 2048 e down 2048 x 512. Q5_K: so o bloco 40 (MTP) tem; ver rodada 2.
- Workspace por camada: `Ws` 4616 B (aloque 8192), `h` f32 [64][8][512] = 1 MiB, `y` f32 [m][2048]
  (zerado pelo bloco 0 de `vo_gu`), `pbuf` [8][m][2048] so no modo 2 fases.
- Assinaturas: `vo_gu(gu, estride, ids[m][8], wts[m][8], x[m][2048], m, Ws*, h, y, diag)`,
  `vo_dn(dn, estride, Ws*, h, m, y, mode, diag)`, `vo_red(pbuf, y, m)`, `vo_sh_gu(w, x, m, h)` (grid 64),
  `vo_sh_dn(w, h, m, y)` (grid 64). gu/dn: grade 2 x SMs blocos x 256 threads, smem estatica ~25/44 KB.
  `ids` indexam o pool com `estride` = bytes por expert. Saida: so a soma roteada em `y`.

## Como reproduzir

```
QR_CUDA_ARCHS=86 cargo build --release -p king-model --examples
# despejo (sob o lock, caminho lento):
QR_SLOW=1 QR_MOE_DUMP=logs/v0a/new QR_MOE_DUMP_LAYERS=2,9,17,25,33,39 king --model GGUF --prompt P -n 150 --ctx 1024
target/release/examples/vmoe_bench union    --model GGUF --route logs/v0a/new --gen 50
target/release/examples/vmoe_bench numerics --model GGUF --route logs/v0a/new --gen 50
VO_BPS=2 target/release/examples/vmoe_bench time --model GGUF --route logs/v0a/new --gen 50
```
GPU sempre via `KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh ...`.


## Rodada 2

Meta do coordenador: MoE com o compartilhado a <= 3,3 ms em 40 camadas em m=8 (m=2/4 proporcional).
**Nao atingida: melhor medido 3,98 ms/40 em m=8 (rodada 1, separado: 4,48 + compartilhado, ~6,0 ms/40 na mesma
rodada de medida).** O ganho veio de fundir tudo num lancamento; a conta em si continua em ~1,7x o piso.

### O que foi feito

- **Kernel fundido persistente** `vo_moe_{gq5}{dq5}` (`vmoe.cu`): um lancamento com 2 x SMs blocos faz roteado
  gate/up, compartilhado gate/up, roteado down e compartilhado down. A lista e de "rodadas" de 8 itens (um por
  warp), distribuidas round-robin entre blocos, na ordem gu roteado, gu compartilhado, dn roteado, dn
  compartilhado. O down espera por contadores em `sy` (itens gu prontos por slot da uniao; alvo 128) com
  `ld.acquire`; a escrita e `atomicAdd` em `y`; o ultimo bloco zera os contadores (auto-reinicia, `sy` e zerado
  uma vez). Uniao construida no proprio kernel (bitmap de 256 bits + scan por warp). O h quantizado do down e feito
  uma vez por bloco e expert (warp c quantiza a coluna c), nao por item (a versao por item custava ~25 us a mais).
  Espera com timeout (~0,3 s): um bug de dependencia da resultado errado, nao TDR.
- **Q5_K**: `dot_kq<F5>` generaliza o Q4_K (5o bit de `qh`, planos 1/2; qs nos planos 3..10). Fato do modelo: so o
  bloco 40 (o bloco MTP) e Q5_K em gate/up e down (e seu shexp nao e Q8_0); as camadas 0..39 sao todas
  IQ4_XS/Q4_K/Q8_0. Testado em sintetico na camada 40 (`vmoe_bench q5`, unioes 8/16/29/49); so a combinacao Q5K/Q5K
  foi testada, as mistas (`10`, `01`) existem mas nao tem camada real.
- **Estudo do S6 (por leitura de `s6.cu`; NAO medi o MoE do S6 em GB/s, nem nsys nem `QR_S6_PROF`)**: o S6 usa o
  mesmo decode IQ4 por prmt (`iq4_lut`), as mesmas cargas `__ldcs` lane-por-unidade; emite gate E up do item juntos
  (2 tiles em voo por lane) e calcula o gate enquanto o up chega; o proximo item vem por `prefetch.global.L2`, nao
  por registrador. Com T=1 a conta e leve (1 coluna), por isso o decode e barato frente a memoria. Testei o
  prefetch L2 no meu kernel (`pf`): piora (+10 a 14 us em m=8).

### Numerica (tres referencias)

Camadas 2, 33, 39 (m = 1,2,4,8; fundido, fundido sg1, separado, 2 fases concordam):
kernel vs referencia int8 (mesmo arredondamento de x e h do kernel, pesos f64) = **1e-7..2e-7 relativo** (ordem
de soma em f32); picos de 1e-5..9e-4 em m=4/8 sao viradas de arredondamento int8 (`__expf` f32 vs silu f64), iguais
em todos os kernels (media <= 1,2e-4). Kernel vs f64 com x em f32 = 4e-3..1,6e-2 max, ~1e-2 medio, **igual a coluna
q8-vs-f64**: o erro total e todo da quantizacao int8 de x e h; o kernel nao soma erro. Camada 40 (Q5_K):
1,7..2,6e-7 vs int8, 9..11e-3 vs f64. Compartilhado: mesma historia (1,9..2,3e-7 vs int8).

### Tempos (us por camada; 8 camadas; ruido da maquina 10-30%, compare dentro da mesma rodada)

Rodada de medida final (roteado + compartilhado; piso inclui os 3,34 MB do compartilhado):

| m | uniao | separado (roteado + comp.) | fundido | so cargas (fundido) | piso | fundido x piso | GB/s | ms/40 fundido | ms/40 separado |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8,0 | 33,5 + 16,2 | 37,8 | 27,1 | 19,2 | 1,97 | 449 | 1,51 | 1,99 |
| 2 | 12,0 | 52,5 + 21,8 | 52,7 | 36,6 | 26,9 | 1,96 | 451 | 2,11 | 2,97 |
| 4 | 19,5 | 76,7 + 27,6 | 71,7 | 54,5 | 41,4 | 1,73 | 510 | 2,87 | 4,17 |
| 8 | 27,9 | 112,4 + 37,5 | 99,8 | 77,2 | 57,5 | 1,73 | 511 | 3,98 | 6,00 |

(Uma rodada anterior, com a variante que re-quantizava h por item, deu 123,6 us em m=8: a quantizacao unica por
bloco tirou ~24 us.) Em m=8 o roteado puro quieto da rodada 1 era 4,48 ms/40 sem o compartilhado (~112 us/camada
com ele ruidoso); a meta pedia ~72 us/camada so de roteado e eu estou em ~100 us com o compartilhado, ~85 us
estimados sem ele.

### O que foi refutado e onde vai o tempo

- Fences/contadores/dependencias: **custo zero** (por item vs por rodada vs sem dependencia: 99,5 / 99,8 / 98,1 us).
- Prefetch L2: piora. Fundir gu+dn e o compartilhado: ganho real (~14% a 30% por camada, quase todo do custo
  fixo de lancamento e cauda, ~5-10 us por kernel; o compartilhado separado custava 16 us para 3,8 us de piso).
- O fundido so com cargas (77 us em m=8, 1,34x piso) ja e quase todo o orcamento; decodificar sem cargas dá ~92 us:
  **o decode IQ4/Q4_K nao se sobrepoe as cargas** (INT pipe do GA10x, 64 lanes/clk/SM, compartilhado por prmt/lop3/dp4a;
  ~12 instrucoes por 8 pesos = ~18 us de issue INT puro, independente de m). Em m=1 o piso 19 us e dominado por
  custo fixo (~38 us medidos).
- A uniao real e maior que a do T=1 (m=8: 27,9 vs 8): o orcamento de "<=1,33x o piso" so e atingivel se o decode
  couber nas sombras das cargas. Ideias nao feitas: pular os 2 prmt finais do IQ4 permutando x na quantizacao
  (~17% do ALU de decode), quantizar h no produtor (fase gu), ring cp.async em smem (smem esta apertada, 47 KB x
  2 blocos), `launch_bounds(256,3)`.

### Para a V2 integrar o kernel fundido

`vo_moe_{gq5}{dq5}(gu, gst, dn, dst, shg, shd, ids, wts, x, m, h, shh, y, ysh, sy, pf, diag)` (wrapper
`Vmoe::moe`, `vmoe.rs`). `ids` = ids reais de expert (< 256) `[m][8]` com `wts` `[m][8]`, `gst`/`dst` = bytes por
expert (gu 1.114.112 / dn 589.824; Q5_K 1.441.792 / 720.896); `shg`/`shd` = Q8_0 do compartilhado; `x` f32
`[m][2048]` (ja normalizado); workspace: `h` f32 `[64][8][512]` (>= 1 MiB), `shh` f32 `[8][512]`, saidas `y`
(roteado) e `ysh` (compartilhado) f32 `[m][2048]` (o kernel zera `y`; `ysh` e escrita direta), `sy` >= 72 u32
zerados uma vez (o kernel se reinicia). Grade 2 x SMs blocos x 256 threads, **todos precisam estar co-residentes**
(smem estatica ~47 KB), `pf` = 0 (low byte = linhas de prefetch L2, bits 8-9 = modo de sinal; use 0 ou 1, iguais).
Bloco gate/up e down com formato misto: instancia `00` (IQ4/Q4_K, camadas 0..39) e `11` (bloco MTP).

Reproduzir: `vmoe_bench types | q5 | numerics | time` (mesmos argumentos acima; `VO_BPS` = blocos por SM).

## Rodada 3

Ultima da fase. Uma medida por mudanca (maquina disputada, m=8 e m=4 primeiro; duas passadas finais iguais a 0,3 us).
**Meta (<= 3,3 ms/40 com o compartilhado em m=8) nao atingida; melhor: 3,79 ms/40 em m=8 (94,7 us/camada), 2,73 ms em m=4,
2,02 em m=2, 1,50 em m=1.** Rodada 2 era 3,98 / 2,87 / 2,11 / 1,51.

1. **Sem os 2 prmt finais do decode IQ4: feito, ganho de ~5%.** `iq4s<PM>` devolve (lo0,hi0,lo1,hi1) e (lo2,hi2,lo3,hi3)
   sem o destrocar; o x e permutado na quantizacao (`quant_x<_, PM>`: por palavra w, (x[4w],x[16+4w],x[4w+1],x[17+4w]) e
   (x[4w+2],x[18+4w],x[4w+3],x[19+4w]); 4 shfl + 2 prmt por 8 floats, uma vez por bloco). O compartilhado Q8_0 usa o mesmo x:
   `dot_q80<PM>` permuta os pesos com 8 prmt por bloco (fora do laco de colunas). Q5_K/Q4_K seguem com x natural.
   Numerica inalterada (kernel vs int8 1e-7..2e-7 em m=1,2; mesmos picos de arredondamento em m=4/8; Q5_K 1,8..2,6e-7).
   m=8 99,5 -> 94,3 us, m=4 72,0 -> 68,4, m=2 53,0 -> 50,4, m=1 38,0 -> 37,5.
2. **dp4a em IMMA (`mma.sync m16n8k32 s8`): NAO implementado, descartado com limite medido.** O teto do ganho e o que o
   dp4a custa: "so decodifica" (diag 3, sem dp4a nem LDS de x) = 87,9 us contra 94,9 us completo em m=8 (66,4 contra
   68,4 em m=4): no maximo ~7 us (7%) em m=8, ~2 us em m=4, antes de pagar o custo novo. Esse custo e alto: o fragmento A do mma
   pede que o thread (g, q=lane%4) tenha a palavra q da unidade da linha g; a lane do repack tem as 4 palavras de UMA
   unidade, entao ha transposicao 4x4 por quad (~8 shfl + 8 selecoes por sub-bloco de 16 B/lane, mais que o decode que
   se queria aliviar), e as escalas por linha e sub-bloco tambem precisariam ser transpostas para o layout de D. Alem
   disso a mascara real tem so ~2,3 colunas por expert em m=8 (64 pares (expert, coluna)), entao n=8 do mma desperdica
   ~70%. Nao ha caminho em que a soma fique positiva.
3. **h quantizado no produtor: NAO feito; limite medido ~1 us.** Diag 4 (pula o `quant_h` do down: resultado errado, so
   tempo): m=8 93,4/94,4 us contra 94,7/95,0 com ele (m=4 67,2 contra 68,1). A quantizacao em bloco e as 2 barreiras
   custam <= 1,3% (m=8), nao justifica mexer no epilogo do gu.
4. **Ocupacao: nao ha espaco.** `__launch_bounds__(256,3)` pede 3 blocos x ~47 KB = 141 KB de smem estatica, e o SM tem
   100 KB (2 x 47 = 94 KB ja usa quase tudo); alem disso 3 blocos precisariam de <= 85 registradores (hoje 128, com spill
   a 24-88 B). Cortar smem para caber exigiria desfazer o x de 8 colunas em smem (o ganho de 3o bloco nao e medivel sem isso).

Onde sobra tempo (m=8, 94,7 us por camada, piso 57,5): so cargas 74,5 (1,30x o piso); so decodifica 87,9; completo
94,7. Ou seja, 17 us acima das cargas puras, ~13 us de decode que nao se esconde atras das cargas (pipe INT) e ~7 us de
dp4a + LDS. O que ainda daria algo e reduzir instrucoes do decode (hoje ~6 prmt + 2 lop3/shift por palavra) ou cargas
em voo (cp.async), mas nenhuma chega a 82 us/camada (3,3 ms) com o que foi medido: o limite de cargas puras (74,5) deixaria
so ~7 us para todo o resto. Registro como melhor resultado desta fase: **m=8 3,79 ms/40 (kernel `vo_moe_00`, `sg` 0 ou 1)**.
Para a V2 a integracao e a da rodada 2 (a permutacao de x e interna ao kernel; nada muda na assinatura).
