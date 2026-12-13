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
  compartilhado Q8_0 gate+up 1024 x 2048 e down 2048 x 512. Camadas Q5_K (2 gate/up, 1 down) NAO tem
  caminho.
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
