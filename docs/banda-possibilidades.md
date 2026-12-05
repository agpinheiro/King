# Banda no decode: onde estamos e o que ainda dá para tentar

Resumo de 2026-12-05 para pensar em possibilidades. Rótulos: **[medido]**, **[estimado]**
(conta com números medidos), **[hipótese]** (não verificado).

## 1. A régua

- Teto de leitura da 3090: **884 GB/s** [medido] (936 nominal).
- Um token lê **2.640 MiB = 2,768 GB** de pesos [medido], então a 100% leva **3,13 ms** (~318 t/s).
  95% é ≤ 3,30 ms/token (~302 t/s).
- O token é uma cadeia de **~403 níveis de dependência**: 10 por camada × 40, mais 3 da cabeça
  [contado]. Em média ~6,9 MB por nível, mas muito desigual:

| classe | MiB/token | % dos bytes | níveis/token | observação |
|---|---|---|---|---|
| GDN denso (qkv_gate, ssm_out, beta_alpha) | 758 | 29% | 60 | matrizes de 8–17 MiB |
| experts roteados (8 de 256) | 520 | 20% | 80 | endereço só depois do top-k |
| output (cabeça) | 398 | 15% | 1 | uma matriz grande, flui bem |
| hyper-connections | 311 | 12% | **162** | 40% dos níveis com 12% dos bytes, ~1,9 MiB por nível |
| atenção q/k/v/o | 276 | 10% | 20 | |
| recorrência GDN / núcleo da atenção | (estado) | — | 40 | sem pesos; lê 2 MiB de estado por camada GDN |
| router | (no GDN/HC) | — | 40 | junto com o gate_up do shared expert |
| shared expert | 128 | 5% | (0) | cabe nos níveis do router e dos experts |

O problema não é ler os bytes, e sim ler **~400 pedaços em fila**, cada um esperando o anterior.

## 2. O que foi medido

| caminho | ms/token | banda | nota |
|---|---|---|---|
| llama.cpp | ~9 | ~37% | referência |
| gemv_fast, um kernel isolado | — | 79–96% por launch | perde na rampa e na cauda de cada launch |
| **F4a: CUDA graph por token (caminho atual)** | **6,7** | **47%** | 149 t/s |
| megakernel r1–r3 (anel cp.async, contadores, x pelo último SM) | 15–17 | ~20% | handoff caro |
| megakernel: **só streaming, sem dependências, 16 warps com `ld.global.nc`** | 3,05 | **96–98%** | o hardware entrega |
| megakernel r4: só as 403 barreiras, sem pesos | 0,94 | — | ~2,3 µs por nível, com top-k lento |
| megakernel r4: pesos + barreira por nível, sem cálculo | 4,9–5,9 | 51–61% | parou aqui |
| megakernel r4: os mesmos pesos sem barreira de grade | 3,62 | 83% | |
| esqueleto: 400 níveis de 2 MiB, só streaming | — | 54% | 4,4 µs por nível contra 2,4 ideais |

Custos isolados [medido]:
- **Barreira de grade:** 0,63 µs em microbench e ~0,9 µs dentro do kernel.
- **Custo exposto por dependência no esqueleto:** **δ ≈ 3,7 µs**. Precisaria ficar perto de
  0,5 µs se nada se sobrepuser.
- **Atraso do SM mais lento:** ~1,5 ms por token. A barreira paga o máximo dos 82 SMs, não a média.
  Cada warp recebe só 0 a 3 tiles de 2–6,7 KB por nível.
- **Lookahead em registradores** (pedir os pesos do nível seguinte antes da barreira) **não
  ajudou**: 5,34 contra 4,90 ms sem ele. **Ninguém descobriu por quê.**
- **Prefetch no L2**, no graph e no megakernel, não deu ganho. O L2 de 6 MB é reescrito em ~7 µs.
- Montar o x no último SM a chegar custava 17–46 µs por tarefa contra ~2 previstos. Causa provável
  [hipótese do Fable, com números que fecham]: um SM lendo dados frios com 1/82 da banda, em
  rodadas sequenciais, e a mesma entrada refeita várias vezes.

Literatura [publicado]: megakernels de decode chegam a **62–86%** do pico.
- Hazy, Llama-1B na H100: 78%.
- MPK, Qwen3-8B na A100: ~80%.
- MegaQwen, Qwen3-0.6B **na 3090**: 71%.
- Cohere, MoE de 30B na H100: 62% em batch 1.

Ninguém publicou 95% fim a fim.

## 3. O modelo de custo e a pergunta-chave

Com lookahead funcionando, a memória não para durante as esperas. O tempo do token fica:

```
T ≈ max( bytes / B ,  bytes / C + N · δ )
```

B = 884 GB/s; C = velocidade de calcular sobre pesos **já no chip**; N ≈ 403; δ = espera exposta
por nível. Para 95% (T ≤ 3,3 ms):

| se C for... | folga para as esperas | δ máximo por nível |
|---|---|---|
| C ≈ B | ~0 | 95% impossível |
| C = 1,5 × B | 1,1 ms | ~2,7 µs |
| C = 2 × B | 1,6 ms | ~4 µs |
| C = 3 × B | 2,1 ms | ~5 µs |

**Ninguém mediu C ainda.** O Fable inferiu C ≈ B porque trocar o formato do x muda 10–17% da
vazão. Mas isso mede o cálculo misturado com a leitura, não o cálculo sozinho.

Conta de teto [estimado]: a 3090 faz ~18 T operações inteiras/s. Desquantizar IQ4_XS e fazer o
produto com dp4a custa algo como 2–4 operações por byte, o que daria C na casa de 4–9 TB/s, ou
seja **5–10× B**. Se isso se confirmar, **95% volta a ser fisicamente possível**: o δ medido
(~3,7 µs) caberia na folga. Para isso a memória teria que nunca parar, com 1–2 níveis de pesos
sempre bufferizados no chip (smem ~8 MB + registradores ~20 MB).

**Esta é a medição que decide se vale insistir.**

## 4. Possibilidades

### A. Medir antes de construir (barato, decide o resto)

1. **C por formato** (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0) com os pesos já em smem, x em smem, todos os
   SMs. Se C ≥ 2 × B, o caminho do megakernel com buffer profundo está aberto. Se C ≈ B, morre.
2. **Por que o lookahead em registradores não sobrepõe.** Hipótese [não verificada]: a barreira de
   grade usa um fence (`__threadfence`/release). No hardware, o `MEMBAR` espera os acessos à
   memória **pendentes daquela thread**, inclusive as cargas de lookahead, e isso drena exatamente
   a sobreposição que se queria. Teste:
   - só uma thread que não carregou nada faz o fence e sinaliza;
   - ou o lookahead vai por `cp.async` para smem, que não é drenado pelo fence até o `wait`.

   Conferir no SASS (MEMBAR, DEPBAR, ordem das LDG).
3. **Esqueleto com buffer de 2 níveis**: os pesos dos níveis k+1 e k+2 em smem via `cp.async` antes
   de cada barreira, cálculo stub. Se der ≥ 85%, o resto é engenharia.

### B. Cortar níveis da cadeia (reduz N diretamente)

4. **Fusão split-K de GEMVs encadeados.** Quando o próximo GEMV recebe f(y) com f elemento a
   elemento, o SM que produz uma fatia de y já calcula a contribuição parcial
   `W2[:, fatia] · f(y_fatia)`. Só falta somar as parciais, e um nível some.
   - Candidatos: gate_up → swiglu → down dos experts e do shared expert, e out_proj → hc_down.
   - A norma RMS sai do caminho pela identidade `W·(rs ⊙ v) = Σ_s rs_s · (W_s · v_s)`.
   - Pode tirar 2–3 níveis por camada (~25% de N) [estimado].
   - Custo: a soma das parciais em ordem fixa (determinística).
5. **Juntar níveis independentes:**
   - qkv_gate + beta_alpha;
   - q/k/v da atenção;
   - router + gate_up do shared expert;
   - down do shared expert junto com os experts.

   Parte já entrou na r4.
6. **Replicar resultados minúsculos em todos os SMs** (top-k, silu do li, beta/alpha, inject) em
   vez de esperar por eles. Troca uma dependência de grade por cálculo redundante barato.

### C. Diminuir δ

7. **Balanceamento dinâmico dentro do nível** (contador atômico de tiles) em vez de divisão
   estática. Ataca o ~1,5 ms de atraso do SM mais lento. Não testado.
8. **Sincronização em árvore ou por produtor:** cada consumidor espera só as fatias de que depende,
   não a grade inteira. Isso era o desenho r1–r3, que falhou por outras razões (x e varredura de
   ouvintes), não necessariamente pela ideia.
9. **Descritores em smem** e um warp controlador (padrão do MPK e da Cohere). Nada de copiar
   structs de 192 B para a pilha.

### D. Fora do megakernel

10. **Fusões no graph** (próximo passo combinado): 6,7 → ~5,8 ms [estimado pelo Fable].
11. **Graph em duas filas** (ideia do MegaOps): kernels pares e ímpares em streams diferentes, com
    flag de dependência no device. O kernel k+1 enche o buffer enquanto o k calcula: lookahead de
    um nível sem megakernel. 60–70% [palpite].
12. **MTP (F6, em andamento):** mais tokens por passo. Não muda o % por passo, mas aumenta t/s.
13. **Requantizar o denso:** router F32 → F16 e Q8_0 → Q6_K/Q5_K, −235 a −340 MiB/token. Mais
    t/s, % igual.
    Checado em 2026-12-05 pelo header: os GGUFs prontos são **mais pesados por token** que o atual
    (UD-IQ4_XS, ~2.536 MiB estimados). UD-Q4_K_M 3.042, bartowski IQ4_XS 2.948 e Q4_K_S 2.978,
    UD-Q3_K_XL 2.805: o denso fica em Q8_0. A exceção é o bartowski Q4_0, com 2.129 (−16%), mas em
    Q4_0/Q4_1/Q5_0, que precisam de kernels novos, e com qualidade a validar. Adiado pelo usuário.

## 5. Caminho sugerido se a decisão for insistir nos 95%

1. Medir **A1** (C) e **A2** (o fence drena o lookahead?). Um dia, no máximo.
2. Se C ≥ 2B e o lookahead sobrepuser: esqueleto **A3** com buffer de 2 níveis. Portão: ≥ 85% só
   com streaming e barreiras.
3. Com o portão passando: **B4/B5/B6** para cortar N, e só então o cálculo real e a integração
   com o modelo.
4. Se C ≈ B ou o lookahead não sobrepuser de jeito nenhum: 95% fica fora. Ficar com graph,
   fusões e MTP (meta ~80%).

Arquivos: `PLAN.md` (fases e números), `logs/mk/` (linhas do tempo r1–r4), `crates/qr-cuda/kernels/mk4.cu` e
`crates/qr-model/examples/mk4_bench.rs` (r4 e esqueleto), `logs/gemv-bench-f3.txt` (GEMV isolado).

## 6. E dataflow execution?

A pergunta é quando cada operação pode começar. No dataflow ela dispara assim que as entradas de
que depende ficam prontas, sem barreira global.

- **Já tentamos uma forma disso:** o megakernel r1–r3 era dataflow por tarefa, com contadores de
  "pronto" e varredura de ouvintes. Falhou pela implementação: o x montado por um SM só, o
  desequilíbrio e a varredura. Não falhou pelo conceito. O MPK (~80% na A100) também executa assim.
- **O limite do dataflow por tarefa:** um GEMV denso precisa do vetor de entrada **inteiro**, porque
  cada saída soma todas as entradas. A dependência é de todos para todos e, na prática, vira
  barreira. Trocar a barreira por flags não muda isso.
- **A versão que muda o jogo é o dataflow por fatia (split-K):** o próximo GEMV não espera o vetor
  inteiro. Cada fatia de entrada que fica pronta já contribui `W2[:, fatia] · f(x_fatia)` para a
  soma parcial, e a espera vira acumulação em paralelo com o streaming.
  - Isso funciona quando f é elemento a elemento ou separável: swiglu, ganho da norma e a escala
    RMS (`W·(rs ⊙ v) = Σ_s rs_s·(W_s·v_s)`).
  - O GDN e a atenção são por cabeça: as 32 cabeças do GDN são independentes, e cada uma só precisa
    da sua fatia de q/k/v.
- **O que continua global de verdade** [contado no forward, estimativa]:
  - o top-k do roteador, que precisa dos 256 logits;
  - o gate sigmoid das hyper-connections, sobre o vetor de 260 que é a soma de 8192 entradas;
  - a soma final das parciais antes de cada não linearidade que não separa.

  Ficam ~4–5 pontos de sincronia por camada em vez de 10. Cada um é "esperar as parciais
  somarem", um contador, não uma barreira de grade.

**Como testar barato:** um esqueleto com 2 GEMVs encadeados por split-K (gate_up → swiglu → down de
um expert, e out_proj → hc_down), comparando contra a mesma cadeia com barreira. O portão é o
custo exposto por dependência cair de ~3,7 µs para ≲1 µs. Se cair, o dataflow por fatia vira a
base do megakernel r5. Isso combina com o A1/A2 da seção 4 (medir C e o fence).

## 7. Resultados das medições A1, A2 e A3 (2026-12-05)

Dados em `tools/probe/results/`. Rótulos como acima.

**A1: velocidade de cálculo C com os pesos já no chip [medido].**
- Com x em int8+dp4a, **C ≥ 2 × 884 em todos os formatos**:
  - IQ4_XS: 2,07×, a classe de bytes dominante e a mais apertada;
  - Q4_K: 4,9×;
  - Q5_K: 5,1×;
  - Q8_0: 8,1×.
- Com x em f32, o IQ4_XS cai para 1,30×.
- O cálculo não fecha a porta, desde que o x seja int8 nos formatos de 4 bits.

**A2: por que o lookahead não ajudava [medido no esqueleto].**
- **Não é o fence.** Sem fence o resultado praticamente não muda.
- **É a ordem.** Pedir os pesos do próximo nível **antes** do arrive põe o arrive e o poll numa fila
  atrás de dezenas de cargas pendentes (head-of-line [inferido]). Pedir **depois** do arrive (LATE)
  derruba δ de ~2,5 para **0,35–1,0 µs**.
- No SASS, o release vira MEMBAR.ALL.GPU + ERRBAR + RED.
- Os "3,7 µs" eram um artefato de ordenação, não um piso do hardware.
- **Porém** a referência sem barreira do mesmo esqueleto só chega a ~52% de 884. Mesmo a melhor
  variante fica abaixo de 60%.

**A3: dataflow por fatia, sem barreira [medido].**
- δ ≈ **5 µs por dependência, igual à barreira**. O dataflow ganha no máximo 0,5 µs.
- A cadeia longa com cálculo real (403 níveis) dá 41–44% de 884.
- **O piso do mesmo código sem nenhuma sincronização é só 66–72%.**
- Limites do protótipo:
  - x em f32, não int8;
  - linhas divididas por contagem, não por bytes;
  - sem split-K de verdade entre gate_up e down;
  - níveis pequenos com ~3 linhas por SM.

**Leitura.**
- O gargalo deixou de ser a sincronização (A2 mostra como torná-la barata) e passou a ser **o
  pipeline por nível**. Quando cada nível tem 1,6–7 MB divididos entre 1.312 warps, cada warp faz
  2 a 4 cargas, espera a latência inteira, calcula e só então pede o nível seguinte.
- Streaming contínuo dá 96–98%; os mesmos bytes picados em 400 níveis dão 52–72% mesmo sem
  sincronia.

**O próximo portão, se insistirmos:** um motor de streaming que mantenha **≥ 2 níveis de pesos em
voo** de forma contínua, com a ordem LATE, x int8 e divisão por bytes. Ele precisa dar **≥ 85% na
cadeia longa sem sincronia**. Sem esse piso nada acima dele chega a 85%. A profundidade 2 via
cp.async no esqueleto ainda não melhorou sobre a profundidade 1, e isso é o que precisa ser
entendido primeiro.

## 8. Motor de esteira do Fable (f4-stream, 2026-12-05)

Resultados em `tools/probe/results/s0..s3*.txt`.

**Portão 1, sem sincronia entre níveis: passou com 93,6% de 884 [medido].**
- Esteira contínua: um launch por token, 16 warps lendo em registradores e conta real com x int8.
- Cada warp tem uma fatia de cada nível, com uma rotação por nível que equilibra os bytes
  acumulados de cada warp. Sem a rotação, dá 81%.
- Só o transporte, sem conta, dá 95,3%.
- A profundidade em voo não era o problema: 8 KB por SM já saturam a 99%.

**Portão 2, com as dependências reais: falhou com 42–43% [medido].** É correto bit a bit contra a
referência de um launch por nível. Por camada, contra 64,7 µs ideais:

| componente | µs |
|---|---|
| montar o x em todo SM, redundante, limitado por instruções | 67 |
| atraso do SM mais lento + rampa por nível | 35 |
| sincronias, poll e top-k | ~70 |

**Achado novo (S3) [medido]:** o custo da sincronia depende de quanta demanda está na fila da DRAM.

| warps por SM lendo | barreira de grade |
|---|---|
| 4 (já 99,7% da banda) | 0,86 µs |
| 6 | ~3 µs |
| 8 | ~7 µs |
| 15 | 20–26 µs |

Pedir mais do que o joelho só cria fila, e toda leitura pequena (flags, x) espera nela.

**Teto atualizado (estimativas do Fable):**
- Síncrono por nível, com o x montado uma vez e distribuído, e a demanda no joelho: **55–68%**.
- ≥ 85%: exige outro motor. Warps carregadores presos no joelho enchem uma FIFO em smem de
  ~60 KB (~5,5 µs de DRAM), e o cálculo fica desacoplado da leitura. A conta sozinha roda a ~130%
  da DRAM, o que sobra ~1,75 µs por nível para sincronia, x e top-k. Plausível, não provado, e é
  uma reescrita.
- 95% com dependências: ele não promete.

## 9. Motor desacoplado com FIFO em smem (f4-fifo, S4, 2026-12-05)

Código em `tools/probe/s4_fifo.cu`; resultados em `tools/probe/results/s4_*.txt`.

**Desenho:**
- 4 warps carregadores no joelho, 1 mestre e 11 consumidores por SM.
- Anel de 64 KB em smem, com consumo dinâmico.
- x distribuído: cada SM monta uma parte e todos copiam.
- O top-k escolhe de fato os experts e o estado alimenta a cadeia.
- Bit a bit correto na cadeia real de 403 níveis.

**Resultado: 58,5% de 884 com dependências reais (portão de 85% falhou) [medido].**

| variante | % de 884 |
|---|---|
| graph atual (referência) | 47,4 |
| síncrono por nível + x distribuído | 49,9 |
| **FIFO + dependências reais** | **58,5** (59,5–61,1 numa variante anterior) |
| sincronia + conta, sem DRAM | 80,2 (é o teto desta estrutura de sincronia) |
| sem sincronia | 95,1 |

**Limite:** a sincronia por nível é aditiva. São ~5,7 µs × 403 ≈ 2,3 ms: barreira 1, montagem do x,
barreira 2, cópia para smem e a cauda. Cada etapa é uma ida e volta à memória global sob
streaming, de 0,5 a 1,3 µs. O anel de 64 KB quase não dá lookahead real, porque os 11 consumidores
seguram o anel inteiro. Teto estimado desta estrutura: 68–71%.

**Para passar de ~70%** é preciso **menos pontos de sincronia**, não sincronia mais barata. Caminhos:
- fusão split-K dos níveis encadeados (seção 4, B4);
- remover a barreira 2 por tags;
- lookahead além da smem.

## 10. Menos níveis por token (f4-merge, S5, 2026-12-05)

`tools/probe/s5_merge.cu` é o S4 com o mapa segmento → nível configurável (`-DFUSE=10|9|7`) e pisos
novos. Resultados em `tools/probe/results/s5_fuse*.txt`. Tudo **medido** na 3090, x int8, melhor de
N lançamentos, 0 divergentes contra a referência nível a nível do mesmo layout.

| variante | níveis/token | ms | % de 884 |
|---|---|---|---|
| S4 como estava | 403 | 5,24 | 58,5 |
| FUSE=10: S4 + leitura do top-k em 2 loads `float4` (era 8 escalares em série) | 403 | 5,07 | 60,5 |
| FUSE=9: `exp_gate_up` usa o x do nível do router (é o forward real, §3.7) | 363 | 5,04 | 60,8 |
| FUSE=7: **teto emulado** do split-K (ssm_out e os downs no nível do produtor, sem parciais) | 283 | 4,84 | 63,3 |

O FUSE=7 não é um motor correto do modelo: ele dá aos GEMVs encadeados o x do nível anterior, que é o
que um split-K perfeito (sem tráfego de parciais e sem desbalanceamento) entregaria. É teto, não
resultado.

Pisos (incorretos, só tempo), % de 884:

| piso | FUSE=10 | FUSE=9 | FUSE=7 |
|---|---|---|---|
| experts estáticos (sem espera do top-k) | 62,9 | 62,5 | 66,4 |
| sem barreira 2 | 63,8 | 64,6 | 66,2 |
| sem barreira 2 + experts estáticos | 66,4 | 66,9 | **69,3** |
| 1 barreira por nível, sem transporte de x | 79,5 | 79,3 | 79,5 |
| idem + experts estáticos | 82,5 | 82,4 | 82,9 |
| sincronia + conta, sem DRAM | 80,2 | 76,0 | 90,9 |
| sem sincronia | 96,1 | 96,1 | 95,8 |

Sincronia por camada (µs, FUSE=9 → FUSE=7; ideal de DRAM 64,7): conta 63,7 → 66,9, skew 9,2 → 10,0,
barreira 1 5,2 → 4,2, montagem do x 10,6 → 9,8, barreira 2 11,6 → 8,4, cópia 12,1 → 9,8, cauda
3,4 → 2,8, total 115,7 → 111,9. Por nível: barreira 1 ~0,6, montagem 1,3–1,9 (0,15 quando o x é
grande e já veio espalhado), barreira 2 0,9–2,3, cópia 0,8–1,7, cauda 0,3–0,6.

**Portão de 70%: não passou.** Melhor medido com dependências reais e aritmética fiel: 60,8%.

O que limita, pelos pisos:

1. **Cortar níveis rende pouco.** 403 → 283 níveis vale +2,8 pontos, e o piso de "1 barreira por
   nível, sem x" dá 79,5% com 283 ou com 403 níveis. O custo não é o número de barreiras; é o
   **transporte do x pela memória global** (montagem + barreira 2 + cópia ≈ 28–34 µs por camada, 3
   idas e voltas por nível) e o fato de que o tempo do nível é DRAM restante + conta: a pré-carga
   do anel não vira crédito.
2. **A espera do top-k** vale 2–3 pontos (8,9 µs por camada entre liberar o x do nível do router e
   ter os ids; os 4 carregadores param). O split-K do router dentro do hc_up2 (router é F32,
   256 parciais por SM) removeria isso; o piso "experts estáticos" já mede o ganho máximo.
3. **Somando tudo o que os candidatos 1–3 poderiam dar** (teto emulado de split-K + sem barreira 2
   + sem espera do top-k) o piso é 69,3%, ainda abaixo do portão e sem o custo dos parciais.
4. Teto de qualquer motor síncrono por nível, mesmo com x de graça: 79,5–82,9%. Os 85% pedem outra
   estrutura (x produzido no SM que consome, ou dependência por fatia e não por nível).

Tentado e sem ganho (medido): liberar o anel quando o tile está em registradores (`-DEARLY=1`,
60,8%); profundidade dos carregadores; montar x pequeno no próprio SM (`XLOC=8`).

Não feito: split-K real com parciais (o piso 3 mostra que não fecha o portão; as unidades de coluna
são grossas, 256 elementos nos K-quants, 16–64 unidades para 82 SMs, e o hc_up 8192×256 daria
2,7 MB de parciais); por isso também não houve comparação fp32 contra a cadeia não fundida — nenhuma
variante correta mudou a aritmética.

## 11. S4 no modelo real (f4-int, 2026-12-05)

`QR_MK=1` roteia `decode`/`decode_chain` pelo motor desacoplado (`kernels/s4.cu`, `forward/fast/s4.rs`);
o graph continua padrão. Correto: PPL 5,3359 ± 0,132 (graph 5,3253), top-1 278/300 (QR_SLOW 272/300
na mesma conferência), testes passam. Velocidade, mesma sessão: **S4 7037 µs / 142,1 t/s / 44,5%**
contra **graph 6550 µs / 152,7 t/s / 47,8%**. A estimativa era ~5,2 ms.

Onde vai o token no S4 (`QR_MK_PROF=1`): espera de pesos 46,0%, cola (combine+norm do HC, split
local) 26,9%, cópia do x 11,5%, barreiras 8,2%, evento do router 7,5%. Cerca de 54% do token é
sincronia e cola, ~10 µs por nível contra ~6 µs no probe. A primeira versão levava 9,9 ms; dividir
a cola do HC em duas fases de 64 unidades e fazer o split do HC no próprio SM trouxe para 7,04.

Limites: atenção densa (ctx ≤ 2048) e MTP só no graph.

Leitura: confirma a seção 10. Com sincronia por nível e x pela memória global, o modelo real fica
abaixo do graph; o teto medido desse desenho é ~80–83% mesmo com x de graça. Passar do graph pede
tirar o x da memória global (produzido no SM que consome) ou dependência por fatia.

## 12. Intermediário local (S6, f4-local, 2026-12-05)

Princípio: o dado intermediário fica perto de quem o consome (registradores/smem do mesmo SM; na
pior hipótese L2). Probe `tools/probe/s6_local.cu` (+ calibração `s6_cal.cu`), formas, formatos e
bytes reais, pesos sintéticos, dependências reais (top-k de verdade, q/k, rms por cabeça, scores).
Resultados em `tools/probe/results/s6_cal.txt`, `s6_local.txt`, `s6_variantes.txt`.

**Resultado: 64,6% de 884 (571 GB/s, 4,82 ms/token).** Acima do S4 no probe (58,5–60,8%), abaixo
do piso dos motores síncronos do S5 (79,5–82,9%) e do portão de 75%. Não integrar.

### Calibração (s6_cal)

- Um SM sozinho lê 57–58 GB/s; **16 SMs já dão 94% do teto**, 24–82 SMs dão 94–96%. Equilíbrio de
  bytes por SM **não** é obrigatório: basta ≥16–24 SMs lendo a cada instante.
- Troca com a DRAM parada: barreira 0,68 µs; all-reduce de 2048 valores de 82 SMs por
  `red.global.add` + leitura 1,9–2,0 µs; scatter em slots + soma do dono 2,76; difusão de 8 KB
  para todos 2,55. RED é o mais barato; a troca custa ~1–2 µs, não os 28–34 µs/camada do x do S5.

### Mapa de colocação (64 SMs donos, 16 do shared expert, 82 no router e na cabeça)

| bloco | dono (por SM) | local (registradores/smem) | sai do SM |
|---|---|---|---|
| HC (2× por camada) | 32 elementos do resíduo × 4 streams; R mora em smem | combine, rms parcial, hc_down por **colunas** (blocos Q8_0 nativos de 32 colunas, W·(rs⊙v)=Σ rs_s W_s v_s), hc_up por **linhas** (1 bloco Q6_K = 1 linha), σ(gate), a[e] | RED de li (1040 + 4 ssq) → todos; a/f (2048 f32) difundido → todos montam as imagens de x em smem |
| GDN | 64 colunas de uma cabeça v (grupo de 4 SMs por cabeça k) | linhas v e z, estado S das colunas, regra delta, σ(z), 64 colunas do ssm_out (parcial em smem, escala no fim) | q/k da cabeça (grupo, escondida atrás de v/z); ssq da cabeça (par); RED de y |
| atenção | 64 dims de uma cabeça q (grupo de 4) | linhas do gate, V das dims, ×σ(gate), 64 colunas do attn_output | q (grupo), k/v novas (grade), scores (grupo, bloqueante), RED de y |
| MoE | 64 colunas ffn de um expert escolhido | linhas gate/up (IQ4_XS), h em int8, 64 colunas do down (Q4_K reempacotado em peças de 64 colunas, +11% nos bytes do down) | logits do router (257 f32, top-k replicado em todo SM); RED de z |
| shared | 32 colunas ffn (16 SMs) | gate/up/down, bloco Q8_0 nativo | RED de z |
| cabeça | linhas do output | logits e argmax local | 82 pares (valor, índice) |

Bytes por SM e por camada GDN: HC 61,3 KB ×2, misturador 436 KB (+32 KB escritos), MoE 241 KB
(shared 229 KB; os 2 SMs restantes só 25 KB de router). Desequilibrado de propósito; ver calibração.

**O que o princípio não consegue manter local** (e o custo medido, µs por camada GDN): li do HC
(redução de 1044 valores, 2×: esperas 1,35 + 0,77), a/f (difusão de 2048, 2×: 0,90 + 0,84 de
espera + 0,92 + 1,13 de leitura), y e z (reduções: 2,43 e 3,06), q/k por cabeça e rms (0,87 +
1,48), logits do router + top-k (7,22, dos quais 3,8 escondidos atrás do staging do HC). Na atenção
somam-se os scores (2,1). **Trocas por token: ~293 de grade (7 por camada + 3 da cabeça + 10 de kv)
e 80 de grupo**, cada uma um contador + RED, contra 403 níveis com 2 barreiras, imagem de x e cópia.
O número de trocas não caiu; o custo de cada uma caiu ~10×. Esperas somam 18,9 µs/camada (17%).

### Onde vai a camada (GDN 108,8 µs, atenção 109,1 µs, ideal 65,8/66,4; cabeça 495 contra 472)

- Etapas que leem pesos: 71 µs para 58,2 MB → **~92% do teto dentro das etapas**. O pareamento
  produtor/consumidor funciona: v/z 17,6 µs (ideal 17,5 com o staging), expert 14,2 + 5,8.
- **Janela do HC: 2 × ~9,3 µs de conta em smem + ~3,9 µs de esperas com a DRAM parada.** É uma
  cadeia serial (combine → hc_down → redução → hc_up → redução → difusão); a latência é de conta
  (hc_down 4,2 µs, hc_up 4,2 µs em só 4 warps), não de troca.
- Esperas fora da janela: ~15 µs (E6 3,1; E4 2,4; top-k 7,2; grupo 2,4).

Pisos: experts estáticos 65,2%; sem sincronia 78,9%; só transporte com sincronia 69,4%; só
transporte sem sincronia 86,8% (streaming puro: 95,6%).

### O que a medição refutou ou confirmou

- Refutado: "equilíbrio de bytes por SM é obrigatório" (16 SMs saturam a DRAM).
- Refutado: "ops pequenas do HC replicadas por SM". Os pesos do HC são 4 MB por mistura; replicar
  é inviável. O que se replica é só lo (256), top-k e softmax; o HC vira partição + 2 reduções.
- Confirmado: pareamento linha→coluna no mesmo SM elimina o transporte do x (0,9–1,1 µs de difusão
  por mistura contra 28–34 µs/camada) e o reempacote por colunas é barato (+11% só no down).
- Refutado: "tirando o x da memória global passa do piso síncrono". O que sobra é a latência da
  cadeia do HC e as esperas, com a DRAM ociosa em ~1/3 da camada.
- Tentado e pior: HC direto da DRAM (`-DSTAGE=0`, 53,4% com LA) e híbrido (`-DSTAGE=2`, 62,4%);
  adiantar em registradores a 1ª rodada da etapa seguinte (`-DLA=1/3/4`: 58,4 / 53,3 / 56,3%).
  A piora do LA aparece até no piso de transporte (86,8 → 72–78%); causa não investigada
  (suspeita: derramamento de registradores no kernel monolítico).

### Recomendação

Não integrar. 64,6% no probe; o S4 perdeu ~15 pontos do probe ao modelo, então no modelo isto
ficaria perto do graph (47,8%). O desenho de dados está certo e fica; o que falta é ocupar a DRAM
durante as janelas do HC e do top-k. Próximo passo, ainda em probe: juntar a posse local do S6 com
o anel de lookahead do S5 (carregadores separados dos warps de conta, em vez de registradores no
mesmo warp) e encurtar a conta do HC (hc_up em 16 warps; 1040 endereços de RED disputados por 64
SMs). Estimativa com as constantes medidas: janelas ocupadas → ~86 µs/camada (~76%); top-k
escondido → ~80%. Sem plano de integração nesta rodada (portão de 75% não atingido).

Limites do probe: pesos sintéticos; ganhos das norms = 1; conv1d do GDN, RoPE e PLE fora; KV de 64
posições f32; conferência por determinismo (saída idêntica com atrasos aleatórios antes de cada
arrive, e divergente sem sincronia) + auto-teste das peças por colunas contra o host (1,6e-6), sem
referência escalar do forward inteiro.

## 13. S6, segunda rodada (f4-local2, 2026-12-05): alvo de 70%, não atingido

Mesmo probe (`tools/probe/s6_local.cu`), cada mudança atrás de um `-D`. Resultados em
`tools/probe/results/s6_ablacao.txt` (tabela) e `s6_local2.txt` (configuração padrão, com fases).

**Resultado: ~69% de 884 com dependências reais** (4,49–4,53 ms nas medições A/B, 68,7–69,4%; 68,1%
no lote final de ablação, em que a base também caiu de 64,7% para 63,4% — deriva da máquina de ~1
ponto entre lotes). Ganho sobre a seção 12: **+4,5 a +4,7 pontos**. Portão de 70% não atingido.

### Ablação (lote final; a coluna "sem ela" desliga só aquela mudança)

| mudança | flag | sem ela | contribuição |
|---|---|---|---|
| todas ligadas (padrão) | — | **68,1%** (4,574 ms) | — |
| hc_up em 512 threads (¼ de bloco Q6_K por thread, lido de smem) | `HCUP16` | 66,9% | +1,2 |
| lookahead por cp.async na região do hc_down, depois do arrive de E1 (q/k, q, router) | `LAS` | 67,1% | +1,0 |
| lookahead do hc_up seguinte na região do hc_up, depois do arrive de E2 | `LAU` | 66,0% | +2,1 |
| hc_down da próxima camada pré-carregado na espera de E6, não entre router e top-k | `SDL` | 67,6% | +0,5 |
| top-k com reduções de warp (`topk8r`) + softmax em 8 lanes | `TKP` | 67,0% | +1,1 |
| nenhuma (motor da seção 12) | — | 63,4% | soma medida: +4,7 |

Pisos do padrão: experts estáticos 69,2%; sem sincronia 78,9%; só transporte com sincronia 76,3%;
só transporte sem sincronia 87,8%.

Tentado e pior (mesmo lote): segunda fatia de lookahead da etapa seguinte na região do hc_up
(`LAU=2`, 66,6%); shared expert espalhado nos 64 donos, com as linhas atrás do top-k (`SHW=1`,
66,1%); linhas k do GDN nos 16 SMs do shared (`KSH=1`, 66,0%); linhas k/v novas da atenção nesses
SMs (`KSH=2`, 67,8%, dentro do ruído); linhas do shared adiantadas em smem (`LAS=3`, 66.2%); top-k por
contagem de posto em 16 warps (removido: 21–26 µs por camada contra ~3).

### Fases (padrão; GDN 99,5 µs, atenção 105,2 µs, ideal 65,8/66,4; cabeça 500 contra 472)

| GDN, µs | seção 12 | agora |
|---|---|---|
| janela do HC ×2 (conta em smem + E1/E2 + difusão) | 22,6 | 26,7 (inclui a emissão do lookahead) |
| esperas de fim de etapa (z, y) | 5,5 | 6,9 |
| linhas q/k | 10,4 | 7,6 |
| linhas v/z (+staging) | 17,6 | 16,6 |
| estado S, ssm_out, grupo, rms | 17,9 | 17,2 |
| router → experts prontos para começar | 14,8 | 4,7 |
| experts (gate/up + down) | 20,0 | 20,8 |

O ganho veio quase todo do trecho router → top-k (−10 µs): o staging do HC seguinte saiu dali
(a emissão de cp.async bloqueia os threads até ~7 µs com a DRAM disputada) e foi para as janelas.
As janelas não encolheram: receberam os bytes.

### O que esta rodada mostrou

1. **Carregadores separados não são o gargalo; smem é.** cp.async já é o carregador sem prender
   registradores nem warps. O que cabe numa janela é o smem livre naquele instante: 36 KB depois
   do hc_down e 27 KB depois do hc_up, por SM. Um anel maior não tem onde morar com o HC em smem.
2. **A conta do HC é o piso da janela.** hc_up em 16 warps cortou só ~0,2 µs da fase (4,2 → 4,0):
   2,7 µs são hc_up + escrita + arrive e 1,5 µs é ler P do L2. hc_down segue em 3,8–4,0 µs.
3. **As etapas são limitadas por latência de conta por warp, não só por DRAM.** Um tile K-quant
   leva ~7 µs por warp com 8 ou 16 warps ativos (q/k com metade dos tiles: 7,3 → 6,5 µs). As
   linhas Q8_0 com x em f32 rendem ~510 GB/s equivalentes; por isso a atenção é a camada pior.
4. **Especialização só vale para SMs realmente ociosos na mesma fase.** Tirar o shared dos 16 SMs
   dedicados e espalhar nos donos piorou 2 pontos; dar linhas k aos SMs do shared também piorou.
5. **Top-k: latência de cadeia serial num warp (~3,8 µs).** Reduções de warp cortam 1,3 µs; o piso
   com experts estáticos fica só ~1 ponto acima, então não há mais o que esconder ali.
6. Lookahead em registradores: o SASS tem o mesmo número de STL (53) e LDL (97 contra 96) com e
   sem `LA`; não é derramamento. Causa em aberto.

### Recomendação

Não integrar: ~69% no probe, abaixo do portão de 70%, e sem margem para a perda do probe ao modelo
(o S4 perdeu ~15 pontos; aqui a cola já está no probe — combine, norms, difusão, top-k — então a
perda esperada é menor, mas conv1d, RoPE, PLE, KV real e ganhos das norms entram todos como conta
por warp, que é o recurso que o item 3 mostra estar no limite). Sem plano de integração.

O que ainda pode render, em ordem: (a) x em int8 para as linhas Q8_0 (q, gate, attn_out, ssm_out,
shared), que são as limitadas por conta — muda a aritmética e pede conferência de PPL; (b) 32 warps
por SM em vez de 16, se a latência por warp for mesmo o limite (cabe em ≤63 registradores por
thread só para Q8_0/Q4_K); (c) HC fora de smem para abrir ~62 KB de lookahead por SM — medido pior
na seção 12 (`STAGE=0`), teria de vir junto com (b).

Limites: os mesmos da seção 12 (pesos sintéticos, norms com ganho 1, sem conv1d/RoPE/PLE, KV de 64
posições, conferência por determinismo + auto-teste das peças contra o host, agora incluindo o ¼
de bloco Q6_K e a peça de 8 colunas). Ruído entre lotes de ~1 ponto; dentro do lote, ~0,3.
