# llamAmpere: de onde vêm os "350 t/s" e o que serve para o King (estudo, 2026-12-07)

Estudo, não implementação. Nada do llamAmpere foi compilado nem executado, e nenhum código dele entrou no King. A fonte
foi lida num clone raso e esparso fora dos nossos repositórios, em `E:/DEV/King-wt/lamp-src`: `JakeATX/llamAmpere`,
commit `fd96d1014` (v0.8.1.2, 2026-12-06). Só código, docs e cabeçalhos foram baixados (~108 MB), sem os `models/`
nem os CSVs de ops. Todas as referências `arquivo:linha` abaixo são desse clone. Nenhuma GPU foi usada.

Também foram lidas estas fontes:
- as notas de release v0.8.0.5, v0.8.0.6, v0.8.1, v0.8.1.1 e v0.8.1.2 (`gh api repos/JakeATX/llamAmpere/releases`);
- a descrição do repositório no GitHub;
- os model cards `jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF` e `...-24GB-1M-3.7bpw-GGUF` no HF;
- o resumo do post do r/LocalLLaMA no agregador AGI Hunt. O post original no Reddit não pôde ser lido daqui.

Convenções do texto:
- **medido (LA)** é número publicado pelo próprio llamAmpere: nota de release, README ou comentário no código.
  Ninguém de fora reproduziu esses números;
- **medido (King)** vem do `docs/mtp-plan.md`;
- todo o resto é **estimativa**, e cada uma diz de onde vem.

## 0. Resumo

1. **O que é.** Um fork do llama.cpp em C++/CUDA, MIT, de um autor só (JakeATX, u/Brief-Tap-6616 no Reddit), afinado
   para `sm_86`. Está ativo (três releases em 24 h), com 513 estrelas e ~15k commits, a maioria herdada do upstream.
   O Qwen4-35B-A3B (`qwen4exp`) entrou em 05/12 (v0.8.0.5) e foi otimizado na v0.8.1 (06/12). É uma pilha enorme de
   kernels atrás de variáveis de ambiente, ligados por arquitetura numa tabela (`common/arch-defaults.cpp:177-266`).
2. **"350 t/s" não aparece em fonte nenhuma.** Os números que existem para o Qwen4 numa 3090, do maior para o menor:
   - **338 t/s**, vazão **somada de 4 usuários** (32K por slot): nota da v0.8.1;
   - **"330TPS (5K prefill) at 100k depth"**: a descrição do repositório, sem método;
   - **323 t/s** de média a 100K (6 sementes, respostas de 5K, temperatura ≠ 0) e **274 t/s** "conservador, sem RAG":
     o post do Reddit, lido pelo agregador;
   - **270,0 t/s** num usuário a 100K: arquivo de 3,7 bpw, **MTP embutido + cópia**, temperatura 1;
   - **258,0 t/s** (4,6 bpw, MTP) e **237,3 t/s** (4,6 bpw, DFlash2): v0.8.1.

   **Todos são decode com especulação**, temperatura 1, contexto de 100K, num modelo **requantizado** para o formato
   próprio deles (AmpInt+). Nenhum número **sem rascunho** do Qwen4 foi publicado para a v0.8.1. O "323 com RAG" contra
   "274 sem RAG" mostra que a média puxa para cima com Q&A sobre documento, onde a cópia do contexto acerta muito.
3. **Por que o número é alto:**
   - verificação barata em tensor core (`mma.sync m16n8k32` s8), com o **mesmo kernel** de T = 1 até T = 8, o que dá
     bit a bit entre o T = 1 e as colunas;
   - um **formato de peso feito para esse kernel**: uma escala por linha a cada 512 de K, níveis inteiros e ativações
     int8 rotacionadas por Hadamard em grupos de 256. O epílogo por sub-bloco de 32, que a Fase 1e do King achou
     caro, praticamente desaparece;
   - MTP com profundidade ≤ 3, aceite **p/q exato**, parada por confiança e cabeça de rascunho Q4_0 restrita a 65K
     linhas;
   - **cópia do contexto** antes do rascunho, inclusive dentro de strings JSON de tool calls (desfaz e refaz os
     escapes);
   - dezenas de fusões no grafo do llama.cpp, rodando como CUDA graph.
4. **Para o King, em ordem de ganho esperado** (§4):
   - (a) GDN da verificação com o estado lido **uma vez** para as T colunas;
   - (b) cópia ciente de JSON no lookup;
   - (c) MoE e linhas da verificação com a escala dobrada por linha em blocos de 512 (requantizar ou reempacotar);
   - (d) aceite p/q e parada por confiança quando o MTP voltar;
   - (e) vazão com vários pedidos, para subagentes.

   O (a) e o (b) não mexem no T = 1.

## 1. O projeto

| | |
|---|---|
| Repositório | https://github.com/JakeATX/llamAmpere (não é fork no GitHub; criado em 2026-09-07) |
| Base | llama.cpp mainline + TurboQuant do TheTom. Sucessor de `JakeATX/llama-cpp-qwen-ampere` |
| Licença | MIT, `Copyright (c) 2023-2026 The ggml authors` (`LICENSE`). Os pesos `jakeatx/Qwen4-*` são Apache-2.0 |
| Linguagem | C++ / CUDA (`ggml/src/ggml-cuda/` tem centenas de `.cu` próprios: `ai4-*`, `ait*`, `fattn-sjkvarn-*`, `q4-*`) |
| Estado | v0.8.1.2 de 2026-12-07; releases Linux e Windows (CUDA 12.4, sm_86) |
| Modelos | Inkling 2 Mini, Qwen3.8-27B, Qwen4-35B-A3B, Flash-Next, Gemma 4 31B |
| Comunidade | post no r/LocalLLaMA em 2026-09-15 (o do 27B) e outro em 2026-12-07 (o da v0.8.1, o dos 323 t/s); fio no X (@JakeKAllDay) |

O código é **estilo "ondas" de otimização**: cada kernel novo entra com uma variável `GGML_CUDA_Q4*`/`LLAMA_Q4S_*`,
uma trava "0-ULP" (saída idêntica à do caminho antigo) e, quando passa, vai para o `apply_env` da linha `qwen4exp` em
`common/arch-defaults.cpp`. A própria tabela registra o resultado da onda 4 (`:265`):

> Wave 4 3090 Ti 350 W 6-seed ABBA 100K: 242.97 vs 148.05 tok/s, +64.1%

Na mesma tabela está o que ficou de fora: o `GGML_CUDA_AI5_VERIFY_W2` era ~10 % mais lento e não dava a mesma saída.

## 2. Os números, com a fonte de cada um

### 2.1 Qwen4-35B-A3B, um usuário

| versão | arquivo | rascunho | 3K-6K | ~100K | prefill 100K | GPU | fonte |
|---|---|---|---|---|---|---|---|
| stock llama.cpp `59b716523` | UD-IQ4_XS | MTP ou nenhum (o melhor) | 147,5 | 128,2 | 3.763 | 3090 Ti 350 W | nota v0.8.0.5 |
| v0.8.0.5 | UD-IQ4_XS, KV f16 | MTP | 173,4 | 162,3 | 3.688 | 3090 Ti 350 W | nota v0.8.0.5 |
| v0.8.0.5 | UD-IQ4_XS, SJ-KVaRN 4/4 | MTP | 165,7 | 149,6 | 4.533 | 3090 Ti 350 W | nota v0.8.0.5 |
| v0.8.1 | ATX 4,6 bpw | DFlash2 (código + agêntico, 4 sementes) | — | 237,3 | 4.485 | "RTX 3090 350 W" | nota v0.8.1 |
| v0.8.1 | ATX 4,6 bpw | MTP (6 sementes) | — | 258,0 | 4.922 | idem | nota v0.8.1 |
| v0.8.1 | ATX 3,7 bpw (1M) | MTP + PLE 8 bits (6 sementes, ABBA) | — | **270,0** | 5.327 | idem | nota v0.8.1 |
| v0.8.1 | ? | ? | — | **323** (média) / **274** (sem RAG) | ~5.000 | 3090 | post do Reddit, via agregador |

Condições comuns da v0.8.1: ctx 131072, KV SJ-KVaRN 4/4, temperatura 1,0, template de chat, respostas de 5.120+
tokens, prompts de código, agente e RAG de ~100K. Observações:
- **Temperatura 1 com aceite p/q** (`common/spec-pipestop.h:9-11`): aceita mais do que o "sample-and-match" do King;
- O README diz que vários números de 24 GB foram medidos numa **3090 Ti a 350 W**, "mostrados 2 % mais baixos". A
  nota da v0.8.1 fala em "RTX 3090 350 W". A 3090 de referência é de 350 W, então pode ser uma 3090 de fato, mas a
  tabela de arch-defaults registra a onda 4 numa 3090 Ti. Considere ±2-7 % de incerteza de placa;
- **Contra o King:** o King T = 1 faz ~178-184 t/s a 29K (5,43 ms) **sem rascunho e greedy**. Isso já fica acima dos
  162 t/s do llamAmpere v0.8.0.5 **com MTP** a 100K. O salto do llamAmpere de 162 para 258-270 veio da v0.8.1:
  formato novo, kernels de verificação e política de rascunho.

### 2.2 Vários usuários (vazão somada)

- v0.8.1: "up to **338 tok/s combined decode** and 11.019 tok/s prefill at 4 concurrent users" (32K por slot, MTP,
  porque o DFlash2 só liga com `-np 1`). Com 2 usuários e 100K cada: 252,7 t/s somados.
- v0.8.1.1: 4 × 64K deu 109,4 t/s somados, num cenário de paginação.

**Os 330-350 da descrição do repositório batem com esse 338 agregado, ou com o 323 médio que inclui RAG, e não com a
vazão de um usuário em código novo.** Os números de um usuário que se comparam com o King são **258-274 t/s** a 100K.

### 2.3 Qualidade dos arquivos (medido LA, KLD contra BF16, 48.600 tokens)

| arquivo | KLD | top-1 |
|---|---|---|
| ATX 4,6 bpw (20,47 GB) | 0,017 | 95,8 % |
| Unsloth UD-IQ4_XS | 0,022 | 95,1 % |
| ATX 3,7 bpw (16,63 GB) | 0,030 | 94,3 % |
| Unsloth UD-IQ3_XXS | 0,032 | 94,0 % |

O arquivo dos 270 t/s (3,7 bpw) é **pior que o UD-IQ4_XS** do King: mais perto de um IQ3_XXS. O de 4,6 bpw é melhor, mas
ocupa 20,5 GB.

## 3. As técnicas

### 3.1 GEMV de decode e de verificação em IMMA, o mesmo kernel de N = 1 a 8

`ggml/src/ggml-cuda/ai4-qwen4-fast.cu` (`k_ai4_q4_u2_512_decode`, :87-276):
- bloco de 128 threads com 16 linhas de saída; **cada warp pega um pedaço de 128 de K** dentro de um bloco de 512;
- `cp.async` de 16 B num anel de 2 estágios por warp, para a smem;
- o peso de 4 bits vira int8 por `dp4a` + `byte_perm` (`levels8_k4`, :54-68). Os níveis são inteiros codificados no
  multiplicador, então não há LUT;
- **`mma_s8` (m16n8k32): pesos no operando A (16 linhas), até 8 tokens no operando B** (`has_n = g < N`, :108);
- **epílogo por bloco de 512**: `acc += i2f(p + q) * (d_w[linha] * d_x[col])` (:220-223). São 4 FMAs por thread a
  cada 512 de K, com o i2f pelo número mágico;
- redução entre os 4 warps em ordem fixa. O cabeçalho diz "100% bit-exact to ai4k::launch_mmv" (:7).

Com N = 1 o kernel desperdiça 7/8 do MMA, mas a conta por coluna e a ordem das somas não dependem de N. **O T = 1 e as
colunas da verificação saem iguais por construção.** É o mesmo princípio da fase 0b do King, só que com um formato que
deixa o epílogo barato.

Variantes do mesmo esqueleto:
- `ai4-qwen4-moeglu.cu`: gate + up + SwiGLU dos experts roteados num kernel, que já prepara o int8 do down;
- `ai4-exp-dgroup.cu`: down "direct-grouped" com ids estridados, sem split-K;
- `ai65-verify-fast.cu` / `ai5-verify-fast.cu`: linhas densas AI6.5NL/AIT5 em IMMA de T = 2 a 8, "0-ULP"
  (`arch-defaults.cpp:212-218`).

### 3.2 O formato AmpInt+ (o que torna o epílogo barato)

Dos model cards e do kernel:
- **pesos:** códigos de 2, 3 ou 4 bits com **uma escala fp16 por linha a cada 512 de K** (cabeçalho de 32 B com
  `d[16]`, :4). O IQ4_XS do King tem uma escala de 6 bits por sub-bloco de 32 mais uma fp16 por 256;
- **ativações:** int8 com uma escala por 256, **depois de uma rotação de Hadamard de 256** (`xsn = K >> 8`, "H256",
  `GGML_CUDA_Q4_HC_AIPREP`, "HC-up + H256 rotated int8 activation prep"). A rotação espalha os outliers, e é isso que
  permite escalas tão grossas sem perder qualidade. O lado dos pesos é quantizado no mesmo espaço rotacionado, com
  pesos pela Hessiana;
- **mistura por tensor:** atenção, shared experts e cabeça em AI6.5NL ou AmpInt+ de 5 bits; experts em 3/4 bits (1M) ou
  4/5 bits (HQ); embeddings e HC em Q8_0; normas e gates em BF16.

O efeito no epílogo: uma FMA por (linha, coluna) a cada 512 de K, contra uma por sub-bloco de 32 no IQ4_XS. São **16×
menos** epílogos. A Fase 1e do King mediu que ~77 % do tempo do MoE da verificação é epílogo e espera, não banda.

### 3.3 Especulação

Padrões do `qwen4exp` (`arch-defaults.cpp:185`, `:240-262`, `common/spec-defaults.cpp:38`):

- **MTP embutido, `draft-mtp-adaptive`, n-max 3** (`LLAMA_Q4S_PIPESTOP_NMAX=3`, "cap MTP draft depth at 3 to avoid
  verify cliff"):
  - **PIPESTOP** (`common/spec-pipestop.h`): para de rascunhar quando a probabilidade do próprio drafter fica abaixo de
    0,88 ou quando a sobrevivência acumulada fica abaixo de 0,70. A decisão só usa o drafter, então o aceite p/q
    continua exato;
  - **cabeça de rascunho Q4_0** (`LLAMA_DRAFT_HEAD_Q4`) restrita a **65.536 linhas** (`docs/mtp-vocabulary-shortlist.md`:
    "~0,19 ms contra 1,1-1,5 ms" da cabeça inteira no 27B, +8,45 % medido LA), mais 2K linhas "quentes" do prompt
    renovadas ao vivo (`LLAMA_DRAFT_HOT_AI`);
  - realimentação do hidden no device e um kernel fundido de cabeça + sampling do rascunho (`GGML_CUDA_MTP_DRAFT_FAST`,
    `LLAMA_MTP_DEVICE_FEEDBACK`).
- **DFlash2** (o mesmo drafter de 5 camadas da RadixArk, em GGUF Q5_K_M, 330 MiB) liga sozinho quando o arquivo está ao
  lado do modelo, há folga de VRAM e `-np 1`. Mesmo assim, **o MTP mediu mais que o DFlash2 a 100K** (258 contra 237
  t/s no mesmo arquivo).
- **Copy-first** (`common/speculative-copy.h:20-29`, padrões `arch-defaults.cpp:258-262`):
  - quando os últimos 8 tokens repetem um trecho do prompt ou da resposta, o passo verifica uma fatia copiada **no
    lugar** do rascunho do modelo;
  - a fatia começa com 3 tokens e dobra a cada aceite total, até 4 no MTP e 7 no DFlash2;
  - um aceite parcial volta ao início; menos da metade aceita dá um resfriamento.

  É o lookup do King com outra política.
- **Copy-JSON** (`common/speculative-copy-json.h:1-12`), ligado com o DFlash2:
  - quando a cópia exata falha, desfaz os escapes da string JSON aberta (`\n`, `\"`, `\\`), procura os últimos 8 bytes
    num índice de bytes do prompt e da resposta;
  - **refaz os escapes da continuação e a tokeniza** como rascunho de massa pontual (aceite exato).

  É feito para tool calls que reescrevem código do contexto (`Edit`/`Write` de agentes), onde o lookup por tokens não
  casa porque o BPE da versão escapada é outro.
- **GDN na verificação** (`ggml/src/ggml-cuda/gated_delta_net.cu:44-60`, `:162`, `q4-gdn-fast-commit.cu`):
  - um kernel por camada percorre os T tokens com o estado **em registradores**: o estado é lido uma vez e escrito uma
    vez por verificação;
  - o rollback guarda os "ingredientes" (k, v, g, beta) por token num anel, em vez de retratos do estado, e o passo
    seguinte refaz os aceitos (`n_prefix`) no mesmo kernel;
  - `LLAMA_RTB_GDNSNAP` tira um retrato só antes de uma fatia de cópia.
- **Janela única de rascunho e verificação** (`LLAMA_Q4S_WIN`, "SELFCOMMIT") e cache de pools do QSA delta no device
  (`src/llama-memory-hybrid-idx.cpp:213`, `:2437`): o host não reenvia índices a cada token.

### 3.4 O resto (contexto, não velocidade de um usuário)

- **SJ-KVaRN 4/4:** KV de 4 bits com o codec próprio deles, mais a atenção compacta esparsa (QSA top-K) e o indexer
  rápido acima de 64K.
- **Tabela n-gram (PLE) lida do NVMe** sob demanda (`LLAMA_PLE_RESIDENT=0`), sem fixar os 11,5-21,8 GB na RAM.
- **Paginação do KV para o host** e cache de experts em VRAM para placas de 8-12 GB.
- **Microbatch em escada** para o prefill (até 4096 em 24 GB).

## 4. O que o King pode aproveitar

Base do King (medido, `mtp-plan.md`):
- T = 1: 4,78 ms no curto e 5,43 ms no fundo (29K, q4_0);
- V(4): 11,15 no curto e 13,23 no fundo;
- perfil de V(4) no fundo contra T = 1 (Fase 1e): GDN **+4.400 µs**, atenção +2.690, HC ~+1.700, MoE G + D ~+2.300
  (dos quais ~1 ms é epílogo), cabeça +490.

| # | o quê | bit a bit | ganho estimado | esforço | risco |
|---|---|---|---|---|---|
| 1 | **GDN das T colunas com o estado lido uma vez** | mantém (mesma ordem de contas por token) | até −2 a −3 ms em V(4) fundo, **se** os +4,4 ms forem estado relido por coluna | 2-4 dias | médio |
| 2 | **Copy-JSON no lookup** | sem efeito no kernel | grande em edições por tool call (o `deep-edit` já faz 1,85x quando casa); zero em texto novo | 1-2 dias (só host) | baixo |
| 3 | **Escala dobrada por linha a cada 512 (AmpInt-like) no MoE e nas linhas da verificação** | quebra contra o `main`; mantém T = 1 ≡ colunas se o T = 1 usar o mesmo kernel | ~−1 ms em V(4) (teto da Fase 1e) e talvez −3 a −8 % no T = 1 | 1-3 semanas (formato + quantizador + PPL/KLD) | alto |
| 4 | **MTP com aceite p/q, PIPESTOP e cabeça Q4_0 de 65K** | o p/q não reproduz o sample do T = 1 (mesma lei, outro bit) | prosa e raciocínio: o que o MTP der com o V(T) que sobrar depois de 1 e 3 | 3-5 dias | médio |
| 5 | **Lotes de vários pedidos (subagentes)** | — | vazão somada, não t/s por usuário | grande | médio |

### 4.1 GDN das T colunas (o maior pedaço do V(4) fundo)

- **No King:** "as colunas j ≥ 1 leem o estado da coluna 0 mais as entradas das colunas anteriores, guardadas em
  `pend`" (Fase 1). Se cada coluna relê o estado de 128×128 por cabeça e refaz as j entradas anteriores, o custo cresce
  com T e com T². A Fase 1e mediu o GDN como o maior acréscimo de V(4) no fundo: +4,4 ms. **Antes de qualquer coisa,
  confirmar no `s6.cu` se esses +4,4 ms são estado relido**, ou se incluem as linhas q/k/v/z das 30 camadas GDN (o
  perfil soma por camada).
- **No llamAmpere:** a mesma warp leva o estado em registradores pelos T tokens em sequência. O estado é lido e escrito
  uma vez por verificação; o rollback fica nos ingredientes, que o King já guarda em `pend`.
- **Conta:** o estado é 30 × 32 × 128 × 128 × 4 B = 60 MiB. A 884 GB/s, cada releitura completa custa ~0,07 ms de
  banda, mas no S6 a leitura é latência por SM, não banda. Se as colunas 1..3 releem o estado inteiro (3 leituras e 3
  escritas a mais), o piso de bytes é ~0,4 ms e o resto da diferença vem de cadeia serial. **Teto do ganho:** de ~2 a 3
  ms dos 4,4, se o laço por token puder rodar dentro do SM que já tem o estado.
- **Bit a bit:** as contas por token são as mesmas na mesma ordem. Só muda de onde o estado vem (registrador em vez de
  memória), então o T = 1 não muda.
- **Portão barato (meio dia):** um contador de bytes por coluna no GDN do `s6_run_long_q4_4`, ou o perfil com o GDN
  das colunas 1..3 desligado (numérica errada de propósito, só para tempo, como na Fase 1d).

### 4.2 Copy-JSON (o que mais pesa em programação agêntica)

- **O problema:** em sessões do Claude Code, boa parte do texto gerado é `old_string`/`new_string`/`content` de tool
  calls, que é código do contexto **dentro de uma string JSON**. O lookup do King procura tokens, e o código escapado
  (`\"`, `\n`, `\\`) tokeniza diferente do código cru do prompt. Lá, o lookup casa pouco ou nada.
- **O que o llamAmpere faz:** desescapa o sufixo aberto, procura 8 bytes num índice de bytes, reescapa a continuação e
  tokeniza (§3.3). O rascunho é um token por vez com aceite exato, então não muda nada na lei nem no bit.
- **No King:** cabe no `spec.rs` como uma fonte a mais da política adaptX, com o mesmo contrafactual. Também precisa
  do caso inverso (código do prompt já escapado num JSON e copiado cru).
- **Ganho estimado:** nos trechos de edição, o mesmo patamar do `deep-edit` (1,8x, ~7 tokens por passo) onde hoje deve
  dar ~1,0x. A participação disso numa sessão real precisa ser medida: contar, num log do king-server, quantos tokens
  gerados caem dentro de strings de tool call. **É o item de melhor custo e benefício** (1-2 dias, só host, risco
  baixo).

### 4.3 Escala por linha a cada 512 (o epílogo que a Fase 1e achou)

- A conclusão da Fase 1e era "dobrar a escala no peso". O llamAmpere é a prova de campo de que isso funciona na 3090,
  com `m16n8k32` s8, uma escala por linha a cada 512, ativações int8 por 256 com Hadamard e o mesmo kernel em T = 1..8.
- **Para o King há dois caminhos:**
  1. **Requantizar** os experts e as linhas para um formato assim (rotação de Hadamard de 256 no espaço de entrada,
     escala por linha e 512, quantizador com Hessiana). Isso quebra a decisão "GGUF como fonte" e o bit a bit com o
     `main`, e pede um quantizador. A qualidade publicada (4,6 bpw: KLD 0,017 contra 0,022 do UD-IQ4_XS) mostra que dá
     para não perder nada.
  2. **Reempacotar o IQ4_XS na carga, sem mudar a matemática:** o produto `(ls − 32) · lut[q]` cabe em int16, não em
     int8. O que dá para fazer exato é deixar o int32 de cada sub-bloco de 32 multiplicar `(ls − 32)` em inteiro
     (IMAD) e acumular em int32 os 8 sub-blocos de 256, convertendo para float uma vez por 256. Isso troca 8
     conversões e 8 FMAs por 8 IMADs e uma conversão.
     - Muda a ordem de arredondamento em relação ao `main`, mas o T = 1 e as colunas continuam iguais entre si se os
       dois usarem a mesma rotina;
     - precisa de golden e PPL de novo.
- **Ganho:** o teto medido pela Fase 1e é ~1 ms em V(4) (o epílogo do MoE), mais uma parte do HC e das linhas. No T = 1
  o ganho é incerto: o King T = 1 já roda com dp4a e um lançamento persistente, e o kernel deles com N = 1 desperdiça
  7/8 do MMA. **Medir com um microbench isolado antes** (já estava proposto no estudo do QEngine, §6).

### 4.4 MTP: o que copiar quando ele voltar

O llamAmpere confirma, no mesmo modelo, que o MTP sozinho (sem DFlash2) dá 258 t/s a 100K. Mas não publica o V(T) nem o
T = 1 do Qwen4, então não dá para separar o quanto vem do verify barato e o quanto vem da aceitação. O que vale copiar:
- **profundidade ≤ 3** com parada por confiança do próprio drafter (0,88 por passo, 0,70 de sobrevivência);
- **aceite p/q** em temperatura > 0. O King hoje faz "sample-and-match", que preserva o bit do T = 1, mas aceita menos em
  temperatura 1, justamente a que o usuário e o llamAmpere usam.
  - **Isto quebra o bit a bit amostrado** (mesma lei, outra amostra). Pela regra do projeto, é liberado na verificação
    especulativa, mas precisa de uma flag;
  - **ganho estimado:** a aceitação por posição é `Σ min(p_i, q_i)` no p/q contra `Σ p_i q_i` no match, onde p é o
    alvo e q o rascunho.
    - Com o rascunho em argmax (q pontual em d), as duas dão `p_d`, e o ganho é zero;
    - com o rascunho amostrado em temperatura 1, o p/q aceita bem mais. Exemplo: p = q = (0,5, 0,5) dá 1,0 contra 0,5;
    - vale medir no King antes, com o MTP em argmax, que pode já bastar;
- **cabeça de rascunho Q4_0 restrita a 65K linhas:** já estava no plano (§3 do estudo QEngine: triagem INT4 FR-Spec).

### 4.5 Vários pedidos

Os 338 t/s somados vêm de 4 slots. O Claude Code dispara subagentes em paralelo, então um king-server com 2-4 slots em
lote (o mesmo S6 com T colunas de **sequências diferentes**, sem rollback) aproveitaria a mesma maquinaria da
verificação. É grande e não melhora o t/s de cada conversa. Fica anotado, sem prioridade.

## 5. O que não se aplica ao King

- **SJ-KVaRN, paginação de KV para o host, PLE do NVMe, cache de experts para placas pequenas:** são contexto e VRAM, e
  o King já resolveu contexto de outro jeito. O tipo de KV não muda a velocidade do King.
- **CUDA graphs e fusões no grafo do llama.cpp:** o King já é um lançamento persistente por token, à frente nisso. As
  dezenas de fusões do llamAmpere (QK norm + RoPE, GDN gates, HC, SwiGLU) são o que o S6 já faz dentro do lançamento.
- **DFlash2 automático:** o King já tem, e o próprio llamAmpere mede o MTP acima dele a 100K.
- **O arquivo de 3,7 bpw:** os 270 t/s saem de um arquivo de qualidade nível IQ3_XXS. Comparar com o King em IQ4_XS é
  injusto nos dois sentidos.
- **Os números de vários usuários e com RAG** não servem de meta para o decode de um usuário em programação.

## 6. Conclusão

Não existe fonte verificável para "350 t/s num usuário". Os números do próprio projeto são:
- num usuário a 100K, temperatura 1: 258-274 t/s, com MTP e cópia;
- 323 t/s se a média incluir RAG;
- 338 somados em 4 usuários.

Nada disso foi reproduzido por terceiros. Por trás deles há três coisas: um verify barato em IMMA com o mesmo kernel do
T = 1, que só é barato porque o formato tem uma escala por linha a cada 512; o MTP curto com aceite p/q; e muita cópia
de contexto, inclusive dentro de JSON.

Para o King, a ordem prática é:
1. **medir se o GDN da verificação relê o estado por coluna** (meio dia) e, se sim, trazê-lo para registradores;
2. **copy-JSON no lookup** (1-2 dias, só host);
3. só depois, o microbench do epílogo por 512 contra o IQ4_XS, que decide se vale um formato novo.

## 7. Referências no llamAmpere

| tema | arquivos |
|---|---|
| padrões do Qwen4 | `common/arch-defaults.cpp:177-266`; `common/spec-defaults.cpp:38`, `431-700` |
| GEMV IMMA N = 1..8 | `ggml/src/ggml-cuda/ai4-qwen4-fast.cu:1-276` |
| MoE gate/up/SwiGLU fundido | `ggml/src/ggml-cuda/ai4-qwen4-moeglu.cu`; down `ai4-exp-dgroup.cu` |
| verify denso T = 2..8 | `ggml/src/ggml-cuda/ai65-verify-fast.cu`, `ai5-verify-fast.cu` |
| GDN da verificação e rollback | `ggml/src/ggml-cuda/gated_delta_net.cu:44-60`, `:162`; `q4-gdn-fast-commit.cu`; `src/models/qwen4exp.cpp:4414-4468` |
| parada do MTP | `common/spec-pipestop.h` |
| cópia e copy-JSON | `common/speculative-copy.h:1-35`; `common/speculative-copy-json.h:1-12` |
| cabeça de rascunho restrita | `docs/mtp-vocabulary-shortlist.md` |
| números | notas de release v0.8.0.5 / v0.8.1 / v0.8.1.1 (GitHub); `README.md`; model cards `jakeatx/Qwen4-35B-A3B-ATX-*` |

Fontes externas:
- [repositório](https://github.com/JakeATX/llamAmpere);
- [release v0.8.1](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.1);
- [card 4,6 bpw](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-4.6bpw-GGUF);
- [card 3,7 bpw](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF);
- [resumo do post do Reddit (AGI Hunt)](https://agihunt.info/en/p/1a24cd847915f3fe382c5910343);
- [post de setembro (Prismix)](https://prismix.dev/news/2c8f9955511b).
