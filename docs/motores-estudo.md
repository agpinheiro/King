# Outros motores: o que serve ao Muse Glimmer 1.5 30B no King (estudo, 2026-12-21)

Estudo, não implementação. Nada foi compilado, nenhum código externo foi clonado ou executado, nenhuma GPU foi usada. O foco é o
**Muse Glimmer 1.5 30B** (denso); o Qwen4 só aparece de passagem. Rótulos: **[lido]** = li o código do King ou a página/artigo citado
(as páginas externas foram lidas por um resumidor automático, não linha a linha; só o `mm_few` e o `muse_spec.rs` do King li no
código); **[medido]** = número que já está nos docs do King; **[inferência]** = conta minha em cima de números medidos. Nenhuma
inferência abaixo foi verificada na GPU.

Limites desta pesquisa, em ordem de importância:
1. Não li o código-fonte de nenhum motor externo (sem clone). As descrições de Marlin, Cohere, MonoMoE, warp-decode, DDTree e do
   blog do Muse Spark vêm das páginas e artigos (links no fim). O ExLlamaV3 não publica nada sobre o desenho do kernel no README.
2. Não achei benchmark independente de dense 30B em 3090 para nenhum motor além do llama.cpp que o King já mediu (683 GB/s). Quem
   promete mais (EXL3, Marlin) o faz em outras GPUs ou sem número de banda.
3. Os ganhos estimados são contas de banda sobre os números do `docs/muse-glimmer.md`; cada um traz o que medir antes de escrever código.

## 0. A régua do Muse, refeita [inferência sobre números medidos]

- Token: 14,3 GiB ≈ 15,35 GB (sem `token_embd`). A 884 GB/s (100 %) = 17,4 ms; 90 % = 19,3 ms; 95 % = 18,3 ms. Hoje 21,1 ms = 727 GB/s = 82 %.
  Chegar a 90 % pede cortar **1,8 ms** por token.
- Bytes por camada (hparams do `docs/muse-glimmer.md`: 6656, FFN 19968, 32 q-heads × 128, 2 kv): q 27,3 M, k 1,7 M, v 1,7 M, gate 27,3 M,
  o 27,3 M = 85 M elementos de atenção; gate/up/down = 399 M. A **atenção é ~15–17 % dos bytes** (~2,4 GB; o gate é IQ3_S em 32 camadas), o FFN ~83 %.
- Orçamento do decode (aproximado, com os GB/s do doc: gate/up 821, cabeça 864, down 693): gate/up ~10,2 ms, down ~6,0 ms, cabeça ~1,3 ms,
  **resto (atenção + normas + rampas) ~3,5 ms ≈ 690 GB/s**. Levar o down e a atenção a 850 GB/s devolve ~1,8 ms: exatamente os 90 %.
- Rodada do especulativo ≈ 38–39 ms = propose ~5 + verify ~31,4 + ~2 de folga. A 126 t/s em código dá ~4,9 tokens/rodada (confere com a aceitação de 25 % de 15).
- Verificação de 16: 30,3 ms de GPU, 27 no `mm_few` (Q4_K 20,2, Q5_K 3,6, IQ3_S 3,1). Se o `mm_few` cobrisse todos os ~15 GB, isso seria
  **~570 GB/s médios**, bem abaixo dos ~700 que o `mm_few_bench` mede nas matrizes grandes. A diferença é dos **`mm_few` pequenos
  (o, qkv, gate: 1–1,3 ondas, 250–400 GB/s [medido])**. Com ~2,4 GB nessas matrizes: a ~350 GB/s custam ~6,9 ms; a ~700, ~3,4 ms.
  **Há ~3,5 ms (11 % do verify) na quantização de ondas dessas matrizes.**
- `propose(15)`: 4,85 ms [medido] lendo o drafter (1,88 GB no arquivo) + a cabeça do alvo (~0,9–1,1 GB) ≈ 3 GB ≈ 620 GB/s [inferência]: também está
  preso aos bytes, não à latência.
- Consequência: **toda a cadeia (decode, verify, propose) opera em 570–730 GB/s; subir a eficiência de DRAM do padrão de leitura de 700
  para 800 renderia ~11 % em tudo.** É o único item que ataca os três ao mesmo tempo.

## 1. Tabela de propostas (ordenada por ganho esperado / custo)

Ganho em t/s do caminho indicado. "Conf." = confiança de que o ganho se materializa.

| # | Ideia | De onde vem | Alvo no King | Ganho estimado | Custo | Conf. |
|---|---|---|---|---|---|---|
| 1 | **Comprimento de rascunho adaptativo e corte por confiança**: verificar T = 1 + k com k escolhido pela confiança do lattice, não sempre 16 | BeeLlama (controlador adaptativo), Qwen do King (`README`, política por confiança), DFlash/SMART (custo da verificação) | `muse_spec::generate` (hoje k fixo 15; `d.lattice().conf` já sai do propose e ninguém lê) | prosa/conversa **+8 a +17 %**, código +0 a +5 %, JSON ~0 [inferência: V(T) ≈ V(1) + ~0,55 ms/coluna] | baixo (1–2 dias: medir V(T) para T = 2, 4, 6, 8, 12, 16 e um grafo por T) | média |
| 2 | **Dicas de cache e prefetch nas leituras de peso**: `cp.async` com `L2::cache_hint` evict_first e `L2::256B`; `ld.global.nc.L1::no_allocate.L2::256B` no GEMV | Marlin (evict_first nos pesos, lido) | `cp_async16` do `few_body` e a carga do `gemv_fast`; hoje **nenhum** dos dois usa hint (`grep` em `kernels/`) | 0 a +10 % de banda em tudo (700 → até ~770 GB/s) | baixo (1–2 dias com `ncu`) | baixa |
| 3 | **Quantização de ondas nos `mm_few` pequenos**: split-K ou stream-K com soma das parciais no consumidor (já existe `mm_parts` no prefill) e/ou **um lançamento só para q/k/v + attn_gate** (tipos diferentes, ramo por faixa de blocos) | Marlin (partição em faixas por SM, lido), Stream-K / CUTLASS (lido) | `mm_few` (sem split-K hoje), `muse.rs::prefill_chunk` | verify **−2 a −3,5 ms de 31,4** (6–11 %), rodada −5 a −9 %; decode −0,3 a −0,8 ms nas GEMV pequenas | médio (3–5 dias; parciais somadas no `muse_post`, ordem fixa para ficar determinístico) | média |
| 4 | **Testar o drafter fine-tunado (Anbeeld DFlash2)**: comprimento de aceitação publicado 4,11 → 5,66 (HumanEval), 3,52 → 4,42 (MT-Bench) | Hugging Face `Anbeeld/Muse-Glimmer-30B-DFlash2-GGUF` (lido) | `muse_df.rs`, só trocar o arquivo se a arquitetura bater | +15 a +30 % no especulativo **se** servir ao 1.5 | muito baixo (baixar e rodar `muse_spec`), mas a compatibilidade com o **1.5** é desconhecida (o card diz "Muse-Glimmer-30B") e a licença não foi checada | baixa |
| 5 | **Rodada inteira num CUDA graph** (aceitação, `commit`, `inject` e o `propose` seguinte lendo a contagem do dispositivo) | blog do Muse Spark Open (rascunho e verificação no mesmo graph, lido) | `muse_spec.rs`, `Muse::commit`, `MuseDraft::inject` | −1 a −2 ms de ~38 (3–5 %) [inferência: as ~2 ms de folga do doc] | médio (kernels já leem `p0` do dispositivo; falta o n aceito) | média |
| 6 | **Cabeça curta no drafter** (lista de tokens mais frequentes, estilo FR-Spec); a verificação segue com a cabeça cheia, então é sem perda | QEngine/seppia (já estudados) | `muse_df.rs` (hoje a cabeça cheia, 1,24 ms a 16 colunas) | −0,8 a −1 ms do propose (~2–3 % da rodada); com menos aceitação se a lista for curta demais | baixo–médio (o Qwen já tem a cabeça com triagem) | média |
| 7 | **KV q4_0 rotacionado (Hadamard) nas 13 camadas globais** | o próprio King (`kvq4.cuh`, branch `ke-kvq4`, PPL +0,2–0,6 %) | `muse_attn`, `muse_fa`, `muse_kv_put` só nas camadas globais (NoPE: sem RoPE, a rotação é mais simples que no Qwen) | ctx 32k: −0,45 ms/token (2 %); 128k: −1,8 ms (8 %); VRAM do KV global 3,4 GB → ~1 GB a 128k | médio | média |
| 8 | **Verificação em árvore** com os candidatos do seletor (top-16 por posição, já calculados) | DDTree, MFD, TreeFlash; o Muse Spark Open verifica 16 com árvore (lido) | `muse_fa` (máscara de árvore), posições RoPE por nó, `commit` por caminho | +8 a +15 % em código/conversa [inferência, sem número para Muse em 3090] | alto | baixa |
| 9 | **Epílogos fundidos por "último bloco a chegar"** (norma, quantização do próximo x e soma das fatias do down feitas pelo último bloco da linha, como o lock do Marlin) | Marlin (reduções serializadas por lock, lido), CUTLASS stream-K | `muse_post`, `xq8`, `gemv_xq` | −0,6 a −1 ms do decode (3–5 %) [inferência: ~200 lançamentos pequenos × 3–5 µs] | médio–alto | baixa |
| 10 | **Prefill em graph por chunk e chunk de 2048 por padrão** | llama.cpp grava o chunk num graph (`docs/muse-glimmer.md`) | `Muse::prefill` | +2 a +5 % (as ~10 ms de lacunas por chunk de 512; 1287 → 1332 já medido com 2048) | baixo | média |
| 11 | Megakernel denso estático (um nível por matriz, pesos do nível seguinte já em voo) | Hazy, MPK, Cohere, Muse Spark Open | novo | decode 82 → talvez 88–90 % | muito alto | baixa (descartado por ora, §4) |

Ordem sugerida de ataque: **1 → 2 → 3 → 4** (juntos custam menos de duas semanas e cobrem os três pontos da tabela de §0), depois 5 e 6;
7 só se o contexto longo importar; 8 e 9 dependem do que 1–3 deixarem no perfil.

## 2. Por pergunta

### 2.1 GEMM de 2–16 colunas com peso quantizado perto da banda

**O que o `mm_few` do King faz hoje [lido, `kernels/mmq.cu:851-1246`].** Porta do `mul_mat_q_few` do llama.cpp: int8 `mma`, tile de 16
linhas (32 no "tall" `NMT=2`), **4 warps dividindo o K em unidades de 256**, um anel de `cp.async` por warp com 2 estágios (3 no Q6_K), uma
unidade de 144 B × 16 linhas (2,3 KB no Q4_K; 4,6 KB no c2t2) por estágio, sem split-K, uma matriz por lançamento (ou lote em z), grade
`rows/(16·NMT)` blocos de 128 threads, 2 blocos por SM. Nenhum `cache_hint`. Soma das 4 warps pela smem no fim.

**O que o Marlin faz [lido: arXiv 2408.11743; não li o `.cu`]:**
- pesos reembaralhados offline em tiles 16×64, cada thread carrega 16 B, **8 threads cobrem uma linha de cache de 128 B inteira**;
- `cp.async` com **profundidade 4** (prefetch de P−1 estágios) e **`evict_first`** nos pesos, para não expulsar as ativações do L2;
- **partição em faixas**: cada SM recebe `⌈tiles/SMs⌉` tiles consecutivos, sem ondas; split-K reduzido em série no L2 com um buffer de locks;
- escalas de grupo empacotadas num vetor de 16 B por thread; desquantização por manipulação de bits, 2 valores por registrador, sobreposta ao `mma` seguinte;
- 4 warps (um por escalonador), idealmente 8; sub-tile de 64 colunas por warp, warps repartem o K.
- Resultado publicado: ~3,87× sobre FP16 até lotes de 16–32 numa A10, ou seja, perto do teto de banda **dela** (600 GB/s). Não há %
  de banda para a 3090. É FP16×INT4 com escala por grupo: o formato é outro (Q4_K tem 8 sub-blocos com escala e mínimo), então o kernel não se
  porta, só o desenho.

**Diferenças reais contra o `mm_few` [inferência a partir das duas leituras]:**
1. **Ondas.** O Marlin usa faixas por SM; o `mm_few` usa um bloco por tile de linhas. Um `o` de 6656 linhas dá 208 blocos de 32 linhas contra
   164 vagas (82 SMs × 2) = 1,27 onda, a segunda com 27 % de ocupação: ~63 % de eficiência de ondas, e é o que o doc mede (250–400 GB/s).
   Isso é **proposta 3**. O `mmq` de prefill do King já tem split-K com soma no consumidor; o `few` foi escrito sem.
2. **Dicas de cache.** Marlin usa `evict_first`; o King não usa nada. Barato de testar (proposta 2). Também vale `L2::256B` (PTX 7.4+, `sm_80`),
   que pede ao L2 setores de 256 B e pode melhorar a localidade de página da DRAM. **Hipótese sem teste**; só o `ncu` diz se
   `dram__throughput` e o padrão de setores mudam.
3. **Coalescência por instrução.** No `load_stage` as threads consecutivas pegam `(linha i, pedaço ic)` com `ic` variando mais rápido
   (`i = c / NCHS`, `ic = rem % NS`). No layout L16 o endereço do pedaço é `t + ic*512 + lane*16`, então **uma instrução `cp.async` de um warp
   toca ~9 planos de 512 B com ~64 B úteis em cada**, em vez de 4 linhas de 128 B inteiras. Os mesmos setores chegam, mas em ~2,25× mais
   pedidos de linha por instrução. Reordenar `c` para ficar "plano-maior" (threads consecutivas = 16 B consecutivos do mesmo plano) é uma
   mudança de índice de uma linha, sem tocar no layout. **Hipótese, confiança baixa**: o doc diz que o microbench de leitura contígua
   chega a 831–868 GB/s e o padrão do few a ~700; o que separa os dois não foi isolado (a varredura de estágios/tiles não ganhou, e
   o `few` persistente de 16 warps piorou: 458–467).
4. **Profundidade.** O `few` usa 2 estágios (1 em voo durante a conta) por warp; o Marlin usa 4. Em Little: 8 warps/SM × ~4,6 KB ≈ 37 KB em
   voo por SM, o que sobra para 700 GB/s; as latências implícitas (~4 µs por iteração de warp) indicam **fila na DRAM**, não falta de pedidos [inferência]. Por isso a
   varredura u1s3/u2s2 não ganhou, e por isso a causa mais provável é a **eficiência de DRAM do padrão** (itens 2–3), não a profundidade.

**O que o llama.cpp e outros fazem de novo em 2026 [lido, resumos de commits]:** ajuste de pontos de troca MMVQ ↔ MMQ por hardware e por tipo
(commit `2b562109`, +23–41 % em B=8 na 5090 para Q4_K denso); o MMVQ multi-coluna lê o peso uma vez por despacho (portado para SYCL no #21845, que
observa que o verify do especulativo só emite mat-vec multi-coluna). **O King já usa as duas ideias** (o `mm_few` é o sucessor do MMVQ
multi-coluna, e `few`/`mmq` têm o corte por colunas). Nada novo ali.

**ExLlamaV3 / EXL3 (QTIP):** o README não fala de desenho de kernel nem de banda. Um blog de terceiros diz 39,1 t/s para um 27B a 4,25 bpw numa
3090 (~60 % do teto por conta própria) — sem método, não confiável. EXL3 é um **formato trellis novo**: exigiria requantizar o Muse, o que o
King evita (GGUF é a fonte) e quebra a comparação com o llama.cpp. Descartado como kernel; a ideia de "pesos preparados para o kernel" o King
já faz com o repack L16.

**Machete (vLLM):** é para Hopper (WGMMA/TMA). Descartado.

### 2.2 Decode do Muse: o que falta para 90–95 %

Fato: ninguém publicou 90–95 % fim a fim em batch 1: Hazy 78 % (1B, H100), MPK ~80 % (A100), MegaQwen 71 % (0,6B, **3090**), Cohere 62 % (MoE 30B, H100,
batch 1, [lido](https://cohere.com/blog/megakernels)). O King já está em 82 % num denso de 30B, que é um ponto alto. 90 % é possível na conta (§0), mas não está
demonstrado por ninguém; 95 % eu não vejo caminho.

Itens, do mais barato ao mais caro:
1. **Eficiência de DRAM do padrão de leitura** (propostas 2 e 3): é onde estão os 1,8 ms de §0 (down a ~693, atenção a ~690). Antes de escrever
   kernel, o `ncu` no `gemv_fast` do down e do `qkv`: `dram__throughput`, `lts__t_sectors_srcunit_tex_op_read`, `smsp__warp_issue_stalled_long_scoreboard`
   e **onda por onda** (quantos blocos na última onda). O down de 6656 colunas por fatia (26 unidades por linha, `_seg`, o tile de 32 unidades cruza linhas) é o
   candidato a pior caso de eficiência de linha de cache; o L16 mudou o layout depois do número de 693, então **a medida do down pós-L16 no decode é a primeira
   a refazer**.
2. **Fundir q/k/v + attn_gate num lançamento** (hoje `qkv` e `gate` são dois GEMV, `muse.rs:545-546`): ~2 lançamentos a menos por camada, 104 por token,
   e uma grade maior (8704 linhas) que amortiza a rampa. Ganho [inferência]: 0,3–0,6 ms (1,5–3 %).
3. **Atenção de decode a 12 µs por camada** (`muse_attn`, [medido]) = 0,62 ms/token (3 %); o byte útil (2 MB de janela por camada) é ~2,5 µs a 800 GB/s.
   Há ~0,3 ms (1,5 %) nisso, mas é latência de kernel curto; o doc já tentou duas versões mais rápidas (6,5 e 6,8 µs) que mudam a ordem da soma e quebram o
   `greedy_matches_golden`. Só vale com uma versão bit a bit igual.
4. **Epílogos fundidos** (proposta 9). Sobre o Ampere: **`griddepcontrol`/lançamento programático (PDL) é de `sm_90+`** [da memória, não reverificado]; não ajuda
   a 3090. O equivalente em `sm_86` é o "último bloco a chegar faz o resto" (contador atômico + `__threadfence`), que é o que o Marlin faz para o split-K.
5. **Megakernel denso.** Para o Muse a conta é bem mais favorável que a do Qwen (§4 do `banda-possibilidades.md`): são ~260 níveis de ~59 MB (contra 403 de
   6,9 MB), os endereços dos pesos **não dependem de dado** (sem MoE), então o lookahead dos pesos do nível seguinte é estático. Com ~3–5 µs de sincronia por nível,
   é ~1,0–1,3 ms (5–6 %) de custo fixo. O que o King mediu no Qwen (S3/S6: ≥ 4–6 warps por SM lendo já enfileiram a DRAM e deixam a barreira de grade em 3–7 µs; o
   melhor motor correto ficou em ~65–70 %) é o motivo para eu **não** apostar nisso antes de 1–3. O blog do Muse Spark Open relata um megakernel por camada
   (12 warps especializados, anel de smem de 5×32 KB, 144 SMs) com 2,1× sobre o SGLang **em GB300 com 1450 kernels por passo no baseline**: o baseline do King já
   é um graph de ~520 lançamentos com ~0,1 ms de lacunas [medido], então o ganho relativo seria bem menor.

### 2.3 Especulativo no Muse

**Estado [lido em `muse_spec.rs`]:** o laço é `propose(k=15)` → `verify(16 linhas)` → prefixo aceito + bônus; **k fixo em 15**, sem fonte de lookup, sem corte por confiança, sem árvore. O
`MuseDraft` já devolve o **lattice** (candidatos top-16 por posição, scores e `conf`) e o comentário diz "para a política de k", mas nenhum chamador usa.

Números de aceitação do King (15 de rascunho): conversa 11 %, JSON 34 %, prosa 7 %, código 25 % ⇒ 1,7 / 5,1 / 1,1 / 3,8 aceitos por rodada. **Em prosa e conversa o verify
processa ~14 colunas que quase nunca são aceitas.**

1. **k adaptativo e corte por confiança (proposta 1).** Modelo de custo [inferência]: V(T) ≈ V(1) + 0,55 ms·(T−1) (V(1) ≈ 22 ms pelo `few` a 700 GB/s; V(16) = 31,4 ms). Cada coluna
   cortada vale ~0,55 ms de ~38 ms de rodada (1,4 %); cortar 10 colunas em prosa/conversa sem perder tokens aceitos: 38,4 → 32,9 ms, **+17 %** (os tokens/rodada ficam
   iguais porque a cauda quase nunca é aceita). Em código com cópia longa o corte perde tokens, então a política tem de aprender (o Qwen do King escolhe
   por confiança; o BeeLlama tem um controlador por lucro medido e reportou que não aquece em 22 tokens, então não dispensar um piso). Medições
   necessárias antes: V(T) real para T = 2, 4, 6, 8, 12, 16 (o `muse_bench` já faz) e o histograma de `conf` contra aceito/rejeitado em
   alguns milhares de rodadas. **Atenção: um grafo de verify por T** (hoje um por T já existe, `vgraph`); usar poucos valores (4, 8, 12, 16) para não
   explodir a memória de captura.
2. **Drafter melhor (proposta 4).** O DFlash2 do Anbeeld declara ganho de comprimento de aceitação de +25–38 % em código e +26 % em MT-Bench contra o drafter oficial
   (mesma arquitetura com seletor, bloco 16, 15 rascunhos). O King roda hoje `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`. **Não sei se o fine-tune serve ao 1.5**
   (o alvo mudou de pesos; o drafter lê features das camadas 2, 14, 26, 38, 50) nem qual é a licença. Se servir, é o ganho mais barato de todos.
   **Testado (2026-12-21): descartado.** Licença Apache-2.0, mesmo formato (o Q4_K_M quantiza conv/seletor, que o loader quer em BF16; o bf16
   carrega), mas foi treinado contra o Muse-Glimmer-30B **1.0**: aceitou 0 de 7560 rascunhos em code/conv/prose no 1.5 (pesos do seletor e das
   projeções de conv com cosseno ~0 contra o drafter oficial do 1.5). Só serviria retreinado contra o 1.5.
3. **Árvore (proposta 8).** DDTree (arXiv 2604.12989) escolhe uma árvore pelo produto das probabilidades por posição de **uma só passada do drafter** e a verifica com atenção em
   árvore; reporta DFlash de ~5× para >7× em H100 com orçamentos de 256–512 nós. TreeFlash +4–9 % sobre o DDTree com orçamento 16–64; D3Tree poda; MFD
   (2611.13017) mostra que o produto cria "quimeras" (27–33 % de uma árvore de 64 nós) e propõe K futuros coerentes. O Muse Spark Open verifica 16 tokens em **árvore** e
   relata comprimento de aceitação 6,6. Para o King, o orçamento é ≤ 16 nós por causa do custo por coluna (0,55 ms) e a vantagem da árvore **cai com orçamento pequeno**
   (o SMART, 2604.09731, mostra que o tamanho certo depende de o hardware estar limitado por banda; na 3090 em batch 1 a coluna extra é barata até ~16, que é o nosso caso). Vantagem para o
   Muse: **denso, sem estado recorrente** (o Qwen híbrido com GDN é que torna árvores difíceis), então o que muda é só a máscara no `muse_fa`, as posições por nó e o `commit` que copia o caminho
   aceito (o K/V do verify já fica em scratch até o `commit`, o que ajuda no anel SWA). Ganho: sem número publicado para esta combinação; estimo +8–15 % em código/conversa,
   com confiança baixa. Só depois de 1.
4. **Custo fixo da rodada.** Propose 4,85 ms ≈ 3 GB de bytes (§0); a cabeça cheia do alvo (1,24 ms a 16 colunas) é o pedaço que se corta sem perda com uma lista curta
   (proposta 6). A folga de ~2 ms entre propose, verify, commit e inject vem de idas e voltas ao host (proposta 5): o blog do Muse Spark Open junta rascunho e verificação no mesmo graph e
   reduz o rascunho de 175 para 8 lançamentos (1,16 → 0,44 ms) com um megakernel de rascunho. O do King já está num graph por k, e o rascunho não é de latência (620 GB/s), então só o primeiro
   item (um graph por rodada) se aplica.
5. **Lookup/n-gram para o Muse:** o Qwen do King tem e ganha muito em edição de arquivo (475 t/s a 29k). Para o Muse não há. Em tarefas de cópia (edit, refatoração) é a fonte que mais
   rende por custo ~0 de GPU. Custo médio (o código existe no Qwen, `docs/lookup-aceitacao.md`); depende do uso real do Muse no agente do usuário. Não pontuei na tabela por falta de medida no Muse.

### 2.4 Prefill do Muse (~1,5k t/s, empata com o llama.cpp)

Conta [inferência]: 2 × ~26 G parâmetros ≈ 53 GFLOP/token ⇒ 1,5k t/s ≈ 80 TOPS int8 ≈ 28 % do pico denso de ~284 TOPS da 3090. O llama.cpp (MMQ int8, o mesmo kernel
que o King porta) faz o mesmo, então os dois estão limitados pelo mesmo desenho: epílogo por sub-bloco de 32 do K-quant, quantização do y, e o Q4_K com escala + mínimo.

O que existe fora: (a) **requantizar para W4A8 com uma escala por canal** (QServe/QoQ, [lido](https://arxiv.org/abs/2405.04532): evita o epílogo por grupo e coloca tudo em
tensor core int8; no King, o llamAmpere "AmpInt+" faz o mesmo e o seppia usa int8 denso; ambos já estudados); (b) FP8 (inexistente em sm_86); (c) esparsidade 2:4 (exige
retreino). **Todas exigem mudar os bits do GGUF**, que o King evita (PLAN.md: requantização fora, a comparação com o llama.cpp vale por isso). Para um denso de 30B com SWA não encontrei nada
público que bata o MMQ do llama.cpp na 3090 sem requantizar. O que sobra é pequeno e do próprio King: proposta 10 (graph por chunk, chunk 2048: +2–5 %), o gate/up do `mmq` com 3,51 ms contra 3,31 do
llama.cpp (6 % no maior operador; o doc atribui ao layout de 16 B em planos, e o L16 já mudou isso, vale re-medir) e o `muse_post` por chunk (124 µs contra 44 µs do `rms_norm` dele).
**Não prometo nada acima de ~+8 % no prefill sem requantizar.**

### 2.5 Atenção com janela de 2048 em 3 de 4 camadas

Fatos [lido nos docs]: 39 camadas SWA (anel de 2048 células, ~2 MB por camada, 78 MiB no total) e 13 globais NoPE; GQA 32/2; K/V f16; decode com flash-decoding por posição (`nsp`),
o `muse_fa` com as chaves divididas em blocos para o verify. Custo por token é pequeno: a ctx 12k as 13 globais leem 156 MB (1 % dos bytes; o doc mede 44,4 → 43,0 t/s, ~3 %), a 32k ~430 MB (2,8 %), a 128k ~1,7 GB (11 %).
O que os outros fazem: o SGLang/FlashInfer usam kernels de decode por posição (o King já tem) e KV fp8/NVFP4 (sem hardware na 3090). **O que serve é a compressão de KV que o King já tem
no Qwen** (proposta 7). A janela de 2048 no prefill em chunks de 2048 já alinha com o anel (o basalt faz igual, `docs/muse-glimmer.md`). Nada de novo a trazer além disso.

## 3. Por motor

| Motor | O que fazem de relevante | Serve ao Muse? |
|---|---|---|
| **llama.cpp / ik_llama.cpp / BeeLlama.cpp** | MMVQ multi-coluna, MMQ com stream-k e pontos de troca por tipo; BeeLlama: DFlash com **controlador adaptativo de lote por lucro**, ik_llama: MTP embutido. BeeLlama v0.2.0 reportou 75 t/s médios num 27B Q5_K_S em 3090 (1,56× sobre o llama.cpp) com 128 t/s em código [artigo de terceiros, só um 27B] | Controlador adaptativo (proposta 1). O King já está à frente em decode e empata no verify/prefill; ik_llama não tem nada de CUDA para denso que eu tenha achado em 2026 (as buscas só trouxeram o GDN fundido e o MoE fundido, ambos para o Qwen). |
| **Marlin / Machete** | partição em faixas, `cp.async` profundo, `evict_first`, escalas por vetor de 16 B | Marlin: desenho sim (propostas 2, 3, 9); código não (formato FP16×INT4). Machete: Hopper, descartado. |
| **ExLlamaV3 (EXL3/QTIP)** | quantização trellis, 2–8 bits, TP/EP | Não: exige requantizar. Sem informação de kernel pública. |
| **vLLM / SGLang / FlashInfer / TensorRT-LLM** | DFlash com árvore (SGLang, Muse Spark Open), `--speculative-num-draft-tokens 16`, graphs quebráveis; no Muse Glimmer: NVFP4/GGUF Q4_K_M na 5090: 140,7 t/s (1,9×) em Q4_K_M contra 72,6 normal, 236 em NVFP4 [blog LMSYS] | Árvore (proposta 8) e graph único por rodada (5). Os kernels de pesos são FP4/FP8 de Blackwell. O Q4_K_M do SGLang rende só 1,9× na 5090, o King (3,8× em JSON, 2,6× em código na 3090) já está bem acima. |
| **Megakernels (Hazy, MPK, Cohere, Muse Spark Open)** | uma grade persistente, tarefas estáticas, contadores em memória global, `cp.async` do próximo nível | Veja §2.2 item 5: relevante em desenho, caro na prática, ganho incerto. |
| **MoE decode: warp-decode (Cursor), Morph-Decode, MonoMoE, Alpha-MoE** | um warp por saída, sem agrupar por expert; MonoMoE: faixas de pesos por CTA | **Nada**: o Muse é denso. (Úteis só ao Qwen; o warp-decode é o que o `v0a-moe` do King já faz por outras vias.) |
| **KTransformers / PowerInfer** | experts e neurônios esparsos na CPU | Não: denso cabe inteiro na VRAM. |
| **EAGLE-3 / Medusa / DDTree / TreeFlash / MFD** | árvores de rascunho; DDTree sobre drafter de bloco | Proposta 8; EAGLE-3 é cabeça autorregressiva, não se aplica ao drafter de bloco que o Muse já tem. |
| **QServe (W4A8KV4), llamAmpere (AmpInt+), seppia, QEngine, basalt** | formatos próprios com escala por canal/512 | Já estudados (`docs/llamampere-estudo.md`, `seppia-estudo.md`, `qengine-estudo.md`); só servem com requantização. |

## 4. O que já foi tentado no Muse e não ganhou (para não repetir)

- Estágio do few: c2t2 u1s3/u2s2, c2t1 u2s3/u4s2/u1s3/u1s4: nada além do ruído de ±5 % (`docs/muse-glimmer.md`, F6).
- Few persistente com bandas de 32 linhas em ordem de DRAM, anel de 3 estágios e 16 warps: 458–467 contra 591 GB/s; também pior o few com 2 unidades por estágio no tile de 32 linhas (410) e o tile de 16 linhas a 16 colunas (543).
- Propose num graph: ~+1 %. `muse_post` e `muse_attn` mais rápidos que mudam a ordem da soma: derrubam o `greedy_matches_golden`.
- Megakernel: o perfil do Muse dizia que rende pouco (~0,1 ms de lacunas no decode em graph); no Qwen o melhor motor correto ficou em ~65–70 % (`banda-possibilidades.md` §§8–14).

## 5. Descartado, com o motivo

- **Kernels de MoE** (warp-decode, MonoMoE, Morph-Decode, Alpha-MoE, KTransformers, PowerInfer, FlashInfer MoE): o Muse é denso.
- **Hopper/Blackwell**: Machete (WGMMA/TMA), PDL (`sm_90+`), NVFP4/MXFP8, megakernels em GB300/H100 com TP: não existem na 3090 ou dependem de interconexão.
- **Requantizar** (EXL3, AmpInt+, QoQ/W4A8, GPTQ/AWQ/Marlin): quebra a regra de o GGUF ser a fonte e a comparação com o llama.cpp. Se um dia o usuário aceitar um formato próprio, o ganho
  de prefill e de verificação seria o maior de todos (o llamAmpere e o seppia mostram a direção), mas é outro projeto.
- **FP8, 2:4**: sem hardware em `sm_86` / sem retreino.
- **Lotes grandes** (batch > 1, vLLM/SGLang continuous batching, o "338 t/s de 4 usuários" do llamAmpere): fora do escopo do King (batch 1).
- **Trocar para o ExLlamaV3 ou BeeLlama como motor**: não é o objetivo; o que se aproveita é o desenho.

## 6. Medições que decidem tudo, antes de qualquer código (todas cabem num dia, sob o `gpu.lock`)

1. `ncu` no `few_q4_k_c2t2` (gate/up, a 16 colunas) e no `gemv_fast` do down e do `qkv`: `dram__throughput.avg.pct_of_peak_sustained_elapsed`,
   setores lidos por pedido (`l1tex__t_sectors_pipe_lsu_mem_global_op_ld`/`lts__t_requests`), stalls e **blocos por onda**. Responde se o limite é padrão de DRAM (propostas 2) ou onda (3).
2. V(T) para T = 2, 4, 6, 8, 12, 16 com o `muse_bench`/`muse_spec`: confirma a inclinação de ~0,55 ms por coluna (proposta 1).
3. Histograma de `lattice().conf` contra "aceito" em ~2000 rodadas por tipo de prompt: define o limiar.
4. Tamanho (bytes) real de cada GEMV por camada no decode e no verify, dividido pelo tempo do nsys: transforma §0 de inferência em medida.
5. Carregar o drafter do Anbeeld no `MuseDraft::load` e conferir as dimensões e a licença.

## 7. Fontes

- Marlin: https://arxiv.org/html/2408.11743v1 (código: https://github.com/IST-DASLab/marlin)
- Stream-K: https://arxiv.org/abs/2301.03598; split-K e ondas no CUTLASS: https://docs.nvidia.com/cutlass/4.5.0/media/docs/cpp/efficient_gemm.html
- QServe: https://arxiv.org/abs/2405.04532
- Cohere megakernel (H100, 62 %): https://cohere.com/blog/megakernels (código: https://github.com/cohere-ai/cohere-megakernel)
- Muse Spark Open no SGLang (megakernel, árvore de 16, rascunho e verify num graph): https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/
- Muse Glimmer no SGLang (números por GPU, DFlash): https://lmsys.org/blog/2026-08-10-meta-muse-glimmer/
- Drafter DFlash2 do Anbeeld: https://huggingface.co/Anbeeld/Muse-Glimmer-30B-DFlash2-GGUF
- DFlash: https://arxiv.org/abs/2602.06036; DDTree: https://arxiv.org/abs/2604.12989; MFD: https://arxiv.org/abs/2611.13017; DForkTree: https://arxiv.org/abs/2611.12356; D3Tree: https://arxiv.org/abs/2611.11371; SMART: https://arxiv.org/abs/2604.09731
- BeeLlama (artigo de terceiros): https://insiderllm.com/guides/best-24gb-backend-shootout-ik-llama-beellama-llamacpp/
- warp-decode (Cursor): https://cursor.com/blog/warp-decode; Morph-Decode: https://www.morphllm.com/blog/morph-decode (código: https://github.com/morphllm/fp4-warp-decode); MonoMoE: https://arxiv.org/abs/2609.04244
- ExLlamaV3: https://github.com/turboderp-org/exllamav3
- Código e docs do King lidos: `crates/king-cuda/kernels/mmq.cu` (few), `crates/king-model/src/{mmq,muse,muse_spec,muse_df}.rs`, `docs/muse-glimmer.md`,
  `docs/banda-possibilidades.md`, `PLAN.md`, `docs/seppia-estudo.md`, `docs/llamampere-estudo.md`, `docs/qengine-estudo.md`, `docs/fase-v/v2-integracao.md`, `README.md`.
