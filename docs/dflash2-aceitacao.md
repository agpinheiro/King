# DFlash2 sobre o King: quanto o drafter acerta

Pergunta: o drafter de bloco RadixArk/Qwen4-35B-A3B-Dflash2, que foi treinado sobre o Qwen4-35B-A3B em NVFP4, acerta o
suficiente quando rascunha para o nosso GGUF IQ4_XS para valer a fase 1 do decoding especulativo no King? Medido
offline, com teacher-forcing: o King gera (ou refaz) cada fluxo token a token, os estados do alvo nos pontos de gancho
saem por um dump, e um drafter de referencia em Python roda em cada posicao. Nada de verificacao com varias colunas.

## Resumo (2026-12-07, branch `ke-dflash`)

- **O gancho certo e o HC_MIX de atencao da camada i + 1, nao a media das correntes.** Com o HC_MIX o slot 1 acerta
  96,5 % em a_arquivo; com a media que a porta do llama.cpp usa (src/models/qwen4exp.cpp:344-356), 78 %, e o AL cai
  ~40 %. No King o HC_MIX das camadas 20, 24, 28, 32 e 36 ja e calculado; o gancho e uma copia (secoes 1 e 3).
- **AL greedy (processo simulado, k = 7):** 5,0-5,8 em respostas que copiam o contexto (arquivo inteiro, renomeacao);
  4,15 / 3,23 em codigo novo sem e com raciocinio; 3,0-3,5 em explicacao; **2,6-3,0 no nucleo agentico** (Edit estilo
  Claude Code, agente com ferramentas); 1,8-2,5 em prosa e conversa. Com T 0,6 fica ate 0,65 abaixo, com T 1 ate 1,0
  (secoes 4 e 5). O card da 4,93 no HumanEval; aqui codigo novo com raciocinio fica ~1,7 abaixo (causa
  nao isolada; a mais provavel e o alvo IQ4_XS no lugar do NVFP4 do treino).
- **AL minimo** para 1,3x / 1,5x sobre os 211 t/s de hoje, com k = 3: 2,84 / 3,28 no piso, 3,17 / 3,66 com +0,4 ms por
  coluna; com k = 7: 3,60 / 4,16 e 4,37 / 5,04 (secao 6). O nucleo agentico, 2,2-2,5 com k = 3, nao chega a nenhum.
- **t/s projetado do DFlash2 sozinho** (drafter bf16 1,30 ms, melhor k): arquivo inteiro e renomeacao 1,5-2,1x;
  codigo novo 1,1-1,5x; agentico 1,0-1,16x no piso e 0,9-1,04x com +0,4; prosa 0,8-1,0x. Na mistura das 6 tarefas de
  codigo, k = 3: 1,34x / 1,27x no piso (sem / com raciocinio), 1,20x / 1,14x com +0,4.
- **Combinado com lookup** (lookup quando o contexto casa 8+ tokens, DFlash2 k = 3 senao): 1,62x / 1,43x no piso e
  1,42x / 1,26x com +0,4 na mistura de codigo. No Edit estilo Claude Code (b_edit greedy sem raciocinio, lookup a
  partir de 4 tokens), 1,57x no piso e 1,34x com +0,4, contra 1,06x do DFlash2 e 1,18x do lookup sozinhos (secao 7).
- **VRAM:** ~775 MiB em bf16, ~400 MiB em int8; o KV do drafter e 10 MiB fixos (janela 2048). O teto de contexto da 3090
  cai de ~216k para ~90k (bf16) ou ~150k (int8) (secao 8).
- **Implementado no King** (secao 11, branch `ke-dflash2`).
  - **Validacao.** Em bf16 da os mesmos ids da referencia em 99,9-100 % das ancoras, com AL identico em todas as
    tarefas. Em int8 o AL fica a 0,015 do bf16.
  - **Tempo, k = 3 int8, janela cheia.** 0,91 ms por passo sem a cabeca (`observe` de 4 posicoes + `propose`), mais a
    cabeca do alvo. A temporaria, com o `output.weight` inteiro, leva 0,76 ms.
  - **VRAM.** 527 MiB com o seletor e 283 MiB sem ele, mais os 40 MiB do anel do gancho.

**Decisao.**
- **O DFlash2 sozinho nao justifica a fase 1 para o uso principal (no-go).** No trabalho agentico estilo Claude Code o
  AL fica abaixo do limiar de 1,3x mesmo no piso, e com +0,4 ms por coluna nao acelera nada.
- **A fase 1 (verify com T colunas) continua valendo, puxada pelo lookup** (docs/lookup-aceitacao.md: ~1,4x no piso em
  codigo). O DFlash2 entra depois, como segundo rascunhador atras do lookup, e soma ~0,2x no piso (~0,1x com +0,4) na
  mistura de codigo. Isso vale o trabalho so se, nesta ordem:
  - o verify medido ficar perto do piso com T = 4;
  - a licenca dos pesos for resolvida;
  - a cabeca com triagem der o top-16 barato (ou o seletor for descartado: perde-se 0,1-0,2 de AL e economiza 242 MiB).
- **Na fase 2, se houver:** k = 3, drafter int8 com o gancho do HC_MIX, desligado em prosa/conversa, e escolha
  lookup x DFlash2 por passo (o oraculo fica 20-30 % acima da melhor regra fixa).

## 1. Arquitetura (o que o drafter le e faz)

Fontes, so leitura: SGLang no commit do card (`specforge_artifact.sglang_commit` = c19e9c7d, arquivos
`python/sglang/srt/models/dflash.py` e `python/sglang/srt/speculative/dflash_worker_v2.py`), SpecForge 9d585d67 (o
treino) e o llama.cpp local em E:/DEV/turboquant/llama.cpp (build 8b8de44c2), que tem a porta para Qwen4 com o gancho.
O fork `radixark/sglang-day0-qwen4` do card nao e publico (404), e o SGLang upstream nao tem o gancho do Qwen4: o
`qwen4_exp.py` de c19e9c7 nao preenche `captured_last_layer_outputs`. O gancho do llama.cpp foi o ponto de partida, e a medida
(secao 3) mostrou que a leitura certa e outra.

Pesos (header do safetensors, 790 MB bf16; config.json): 5 camadas, hidden 2048, 16 cabecas de query e 2 de KV com
head_dim 128, MLP SiLU de 6144, `fc` [2048, 10240], `hidden_norm`, `norm`, e por camada `attention_conv` e `mlp_conv`
(`base_kernel` [2, 2, 2048], `kernel_projection` [512, 2048]). O seletor: `hidden_projection` [256, 2048] e dois
codebooks [248320, 256] (`predecessor`, `successor`). Sem `embed_tokens` nem `lm_head`: usa os do alvo
(`has_embed_tokens: false`; dflash.py:1408-1418 exige `input_embeds` do alvo; dflash.py:1905-1907, "the draft has no head
of its own"). `block_size` 8, `mask_token_id` 248077, `target_layer_ids` [19, 23, 27, 31, 35], janela deslizante 2048 em
todas as camadas, `is_causal: true`, RoPE theta 1e7 em 128 dimensoes (neox), `selector_top_k` 16, `selector_rank` 256,
`output_multiplier` 1, sem softcap.

- **Gancho.** O estado do alvo para o `target_layer_id` i e a entrada da camada i+1 (conversion/qwen.py:986-991:
  `extract_layer_ids = [i + 1 for i in target_layer_ids]`). No qwen4exp o residuo tem 4 correntes (hyper-connections), e
  "a entrada da camada" tem duas leituras. O llama.cpp entrega ao drafter a media simples das 4 correntes
  (src/models/qwen4exp.cpp:344-356 `hc_stream_mean`, "DFlash drafters read the layer inputs as [n_embd, T] rows, so
  collapse the streams"; 508-511, antes do PLE e do HC_MIX). O que a camada i+1 de fato le e o HC_MIX de atencao dela
  (`blk.{i+1}.hc_attn_*`, docs/qwen4exp-forward.md 3.1): RMSNorm por corrente com ganho, porta sigmoide de posto 256 e
  media das correntes. O SGLang publico nao resolve: o `qwen4_exp.py` de c19e9c7 passa `captured_last_layer_outputs`
  para a camada (2398-2401), e a captura generica da fronteira de camada
  (`python/sglang/srt/layers/layer_boundary/stage.py:464-499`) grava o `stream.residual`; como as 4 correntes viram as
  2048 colunas que o `fc` [2048, 10240] espera nao aparece no codigo publico (o fork do card e o que serve).
  **Medido (secao 3): a leitura certa e o HC_MIX da camada i+1.** Com ela o slot 1 acerta 96,5 %; com a media do
  llama.cpp, 78 %; com uma corrente so, 20-49 %.
- **Contexto.** `ctx = hidden_norm(fc(concat dos 5 estados))` (dflash.py:1340-1366); em cada camada do drafter,
  `K = rope(k_norm(Wk ctx))` e `V = Wv ctx` (dflash.py:616-653, `kv_proj_only`, `apply_k_norm`, `apply_k_rope`), sem
  `input_layernorm` nem convolucao. O KV de contexto e 5 camadas x 2 cabecas x 128 x (K + V) x 2 bytes = 5.120 B/token.
- **Bloco.** `[ancora, MASK x 7]` nas posicoes P..P+7, onde a ancora e o ultimo token aceito (o bonus do passo anterior,
  ainda nao visto pelo alvo) e o contexto cobre as posicoes < P (llama.cpp common/speculative.cpp:1311 e 1688:
  `batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, ...)`). A saida do slot j = 1..7 propoe o token da posicao P+j
  (dflash_worker_v2.py:441, `hidden_states...[:, 1:, :]  # pos 0 = anchor`). Atencao causal dentro do bloco mais o
  contexto, janela de 2048 (dflash.py:327-362, `sliding_attention` com `is_causal` -> DECODER).
- **Camada.** Pre-norm como no Qwen3, com uma convolucao em volta de cada subcamada (dflash.py:1078-1139):
  `x = input_ln(h)`; os coeficientes saem de uma projecao de x; `x' = conv_in(x)`; atencao; `h += conv_out(attn)`; o
  mesmo para o MLP com `post_attention_layernorm`. No fim, `norm(h)` e a cabeca do alvo.
- **Convolucao agrupada** (dflash.py:901-914 `_grouped_conv`, 996-1020): `kernel_projection(x)` da [2 lados, 2 taps,
  128 grupos]; o peso do tap t no canal c e `base_kernel[lado][t, c] + delta[t, c // 16]`; `out[i] = w0 * x[i] +
  w1 * x[i-1]`, com o tap 1 so a partir da posicao 1 do bloco. O lado 0 convolui a entrada da subcamada, o lado 1 a
  saida, os dois com coeficientes da mesma projecao da entrada.
- **Seletor** (dflash.py:1729-1882, `_score_edges`, `CandidateSelector`; 1929-1951 `compute_candidates`): por slot, os
  16 maiores logits da cabeca do alvo (`U`, logits crus); o reticulado e
  `S[e, p, c] = U[e, c] + <pred_cb[pred(e, p)] * (Wh h_e), succ_cb[cand(e, c)]>`, com o predecessor do slot 1 = a
  ancora e o do slot e = o candidato p do slot e-1. Greedy: argmax do slot 1 e, dali, argmax da linha do escolhido (um
  caminho, nao Viterbi; `sample_path` com `greedy_mask`). Amostrado: `q = softmax(S / T)` ao longo do caminho
  sorteado, e a verificacao usa q (dflash_worker_v2.py:436-470).

## 2. Metodo

### 2.1 Fluxos

`tools/dflash/gen.py` gera os fluxos pelo `king-server` desta branch (`main`, caminho padrao intacto), com `--ctx 32768`
e o KV do servidor (q4_0 com rotacao): 8 tarefas x 6 modos = 48 fluxos, 167 mil tokens gerados. As tarefas de codigo sao
as do estudo do lookup (`tools/lookup/gen.py`, branch `ke-lookup`), com o material lido de `git show main:`:

| tarefa | o que e | turnos | prompt (tokens) |
|---|---|---|---|
| a_arquivo | Q4_0 em `king-quant/src/lib.rs`, devolve o arquivo inteiro | 1 | 3,9k |
| b_edit | 4 mudancas em `king-gguf/src/lib.rs` por chamadas de Edit, depois de um Read (estilo Claude Code) | 24 | 7-21k |
| c_novo | modulo novo (cache LRU com trie) a partir de especificacao | 1 | 0,2k |
| d_explica | explicar e revisar `gdn.rs` em prosa | 1 | 4,9k |
| e_agente | agente com Read/Grep/Edit/Bash num sistema de arquivos virtual, 2 pedidos | 10-13 | 0,7-17k |
| f_renomeia | renomear tipos, campos e variaveis pelo arquivo todo | 1 | 2,7k |
| g_prosa | ensaio de 1500 palavras (navegacao portuguesa) | 1 | 0,1k |
| h_chat | roteiro de viagem, conversa | 1 | 0,1k |

Modos: `greedy` (T 0), `samp` (T 0,6 / top-p 0,95 / top-k 20 / min-p 0, a recomendacao da Qwen) e `t1` (T 1, sem
corte), cada um com raciocinio desligado (`_off`, `reasoning_effort: off`) e ligado (`_on`, `high`). Limite de 3000
tokens por resposta sem raciocinio e 4000 com; os turnos do agente, 3000.

### 2.2 Estados do alvo (`dflash_dump`)

`crates/king-model/examples/dflash_dump.rs` (exemplo novo, opt-in) refaz o forward de cada turno com `prefill` +
`decode_hook`, que ja existem, e grava por posicao as 4 correntes do residuo depois das camadas 19, 23, 27, 31 e 35, o
residuo depois da camada 39 (a entrada da cabeca) e o argmax do King. Duas passadas por turno: (1) a janela de 2048
posicoes antes do fim do prompt (prefill do que vem antes, `decode_hook` token a token na janela) e (2) do zero, o prompt
inteiro pelo prefill e a geracao pelo `decode_hook`, como o servidor fez. A passada 2 existe porque o KV q4_0 do prompt
depende do caminho (prefill x decode) e o greedy so se repete pelo mesmo caminho. Os dumps sao f16, ~100 MB por mil
posicoes, e o `tools/dflash/analisa.sh` apaga cada um depois da analise.

### 2.3 Drafter de referencia

`tools/dflash/dflash_ref.py` implementa a secao 1 em torch (so torch, numpy e safetensors; os pesos ficam em
E:/models/Qwen4-35B-A3B-Dflash2/, fora do repo). `tools/dflash/weights.py` tira do GGUF do alvo, uma vez, o que o drafter
usa do alvo: `token_embd` (embeddings da ancora e do MASK), `output.weight` (Q6_K desquantizado), a cabeca HC e os
`hc_attn_*` das camadas 20, 24, 28, 32 e 36. Tudo em fp32 na GPU, em lotes.

`tools/dflash/accept.py` roda o drafter em **toda** posicao gerada P (a ancora): contexto = os 5 estados das posicoes
`max(0, P - 2048) .. P - 1`, bloco = `[tok_P, MASK x 7]`, cabeca do alvo nos slots 1..7, top-16, seletor. Guarda por
ancora e slot o rascunho greedy do seletor `d_j`, o top-1 da cabeca sem seletor, o token gerado `y_j` e, nos modos
amostrados, p(d_j), p(y_j), q_j(y_j) e `sum_c min(p, q_j)`, com p a distribuicao do alvo depois dos cortes do
`sample.rs` (recalculada pela cabeca em python sobre R39) e q_j a do caminho amostrado do seletor na linha do
predecessor `y_{j-1}`.

### 2.4 AL e as duas leituras dela

AL = tokens por passo de verificacao, contando o bonus (a definicao do card: tokens de saida / passos de verify).
`tools/dflash/report.py` calcula:

- **proc** simula o processo: na ancora P aceita a, a proxima ancora e P + a + 1, ate o fim do turno. E o numero que
  conta. As ancoras visitadas dependem de k, e as que vem logo depois de uma rejeicao sao mais dificeis que a media.
- **anc** e a media de 1 + aceitos sobre todas as ancoras (o teacher-forcing classico). Superestima: 0,4-1,0 acima de
  proc em codigo (secao 4.2).
- **Greedy:** exato (o alvo e deterministico e `y` e o greedy dele).
- **Amostrado, regra det** (rascunho deterministico, aceita sse `y_j = d_j`): simular sobre o fluxo amostrado e uma
  amostra exata do sistema real, porque `y_j ~ p` dado o prefixo e o teste so depende de `y_j`. Exato em lei; a
  variancia e a de um fluxo so por tarefa e modo.
- **Amostrado, regra q** (rascunho sorteado de q = softmax(S/T), aceitacao min(1, p/q), a do SGLang,
  dflash_worker_v2.py:436-470): `proc_q` aceita o slot i com probabilidade `r_i = min(1, q_i(y_i)/p_i(y_i))`, um
  acoplamento em que o token aceito e o do fluxo gravado; media de 20 sorteios. A lei do numero de aceitos num passo e a
  certa. Aproximado: o bonus depois de uma rejeicao sai de `norm(max(0, p - q))`, nao de `p`, e o fluxo gravado segue
  `p`; as ancoras seguintes sao as do fluxo de `p`.
- Na projecao, o greedy usa proc; o amostrado usa max(proc det, proc q), a melhor das duas regras.

### 2.5 Custo do passo

Mesmo modelo do estudo do lookup (docs/lookup-aceitacao.md, branch `ke-lookup`), com os V(T) da fase 0b
(docs/mtp-plan.md): V(1) = 4,88, V(2) = 7,75, V(3) = 8,48, V(4) = 9,08, V(6) = 10,47 ms. O passo de hoje e 4,75 ms
(~211 t/s). k tokens rascunhados pedem T = k + 1 colunas. Tres leituras de V(T) fora do medido:

| leitura | V(5) | V(7) | V(8) | como |
|---|---|---|---|---|
| piso | 9,78 | 11,17 | 11,86 | V(5) = media de V(4) e V(6); V(7) e V(8) pela reta de V(4)-V(6), 0,695 ms por coluna |
| +0,4 | 11,38 | 13,57 | 14,66 | piso + 0,4 ms x (T - 1), a margem do estudo do lookup para o que a fase 0b nao mediu |
| plano | 10,47 | 10,47 | 10,47 | V(T > 6) = V(6), cota otimista |

Drafter por passo, estimado por banda antes de existir (o medido esta na secao 11.5: int8, k = 3, 0,91 ms sem a cabeca):
- **bf16, 1,30 ms.** Le 470 MiB de pesos das 5 camadas (atencao 90, MLP 360, convolucao 20) e 40 MiB do `fc`; o
  seletor so junta 16 x 7 linhas de cada codebook (os 242 MiB nao sao lidos inteiros). A ~750 GB/s efetivos sao ~0,7 ms.
  Mais a cabeca do alvo em 7 posicoes, com a triagem do King (337 MiB lidos), ~0,45-0,5 ms, e lancamentos e o KV de
  contexto (10 MiB).
- **int8, 0,95 ms.** Camadas e `fc` em int8 (~256 MiB, ~0,35 ms) e a mesma cabeca.
- Os estados do gancho saem de graca: o King ja calcula o `a` do HC_MIX de atencao das camadas 20, 24, 28, 32 e 36
  (docs/qwen4exp-forward.md, secao 3: a entrada do misturador da camada); o gancho e uma copia de 5 x 2048 valores por
  posicao.
- O `fc` e o K/V de contexto das posicoes aceitas (0,15 ms) entram sempre, inclusive num passo que rascunha por lookup.
- Risco: a triagem da cabeca hoje entrega o argmax; o seletor quer o top-16 por slot. Estender a triagem para top-16
  pode custar mais linhas reavaliadas.

## 3. Sanidade

**O dump reproduz o alvo.** O argmax que o King devolve no dump e o token gerado pelo servidor em 100 % das posicoes
das tarefas de um turno so no greedy (a, c, d, f, g, h; sem raciocinio e com). Nas de varios turnos fica em 99,2 /
98,6 % (b_edit off/on) e 97,4 / 95,7 % (e_agente): o servidor reaproveitou o prefixo em cache e montou parte do KV do
prompt por decode, e o dump refaz o prompt pelo prefill; com KV q4_0 os dois caminhos divergem em empates raros. Nos
modos amostrados a comparacao nao se aplica (o token sorteado nao e o argmax).

**A cabeca em python e a do King.** O argmax da cabeca HC + `output.weight` recalculada em fp32 sobre o R39 do dump
bate com o argmax do King em 99,9-100 % das posicoes em todos os 48 fluxos (o resto sao empates de logit). Logo a
distribuicao p usada nas regras amostradas e a do alvo.

**O gancho, medido.** a_arquivo greedy_off, as primeiras 600 ancoras, acerto por slot do caminho greedy do seletor
(`d_j = y_j`, ancoras com os 7 slots validos) e AL anc com k = 7, para cada leitura do estado da camada i + 1:

| leitura | slot 1 | 2 | 3 | 4 | 5 | 6 | 7 | AL anc (k = 7) |
|---|---|---|---|---|---|---|---|---|
| **HC_MIX de atencao da camada i + 1** | **0,965** | **0,902** | **0,783** | **0,647** | **0,550** | **0,467** | **0,393** | **5,20** |
| media das 4 correntes (llama.cpp) | 0,782 | 0,612 | 0,450 | 0,310 | 0,217 | 0,168 | 0,118 | 2,93 |
| depois das camadas 18, 22, ... (um antes) | 0,655 | 0,485 | 0,362 | 0,230 | 0,167 | 0,133 | 0,113 | 2,47 |
| corrente 0 | 0,485 | 0,300 | 0,173 | 0,108 | 0,055 | 0,038 | 0,030 | 1,84 |
| corrente 2 | 0,410 | 0,238 | 0,118 | 0,082 | 0,050 | 0,042 | 0,033 | 1,64 |
| corrente 1 | 0,262 | 0,167 | 0,122 | 0,078 | 0,067 | 0,050 | 0,055 | 1,37 |
| corrente 3 | 0,195 | 0,063 | 0,030 | 0,035 | 0,033 | 0,023 | 0,020 | 1,23 |

Em c_novo greedy_off (o fluxo inteiro, proc k = 7): media 0,707 no slot 1 e AL 2,57; HC_MIX 0,881 e 4,15. A leitura do
llama.cpp (`hc_stream_mean`) joga fora ~40 % do AL; quem portar o DFlash2 do llama.cpp herda o erro. Todo numero daqui
em diante e com o HC_MIX.

**O seletor quase nao ajuda.** O top-1 da cabeca em cada slot, sem o reticulado, da 0,1-0,2 a menos de AL anc
(secao 4.2), e o slot 1 e o mesmo. O seletor so mexe nos slots 2-7.

**Contra o card.** O card (README do modelo) da AL 4,93 greedy e 4,52 a T 1 no HumanEval com raciocinio, 3,91 no
SPEED-Bench de codigo; medido no alvo NVFP4, contexto de 40.960, com verificacao de bloco inteiro (k = 7). Aqui, greedy
com raciocinio, proc k = 7: 5,08 / 5,00 em a_arquivo / f_renomeia (respostas que copiam o contexto), 3,23 em c_novo
(codigo novo, o mais perto do HumanEval) e 2,8-3,0 no resto. O AL de codigo novo fica ~1,7 abaixo do card. Causas
plausiveis, nenhuma isolada: o alvo e IQ4_XS e o drafter foi treinado nos estados do NVFP4; prompts e raciocinio em
portugues; e o raciocinio do King nao e o do treino. Respostas que copiam o contexto passam do card.

## 4. Aceitacao no greedy

### 4.1 Por tarefa

AL = proc (secao 2.4), com k = 1, 3, 5 e 7 tokens rascunhados. "melhor k" e o de maior t/s com V +0,4 e drafter
bf16; as colunas de t/s e "x" sao nesse k (x = sobre os 211 t/s de hoje). `top-16` e a fracao de slots 1 em que o token
do alvo esta entre os 16 candidatos.

| tarefa | modo | ancoras | slot 1 | top-16 | AL k=1 | k=3 | k=5 | k=7 | melhor k | t/s piso bf16 / int8 | t/s +0,4 bf16 / int8 | x piso bf16 | x +0,4 bf16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_arquivo | greedy_off | 2999 | 0.979 | 0.999 | 1.98 | 3.73 | 4.89 | 5.58 | 5 | 416 / 428 | 355 / 365 | 1.97x | 1.69x |
| b_edit | greedy_off | 3163 | 0.713 | 0.887 | 1.65 | 2.32 | 2.53 | 2.63 | 3 | 223 / 231 | 200 / 206 | 1.06x | 0.95x |
| c_novo | greedy_off | 2999 | 0.881 | 0.977 | 1.86 | 3.06 | 3.78 | 4.15 | 5 | 321 / 331 | 274 / 281 | 1.52x | 1.30x |
| d_explica | greedy_off | 2999 | 0.827 | 0.966 | 1.82 | 2.79 | 3.30 | 3.49 | 3 | 269 / 278 | 241 / 248 | 1.28x | 1.14x |
| e_agente | greedy_off | 1269 | 0.720 | 0.916 | 1.67 | 2.32 | 2.58 | 2.66 | 3 | 224 / 232 | 201 / 207 | 1.06x | 0.95x |
| f_renomeia | greedy_off | 2487 | 0.981 | 0.997 | 1.98 | 3.70 | 4.96 | 5.77 | 7 | 438 / 450 | 362 / 370 | 2.08x | 1.72x |
| g_prosa | greedy_off | 2999 | 0.516 | 0.812 | 1.50 | 1.75 | 1.79 | 1.79 | 1 | 166 / 173 | 159 / 165 | 0.79x | 0.75x |
| h_chat | greedy_off | 2999 | 0.625 | 0.845 | 1.57 | 2.02 | 2.18 | 2.22 | 3 | 195 / 202 | 175 / 180 | 0.93x | 0.83x |
| a_arquivo | greedy_on | 3999 | 0.951 | 0.996 | 1.94 | 3.53 | 4.52 | 5.08 | 5 | 384 / 396 | 328 / 337 | 1.82x | 1.56x |
| b_edit | greedy_on | 5164 | 0.767 | 0.944 | 1.73 | 2.53 | 2.88 | 3.03 | 3 | 244 / 253 | 219 / 226 | 1.16x | 1.04x |
| c_novo | greedy_on | 3999 | 0.800 | 0.976 | 1.77 | 2.68 | 3.05 | 3.23 | 3 | 259 / 268 | 232 / 239 | 1.23x | 1.10x |
| d_explica | greedy_on | 3999 | 0.783 | 0.978 | 1.77 | 2.61 | 2.90 | 2.99 | 3 | 251 / 260 | 225 / 232 | 1.19x | 1.07x |
| e_agente | greedy_on | 3900 | 0.742 | 0.963 | 1.71 | 2.44 | 2.71 | 2.81 | 3 | 236 / 244 | 211 / 218 | 1.12x | 1.00x |
| f_renomeia | greedy_on | 3133 | 0.941 | 0.997 | 1.94 | 3.43 | 4.41 | 5.00 | 5 | 375 / 386 | 320 / 328 | 1.78x | 1.52x |
| g_prosa | greedy_on | 3999 | 0.676 | 0.925 | 1.65 | 2.23 | 2.41 | 2.48 | 3 | 215 / 222 | 192 / 198 | 1.02x | 0.91x |
| h_chat | greedy_on | 3999 | 0.679 | 0.921 | 1.64 | 2.23 | 2.39 | 2.46 | 3 | 215 / 223 | 193 / 199 | 1.02x | 0.92x |

- **Respostas que copiam o contexto** (a_arquivo, f_renomeia): slot 1 em 94-98 %, AL 5,0-5,8 com k = 7. 1,8-2,1x no
  piso, 1,5-1,7x com +0,4.
- **Codigo novo** (c_novo): AL 4,15 sem raciocinio (1,52x / 1,30x); com raciocinio cai para 3,23 (1,23x / 1,10x): o
  fluxo inclui o raciocinio, que e texto livre.
- **Explicacao** (d_explica): 3,0-3,5, 1,2-1,3x no piso.
- **O nucleo agentico** (b_edit, e_agente): slot 1 em 71-77 %, AL 2,6-3,0 com k = 7 e 2,3-2,5 com k = 3. 1,06-1,16x no
  piso e 0,95-1,04x com +0,4: **o DFlash2 sozinho nao acelera o uso estilo Claude Code**.
- **Prosa e conversa** (g_prosa, h_chat): slot 1 em 52-68 %, AL 1,8-2,5. Abaixo de 1x no piso sem raciocinio; o drafter
  nunca deve rodar ai.

### 4.2 Processo x media sobre ancoras, e o seletor

| tarefa | modo | proc | anc | anc sem seletor (top-1 da cabeca) | slot 1 | slot 1 sem seletor |
|---|---|---|---|---|---|---|
| a_arquivo | greedy_off | 5.58 | 6.13 | 5.96 | 0.979 | 0.976 |
| b_edit | greedy_off | 2.63 | 3.64 | 3.47 | 0.713 | 0.714 |
| c_novo | greedy_off | 4.15 | 4.94 | 4.73 | 0.881 | 0.881 |
| d_explica | greedy_off | 3.49 | 4.34 | 4.20 | 0.827 | 0.824 |
| e_agente | greedy_off | 2.66 | 3.65 | 3.44 | 0.720 | 0.720 |
| f_renomeia | greedy_off | 5.77 | 6.20 | 6.01 | 0.981 | 0.979 |
| g_prosa | greedy_off | 1.79 | 1.93 | 1.85 | 0.516 | 0.499 |
| h_chat | greedy_off | 2.22 | 2.83 | 2.77 | 0.625 | 0.608 |
| a_arquivo | greedy_on | 5.08 | 5.86 | 5.66 | 0.951 | 0.950 |
| b_edit | greedy_on | 3.03 | 4.04 | 3.89 | 0.767 | 0.769 |
| c_novo | greedy_on | 3.23 | 4.03 | 3.83 | 0.800 | 0.801 |
| d_explica | greedy_on | 2.99 | 3.42 | 3.32 | 0.783 | 0.792 |
| e_agente | greedy_on | 2.81 | 3.46 | 3.27 | 0.742 | 0.742 |
| f_renomeia | greedy_on | 5.00 | 5.65 | 5.49 | 0.941 | 0.939 |
| g_prosa | greedy_on | 2.48 | 2.87 | 2.74 | 0.676 | 0.683 |
| h_chat | greedy_on | 2.46 | 2.82 | 2.69 | 0.679 | 0.677 |

`anc` fica 0,4-1,0 acima de `proc` em codigo: as ancoras logo depois de uma rejeicao sao as dificeis, e o processo
visita mais delas. Um AL de teacher-forcing classico (anc) superestima o ganho em 10-40 %. O seletor (reticulado com os
codebooks) da 0,1-0,2 de AL sobre o top-1 da cabeca em cada slot e nao muda o slot 1.

## 5. Amostrado

### 5.1 AL e projecao

AL = max(proc det, proc q) (secao 2.4), mesmas colunas da 4.1. samp = T 0,6 / top-p 0,95 / top-k 20; t1 = T 1 sem
corte.

| tarefa | modo | ancoras | slot 1 | top-16 | AL k=1 | k=3 | k=5 | k=7 | melhor k | t/s piso bf16 / int8 | t/s +0,4 bf16 / int8 | x piso bf16 | x +0,4 bf16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_arquivo | samp_off | 2999 | 0.984 | 0.999 | 1.98 | 3.73 | 4.96 | 5.77 | 7 | 438 / 450 | 361 / 369 | 2.08x | 1.72x |
| b_edit | samp_off | 3467 | 0.703 | 0.908 | 1.66 | 2.33 | 2.56 | 2.64 | 3 | 224 / 232 | 201 / 207 | 1.06x | 0.95x |
| c_novo | samp_off | 2999 | 0.826 | 0.965 | 1.81 | 2.79 | 3.27 | 3.50 | 3 | 269 / 279 | 241 / 249 | 1.28x | 1.15x |
| d_explica | samp_off | 2999 | 0.796 | 0.958 | 1.77 | 2.63 | 3.00 | 3.15 | 3 | 253 / 262 | 227 / 234 | 1.20x | 1.08x |
| e_agente | samp_off | 2857 | 0.653 | 0.917 | 1.62 | 2.20 | 2.38 | 2.44 | 3 | 212 / 220 | 190 / 196 | 1.01x | 0.90x |
| f_renomeia | samp_off | 2498 | 0.977 | 0.998 | 1.97 | 3.69 | 4.89 | 5.70 | 7 | 433 / 445 | 357 / 365 | 2.06x | 1.70x |
| g_prosa | samp_off | 2999 | 0.505 | 0.785 | 1.49 | 1.73 | 1.75 | 1.75 | 1 | 164 / 171 | 157 / 163 | 0.78x | 0.75x |
| h_chat | samp_off | 2999 | 0.668 | 0.867 | 1.62 | 2.16 | 2.36 | 2.43 | 3 | 208 / 216 | 187 / 193 | 0.99x | 0.89x |
| a_arquivo | samp_on | 3999 | 0.906 | 0.991 | 1.91 | 3.28 | 4.06 | 4.45 | 5 | 345 / 356 | 295 / 303 | 1.64x | 1.40x |
| b_edit | samp_on | 5820 | 0.726 | 0.935 | 1.68 | 2.41 | 2.69 | 2.77 | 3 | 232 / 240 | 208 / 215 | 1.10x | 0.99x |
| c_novo | samp_on | 3999 | 0.767 | 0.976 | 1.76 | 2.59 | 2.92 | 3.02 | 3 | 249 / 258 | 223 / 230 | 1.18x | 1.06x |
| d_explica | samp_on | 3999 | 0.771 | 0.973 | 1.76 | 2.57 | 2.84 | 2.97 | 3 | 248 / 256 | 222 / 229 | 1.18x | 1.05x |
| e_agente | samp_on | 2582 | 0.677 | 0.924 | 1.67 | 2.27 | 2.44 | 2.50 | 3 | 219 / 226 | 196 / 202 | 1.04x | 0.93x |
| f_renomeia | samp_on | 3999 | 0.915 | 0.991 | 1.91 | 3.31 | 4.15 | 4.63 | 5 | 353 / 364 | 302 / 310 | 1.68x | 1.43x |
| g_prosa | samp_on | 3999 | 0.609 | 0.897 | 1.59 | 2.03 | 2.14 | 2.18 | 3 | 196 / 203 | 175 / 181 | 0.93x | 0.83x |
| h_chat | samp_on | 3999 | 0.635 | 0.891 | 1.61 | 2.11 | 2.24 | 2.27 | 3 | 203 / 210 | 182 / 188 | 0.96x | 0.86x |
| a_arquivo | t1_off | 2999 | 0.984 | 0.999 | 1.98 | 3.73 | 4.94 | 5.71 | 5 | 420 / 433 | 359 / 368 | 1.99x | 1.70x |
| b_edit | t1_off | 3040 | 0.677 | 0.882 | 1.62 | 2.24 | 2.46 | 2.54 | 3 | 215 / 223 | 193 / 199 | 1.02x | 0.92x |
| c_novo | t1_off | 2999 | 0.818 | 0.949 | 1.80 | 2.76 | 3.18 | 3.39 | 3 | 265 / 275 | 238 / 245 | 1.26x | 1.13x |
| d_explica | t1_off | 2999 | 0.784 | 0.955 | 1.78 | 2.63 | 3.02 | 3.21 | 3 | 253 / 262 | 227 / 234 | 1.20x | 1.08x |
| e_agente | t1_off | 1391 | 0.726 | 0.923 | 1.68 | 2.37 | 2.64 | 2.77 | 3 | 229 / 237 | 205 / 211 | 1.09x | 0.97x |
| f_renomeia | t1_off | 2911 | 0.930 | 0.983 | 1.92 | 3.35 | 4.28 | 4.84 | 5 | 364 / 375 | 311 / 319 | 1.73x | 1.48x |
| g_prosa | t1_off | 2999 | 0.518 | 0.739 | 1.53 | 1.82 | 1.87 | 1.89 | 1 | 169 / 176 | 162 / 168 | 0.80x | 0.77x |
| h_chat | t1_off | 2999 | 0.635 | 0.842 | 1.59 | 2.07 | 2.24 | 2.30 | 3 | 199 / 206 | 179 / 184 | 0.95x | 0.85x |
| a_arquivo | t1_on | 3999 | 0.898 | 0.990 | 1.90 | 3.24 | 3.92 | 4.23 | 5 | 333 / 343 | 285 / 292 | 1.58x | 1.35x |
| b_edit | t1_on | 6122 | 0.667 | 0.909 | 1.66 | 2.29 | 2.47 | 2.55 | 3 | 220 / 228 | 198 / 204 | 1.05x | 0.94x |
| c_novo | t1_on | 3999 | 0.642 | 0.938 | 1.70 | 2.32 | 2.49 | 2.55 | 3 | 224 / 232 | 201 / 207 | 1.06x | 0.95x |
| d_explica | t1_on | 3999 | 0.670 | 0.957 | 1.74 | 2.43 | 2.64 | 2.70 | 3 | 234 / 243 | 210 / 217 | 1.11x | 1.00x |
| e_agente | t1_on | 4482 | 0.687 | 0.934 | 1.69 | 2.37 | 2.58 | 2.67 | 3 | 228 / 236 | 205 / 211 | 1.08x | 0.97x |
| f_renomeia | t1_on | 3392 | 0.880 | 0.982 | 1.87 | 3.07 | 3.70 | 4.03 | 5 | 314 / 324 | 269 / 276 | 1.49x | 1.28x |
| g_prosa | t1_on | 3999 | 0.522 | 0.833 | 1.57 | 2.00 | 2.09 | 2.12 | 3 | 193 / 200 | 173 / 178 | 0.92x | 0.82x |
| h_chat | t1_on | 3999 | 0.563 | 0.863 | 1.59 | 2.02 | 2.13 | 2.15 | 3 | 195 / 201 | 174 / 180 | 0.92x | 0.83x |

### 5.2 As duas regras (k = 7)

`proc det` e `proc q` sao as simulacoes do processo (exata em lei e aproximada, secao 2.4); `rb det` e `rb q` sao as
medias Rao-Blackwell sobre todas as ancoras (leitura anc, superestimam como na 4.2).

| tarefa | modo | slot 1 (d = y) | proc det | rb det | proc q | rb q |
|---|---|---|---|---|---|---|
| a_arquivo | samp_off | 0.984 | 5.77 | 6.13 | 5.53 | 6.03 |
| b_edit | samp_off | 0.703 | 2.64 | 3.48 | 2.58 | 3.41 |
| c_novo | samp_off | 0.826 | 3.50 | 4.29 | 3.50 | 4.23 |
| d_explica | samp_off | 0.796 | 3.13 | 4.02 | 3.15 | 3.98 |
| e_agente | samp_off | 0.653 | 2.44 | 3.09 | 2.44 | 3.07 |
| f_renomeia | samp_off | 0.977 | 5.70 | 6.10 | 5.60 | 6.04 |
| g_prosa | samp_off | 0.505 | 1.75 | 1.90 | 1.73 | 1.87 |
| h_chat | samp_off | 0.668 | 2.43 | 3.08 | 2.41 | 3.04 |
| a_arquivo | samp_on | 0.906 | 4.44 | 5.25 | 4.45 | 5.21 |
| b_edit | samp_on | 0.726 | 2.77 | 3.63 | 2.77 | 3.60 |
| c_novo | samp_on | 0.767 | 2.95 | 3.46 | 3.02 | 3.49 |
| d_explica | samp_on | 0.771 | 2.95 | 3.48 | 2.97 | 3.47 |
| e_agente | samp_on | 0.677 | 2.45 | 3.07 | 2.50 | 3.08 |
| f_renomeia | samp_on | 0.915 | 4.58 | 5.47 | 4.63 | 5.44 |
| g_prosa | samp_on | 0.609 | 2.17 | 2.47 | 2.18 | 2.47 |
| h_chat | samp_on | 0.635 | 2.27 | 2.65 | 2.27 | 2.63 |
| a_arquivo | t1_off | 0.984 | 5.71 | 6.12 | 5.29 | 5.81 |
| b_edit | t1_off | 0.677 | 2.54 | 3.50 | 2.42 | 3.32 |
| c_novo | t1_off | 0.818 | 3.39 | 4.29 | 3.39 | 4.14 |
| d_explica | t1_off | 0.784 | 3.21 | 4.01 | 3.18 | 3.89 |
| e_agente | t1_off | 0.726 | 2.76 | 3.92 | 2.77 | 3.79 |
| f_renomeia | t1_off | 0.930 | 4.84 | 5.72 | 4.62 | 5.52 |
| g_prosa | t1_off | 0.518 | 1.86 | 2.24 | 1.89 | 2.20 |
| h_chat | t1_off | 0.635 | 2.27 | 3.14 | 2.30 | 3.07 |
| a_arquivo | t1_on | 0.898 | 4.21 | 5.18 | 4.23 | 5.01 |
| b_edit | t1_on | 0.667 | 2.47 | 3.19 | 2.55 | 3.21 |
| c_novo | t1_on | 0.642 | 2.30 | 2.74 | 2.55 | 2.91 |
| d_explica | t1_on | 0.670 | 2.40 | 2.81 | 2.70 | 2.98 |
| e_agente | t1_on | 0.687 | 2.58 | 3.26 | 2.67 | 3.26 |
| f_renomeia | t1_on | 0.880 | 4.03 | 5.10 | 4.03 | 4.98 |
| g_prosa | t1_on | 0.522 | 1.91 | 2.21 | 2.12 | 2.43 |
| h_chat | t1_on | 0.563 | 2.03 | 2.29 | 2.15 | 2.41 |

- Com T 0,6 o AL fica ate 0,65 abaixo do greedy (e as vezes um pouco acima, nas tarefas que copiam); com T 1, ate 1,0
  abaixo. A queda maior e com raciocinio a T 1: f_renomeia 5,00 -> 4,03, a_arquivo 5,08 -> 4,23, c_novo 3,23 -> 2,55.
- As duas regras ficam a +-0,4 uma da outra. A det ganha quando o slot 1 e quase certo (a_arquivo t1_off: 5,71 contra
  5,29); a q ganha com raciocinio a T 1 (d_explica t1_on: 2,70 contra 2,40). Com T 0,6 o rascunho deterministico do
  caminho greedy do seletor basta; a regra q so paga a T 1, e pouco.
- O card mede 4,93 greedy e 4,52 a T 1 no HumanEval com raciocinio (-0,4); aqui a queda com raciocinio e maior,
  0,7-1,0 (o card usa top-p 0,95 / top-k 20 a T 1; o t1 daqui e sem corte, o que pesa contra).

## 6. Quanto AL precisa

AL minimo para 1,3x e 1,5x sobre o passo de hoje (4,75 ms, 211 t/s), passo = V(k + 1) + drafter:

| k | colunas | V piso / +0,4 / plano | 1,3x piso bf16 | 1,5x piso bf16 | 1,3x +0,4 bf16 | 1,5x +0,4 bf16 | 1,3x +0,4 int8 | 1,5x +0,4 int8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 7.75 / 8.15 / 7.75 | 2.48 | 2.86 | 2.59 | 2.98 | 2.49 | 2.87 |
| 3 | 4 | 9.08 / 10.28 / 9.08 | 2.84 | 3.28 | 3.17 | 3.66 | 3.07 | 3.55 |
| 5 | 6 | 10.47 / 12.47 / 10.47 | 3.22 | 3.72 | 3.77 | 4.35 | 3.67 | 4.24 |
| 7 | 8 | 11.86 / 14.66 / 10.47 | 3.60 | 4.16 | 4.37 | 5.04 | 4.27 | 4.93 |

Com k = 3 (T = 4, o V mais barato que ainda rende) o DFlash2 precisa de AL 2,84 / 3,28 no piso e 3,17 / 3,66 com +0,4.
O nucleo agentico fica em 2,2-2,5 com k = 3. So a_arquivo, f_renomeia e c_novo sem raciocinio passam de 1,5x no piso.
O int8 baixa o limiar em ~0,1 de AL: vale 2-4 % de t/s, nao muda nenhuma decisao.

Melhor k (V +0,4, bf16): 5-7 em a_arquivo e f_renomeia; 5 em c_novo greedy sem raciocinio; 3 em todo o resto (b_edit,
e_agente, d_explica, c_novo amostrado ou com raciocinio, h_chat, g_prosa com raciocinio); 1 em g_prosa sem raciocinio.
Com V plano (V(8) = V(6)) o k = 7 ganharia ate ~12 % nas tarefas que copiam o contexto (a_arquivo greedy_off: 474 contra
424 t/s) e nada nas agenticas.

## 7. Politica combinada com lookup

O lookup no contexto e de graca e acerta muito quando a resposta copia o contexto; o DFlash2 acerta texto novo. A
politica `n>=N, k=K` rascunha por lookup quando o maior sufixo casado no contexto tem N+ tokens (rascunho de ate 7) e
pelo DFlash2 com k = K senao. `lookup so` rascunha qualquer casamento e roda o passo comum sem casamento; e a versao
simples, nao a politica adaptativa do estudo do lookup (ressalvas, secao 9). `oraculo` escolhe o melhor de DFlash2
k = 3/5/7 e lookup em cada ancora, um teto. Aceitacao deterministica. A linha **codigo a-f** soma tokens e tempo das 6
tarefas de codigo.

### 7.1 V piso, drafter bf16 (greedy por tarefa; todos os modos na linha agregada)

| tarefa | modo | DFlash2 k=3 | DFlash2 k=7 | lookup so | n>=2, k=3 | n>=4, k=3 | n>=8, k=3 | n>=4, k=7 | n>=8, k=7 | oraculo |
|---|---|---|---|---|---|---|---|---|---|---|
| a_arquivo | greedy_off | 359 | 424 | 617 | 616 | 625 | 626 | 633 | 638 | 658 |
| b_edit | greedy_off | 224 | 202 | 249 | 314 | 330 | 312 | 325 | 299 | 427 |
| c_novo | greedy_off | 295 | 316 | 172 | 242 | 273 | 296 | 290 | 313 | 395 |
| d_explica | greedy_off | 269 | 265 | 163 | 232 | 258 | 277 | 251 | 265 | 343 |
| e_agente | greedy_off | 224 | 204 | 194 | 256 | 263 | 251 | 243 | 231 | 345 |
| f_renomeia | greedy_off | 357 | 438 | 418 | 427 | 439 | 449 | 474 | 514 | 589 |
| g_prosa | greedy_off | 169 | 136 | 127 | 157 | 166 | 169 | 136 | 136 | 197 |
| h_chat | greedy_off | 195 | 169 | 146 | 179 | 187 | 194 | 167 | 168 | 243 |
| a_arquivo | greedy_on | 340 | 386 | 417 | 474 | 504 | 512 | 501 | 509 | 568 |
| b_edit | greedy_on | 244 | 232 | 211 | 281 | 304 | 297 | 293 | 282 | 391 |
| c_novo | greedy_on | 259 | 245 | 150 | 229 | 251 | 259 | 239 | 243 | 319 |
| d_explica | greedy_on | 251 | 227 | 137 | 207 | 241 | 252 | 222 | 228 | 296 |
| e_agente | greedy_on | 236 | 214 | 153 | 221 | 245 | 248 | 227 | 226 | 306 |
| f_renomeia | greedy_on | 330 | 380 | 304 | 370 | 382 | 396 | 395 | 420 | 501 |
| g_prosa | greedy_on | 215 | 189 | 152 | 193 | 209 | 213 | 187 | 189 | 262 |
| h_chat | greedy_on | 215 | 187 | 133 | 185 | 206 | 215 | 185 | 187 | 255 |
| **codigo a-f** | greedy_off | **282** | **287** | **241** | **312** | **335** | **342** | **337** | **342** | **439** |
| **codigo a-f** | greedy_on | **268** | **260** | **193** | **270** | **297** | **302** | **283** | **285** | **371** |
| **codigo a-f** | samp_off | **265** | **259** | **243** | **306** | **330** | **330** | **322** | **318** | **417** |
| **codigo a-f** | samp_on | **257** | **243** | **185** | **260** | **284** | **288** | **268** | **268** | **353** |
| **codigo a-f** | t1_off | **268** | **268** | **227** | **290** | **315** | **319** | **311** | **311** | **406** |
| **codigo a-f** | t1_on | **231** | **210** | **174** | **236** | **255** | **256** | **231** | **229** | **307** |

### 7.2 V +0,4, drafter bf16

| tarefa | modo | DFlash2 k=3 | DFlash2 k=7 | lookup so | n>=2, k=3 | n>=4, k=3 | n>=8, k=3 | n>=4, k=7 | n>=8, k=7 | oraculo |
|---|---|---|---|---|---|---|---|---|---|---|
| a_arquivo | greedy_off | 322 | 350 | 499 | 500 | 508 | 511 | 513 | 518 | 535 |
| b_edit | greedy_off | 201 | 167 | 204 | 263 | 282 | 272 | 266 | 246 | 363 |
| c_novo | greedy_off | 264 | 261 | 143 | 207 | 239 | 264 | 238 | 258 | 343 |
| d_explica | greedy_off | 241 | 219 | 135 | 198 | 226 | 246 | 206 | 218 | 301 |
| e_agente | greedy_off | 201 | 169 | 161 | 219 | 230 | 223 | 200 | 191 | 302 |
| f_renomeia | greedy_off | 320 | 362 | 339 | 351 | 365 | 382 | 386 | 420 | 486 |
| g_prosa | greedy_off | 151 | 113 | 107 | 138 | 149 | 151 | 112 | 113 | 180 |
| h_chat | greedy_off | 175 | 139 | 122 | 156 | 166 | 173 | 137 | 139 | 220 |
| a_arquivo | greedy_on | 305 | 318 | 341 | 392 | 420 | 428 | 408 | 415 | 472 |
| b_edit | greedy_on | 219 | 191 | 173 | 237 | 262 | 260 | 241 | 232 | 336 |
| c_novo | greedy_on | 232 | 202 | 125 | 198 | 221 | 231 | 196 | 200 | 282 |
| d_explica | greedy_on | 225 | 187 | 113 | 178 | 213 | 225 | 183 | 188 | 262 |
| e_agente | greedy_on | 211 | 177 | 127 | 190 | 216 | 221 | 187 | 187 | 269 |
| f_renomeia | greedy_on | 296 | 313 | 250 | 309 | 324 | 342 | 323 | 344 | 423 |
| g_prosa | greedy_on | 192 | 156 | 127 | 167 | 184 | 190 | 154 | 155 | 234 |
| h_chat | greedy_on | 193 | 154 | 111 | 160 | 183 | 192 | 152 | 154 | 229 |
| **codigo a-f** | greedy_off | **253** | **237** | **199** | **263** | **288** | **299** | **276** | **281** | **376** |
| **codigo a-f** | greedy_on | **240** | **215** | **159** | **230** | **258** | **266** | **233** | **234** | **322** |
| **codigo a-f** | samp_off | **237** | **214** | **201** | **259** | **284** | **288** | **264** | **261** | **358** |
| **codigo a-f** | samp_on | **230** | **201** | **153** | **222** | **247** | **254** | **220** | **221** | **308** |
| **codigo a-f** | t1_off | **241** | **221** | **188** | **246** | **272** | **279** | **255** | **256** | **350** |
| **codigo a-f** | t1_on | **207** | **173** | **144** | **203** | **224** | **227** | **190** | **188** | **270** |

As outras linhas (amostrado por tarefa) estao em `logs/dflash/report.md`.

- **Na mistura de codigo, `n>=8, k=3` e a melhor politica fixa** em todos os modos: 342 / 302 t/s no piso (1,62x /
  1,43x, sem e com raciocinio) e 299 / 266 com +0,4 (1,42x / 1,26x). O DFlash2 sozinho com k = 3 da 282 / 268 (1,34x /
  1,27x) e 253 / 240 (1,20x / 1,14x).
- **No nucleo agentico a combinacao e o que rende.** b_edit greedy_off: DFlash2 224, lookup 249, `n>=4, k=3` 330 no
  piso (1,57x) e 282 com +0,4 (1,34x). e_agente: 224 / 194 / 263 (1,25x) e 230 com +0,4 (1,09x). Cada um sozinho
  fica em 0,9-1,2x.
- O oraculo fica 20-30 % acima da melhor politica fixa: escolher por passo (pela aceitacao recente, como no estudo do
  lookup) ainda tem espaco.
- O estudo do lookup, com a politica adaptativa, chega a ~1,4x no piso em codigo sem raciocinio e ~1,3x com. Contra
  isso, o DFlash2 soma ~0,2x no piso e ~0,1x com +0,4 na mistura de codigo.

## 8. VRAM

| item | bf16 | int8 (camadas e `fc`), codebooks bf16 | tudo int8 |
|---|---|---|---|
| camadas (atencao 90, MLP 360, convolucao 20) | 470 MiB | 235 MiB | 235 MiB |
| `fc` + normas | 40 MiB | 20 MiB | 20 MiB |
| codebooks do seletor (2 x 248320 x 256) | 242,5 MiB | 242,5 MiB | 121 MiB |
| `hidden_projection` do seletor | 1 MiB | 1 MiB | 1 MiB |
| KV de contexto (5.120 B/token x janela 2048) | 10 MiB | 10 MiB | 10 MiB |
| buffers (logits 7 x 248320 x 4 B = 6,6 MiB, ativacoes do bloco) | ~10 MiB | ~10 MiB | ~10 MiB |
| **total** | **~775 MiB** | **~520 MiB** | **~400 MiB** |

O KV de contexto nao cresce com o contexto (janela deslizante de 2048). Os embeddings e a cabeca sao os do alvo. Com o
King servindo `--ctx 32768` sobram ~2,7 GiB, entao cabe em qualquer variante. O preco e no teto de contexto: o KV q4_0
do tronco custa ~6,2 KiB/posicao (docs/mtp-plan.md:638-639), entao cada 100 MiB tiram ~16,5k posicoes. O teto da 3090
cai de ~216k para ~90k com o drafter em bf16, ~130k com int8 e codebooks bf16 e ~150k com tudo int8. O MTP do plano
leva o mesmo teto a ~110k. As copias por colunas do verify sao as mesmas do lookup e nao entram aqui.

## 9. Ressalvas

- **Simulacao.** Nenhum verify de T colunas rodou; o drafter roda no King (secao 11), mas so em teacher-forcing. Os
  t/s sao AL / (V(T) + drafter) com V(T) da fase 0b e o drafter estimado por banda.
- **Um fluxo por tarefa e modo.** A variancia amostral do AL proc e a de 1.300-6.000 ancoras de um fluxo so; as
  diferencas de 0,1-0,2 entre modos estao dentro do ruido.
- **Lookup simples.** A politica combinada usa o lookup mais simples (maior sufixo de ate 32 tokens, ocorrencia mais
  recente, rascunha ate 7) e escolhe k = 3 ou 7 fixo para o DFlash2. O estudo do lookup tem uma politica de k adaptativa
  que rende mais sozinha; a combinacao com ela so pode melhorar.
- **Prefixo em cache.** Nos fluxos de varios turnos, 0,8-4,3 % das posicoes do dump nao reproduzem o token gerado
  (secao 3). O teste de aceitacao compara com o token gerado, entao o AL dessas tarefas sai um pouco pessimista.
- **Janela de 2048.** b_edit e e_agente tem prompts de 7-21k tokens; o drafter so le os ultimos 2048. Foi treinado
  assim (janela em todas as camadas, secao 1), mas e uma razao plausivel do AL baixo nessas tarefas, que sao o nucleo
  do uso agentico.
- **Gancho no llama.cpp.** A porta do llama.cpp (src/models/qwen4exp.cpp:344-356) entrega a media das 4 correntes; o
  medido aqui diz que isso derruba o slot 1 de 96,5 para 78 % e o AL em ~40 %. Vale reportar la, e nao copiar o gancho
  de la.
- **Cabeca top-16.** O seletor pede os 16 maiores logits por slot; a triagem da cabeca do King entrega o argmax.
  Estender a triagem e trabalho e custo que nao estao no modelo. Usar so o top-1 da cabeca (sem seletor) custa
  0,15-0,2 de AL e dispensa isso, alem dos 242 MiB dos codebooks.
- **Incidente.** Durante a geracao de c_novo-t1_off o King abortou com HTTP 500, "S6: kernel abortou (espera sem
  resposta na camada 0) na posicao 2263", num momento em que outro `king-server` (de outra worktree) aparecia na GPU.
  Refeito, passou. Fica o registro: o S6 pode travar com dois processos na GPU.
- **Pesos sem licenca declarada.** O modelo RadixArk/Qwen4-35B-A3B-Dflash2 nao declara licenca; os pesos ficam em
  E:/models/Qwen4-35B-A3B-Dflash2/ e nao entram no repo. Antes de embarcar o drafter no King, isso precisa ser resolvido.

## 10. Reproducao

```sh
# 1. fluxos (sobe e derruba o king-server)
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/run.sh
python tools/dflash/accept.py prep logs/dflash/runs logs/dflash/seqs
# 2. o que o drafter usa do alvo (uma vez; logs/dflash/cache)
python tools/dflash/weights.py E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf logs/dflash/cache
# 3. dumps (para em 25 GB de disco; rodar de novo continua) e analise (CPU + GPU leve, apaga cada dump pronto)
cargo build --release --example dflash_dump -p king-model
KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/dump.sh
SEGUE=1 sh tools/dflash/analisa.sh
# 4. tabelas
python tools/dflash/report.py logs/dflash/res logs/dflash/seqs logs/dflash/res/report.csv > logs/dflash/report.md
```

Os pesos do drafter vem de RadixArk/Qwen4-35B-A3B-Dflash2 (`model.safetensors` e `config.json`) para
E:/models/Qwen4-35B-A3B-Dflash2/. Variantes do gancho: `accept.py run ... --variant mean|s0..s3|prev` (prev pede o dump
com `DUMP_ARGS="--layers 18,19,22,23,26,27,30,31,34,35 --full"`). O `logs/dflash/report.md` e o `report.csv` desta rodada estao
versionados; os fluxos, `.seq` e `.npz` ficam em `logs/dflash/` (fora do git).

## 11. Implementacao no King

Branch `ke-dflash2`, 2026-12-07. O drafter roda nativo no King (Rust + CUDA), como um componente isolado que o laco
especulativo chama. Nada do caminho T = 1 mudou: o `king --bench 300 --ctx 4096` da os mesmos ids greedy (prompt e 300
gerados) que o `logs/moe/ids-main.json` do main.

### 11.1 Arquivos

| arquivo | o que e |
|---|---|
| `crates/king-model/src/dflash/mod.rs` | `Dflash` (carga, `observe`, `propose`, `truncate`), `Config`, `HookRing`, o grafo das camadas |
| `crates/king-model/src/dflash/target.rs` | `TargetSide` (o que o drafter pede do alvo) e `LocalTarget`, a implementacao temporaria |
| `crates/king-model/src/dflash/weights.rs` | leitor de safetensors, quantizacao int8 e re-arrumacao, re-arrumacao da cabeca Q6_K |
| `crates/king-cuda/kernels/dflash.cu` | GEMV (int8/bf16, N <= 8 linhas, prologos RMS/convolucao/gancho, epilogos convolucao+residuo/SiLU), atencao, ingestao, seletor |
| `crates/king-cuda/kernels/dflash_tmphead.cu` | cabeca propria do drafter: `output.weight` Q6_K (inteiro ou lista curta, secao 12) + top-16 em duas passadas |
| `crates/king-model/tests/dflash.rs` + `tests/fixtures/dflash/` | teste de GPU contra a referencia (fixture de 532 KB, sem pesos) |
| `crates/king-model/examples/dflash_run.rs` | teacher-forcing sobre os ganchos gravados, `--trace` e `--bench` |
| `tools/dflash/hook.py`, `ref_run.py`, `compare.py`, `king_run.sh` | ganchos bf16 a partir dos dumps, referencia sobre eles, comparacao, rodada do King em todas as tarefas |

### 11.2 API

```rust
use king_model::dflash::{Config, Dflash, HookRing, TargetSide};
let cfg = Config::from_env().unwrap();         // KING_DFLASH2 (pasta dos pesos), KING_DFLASH2_W=int8|bf16, KING_DFLASH2_SEL=1|0
let ring = HookRing::new()?;                   // 40 MiB; o alvo escreve
let mut d = Dflash::load(&cfg, &s, &mut alvo, ring.ptr())?;   // alvo: impl TargetSide
// a cada passo, no stream do alvo:
d.observe(&s, p_ini, n_aceitas)?;              // posicoes aceitas cujo gancho o alvo ja escreveu
let ids = d.propose(&s, &mut alvo, ancora, pos, k, temp)?;   // ids das posicoes pos + 1 .. pos + k
d.truncate(&s, n_pos)?;                        // rollback: o contexto do drafter fica com as posicoes < n_pos
let custo = d.cost_ms();                       // ultimo propose + ultimo observe (eventos de GPU)
```

- **Contexto.** `propose(ancora, pos, k)` quer as posicoes `< pos` ingeridas; depois de um verify que aceita `a` dos `k`
  rascunhos, `observe(pos, a + 1)` e o proximo `propose` e com o token bonus em `pos + a + 1`. O drafter so le do anel
  as posicoes que o `observe` informa, entao o alvo pode escrever o gancho de toda coluna verificada sem se preocupar
  com as rejeitadas. Janela de 2048: o `observe` de um prefill longo so precisa das ultimas 2048 posicoes.
- **Stream.** Tudo no stream do chamador. A unica sincronizacao e a leitura dos ids no fim do `propose`, e uma a mais
  se mais de 63 `observe` de 8 posicoes ficarem sem `propose` no meio (o anel de parametros). As 5 camadas rodam num
  CUDA graph por k, capturado no primeiro `propose` desse k. Nao chamar `propose` com o stream em captura, nem rodar o
  drafter em paralelo ao alvo noutro stream: o S6 ja abortou com outro processo dividindo a GPU.
- **Amostrado.** Com `temp > 0` o caminho e amostrado de softmax(S / temp), e `last_dist()` da por slot os 16
  candidatos, a distribuicao q e o indice escolhido (para a regra de aceitacao).
- **`needs_hook()`** e sempre verdade: sem o anel escrito nao ha o que ingerir.

### 11.3 Como roda

- **Carga.** O safetensors e quantizado para int8 na carga: grupos de 128 colunas com escala f32, simetrico. Sai
  tambem em bf16. As duas formas sao re-arrumadas para que a lane L de um warp leia 16 B contiguos.
  - q/k/v ficam concatenadas.
  - gate/up ficam intercaladas: o epilogo faz silu * up dentro do warp.
  - Os K/V de contexto das 5 camadas formam uma matriz so, [5 x 512][2048], uma GEMV por ingestao.
  - O embedding do MASK (248077) e calculado uma vez.
- **`observe`.** Em pedacos de 8 posicoes, cada um assim:
  - GEMV do `fc` sobre o anel (bf16 para f32 no prologo);
  - GEMV dos K/V das 5 camadas (com o `hidden_norm` no prologo);
  - `kv_store`: k_norm + RoPE com o angulo em f64 como a referencia, f16 no anel com a posicao como tag. O `truncate` so
    invalida tags.
- **`propose`.**
  1. Linha da ancora pelo `TargetSide`, depois `prep` (bloco [ancora, MASK x k] e cos/sin).
  2. Grafo das 5 camadas, com 8 lancamentos por camada:
     - kernel_projection (RMS no prologo);
     - qkv, com a convolucao no prologo;
     - atencao em 65 x 2 blocos (64 splits de 32 posicoes de contexto + as chaves do bloco, causal) e a juncao;
     - o_proj, com a convolucao + residuo no epilogo;
     - kernel_projection do MLP;
     - gate/up, com convolucao no prologo e SiLU no epilogo;
     - down, com a convolucao + residuo no epilogo.
  3. Norma final, cabeca pelo `TargetSide`, `hidden_projection` do seletor e o reticulado + caminho num kernel.
  4. Uma copia de volta (ids, e q/candidatos se amostrado).

### 11.4 Validacao

- **Teste de GPU** (`cargo test --release -p king-model --test dflash`): uma ancora com 16 posicoes de contexto, k = 3,
  contra a referencia em f32.
  - bf16: h depois de cada camada com erro relativo de 8e-5 a 2,9e-4, hs 2,7e-4, ids iguais aos da referencia (e o
    top-1 da cabeca sem o seletor, que difere no slot 3: o seletor muda a escolha ali).
  - int8: 2,1e-3 a 1,4e-2, mesmos ids.
  - O grafo da os mesmos ids que o caminho direto.
- **Por camada numa ancora real** (c_novo, P = 1000, contexto de 1000 posicoes, `ref_run.py trace`): erro de h de
  4e-5 a 1,9e-4, hs 2e-4, K/V 2e-4, ids iguais.
- **Teacher-forcing em todas as tarefas.** 18.616 ancoras, k = 7, os ganchos em bf16 (o que o anel guarda). A
  referencia e o `ref_run.py run` em CPU f32 sobre os mesmos ganchos bf16. O AL dela e o do estudo (secao 4) onde as
  duas existem: o gancho em bf16 nao custa nada.
  - AL proc k3 / k7 (`compare.py`):

| tarefa | referencia | King bf16 | King int8 | King bf16 sem seletor | King int8 sem seletor |
|---|---|---|---|---|---|
| a_arquivo | 3,730 / 5,585 | 3,730 / 5,585 | 3,725 / 5,585 | 3,671 / 5,453 | 3,666 / 5,433 |
| b_edit (6 turnos) | 1,786 / 1,817 | 1,786 / 1,817 | 1,771 / 1,802 | 1,729 / 1,751 | 1,729 / 1,751 |
| c_novo | 3,060 / 4,154 | 3,060 / 4,154 | 3,063 / 4,148 | 3,035 / 3,999 | 3,032 / 4,020 |
| d_explica | 2,788 / 3,488 | 2,788 / 3,488 | 2,786 / 3,484 | 2,720 / 3,390 | 2,720 / 3,394 |
| e_agente (5 turnos) | 2,573 / 3,134 | 2,573 / 3,134 | 2,573 / 3,134 | 2,550 / 2,988 | 2,550 / 3,013 |
| f_renomeia | 3,702 / 5,757 | 3,702 / 5,757 | 3,708 / 5,757 | 3,637 / 5,541 | 3,637 / 5,504 |
| g_prosa | 1,751 / 1,795 | 1,751 / 1,795 | 1,752 / 1,798 | 1,683 / 1,719 | 1,683 / 1,717 |
| h_chat | 2,023 / 2,224 | 2,023 / 2,224 | 2,024 / 2,219 | 1,960 / 2,120 | 1,958 / 2,119 |

  - **bf16 contra a referencia.** De 99,90 a 100 % das ancoras com os 3 primeiros ids iguais, e AL identico em todas
    as tarefas.
  - **int8 contra a referencia.** De 95,3 a 99,6 % das ancoras e de 97,3 a 99,9 % dos ids. O AL do int8 fica a no
    maximo 0,015 do bf16 com o seletor e a 0,037 sem ele.

### 11.5 Tempo

Ambiente da medida: GPU limpa (~900 MiB do desktop), `dflash_run --bench 500` na ultima ancora de 2100 de c_novo
(P = 2261: a janela de 2048 cheia, o caso de regime). Por passo, como no laco: trunca 4, `observe(4)`, `propose(k)`. Tempos em ms, por
eventos de GPU. "drafter" e `observe` + prep + camadas + seletor, sem a cabeca. "cabeca" e a temporaria: norma final
+ `output.weight` inteiro + top-16.

| config | observe(4) | embed+prep | 5 camadas | seletor | **drafter** | cabeca | total |
|---|---|---|---|---|---|---|---|
| **int8, k = 3, seletor** | 0,113 | 0,041 | 0,732 | 0,023 | **0,91** | 0,756 | 1,67 |
| int8, k = 3, sem seletor | 0,111 | 0,044 | 0,733 | 0,008 | 0,90 | 0,756 | 1,65 |
| bf16, k = 3, seletor | 0,135 | 0,042 | 0,957 | 0,023 | 1,16 | 0,750 | 1,91 |
| int8, k = 1, seletor | 0,113 | 0,041 | 0,615 | 0,020 | 0,79 | 0,693 | 1,48 |
| int8, k = 5, seletor | 0,114 | 0,040 | 0,898 | 0,026 | 1,08 | 0,918 | 2,00 |
| int8, k = 7, seletor | 0,114 | 0,042 | 1,155 | 0,028 | 1,34 | 1,134 | 2,47 |

Com contexto raso (P = 361, 12 dos 64 splits da atencao com chaves) as camadas levam 0,697 ms em vez de 0,732.

- **Uma camada, int8, k = 3, em us (nsys, P = 361).**
  - Total por camada: 138,9 us, e 0,694 ms nas 5. Dentro do grafo o corpo leva 0,700 ms, entao os intervalos entre
    lancamentos sumiram.
  - Com a janela cheia a atencao sobe para ~24,5 us (pela diferenca das tabelas).
  - Por kernel:

  | kernel_projection | qkv | atencao | juncao | o_proj | kernel_projection MLP | gate/up | down |
  |---|---|---|---|---|---|---|---|
  | 8,3 | 14,5 | 17,5 | 5,8 | 11,0 | 8,3 | 47,9 | 25,6 |

  - Banda: sao 50,8 MB de pesos int8 + escalas por camada, ~41 % dos 884 GB/s.
- **`observe(4)`.** Os kernels levam 55 us: `fc` 37, K/V 13, `kv_store` 5. O resto sao 3 lancamentos e a copia de
  parametros, fora de grafo.
- **Cabeca temporaria.** 689 us para os 404,7 MiB do Q6_K (61 % da banda), mais 44 us de top-16. A lista curta da
  secao 12 leva a cabeca para 0,17 ms.
- **O que levou de 2,8 ms (k = 7, primeira versao) ao numero acima:**
  - **Acumuladores na memoria local.** A reducao transposta com `lane & s ? acc[i] : acc[i + s]` virava indexacao
    dinamica e punha um frame de 128 B na pilha de toda GEMV. Trocada por 32 somas de warp.
  - **Cabeca persistente.** Agora carrega x uma vez por bloco.
  - **Atencao.** Passou de 34 blocos (4 pedacos em serie, presos na leitura da smem) para 130: de 69 para 17,5 us.
    Os warps sem consulta saem cedo.
  - **CUDA graph** das camadas: -0,14 ms.
- **Tentado e descartado.**
  - **4 fatias de K por bloco** (2 no gate/up): tudo ficou 20 a 50 % mais lento. Mais blocos repetem o prologo
    (x, RMS, convolucao), e o kernel e preso a essa cadeia, nao a banda.
  - **Prefetch para o L2 do pedaco inteiro:** o gate/up foi de 48 para 55 us. O pedaco de todos os blocos residentes
    (10 MB) passa do L2 de 6 MB. Ficou so o primeiro span de cada warp.
- **Margem que sobra, para depois.** O piso de banda das camadas e ~0,3 ms. Os caminhos:
  - GEMV persistente, com o prologo uma vez por bloco;
  - kernel_projection fundida no epilogo da GEMV anterior;
  - atencao com K/V em f16 na smem ou mma.

### 11.6 VRAM (medida)

Em MiB:

| config | pesos | codebooks | KV do drafter | scratch | **drafter** | anel do gancho | total |
|---|---|---|---|---|---|---|---|
| int8 + seletor | 269,1 | 242,5 | 10,0 | 4,9 | **526,5** | 40,0 | 566,5 |
| int8 sem seletor | 268,5 | 0 | 10,0 | 4,9 | **283,4** | 40,0 | 323,4 |
| bf16 + seletor | 521,4 | 242,5 | 10,0 | 4,9 | **778,8** | 40,0 | 818,8 |

A secao 8 nao contava o anel do gancho, que e do alvo. A cabeca cheia (404,7 MiB + 7 MiB de logits) ficou so como
`KING_DFLASH2_HEAD=full`; o padrao e a lista curta da secao 12 (~94 MiB).

### 11.7 O que a fase 1 (branch `ke-spec`) precisa entregar ao drafter

1. **Anel do gancho.**
   - O alvo cria o `HookRing` (40 MiB, so com o drafter ligado) e passa `ring.ptr()` ao `Dflash::load`.
   - Em toda coluna que o verify processa, e no prefill nas ultimas min(2048, n) posicoes, o alvo escreve a saida do
     HC_MIX de atencao das camadas 20, 24, 28, 32 e 36, em bf16:
     - slot = posicao % 2048;
     - layout [slot][5][2048], camadas na ordem de `HOOK_LAYERS`.
   - Sao 20 KiB por coluna. Nao precisa apagar as colunas rejeitadas.
2. **`TargetSide` do alvo**, no lugar da `LocalTarget`:
   - **`embed_row(tok, dst)`.** A linha f32 [2048] do `token_embd`, sem escala, assincrona no stream. Se vier de uma
     area fixada no host, ela tem que valer ate a sincronizacao do fim do `propose`.
   - **`head_top16(x, n, ids, logits)`.**
     - Para n <= 7 linhas, **so** a matriz `output.weight`, sem o `output_norm` do alvo: x ja vem da norma final do
       drafter.
     - Devolve os 16 maiores logits crus por linha, em ordem decrescente, com empate para o menor id.
     - Com o seletor desligado e temp 0 so o argmax e usado. A cabeca pode por o argmax em `ids[r][0]` e
       `logits[r][0]` e -inf nos outros 15, e entao a triagem do alvo basta (hoje so o argmax). Com o seletor, sao os
       16 de verdade: ou a triagem e estendida, ou a cabeca cheia, ~0,5 ms no piso de banda para 3 linhas.
3. **Chamadas no laco**, todas no mesmo stream do alvo:
   - `observe(pos, a + 1)` depois de cada verify;
   - `propose(bonus, pos + a + 1, k)` para o proximo rascunho;
   - `truncate(n)` quando o contexto do alvo voltar para antes do que foi ingerido (troca de conversa, reuso parcial
     do cache);
   - um `observe` das ultimas 2048 posicoes depois de cada prefill (~0,1 ms por 8 posicoes, ~25 ms para 2048).
   - `cost_ms()` alimenta a escolha de k e de lookup x DFlash2 por passo.
4. **Configuracao recomendada.** k = 3, int8, seletor ligado so se o top-16 da cabeca sair barato. Sem ele o AL cai
   0,02-0,07 com k = 3 (tabela da 11.4), economiza 242,5 MiB, e a cabeca vira a triagem que o alvo ja tem.

### 11.8 Reproducao

```sh
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   # KING_DFLASH2 padrao: E:/models/Qwen4-35B-A3B-Dflash2
# ganchos bf16 a partir dos dumps da secao 10 (CPU) e a referencia sobre eles (CPU, ~15 min)
python tools/dflash/hook.py logs/dflash/dumps/<tarefa> logs/dflash/hooks/<tarefa>
python tools/dflash/ref_run.py run logs/dflash/hooks/<tarefa>/ logs/dflash/refbf/<tarefa>.npz --cache logs/dflash/cache
# teste de GPU e as rodadas do King (int8|bf16, seletor 1|0)
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh cargo test --release -p king-model --test dflash -- --nocapture
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/king_run.sh int8 1
python tools/dflash/compare.py logs/dflash/hooks/<tarefa>/ logs/dflash/king/bf16-sel1/<tarefa>.bin \
  logs/dflash/king/int8-sel1/<tarefa>.bin --ref logs/dflash/refbf/<tarefa>.npz --k 3
# tempo por etapa
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh target/release/examples/dflash_run \
  --hooks logs/dflash/hooks/c_novo-greedy_off --k 3 --w int8 --limit 200 --bench 500
```

## 12. Cabeca da lista curta

Branch `ke-head`, 2026-12-07. A cabeca propria do drafter (norma final + `output.weight` Q6_K + top-16) custava
0,75 ms por passo, quase tanto quanto as 5 camadas, e 417 MiB de VRAM. Agora ela le so as linhas de uma **lista curta**
de tokens frequentes mais as dos tokens que ja apareceram no contexto. O drafter so rascunha tokens que estao na
lista ou no contexto.

### 12.1 Como funciona

- **Lista estatica.** `crates/king-model/src/dflash/shortlist.bin` e um bitmap de 31 KB embutido no binario
  (`include_bytes!`). Contem os 49.152 tokens mais frequentes e os 276 especiais (ids >= 248044), 49.422 linhas no total.
  - A frequencia e a media de duas fontes, cada uma normalizada para soma 1:
    - um corpus de 6,84 M tokens: 1.546 arquivos de docs e codigo do King, do turboquant, do llama.cpp e de outros
      projetos locais, contados pelo `vocab_freq`;
    - os fluxos gerados pelo alvo nas 8 tarefas (`logs/dflash/seqs`).
- **Linhas quentes.** A cada `draft` o `spec_df` passa a `add_hot` os tokens novos do contexto (prompt e aceitos).
  - Os que estao fora da lista sao re-arrumados no host (Q6_K, 1680 B por linha) e copiados para o fim da cabeca.
  - Cabem 8.192 linhas quentes (`KING_DFLASH2_HOT`). Quando enchem, as quentes sao zeradas e entram so os tokens
    mais recentes.
  - Um `map` i32 por linha devolve o id real. O top-16 continua em ordem decrescente, com empate para o menor id.
- **Kernels.** `tmp_head_n*` sao os mesmos, so que sobre `rows` linhas em vez de 248.320. Mudou so o
  `tmp_topk_a`, que recebe o `map` (nulo na cabeca cheia), e o numero de grupos da segunda passada:
  `ceil(rows / 1024)` entre 32 e 256.
- **Variaveis de ambiente.**
  - `KING_DFLASH2_HEAD=full` volta a cabeca cheia.
  - `KING_DFLASH2_LIST=<bitmap>` troca a lista.
  - `KING_DFLASH2_HOT=<n>` muda o numero de linhas quentes; 0 desliga.
- **O alvo nao muda.** A cabeca e do drafter. O alvo, o S6 e a triagem nao foram tocados, e os ids greedy sairam
  identicos ao T = 1 em todas as rodadas `--spec` abaixo.

### 12.2 Tempo e VRAM

Medido com `dflash_run --bench 500` na ultima ancora de c_novo, int8, k = 3, sem seletor (P = 2261). Tempos em ms. As
5 camadas levam 0,70-0,73 ms em todas as linhas.

| cabeca | norma + cabeca + top-16 | propose | propose + observe | VRAM da cabeca |
|---|---|---|---|---|
| cheia (248.320 linhas) | 0,754-0,760 | 1,539-1,552 | 1,657-1,666 | 404,7 MiB |
| lista 32.768 | 0,128 | 0,874 | 0,989 | ~67 MiB |
| **lista 49.152 (padrao)** | **0,172** | **0,936** | **1,046** | **~94 MiB** |
| lista 65.536 | 0,226 | 0,990 | 1,111 | ~120 MiB |

- A VRAM conta 8.192 linhas quentes, o `map` e os logits.
- Na carga do `king --spec` o DFlash2 caiu de **772 para 460 MiB (-312 MiB)**.

### 12.3 Aceitacao

**Teacher-forcing.** `dflash_run` sobre os ganchos de `logs/dflash2/hooks`, int8 sem seletor, AL proc k3 / k7. Para nao
medir a lista sobre o proprio conjunto de teste, a coluna "lista" usa uma lista feita **so do corpus**
(`list-clean`, 49.428 ids). Nenhum fluxo de avaliacao entra nela; os tokens deles chegam pelas linhas quentes.

| tarefa | cheia | lista |
|---|---|---|
| a_arquivo | 3,666 / 5,433 | 3,671 / 5,443 |
| b_edit | 1,729 / 1,751 | 1,722 / 1,744 |
| c_novo | 3,032 / 4,020 | 3,029 / 3,999 |
| d_explica | 2,720 / 3,394 | 2,715 / 3,382 |
| e_agente | 2,550 / 3,013 | 2,559 / 3,025 |
| f_renomeia | 3,637 / 5,504 | 3,637 / 5,504 |
| g_prosa | 1,683 / 1,717 | 1,664 / 1,696 |
| h_chat | 1,958 / 2,119 | 1,940 / 2,102 |

- **Codigo.** As tarefas de codigo ficam entre -0,4 % e +0,3 %.
- **Prosa e chat.** Perdem ~1 %. O corpus quase nao tem portugues corrido, e no BPE do Qwen as palavras em
  portugues ficam nos ids 150k-240k.
- **Cabeca cheia.** Da o AL exato das rodadas int8-sel0 anteriores (11.4).

**Online.** `king --spec` com `KING_SPEC_SRC=dflash KING_SPEC_DFORCE=1`, so o DFlash2, sem politica.
- deep-*: KV q4_0, ctx 32768, prompt ~29k, -n 300.
- new: ctx 4096, -n 400.
- Duas rodadas intercaladas por cabeca, GPU limpa.

| workload | cabeca | aceitos | tok/passo | t/s (x T = 1) | custo do rascunho |
|---|---|---|---|---|---|
| deep-new | cheia | 187/338 (55 %) | 2,65 | 180,8 / 181,1 (0,99x) | 1,59 / 1,58 ms |
| deep-new | lista | 187/338 (55 %) | 2,65 | **189,0 / 187,9 (1,03x)** | **1,04 / 1,05 ms** |
| deep-explain | cheia | 175/373 (47 %) | 2,40 | 162,8 / 162,6 (0,89x) | 1,60 / 1,58 ms |
| deep-explain | lista | 175/373 (47 %) | 2,40 | **169,2 / 169,8 (0,92x)** | **1,03 / 1,04 ms** |
| new | cheia | 257/426 (60 %) | 2,81 | 221,3 / 221,1 (1,07-1,10x) | 1,57 ms |
| new | lista | 258/423 (61 %) | 2,83 | **234,6 / 234,9 (1,13x)** | **1,00-1,02 ms** |

- **Aceitacao.** Identica nos dois deep, e uma a mais em new.
- **Velocidade.** O rascunho fica 0,55 ms mais barato e a velocidade sobe 4-6 %.
- **deep-explain.** Continua abaixo do T = 1 com o DFlash2 forcado, como antes. Isso fica a cargo da politica, nao
  da cabeca.

**Com a politica padrao.** `KING_SPEC_SRC=both`, sem `DFORCE`; uma rodada por cabeca.

| workload | cabeca | passos dflash2 (aceitos/rascunhados) | t/s especulativo (x T = 1) | custo medio do rascunho |
|---|---|---|---|---|
| deep-new | cheia / lista | 2 (1/6) / 2 (1/6) | 186,2 (1,02x) / 188,0 (1,02x) | 1,42 / 1,32 ms |
| deep-explain | cheia / lista | 2 (2/5) / 2 (2/5) | 172,4 (0,94x) / 173,7 (0,94x) | 1,43 / 1,33 ms |
| deep-edit | cheia / lista | 2 (2/6) / 2 (2/6) | 341,6 (1,86x) / 343,0 (1,86x) | 1,43 / 1,34 ms |
| new | cheia / lista | 69 (141/197) / 66 (143/197) | 218,5 (1,06x) / 217,5 (1,14x) | 1,57 / 1,20 ms |

- **deep.** A politica quase nao usa o DFlash2 no contexto fundo (2 passos), entao a cabeca so muda o custo das
  sombras.
- **new.** A aceitacao fica igual (72-73 %). O T = 1 da rodada da lista saiu 7 % mais lento (190,7 contra 206,4
  t/s), entao o 1,14x nao e comparavel com o 1,06x. O tempo especulativo absoluto e o mesmo (1,839 contra 1,831 s).
  As rodadas DFORCE acima sao a medida limpa da cabeca.
- **Custo medio.** E a media que o `spec` imprime, sobre rascunhos e sombras, com o k que a politica escolheu. Nao e
  diretamente comparavel com a coluna das rodadas DFORCE, mas a reducao (0,10 ms no fundo, 0,37 ms em new) e da
  cabeca.

### 12.4 Descartado

- **Triagem do alvo** (`forward/fast/s6/head.rs`). Os planos de 4 + 1 bits cobrem o vocabulario inteiro (337 MiB).
  - So ler o plano de 4 bits (290 MB) ja custa ~0,35 ms, acima da meta de 0,2 ms.
  - Ela e fundida no kernel cooperativo do S6, que nao tem entrada para um x de fora com n <= 7 linhas.
  - Reusar exigiria mexer no caminho do alvo para ganhar menos que a lista.
- **Lista pelos menores ids.** Usar os ids BPE < N como lista perde AL logo de saida: c_novo k3 cai de 3,032 para
  2,929 com 32k. A ordem dos ids nao e a da frequencia.
- **Lista so dos fluxos.** Feita deixando uma tarefa de fora, perde ~1 % ja em codigo com 65k. O corpus generaliza
  melhor.
- **32k e 65k.** Com 32k a cabeca leva 0,128 ms, mas perde um pouco mais em prosa. Com 65k leva 0,226 ms, acima da
  meta. 49k fica no meio.

### 12.5 Seletor e interface para a politica

- **Seletor.** O top-16 agora e o top-16 *dentro da lista + contexto*.
  - O seletor esta desligado no `spec_df`, entao isso so importa se ele voltar.
  - Se voltar, os candidatos ficam restritos as mesmas linhas.
  - O AL com o seletor (11.4) foi medido com a cabeca cheia: `KING_DFLASH2_HEAD=full` para comparar.
- **`Dflash::last_head()`.** Devolve, para cada slot do ultimo `propose`, `([u32; 16], [f32; 16])`: os 16
  candidatos da cabeca e seus logits crus, em ordem decrescente.
  - O `propose` ja copia isso de volta (1,6 KB por passo, dentro da copia que ja existia), sem sincronizacao extra.
  - Com o seletor desligado e temp 0, o id proposto e `ids[0]`.
  - A margem `l[0] - l[1]`, ou o softmax sobre os 16, servem de confianca do drafter para escolher k. Os logits fora da
    lista nao estao la: a margem e dentro da lista.

### 12.6 Reproducao

```sh
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2
L="KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh"
# lista: contagem do corpus (CPU; files.txt = um caminho por linha) e o bitmap
target/release/examples/vocab_freq --out corpus.u64 files.txt
python tools/dflash/shortlist.py build --n 49152 --corpus corpus.u64 --seqs logs/dflash/seqs \
  --out crates/king-model/src/dflash/shortlist.bin
python tools/dflash/shortlist.py eval --n 32768,49152,65536 --corpus corpus.u64 --seqs logs/dflash/seqs \
  --king logs/dflash2/king/int8-sel0 --hooks logs/dflash2/hooks          # AL offline, uma tarefa de fora
# teste de GPU (cabeca cheia x lista curta, ids e logits iguais bit a bit)
env $L cargo test --release -p king-model --test dflash -- --nocapture --test-threads 1
# tempo por etapa
env $L target/release/examples/dflash_run --hooks logs/dflash2/hooks/c_novo-greedy_off --k 3 --w int8 --sel 0 \
  --limit 2100 --bench 500 --head full|list
# teacher-forcing (--out .bin para o compare.py / report.py); KING_DFLASH2_LIST=list-clean.bin para a lista sem fluxos
env $L target/release/examples/dflash_run --hooks logs/dflash2/hooks/<tarefa> --k 7 --w int8 --sel 0 --head list \
  --out <tarefa>.bin
# online: so o DFlash2 (DFORCE=1) e com a politica (SRC=both)
KING_SPEC_SRC=dflash KING_SPEC_DFORCE=1 KING_DFLASH2_HEAD=full|list env $L target/release/examples/king \
  --kv q4_0 -n 300 --ctx 32768 --spec --prompt logs/vt2/prompts/deep-new.txt
```
