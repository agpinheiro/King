# MTP no King Engine — plano (2026-12-06)

Plano, não implementação. Nenhuma medida de GPU foi feita para escrevê-lo: os números marcados **medido** vêm do
`PLAN.md` (F6, `ke-mtp`), do README, dos dumps do `golden/` (CPU) e do GGUF; o resto é **estimativa** e diz de onde vem.

## 0. Onde estamos e o que muda

O MTP já foi tentado duas vezes e parado:

- **F6 (graph):** verificação T=1/2/3 em 6,6 / 8,9 / 11,9 ms, rascunho de 1,4–1,5 ms por token, ganho real 1,0–1,15× em
  prosa difícil e 1,1–1,5× em texto fácil sobre o graph. Código removido.
- **`ke-mtp` (King Engine, protótipo revertido em `53b716e`):** linhas, cabeça e top-k com T colunas; HC, colunas Q8_0,
  GDN, atenção e PLE com uma coluna só (um **piso**). Medido: T=1 5,31, **T=2 7,05, T=3 8,44 ms** contra 5,07 do King
  Engine puro. Os experts pagaram exatamente T×: gate/up 724 → 1523 → 2435 µs, down 364 → 712 → 1037 µs.

O protótipo forçava experts **distintos** por coluna (`(id + 37j) & 255`), ou seja, sobreposição zero. Isso é o pior
caso, e não é o que o modelo faz. Medido agora nos dumps do llama.cpp (`golden/ref64/step_prompt`, 54 pares de tokens
consecutivos × 39 camadas; `golden/dec8`, 7 passos de decode × 40 camadas, 280 pares):

| | união dos top-8 de tokens consecutivos | experts a mais por camada |
|---|---|---|
| T=2, prompt (ref64) | **12,17** (mín 8, máx 16) | 4,2 (não 8) |
| T=2, decode (dec8) | **12,32** | 4,3 |
| T=3, prompt / decode | **15,5 / 15,8** | 7,5–7,8 (não 16) |
| T=2, sorteio uniforme | 15,75 | — |

Tokens vizinhos repetem ~3,7 dos 8 experts (46 %). O plano novo se apoia em três mudanças:

1. **Experts pela união, com fatias balanceadas:** cada expert da união é lido uma vez e calcula as colunas que o
   escolheram. O custo extra dos experts em T=2 cai de 8 para ~4,3 experts por camada.
2. **Rollback do GDN por replay** (como o `rs_replay` do llama.cpp): nenhum retrato de estado e nenhum byte de estado a
   mais por passo.
3. **Rascunho fundido no mesmo lançamento**, com o accept no device e, depois, cabeça de vocabulário reduzido para o
   rascunho. O rascunho cai de 1,4 ms para ~0,7 ms (cabeça inteira) ou ~0,3 ms (reduzida).

Resultado esperado (§6): **n=1 greedy ~1,1–1,25× (central ~1,15×)** em contexto curto, até ~1,3× em texto fácil. É menos
que os 1,30–1,35× do llama.cpp, e o motivo é estrutural: o passo de 1 token do llama.cpp tem muito custo fixo (~9 ms, 37 %
da banda), que a verificação amortiza. O do King já está em 5 ms e 62 %, e o que sobra cresce com o número de experts
distintos.

---------------------------------------------------------------------------------------------------

## 1. O que é a camada MTP

### 1.1 Tensores do `blk.40` (dump do GGUF com `gguf-py`, shard 1 do `UD-IQ4_XS`)

Shapes em ordem ggml `[entrada, saída(, experts)]`.

| tensor | shape | tipo | MiB |
|---|---|---|---|
| `nextn.eh_proj` | [4096, 2048] | Q5_K | 5,50 |
| `nextn.enorm` / `nextn.hnorm` | [2048] / [8192] | F32 | 0,04 |
| `nextn.hc_head_norm` / `hc_head_down` / `hc_head_up` | [8192] / [8192, 256] / [256, 8192] | F32 / Q5_K / Q5_K | 2,78 |
| `hc_attn_norm`, `hc_attn_down_inject`, `hc_attn_up` | [8192], [8192, 260], [256, 8192] | F32, Q5_K, Q5_K | 2,80 |
| `hc_ffn_norm`, `hc_ffn_down_inject`, `hc_ffn_up` | idem | idem | 2,80 |
| `attn_q` (16 cabeças × (256 q + 256 gate)) | [2048, 8192] | Q5_K | 11,00 |
| `attn_k` / `attn_v` | [2048, 512] | Q5_K | 0,69 + 0,69 |
| `attn_q_norm` / `attn_k_norm` | [256] | F32 | — |
| `attn_output` | [4096, 2048] | Q5_K | 5,50 |
| `indexer.q_proj` / `indexer.k_proj` | [2048, 512] / [2048, 128] | BF16 | 2,00 + 0,50 |
| `indexer.q_norm` / `k_norm` | [128] | F32 | — |
| `ffn_gate_inp` (router) | [2048, 256] | F32 | 2,00 |
| `ffn_gate_inp_shexp` | [2048] | F32 | 0,01 |
| `ffn_{gate,up}_shexp` / `ffn_down_shexp` | [2048, 512] / [512, 2048] | Q5_K | 3 × 0,69 |
| `ffn_gate_exps` / `ffn_up_exps` | [2048, 512, 256] | **Q5_K** | 176 + 176 |
| `ffn_down_exps` | [512, 2048, 256] | **Q5_K** | 176 |
| **total do `blk.40`** | 30 tensores | | **566,4** |

Diferenças para o tronco: tudo em Q5_K, incluindo os experts (no tronco: gate/up IQ4_XS, down Q4_K, densos Q8_0). Não
tem tensores de GDN nem de PLE.

### 1.2 Forward (`src/models/qwen4exp.cpp`, `graph_mtp`, linhas 590–679; detalhes em `docs/qwen4exp-forward.md` §6)

Entrada na posição MTP q: `h = R` do **tronco** na posição q−1, o resíduo de 4 streams `[2048, 4]` depois da camada 39 e
**antes** do HC_MIX da cabeça. Ou seja, antes da "norm final", porque o HC_MIX da cabeça é a norm final. Entra também o
token `x_q`. A saída prevê o token em q+1.

```
hn  = rms_norm por stream(h) * nextn.hnorm                 # [2048, 4]
en  = rms_norm(token_embd[x_q]) * nextn.enorm, repetido nos 4 streams
R   = eh_proj @ concat(en ; hn) por stream                 # 4 GEMV 4096 -> 2048 sobre o mesmo peso
camada il=40 comum: HC_MIX(attn) -> ATENÇÃO CHEIA com QSA (KV e cache do indexer próprios, compress_ratio 4)
                    -> HC_COMBINE -> HC_MIX(ffn) -> MoE 256/top-8 + shared expert -> HC_COMBINE
h_mtp = R                                                  # vira o h do próximo passo de rascunho (profundidade 2)
c = HC_MIX(R, nextn.hc_head_*) ; logits = output.weight @ c
```

- **Compartilha com o alvo:** `token_embd` (Q5_K) e `output.weight` (Q6_K, 397,9 MiB). Não compartilha PLE (não tem PLE)
  nem estado recorrente.
- **Cache próprio:** K/V de uma camada de atenção (2 cabeças kv × 256, igual a uma camada do tronco: ~0,56 KiB/posição em
  q4_0, 2 KiB em f16) mais a cache do indexer, `[k_raw | pooled]` de 128. No llama.cpp isso fica num contexto separado
  só com o `blk.40` (`llama-model.cpp:3461`: atenção e indexer para `il >= n_layer`, nenhuma camada recorrente).
- **Arquivo `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2 GB):** modelo de rascunho avulso da Unsloth (`general.size_label =
  256x1.1B`, mesmos hparams `qwen4exp`, `block_count = 41`). Tem só o `blk.40` **em Q8_0** (experts 3 × 272 MiB, densos
  Q8_0, total 862 MiB) mais um `token_embd` e um `output` próprios, também em Q8_0 (515 MiB cada). Não tem tronco nem PLE.
  O llama.cpp carrega esse arquivo com `-md` junto de `--spec-type draft-mtp` (`common/speculative.cpp:3258`). É a mesma
  camada nextn do GGUF principal, com quantização mais fina. Serve para um GGUF principal sem nextn, ou para um rascunho
  mais preciso ao custo de VRAM. Para o King, a opção útil seria tirar dele só os tensores `blk.40` (862 MiB contra 566)
  e manter a cabeça Q6_K do alvo.

### 1.3 Como o llama.cpp encadeia (`common/speculative.cpp:1925–2420`, `common_speculative_impl_draft_mtp`)

- **`process()` (catch-up):** a cada lote do alvo (prompt ou verificação), roda o MTP sobre **todos** os tokens do lote,
  com o par `(h_{p}, x_{p+1})` na posição MTP p+1. O primeiro token do lote usa o `pending_h` guardado do lote anterior.
  Assim o KV do MTP cobre todas as posições, sempre com o h **do alvo**.
- **`draft()`:** começa de `(id_last, pending_h)` em `pos0`. O sampler do rascunho é top-k 10; com `p_min`, para quando
  `p(top1) < p_min`; sem `probabilistic` o token é o argmax. O passo seguinte usa `(token rascunhado, h_mtp)` em
  `pos0 + i + 1`, com o h **do próprio MTP**.
- **`accept(n)`:** `pending_h` = linha `n` do h da verificação.
- **Alvo:** o lote de verificação é `[id_last, d1, …, dn]`. O rollback do GDN é o `rs_replay` (§3).

Por passo de n=2, o llama.cpp roda o MTP três vezes: catch-up de 3 tokens mais 2 passos de rascunho de 1 token. No King
o catch-up quase some (§4).

---------------------------------------------------------------------------------------------------

## 2. Verificação no King

### Opções

| | custo estimado de verificar T=2 | veredito |
|---|---|---|
| **(a) King Engine com T colunas** (um lançamento, pesos lidos uma vez) | **6,4–7,1 ms** (central 6,7) | **recomendado** |
| (b) caminho de prefill (MMQ, `pf_fa`, experts por expert) com T=2–3 | ≥ 8,9 ms | descartado |
| (c) outros | — | ver abaixo |

**(b)** é uma sequência de centenas de kernels por camada (MMQ com tiles de ≥ 8–16 colunas, split-K, workspace de 203
MiB em T=512, agrupamento de experts). Em T=2 a conta é desprezível e sobra o custo fixo por kernel, o mesmo regime do
graph. A medida mais próxima é a verificação do graph no F6: **8,9 ms em T=2 e 11,9 em T=3**. Não chega perto de (a).

**(c)** A mesma verificação de (a) aceita rascunhos que não vêm do MTP. **Prompt lookup / n-gram** (o `ngram-simple` do
llama.cpp) custa ~0 para rascunhar e acerta muito em edição de código e em saída que repete o contexto, o caso do Claude
Code apontado para o `king-server`. Vale como entrega intermediária: sai assim que a fase 1 existir.

### O que muda no S6 com T colunas (a)

T = 1 + n é pequeno (2 ou 3). Cada componente:

| componente | T=1 hoje | com T colunas |
|---|---|---|
| embedding + PLE (host) | 1 hash + 16 linhas | T hashes (o rascunho entra no histórico do n-gram); +~60 µs quente por token a mais |
| HC_MIX / HC_COMBINE (×81) | latência pura (~0,9 ms de janelas) | mesma cadeia, conta ×T: rms, hc_down por colunas Q8_0 (peso lido 1×, T produtos), hc_up por linhas, gating |
| linhas densas (qkvz, q/k/v, router F32, cabeça Q6_K) | — | `rows<…, NC>` (já prototipado): acumulador por coluna, peso lido 1×. Medido: q/k +217 µs, v/z +25, router +35, cabeça −3 (T=2) |
| colunas Q8_0 (ssm_out, attn_output, hc_down, down do shared) | — | mesmo esquema das linhas, T produtos por tile |
| **GDN** | estado 2 MiB/camada lido + escrito | replay dos pendentes do passo anterior e depois as T colunas **em sequência** com o estado no SM (§3); conv por anel indexado pela posição |
| **atenção (< 2048)** | escreve K/V, densa | escreve as T posições **antes** de qualquer coluna ler (uma espera a mais); a coluna j vê as células ≤ P+j; RoPE e Hadamard por coluna |
| **atenção longa (`s6_run_long`) + QSA** | flash-decoding, 32 SMs por cabeça kv | q, scores e radix select **por coluna** (hoje redundantes em cada SM → ×T); pools fechados por uma coluna anterior precisam entrar no score das seguintes (mais uma espera) |
| indexer < 2048 (`s6_idx`, `s6_idx_pool`) | 2 lançamentos pequenos | T colunas, pool fechado por qualquer coluna |
| **MoE** | 8 experts × 8 SMs (64 dims cada) | **união** U dos T top-8 (U ≈ 12,3 em T=2); fatias de 32 dims balanceadas entre os SMs; cada fatia calcula o gate/up das colunas que escolheram o expert (dequant 1×) e o down por colunas, no lugar, num Z por coluna |
| shared expert (16 aux) | — | T colunas, peso lido 1× |
| cabeça | 62.080 tiles em todos os SMs | T colunas; argmax por coluna no device |
| accept | — | greedy no device: `a` = prefixo de rascunhos iguais ao argmax |

**Bit a bit é obrigatório, e dá para garantir por construção.** Toda coluna faz a mesma conta, na mesma ordem, que o
passo de 1 token na mesma posição. As reduções entre SMs são `red` em ponto fixo (independem da ordem). Três cuidados:

1. **Unidade de ponto fixo dos experts.** Se T=2 reparte as fatias de outro jeito (32 dims em vez de 64), as somas
   parciais em float mudam antes do `fx()` e o resultado sai diferente do T=1. Regra: a unidade convertida para ponto fixo
   é fixa (por exemplo, uma `red` por (expert, fatia de 32, linha de saída)) **também em T=1**. O SM que a calcula pode
   variar, a unidade não. Isso muda o arredondamento do decode puro de hoje, então pede o portão de PPL de novo, como
   quando o `nsm` virou parâmetro.
2. **x em int8 por coluna:** escala por sub-bloco de 32 de cada coluna, igual ao T=1.
3. **QSA acima de 2048:** a coluna j' precisa ver o pool fechado pela coluna j < j', com o mesmo `pooled` que o passo
   T=1 teria escrito.

Portão da fase 1: logits de cada coluna **idênticos byte a byte** (memcmp) aos do decode de 1 token na mesma posição.

### Custo estimado de V(T) (contexto curto)

Base T=1: 5,0 ms (4,90 a 5,07 nas medidas recentes).

| item | T=2 | T=3 | fonte |
|---|---|---|---|
| linhas densas e cabeça | +0,27 | +0,47 | **medido** (protótipo) |
| experts: união 12,3 / 15,6, fatias balanceadas | +0,65–0,90 | +1,3–1,6 | medido +1,15 / +2,38 para 8 / 16 distintos, escalado pela união medida; +5–10 % de conta das colunas que compartilham expert; +10–20 % de desequilíbrio |
| HC (janelas, conta ×T) | +0,2–0,4 | +0,4–0,8 | estimativa: as janelas de ~0,9 ms são latência; a conta é a parte menor |
| colunas Q8_0, GDN (replay + T tokens), atenção curta | +0,15–0,3 | +0,3–0,5 | estimativa |
| PLE da 2ª/3ª coluna, indexer curto, argmax T, host | +0,1–0,15 | +0,15–0,2 | estimativa |
| **V(T)** | **6,4–7,1 (central 6,7)** | **7,6–8,8 (central 8,1)** | |
| V(T)/V(1) | 1,28–1,42 | 1,52–1,76 | (protótipo sem a união: T=2 ≥ 7,05 só de piso) |

Nota: o T=1 do protótipo saiu 0,24 ms mais lento que o puro (5,31 contra 5,07). A versão T=1 tem de continuar com SASS
idêntico ao de hoje, como foi feito no QSA, com instâncias de template separadas (`s6_run`, `s6_run2`, `s6_run3`).

---------------------------------------------------------------------------------------------------

## 3. Rollback na rejeição

Estado por sequência (de `docs/qwen4exp-forward.md` §7 e do `s6.cu`):

| estado | tamanho | hoje no S6 | rejeição |
|---|---|---|---|
| KV das 10 camadas + MTP | ~5,6 KiB/pos (q4_0) | célula = posição | nada: a célula rejeitada é sobrescrita depois |
| indexer QSA (`k_raw` em anel de 4, `pooled`) | 640 B/pos | anel por `pos & 3`, pool escrito quando `pos & 3 == 3` | nada, se o pool é sempre recalculado pelo token real que o fecha (conferir) |
| **GDN S** | 30 × 32 × 128 × 128 × 4 B = **60 MiB** | no lugar (`st`) | precisa de tratamento |
| **GDN conv** | 30 × 3 × 8192 × 4 B = **2,8 MiB** | registrador de deslocamento (`csp[ch*3+k]`) | precisa de tratamento |
| **PLE conv** (il=1) | 9 × 8192 × 4 B = **288 KiB** | deslocamento (`phist`, `s6.cu:611–638`) | precisa de tratamento |
| `tokens` (host, hash da PLE) | — | `Vec` | truncar |
| h do MTP (`pending_h`) | 8192 f32 | — | escolher a coluna `a` |

Como o llama.cpp faz para esta arquitetura: **`rs_replay`** (`src/llama-context.cpp:192`, `llama-memory-recurrent.cpp`),
ligado para `QWEN4EXP`. Guarda **um** estado (o de antes do lote pendente) e as entradas de GDN dos tokens pendentes
(`spk` k [128 × 16], `spv` v [128 × 32], `spgb` gate e beta [32 × 2]). A conv e a PLE ganham `window + n_pend` colunas de
histórico. O lote seguinte **repete os tokens aceitos** do pendente sobre o estado guardado e depois processa os novos.
Não há retrato do estado.

Opções para o King:

| | bytes extras por passo | memória | conta extra | complexidade |
|---|---|---|---|---|
| A. retrato antes da verificação | 2 × 63 MiB (copiar e, na rejeição, restaurar) | 63 MiB | — | **não serve sozinho**: rejeitar d1 quer o estado *depois* de x_P, e não o de antes do passo |
| B. gravar o estado depois de cada coluna (pingue-pongue) | +60 MiB de escrita por coluna extra (~70 µs em T=2, ~140 µs em T=3, ~1,5–2 % do passo) | T × 60 MiB | — | baixa: escolher o buffer vira um índice |
| **C. replay (como o llama.cpp)** | ~0 (pendentes: (2048 + 4096 + 64) × 4 B = 24 KiB por token por camada → 2,2 MiB para 30 camadas × 3) | 63 MiB + 2,2 MiB | ≤ T atualizações delta por camada no começo do passo seguinte (~0,13 MFLOP por SM por camada, desprezível) | média |

**Recomendado: C para o S do GDN**, com B como fallback se o replay complicar o S6. Detalhes:

- No passo k, cada SM dono de uma fatia do GDN lê S comprometido, repete os `1 + a_{k−1}` tokens pendentes aceitos (com o
  k, v, g e beta guardados, a mesma conta de antes), processa as T colunas novas (as saídas saem do estado em evolução no
  SM), grava como pendentes as entradas das T colunas e grava S **depois do replay** como o novo comprometido. A escrita
  de S continua uma por passo.
- `a_{k−1}` fica em memória do device, escrito pelo accept do passo anterior. Nenhuma ida ao host entre passos.
- **Conv do GDN e da PLE:** trocar o deslocamento por **anéis indexados pela posição** (conv: 8 entradas por canal, 7,5
  MiB nas 30 camadas; PLE: 16 entradas, 512 KiB). A coluna na posição p lê p−1, p−2, p−3 (PLE: p−3, p−6, p−9) e grava p.
  A entrada de uma posição rejeitada é sobrescrita pelo token real antes de qualquer leitura posterior. Rollback de
  graça e bit a bit.
- **Cache de prompt do servidor:** o retrato guarda o estado *comprometido*. Antes de salvar, dobrar os pendentes aceitos
  num lançamento de "commit" (só o replay), ou salvar S comprometido, os pendentes e `a`. Também entram o KV e o indexer
  do MTP e o `pending_h`.

---------------------------------------------------------------------------------------------------

## 4. Custo do rascunho

Bytes por token de rascunho (do dump do §1.1):

| parte | MiB |
|---|---|
| eh_proj (lido 1×, 4 colunas) | 5,5 |
| HC attn + HC ffn + HC head | 8,3 |
| atenção q/k/v/o | 17,9 |
| indexer q/k (BF16) | 2,5 |
| router F32 + shared | 4,1 |
| 8 experts Q5_K (3 × 0,69 cada) | 16,5 |
| **camada** | **54,7** |
| `output.weight` Q6_K (vocabulário inteiro) | **397,9** |

- **Camada:** 54,7 MiB dão ~0,06 ms a 884 GB/s, mas uma camada no S6 é dominada pela cadeia de dependências: ~0,11 ms
  por camada do tronco hoje ((5,0 − 0,52 da cabeça) / 40). Com o eh_proj na frente: **~0,15–0,2 ms**.
- **Cabeça:** **0,52 ms medidos** (perfil S6, T=1). É quase todo o custo do rascunho.
- **Catch-up:** quando d1 é aceito, a célula P+1 do KV do MTP precisa do par `(h_P, d1)`. Só são necessários
  eh_proj, HC_MIX attn, k/v e indexer-k (~10 MiB): ~0,02 ms. Quando d1 é rejeitado, o próprio passo de rascunho grava
  P+1. Os dois cabem no mesmo lançamento.
- **Total, n=1:** **D ≈ 0,70–0,75 ms com a cabeça inteira**, contra 1,4–1,5 ms do rascunho sobre o graph no F6.

**Fundir no mesmo lançamento:** sim, como uma 41ª "camada" depois da cabeça do alvo: tronco (T colunas) → cabeça (T
colunas) → argmax por coluna (redução `atomicMax` de (valor, id) entre os SMs, poucos µs) → accept no device → gather do
`token_embd` do token aceito → camada 40 → cabeça → argmax → rascunho. O host recebe `[tokens emitidos, a, rascunho]`.
A cabeça do rascunho não dá para fundir com a do alvo: a entrada do MTP depende do argmax do alvo.

**Cabeça reduzida para o rascunho (FR-Spec / EAGLE-3):** o rascunho greedy só precisa do argmax. Restringir a cabeça do
rascunho aos ~32k tokens mais frequentes lê 52 MiB em vez de 398 (−0,45 ms). O token rascunhado sempre está no
subconjunto, e a verificação continua com o vocabulário inteiro, então a saída não muda; só a aceitação pode cair. Com
isso **D ≈ 0,25–0,3 ms**. Pede uma lista de frequência (de que corpus? português, código e chat do usuário) e uma medida
de aceitação com e sem a redução.

**PLE do token rascunhado:** o host faz o hash e lê as 16 linhas antes do lançamento seguinte (~60 µs com a página
quente, ~300 µs fria, como hoje por token). Fica no caminho crítico uma vez por passo, para o rascunho. Mitigação, se
pesar: prefetch das linhas dos 2–3 melhores candidatos do MTP.

---------------------------------------------------------------------------------------------------

## 5. Sampling e aceitação

- **Greedy (CLI, temperatura 0):** o accept roda no device: `a = max{i : d_1..d_i == argmax das colunas 0..i−1}`, os
  tokens emitidos são `argmax_0..argmax_a`, e o rascunho do passo seguinte sai do mesmo lançamento.
  **Saída idêntica ao greedy normal**, por construção, se as colunas forem bit a bit (§2).
- **Temperatura > 0 (`king-server`, sampling no host): sample-and-match**, o que o llama.cpp faz com rascunho greedy
  (`p_min = 0`, sem `probabilistic`). Na coluna j, o host amostra `y_j` dos logits do alvo com o sampler de sempre
  (penalidade → temperatura → top-k → min-p → top-p). Se `y_j == d_{j+1}`, aceita e segue; senão emite `y_j` e para.
  Com rascunho determinístico (q one-hot) isso é **exatamente** a amostragem especulativa ótima. A aceitação na coluna é
  `p_T(d)`, e a rejeição amostra de `p` sem `d` renormalizada, que é o resíduo `max(p − q, 0)`. Melhor ainda: como cada
  token emitido consome **um** sorteio do `Rng`, na mesma ordem, **com a mesma semente a saída com MTP é idêntica à sem
  MTP**, desde que os logits sejam bit a bit. Isso vira o portão de teste do servidor.
- **Aceitação × temperatura:** no greedy a aceitação é `1[argmax = d]`; com temperatura ela vira `E[p_T(d)]`, que cai nos
  tokens incertos. Estimativa (literatura de EAGLE/Medusa, não medido aqui): −5 a −15 pontos com T = 0,8–1,0. O `min_p
  0,05` e o top-k 40 do padrão cortam a cauda e ajudam. Os padrões do GGUF (temp 1,0, top-k 20, top-p 0,95) ficam no
  meio.
- **Rascunho probabilístico** (amostrar d de q e aceitar com `min(1, p/q)`): exige a softmax inteira do MTP e
  amostragem do resíduo. Ganho pequeno em n=1. Fora do plano inicial.
- **Custo no host:** hoje o servidor copia 1 MiB de logits por token (+0,2 ms). Com T colunas seriam T MiB por passo. Corte
  exato: um top-k de 64–128 por coluna no device mais os logits dos tokens do `repeat_last_n` (para a penalidade), copiando
  só isso. Vale enquanto `top_k > 0`; com `top_k = 0`, cópia inteira.
- **Interações no servidor:** strings de parada e EOS no meio do lote (descartar o resto, estado consistente pelo
  rollback); o botão de pular o raciocínio e o `thinking_budget` inserem tokens forçados, que entram como prompt (prefill
  do sufixo) e invalidam o rascunho; `n_predict` corta no meio do lote.

---------------------------------------------------------------------------------------------------

## 6. Speedup esperado

### Aceitação (medida)

| fonte | prosa difícil | média | fácil |
|---|---|---|---|
| King F6, n=1, tokens por passo (greedy, 320 tok) | **1,59** | ~1,70 | **1,83** |
| King F6, n=2, tokens por passo | **1,85** | ~2,1 | **2,37** |
| King F6, aceitação por profundidade 1 / 2 | 59–83 % / 36–64 % | | |
| llama.cpp n=2, aceitação do lote (README, ctx 4096) | prosa 52 % | código 62 % | lista 70 % |
| terceiro, llama.cpp na 3090 | prof. 1: 80 % (1,31×) | prof. 2: 58 % (1,35×) | prof. 3: 43 % (1,25×) |

Os números do F6 são do próprio King, com o mesmo `blk.40` Q5_K, e são os que valem aqui.

### Modelo

Tempo por token = (V(1+n) + D(n)) / (tokens por passo), contra 5,0 ms do King Engine puro (~197 t/s no bench, 165–180 no
servidor).

**n=1, contexto curto:**

| cenário | V(2) + D | prosa difícil (1,59) | média (1,70) | fácil (1,83) |
|---|---|---|---|---|
| pessimista: V 7,1, cabeça inteira 0,75 | 7,85 | 4,94 ms (1,01×) | 4,62 (1,08×) | 4,29 (1,17×) |
| **central: V 6,7, cabeça inteira 0,72** | **7,4** | **4,65 (1,07×)** | **4,35 (1,15×)** | **4,04 (1,24×)** |
| central, cabeça reduzida 0,28 (aceitação −2 pts) | 6,98 | 4,45 (1,12×) | 4,13 (1,21×) | 3,85 (1,30×) |
| otimista: V 6,4, cabeça reduzida 0,25 | 6,65 | 4,24 (1,18×) | 3,95 (1,27×) | 3,67 (1,36×) |

Em t/s, central: bench 197 → ~210–245; servidor 170 → ~185–210.

**n=2 (T=3):** V(3) 7,6–8,8 + D(2) 1,4–1,5 (cabeça inteira) ou 0,5–0,6 (reduzida). Central com cabeça inteira, 9,6 ms
por passo: 0,96× (1,85 tokens) a 1,23× (2,37). Com cabeça reduzida, 8,7 ms: 1,06× a 1,36×. **n=2 só paga em texto
fácil.** O caminho para ele é escolher n por passo pela confiança do MTP (§7, fase 5), não um n fixo.

**Contexto longo (~30k):** a base sobe para ~7,4 ms (README: 7,3–7,5). A verificação soma os incrementos de contexto curto
(+1,4–2,0) mais a 2ª coluna da atenção longa: QSA por coluna e K/V dos conjuntos selecionados, que se sobrepõem muito.
Estimativa: +0,3–0,6. O rascunho ganha ~0,1 da QSA própria. Passo ≈ 9,9–10,8 ms para 1,70 tokens: 5,8–6,4 ms por token,
**1,16–1,28×**. Ganha um pouco mais que no curto porque o custo fixo por passo do `s6_run_long` (esperas e barreiras) se
amortiza.

**O que é premissa:** tudo menos as linhas "medido". As maiores incertezas são o HC com T colunas (latência × conta), o
desequilíbrio das fatias de experts e a aceitação com cabeça reduzida e com temperatura.

---------------------------------------------------------------------------------------------------

## 7. Fases, portões e esforço

Esforço em sessões de agente de um dia, na escala das fases anteriores (King Engine, QSA, MMQ: 1–2 dias cada).

### Fase 0 — Piso real da verificação (1 dia). **Portão de continuar ou parar.**

Reaplicar o protótipo `eba1319` sobre o `main` atual (há conflitos: `nsm`, QSA, q4_0). Trocar os experts distintos
forçados pela **união real**: a coluna 1 usa os ids gravados de um par consecutivo do `golden/dec8`, ~46 % de
sobreposição. Fatias de 32 dims balanceadas pela união em todos os SMs (64 donos + aux no MoE). Medir V(2) e V(3) do piso,
no mesmo prompt e sessão do King Engine puro.

- **Continua** se o piso de T=2 ficar ≤ 6,0 ms (era 7,05).
- **Para** se passar de 6,4 ms: nenhum cenário passa de ~1,1×. Atualizar o PLAN.md com o número e encerrar.

### Fase 0: resultado (2026-12-06, branch `ke-mtp0`) — **piso de T=2 = 6,51 ms: para**

Protótipo `s6_run2` / `s6_run3` (`QR_S6_NC=2|3`) sobre o `main` (`b6a6d71`). O que tem T colunas:
- linhas densas: GDN q/k/v/z, atenção q/kv/gate, router, shared gate/up, hc_up e cabeça. Usam `rowsn`, com o peso
  lido 1×.
- shared expert down: peso lido 1×, T produtos.
- experts pela **união real**: a coluna 0 usa o top-8 do token, a coluna j o top-8 real do token `pos - j` (um anel no
  device gravado nos passos anteriores, então são tokens consecutivos de verdade). O gate/up IQ4_XS é feito em
  fatias de 32 dims repartidas em faixas contíguas pelos 64 donos, com o dequant 1× por fatia para as colunas que
  escolheram o expert (`eslice`). O down Q4_K é lido no lugar por sub-bloco de 32 (`c4dot32`), com um `red` s64 por
  (linha, coluna).

HC, colunas Q8_0, GDN, atenção e PLE seguem com uma coluna: é um **piso**. T=1 = `s6_run` com SASS idêntico ao do
`main` (cuobjdump); a saída greedy é igual ao `main` nos 300 tokens; 4,93–4,97 ms contra 4,93–4,94 do binário do `main`
na mesma sessão.

`king --bench 300 --ctx 4096`, `UD-IQ4_XS`. Cada linha é uma subida, e a ordem da tabela é a ordem em que rodaram:

| corrida | VRAM base | média µs | mediana | p95 | união média |
|---|---|---|---|---|---|
| `main` T=1 | 1684 | 4928 | 4892 | 5098 | — |
| T=1 | 1684 | 4962 | 4912 | 5134 | — |
| `main` T=1 | 1684 | 4942 | 4888 | 5058 | — |
| T=1 | 1684 | 4972 | 4929 | 5212 | — |
| `main` T=1 (sessão lenta) | 1820 | 5489 | 5529 | 5762 | — |
| **T=2** | 1610 | 6726 | **6530** | 7520 | 12,34 |
| **T=3** | 1625 | 7710 | **7612** | 7963 | 15,98 |
| T=1 | 1625 | 5193 | 4906 | 8035 | — |
| **T=2** | 1628 | 6531 | **6511** | 6801 | 12,34 |
| **T=3** | 1607 | 7701 | **7636** | 8021 | 15,98 |
| T=1 / T=2 / T=3 com `QR_S6_PROF=1` | ~1600 | 5161 / 6679 / 7749 | 5028 / 6660 / 7735 | | |

**V(2) do piso = 6,51 ms (mediana), V(3) = 7,62 ms.** Contra 4,91 de T=1 na mesma sessão, é +1,60 ms (×1,33) e +2,71 ms
(×1,55). O protótipo anterior, com 16 experts distintos forçados, dava 7,05 / 8,44.

**União medida** (40 camadas × 317 passos). As médias batem com as previsões de 12,2–12,3 e 15,5–15,8:

| T | média | histograma |
|---|---|---|
| 2 | 12,34 | 8:59 9:603 10:1485 11:2348 12:2509 13:2149 14:1752 15:1121 16:654 |
| 3 | 15,98 | 8:7 … 12:825 13:1264 14:1500 15:1626 16:1585 17:1432 18:1232 19:899 20:658 21:403 22:304 23:189 24:93 |

**Para onde vai o tempo** (`QR_S6_PROF`, µs por token dentro do lançamento, média dos 64 donos, T=1 → T=2 → T=3;
total 5159 → 6455 → 7594, +1297 / +2436):

| trecho | T=1 | T=2 | T=3 | Δ T=2 | Δ T=3 |
|---|---|---|---|---|---|
| experts: down por colunas no lugar | 339 | 771 | 1121 | **+431** | +781 |
| experts: gate/up + h | 760 | 971 | 1270 | **+210** | +510 |
| espera do MoE anterior (E6: desequilíbrio das fatias) | 161 | 296 | 491 | **+135** | +330 |
| espera E5 + top-k + união | 136 | 236 | 267 | +101 | +131 |
| linhas q/k (GDN), q + k/v (atenção), cabeça | 939 | 1114 | 1195 | +174 | +256 |
| GDN conv / scores da atenção | 186 | 267 | 256 | +81 | +70 |
| hc_up (attn + ffn) | 292 | 368 | 377 | +76 | +85 |
| router | 55 | 97 | 114 | +42 | +58 |
| resto (esperas E1/E2/E4, difusão, v/z, ssm_out, …) | — | — | — | +47 | +215 |

O MoE fica com +877 dos +1297 µs.
- **O down é o pior.** A união é 1,54× a de T=1, mas o down sobe 2,27×. A fatia de 32 dims carrega os 32 B que
  cobrem 64 colunas (nibbles baixos e altos do mesmo par) mais o cabeçalho, e só usa metade.
- **O desequilíbrio também pesa.** São ~197 fatias para 64 SMs: 3 ou 4 por SM, e o pior SM faz 128 dims, 2× o de T=1.
  Isso aparece no E6.
- **O gate/up escala bem** (×1,28 para ~1,5× os bytes).

**O que dá para tirar do piso.** Dar ao mesmo SM os dois sub-blocos de um par (down com `c4dot_r`, sem bytes perdidos)
e pôr os 18 aux no MoE (~197 / 82 → no máximo 3 fatias). Estimativa: −0,25 a −0,4 ms, um piso de **~6,1–6,25 ms**,
ainda acima de 6,0.

**Speedup n=1 atualizado** (5,0 → 4,91 ms de base, tokens por passo do F6):
- **só o piso medido**, sem o resto: com a cabeça inteira (D=0,72), 1,08× / 1,15× / 1,24× (difícil / média / fácil);
  com a cabeça reduzida (D=0,28), 1,15× / 1,23× / 1,32×. É um teto inalcançável.
- **piso + o que falta** (HC ×T, colunas Q8_0, GDN, atenção, PLE: +0,45–0,85, §2), V(2) ≈ 7,0–7,4: com a cabeça
  inteira, 0,97–1,02× / 1,03–1,09× / 1,11–1,17×; com a cabeça reduzida, 1,02–1,08× / 1,09–1,15× / 1,18–1,24×.
- **com o piso otimizado** (~6,2) + o resto, central com a cabeça reduzida: ~1,13× na média.

**Veredito: 6,51 ms > 6,4 → para.** O ganho central fica em ~1,05–1,15× para 12–17 dias de fases 1–4, e o servidor
compartilhado (KV, QSA, `s6_run_long`) dilui ainda mais. Volta a valer a pena se aparecer um jeito de baratear os
experts da coluna extra, ou se o MTP passar a aceitar mais (cabeça melhor, n adaptativo com aceitação > 85 %).

### Fase 1 — King Engine com T colunas, só verificação (4–6 dias)

`s6_run<NC>` com NC ∈ {1, 2, 3}, todos os componentes do §2. Replay do GDN, anéis por posição na conv e na PLE, KV e QSA
por posição, argmax por coluna e accept greedy no device. **Ainda sem MTP:** um harness de rascunhos. "Professor" usa os
tokens do greedy normal (tudo aceito); "aleatório" usa tokens errados (toda rejeição exercita o rollback).

- **Portões:** (1) logits de cada coluna idênticos byte a byte aos do decode T=1 na mesma posição, abaixo e acima de 2048
  (`s6_run_long`, QSA), f16 e q4_0; (2) greedy de 300 tokens nos 3 prompts igual ao normal, com rascunhos aleatórios;
  (3) a instância NC=1 com SASS idêntico ao `main`, ou, se a unidade de ponto fixo dos experts mudar (§2, cuidado 1), PPL
  dentro do ruído e `cargo test`; (4) V(2) ≤ 6,7 ms e V(3) ≤ 8,1 ms.
- **Entrega intermediária possível:** rascunho por **n-gram / prompt lookup** no `king` e no `king-server` sobre essa
  verificação, sem custo de rascunho.

### Fase 2 — MTP n=1 greedy no `king` CLI (3–4 dias). **Primeiro marco útil.**

- Carregar o `blk.40` do GGUF principal. Q5_K por linhas usa o leitor que já existe. Os tensores lidos por colunas
  (`attn_output`, `hc_*_down_inject`, `hc_head_down`, down do shared) são transcodificados para cópias Q8_0 por colunas na
  carga: o rascunho não precisa ser bit a bit, só a verificação. Down dos experts em Q5_K: um leitor por colunas no lugar
  (variante do `c4dot_r` com o bit alto) ou cópia Q8_0 por colunas (272 MiB). Começar pela cópia.
- KV e indexer do MTP. **Catch-up no prefill:** depois da camada 39 de cada chunk, as projeções k/v e indexer-k do MTP sobre
  os pares `(h_{q−1}, x_q)` (~+1–2 % do prefill). Sem isso o MTP não enxerga o prompt e o rascunho degrada.
- Rascunho num lançamento separado, a camada 40 como um "programa" de uma camada do S6 (ou os kernels do graph no
  começo, se for mais rápido de levantar). `king --mtp 1`, bench com tokens por passo e aceitação por prompt.
- **Portões:** greedy idêntico ao normal nos 3 prompts e a 8k (sai da fase 1); aceitação dentro de ±5 pontos do F6 nos
  mesmos prompts; **≥ 1,10× no bench** na média dos 3 prompts. Abaixo disso, parar aqui.

### Fase 3 — Rascunho fundido e accept no device (3–4 dias)

Um lançamento por passo (§4). O host só faz a PLE dos tokens novos e lê `[emitidos, a, rascunho]`.
**Portões:** D ≤ 0,75 ms; passo V(2) + D ≤ 7,4 ms; greedy idêntico.

### Fase 4 — `king-server` (2–3 dias)

Sample-and-match (§5); top-k no device para a cópia de logits; paradas no meio do lote; tokens forçados; retrato de cache
com o estado comprometido e o estado do MTP; streaming de até T tokens por passo; flag/`.env` (`KING_MTP`), desligado por
padrão até decidir. **Portões:** temp 0 idêntico ao `king --prompt`; **temp > 0 com semente idêntico ao MTP desligado**;
`tools/server-check.py` passa.

### Fase 5 — Otimizações, cada uma com portão próprio (opcional, 1–2 dias cada)

1. Cabeça reduzida no rascunho (lista de frequência; portão: aceitação −≤ 2 pontos, D ≤ 0,3 ms).
2. n adaptativo por confiança: T ∈ {1, 2, 3} conforme o `p(top1)` do MTP. A softmax sai de uma redução a mais na cabeça
   do rascunho.
3. Aux SMs nas fatias de experts no modo de verificação (~7 % do trecho de experts).
4. Atenção longa por coluna (junto da otimização de contexto longo, §8).

**Total até o primeiro marco útil (fase 2): ~8–11 dias. Até o servidor: ~13–18 dias.** O portão da fase 0 decide em 1 dia
se vale começar.

### Riscos principais

1. **O HC e o resto com T colunas custarem mais que o estimado.** O protótipo era um piso, e a cadeia do HC é a parte
   mais sensível a latência. Os portões das fases 0 e 1 pegam isso cedo.
2. **Registradores e smem:** o S6 usa 95 KiB de smem (teto de 99 KiB no sm_86) e 128 registradores a 512 threads. As
   imagens int8 de x, os ids, os pesos do top-k e os acumuladores por coluna podem não caber em NC=3 sem spill. NC=2
   primeiro.
3. **Bit a bit:** unidade de ponto fixo dos experts, ordem de pools na QSA entre colunas, partições do flash-decoding.
   Qualquer deslize quebra o "MTP == greedy" e fica difícil de achar. O harness de rascunhos da fase 1 existe por isso.
4. **VRAM:** +~0,6 GiB (566 MiB do `blk.40`, cópias por colunas, KV do MTP ~0,56 KiB/pos q4_0). Com KV q4_0 a ~6,2
   KiB/pos no tronco, o teto de contexto da 3090 cai de **~216k para ~110k** com MTP ligado. Com a variante Q8_0 do
   rascunho, mais ~300 MiB.
5. **Aceitação na carga real:** raciocínio, tool calls e português. O F6 mediu 59–83 % em 3 prompts; o modo thinking pode
   ser diferente.
6. **Complexidade do `s6.cu`** (1.028 linhas hoje): o graph (`QR_MK=0`) fica sem MTP.

---------------------------------------------------------------------------------------------------

## 8. Interações

### Otimização de contexto longo (`s6_run_long`, ~0,06 ms por 1k posições contra ~0,008 de bytes)

- As duas mexem no mesmo código: atenção por flash-decoding, QSA (q, scores, radix select redundantes em cada SM),
  esperas por camada. **Fazer a otimização de contexto longo antes do MTP, ou junto, com os kernels novos escritos já
  com o parâmetro de colunas (`NC`).** Assim o MTP não reescreve a atenção longa.
- O radix select redundante por SM multiplica por T com MTP. Distribuir o select (cada SM pontua uma faixa de pools, top
  global por histograma com `red`) serve às duas.
- Os ganhos se compõem, mas não somam. Hoje o custo fixo do `s6_run_long` por passo é amortizado pelo MTP (1,16–1,28× a
  30k). Se a otimização derrubar a inclinação para ~0,02 ms/1k, a base a 30k vai de ~7,4 para ~6,0 ms e o ganho do MTP lá
  volta ao do contexto curto (~1,15×). Juntos: ~7,4 → ~5,2 ms por token a 30k (estimativa).

### RTX 5090 (README, seção RTX 5090)

- **Mais SMs ajudam exatamente o gargalo do MTP no King.** Os experts são limitados pela conta por warp, não pela banda.
  Com 170 SMs (64 donos + 106 aux), as fatias da união podem ir para os aux e as colunas extras ficam quase de graça em
  latência. Com 1,79 TB/s o tempo de bytes cai à metade e a cadeia fixa de dependências (~400 por token) pesa mais, e é
  isso que a especulação amortiza. **Palpite, não medido:** MTP vale mais na 5090 (1,3–1,5×).
- 32 GB acabam com a troca de contexto por VRAM (risco 4).
- A ordem do README continua: medir o King Engine puro na 5090 antes. A primeira medida de MTP lá é V(2)/V(1) do harness
  da fase 1.
- O desenho deve distribuir as fatias de experts por **todos** os `nsm` SMs a partir da união, e não fixar "8 SMs por
  expert". Isso já cobre a 5090 sem um segundo nível de donos.

---------------------------------------------------------------------------------------------------

## 9. Perguntas para o usuário

1. **Retomar o MTP?** Ganho esperado ~1,15× (1,0–1,3× conforme o texto) por ~2–3 semanas de trabalho e ~0,6 GiB de VRAM
   (teto de contexto ~216k → ~110k com ele ligado). A fase 0 custa 1 dia e decide.
2. **Prioridade em relação à otimização de contexto longo**, que daria ~+25 % a 30k (estimativa: 7,4 → ~6,0 ms) e beneficia todo uso. A recomendação é
   fazê-la antes, já com kernels de T colunas.
3. MTP **opt-in** (`--mtp` / `KING_MTP`) ou padrão quando couber na VRAM?
4. Cabeça de vocabulário reduzida no rascunho: de qual corpus sai a lista de frequência (português, código, conversas
   reais do servidor)?
5. `blk.40` Q5_K do GGUF principal (566 MiB) ou os tensores Q8_0 do `mtp-Qwen4-35B-A3B-Q8_0.gguf` (862 MiB), se a
   aceitação for melhor? Medir na fase 2.
6. Entregar antes o **rascunho por n-gram / prompt lookup** no servidor (uso com Claude Code, edição de código), que só
   depende da fase 1?
