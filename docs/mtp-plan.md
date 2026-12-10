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

### Fase 0b: resultado (2026-12-06, branch `ke-mtp0b`): **V(3) = 8,48 ms, para**

O portão novo do `qengine-estudo.md` §2.6: as linhas em tensor core (IMMA int8) e o MoE por jobs da união. O
protótipo é `s6_run2/3/4/6` e `s6_run_long2/3/4/6` (`QR_S6_NC=2|3|4|6`), feito sobre o `main` `33a67cc`.

**O que tem T colunas:**
- **Linhas densas em `mma.sync m16n8k32` s8/u8** (`rowsm`): GDN q/k/v/z e beta/alpha, atenção q, kv e gate, e o
  shared gate/up. As T colunas vão no operando B (n = 8), e o peso é lido 1×. A soma int32 de cada sub-bloco de 32 é
  a do `dp4a`. A redução entre warps é uma árvore `bfly` na ordem do `xor`-shuffle, então a coluna 0 sai bit a bit
  igual ao `rows` do `s6_run`.
- **Colunas Q8_0** do ssm_out e do attn_output (`c8pn`): o peso é lido 1×, com T produtos e T `red`.
- **Router:** T linhas; as colunas j ≥ 1 só pagam o custo.
- **Experts pela união real**, com o mesmo anel da fase 0 (a coluna j usa o top-8 do token `pos - j`).
  - **Jobs** = (expert da união, fatia de 64 dims), com q = eb + 64 k. O job q < 64 é o do `s6_run`.
  - **Gate/up IQ4_XS** em `rowsm<23>`.
  - **Down Q4_K em IMMA** (`downm`): u8 × s8, com o tile de 16 linhas como M e as 2 metades do byte como os 2
    sub-blocos do par. Um acumulador s64 por (linha, coluna) cobre todos os jobs do SM, e há um `red` por (linha,
    coluna roteada). Peso 0 para as colunas que não escolheram o expert.
- **Shared down:** o peso é lido 1×, com T produtos.

Usei fatias de 64 dims em vez dos grupos de 128 do portão. É a unidade do `s6_run`, o que dá a coluna 0 bit a bit por
job e um balanço mais fino.

**Fica com uma coluna, então o resultado é um piso:**
- as janelas do HC (hc_down, hc_up);
- o núcleo do GDN (conv e regra delta) e o da atenção (scores, softmax, V);
- a PLE;
- a cabeça.

A fase 0 tinha hc_up e cabeça com T colunas; esta não tem. As colunas extras repetem o x da coluna 0 (`zs = 0`), o
que não muda bytes nem conta.

**Variáveis.**
- `QR_S6_NC=2|3|4|6`: escolhe o kernel; exige KV f16, 16 aux no shared, `QR_S6_X8R` ligado e `QR_S6_X8C` desligado.
- `QR_S6_CHK=1`: a conferência da coluna 0; `QR_S6_CHKM=<hex>` liga só alguns trechos.
- `QR_S6_PROF=1`: o perfil.
- No fim, sai o histograma da união.

**T=1 intacto.**
- O SASS de `s6_run`, `s6_run_q4`, `s6_run_long` e `s6_run_long_q4` é idêntico ao do `main` (cuobjdump; só o
  cabeçalho do fatbin difere).
- Os ids greedy são iguais aos do `main` nos 300 tokens, no prompt curto e no fundo.
- O tempo é igual: 4,879 / 4,883 ms contra 4,869–4,890 do `main` na mesma sessão.

`king --bench 300 --ctx 4096` (curto, prompt de 17), e `QR_BENCH_PF=1 --ctx 12288` com o prompt de 7809 tokens (fundo,
`s6_run_long*`). GPU limpa (base 1554–1601 MiB). Medianas em ms, p95 entre parênteses; duas subidas por T no curto,
na ordem `main`, 1, 2, 3, 4, 6, `main`, 6, 4, 3, 2, 1, `main`:

| T | curto (a) | curto (b) | fundo | união curto / fundo |
|---|---|---|---|---|
| `main` | 4,886 (7,667) / 4,890 (5,166) / 4,869 (5,084) | | 6,222 (6,595) / 5,746 (5,888) | — |
| 1 | 4,879 (7,192) | 4,883 (5,207) | 5,657 (5,894) | — |
| 2 | 7,766 (9,619) | 7,740 (8,859) | 8,646 (8,937) | 12,23 / 11,31 |
| **3** | **8,471** (9,377) | **8,488** (9,152) | 8,662 (9,013) | 15,81 / 14,05 |
| 4 | 9,092 (10,271) | 9,061 (10,020) | 9,088 (9,473) | 18,95 / 16,45 |
| **6** | **10,479** (12,047) | **10,463** (11,360) | 10,266 (10,745) | 24,36 / 20,56 |

**V(3) = 8,48 ms > 6,8 → para.** V(6) = 10,47 ms contra o alvo de 7,6. O formato:
- o salto de T=1 para T=2 é grande e fixo, +2,87 ms;
- depois disso, cada coluna custa só +0,6–0,7 ms.

Esta é pior que a fase 0 (6,51 / 7,62), que tinha mais coisas com T colunas.

**Para onde vai o tempo** (`QR_S6_PROF`, µs por token, soma das 30 GDN, 10 de atenção e da cabeça, média dos 64 donos;
total 4826 → 8462 → 10496):

| trecho | T=1 | T=3 | T=6 | Δ T=3 | Δ T=6 |
|---|---|---|---|---|---|
| experts: gate/up IQ4_XS (`rowsm<23>`) + h | 670 | 2178 | 3045 | **+1508** | +2375 |
| experts: down (`downm`) | 321 | 1080 | 1558 | **+759** | +1237 |
| espera do MoE anterior (E6: o SM com mais jobs) | 150 | 580 | 714 | +430 | +564 |
| linhas q/k (GDN), q + kv (atenção), cabeça | 878 | 1313 | 1345 | +434 | +467 |
| ssm_out + attn_output (Q8_0, com a espera do rms) | 584 | 649 | 871 | +65 | +287 |
| espera E5 + top-k + união | 132 | 258 | 355 | +126 | +223 |
| router | 56 | 145 | 252 | +89 | +196 |
| linhas v/z (GDN), gate (atenção) | 666 | 774 | 787 | +108 | +121 |
| resto (HC, esperas, difusão, conv/scores) | — | — | — | +117 | +200 |

**As linhas densas em IMMA escalam bem.** v/z/gate sobe 16 % com 3 colunas e 18 % com 6. q/k paga +434 µs, mas é um
degrau fixo (+467 com 6): para usar a hcb como troca do `rowsm`, o `s6_runN` não faz a pré-carga das linhas de q em smem.

**Os experts pagam tudo.**
- **A conta.** gate/up + down + E6 vão de 1141 a 3838 µs em T=3, ×3,4, para uma união 1,98× maior.
- **O degrau.** Os jobs são ⌈8U / 64⌉ por SM nos 64 donos:
  - T=1 tem exatamente 1 job por SM;
  - T=2 (U ≈ 12) já põe 2 jobs no SM mais carregado;
  - T=6 (U ≈ 24) põe 3.

  O custo do passo segue o pior SM, e os 18 aux ficam parados no MoE: o E6 deles é 3,3 ms em T=3. É daí que vem o
  salto fixo de T=1 para T=2.
- **O IQ4_XS em IMMA.** Por job, o `rowsm<23>` não é mais barato que o `gu23` por `dp4a`: a LUT do IQ4_XS para int8 e a
  troca entre warps pesam o mesmo que a conta.
- **O down em IMMA** fica no nível do `c4dot32` da fase 0, ~×3,4 para ~2× os bytes.

**Teto otimista do desenho.**
- Os experts limitados só pela banda da união: 520 MiB/token em T=1 → ~0,65 ms a 840 GB/s; ×1,98 em T=3 → +0,64 ms.
- Somando o denso medido (+0,3) e o que falta (+0,5–0,8 ms em T=3), V(3) fica em ~6,3–6,6 ms.

Mesmo um MoE perfeito por banda fica no limiar do portão (6,2) e não abaixo dele.

**Coluna 0: igual ao `s6_run` até o arredondamento, não bit a bit.**
- **Por trecho.** Com `QR_S6_CHK=1` (só NC > 1), o `s6_runN` refaz cada trecho com o código do `s6_run` e conta os
  bits diferentes da coluna 0. Deu 0 em todos, em 150 tokens com T=2:
  - GDN q/k e v/z, atenção q + kv e gate, shared gate/up, experts gate/up;
  - ssm_out e attn_output (`c8pn` contra `C8P`);
  - down (soma int32 do IMMA contra o `dp4a` e valor contra o `c4dot_r`);
  - shared down.
- **O R inteiro, com teacher forcing.** No R depois de cada camada, as posições 0–2 são bit a bit iguais ao T=1. A
  posição 3 difere já na camada 0 (GDN), em 1 ulp (máx. 6e-8, relativo 9e-8). A posição 3 é a primeira com a janela de
  4 da conv do GDN cheia. A explicação provável é a contração em FMA das contas escalares inline (conv, normas), que o
  nvcc faz diferente em cada instância do `s6_body`.
  - O indício: incluir só código de conferência, sem escrever nada na smem, já muda o token em que o greedy livre
    diverge (121 → 45), de forma determinística.
  - T=2 e T=6 dão logits bit a bit iguais entre si.
- **O efeito.** O desvio de 1 ulp cresce pela recorrência do GDN. No golden `greedy1000` com teacher forcing, a coluna
  0 acerta 911/1000 contra 905/1000 do T=1, então a qualidade é a mesma; o argmax troca em 90 de 1061 posições. Os
  logits diferem 0,86 na mediana.
- **O greedy livre** diverge do `main` no token 121 (curto) e no 3 (fundo).

Para a fase 1 o verificador precisa de uma coluna 0 bit a bit igual ao T=1 (aceite greedy contra o T=1). Isso pede
essas contas escalares com `__fmaf_rn` / `__fmul_rn` explícitos nos dois kernels, o que muda o SASS do T=1, ou o
`s6_run` passar a ser `s6_runN<1>`.

**Speedup projetado** (base V(1) = 4,88 ms; aceitação do `qengine-estudo.md` §2.5; rascunho D por passada: 0,72 ms
com a cabeça MTP inteira, 0,28 com a reduzida, ~0 por lookup de contexto). Cada célula dá "só o piso medido / piso +
0,4 ms por coluna extra" para o que falta:

| cenário | tokens/passo | cabeça inteira | cabeça reduzida | lookup |
|---|---|---|---|---|
| prosa, k=1 (V(2) + D) | 1,70 (F6) | 0,98× / 0,94× | 1,03× / 0,98× | 1,07× / 1,02× |
| prosa, k=2 (V(3) + 2D) | 1,97 | 0,97× / 0,90× | 1,06× / 0,98× | 1,13× / 1,04× |
| código, T=6 (V(6) + 5D) | 3,57 | 1,24× / 1,08× | 1,47× / 1,26× | 1,66× / 1,40× |

Com o DFlash2 (0,8 ms por passo), o código fica em 1,55× / 1,31×.

**Veredito: V(3) = 8,48 ms > 6,8 → para.**
- **Prosa** fica entre 0,90× e 1,13×. Não vale as fases 1–4.
- **Código, T=6**, mostra 1,3–1,7× no papel. Mas os 3,57 tokens por passo são do DFlash2 do QEngine, e o King não
  tem esse drafter nem mediu a aceitação de um lookup.

O gargalo não são as linhas densas (o IMMA resolve) nem a soma das colunas. É o MoE: a união cresce 1,5–3× os
experts lidos, e os jobs de 64 dims em 64 SMs viram degraus.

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

### Fase 1: resultado (2026-12-07, branch `ke-spec`): **verificacao bit a bit, lookup paga em codigo, V(T) acima do portao**

O que existe: `s6_run{2,3,4,6,8}` e `s6_run_long{,_q4_}{2,3,4,6,8}` (T colunas num lancamento cooperativo), `s6_accept`
(a no device), `s6_commit(c)` (rollback), o lookup adaptX e a politica (`crates/king-model/src/spec.rs`), o laco no
`king --spec` e no `king-server` (`KING_SPEC`).

**Como as T colunas andam no kernel.** O lancamento e o do `s6_run`; a coluna 0 e o passo T = 1 de sempre e deixa o
estado (conv, GDN, KV, PLE, QSA) como se so ela tivesse rodado. As colunas j >= 1 leem o estado da coluna 0 mais as
entradas das colunas anteriores, guardadas em `pend` (`PD_CONV`, `PD_BD`, `PD_PLE`), e escrevem o KV nas posicoes
pos + j. O `s6_commit(c)` roda depois, junto com o lancamento seguinte: refaz conv e delta rule das colunas 1..c a partir
de `pend` e anda o anel da PLE. Rejeitar e so nao commitar: o KV das colunas rejeitadas fica la e e sobrescrito pela
proxima escrita na mesma posicao. A excecao e o anel de 4 posicoes do QSA (k_raw da posicao p na entrada p & 3, de onde
sai o pooling de cada 4 posicoes): as colunas rejeitadas escrevem por cima (mod 4) das entradas das ultimas aceitas e das
de antes do bloco, e o pooling seguinte saia errado, o que mudava a selecao do QSA a ~200 tokens dali (so com QSA ativo,
nv > 512, ou seja acima de ~2k de contexto). Correcao: `s6_ring` copia os 10 aneis (20 KiB) antes do lancamento; o
commit devolve as entradas de antes do bloco e regrava as das colunas aceitas com o `s6_idx` sobre os acumuladores delas.

**Bit a bit.** Cada coluna precisa dar os mesmos logits que o passo T = 1 na mesma posicao, senao o greedy diverge.
- As somas por coluna seguem a ordem da coluna 0 (mesma arvore de reducao, mesmo `red` por linha).
- `-fmad=false` no `s6.cu` (build.rs; `QR_S6_FMAD=1` volta ao padrao): o nvcc contraia `a*b+c` de jeitos diferentes
  nas copias por coluna. As FMAs que importam ficaram escritas a mao (`__fmaf_rn`), entao a variante com `-fmad=true`
  tambem saiu bit a bit; o flag fica por seguranca.
- Isso mudou a numerica do T = 1 em relacao ao `main` `bd6411b`: os ids do greedy em `logs/moe/ids-main.json` divergem no
  token 93. Golden 906/1000 (portao >= 905), PPL ctx 4096 2,3597 (warpeace-450k, 8188 tokens), igual ao `main`. A
  referencia nova de ids e a do `ke-spec`.
- `--vcheck` (`king --vcheck 2,3,4,6,8`): para cada bloco compara ids e as 2048 entradas da cabeca de cada coluna com o
  passo T = 1. `QR_VREJ=1` erra de proposito o ultimo rascunho de cada bloco, `QR_VREJ=2` o primeiro (a = 0: todas as colunas
  1..T-1 desfeitas, o pior caso do anel do QSA).
  - Curto (pos < 2048), f16: T = 2, 3, 4, 6, 8, com e sem `QR_VREJ`: **0 ids e 0 entradas diferentes**, `bad_a = 0`.
  - Longo (pos 2,6k a 2,7k, prompt de 2,6k tokens), f16 e q4_0, com e sem `QR_VREJ`, T = 2, 4, 8: **0 e 0**.
  - Fundo (prompt de 29,1k tokens, q4_0, QSA ativo), `QR_VREJ` = 0, 1 e 2, T = 2, 3, 4, 8: **0 e 0**.
- `king --spec` compara os N tokens do laco especulativo com o greedy T = 1: identicos em todos os workloads abaixo.

**V(T) medido** (mediana, ms; curto = ctx 4096 f16, pos < 2048; longo = pos ~2,6k, q4_0 + QSA):

| T | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| projetado 0b (piso) | 4,88 | 7,75 | 8,48 | 9,08 | 10,47 | — |
| portao | | | | **9,5** | **11,0** | |
| curto | 4,78 | 9,19 | 10,97 | 13,27 | 17,17 | 19,61 |
| longo q4_0 | 5,59 | 10,34 | — | 14,92 | — | 23,04 |

**Portao M1 nao bate**: V(4) 13,27 contra 9,5, V(6) 17,17 contra 11,0. Perfil (`QR_S6_PROF_VER`, V(2) = 9,0 ms dentro do
lancamento contra 5,05 do T = 1, us por token somando GDN + atencao + cabeca):
- espera do MoE anterior (E6): 675 contra 168 (+507). A uniao dos experts das colunas le 1,5–3x os pesos, e os jobs de
  64 dims nos 64 donos viram degraus (desbalanco).
- combine + hc_down por coluna: 509 contra 231 (+278). O HC (hyper-connections) e por coluna e nao divide leitura.
- hc_up por linhas + a: 343 contra 115 (+228).
- o resto (router por coluna, cabeca, li/lo) se espalha; nenhum trecho sozinho explica o excesso.
- Tentei a cabeca em lote (as T colunas num passe so do INT4 + Q6_K): mais lenta que T cabecas seguidas, descartada.

O piso do 0b nao tinha o MoE pela uniao real nem o HC por coluna; com eles o custo marginal e ~2,2 ms por coluna
(curto), nao os ~0,7 projetados.

**Custo no T = 1.** O kernel T = 1 e o mesmo template com NC = 1. Stack do `s6_run` 144 -> 160 bytes (sm86, REG 128
igual), `s6_run_q4` 160 -> 176, `s6_run_long` 288 (igual), `s6_run_long_q4` 304 -> 320. A/B intercalado contra o `main`:
4,72 -> 4,78 ms (+1,3 %). O resto vem das FMAs escritas a mao (exigidas pelo bit a bit).

**Politica (adaptX, `spec.rs`).** Baldes do tamanho do casamento [1, 2, 3, 4, 6, 9, 16]; por balde, aceitacao por
posicao com decaimento 0,97 (priors 2,0/1,4); k em {1, 2, 3, 5, 7} maximiza tokens/ms com o V(T) medido
(`KING_SPEC_V` substitui; o laco atualiza V(T) online, media movel 0,9 do tempo de cada verificacao, e o k
sobe sozinho quando a verificacao sai mais barata que a tabela). Sem k que pague, T = 1; sonda com k = 1 depois de 32 casamentos sem rascunho no balde,
dobrando ate 512 a cada sonda errada. O indice do lookup so guarda os tamanhos dos baldes, com hash FNV sem SipHash: um
prompt de 30k tokens indexa em ~5 ms (antes ~110 ms, que custavam 6 % no primeiro pedido).

**t/s medido** (`king --spec`, greedy, mesmos tokens que o T = 1):

| workload | prompt | KV, ctx | T = 1 | especulativo | speedup | passos de lookup | aceitos | tokens/passo |
|---|---|---|---|---|---|---|---|---|
| edicao de codigo (`edit`) | 1,4k | f16, 4096 | 202,8 | 251,0 | **1,24x** | 74 | 218/218 | 3,95 |
| codigo Rust (`rust`) | 1,4k | f16, 4096 | 202,6 | 221,5 | 1,09x | 38 | 105/107 | 3,76 |
| texto novo (`new`) | 50 | f16, 4096 | 207,8 | 206,9 | 1,00x | 5 | 2/6 | 1,40 |
| edicao, prompt fundo (`deep-edit`) | 29,1k | q4_0, 32768 | 178,8 | 278,0 | **1,55x** | 36 | 215/215 | 6,97 |
| explicar codigo (`deep-explain`) | 29,1k | q4_0, 32768 | 178,5 | 175,9 | 0,99x | 3 | 0/3 | 1,00 |
| codigo novo (`deep-new`) | 29,1k | q4_0, 32768 | 177,8 | 176,9 | 1,00x | 12 | 14/21 | 2,17 |

300 tokens (fundo) ou 400 (curto), greedy, t/s de decode. Os prompts fundos sao `s6.rs` + `spec.rs` (~78 KB) com um
pedido de edicao, de explicacao ou de codigo novo (`logs/spec/prompts/`, fora do git). Onde o lookup nao acha nada a
politica fica no T = 1: 0,99–1,01x, dentro do ruido entre rodadas. As linhas curtas sao de antes do V(T) online (k ate 5);
as fundas, do binario final (k ate 7: no `deep-edit` o V online mede ~2 ms por coluna e o k = 7 passa a pagar).

**Projetado contra medido.** Com o V(T) medido, o lookup so paga com aceitacao alta e casamentos longos (edicao de
codigo: 3,9 a 7 tokens por passo, 100 %). Em texto novo ele quase nunca rascunha e a politica fica no T = 1. O 1,66x do 0b
para codigo T = 6 supunha V(6) = 10,47; com 17,17 o mesmo fluxo da ~1,3x.

**DFlash2 (k = 3).** Paga se (1 + E[a]) / (V(4) + 0,91) > 1 / V(1), ou seja E[a] > 1,96 de 3 no curto. A
aceitacao medida do DFlash2 no IQ4_XS fica abaixo disso em prosa; ver o resultado combinado abaixo.

Lookup sozinho, DFlash2 sozinho e os dois (`KING_SPEC_SRC`), mesmos tokens que o T = 1 em todos (speedup sobre o T = 1;
entre parenteses aceitacao e tokens por passo do DFlash2):

| workload | lookup | DFlash2 (politica) | DFlash2 forcado | os dois |
|---|---|---|---|---|
| `edit` (f16, 4096) | 1,23x | 1,08x | 1,09x | 1,21x |
| `rust` (f16, 4096) | 1,09x | 1,02x | 0,94x | 1,06x |
| `new` (f16, 4096) | ~1,00x | 1,00x | 0,88x | 0,98x |
| `deep-edit` (q4_0, 32768) | **1,55x** | 0,99x (89 %, 3,67) | | 1,51x |
| `deep-explain` | 0,99x | 0,96x (42 %, 2,25) | | 0,96x |
| `deep-new` | 1,00x | 0,98x (72 %, 3,17) | | 0,97x |

O rascunho do DFlash2 custa 1,5–1,6 ms e um passo rascunho + V(4) ~16,4 ms no curto (~17,5 no fundo): para pagar
precisa de ~2 de 3 aceitos de forma sustentada. A aceitacao dele oscila entre 42 e 89 % por workload, e a politica so o
arrisca em 4 a 6 passos de 300; cada sonda que falha custa mais do que as que acertam ganham. Forcado, perde ate 12 %.
O gancho (captura dos estados do alvo a cada passo) custa ~0,5 % no T = 1. Conclusao: com o V(T) atual o DFlash2 nao
paga neste modelo; o lookup sozinho e a fonte que vale, e e o que o `king-server` roda sem `KING_DFLASH2`. O DFlash2
volta a ser interessante se V(4) cair para perto do projetado (9 ms): ai 2 aceitos de 3 ja dariam ~1,3x.

**Sampling (`king-server`, temperatura > 0).** A verificacao amostra cada coluna como o passo T = 1 amostraria naquela posicao: a coluna j usa o j-esimo uniforme de uma copia do RNG e a penalidade sobre o historico mais `draft[..j]`. O rascunho j e aceito se a amostra da coluna j for igual a ele; no primeiro desencontro a amostra da coluna e emitida (o bonus) e o resto e descartado. O RNG anda um passo por token emitido, nunca por coluna descartada. Logo, com a mesma semente, a sequencia de amostras e exatamente a do T = 1 (cada token emitido e a amostra do T = 1 na mesma posicao, com o mesmo uniforme), e a lei e identica por construcao, sem a correcao de rejeicao do speculative sampling classico, que so e necessaria quando o rascunho e aceito com probabilidade p/q. O custo e aceitar menos que o otimo em temperatura alta: o rascunho so passa quando a amostra cai nele. Quando a coluna tem candidatos demais para o sorteio na GPU, ela e sorteada no host: mesma lei, mas nao necessariamente o mesmo bit. Verificado no `king-server` (f16, ctx 4096): greedy, `seed`, penalidades, `max_tokens` e orcamento de raciocinio dao os mesmos ids com `KING_SPEC=0` e `1`; `tools/server-check.py` verde (inclusive `special`) com `KING_SPEC=1`.

**VRAM.** A verificacao custa 47 MiB de buffers em ctx 32768 (48 em 262144) mais 20 KiB do anel salvo; o lookup e so RAM. `king-server` padrao (q4_0, ctx 32768) com `KING_SPEC=1`: 3211 MiB livres (nvidia-smi, desktop ~880 MiB). Com `KING_DFLASH2`, +772 MiB (pesos int8, anel do gancho e a cabeca propria de 404 MiB): 2439 livres. **ctx 262144 com `KING_SPEC=1`: 1867 MiB livres, acima dos 1,5 GiB**; ali o DFlash2 se desliga sozinho na carga (sobrariam 1113).

**Servidor, prompts fundos** (`king-server`, q4_0, ctx 32768, 300 tokens; greedy, `temperature` 0,8 com `seed`, e o mesmo pedido de novo pelo cache de prompt): ids **identicos** ao `KING_SPEC=0` nos 12 pedidos, com e sem DFlash2. `deep-edit` 1,45x / 1,63x / 1,64x (258–292 t/s contra 178), `deep-explain` 0,99–1,00x, `deep-new` 1,02–1,03x; o `edit` curto (1,4k, abaixo de 2048 com q4_0) fica no T = 1. (Desde a branch `ke-sub2k` o caminho curto tambem verifica com q4_0: ver "Verificacao abaixo de 2048 com KV q4_0".) `tools/server-check.py` com `KING_SPEC=1`: verde, inclusive `special`.

**Contexto longo (M4).** As colunas do caminho longo rodam `attn_gqa` (flash-decoding) uma depois da outra, cada uma com
uma copia propria do scratch (`Cfg::sx + (j - 1) zs`, zs = tamanho do scr), linhas IX e contador OCG por coluna, fase A
com a variante KQ (rotacao de Hadamard + q4_0). Um bloco que cruzaria 2048 (pos < 2048 < pos + T) e recusado
(`spec_fits`), e o passo vira T = 1. Prompts de ~29k tokens de codigo (s6.rs + spec.rs) com ctx 32768 e KV q4_0 estao na
tabela acima. Foi nessa profundidade que o anel do QSA apareceu (acima): o `--vcheck` curto e o de 2,6k nunca rejeitavam o bastante com o QSA
ativo; o `deep-explain` divergia no token 195 com o DFlash2 e o `deep-new` no 242. Com o `s6_ring`, os 9 pares
(lookup, DFlash2, os dois) x (3 prompts fundos) saem identicos.

### Fase 1b: V(T) (2026-12-07, branch `ke-vt`): **V(4) 13,1 -> 12,2 ms no curto, portao nao atingido**

Objetivo: baixar V(T), o lancamento cooperativo do S6 com T colunas. Gate: V(4) <= 9,5 ms e V(6) <= 11,0 ms no
curto. **Nao atingido**: V(4) caiu de ~13,1 para ~12,4 ms (-5,5 %) e V(6) de ~17,1 para ~16,1 ms (-6 %) no curto; no
fundo o ganho e ~0,5 %. Bit-exato em tudo (s64 de ponto fixo nas reducoes, epilogos com a mesma ordem de expressao).

**O que mudou (`kernels/s6.cu`, o caminho NC > 1; o T = 1 fica com a mesma velocidade, A/B abaixo)**

- **MoE nas 82 SMs, com jobs balanceados (`moe_nc`).** Antes, cada dono fazia os experts da sua coluna e o down
  (`downm`) por coluna; a carga variava com o top-k e os 18 aux ficavam esperando (atraso no fim do MoE: donos 525 us
  por token, max 949). Agora o top-k das T colunas vira uma uniao de experts e o MoE tem duas fases na grade inteira:
  - **G:** a uniao e cortada em unidades de 32 dims de gate/up (~70 KB cada), distribuidas em fatias iguais por todas
    as 82 SMs; cada unidade e um `rowsm<23,NC,4>` que le o peso uma vez para as T colunas, com prefetch L2 da metade
    gate da unidade seguinte depois das cargas da atual.
  - **Barreira de grade** no slot E6 da coluna 1 (o h das T colunas precisa estar completo).
  - **D (`downd`):** itens (expert, tile Q4_K de 16 linhas), expert-major, fatiados pelas 82 SMs; cada tile e lido
    uma vez e aplicado as colunas que escolheram o expert. O primeiro tile e carregado antes da barreira e o i+16
    vai para a L2.
  - Resultado: atraso no fim do MoE de 525 para ~94 us por token (max 135); aux passam a trabalhar no MoE.
- **Pesos por coluna do HC lidos uma vez para as T colunas.** hc_down e hc_up passam a ser feitos em lote para as NC
  colunas: o tile do hc_up e decodificado uma vez (`q6qn<NC>`) e aplicado as NC colunas; o hc_down vai para a smem
  uma vez por camada.
- `rowsm` ganhou os parametros `pf`/`pfb` (prefetch L2 de um bloco seguinte) e o epilogo sr/dx saiu do laco.
- Carga do g4 com `tid < 32*NC`.

**V(T) antes/depois** (`king --vcheck 2,3,4,6,8`, ms; base = `ke-spec` 8015927)

| | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|
| curto (f16, ctx 4096), base | 9,176 | 10,955 | 13,076 | 16,883 | 19,695 |
| curto, Fase 1b | 8,674 | 10,400 | 12,231 | 15,892 | 18,935 |
| fundo (deep-edit, q4_0, ctx 32768), base | 10,560 | 12,877 | 15,440 | 20,397 | 24,327 |
| fundo, Fase 1b | 10,281 | 12,715 | 15,357 | 20,317 | 24,431 |

A/B intercalado (GPU limpa, 928 MiB), V(4) / V(6): base 13,14 / 13,16 / 13,10 e 16,99 / 17,18 / 17,18; Fase 1b
12,42 / 12,66 / 12,28 e 16,03 / 16,10 / 16,18.

No fundo o ganho quase some: a atencao sobre 29k posicoes por coluna domina, e o MoE ja ficava em parte escondido
atras dela.

**Perfil S6, V(4) curto** (`QR_S6_PROF=1`, us por token, media dos 64 donos, todas as camadas):

| trecho | base | Fase 1b |
|---|---|---|
| total dentro do lancamento | 12767 | 11889 |
| espera do MoE anterior (E6) | 570 | 447 |
| combine + hc_down (misturador) | 950 | 759 |
| hc_up + a (misturador) | 686 | 276 (+ 253 de li/lo, antes em 94) |
| combine + hc_down (ffn) | 697 | 523 |
| li/lo + hc_up + a (ffn) | 697 | 483 |
| experts: gate/up + h (G) | 2257 | 1673 |
| experts: down (D, inclui a espera da barreira) | 1053 | 1449 |
| espera E5 + top-k | 225 | 288 |

G + D: 3310 -> 3122 us por token; o resto do ganho vem do HC em lote e do fim do desbalanceamento.

**Especulativo antes/depois** (`king --spec`, tokens identicos ao T = 1 em todos):

| workload | base | Fase 1b |
|---|---|---|
| `deep-edit` | 1,56x (278,4 t/s) | 1,56x (277,8) |
| `deep-explain` | 0,99x | 0,99x |
| `deep-new` | 0,99x | 1,00x |
| `edit` | 1,45x (291,8) | 1,46x (294,8) |
| `rust` | 1,15x (233,4) | 1,16x (234,6) |
| `new` | 1,02x | 1,02x |

O ganho de ~0,7 ms em V(4) curto vale ~1 % no laco; no fundo, nada mensuravel.

**T = 1, A/B intercalado** (GPU limpa, 888 MiB, mediana de 96 passos): base 4,735 / 4,753 / 4,737 / 4,783 ms; Fase 1b
4,764 / 4,752 / 4,761 / 4,728 ms. Empate dentro do ruido; o +1,3 % historico do T = 1 nao foi recuperado (nao foi
atacado nesta fase).

**Invariantes:** vcheck 0 ids / 0 entradas da cabeca diferentes no curto (QR_VREJ 0, 1, 2) e no fundo (0, 2); `--spec`
identico ao T = 1 nos 6 workloads; ids do `--bench 300` iguais ao `ke-spec` e ao `ids-main`; golden 906/1000; PPL
2,3597 (ctx 4096, warpeace-450k, 8188 tokens), igual ao doc; 0 warnings; `cargo test --release --workspace` verde.

**O que falhou (revertido)**

- **v1: G e D separados sem sobreposicao** (barreira de grade seca entre as fases): a espera da barreira comia o
  ganho do balanceamento.
- **`gpipe`, buffer duplo em registradores para G:** com 1 bloco x 512 threads o teto e 128 registradores; os dados
  carregados vao para a memoria local (STL logo depois do LDG serializa) e G ficou 2x mais lento. A versao de buffer
  simples, com a mesma estrutura, tambem perdeu.
- **v3: tudo `noinline`:** compila com 256 a 480 B de spill (quase tudo callee-save) e nao ganha nada.
- **D com meio item em buffer duplo:** mais lento que o item inteiro com prefetch L2.
- **Prefetch L2 da unidade inteira de G (E1):** sem ganho; a metade gate basta.
- **Rotacao das reducoes (red) entre colunas:** o microbenchmark mostra que a vazao de red nao e o gargalo do combine.
- **hc_down da camada seguinte na smem durante a fase D** (para tirar o `cp.async` do caminho critico do combine do
  misturador): bit-exato, mas V(4) 12,47 contra 12,48, sem ganho.

**O que falta**

- **O MoE ainda esta longe da banda.** Em T = 4 a uniao tem ~22 experts: G le ~24,5 MB por camada (ideal ~27 us) e D
  ~13 MB (~15 us). Medido: G ~42 us, D ~36 us (com ~8 us de espera da barreira) e ~11 us de espera do E6. Juntos
  ~42 us ideais contra ~89 us medidos: o problema e latencia/ocupacao (1 bloco por SM, 128 registradores), nao bytes.
  O caminho provavel e mais bytes em voo por SM sem registradores: `cp.async` para a smem em G, como o hc ja faz.
- **O combine custa ~18 us por camada-misturador em T = 4** e nao e a vazao de red; falta isolar (espera de contador
  vs epilogo).
- **Router e cabeca:** o router por linhas (~360 us por lancamento) e a cabeca (`output.weight`, ~1,5 ms por
  lancamento) nao foram tocados nesta fase.
- **Gate:** V(4) 12,4 contra 9,5 ms e V(6) 16,1 contra 11,0 ms. Faltam ~3 ms em V(4), mais do que todo o MoE de
  hoje acima do ideal (~1,9 ms em 40 camadas): o gate pede tambem atacar o misturador (q/k, v/z: ~1,7 ms) e a cabeca.

### Fase 1c: V(T) (2026-12-07, branch `ke-vt2`): **V(4) fundo 15,4 -> 14,1 ms, curto 12,2 -> 11,2 ms; portao nao atingido**

Objetivo: a segunda rodada em V(T), agora com o caminho longo (q4_0, pos > 2048, 5k a 30k de profundidade) como
prioridade: e la que o DFlash2 do usuario aceita 78 % mas so compensa abaixo de ~9 ms de V(4). Gate: V(4) <= 9,5 e
V(6) <= 11,0. **Nao atingido.** No fundo (deep-edit, 29k posicoes) V(4) caiu de 15,4 para 14,1 ms (-8 %) e V(6) de
20,2 para 18,6 (-8 %); no curto V(4) foi de 12,2 para 11,2 (-9 %) e V(6) de 15,8 para 14,3 (-10 %). Bit-exato em tudo.
O codigo de atencao (attn_gqa*, QSA, indexer) **ficou como estava**: passou para a branch `ke-attn`; os experimentos de
atencao desta fase estao no fim, com a medida que serve de partida para la.

**O que mudou (`kernels/s6.cu`, `kernels/head4.cuh`, `s6.rs`, `s6/head.rs`; o T = 1 nao muda de codigo, so de binario)**

- **Cabeca da verificacao em lote (`s6_hscr_v{nc}`, head4.cuh).** Antes, depois do lancamento de V(T) vinham T
  lancamentos da cabeca com triagem, um por coluna, cada um lendo o plano de 4 bits (290 MB) inteiro. Agora um
  lancamento cooperativo faz as NC colunas: cada tile do plano de 4 bits (e do 5o bit) e lido uma vez e aplicado as NC
  colunas, com os mesmos passos A-D da cabeca T = 1 (S e B por coluna, max por warp, lista e reavaliacao no Q6_K
  exato). Logits identicos (mesma unit_dot, mesma reducao). Scratch `hv` de ~18 MiB; `QR_VHEAD=0` volta ao laco por
  coluna. Fundo V(4): cabeca 1496 -> 863 us.
- **Router das NC colunas por warp.** Antes, o `rows<0>` do router rodava uma vez por coluna, e cada (linha, coluna)
  relia os 8 KiB do x da L2. Agora o warp j fica com a coluna j: o x dela vai uma vez para 16 float4 em registradores
  e as nr linhas do SM (tiles na smem) passam em sequencia, com a mesma soma por lane e a mesma borboleta do `rows<0>`.
  Router 354 -> 181 us.
- **MoE: D sem barreira de grade.** A barreira entre G e D (slot E6 da coluna 1) virou um contador por expert da
  uniao (`ecn`, no OCS da coluna 1): cada SM soma as unidades de G que fez de cada expert (`red_reln`), e o `downd`
  espera so os experts dos seus itens (16 unidades cada). D 2254 -> 2009 us.
- **Cargas da L2 antes da conta** no li/lo do hc_up (CH = min(NC, 4) colunas de uma vez) e na difusao das imagens
  int8 (as NC cargas de float4 antes da quantizacao): antes as stores na smem entre as cargas serializavam uma ida a
  L2 por carga.

**V(T) antes/depois** (`king --vcheck 2,3,4,6,8`, 240 passos, ms; base = `ke-vt` dbc5c59, merge de main 71b15a7)

| | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|
| **fundo (deep-edit, q4_0, ctx 32768), base** | **10,279** | **12,653** | **15,381** | **20,216** | **24,282** |
| **fundo, Fase 1c** | **9,753** | **11,925** | **14,206** | **18,691** | **22,452** |
| curto (f16, ctx 4096), base | 8,671 | 10,425 | 12,243 | 15,823 | 18,952 |
| curto, Fase 1c | 8,229 | 9,646 | 11,190 | 14,266 | 16,976 |

A/B intercalado no fundo (GPU limpa, ~930 MiB, 96 passos), V(4): base 15,35 / 15,35 / 15,39 / 15,37; Fase 1c 14,11 /
14,15 / 14,03 / 14,13. V(4) fundo / T = 1 fundo: 2,77 -> 2,52.

**Perfil S6, V(4) fundo** (`QR_S6_PROF=1 QR_S6_PROF_VER=1`, us por lancamento, media dos 64 donos):

| trecho | base | Fase 1c |
|---|---|---|
| total (lancamento + cabeca) | 14985 | 13852 |
| cabeca (triagem das 4 colunas) | 1496 | 863 |
| router por linhas | 354 | 181 |
| experts: down (D, com a espera) | 2254 | 2009 |
| atencao: softmax + V (as 4 colunas, 10 camadas) | 2158 | 2164 |

O que sobra no fundo e a atencao: ~54 us por coluna por camada de atencao, o mesmo do passo T = 1 (545 us nas 10
camadas). E uma cadeia de latencia dentro do SM (qsa: scores dos pools + histograma; ix_select: radix com ~20
barreiras de bloco; attn_gqa_part: 64 celulas, 8 cabecas; comb), nao espera de barreira (as esperas do OCH + 40 e do
ctr medem ~0). Com T colunas em sequencia ela custa T x 54 us x 10 camadas: em V(4), ~2,2 ms dos 14.

**Especulativo antes/depois** (`king --spec`, tokens identicos ao T = 1 em todos):

| workload | base: t/s (x T = 1), tokens/passo | Fase 1c: t/s (x T = 1), tokens/passo |
|---|---|---|
| deep-edit (q4_0, 29k) | 276,2 (1,56x), 6,97 | **292,2 (1,65x)**, 6,97 |
| deep-explain | 174,7 (0,98x), 1,00 | 175,4 (0,99x), 1,00 |
| deep-new | 175,8 (0,99x), 2,08 | 177,0 (0,99x), 2,08 |
| edit (f16, 1,4k) | 294,0 (1,46x), 6,77 | 272,1 (1,36x), **3,95** |
| rust | 233,1 (1,16x), 5,46 | 227,8 (1,19x), **3,76** |
| new | 205,6 (0,99x), 1,40 | 206,4 (1,01x), 1,40 |

No fundo o lookup escolhe os mesmos passos e o ganho e todo do V(T): deep-edit +5,8 %. No curto `edit`/`rust` a
politica passou a rascunhar curto (3,95 contra 6,77 tokens por passo, com 100 % de aceitacao) e o `edit` perdeu 7 %.
Nao e o kernel: e uma armadilha de exploracao do `Policy::lookup`. Com o prior de aceitacao 0,7 por posicao
(`accd`/`tried` = 1,4/2) e V(3)/V(4) mais baratos, k = 2 ou 3 ganha de cara; o `learn` so atualiza `tried[j]` ate
min(a + 1, k), entao as posicoes 4..7 nunca saem do prior e o k longo nunca e testado. Conserto (fora deste ramo):
creditar as posicoes alem de k quando a continuacao do lookup bate com os tokens que vieram depois, ou um prior
otimista para j > k quando a = k.

**T = 1, A/B intercalado** (mediana de 96 passos): curto (ctx 4096) base 4,821 / 4,755 / 4,775 ms, Fase 1c
4,745 / 4,752 / 4,755 ms; fundo (deep-edit, q4_0) base 5,582 / 5,596 / 5,599 / 5,594 / 5,616 / 5,601, Fase 1c 5,612 / 5,625
/ 5,632 / 5,628 / 5,551 / 5,618 (+0,4 % na mediana). O fonte do caminho NC = 1 e o mesmo da base (todas as mudancas
estao em `if constexpr (NC > 1)`, no `moe_nc` ou na cabeca da verificacao); a diferenca no fundo e posicionamento do
codigo no kernel unico ou ruido.

**Invariantes:** vcheck 0 ids / 0 entradas da cabeca diferentes no curto (QR_VREJ 0, 1, 2) e no fundo (0, 2); `--spec`
identico ao T = 1 nos 6 workloads; ids greedy T = 1 iguais a `logs/moe/ids-main.json`; golden 906/1000; PPL ctx 4096 2,3597 (8188 tokens); 0 warnings; `cargo test --release --workspace` verde.

DFlash2 nao medido: V(4) no fundo segue acima de 10 ms (14,1).

**O que falhou (revertido)**

- **Atencao das NC colunas em pipeline (`attn_nc`):** fase S (q, k_raw, pool e scores do indexer das NC colunas, os
  pools novos lidos da smem), depois selecao + parciais de cada coluna e um so combine no fim. +0,3 ms em V(4) fundo:
  a cadeia por coluna e latencia, nao espera, e o pipeline so mudou a ordem.
- **Linhas do indexer em lote (`ix_rows_nc`):** a linha BF16 (4 KiB) nos registradores para as NC colunas. Sem ganho.
- **MoE em equipes** (G por grupos de SMs por expert): G 1675 -> 1969 us.
- **hc_down em `cp.async` dividido** (metade antes, metade durante o combine): difusao +49 us.
- **Prefetch L2 do hc da camada seguinte:** +0,15 ms.
- Um experimento sem os `red` do combine (para medir o teto) saiu invalido (mudava a ordem da soma) e foi descartado.
- **Atencao (agora da `ke-attn`; medido aqui, A/B intercalado no fundo, T = 1 / V(4) em ms):**
  - Parciais com o V q4_0 em um `uint4` por lane (o bloco de 16 B da posicao hv + 2b) e difusao por `__shfl` no P*V,
    em vez de 32 cargas de 1 byte por thread: T = 1 5,55 / 5,62 -> **5,35 / 5,42 (-3,6 %)**, V(4) 14,03 / 14,13 ->
    14,04 / 13,44. O melhor resultado de atencao da fase; fica para a `ke-attn` (diff em `logs/vt2/attn-expA.diff`).
  - q do scores reordenado na smem (sem conflito de banco), 4 posicoes por carga de q, P*V sem `break` na rodada
    cheia e mascaras da posicao nova: **+0,3 ms no T = 1** (5,35 -> 5,65), V(4) sem mudanca. O perfil por `clock64`
    apontava ganho nos scores; o A/B desmentiu.
  - Cargas da L2 em lote no `ix_scores` (8 pools por warp) e no `ix_select` (16 chaves por lane): neutro / +0,03 ms.
  - Espera dos 8 contadores OCG em paralelo (8 threads): neutro.

**O que falta**

- **Atencao no fundo** (`ke-attn`): ~2,2 ms de V(4) a 29k, linear em T. A cadeia por coluna (qsa -> select -> part ->
  comb) e o alvo; o V em `uint4` acima ja tira ~20 us por camada no T = 1.
- **Gate:** V(4) 11,2 (curto) e 14,1 (fundo) contra 9,5. No curto faltam ~1,7 ms: o MoE (G + D ~3 ms em V(4), ~1,6
  acima do ideal de banda) e o misturador sao o que sobra fora da atencao.

### Fase 1d: atencao das T colunas (2026-12-07, branch `ke-attn`): **V(4) fundo 14,25 -> 13,37 ms, T = 1 fundo -3,2 %**

Objetivo: cortar o custo da atencao da verificacao no caminho longo (KV q4_0, pos > 2048, QSA top-512, rotacao de
Hadamard), que na Fase 1c era ~54 us por coluna por camada de atencao e crescia linear em T. Resultado: no fundo
(deep-edit, 29k) V(4) 14,25 -> 13,37 ms (-6,2 %) e V(8) 22,64 -> 21,12 (-6,7 %). O T = 1 fundo tambem cai, de 5,61 para
5,43 ms (-3,2 %). O curto (f16) nao muda. Bit a bit igual ao T = 1 em tudo. A maior parte do ganho vem do V q4_0 em
`uint4`, o experimento A da `ke-vt2`, que vale tambem no T = 1. As colunas numa chamada so tiram 0,15 a 0,45 ms a mais.

**O que mudou (so `kernels/s6.cu`, so a atencao longa)**

- **`attn_gqa_part` (KQ): V q4_0 num `uint4` por lane.** Antes, cada thread fazia 32 cargas de 1 byte (o byte dos
  nibbles da sua dim, uma por posicao da rodada). Agora a lane b traz os 16 B do bloco q4_0 da posicao hv + 2b, junto
  com a escala, num pedido por warp. No P*V a palavra certa vem por `__shfl`. O valor dequantizado e o mesmo, entao a
  numerica nao muda. E o `logs/vt2/attn-expA.diff` da Fase 1c, sem mudanca. Vale para o T = 1 e para as colunas.
- **`qsa_nc<NC>` + `attn_nc_part<KQ, NC>`:** substituem o laco de NC chamadas a `attn_gqa` no caminho longo da
  verificacao. Cada coluna faz as mesmas contas do T = 1 (mesmo `ix_norm_rope`, `ix_pool`, expressao de score,
  `ix_select` e `attn_gqa_part`/`attn_gqa_comb`, com a mesma fatia w da lista de celulas). O que passa a ser uma vez para
  as NC colunas:
  - uma espera do indexer por coluna, todas em paralelo (NC threads);
  - um passe pelos pools do PK com NC produtos por pool, cada pool lido uma vez. Os pools que as proprias colunas
    fecham saem de uma copia local do anel em smem (`S + 6208`); o SM 0 so grava anel e PK depois da barreira;
  - uma barreira de grade `OCH + 40`, em vez de NC;
  - as 8 NC esperas de q (OCG) em paralelo;
  - uma barreira entre os 32 SMs da cabeca kv, em vez de NC.
  A smem usada e so a cauda livre de `S` (5632..6472 floats) mais `xp`/`x64`, como no `attn_gqa`.
- O perfil (`QR_S6_PROF_VER`) passa a separar a atencao longa da verificacao: "espera do grupo" = espera + fase A + EKV,
  "scores" = QSA das NC colunas, "softmax + V" = parciais + juncoes.

**V(T) antes/depois** (`king --vcheck 2,3,4,6,8`, 240 passos, ms, mediana de 2 a 4 rodadas intercaladas na GPU limpa,
~1000 MiB; base = `main` bd9a199, so o `s6.cu` difere)

| | V(2) | V(3) | V(4) | V(6) | V(8) | T = 1 |
|---|---|---|---|---|---|---|
| **fundo (deep-edit, q4_0, ctx 32768), base** | **9,80** | **11,93** | **14,25** | **18,74** | **22,64** | 5,63 |
| fundo, so o V em `uint4` | 9,42 | 11,45 | 13,53 | 17,78 | 21,58 | 5,43 |
| **fundo, Fase 1d** | **9,34** | **11,25** | **13,37** | **17,47** | **21,12** | 5,43 |
| curto (f16, ctx 4096), base | 8,23 | 9,65 | 11,21 | 14,37 | 16,98 | 4,78 |
| curto, Fase 1d | 8,23 | 9,64 | 11,26 | 14,37 | 17,02 | 4,78 |

Rodadas no fundo, V(4): base 14,252 / 14,286 / 14,243 / 14,254; so `uint4` 13,499 / 13,558; Fase 1d 13,355 / 13,383 /
13,455 / 13,345. V(8): base 22,44 / 22,68 / 22,63 / 22,64; Fase 1d 21,00 / 21,09 / 21,15 / 21,15. A meia profundidade
(long2k, ~2,6k posicoes) a Fase 1d da V(4) 12,59 e V(8) 19,54. V(4)/T = 1 no fundo: 2,53 -> 2,46.

**Perfil da atencao, V(4) fundo** (`QR_S6_PROF=1 QR_S6_PROF_VER=1`, us por lancamento, media dos 64 donos, as 10
camadas de atencao)

| trecho | base | Fase 1d |
|---|---|---|
| espera do grupo (base: so a espera; 1d: espera + fase A + EKV) | 11 | 200 |
| QSA das 4 colunas (indexer, pools, scores, barreira, 4 selecoes) | (dentro da linha de baixo) | 759 |
| parciais + juncoes das 4 colunas (base: `attn_gqa` inteiro x 4) | 2154 | 847 |
| attn_output por colunas | 186 | 194 |
| **atencao: espera + QSA + parciais + juncoes** | **2164** | **1806** |
| camadas de atencao, total | 4838 | 4331 |
| lancamento inteiro | 13765 | 12884 |

Por coluna e por camada, a cadeia da atencao foi de ~54 us para ~45 us (QSA ~19, parciais + juncao ~21, fase A + espera
~5). Os experimentos de remocao abaixo (feitos antes do V em `uint4`) separam o custo de cada coluna alem da primeira:
`ix_select` ~10 us, `attn_gqa_part` ~19 us, `attn_gqa_comb` ~2 us por coluna por camada. O V em `uint4` tirou ~4 us de
cada parcial (parciais + juncoes 998 -> 847 us por lancamento).

**Especulativo antes/depois** (`king --spec`, politica da `ke-pol`, merge de main bf80e3e; duas rodadas intercaladas, t/s
e o fator sobre o T = 1 da mesma rodada; tokens identicos ao T = 1 em todos)

| workload | base | Fase 1d |
|---|---|---|
| deep-edit (q4_0, 29k) | 316,8 / 318,9 (1,78x) | **342,4 / 341,8 (1,86x)**, +7,6 % |
| deep-explain | 175,4 / 175,4 (0,98x) | 182,3 / 182,4 (0,99x), +3,9 % |
| deep-new | 186,6 / 187,5 (1,05x) | 194,0 / 194,3 (1,05x), +3,8 % |
| edit (f16, 1,4k) | 329,5 / 330,2 (1,64x) | 330,0 / 330,2 (1,64x) |
| rust | 253,0 / 252,9 (1,26x) | 254,0 / 253,0 (1,26x) |
| new | 206,0 / 208,1 (1,02x) | 207,4 / 207,7 (1,02x) |

No fundo o T = 1 mais rapido levanta os tres workloads (~+3,5 %), e o deep-edit, que verifica 6 a 7 tokens por passo,
ganha o dobro disso. O curto nao passa pelo codigo novo e fica igual.

**T = 1, A/B intercalado** (`--bench 300`, mediana em us): fundo (deep-edit, q4_0, `QR_BENCH_PF=1`) base 5607 / 5614,
Fase 1d 5433 / 5420 (-3,2 %); nas rodadas do vcheck, base 5,582 / 5,615 / 5,637 / 5,645 ms, Fase 1d 5,407 / 5,450 /
5,428 / 5,445. Curto (ctx 4096) base 4781 / 4797, Fase 1d 4777 (a segunda rodada, 5330, pegou interferencia na GPU: o
`new` da mesma rodada caiu para 38,9 t/s). Nas rodadas do vcheck curto, base 4,787 / 4,775 ms, Fase 1d 4,776 / 4,784.
O `s6_run_long` melhora; o `s6_run` (curto) nao muda.

**Invariantes:**

- vcheck 0 ids e 0 entradas da cabeca diferentes no fundo (QR_VREJ 0, 1, 2), no curto (0, 1, 2) e em long2k (0);
- `--spec` identico ao T = 1 nos 6 workloads;
- ids greedy T = 1 iguais a `logs/moe/ids-main.json` no curto e aos do `main` no fundo (300 tokens, deep-edit);
- golden 906/1000; PPL ctx 4096 2,3597 (8188 tokens);
- 0 warnings; `cargo test --release --workspace` verde.

DFlash2 nao medido: V(4) no fundo segue acima de ~12 ms (13,4).

**O que falhou, ou nao deu o que se esperava**

- **Colunas numa chamada sem o V em `uint4`** (sobre 71b15a7): V(4) fundo 15,43 -> 14,83 ms (-4 %). Tirar as esperas e
  barreiras por coluna (NC esperas do indexer, NC barreiras OCH + 40, NC x 8 esperas de q, NC barreiras de cabeca kv)
  rende pouco, porque elas ja mediam perto de zero. Sobre o `uint4`, o que sobra e 13,53 -> 13,37 (V(4)) e 21,58 ->
  21,12 (V(8)).
- **Teto da atencao das colunas alem da primeira**, medido com experimentos de remocao (flags temporarias, numerica
  errada de proposito, descartados). Com selecao so na coluna 0 (as outras copiam a lista dela), parciais so na
  coluna 0 e juncao so na coluna 0, V(4) cai apenas 14,76 -> 14,22 ms (perfilado), embora a atencao perfilada caia de
  ~1930 para ~1180 us. Mesmo uma atencao de graca para as colunas 1..3 tiraria so ~0,5 ms de V(4): a cadeia das
  colunas extras ja se sobrepoe em parte aos outros SMs (aux e GDN). O que resta de V(4) no fundo esta fora da
  atencao (MoE, misturador, cabeca).
- **Selecao em uniao / K-V lidos uma vez para as T colunas:** as selecoes top-512 das colunas diferem (cada coluna tem
  o seu q e mais um pool), e a fatia w de cada SM vem da lista ordenada da coluna. Uma selecao unica ou uma particao
  comum muda a ordem das somas e quebra o bit a bit com o T = 1. Nao tentado. A `ke-vt2` ja tinha medido que as colunas
  em pipeline nao ajudam (+0,3 ms).
- Um `globaltimer` lido dentro das funcoes `__noinline__` saia ~0, e a causa nao foi confirmada. O perfil por trecho
  usa os carimbos `ST()` do corpo, como o resto do S6.

### Politica: exploracao de k (2026-12-07, branch `ke-pol`): **contrafactual no lookup, k do DFlash2 adaptativo**

O problema (visto na Fase 1c): com o V(T) mais barato o `edit` curto caiu de 294 para 272 t/s e passou a rascunhar
3,95 tokens por passo (contra 6,77) com 100 % de aceitacao. O `Policy::learn` so atualizava `tried[b][j]` para
j <= min(a + 1, k): com o prior 0,7 e V(3)/V(4) baratos, k = 2 ou 3 ganhava primeiro e as posicoes 4..7 nunca saiam
do prior, entao o k longo nunca era testado. E com k = 0 nada aprendia (dai a sonda de k = 1). Deixar a verificacao
mais rapida piorava a politica.

**Conserto (`spec.rs`, so host).**
- **Contrafactual em todo passo com casamento.** O lookup sempre tem a continuacao inteira (ate KMAX = 7 tokens) do
  casamento. A politica guarda essa continuacao em todo `plan` em que o lookup casa, rascunhe ela k = 0, 2 ou 7, e no(s)
  `plan` seguinte(s) a resolve contra os tokens que de fato sairam: aceitas as posicoes ate o primeiro desencontro,
  tentada essa, ou todas se todos os tokens chegaram (pode levar varios passos: fica pendente ate fechar). Como o token
  emitido nao depende de k (greedy; no sampling o RNG anda por token emitido, Fase 1: resultado), isso e **exatamente**
  o que o verify teria aceitado com o rascunho inteiro: nao e estimativa otimista. Um `hist` que nao continua o da
  proposta (outro pedido no king-server, cache de prompt) descarta as pendentes.
- **Sem sonda no lookup**: ela existia porque k = 0 nao aprendia; agora aprende.
- **Prior 0,5 (antes 0,7).** Com a tabela da Fase 1c o prior 0,7 ja pagava k = 2 sem evidencia (2,19 / V(3) >
  1 / V(1)) e a primeira rodada rascunhava a toa em cada balde novo (`deep-explain` 0,99 -> 0,96x, `new` 1,01 ->
  0,98x). Com 0,5 a politica so rascunha com evidencia, e a evidencia vem de graca pelo contrafactual.
- `Cost::measured` passou para o V(T) curto da Fase 1c (o `observe_v` so corrige os T usados: um V(8) velho e caro
  tambem segurava o k embaixo).
- Mantidos: esquecimento 0,97 (agora por observacao resolvida no balde; 0,95 a 0,99 dao o mesmo no sim), baldes, KS.

**DFlash2.** A conta de decisao estava certa: paga se (1 + E[a | k]) / (V(k + 1) + custo) > 1 / V(1). Com aceitacao
por posicao p (plana), V(T) da Fase 1c e 1,5 ms de rascunho:

| p | fundo k = 1 | k = 2 | k = 3 | curto k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|---|---|
| 0,70 | 0,85x | 0,91x | 0,90x | 0,83x | 0,93x | 0,95x |
| 0,75 | 0,87x | 0,97x | 0,98x | 0,85x | 0,99x | 1,02x |
| 0,80 | 0,90x | 1,02x | **1,05x** | 0,88x | 1,04x | **1,11x** |
| 0,85 | 0,92x | 1,07x | **1,14x** | 0,90x | 1,10x | **1,19x** |
| 0,88 | 0,94x | 1,11x | **1,19x** | 0,92x | 1,13x | **1,25x** |
| 0,90 | 0,95x | 1,13x | **1,23x** | 0,93x | 1,16x | **1,29x** |

(x sobre o T = 1 por passo do DFlash2; fundo: V(1) 5,60, V(2) 9,75, V(3) 11,93, V(4) 14,21 ms; curto: 4,75, 8,23,
9,65, 11,19.)

- **k = 2 nunca paga mais que k = 3 onde algum dos dois paga**: os dois empatam com o T = 1 em p ~0,76-0,77 (fundo)
  e acima disso k = 3 ganha (k = 2 so seria melhor se p3 fosse baixo: precisa de P(3 aceitos) < 0,17 (1 + E[a | 2])
  no fundo, ~0,45 com p ~0,88). Com os 78 % / 3,33 tokens por passo do campo (p ~0,88), k = 3 rende 1,19x por passo de DFlash2 no fundo:
  o DFlash2 pagava nos passos em que entrou (ressalva: 78 % e a aceitacao nos passos escolhidos, e a media movel
  escolhe os trechos bons). O uso em 212 de 16k passos nao se explica so pelo ponto de empate; e a mesma armadilha:
  a media movel so andava nos passos do DFlash2; duas ou tres recusas o desligavam, e a volta dependia de sondas a
  cada 32 a 512 passos, cada uma movendo 10 % da media (e cada sonda com a <= 1 dobrava o intervalo).
- Mudanca: o rascunho do DFlash2 e sempre de 3 (o custo dele quase nao depende de k: as 5 camadas leem os pesos uma
  vez para o bloco), a verificacao so dos k que pagam mais (k em {1, 2, 3} pela aceitacao por posicao, prior 0,7,
  esquecimento 0,9, o da media movel de antes), e as posicoes alem de k resolvidas pelo mesmo contrafactual. A sonda
  verifica so k = 1 (custa ~V(2) + 1,5 ms em vez de V(4) + 1,5) e mesmo assim aprende as 3 posicoes; o intervalo
  dobra a cada sonda e volta a 32 quando ele paga. Com um rascunho do lookup curto (casamento < `dflash_min`) na mao,
  o DFlash2 so entra se render mais que ele (antes entrava sempre que pagava).

**Simulador** (`tools/lookup/sim.py --k`, os 36 fluxos de `docs/lookup-aceitacao.md`, V(T) da Fase 1c, estado
persistente entre turnos como no king-server; x sobre o T = 1):

| | antes (so verificadas, sonda) | credito so quando a = k | contrafactual (o novo) |
|---|---|---|---|
| soma, V(T) curto | 1,134x | 1,146x | **1,153x** |
| soma, V(T) fundo | 1,090x | 1,116x | **1,123x** |
| `a_arquivo` greedy_off, fundo | 1,53x (3,92 tokens/passo) | 1,89x | 1,88x (7,48) |
| `b_edit` greedy_off, curto | 1,14x | 1,22x | 1,23x |
| `e_agente` samp_off, curto | 1,33x | 1,38x | 1,43x |
| `f_renomeia` samp_on, fundo | 1,15x | 1,19x | 1,24x |
| `c_novo` / `d_explica` (texto novo) | 1,00-1,05x | igual | igual (+-0,01) |

O contrafactual ganha do credito so quando a = k porque tambem aprende nos passos sem rascunho (k = 0, a maioria fora
dos trechos copiados), sem pagar sondas. O prior (0,5 a 0,7) e o esquecimento (0,95 a 0,99) nao mudam a soma no sim
(fluxos longos); o prior importa nos pedidos curtos.

**Medido** (`king --spec`, A/B intercalado, um lock por workload e binario; base = `main` bd9a199; tokens identicos ao
T = 1 em todos):

| workload | antes: t/s (x T = 1) | passos, aceitos, tokens/passo | depois: t/s (x T = 1) | passos, aceitos, tokens/passo |
|---|---|---|---|---|
| `edit` (f16, 4096) | 268,1 (1,37x) / 273,4 (1,35x) | 74, 218/218, 3,95 | **325,5 (1,65x) / 330,1 (1,63x)** | 46, 278/282, **7,04** |
| `rust` | 226,0 (1,14x) / 228,0 (1,13x) | 38, 105/107, 3,76 | **249,4 (1,26x) / 252,8 (1,25x)** | 30, 154/164, **6,13** |
| `new` | 203,9 (1,03x) / 207,0 (1,02x) | 5, 2/6, 1,40 | 206,1 (1,00x) / 207,6 (1,00x) | 7, 6/12, 1,86 |
| `deep-edit` (q4_0, 32768) | 294,0 (1,65x) / 294,6 (1,66x) | 36, 215/215, 6,97 | **315,6 (1,78x) / 317,7 (1,79x)** | 38, 237/237, 7,24 |
| `deep-explain` | 174,8 (0,99x) / 175,3 (0,99x) | 3, 0/3, 1,00 | 174,4 (0,98x) / 174,3 (0,98x) | 7, 6/18, 1,86 |
| `deep-new` | 176,1 (0,99x) / 175,7 (0,99x) | 13, 14/23, 2,08 | **189,4 (1,07x) / 186,3 (1,05x)** | 31-32, 74-75/116-123, 3,3-3,4 |

Duas rodadas intercaladas (a segunda com a ordem dos binarios trocada). T = 1: 195-208 t/s no curto, 177-178 no fundo.
GPU antes de cada rodada: 998-1046 MiB (o desktop do usuario com mais janelas abertas que os ~890 de referencia; igual
para os dois binarios). O ganho no `edit` vem de ~7 tokens por passo em vez de 3,95 e de 76 passos T = 1 em vez de 108 (o
k longo entra mais cedo); no `deep-new`, de o lookup passar a rascunhar onde o contrafactual mostra que paga (3,4
tokens por passo a 60 %). `deep-explain` paga ~0,5 % (7 rascunhos a 33 %) e `new` empata dentro do ruido. Uma
primeira versao com o prior 0,7 rascunhava a toa nos baldes novos: `deep-explain` 0,96x, `new` 0,98x (`edit` 1,65x,
`rust` 1,25x, `deep-edit` 1,80x, `deep-new` 1,06x); foi o que levou ao prior 0,5.

**Com o DFlash2** (`KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2 KING_SPEC_SRC=both`, uma rodada intercalada):

| workload | antes | depois |
|---|---|---|
| `deep-edit` | 283,6 (1,59x); lookup 36 passos 211/211, DFlash2 1 passo 3/3 | **317,6 (1,78x)**; lookup 38 passos 237/237, DFlash2 0 |
| `deep-explain` | 168,2 (0,95x); lookup 3 0/3, DFlash2 4 passos 5/12 | 168,9 (0,95x); lookup 7 6/17, DFlash2 5 passos 4/7 |
| `deep-new` | 171,7 (0,97x); lookup 11 9/17, DFlash2 6 passos 13/18 | **181,2 (1,02x)**; lookup 30 73/121, DFlash2 2 passos 1/2 |

Tokens identicos ao T = 1 nos 6. Em 300 tokens o DFlash2 entra 2 a 6 vezes (quase so sondas, k = 1 agora), entao estes
prompts nao medem o k adaptativo dele; o que muda e que o lookup, agora bem estimado, ganha dele quando rende mais.
Os 0,95x do `deep-explain` com o DFlash2 sao do gancho e da ingestao nas sondas, iguais antes e depois.

**Invariantes:** 0 warnings; `cargo test --release --workspace` verde (5 testes novos da politica no `spec.rs`:
k chega a 7 numa copia, credito das posicoes alem de k conferido numero a numero, pendentes descartadas num historico
novo, k do DFlash2 = 2 com p3 baixo e 3 com p alto, sonda com k = 1 a cada 32, DFlash2 aprendendo as 3 posicoes so
com sondas de k = 1).

**O que falta**
- O k adaptativo do DFlash2 nao foi medido em campo: precisa de um pedido longo com raciocinio (o do usuario: 17k
  tokens, xhigh) no king-server com `KING_DFLASH2`, contando passos do DFlash2 antes/depois.
- V(1) da tabela e o curto (4,75); no fundo o T = 1 e ~5,6 e o `observe_v` so mede T >= 2, entao no fundo a
  politica superestima o que o T = 1 rende e fica um pouco conservadora. Medir o T = 1 online seria o proximo passo se o fundo pedir.

### Fase 1e: verificacao em tensor cores (sem bit a bit) (2026-12-07, branch `ke-mma`): **V(4) fundo 13,29 -> 13,23 ms; o MoE nao e a alavanca**

Objetivo: um caminho de verificacao rapido, sem exigir bit a bit nas colunas, dentro do lancamento S6, como padrao,
com o caminho exato atras de `QR_VERIFY_EXACT=1`. Alvo: V(4) fundo (q4_0, ctx 32768, deep-edit 29k) de 13,37 para
8 a 9 ms. **Nao foi alcancado.** O que entrou e bit a bit (a flag 128 existe e o `--vcheck`/`--spec` mudam de regra com
ela, mas nenhum kernel relaxado entrou), e o diagnostico abaixo mostra que o MoE da verificacao, que ja roda em tensor
cores desde a Fase 0b (`rowsm<23,NC,4>` e `downd<NC>`, mma.sync m16n8k32 s8/u8), nao e limitado por bytes.

**Decisao e criterios (prontos para um kernel relaxado).** Sem bit a bit, a regra passa a ser:
- `king --vcheck`: logits de cada coluna (`Model::logits_col`) contra o T = 1 em >= 2000 posicoes: |dif| no top-8 do
  T = 1 (media, p50, p99, max), argmax nos logits inteiros, e cada troca de argmax com o gap top1 - top2 do T = 1; so e
  erro uma troca com gap >= `QR_VEPS` (0,05) ou uma aceitacao que nao bate com os ids. Com a flag 128 volta o bit a bit.
- `king --spec`: na primeira divergencia, o gap no T = 1 entre os dois tokens e a fracao de posicoes iguais (com a
  flag 128, divergir continua sendo erro).
- Golden >= 905/1000, PPL no ruido de 2,3597, `server-check.py` com `KING_SPEC=1`, lei do sampling (aceita se a amostra
  da coluna == rascunho, RNG anda por token emitido) e rollback (`QR_VREJ` 0/1/2) como antes.

**O que mudou (bit a bit)**
- `s6.cu`: prefetch L2 das linhas de q da camada (NC > 1) no ponto do pref; fase A da atencao das NC colunas em paralelo
  (q/k/v das NC colunas juntos em S, rms em bm[2j], escala e rope num passe, K/V q4_0 de cada coluna num warp); o q ja
  processado (norm, rope, Hadamard) vai para a area de scores livre no caminho longo e o `attn_gqa_part` recebe `QP`
  (pula rms/escala/rope/fwht por coluna).
- `s6.rs`: flag 128 (`QR_VERIFY_EXACT=1`), `logits_col(j)`, `verify_exact()`. `king.rs`: fidelidade no `--vcheck` e a
  divergencia no `--spec`.

**Fidelidade** (bit a bit: todas as linhas com 0 ids diferentes, 0 entradas da cabeca diferentes, |dif| 0,0000 e
argmax igual em 100 %, logo nenhuma troca de argmax para medir gap)

| workload | T | posicoes | argmax igual | \|dif\| max |
|---|---|---|---|---|
| curto (f16, ctx 4096) | 2, 4, 8 | 2000 cada | 100 % | 0 |
| fundo deep-edit (q4_0, ctx 32768, QSA) | 2, 4, 8 | 2000 cada | 100 % | 0 |
| long2k (f16, ctx 8192) | 2, 4, 8 | 2000 cada | 100 % | 0 |
| fundo, `QR_VREJ=1` / `2` | 4 | 597 cada | 100 % | 0 |
| curto, `QR_VREJ=2` | 4 | 597 | 100 % | 0 |

**V(T) antes/depois** (`--vcheck 2,3,4,6,8`, 240 passos, ms, media de 2 rodadas intercaladas; base = `main` 5be5519;
GPU com o desktop em 1300-1440 MiB, nao a limpa de ~900)

| | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|
| fundo, base | 9,285 | 11,232 | 13,288 | 17,348 | 21,016 |
| fundo, Fase 1e | 9,334 | 11,254 | 13,233 | 17,231 | 20,684 |
| curto, base | 8,245 | 9,711 | 11,337 | 14,476 | 17,031 |
| curto, Fase 1e | 8,341 | 9,784 | 11,150 | 14,246 | 16,710 |

-0,4 a -1,9 % de T = 4 para cima, +0,2 a +1,2 % em T = 2/3 (a fase A em paralelo e o prefetch das linhas de q nao pagam
com 2 colunas). `Cost::measured` ficou como estava: a diferenca esta no ruido do proprio laco (`observe_v`).

**T = 1, A/B intercalado** (`--bench 300`, mediana us/token, 3 rodadas): fundo (deep-edit pelo prefill, q4_0) base
5444 / 5437 / 5433, Fase 1e 5448 / 5431 / 5448; curto (ctx 1024) base 4774 / 4776 / 4784, Fase 1e 4816 / 4766 / 4770.
Empate. Golden 906/1000; PPL 2,3597 (ctx 4096, 4 chunks), igual.

**Especulativo, lookup** (`king --spec`, base e Fase 1e intercalados; tokens identicos ao T = 1 nos 6)

| workload | base | Fase 1e | aceitos, tokens/passo (Fase 1e) |
|---|---|---|---|
| `edit` | 329,4 t/s (1,63x) | 332,5 (1,65x) | 99 %, 7,20 |
| `rust` | 252,1 (1,25x) | 251,8 (1,26x) | 94 %, 6,13 |
| `new` | 205,5 (1,02x) | 205,1 (1,00x) | 50 %, 1,86 |
| `deep-edit` | 327,7 (1,85x) | 337,2 (1,85x) | 100 %, 7,43 |
| `deep-explain` | 180,0 (1,04x) | 177,4 (1,01x) | 33 %, 1,86 |
| `deep-new` | 191,8 (1,05x) | 190,9 (1,05x) | 57 %, 3,24 |

DFlash2 sozinho, lookup + DFlash2 e o king-server (q4_0, ctx 131072) nao foram rodados: com o kernel bit a bit e V(T)
no ruido, os numeros seriam os da Fase 1d / Politica; ficam para quando um MoE ou misturador novo entrar.

**Perfil, V(4) fundo contra T = 1** (`QR_S6_PROF=1`, us por token, media dos donos): GDN +4400, atencao +2690. MoE:
G 47,7 us/camada (T = 1: 18,5), D 35,8 (T = 1: 8,0), com uma uniao de ~21 experts. HC (combine, hc_down, hc_up,
difusao) ~+1,7 ms; atencao QSA das 4 colunas (scores + softmax/V) 1540 contra 502 da atencao inteira do T = 1;
cabeca +0,49 ms.

**Diagnostico do MoE (o achado desta fase).** Com uma flag de diagnostico (revertida) todos os experts da uniao
apontavam para o mesmo expert, entao os pesos de G e D vinham do L2 (ids errados, so para tempo). nsys, 20 lancamentos
V(4) fundo: `s6_run_long_q4_4` **12022 -> 11289 us (-733 us, -6 %)**; no perfil G 48,0 -> 39,1 us/camada e D 35,5 ->
25,1. O V(T) do relogio nao muda (13,29 -> 13,24), mas porque a cabeca com triagem ficou mais cara com o estado lixo
(1035 linhas Q6_K reavaliadas por passo contra 1,6; `s6_hscr_v4` 797 -> 1514 us). Logo:
- **Bytes de DRAM do MoE valem no maximo ~0,73 ms do V(4).** Mesmo de graca, G + D ficam em ~64 us/camada (2,6 ms por
  lancamento) contra ~38 us do piso de banda da uniao: ~77 % do tempo do MoE e epilogo (escala por sub-bloco de 32 do
  IQ4_XS / Q4_K, `iq4_lut`, d_x por coluna, FMAs por (linha, coluna)), troca pela smem, arvore de somas, barreiras e
  a espera do D pelo G (`poll_g`), nao o mma nem a banda.
- O mma.sync ja esta la; tirar o int8 por f16 nao muda a conta: o epilogo por sub-bloco e que e caro, e ele existe nos
  dois. Um caminho relaxado que ganhe teria de **dobrar a escala no peso** (desquantizar w = d (ls - 32) lut[q] para
  f16 uma vez e acumular em f32 a linha inteira, sem epilogo por sub-bloco) e ainda assim o teto e ~1 ms em V(4).
- `cp.async` para a smem em G (a sugestao da Fase 1b) nao resolve o que sobra: na fase G so ha ~15 KB livres na smem
  (hcb entre as tabelas e o X), menos que meia unidade (34,8 KB), e o que falta nao sao bytes em voo.

**Invariantes:** 0 warnings; `cargo test --release --workspace` verde (com KING_MODEL); vcheck bit a bit acima;
`--spec` identico ao T = 1 nos 6 workloads com lookup; golden 906/1000; PPL 2,3597. `server-check.py` com
`KING_SPEC=1` nao foi rodado nesta fase (o servidor nao mudou e o kernel e bit a bit).

**O que falhou (revertido)**
- Prefetch L2 do hc (stage_l2): V(4) 13,37 -> 13,59.
- Pular as reds das colunas extras (hack, so para medir): 13,72; o tempo das reds vira espera em outra barreira.
- Empacotar 2 colunas num red u64 de ponto fixo: rejeitado sem medir (estouro de faixa corromperia tokens).
- Fundir a atencao das colunas num passe: limitado pela smem (q8 de 8 KB por coluna).

**Conclusao e proximo passo.** Nenhum trecho sozinho segura o V(4): o lancamento e uma cadeia de centenas de esperas
de grade com trabalho por coluna em cada uma, e o que se tira de um trecho reaparece em espera no seguinte. Os ~4 ms entre
o V(4) atual e o alvo de 8-9 ms estao espalhados: atencao das colunas (~1 ms acima de uma leitura do KV por coluna),
HC (~1,7 ms), epilogo do MoE (~1 ms no maximo) e cabeca (~0,5 ms). O proximo passo util e reestruturar, nao ajustar:
(1) MoE com a escala dobrada no peso em f16 (relaxado, atras da flag 128) para cortar o epilogo; (2) HC das NC colunas
com menos reducoes de grade; (3) atencao QSA das colunas lendo o KV uma vez para as NC (hoje cada coluna faz o seu
`ix_select` e o seu passe). Cada um com o criterio de fidelidade acima.

### Fase 1f: HC das colunas sem conflito de banco (2026-12-07, branch `ke-vt3`): **V(4) fundo 13,20 -> 12,51 ms, curto 11,14 -> 10,47; alvo de 10,5 no fundo nao atingido**

Objetivo: V(4) fundo (q4_0, ctx 32768, deep-edit 29k) de 13,23 para <= 10,5 ms (idealmente ~9), com a verificacao livre
de bit a bit no modo padrao e `QR_VERIFY_EXACT=1` (flag 128) mantendo o exato. Ordem combinada: HC com menos reducoes de
grade, escalas do MoE, cabeca/QSA e, se 10,5 nao couber no lancamento unico, uma estimativa de tirar a verificacao dele.
**O que entrou e bit a bit** (commit 891d361, so NC > 1; o T = 1 tem SASS identico ao de `main`) e nenhum kernel relaxado
virou padrao: o unico que ganhou tempo errou demais nos logits (abaixo).

**O achado: o HC das NC colunas era limitado por conflito de banco na smem, nao por reducoes de grade.** Perfil V(4) fundo
(`QR_S6_PROF=1 QR_S6_PROF_VER=1`, us por lancamento, media dos donos) contra o T = 1: o HC custava ~+1,7 ms e o tempo nao
estava nas esperas E1/E2 (que sao dos aux, esperando os donos), mas no proprio trabalho por coluna:
- combine + hc_down: cada coluna lia o seu x em `x64 + j*4*32 + (pc & 3)*32`, as NC colunas no mesmo banco (passo de 128
  floats): 4 enderecos distintos por banco num warp, conflito de 4 vias. Passo por coluna agora `XC = 4*36` e por stream 36.
- hc_up (`q6qn`): as leituras de lo nos deslocamentos 0, 16, 128 e 144 floats caiam em conflito de 2 vias; lo e gravado e
  lido com o indice permutado `LOP(i) = i ^ (((i >> 7) & 1) << 3)` (`q6qn<NC, true>`).
- gate em `x64` transposto (`j*128 + (r & 3)*32 + (r >> 2)`), lido sem conflito no estagio `a`; difusao das imagens int8
  com as 4 bytes num store de 32 bits.

| trecho (us por lancamento, V(4) fundo) | antes | depois |
|---|---|---|
| combine + hc_down (misturador) | 772 | 505 |
| combine + hc_down (ffn) | 528 | 275 |
| hc_up + a (misturador) | 288 | 221 |
| difusao (misturador) | 154 | 132 |
| total dentro do lancamento | 12786 | 11949 |

**V(T) antes/depois** (`--vcheck 2,3,4,6,8`, 240 passos, ms, media de 2 rodadas intercaladas; base = `main` e2dc343;
desktop em 1311 MiB)

| | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|
| fundo, base | 9,252 | 11,161 | 13,202 | 17,127 | 20,517 |
| fundo, Fase 1f | 8,969 | 10,749 | 12,505 | 16,169 | 19,367 |
| curto, base | 8,347 | 9,731 | 11,136 | 14,185 | 16,794 |
| curto, Fase 1f | 8,008 | 9,278 | 10,465 | 13,176 | 15,484 |

-3,1 % em V(2) a -5,6 % em V(8) no fundo, -4,1 a -7,8 % no curto; o ganho cresce com T porque o conflito era por coluna.

**T = 1:** o SASS de `s6_run`, `s6_run_long`, `s6_run_q4` e `s6_run_long_q4` compilado de e2dc343 e de 891d361 com os
flags do build.rs (`-O3 -lineinfo -fmad=false`, sm_86) e identico instrucao a instrucao (20824 / 27760 / 23048 / 31448
linhas). Mesmos ids e mesmo tempo por construcao. Golden 906/1000 e PPL 2,3597 (ctx 4096, 4 chunks), iguais; T = 1 no vcheck exato 5,442 ms fundo, 4,829 ms curto.

**Fidelidade:** o kernel e bit a bit. Em todas as rodadas do A/B (240 posicoes por T, fundo e curto) e com
`QR_VERIFY_EXACT=1` (fundo q4_0 deep-edit e curto f16, T = 2, 4, 8, 600 posicoes cada) os ids, as entradas da cabeca e os logits sao iguais aos do T = 1 (|dif| 0,0000, argmax
100 %).

**Especulativo, lookup** (`king --spec`, base e Fase 1f intercalados, q4_0, ctx 32768, 300 tokens)

| workload | base | Fase 1f | aceitos, tokens/passo (Fase 1f) |
|---|---|---|---|
| `deep-edit` | 340,6 t/s (1,87x) | 359,7 (1,99x) | 100 %, 7,64 |
| `deep-explain` | 179,6 (0,99x) | 180,2 (1,01x) | 39 %, 2,00 |
| `deep-new` | 192,0 (1,05x) | 196,1 (1,07x) | 57 %, 3,21 |

Tokens identicos ao T = 1 nos 3. O `deep-edit` passa de 1,99x; os de baixa aceitacao quase nao mudam, porque passam a
maior parte dos tokens no T = 1.

**O que falhou (revertido)**
- **HC da camada seguinte encaixado no MoE** (hc_up da proxima camada estagiado na smem logo depois do G): V(4) 12,533 ->
  12,498, no ruido. A espera E6 cai 80 us, mas o D sobe 116: a smem e as leituras que sairam do caminho critico do HC
  entram no do MoE.
- **MoE com acumulacao inteira (relaxado, atras da flag 128)**: `rowsm<23,NC,4,true>` acumulando `(ls - 32) * c` em
  inteiro por sub-bloco e uma escala de x por 256 valores (amax entre um par de warps) na difusao do misturador, em vez
  da escala por 32. V(4) 12,533 -> 12,448 (-85 us; G 1911 -> 1817 us por lancamento). Fidelidade inaceitavel: |dif| no
  top-8 do T = 1 com media 0,34, p99 2,85 e max 3,30 logits. Cortar ~25 % das instrucoes do epilogo do G compra ~5 % do
  G; a escala de x por 256 e que custa a precisao. O diff ficou em `logs/vt3/rx1-moe-int.diff`.
- A dica do estudo do llamAmpere (verificar o GDN com o estado em registradores atravessando as T colunas) ja esta no
  King: o delta rule le o estado uma vez, passa as NC colunas em registradores e grava so a coluna 0. Os "+4,4 ms do GDN"
  da Fase 1e eram a soma de todos os trechos das 30 camadas GDN (HC e MoE incluidos), nao a regra delta.

**Onde o tempo esta agora** (V(4) fundo, 11949 us dentro do lancamento): MoE G + D 3343 us (28 %), HC ~1850 de trabalho mais
~300 de esperas E1/E2, misturador (linhas q/k, v/z, gate) ~1730, atencao das 4 colunas (scores + softmax/V) 1519, cabeca 837, router + top-k
~515, espera E6 ~470. Nenhum desses cai muito sem mudar a forma do lancamento: o MoE ja esta em tensor cores e a parte
cara e o epilogo por sub-bloco de 32 (Fase 1e); a atencao QSA de cada coluna ja le o KV uma vez por coluna.

**Estimativa: verificacao fora do lancamento unico (nao implementado).** Kernels mma separados por camada, como no
QEngine, para o MoE das T colunas:
- a uniao de ~21 experts por camada e ~36 MB de pesos (~1,7 MB por expert); a ~900 GB/s sao ~40 us por camada, ~1,7 ms
  por lancamento contra os ~3,3 ms de G + D de hoje: ganho bruto de ~1,2 a 1,6 ms;
- custo: ~80 lancamentos a mais por verificacao (2 por camada) com drenagem de grade de ~5 a 8 us cada, ~0,4 a 0,6 ms, e
  a perda da sobreposicao entre trechos que o lancamento unico tem hoje (aux e donos em fases diferentes);
- saldo provavel ~0,5 ms (V(4) fundo ~12,0 ms), longe dos 10,5. Chegar la exigiria tirar tambem atencao e misturador
  do lancamento, ou seja, um runner de verificacao separado; com o T = 1 a 5,4 ms e o V(4) a 2,3x, o retorno sobre o
  `deep-edit` (ja a 1,85x) seria pequeno e o dos workloads de baixa aceitacao, nulo.

**Deixado de fora:** a camada PLE com NC > 1 rele os ~41 MB de pesos PLE uma vez por coluna (~50 us por coluna);
juntar as colunas em pares cortaria ~0,1 ms em V(4) e ~0,25 ms em V(8). DFlash2 e king-server nao foram rodados (kernel
bit a bit; os ganhos de spec seguem do V(T)).

**Invariantes:** 0 warnings novos; `cargo test --release --workspace` verde (com KING_MODEL); os avisos do nvcc em s6.cu sao os mesmos 200 de e2dc343.

### Politica: k do DFlash2 pela confianca do drafter (2026-12-07, branch `ke-conf`): **+7 a +13 % em texto novo, 29k, greedy e T 0,8**

Objetivo: mais tokens aceitos por verificacao do DFlash2 em codigo novo e raciocinio (~29k de contexto, KV q4_0) sem
mudar a saida. A verificacao continua a mesma; so muda quantos rascunhos entram nela a cada passo.

**O que a regra antiga fazia.** k em {1, 2, 3} pela media movel da aceitacao por posicao (esquecimento 0,9, prior 0,7),
igual para todo passo, com sombra a cada 16. Ela nao ve que o drafter sabe quando esta seguro: o mesmo k vale para um
slot com 99 % de top-1 e para um com 40 %.

**O sinal.** A cabeca do drafter ja devolve os 16 maiores logits crus por slot (`Dflash::last_head`, sem sincronizacao a
mais). p1 = softmax do top-1 sobre os 16 (`dflash::conf_of`). Traco de coleta (king-server, `KING_SPEC_COLLECT=1
KING_SPEC_DK=7`: o drafter rascunha 7 em todo passo e o passo e sempre T = 1, entao cada slot fica resolvido contra o
token que de fato saiu; 12 pedidos, 20,6k tokens, deep-new e deep-explain com raciocinio off/high, chat e deep-edit,
T 0 e 0,8):

| p1 | < 0,3 | 0,3-0,5 | 0,5-0,65 | 0,65-0,8 | 0,8-0,9 | 0,9-0,95 | 0,95-0,98 | 0,98-0,99 | >= 0,99 |
|---|---|---|---|---|---|---|---|---|---|
| P(aceita slot 1) | 0,14 | 0,35 | 0,52 | 0,66 | 0,75 | 0,84 | 0,90 | 0,97 | 1,00 |
| P(aceita slot 2 \| slot 1) | 0,19 | 0,28 | 0,42 | 0,57 | 0,68 | 0,81 | 0,88 | 0,94 | 0,99 |

- **Bem calibrado**, perto da diagonal.
- **A mesma curva com T 0 e T 0,8.** A temperatura muda a frequencia de p1 alto, nao a aceitacao dado p1, entao nao
  precisa de calibracao por temperatura.
- O seletor esta desligado: o rascunho e o top-1 da cabeca e p1 e a confianca dele.

**A regra (`spec.rs`, `plan_conf`; so host).**
1. Rascunho de dk = 3, com p1 por slot. P(aceita) de cada slot sai de uma tabela [slot][balde de p1], com o prior acima e
   peso 20. Ela aprende online com cada slot tentado (inclusive pelo contrafactual) e esquece a 0,995.
2. k em {0} U KS que maximiza E_k - lambda * V(k + 1), com E_k = 1 + soma dos produtos das aceitacoes (Dinkelbach).
   lambda e a media movel (0,02) dos tokens/ms realizados, contando o custo do rascunho.
   - **k = 0 e uma saida valida**: se nenhum slot paga, o passo vira T = 1 sem pagar a verificacao.
   - O lookup curto entra na mesma conta e ganha se render mais.
3. **Portao.** Rascunhar custa ~1 ms mesmo quando k = 0. Ele so roda se o ganho medio do rascunho (media movel 0,1 de
   melhor valor - valor do T = 1) pagar 0,75 do custo dele; senao, um rascunho a cada 8 passos para reavaliar.
4. `KING_SPEC_CONF=0` volta a regra antiga. `KING_SPEC_DFORCE=1` continua verificando os dk rascunhos sempre.

**Simulador** (`tools/spec/sim_conf.py` sobre o traco; V(T) fundo 5,65 / 8,97 / 10,75 / 12,51 ... 19,37, rascunho
1,0 ms da cabeca da lista curta; t/s simulados):

| caso | T = 1 | regra antiga | **confianca** | oraculo |
|---|---|---|---|---|
| deep-new off T0 | 189,9 | 210,1 (2,23/passo) | **228,9 (2,55)** | 266,6 |
| deep-new high T0,8 | 176,6 | 189,3 (1,49) | **211,5 (2,10)** | 254,8 |
| deep-explain high T0 | 180,3 | 192,9 (1,63) | **218,4 (2,34)** | 263,9 |
| deep-explain off T0,8 | 177,0 | 173,2 (1,02) | **195,8 (1,96)** | 239,6 |
| chat high T0 | 177,0 | 173,7 | 184,4 | 234,6 |
| deep-edit off | 377,3 | 386,0 | 382,8 | 392,0 |

- **Ganho sobre a regra antiga:** media geometrica de +10 % nos 12 casos (+12 % sem chat e deep-edit).
- **Robustez:** deixando um prompt de fora da calibracao, +8,7 %.
- **Margem:** o oraculo (k otimo por passo, sabendo a resposta) fica +34 % acima da regra antiga.

**Medido** (king-server, main a70a5e3 + esta branch, q4_0, ctx 32768, 1500 tokens, semente 7 no T 0,8; t/s e
tokens/passo):

| caso | regra antiga | confianca | x |
|---|---|---|---|
| deep-new off T0 | 209,3 (2,30) | 223,6 (2,59) | **1,07** |
| deep-new off T0,8 | 200,5 (1,98) | 220,3 (2,59) | **1,10** |
| deep-new high T0 | 203,4 (1,74) | 218,3 (2,07) | **1,07** |
| deep-new high T0,8 | 188,3 (1,55) | 200,5 (2,07) | **1,06** |
| deep-explain off T0 | 180,1 (1,35) | 192,0 (1,73) | **1,07** |
| deep-explain off T0,8 | 171,8 (1,07) | 186,3 (1,82) | **1,08** |
| deep-explain high T0 | 194,8 (1,68) | 212,5 (2,35) | **1,09** |
| deep-explain high T0,8 | 176,1 (1,26) | 198,6 (2,15) | **1,13** |
| chat high T0 / T0,8 (3000 tokens) | 190,3 / 187,2 | 192,3 / 192,2 | 1,01 / 1,03 |
| deep-edit off T0 / T0,8 | 374,4 / 367,9 | 374,9 / 365,6 | 1,00 / 0,99 |

- **Ganho:** media geometrica de +8,4 % nos 8 casos de texto novo.
- **Ids:** iguais aos do T = 1 em todos os greedy.
- **Rodadas usadas.** A tabela so usa rodadas limpas:
  - regra antiga: a 3a, mais os 2 primeiros pedidos da 1a e da 2a;
  - confianca: a 1a, a 2a e os 4 primeiros pedidos da 3a.
  - O resto ficou de fora (ver "Ruido do V(1)" abaixo). Brutos em `logs/conf/m-*.json|log`.

`king --spec` (greedy, 600 tokens, 2 rodadas com a ordem trocada, x sobre o T = 1 do mesmo processo, tokens identicos
ao T = 1 conferidos pelo proprio exemplo):

| prompt | regra antiga | confianca |
|---|---|---|
| deep-new | 184,7 / 183,3 t/s (1,01x / 1,00x) | **207,1 / 207,8 (1,13x / 1,13x)** |
| deep-explain | 178,4 / 176,1 (0,97x / 0,96x) | **197,0 / 197,5 (1,07x / 1,08x)** |
| deep-edit | 362,3 / 362,6 (1,97x) | 362,9 / 364,0 (1,98x) |

O custo medio do rascunho caiu de 1,2-1,3 ms para 1,0-1,1 ms: o portao corta os rascunhos que nao seriam verificados.

**Ruido do V(1): um passo travado prendia a politica (corrigido).**
- **O que acontece.** O V(T) online e uma media movel 0,1. Em algumas subidas do server um passo T = 1 levou ~570 ms (o
  processo, uma vez nesse estado, fica com o passo T = 1 ~10 % mais lento ate o fim). O V(1) foi a 66 ms.
- **O efeito na politica.** Com o V(1) inflado, todo rascunho parece pagar. A politica deixa de dar passos T = 1, e sem
  eles a media nunca mais volta: 5 pedidos seguidos com "T=1 0 passos" e o DFlash2 a 44-57 %.
- **Nao e da regra.** Aconteceu com as duas, ao acaso (2 das 3 subidas da regra antiga, 1 das 3 da nova), e os clocks
  da GPU (1680-1830 MHz, limitados por potencia) eram os mesmos.
- **Conserto.** `observe_v` passa a aceitar cada amostra limitada a 2x a media atual: um passo travado move a media
  10 %, e nao 100x.

**Custo que um trecho lento inflou nao voltava (corrigido em 2026-12-10, branch `ke-polfix`).**
- **O caso (log do usuario).** king-server com ctx 256000 e so ~1 GiB de VRAM livre. Num pedido, ~1170 rascunhos de 3
  sairam a ~14 ms cada (o normal e ~1,1; a VRAM no limite, o WDDM paginando). O custo do rascunho de 3 foi a 6,63 ms e o
  V(4) de ~13,8 a 16,7 ms.
- **Por que nao voltava.** O limite de 2x por amostra so segura um passo isolado; um trecho lento longo leva a media
  junto. Passado o trecho, o tamanho caro deixa de ser escolhido, nao e mais medido e a estimativa fica parada:
  `rascunhos de 3` congelou em 2784 pelo resto da sessao, com mais passos T = 1 nos pedidos seguintes. O custo do
  rascunho por tamanho nem tinha o limite de 2x.
- **Conserto (`observe` em `spec.rs`).** O custo do rascunho por tamanho e o V(T) usam a mesma media movel com o limite
  de 2x. Cada tamanho sem amostra ha mais de 64 observacoes anda 2 % por observacao para o tamanho medido agora, vezes
  a razao dos priors (`d_cost0`, a tabela inicial do V(T)). O de 3 a 6,63 ms volta a ~1,1 em ~250 rascunhos de 7 e
  volta a ser escolhido (`stale_cost_recovers`).
- **Sem mudanca no caso normal.** O `deep-edit` (29k, q4_0, ctx 32768, 1500 tokens) mede o mesmo antes e depois, com
  ids iguais: T 0 375,2 -> 376,8 t/s, T 0,8 371,8 -> 373,7. Com o `.env` do usuario (ctx 256000, `QR_GDN16=1`, mmproj,
  folga 1024) o main mede 372,8 / 375,1: a lentidao do log era a VRAM, nao o motor.

**Achado: a saida amostrada nao e invariante a politica (pre-existente; corrigido em 2026-12-07, branch `ke-samp`).**
- **O caso.** `deep-new/high/T0,8` (semente 7) diverge do T = 1 no token 259 com a regra antiga (2a rodada), com a
  nova e com `QR_VERIFY_EXACT=1`. A 1a rodada da regra antiga nao diverge. `deep-explain/high/T0,8` diverge no 459 em
  algumas rodadas.
- **A causa: a cabeca das colunas da verificacao usava a triagem greedy (k' = 1) tambem no sampling.**
  - O passo T = 1 amostrado roda a triagem de 5 bits com k' = top_k + 1 (`HeadScr::kprime`): os 40 do top-k sao
    reavaliados exatos.
  - A verificacao passava `HeadScr::flags(1)` e `launch_v` greedy sempre. A linha cujo limite nao alcanca o 1o fica
    -inf.
  - O softmax do top-k perde essa massa e a CDF da coluna sobe. O argmax nao muda, por isso o greedy (e o `--vcheck`)
    continuava bit a bit.
  - Basta o uniforme cair nessa faixa. Token 259 do deep-new, semente 7: u = 0,300462; no T = 1, 18817 tem p = 0,2992
    e 283 tem 0,2883, entao o T = 1 sorteia 283. A coluna, sem cauda, sobe 18817 para >= 0,3005 (faltou >= 0,42 % da
    massa) e sorteia 18817.
  - Token 459 do deep-explain, semente 7: u = 0,842996 contra a CDF de 0,8315 ate o 4o (12443) e de 0,9036 ate o 5o
    (7062). A coluna sorteia o 4o.
- **Por que depende da politica.** So diverge o token sorteado numa coluna da verificacao. Um passo T = 1 usa a
  cabeca certa. A politica decide se a posicao 259 cai num passo T = 1 ou numa coluna: por isso a 1a rodada da regra
  antiga passa.
- **Reproducao deterministica** (o CLI monta o prompt como o server e consome o RNG como ele):
  `QR_VSAMP_K1=1 KING_SPEC_DFORCE=1 king --kv q4_0 --ctx 32768 -n 1500 --spec --temp 0.8 --seeds 7 --chat high
  --prompt logs/at/prompts/deep-new.txt`. Os 1500 ids saem iguais aos do `ab-new-1` do server, com a divergencia no
  259. Com deep-explain, a mesma coisa no 459.
- **Conserto.**
  - `verify` escolhe o k' das colunas como o passo T = 1: o maior `kprime` das colunas; 0 (cabeca cheia em cada coluna,
    `launch_full`) se alguma pede.
  - Novas entradas `s6_hscr5_v{2,3,4,6,8}`: as n colunas num lancamento, com o passo A de 5 bits e o k'-esimo
    (`head_scrN<NC, B5>`, sem o passo B).
  - O greedy continua no `s6_hscr_v{n}` de antes. `QR_VSAMP_K1=1` volta ao comportamento antigo, so para reproduzir.
- **Verificacao.**
  - `king --spec --temp` tem de dar os mesmos tokens do T = 1 amostrado, semente a semente (`--seeds`, `--chat`,
    `--top-k`, `--top-p`, `--min-p`, `--penalty`; `KING_SPEC_IDS` grava os ids).
  - Identico em 1500 tokens com a correcao, 29k, q4_0: deep-new x {7, 1, 2} (DFORCE) e x {7, 3, 4, 5} (politica);
    deep-explain x {7, 1, 2, 3} (DFORCE e politica); deep-edit x {7, 1}; rust T 1,5 sem top-p/min-p x {7, 1, 2};
    penalidade 1,1 (cabeca cheia nas colunas) x {7, 1} em 800, amostrado e em T 0.
  - Sem ela (`QR_VSAMP_K1=1`): deep-new 7 no 259; deep-explain 7 no 459 e 2 no 573; rust T 1,5 nas 3 sementes (684,
    981, 687); penalidade 1,1: 7 no 496 e 1 no 122.
  - Teste `verify_sampled_matches_t1` (head.rs, KV f16): 3 configuracoes x 63 colunas iguais ao T = 1. Com
    `QR_VSAMP_K1=1` falha no token 7 (T 1,5).
  - Golden 906/1000; `--vcheck 2,3,4,6,8` 0 ids e 0 entradas da cabeca diferentes.
- **Custo.**
  - Sem penalidade, nenhum mensuravel. deep-explain com so o DFlash2 e DFORCE da os mesmos tokens e as mesmas
    546 / 566 verificacoes nos dois. Semente 1: 193,0 / 191,6 t/s contra 193,6 / 192,0 do antigo. Semente 3:
    185,8 contra 186,0 (uma rodada a 179,2).
  - Com penalidade, a cabeca cheia em cada coluna (como no passo T = 1) custa ~6 %: deep-new, semente 7, 148,5 contra
    158,0 t/s com 353 / 355 verificacoes. O antigo era mais rapido porque sorteava de outra distribuicao.
  - O greedy nao muda: continua no `s6_hscr_v{n}`.

**Descartado**
- **Aquecimento da regra antiga** (prior 0,75 e/ou sombra a cada 4 ou 8): 0,98-1,00x no sim.
- **dk 5 ou 7 com a confianca:** o rascunho mais longo custa mais do que os slots 4+ rendem (aceitacao ja < 0,5 ali).
- **Razao (1 + E) / (V + d) no lugar de lambda:** um pouco pior no sim.
- **Portao a cada 1-4 passos:** igual ao de 8.
- **Calibracao por temperatura:** a curva e a mesma.

**Invariantes:** 0 warnings. `cargo test --release -p king-model --lib spec` tem 13 testes, 5 deles novos:
- k por passo;
- o portao fecha;
- a calibracao aprende;
- DFORCE mantem k;
- outlier do V(1).

A linha `prompt` do king-server agora mostra `greedy` ou `T/top_k/top_p/min_p` e a penalidade.

**Reproducao**
```sh
# traco de coleta (dk = 7, todo passo T = 1) e simulador
KING_SPEC_COLLECT=1 KING_SPEC_DK=7 KING_SPEC_TRACE=logs/conf/trace1.txt KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock \
  sh tools/gpulock.sh sh tools/spec/srv.sh target/release/king-server.exe collect1
python tools/spec/sim_conf.py logs/conf/collect1.json --trace logs/conf/trace1.txt --cd 1.0
# A/B no server (uma subida por regra, sob o lock) e relatorio
KING_SPEC_CONF=0 KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/spec/srv.sh target/release/king-server.exe old 1500
KING_SPEC_CONF=1 KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/spec/srv.sh target/release/king-server.exe new 1500
python tools/spec/ab_report.py logs/conf/old logs/conf/new
# CLI, greedy, tokens conferidos contra o T = 1
KING_SPEC_CONF=1 KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2 KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh \
  target/release/examples/king --kv q4_0 --ctx 32768 -n 600 --spec --prompt E:/DEV/King/logs/at/prompts/deep-new.txt
```

### Fase 1g: o degrau de entrar no NC > 1 (2026-12-07, branch `ke-v2prof`): **degrau medido e decomposto; nenhuma correcao bit a bit ficou mais rapida, kernel inalterado**

Objetivo: achar e cortar o custo fixo de entrar no modo de verificacao (NC > 1). O V(T) cresce ~1,8 ms por coluna a partir
de T = 2, mas o V(2) fica ~3,5 ms acima do T = 1: sobram ~1,7 ms de "degrau" que nao sao conta de coluna. Exigencia:
bit a bit contra o T = 1 e T = 1 sem piorar (SASS e tempo). **Resultado: o degrau esta medido e decomposto abaixo, mas a
unica correcao que ganhou no perfil perdeu sem ele e foi revertida. Nada mudou em `s6.cu` nem em `s6.rs`.**

**O degrau sem perfil** (`--vcheck 2,3,4,6,8`, 240 passos, ms, media de 2 rodadas intercaladas; `main` fd7c019; desktop em 1455 MiB):
degrau = (V(2) - T1) - (V(3) - V(2)).

| | T = 1 | V(2) | V(3) | V(4) | V(2) - T1 | V(3) - V(2) | degrau |
|---|---|---|---|---|---|---|---|
| fundo (q4_0, ctx 32768, deep-edit 29k) | 5,397 | 8,943 | 10,749 | 12,499 | 3,546 | 1,806 | **1,740** |
| curto (f16, ctx 4096) | 4,795 | 8,011 | 9,344 | 10,452 | 3,216 | 1,333 | **1,883** |

**Onde esta** (fundo, `QR_S6_PROF=1 QR_S6_PROF_VER=1`, us por lancamento, media dos 64 donos por trecho, somas das 30
camadas GDN / 10 de atencao; o degrau dentro do lancamento e 1717 us, e o perfil infla o V(2) em ~0,25 ms; ver abaixo):

| trecho | T = 1 | V(2) | V(3) | degrau |
|---|---|---|---|---|
| GDN, misturador linhas q/k (`rowsm<13,NC,4>`, q pela L2 contra q em smem + dp4a no T = 1) | 247 | 670 | 655 | **+438** |
| espera E6 (donos esperando o MoE dos aux), GDN + atencao | 171 | 471 | 471 | **+300** |
| MoE gate/up + h (G), GDN + atencao | 722 | 1379 | 1616 | **+420** |
| MoE down (D), GDN + atencao | 316 | 837 | 1164 | **+194** |
| espera E5 + top-k, router, E4 (GDN + atencao) | 251 | 527 | 584 | +220 |
| atencao: q + k/v novos e espera do grupo | 147 | 352 | 364 | +192 |
| GDN conv + regra delta; ssm_out + rms | 558 | 746 | 850 | +83 |
| cabeca | 379 | 452 | 654 | -128 |
| resto (HC, difusoes, E1/E2, scores/softmax da atencao) | | | | -2 |
| **total dentro do lancamento (aux)** | **5239** | **8694** | **10432** | **1717** |

Leitura: o degrau e quase todo **troca de caminho**, nao conta de coluna. Com NC > 1 o misturador e o MoE saem do dp4a
com o peso na smem/registradores do T = 1 para o `rowsm` (IMMA m16n8k32), que tem n = 8 fixo: para 2 colunas paga 8 e
o epilogo por sub-bloco. E os aux, que carregam o shared expert, terminam o MoE mais tarde (atraso do fim do MoE dos
aux 17 / 57 / 97 us em T = 1 / 2 / 3), o que vira +300 us de espera E6 nos donos. Fora do lancamento ha mais ~0,3 ms de
degrau no perfil (parede menos lancamento: 0,17 / 0,47 / 0,45 ms em T = 1 / 2 / 3: commit, hscr, accept, copias), nao
decomposto.

Achado lateral (em aberto): ha ~6-7 us por camada GDN de latencia de DRAM no inicio do misturador com NC > 1 que muda de
lugar conforme o codigo: vai para a primeira operacao que toca a DRAM depois da difusao (adiar as cargas do conv a levou
para o `rowsm`; acelerar q/k a levou para v/z). Nao e o prefetch de q na L2, nem o de k, nem a forma do GEMV.

**O que foi tentado (revertido)**
- **`rowsn<TY,G,NC>` para NC <= 3** (o `rows` dp4a do T = 1 com o tile lido uma vez para os registradores e o
  `unit_dot8` rodando NC vezes; q prefetchado na hcb como no T = 1; v/z tambem pelo `rowsn` com o `stage` do hc_down
  antes). Bit a bit: `QR_VERIFY_EXACT=1`, `QR_VREJ` 0/1/2, fundo e curto, T = 2, 3, ids e entradas da cabeca iguais,
  |dif| 0,0000; golden 906/1000; PPL 2,3597; SASS de `s6_run`, `s6_run_long`, `s6_run_q4`, `s6_run_long_q4`, `s6_run4`,
  `s6_run_long_q4_4` e `_8` identico ao de `main`. Mas o tempo, sem perfil e com binarios limpos:

| | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|
| fundo, `main` | 8,943 | 10,749 | 12,499 | 16,105 | 19,344 |
| fundo, `rowsn` | 9,185 | 10,837 | 12,499 | 16,108 | 19,316 |
| curto, `main` | 8,011 | 9,344 | 10,452 | 13,196 | 15,562 |
| curto, `rowsn` | 8,336 | 9,491 | 10,478 | 13,169 | 15,483 |

  +0,24 / +0,33 ms em V(2), +0,09 / +0,15 em V(3); V(4+) e T = 1 iguais (codigo nao alcancado). Perfil dos dois binarios
  limpos: o q/k cai 666 -> 503 us como esperado, mas **todo o resto do lancamento sobe**, inclusive as camadas de atencao
  que o diff nao toca (+125 us): E6 +86, conv +57, hc_down do ffn +36, li/lo +24; dentro do lancamento 8680 -> 8919 us.
  A causa e a alocacao de registradores: com 512 threads por bloco o teto e 128 registradores, e o corpo NC > 1 ja
  derrama; o frame de pilha de `s6_run2` foi de 656 para 840 B e o de `s6_run_long_q4_2` de 720 para 832 B
  (`cuobjdump --dump-resource-usage`). `rowsn` `__noinline__` (856 B: o ABI da chamada salva os vivos) e so q/k pelo
  `rowsn` (832-840 B) dao o mesmo. Diff em `logs/v2p/rowsn-nc3.diff`.
- **Por que o perfil mentiu:** as variantes foram comparadas num binario com chave de runtime (`QR_S6_XP`), e a chave
  sozinha ja muda a alocacao do kernel inteiro: o caminho "base" desse binario (x0) gastava 9121 us dentro do lancamento,
  contra 8680 do `main` limpo. O `rowsn` ganhava de um base piorado. Alem disso `QR_S6_PROF` infla o V(2) em ~0,25 ms
  (9,19-9,24 contra 8,94) e quase nao mexe no T = 1.
- No mesmo binario de chave, todos sem ganho: `rows` por coluna para q/k; sem o prefetch de q na L2; k prefetchado na L2;
  cargas do conv adiadas; `rowsn` so em v/z; `rowsn` em NC = 4 (V(4) +0,19 ms).

**Licoes para a proxima rodada**
- A/B de NC > 1 so entre builds limpos e sem `QR_S6_PROF`; o perfil serve para achar o trecho, nao para decidir.
- Antes da GPU, olhar o STACK de `s6_run2/3` e `s6_run_long_q4_2/3` no cubin (nvcc com os flags do build.rs +
  `cuobjdump --dump-resource-usage`): mudanca que sobe o STACK paga no lancamento inteiro.
- O que sobra para cortar o degrau passa por pressao de registradores, nao por GEMV mais rapido: tirar estado vivo do
  corpo NC > 1 (mover para a smem) ate o STACK cair; reequilibrar o shared expert dos aux no NC > 1 (os +300 us de E6);
  e decompor os ~0,3 ms fora do lancamento.

**Reproduzir** (cada medida sob `KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh ...`, com KING_MODEL):
- V(T): `king --kv q4_0 --prompt E:/DEV/King/logs/vt2/prompts/deep-edit.txt --ctx 32768 --vcheck 2,3,4,6,8 -n 240`
  (fundo) e `king --ctx 4096 --vcheck 2,3,4,6,8 -n 240` (curto).
- Perfil: o mesmo fundo com `--vcheck 2 -n 96` e `QR_S6_PROF=1` (T = 1) ou `QR_S6_PROF=1 QR_S6_PROF_VER=1` (V(2); V(3)
  com `--vcheck 3`).
- Pilha: `nvcc -cubin -gencode=arch=compute_86,code=sm_86 -O3 -std=c++17 -lineinfo -fmad=false -Xcompiler
  /Zc:preprocessor -I. s6.cu` em `crates/king-cuda/kernels` e `cuobjdump --dump-resource-usage s6.cubin`.

**Invariantes:** `s6.cu` e `s6.rs` iguais a `main` (so docs neste branch).

### Politica: tamanho do rascunho do DFlash2 pela confianca (2026-12-07, branch `ke-k6`): **king-server: codigo +1 a +6 %, texto novo curto +5 a +7 %, resto neutro; saida identica ao T = 1**

Objetivo: em codigo novo com aceitacao alta (sessao do usuario: 2,5k de contexto, 91 %, 3,55 tokens/passo, 243 t/s;
10,6k, 92 %, 3,52, 231 t/s) a regra do `ke-conf` para em k = 3 porque o rascunho e sempre de 3. Deixar o rascunho crescer
ate 7 quando o drafter esta seguro, sem perder nos casos de aceitacao baixa.

**Aceitacao por slot.** Traco de coleta (`KING_SPEC_COLLECT=1 KING_SPEC_DK=7`, king-server, q4_0, raciocinio off, greedy e
T 0,8). Os prompts sao novos (`tools/spec/mk_code.py`): um arquivo do repo com 2k a 10k tokens e um pedido de codigo novo,
so codigo na resposta. P(aceita j | aceitou j - 1):

| caso | ancoras | 1 | 2 | 3 | 4 | 5 | 6 | 7 | P(r >= 5) | P(r = 7) |
|---|---|---|---|---|---|---|---|---|---|---|
| code-py2k (3,3k) T 0 | 1493 | 0,90 | 0,87 | 0,86 | 0,85 | 0,84 | 0,83 | 0,80 | 0,48 | 0,32 |
| code-py2k T 0,8 | 1496 | 0,90 | 0,87 | 0,85 | 0,85 | 0,83 | 0,84 | 0,79 | 0,47 | 0,31 |
| code-rs4k (4,6k) T 0 | 1495 | 0,86 | 0,85 | 0,84 | 0,84 | 0,85 | 0,82 | 0,81 | 0,44 | 0,29 |
| code-rs4k T 0,8 | 1493 | 0,90 | 0,86 | 0,86 | 0,86 | 0,83 | 0,83 | 0,83 | 0,47 | 0,32 |
| code-rs6k (6,4k) T 0 | 1038 | 0,75 | 0,65 | 0,61 | 0,61 | 0,59 | 0,58 | 0,59 | 0,11 | 0,04 |
| code-rs6k T 0,8 | 1292 | 0,77 | 0,70 | 0,68 | 0,65 | 0,62 | 0,68 | 0,67 | 0,15 | 0,07 |
| code-rs10k (11,6k) T 0 | 1493 | 0,86 | 0,81 | 0,79 | 0,79 | 0,80 | 0,81 | 0,77 | 0,35 | 0,22 |
| code-rs10k T 0,8 | 1497 | 0,85 | 0,83 | 0,83 | 0,80 | 0,81 | 0,78 | 0,81 | 0,38 | 0,24 |
| todos | 11297 | 0,86 | 0,82 | 0,81 | 0,81 | 0,81 | 0,81 | 0,79 | 0,37 | 0,24 |

- Em codigo, a aceitacao condicional e **plana do slot 1 ao 7**: o drafter nao piora no fundo do bloco. Um rascunho de 7
  e aceito inteiro em ~1 de cada 4 passos.
- **Dado p1, a calibracao e a mesma em todos os slots**: P(aceita | p1 >= 0,99) = 0,99-1,00 do slot 1 ao 7; no balde
  0,8-0,9, 0,66-0,75. O que cai com o slot e a frequencia de p1 alto, nao a aceitacao dado p1.
- A tabela P1_PRIOR passa a ter 7 linhas. As 2 do `ke-conf` foram refeitas com os 20 fluxos (12 antigos e 8 de codigo); as
  5 novas saem so do traco de codigo.
- Nestes prompts a aceitacao media e ~85 % por slot, abaixo dos 91-92 % da sessao do usuario. Nos trechos de 90-95 % o
  ganho e maior (abaixo).

**Custos** (q4_0, `king --vcheck 2,3,4,6,8 -n 240`; todos bit a bit com o T = 1):

| | V(1) | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|---|
| code-py2k (3,3k) | 5,33 | 8,77 | 10,41 | 12,05 | 15,48 | 18,32 |
| code-rs10k (11,6k) | 5,41 | 8,83 | 10,43 | 12,13 | 15,42 | 18,50 |

- Rascunho (`dflash_run --w int8 --head list --bench 500`, propose + observe): dk 3 **1,050 ms**, dk 5 **1,245**,
  dk 7 **1,544**. Cada slot a mais custa ~0,12-0,15 ms.
- V(8) - V(4) = 6,3 ms por 4 slots. Com lambda ~ 0,25 tok/ms, k = 7 paga quando os slots 5-7 rendem juntos mais de ~1,6
  token esperado.

**A regra (`spec.rs`, `pick_dk` e `plan_conf`; so host).**
1. O tamanho do rascunho dsz em {3, 5, 7} e escolhido **antes** de rascunhar. O teto e `KING_SPEC_DK`, padrao 7 na regra
   por confianca.
   - A estimativa das aceitacoes do proximo rascunho e a media movel (DK_EMA = 0,5) das aceitacoes calibradas por slot
     dos rascunhos anteriores.
   - O slot alem do ultimo rascunhado repete o ultimo.
2. dsz maximiza valor(melhor k ate dsz) - lambda * custo_rascunho(dsz). O valor e o mesmo do `ke-conf`,
   E_k - lambda * V(k + 1). Em empate fica o menor.
3. Depois de rascunhar, o k do passo sai como antes: confianca do proprio rascunho, k em {0} U KS ate dsz.
4. O custo do rascunho e aprendido online por tamanho: media movel 0,1, prior 1,05 + 0,12 * (dsz - 3) ms. O portao de
   rascunhar usa o custo do tamanho escolhido.
5. `KING_SPEC_DK=3` prende o tamanho em 3, o que reproduz o `ke-conf`.
6. A linha `especulativo:` do king-server agora mostra V(6) e V(8), quantos rascunhos de 3/5/7 houve e o custo medido de
   cada tamanho.

**Simulacao** (`tools/spec/sim_k6.py`, razao contra a regra do `main` = dk 3 fixo). Codigo com o V(T) de codigo; os 12
fluxos do `ke-conf` (deep-new, deep-explain, chat, deep-edit a ~29k) com o V(T) fundo:

| regra | codigo (geo) | code-py2k T 0 | code-rs10k T 0,8 | 29k (geo) | pior caso |
|---|---|---|---|---|---|
| **ema 0,5 (escolhida)** | **+3,7 %** | +6,5 % | +5,4 % | **+1,0 %** | 0,997 (chat T 0,8, deep-edit) |
| dk 7 fixo | +2,4 % | +7,5 % | +3,4 % | -0,7 % | 0,948 (code-rs6k), 0,956 (chat, explain) |
| oraculo (confianca do proprio passo) | +6,1 % | +9,6 % | +6,9 % | | |

Por janela de 64 passos, agrupadas pela aceitacao que a regra do `main` teria nos slots 1-3 (`--win 64`):

| aceitacao do `main` | < 0,70 | 0,70-0,80 | 0,80-0,85 | 0,85-0,90 | 0,90-0,95 | >= 0,95 |
|---|---|---|---|---|---|---|
| janelas | 21 | 36 | 26 | 33 | 26 | 22 |
| ema 0,5 x `main` | +1,7 % | +1,0 % | +2,6 % | +4,8 % | **+7,4 %** | **+10,9 %** |

O regime da sessao do usuario (91-92 %) cai nas duas ultimas colunas. O overhead do server (V(1) 6,28 e V(4) 13,83 na
sessao, ~1-1,7 ms acima do vcheck) pesa igual em todo passo e favorece k maior: com V(1) 6,28 e +1,73 ms nos outros V, a
faixa de 90-95 % sobe para ~+10 % no sim.

**A/B no king-server** (2026-12-08, sobre o `main` d810dae com o `ke-sub2k`; base = d810dae, novo = este branch; q4_0,
ctx 32768; duas rodadas intercaladas, a 1a antigo -> novo e a 2a novo -> antigo; `logs/k6/ab.sh`; t/s rodada 1 / 2;
x = rodada 2, porque na rodada 1 o antigo de codigo subiu lento, com V(1) 5,74-6,18 ms contra 5,42-5,59 na rodada 2):

| caso | antes | depois | x | tok/passo antes -> depois |
|---|---|---|---|---|
| code-py2k T 0 | 226,2 / 247,2 | 261,0 / 261,0 | **1,056** | 2,86 -> 3,31 |
| code-py2k T 0,8 | 232,9 / 243,7 | 253,0 / 252,2 | 1,035 | 2,88 -> 3,28 |
| code-rs4k T 0 | 230,5 / 247,8 | 255,7 / 255,1 | 1,029 | 2,66 -> 2,79 |
| code-rs4k T 0,8 | 224,7 / 236,2 | 247,7 / 247,6 | 1,048 | 2,67 -> 2,99 |
| code-rs6k T 0 | 190,8 / 205,9 | 204,9 / 208,4 | 1,012 | 1,68 -> 1,68 |
| code-rs6k T 0,8 | 192,1 / 202,8 | 206,7 / 207,3 | 1,022 | 1,93 -> 2,14 |
| code-rs10k T 0 | 214,1 / 226,9 | 233,5 / 234,0 | 1,031 | 2,58 -> 2,79 |
| code-rs10k T 0,8 | 209,5 / 221,2 | 229,9 / 230,2 | 1,041 | 2,48 -> 2,68 |
| curto: new (63 tok) T 0 | 276,4 / 277,1 | 297,3 / 296,8 | 1,071 | 3,01 -> 3,52 |
| curto: new T 0,8 | 244,8 / 247,2 | 259,9 / 257,4 | 1,041 | 2,33 -> 2,64 |
| curto: chat off T 0 (< 2048) | 198,2 / 200,5 | 198,9 / 200,3 | 0,999 | 1,41 -> 1,37 |
| curto: chat off T 0,8 | 195,1 / 197,7 | 194,0 / 197,9 | 1,001 | 1,40 -> 1,42 |

Casos do `ke-conf` (29k + chat high), **so a rodada 2**: na rodada 1 o lado novo inteiro rodou com a GPU mais lenta,
V(1) 5,97-6,18 ms e V(4) 13,3-14,1 contra 5,5-5,7 e 12,2-12,9 em todas as outras subidas. O V(1) e o passo T = 1, que
nao depende da politica.

| caso | antes | depois | x |
|---|---|---|---|
| deep-new off T 0 / T 0,8 | 222,6 / 218,3 | 237,9 / 227,8 | 1,069 / 1,044 |
| deep-new high T 0 / T 0,8 | 217,4 / 200,7 | 220,7 / 202,7 | 1,015 / 1,010 |
| deep-explain off T 0 / T 0,8 | 188,7 / 185,5 | 189,1 / 186,2 | 1,002 / 1,004 |
| deep-explain high T 0 / T 0,8 | 212,4 / 196,0 | 215,4 / 197,2 | 1,014 / 1,006 |
| chat high T 0 / T 0,8 (3000 tokens) | 188,9 / 190,9 | 185,0 / **175,9** | 0,979 / **0,921** |
| deep-edit off T 0 / T 0,8 | 374,3 / 361,5 | 373,1 / 360,3 | 0,997 / 0,997 |

- Ids iguais entre antes e depois em todos os pedidos (greedy e T 0,8 com semente).
- **chat high T 0,8 caiu nas duas rodadas** (175,1 e 175,9 contra 191,0 e 190,9). **Uma 3a rodada mostrou que e a subida
  do server, nao a regra** (`logs/k6/ab3.sh`, so chat high e deep-explain, ordem antigo, novo, novo, antigo):

  | subida | deep-explain off T 0 / T 0,8 | deep-explain high T 0 / T 0,8 | chat high T 0 / T 0,8 | V(1) |
  |---|---|---|---|---|
  | antigo 1 | 192,7 / 186,7 | 215,2 / 198,0 | 190,3 / 193,3 | 5,47-5,61 |
  | novo 2 | 193,5 / 188,1 | 216,5 / 198,7 | 191,1 / **192,4** | 5,47-5,70 |
  | novo 3 | 172,4 / 172,7 | 199,1 / 184,1 | 171,6 / 177,2 | **5,80-6,23** |
  | antigo 4 | 193,8 / 186,8 | 214,2 / 197,7 | 188,7 / 192,7 | 5,46-5,62 |

  - Logo depois do antigo, o novo empata nos 6 casos (0,996-1,008 com o antigo 1), chat high T 0,8 inclusive.
  - A subida "novo 3" e lenta em tudo, inclusive no passo T = 1, que nao depende da regra. Subidas lentas assim
    pegaram os dois binarios: antigo-code-1, novo-deep-1, o fim do novo-deep-2 e o novo 3.
  - Entre subidas boas, o antigo e o novo ficam dentro de 1 % em chat high e deep-explain.

**Identidade** (`king --spec`, `QR_VERIFY_EXACT=1`, 800 tokens, binario novo; `logs/k6/id.sh`): tokens identicos ao
T = 1 em greedy e em T 0,8 com as sementes 7, 1 e 2, em code-py2k (3,3k), code-rs10k (11,6k) e deep-new (29k). Rascunhos
de 5 e 7 aparecem em todos (p. ex. code-py2k greedy: 187/44/50, 3,96 tokens/passo, 1,34x). O chat curto (< 2048, 26 tokens de prompt) foi
conferido depois (`ID_PROMPTS=" " sh logs/k6/id.sh`): 1500 tokens identicos ao T = 1 em greedy (232 t/s, 1,15x) e
nas 3 sementes de T 0,8 (1,00-1,03x).

**Descartado**
- **dk 7 ou 5 fixo:** perde ate 5 % em code-rs6k, chat e deep-explain, onde a aceitacao baixa paga o rascunho longo a toa.
- **Proximo tamanho pelo ultimo rascunho so, sem media:** chat -2,5 % no sim. EMA 0,3 e 0,7 ficaram abaixo de 0,5.
- **Kernels de T = 5 e T = 7 (k = 4 e 6):** +0,1 % no sim; nao pagam o codigo.
- **Calibracao propria por slot:** a curva por p1 e a mesma em todos os slots; as linhas novas so servem de prior.

**Invariantes:** 0 warnings; `cargo test --release --workspace` verde, com KING_MODEL.
- `cargo test --release -p king-model --lib spec` tem 15 testes, 2 novos:
  - `conf_dk_by_confidence`: p1 0,999 leva o tamanho de 3 a 7 e k a 7; p1 0,6 fica em 3; `KING_SPEC_DK=3` prende em 3.
  - `conf_dk_cost_per_size`.
- `conf_calibration_learns` ignora os 3 ultimos passos, porque no fim da sequencia o rascunho tem menos de 3 slots.
- Verificacao, kernels e drafter iguais ao `main`.

**Reproducao**
```sh
# prompts de codigo e traco de coleta (dk = 7, todo passo T = 1)
python tools/spec/mk_code.py logs/k6/prompts
KING_PROMPTS="logs/k6/prompts;E:/DEV/King/logs/at/prompts" KING_CASES=code-py2k,code-rs4k,code-rs6k,code-rs10k,new \
KING_SPEC_COLLECT=1 KING_SPEC_DK=7 KING_SPEC_TRACE=logs/conf/trk6.txt KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock \
  sh tools/gpulock.sh sh tools/spec/srv.sh target/release/king-server.exe ck6 1500
python tools/spec/slots.py logs/conf/ck6.json logs/conf/trk6.txt
python tools/spec/sim_k6.py logs/conf/ck6.json logs/conf/trk6.txt --vt codigo --rules fix3,fix7,ema0.5,orac
python tools/spec/sim_k6.py logs/conf/ck6.json logs/conf/trk6.txt --vt codigo --rules fix3,ema0.5 --win 64
python tools/spec/sim_k6.py E:/DEV/King/logs/conf/collect1.json E:/DEV/King/logs/conf/trace1.txt --vt fundo --rules fix3,fix7,ema0.5
# A/B intercalado: rodada impar antigo -> novo, par novo -> antigo; uma subida por binario e grupo (codigo; casos do ke-conf)
KING_PROMPTS="logs/k6/prompts;E:/DEV/King/logs/at/prompts" KING_CASES=code-py2k,code-rs4k,code-rs6k,code-rs10k \
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/spec/srv.sh <king-server> ab-new-code-1 1500
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/spec/srv.sh <king-server> ab-new-deep-1 1500
python tools/spec/ab_report.py logs/conf/ab-old-code-1 logs/conf/ab-new-code-1 logs/conf/ab-old-code-2 logs/conf/ab-new-code-2
# identidade com o T = 1 (o king --spec confere token a token), greedy e amostrado
KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2 KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh \
  target/release/examples/king --kv q4_0 --ctx 32768 -n 800 --spec --temp 0.8 --seeds 7,1,2 --prompt logs/k6/prompts/code-rs10k.txt
```

### Verificacao abaixo de 2048 com KV q4_0 (2026-12-08, branch `ke-sub2k`): **chat curto de 1,02-1,09x para 1,15-1,35x, bit a bit**

**A trava.** Com KV q4_0 (o padrao do `king-server`) a especulacao so valia a partir da posicao 2048. Nao era limite de
numerica nem do QSA: o caminho curto das colunas (`s6_body<LG = false, KQ, NC>`, scores e softmax em registradores ate
`MAXP` = 2048) so tinha sido escrito para f16. A Fase 1 (M4) fez o longo com f16 e q4_0 e deixou o curto q4_0 de fora:
um `static_assert(NC == 1 || LG || !KQ)` no `s6.cu`, e o `s6.rs` so carregava `s6_run{NC}` sem q4_0 (`fv[n] = None`),
entao `spec_fits` dava falso em toda posicao < 2048 e o passo virava T = 1. Num pedido de chat curto isso e quase todo
o pedido: 2017 de 2400 passos T = 1 (abaixo). O QSA nao entra: abaixo de 2048 ele so grava o anel e os pools depois
do lancamento (`s6_idx` por coluna, o mesmo de f16), e o KV q4_0 nao muda isso.

**O que entrou** (`s6.cu`, so instancias novas `s6_run_q4_{2,3,4,6,8}`; `s6.rs` as carrega no lugar de `s6_run{NC}`
quando o KV e q4_0). A fase A das colunas ja gravava K/V q4_0 no cache (era compartilhada com o longo). Faltava, com as
contas do `s6_run_q4` na posicao pos + j de cada coluna:
- fase A: com rotacao, o q da coluna rodado no lugar (`fwht_warp<8>` no mesmo warp que quantiza o K dela; no T = 1 e o
  warp 1) e o v novo como o cache o guarda (rodado, quantizado e dequantizado) em `S + 4096 + 64 j`;
- fase B: scores sobre os nibbles + escala f16 (`dot8 * d`), a posicao pos + j pelo k dequantizado da smem, as celulas
  pos .. pos + j - 1 das colunas anteriores pelo cache (como o T = 1 as leria);
- P*V q4_0 (8 lanes x 4 B por posicao, a celula nova da smem) e a volta da rotacao de V (`fwht_warp<2>`) antes do gate.
Um bloco que cruzaria 2048 (pos < 2048 < pos + T) continua recusado (`spec_fits`), como com f16.

**Custo para o resto: nenhum.** O SASS de todas as instancias que ja existiam (T = 1 curto e longo, f16 e q4_0, e as
de colunas) e identico ao do `main` 140d075 (`cuobjdump -sass`, sem os enderecos); REG/STACK iguais. As novas: REG 128, STACK 688 /
696 / 728 / 768 / 728 (T = 2 / 3 / 4 / 6 / 8), na faixa das `s6_run{NC}` f16 (656 a 744).

**Bit a bit** (`QR_VERIFY_EXACT=1 king --kv q4_0 --ctx 32768 --vcheck ...`, QSA ligado): 0 ids e 0 entradas da cabeca
diferentes, logits com |dif| 0,0000 em todas as colunas: prompt de 20 (T = 2, 4, 8, 480 passos), ~400, ~1400 e ~1800
tokens (T = 2, 3, 4, 6, 8, 200 passos cada); rollback com `QR_VREJ=1` e `2` a ~1400 (T = 2, 4, 8), `bad_a` 0.
`king --spec` com o DFlash2 e o lookup: os 2400 tokens identicos ao T = 1 nos 6 casos abaixo, greedy e T 0,8 semente 7.

**V(T) curto q4_0** (mediana, ms, ctx 32768; o T = 1 no mesmo processo):

| prompt (posicoes) | T = 1 | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|---|
| ~400 (400-600) | 4,924 | 8,469 | 9,988 | 11,475 | 14,573 | 17,048 |
| ~1400 (1400-1600) | 5,011 | 8,621 | 10,052 | 11,526 | 14,768 | 17,642 |
| ~1800 (1800-2000) | 5,079 | 8,562 | 10,008 | 11,520 | 14,297 | 16,718 |

Abaixo do fundo q4_0 (V(4) ~12,5 a 29k, abaixo) e quase plano na posicao: ate 2048 a atencao e uma parte pequena do passo.

**Ponta a ponta** (`king --spec`, KV q4_0, ctx 32768, `KING_DFLASH2`, 2400 tokens, `QR_VERIFY_EXACT=1`; base = `main`
140d075, mesma sessao, intercalado; o pedido "LRU cache com TTL em Python" com o template do server):

| caso | T = 1 | base | esta branch | passos T = 1 (base -> branch) | DFlash2 (branch) |
|---|---|---|---|---|---|
| greedy, raciocinio off (prompt 54) | 195,6 | 204,8 (1,04x) | **260,8 (1,33x)** | 2025 -> 191 | 89 %, 3,45 tokens/passo |
| greedy, raciocinio high (53) | 193,4 | 198,1 (1,02x) | **222,7 (1,15x)** | 2130 -> 915 | 83 %, 3,13 |
| T 0,8 semente 7, off (`--chat off`) | 191,5 | 198,7 (1,06x) | **252,0 (1,32x)** | 2008 -> 194 | 88 %, 3,45 |
| T 0,8 semente 7, high (`--chat high`) | 185,3 | 190,7 (1,03x) | **216,9 (1,17x)** | 2097 -> 838 | 83 %, 3,12 |
| greedy, o texto cru (31 tokens, sem template) | 197,6 | 213,6 (1,09x) | **266,9 (1,35x)** | 2017 -> 285 | 87 %, 3,46 |

(o `--chat` so vale no `--spec` amostrado; no greedy o template foi escrito no arquivo do prompt). Os passos que
sobram em T = 1 no `off` sao a politica (sonda, rascunho que nao paga) e os blocos que cruzariam 2048. No `high` o
raciocinio rende menos ao DFlash2 (83 %) e a politica fica mais no T = 1.

**Acima de 2048 e o T = 1: iguais.** SASS identico; medido assim mesmo, intercalado: fundo (deep-edit 29k, q4_0) V(2) /
V(4) / V(8) base 8,97 / 12,45 / 19,99 e 8,99 / 12,60 / 19,40, branch 8,85 / 12,15 / 18,73 e 8,98 / 12,52 / 19,31
(ruido); T = 1 fundo 5,410 / 5,452 contra 5,412 / 5,434 ms; `--bench 300` curto, mediana 4887 / 4886 / 4877 contra
4896 / 4885 / 4892 us.

**Reproduzir** (sob `KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh ...`, com KING_MODEL):
- `QR_VERIFY_EXACT=1 king --kv q4_0 --ctx 32768 --prompt P --vcheck 2,3,4,6,8 -n 200` com P de ~400 / ~1400 / ~1800
  tokens (prompt + n + 1 <= 2048: um bloco que cruza 2048 e erro no `verify`), e `QR_VREJ=1` / `2`.
- `KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2 QR_VERIFY_EXACT=1 king --kv q4_0 --ctx 32768 --prompt P -n 2400 --spec`
  (greedy, P com o template) e `--prompt MSG --chat off|high --temp 0.8 --seeds 7` (amostrado).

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
