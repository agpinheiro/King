# QEngine: o que serve para o King (estudo, 2026-12-06)

Estudo, não implementação. Nada do QEngine foi compilado nem executado, e nenhum código dele entrou no King. A fonte
foi lida em `E:/DEV/King-wt/qengine-src`, um clone raso fora de qualquer repositório nosso: `bpx03/QEngine`, versão
1.7.3, commit `7058ef9` de 2026-12-06. Todas as referências `arquivo:linha` abaixo são desse clone.

Também foram lidos:
- a issue `noonghunna/club-3090#2240` (rig report de 1× RTX 3090 rodando o QEngine 1.7.2);
- o model card e o `config.json` do drafter no Hugging Face.

Nenhuma GPU foi usada.

Convenções do texto:
- **medido (QE)** é número publicado pelo QEngine ou impresso nos logs da issue;
- **medido (King)** vem do `PLAN.md` e do `docs/mtp-plan.md` §7;
- todo o resto é **estimativa**, e cada uma diz de onde vem.

## 0. Resumo

1. **Sem rascunho, o QEngine não é mais rápido que o King.** Numa 3090, checkpoint A, ele faz **195,6 t/s** em prosa e
   195,3 t/s em código (`docs/models/qwen4-35b-a3b.md:176`). Isso dá ~5,1 ms por token, contra 4,91 ms do King Engine.
   Os 296 / 452 t/s vêm todos da especulação.
2. **A diferença está no custo de cada coluna extra da verificação.** O próprio QEngine mede o passo inteiro de 1 card,
   com o rascunho incluído:
   - MTP k=2 (T=3): **6,47 ms**;
   - DFlash2 b6 (T=6): **7,9 ms** (`src/flash/flash_dfl.cuh:1275-1277`).

   Contra ~5,1 ms de T=1, isso é ×1,27 e ×1,55. Descontado o rascunho, a coluna extra custa **~0,35-0,45 ms**. No King,
   o piso medido da coluna extra é **+1,60 ms** (T=2) e **+1,11 ms** (T=3), sem contar o que ainda falta implementar.
   O motivo:
   - o QEngine faz toda conta de decode com `mma.m16n8k16`, com os pesos como operando A e até 8 tokens como operando
     B (`src/kernels/gemv.cuh:7-10`). Até 8 colunas, a conta sai de graça;
   - o MoE verifica a **união** dos experts com cada (expert, grupo de 128) lido uma vez, e todas as linhas passam pelo
     mesmo tile de MMA. A linha que não escolheu aquele expert entra com peso 0 (`src/flash/flash.cu:7155-7174`).

   No King Engine cada coluna é `dp4a`/FMA por warp, e o gargalo dele já é a latência de conta por warp.
3. **O veredito "MTP: para" valia para o desenho por colunas do S6, não para a 3090.** Com um verify em tensor core no
   nível do QEngine, a estimativa é:
   - prosa: ~290-315 t/s (MTP k=2);
   - código: ~410-455 t/s (DFlash2).

   Isso é 1,45-1,55× e 2,0-2,2× sobre os 204 t/s de hoje. Proposta: reabrir com um **portão novo e barato** (fase 0b,
   2-3 dias). §2.6 traz a conta.
4. **Cabeça com triagem INT4 e rescore do top-16:** ganho pequeno (~0,12-0,17 ms/token, +2,5-3,5 %) e −155 MB de VRAM se
   o Q6_K for para o host. A ideia em si é boa, mas **o QEngine não garante exatidão para o Qwen4**: não há margem nem
   certificado (§3).
5. **Experts no host com cache na cauda livre do KV:** é o mecanismo certo para passar de 256k sem achatar outras
   coisas. Os 99,9 % de acerto da issue, porém, vêm em grande parte da cache que ocupa o KV não usado. §4 traz a conta
   para o King.
6. **Prefill de ~10k t/s:** o maior pedaço transferível é o **GDN em chunks (WY/UT com tensor cores)**. O King ainda faz
   a recorrência token a token no prefill (21 % do tempo). §5.
7. **Requantizar para KF4/INT4 não ajuda o King** (§7). O decode do King não é limitado por banda, e o QEngine perde
   qualidade com INT4 denso.

## 1. Licença

- **QEngine:** MIT, `Copyright (c) 2026 Krzysztof Jagus` (`LICENSE`). Compatível com o MIT do King. As versões até a
  1.3.5.7 saíram sob PolyForm Noncommercial (`README.md`, seção License), então **só código da linha MIT atual** pode ser
  aproveitado.
- **O que reutilizar exige:**
  - para ideias, nada;
  - para qualquer trecho copiado ou portado de perto (por exemplo o kernel de GDN em chunks, a seleção radix do
    `head4r.cu` ou os loaders W4A8 do prefill), manter o aviso de copyright e de permissão do MIT no arquivo e no
    `THIRD_PARTY.md`, como já é feito para o `mmq.cu` do llama.cpp.
- **Fora do MIT:**
  - os checkpoints `bpx03/*` são pesos, com a licença de cada repositório;
  - `server/templates/qwen38_syssafe.jinja` deriva do template do modelo;
  - o vetor de steering segue a licença do modelo.

  Nenhum deles interessa ao King.
- **Drafter DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`):
  - não declara licença: não há campo `license` no card nem arquivo LICENSE no repositório;
  - o repositório do QEngine também não diz nada sobre ela;
  - o King é público, então **não redistribuir nem embutir**. O usuário baixaria o arquivo à parte, como o QEngine faz;
  - antes de depender dele, confirmar a licença com a RadixArk.

  O drafter do 27B, da syvai, é Apache-2.0, mas é outro modelo.

## 2. Decodificação especulativa

### 2.1 O drafter DFlash2

Fontes: `config.json` e card no HF, e `src/flash/flash_dfl.cuh:1-17`.

- **Arquitetura:** `DFlash2DraftModel`, 5 camadas causais estilo Qwen3. Cada uma tem hidden 2048, atenção GQA com 16 q e
  2 kv × 128 (q/k norm, RoPE θ 1e7), MLP SiLU de 6144, janela deslizante de 2048 e duas "convoluções dinâmicas"
  agrupadas de 2 taps em volta da atenção e do MLP (`k_conv`, `flash_dfl.cuh:111`).
- **Tamanho:** 395.158.784 parâmetros BF16 (790 MB, um `model.safetensors`). Não foi baixado; o tamanho vem da API do
  HF.
- **Bloco de 8 linhas:** a âncora mais 7 tokens `<|MASK|>` (248077), todos num passe só, não autoregressivo.
  - O QEngine usa `FLASH_DFLASH_B=6`, ou seja, 5 rascunhos por passo. Como o bloco é causal, as 6 primeiras linhas do
    passe de 8 dão os mesmos rascunhos (`flash_dfl.cuh:8-9`, `:973`).
- **Do que depende no alvo:** a entrada do bloco (a saída do HC mix de atenção, `x_`) das camadas **20, 24, 28, 32 e
  36** do alvo. O HF numera 19, 23, 27, 31 e 35, que são as saídas das camadas anteriores.
  - Captura: `dfl_tap`, chamado logo depois do `hc_read` (`flash.cu:7266`) e nos caminhos de prefill.
  - As 5 linhas são concatenadas em 10240, projetadas por `fc` (10240→2048), normalizadas, e o `k_proj`/`v_proj` de
    cada camada escreve o K/V do contexto num anel de 2048+64 posições (`dfl_ctx`, `flash_dfl.cuh:1008`).
  - No fim do prefill as últimas 2048 posições são projetadas (`dfl_prefill_end`, `:1089`).
- **Embedding e cabeça:** compartilhados com o alvo.
  - A cabeça de rascunho é a do alvo restrita a **65.536 linhas**: os ids mais frequentes de `token_rank.bin`, no
    estilo FR-Spec (`flash_capi.cpp:4525-4527`, `tools/draft_vocab.py`).
  - O próprio drafter só traz um seletor que reordena os 16 melhores candidatos: projeção de posto 256 e dois codebooks
    [V][256] de predecessor e sucessor, 0,25 GB em memória pinned do host (`:856-882`, `k_select` `:624`).
- **No QEngine:** pesos INT4 RTN g128 quantizados na carga, `fc` e a cabeça em INT8, kernels próprios capturados no mesmo
  CUDA graph do verify. Fica com **0,23 GB de VRAM**.
- **Custo:** o passo DFlash2 inteiro (verify T=6 + drafter) é 7,9 ms, contra 6,47 do passo MTP. Decompondo com T=1 ≈
  5,1 ms, a coluna extra fica em ~0,33-0,43 ms e o drafter em **~0,65-1,1 ms** (estimativa).
- **Aceitação publicada pela RadixArk** (alvo NVFP4, bloco 8, SGLang), tokens por passo de verificação:

  | conjunto | greedy | T=1,0 |
  |---|---|---|
  | HumanEval | 4,93 | 4,52 |
  | MBPP | 4,82 | 4,52 |
  | GSM8K | 5,80 | 5,54 |
  | MT-Bench | 3,01 | 2,79 |

### 2.2 MTP, lookup e a troca automática

- **MTP:**
  - k=2 por padrão no Qwen4 (`server/model_profile.py:127`), em cadeia (`mtp_core` uma vez por rascunho,
    `flash.cu:10388-10392`);
  - cada elo usa a linha do tronco como hidden (`FLASH_MTP_CHAIN=main`). Isso subiu a concordância dos rascunhos 2/3/4
    de 0,47 / 0,18 / 0,17 para 0,56 / 0,41 / 0,30 (`flash.cu:3117-3120`);
  - a cadeia por confiança fica desligada no Qwen4, porque o k fixo ganhou (`flash.cu:3108-3111`);
  - a cabeça MTP é a original, sem fine-tune.
- **Troca DFlash2 ↔ MTP por conversa** (`dfl_pick` / `dfl_account`, `flash_dfl.cuh:1214-1303`):
  - a conversa começa no MTP e guarda EMAs de tokens por passo de cada modo;
  - compara com o ponto de equilíbrio `d = c · mtp_of(d)`, onde `c` = 1,22 é a razão de custo dos passos e `mtp_of` é
    uma tabela medida em textos fixos;
  - histerese de 0,97 / 1,03, permanência mínima de 12 / 8 passos e tentativas exploratórias com recuo exponencial.
- **Tabela de tokens por passo, DFlash2 b6 → MTP k=2, mesmo texto** (`:1222-1226`):
  - 1,96 → 1,82; 2,17 → 1,91; 2,20 → 1,96; 2,56 → 2,13;
  - 3,27 → 2,48; 3,95 → 2,56; 4,17 → 2,58.

  Prosa em polonês dá 1,5 no DFlash2 e 2,0 no MTP. O break-even dá ~2,65 tokens/passo.
- **Lookup (n-gram do próprio contexto):**
  - `lk_on_ = lk_avail_ && !dfl_` (`flash.cu:3104`): **com o DFlash2 carregado não há passos de lookup**, ao contrário
    do que a documentação sugere;
  - sem o DFlash2, um sufixo casado de ≥6 tokens gera 8 rascunhos e um de ≥16 gera 16, num passo próprio de até 17
    linhas;
  - ganho medido no 1 card: explain30k 398 → 406, T 0,7 382 → 413, edit15k 616 → 627 t/s (`flash.cu:3194-3195`);
  - o `ngram_ahead.h` não é rascunho: ele monta as linhas PLE do próximo lote de prefill.

### 2.3 Verificação

- **Uma forward para as T linhas** (`spec_body`, `flash.cu:10334`): `trunk(m = k+1)`, aceite no device (`k_accept`) e,
  no modo DFlash2, `dfl_mtpkv` (mantém o KV do MTP em dia) e `dfl_next`.
  - Um CUDA graph por chave (modo, k, sampling, seleção), com nós condicionais (`cudaGraphConditionalHandleCreate`,
    `flash.cu:10406-10507`).
- **Linear, sem árvore:** aceita o maior prefixo em que o rascunho é igual ao token do alvo
  (`flash_kernels.cuh:7079-7094`).
- **Densos:** GEMV fragment-packed com `mma.m16n8k16` e até 8 tokens no operando B. O peso é lido uma vez para todas as
  linhas.
- **MoE:**
  - `k_route_f` (roteador + top-k + lista de jobs num kernel só);
  - um job é um (expert, grupo de 128 da dimensão intermediária), e a lista é a **união** de todas as linhas mais o
    shared expert;
  - `k_moe_gu<1>` e `k_moe_dn<1>` leem o peso de cada job uma vez e calculam as ≤8 linhas num tile de MMA, com peso
    `jw = 0` nas linhas que não escolheram o expert. Calcular a mais sai de graça no tensor core, e o down já faz a soma
    ponderada;
  - de 9 linhas para cima (lookup) entra o caminho agrupado (`flash.cu:7146-7153`).
- **Estado do DeltaNet:** "commit adiado".
  - A forward nunca escreve as suas linhas no estado. Ela guarda k, v, beta e decay num buffer `pend` que alterna pela
    paridade do passo.
  - A forward seguinte repete primeiro as linhas aceitas e só depois calcula as novas (`flash_kernels.cuh:1279-1281`,
    `k_dn_rec_d` `:1385-1426`).
  - A conv do GDN e a da PLE funcionam igual.

  É exatamente a opção C (replay) do `docs/mtp-plan.md` §3, agora com uma implementação de referência.
- **KV rejeitado:** indexado pela posição e sobrescrito depois. No anel do drafter, as linhas além da aceita ficam
  invisíveis pelo teste `p < apos`.

### 2.4 Aceite com sampling

- O alvo amostra a própria distribuição em cada linha (temperatura, top-p, top-k e min-p sobre os 64 candidatos
  rescorados).
- O rascunho é aceito só se for **igual** ao token amostrado (`sample.cu:167-179`).
- Com rascunho determinístico isso é amostragem especulativa exata. É o mesmo "sample-and-match" do `mtp-plan.md` §5.

### 2.5 Os números de aceitação

- **Bench da issue** (1 card, 330 W, 1.7.2, `temperature 0,6`):
  - prosa 296,4 t/s, código 452,7 t/s;
  - `accept_len_mean` 2,52 na janela inteira, que mistura prosa e código, e 2,46 nas linhas `[stats]`.
- **Tokens por passo, deduzidos dos custos de passo do próprio QEngine:**
  - prosa: 304,6 t/s × 6,47 ms ≈ **1,97 tokens/passo** (no MTP, como a troca prefere);
  - código: 452,4 t/s × 7,9 ms ≈ **3,57 tokens/passo** (no DFlash2);
  - coerente com a tabela do §2.2 e com o "~3,8 tok/step" de uma resposta de código citado em `flash_dfl.cuh:1288`.

  Os "2,46-2,52" do pedido são a média misturada. Para a conta abaixo valem 1,97 (prosa) e 3,57 (código). Para
  comparar, o King F6 mediu MTP n=2 com 1,85 / ~2,1 / 2,37 tokens por passo (difícil / média / fácil), no greedy.

### 2.6 A conta do King, refeita

**Base medida (King):**
- V(1) = 4,91 ms (204 t/s);
- **piso** de V(2) = 6,51 e V(3) = 7,62.

São pisos: HC, colunas Q8_0, GDN, atenção e PLE ainda rodam com uma coluna. O `mtp-plan.md` estima o que falta em
+0,45-0,85 ms em T=2; aqui uso **+0,55 ms por coluna extra** (central).

**Extrapolação de T=4..6 a partir dos incrementos do piso:**

1. **Linear com o último incremento (+1,11 por coluna), pessimista:** V(4..6) = 8,73 / 9,84 / 10,95.
2. **Pela união dos experts (central).** O incremento de T=2→3 (1,11 ms para +3,64 experts de união) se ajusta bem a
   ~0,30 ms de conta densa por coluna + ~0,22 ms por expert novo da união. Extrapolando a união com a mesma queda de
   crescimento (×0,84 por coluna: 19,0 / 21,6 / 23,8), o piso fica em V(4..6) = 8,59 / 9,46 / 10,24.

**V(T) completo no desenho atual (piso central + o que falta):**

| | T=2 | T=3 | T=4 | T=5 | T=6 |
|---|---|---|---|---|---|
| V(T) | 7,06 | 8,72 | 10,24 | 11,66 | 12,99 |

**Custo do rascunho, D:**
- uma passada de MTP: 0,72 ms com a cabeça inteira ou 0,28 ms com a cabeça reduzida a 65k linhas (`mtp-plan.md` §4);
- DFlash2: 0,6-1,0 ms (estimativa, a partir do §2.1).

**Desenho atual do S6 (colunas por warp), com aceitação do nível do QEngine:**

| cenário | passo (V+D) | tokens/passo | ms/token | t/s | × |
|---|---|---|---|---|---|
| prosa, MTP k=1, cabeça reduzida | 7,34 | 1,70 (F6) | 4,32 | 232 | 1,14 |
| prosa, MTP k=2, cabeça inteira | 10,16 | 1,97 | 5,16 | 194 | 0,95 |
| prosa, MTP k=2, cabeça reduzida | 9,28 | 1,97 | 4,71 | 212 | 1,04 |
| prosa, MTP k=2, cabeça reduzida, com 2,46 tokens/passo | 9,28 | 2,46 | 3,77 | 265 | 1,30 |
| código, DFlash2 T=6 | 13,6-14,7 | 3,57 | 3,8-4,1 | 243-262 | 1,19-1,29 |
| código, DFlash2 T=4 (3 rascunhos) | 11,0 | ~3,0 | 3,67 | 272 | 1,33 |

Nesse desenho, prosa fica em 0,95-1,14× e código em ~1,2-1,35×. **O veredito do `mtp-plan.md` continua de pé** para o
S6 por colunas, e o DFlash2 sozinho não o salva.

**Com uma verificação em tensor core como a do QEngine:** a coluna extra custa ~0,45-0,6 ms. O piso disso é a banda dos
experts novos da união: ~3-4 experts × 40 camadas × ~1,6 MiB ≈ 200-260 MiB por coluna, ou 0,22-0,29 ms a 884 GB/s e
~0,35-0,47 ms com a eficiência do King. O resultado, com c = custo por coluna:

| cenário | c = 0,45 | c = 0,5 | c = 0,6 |
|---|---|---|---|
| prosa, MTP k=2 (V(3) + 2 × 0,28), 1,97 tokens/passo | 313 t/s | 304 | 295 |
| prosa, MTP k=1 (V(2) + 0,28), 1,70 tokens/passo | 301 | 298 | 289 |
| código, DFlash2 T=6 (V(6) + 0,8), 3,57 tokens/passo | 456 | 435 | 410 |
| código, lookup em edição (T≈9, ≥6 tokens casados) | — | — | depende do casamento; pede T > 8, o segundo tile de MMA |

Isso dá 1,45-1,55× em prosa e 2,0-2,2× em código, praticamente os números de 1 card do QEngine (304 / 452). Faz
sentido: o T=1 dos dois é o mesmo.

**Muda o veredito?** Sim, condicionalmente.
- O "para" da fase 0 media o custo das colunas *neste* desenho, e o QEngine mostra na mesma placa e no mesmo modelo que
  esse custo não é físico.
- O perfil da fase 0 aponta para onde ele iria com MMA. Dos +1,30 ms de T=2:
  - o down perde meia fatia (+431 µs);
  - as linhas densas custam +174;
  - o hc_up +76;
  - o desequilíbrio +135.

  Com tiles de MMA por (expert, grupo) e todas as colunas, o down fica nos bytes da união (~0,15 ms), as linhas e o
  hc_up quase zeram e o desequilíbrio cai com jobs grandes. A estimativa é V(2) ≈ 5,6-5,8 ms, contra 6,51 do piso.
- **Portão novo proposto, fase 0b (2-3 dias):** o mesmo protótipo da fase 0, com dois trocas:
  - as linhas densas (q/k/v/z, router, shared, hc_up, cabeça) em IMMA int8 com as T colunas no operando B. O x já é
    int8 no King, e `m16n8k32` cobre exatamente um sub-bloco de 32 do IQ4_XS/Q4_K/Q8_0, então a soma int32 por
    sub-bloco é idêntica à do `dp4a` e o bit a bit com T=1 continua possível;
  - o MoE por jobs (expert, grupo de 128) da união, com todas as colunas e peso 0.

  Medir V(2), V(3) e V(6) no piso. **Continua** se V(3) ≤ 6,2 ms e V(6) ≤ 7,6 ms; **para** se V(3) > 6,8.

**Riscos:**
- o IQ4_XS em IMMA precisa do dequant por LUT para int8 dentro do warp, que é justamente o que hoje pesa na latência por
  warp;
- os 64 donos com fatias fixas do S6 não casam naturalmente com tiles de 16 linhas × 8 colunas. Provável que o MoE
  precise de outra divisão de trabalho, com jobs no lugar de "8 experts × 8 SMs".

## 3. Cabeça: triagem INT4 + rescore exato do top-16

**Como o QEngine faz** (`flash.cu:1697-1776`, `Worker::head` `flash.cu:7626-7654`, `src/kernels/head4r.cu`):

1. **Na carga:**
   - as linhas bf16 do vocabulário inteiro vão para memória pinned mapeada do host: 248.320 × 2048 × 2 = 1,02 GB, com
     as 65k linhas do rascunho primeiro;
   - a GPU gera a triagem INT4 simétrica RTN, g128 com escalas bf16: **0,26 GB na VRAM**;
   - a cabeça INT8 (0,51 GB) nem é carregada (`[q35-head8drop]`).
2. **Por passo:**
   - `gemv_w4` sobre as 248k linhas;
   - `h4_select`: histograma radix de 2 níveis sobre uma chave de 32 bits que preserva a ordem, dando um superconjunto
     do top-R; desempate exato quando há mais de 256 chaves; bitonic sort em shared por (valor desc, id asc);
   - `h4_rescore_bf16`: um warp por candidato lê os 4 KB bf16 da linha **direto do host pelo PCIe** e faz o produto em
     fp32 numa ordem fixa;
   - `h4_pick` (argmax exato, menor id no empate).
3. **R:** 16 no greedy, 64 com máscara, banimento ou sampling.
4. **Sampling** (`h4_sample_ok`, `flash.cu:7378`, `row_probs` em `sample.cu:81-152`):
   - sem a cabeça INT8, *toda* linha amostrada passa por aqui;
   - os 64 candidatos exatos recebem penalidade, temperatura, min-p e top-p;
   - **não há softmax do vocabulário inteiro**: a massa fora do top-64 INT4 é descartada;
   - logprobs de linha restrita saem dos valores INT4.

**Exatidão:** **não há garantia no caminho do Qwen4.**
- O resultado só é o argmax bf16 se esse argmax estiver no top-16 da triagem INT4. Não existe cota do erro, teste de
  margem nem volta para a cabeça inteira.
- Os motores gpt-oss e Inkling do mesmo repositório têm uma cabeça "certificada", com margens medidas
  (`src/gptoss/gptoss.cu:1912`, `gptoss_sample.cuh:256`, `src/inkling/ink.cu:3602`), mas o flash não.
- Com sampling e top-k ≤ 20 a aproximação é praticamente exata. Com `top_k = 0` e só top-p, a renormalização sobre 64
  candidatos muda a distribuição.

**Para o King:**

- **Referência:** a do King é a própria cabeça Q6_K, não bf16. O rescore leria os 16 candidatos do Q6_K: 16 × ~1,7 KB =
  27 KB. Assim a saída fica idêntica à de hoje quando o argmax cai no top-16.
- **Ganho de banda:**
  - 417 MB (Q6_K) → 262 MB (INT4 g128), −37 % dos bytes da cabeça;
  - a cabeça custa 0,45-0,52 ms (perfil S6) e roda perto da banda, então economiza ~0,17-0,19 ms;
  - descontando a seleção radix (2-3 níveis dependentes a mais no lançamento, ~4 µs cada mais o histograma sobre 248k)
    e o rescore, ~30-50 µs;
  - **ganho líquido: ~0,12-0,17 ms/token (+2,5-3,5 %, 204 → ~210 t/s).**
- **VRAM:**
  - Q6_K para o host pinned (rescore por zero-copy, 27 KB por passo, alguns µs) e triagem na VRAM: **−155 MB**;
  - com as duas na VRAM: +262 MB, o que piora o contexto e não serve.
- **Na especulação:**
  - a triagem é lida uma vez para T colunas, então o ganho por passo é o mesmo;
  - o melhor uso é a **cabeça de rascunho**: a triagem INT4 restrita às 65k linhas do FR-Spec (67 MB) leva ~0,08-0,1
    ms, contra 0,52, e no rascunho não precisa ser exata. Essa é a "cabeça reduzida" que a conta do §2.6 já assume.
- **Exatidão, como fazer melhor que o QEngine:**
  1. Medir offline (CPU, com os estados ocultos dos dumps do `golden/`) quantas vezes o argmax do Q6_K **não** está no
     top-16 INT4. Portão: 0 em ~10^5 posições.
  2. No kernel, a mesma passada que lê as escalas pode emitir a cota por linha `e_r = Σ_g (s_r,g / 2) · ‖x_g‖₁`. O
     resultado é exato se o melhor valor rescorado ≥ o 17º limite superior (`l̃ + e`); senão, R=64 ou a cabeça
     inteira. A cota do pior caso pode ser frouxa demais e falhar sempre, então medir a taxa de falha antes.
- **Esforço e risco:** 2-3 dias, risco baixo. Não conflita com o lançamento único: são mais dois níveis de dependência
  no fim do token.

## 4. Experts no host

**Como o QEngine faz:**

- **Grupo:** 128 dims da dimensão intermediária de um expert (gate+up 256 linhas × 2048 + down 2048 × 128, INT4 com
  escalas fp16).
  - 405.504 B por grupo, 4 por expert: 40 × 256 × 4 = **40.960 grupos**; 7003 × 405.504 = 2,84 GB (`flash.h:279-317`).
- **Quantos vão para o host:** os experts carregam por último, depois dos pesos, do KV inteiro para o `max_ctx`, do MTP
  e dos workspaces. Ficam no device os que cabem com margem (`load_deferred_groups`, `flash.cu:4119-4320`).
- **Quais:** ordenados por `expert_prior.bin` (40 × 256 floats) mais `cold_experts.json` (`flash.cu:4240-4262`). Os
  arquivos e scripts do repositório (`data/flash-next/*`, `tools/flash_cold_experts.py`, `flash_expert_prior.py`) são
  do Flash-Next. Os do Qwen4 vêm dentro do checkpoint.
- **Falha (miss):**
  - zero-copy: o kernel de MoE lê o peso direto do host mapeado pelo PCIe, via uma tabela `ColdTab` (endereço de slot
    na VRAM, ou do host com o bit 0 ligado; `grp_ptr`, `flash.h:327-344`);
  - sem cópia síncrona e sem conta na CPU. O kernel só marca `touch` e conta os acessos.
- **Cache dinâmica** (`ec_*`, `flash.cu:4595-5276`):
  - slots na **cauda não usada do KV** de cada camada de atenção, de cima para baixo. O pool é alocado para o
    `max_ctx`, então uma conversa curta deixa muito KV livre;
  - também usa sobras de buffers de prefill, estado de slots ociosos e VRAM livre;
  - admissão por contagem decaída (0,999 por passo, só no decode), no máximo 16 cópias assíncronas por tick num stream
    lateral, com histerese 0,5;
  - quando o contexto cresce sobre um slot, o slot é liberado.
- **Os 99,9-100 % da issue:**
  - a "cold-group hit rate" é a fração dos grupos frios tocados que estavam **num slot de cache na VRAM** (`flash.h:2290`);
  - o log mostra `resident 6816/7003 cold groups`: com as conversas do bench, curtas, quase todos os grupos "do host"
    estavam na verdade na cauda do KV;
  - o próprio código cita **0,94 misses/passo depois de um prompt de 90K** (`flash.h:117-118`).
- **Prefill:** lotes ≥ 1024-2048 linhas copiam os grupos do host da camada li+2 num anel duplo pelo copy engine. Lotes
  menores leem por zero-copy.

**Conta para o King:**

- **Experts roteados:** gate/up IQ4_XS + down Q4_K ≈ 1,625 MiB por (camada, expert) (520 MiB / 320); 256 × 40 ×
  1,625 ≈ **16,3 GiB**.
- **VRAM que falta de 141k (servidor) para 256k / 262k:**
  - KV q4_0 ~5,6 KiB/posição + indexer 640 B → ~6,2 KiB/posição;
  - +115k posições ≈ **0,68 GiB** (262k: 0,72 GiB).
- **Mover ~0,75 GiB de experts ao host** = ~4,5 % dos experts (~470 de 10.240 pares camada-expert, ou ~1.900 grupos de
  1/4).
- **Custo no decode:**
  - um token toca 8 × 40 = 320 experts (1.280 quartos);
  - se os 4,5 % mais frios pelo prior levarem 0,5 % das escolhas: ~1,6 experts/token pelo PCIe ≈ 2,6 MB a ~20 GB/s ≈
    **0,13 ms (+2,6 %)**;
  - se o roteamento for quase uniforme (o balanceamento de carga empurra para isso): ~14 experts/token, ~23 MB, ~1,1 ms
    (+23 %), inaceitável;
  - **a distribuição real decide**, e ela não foi medida.
- **Com a cache na cauda do KV:** em conversas curtas o custo some, como no QEngine. Só conversas realmente longas pagam
  as falhas, e aí o passo já está em ~7,4 ms ou mais por causa da atenção, então o relativo é menor.
- **Encaixe no S6:**
  - o endereço do expert passa a vir de uma tabela por (camada, expert, quarto) em vez de um offset fixo;
  - o SM dono lê do host mapeado (o King já usa memória pinned para a PLE; no WDDM `cuMemHostAlloc` com DEVICEMAP
    funciona);
  - as cópias de admissão vão no copy engine enquanto o lançamento cooperativo ocupa os SMs;
  - o risco está na latência de uma leitura zero-copy (~1-2 µs por onda) no caminho crítico do MoE de uma camada,
    porque segura todos os donos daquele expert.
- **Portão barato antes de tudo (1 dia):** o histograma de frequência dos experts por camada. Dá para tirar dos dumps
  `golden/` (CPU) ou de um `--bench` com contagem.
  - Continua se os 4,5 % mais frios levarem ≤ 1 % das escolhas.
  - Implementação: 4-6 dias (tabela, zero-copy no S6, cache na cauda do KV com admissão no host). Risco médio.
- **Alternativas para a mesma VRAM** (a outra frente que encolhe a VRAM fixa decide): a triagem da cabeça (−155 MB,
  §3) e rever a cópia de 560 MiB das colunas Q8_0.

## 5. Prefill de ~10k t/s

**Números (QE):** 1 card, prompt de 10K em 0,95 s (~10,5k t/s), 90K em 9,33 s. A issue mede 10.049 e 9.289 t/s. O
King faz ~3.000-3.950 t/s (pp4096).

**O que faz o QEngine rápido:**

1. **Lotes grandes:**
   - HC e MoE sobre o lote inteiro: `FLASH_PFB` 2048, `FLASH_PFB_BIG` 4096;
   - o misturador em chunks de **2048** linhas (`PFM`, `flash.h:113-122`: 10K 1,093 → 0,997 s);
   - o MoE vê ~128 linhas por expert em vez de ~16 no T=512 do King. Em T=512 o King relê os 16 GiB de experts a cada
     chunk (~19 ms por chunk, ~15 % do prefill a 4096).
   - Os buffers acima de 512 linhas são **emprestados à cache de experts** entre prefills (`[q4pf-pfm-lend]`).
2. **MoE W4A8 por jobs** (`flash_pfq.cuh:2-12`, `194-221`):
   - ativações INT8 por token e grupo de 64; INT4 desempacotado para s8 exato; `mma.m16n8k32` s8 → s32;
   - acumulador iniciado no número mágico 1,5 × 2^23, então int→float com escala vira um FFMA;
   - um bloco de 8 warps por job (grupo de 128 × ≤64 linhas), jobs maiores primeiro;
   - down com as ativações carregadas uma vez e soma ordenada por janelas, sem atômicos.

   O King já tem o MMQ int8 do llama.cpp. A diferença está no tamanho do lote e no job por grupo de 128, não na
   instrução.
3. **GDN em chunks** (`dn_chunk.cu:1-15`, `dn_core_chunked` `:1406-1485`):
   - chunks de 64 tokens na forma WY/UT, com `T = (I+L)^-1` triangular em fp32;
   - um kernel de *prep* com todos os chunks em paralelo (MMA fp16, acumulação fp32);
   - um *scan* sequencial por cabeça, com a fatia de estado nos acumuladores de MMA;
   - medido no Qwen4 1 card: **146 µs por 2048 linhas** no scan.

   **É a maior lacuna do King:**
   - o King usa `gdn_decode_t` (token a token) no prefill, e o GDN é **21 %** do prefill a 4096;
   - ~218 ms por 4096 tokens nas 30 camadas, contra ~(0,15 + ~0,2 de prep) × 2 × 30 ≈ 21 ms no QEngine (estimativa);
   - ganho: **−15-19 % do tempo de prefill.**
4. **HC fundido:** três kernels sobre o lote todo (`k_hcd_pf1`, `k_hc_mid_pf1`, `k_hcu_pf3`; "mb 4096 rows 584 → 289
   µs"). O HC é 12 % do prefill do King.
5. **QSA no prefill:**
   - scores do indexer em tensor core (`k_idx_score_mma`), seleção local num kernel (`k_idx_sel1`);
   - atenção esparsa com as 8 cabeças q de um kv como o n8 do `m16n8k16` (`k_qsa_rowt`);
   - KV fp8.

   A atenção é 22 % do King a 4096. Em 32k-90k o esparso pesa mais. Conferir se o `pf_attn` do King já seleciona ou se
   faz atenção densa até onde cabe.
6. **PLE fora do caminho:** as linhas n-gram do próximo lote são montadas por uma thread auxiliar em memória pinned
   (`FLASH_PF_AHEAD`, `ngram_ahead.h`; "a GPU esperava ~8 ms entre lotes"). A PLE é 9 % do King, e a outra frente já
   cuida dela.
7. **Um CUDA graph por lote** (LRU de 4) e um sync por lote.

**Estimativa para o King** (a partir do perfil a 4096: atenção 22, GDN 21, experts 20, HC 12, PLE 9, densos 7,
roteador 3 %):

| mudança | ganho no tempo |
|---|---|
| GDN em chunks | −15-19 % |
| lote de 2048 no MoE e no HC | −8-12 % |
| HC fundido | −4-6 % |
| PLE adiantada | −6-8 % (outra frente) |
| **total** | **~1,04 s → ~0,6 s por 4096 tokens, ~6,5-7k t/s** |

Chegar a 10k pede também a atenção.

**Esforço:**
- GDN em chunks: 3-5 dias, com portabilidade MIT e atribuição se o kernel for portado;
- lotes maiores: 1-2 dias;
- HC: 1-2 dias.

**Riscos:**
- o workspace de 203 MiB em T=512 cresceria para ~0,8 GiB em 2048, justo a VRAM que o contexto de 256k disputa.
  Mitigação: lote grande só no MoE/HC, e liberar no fim como hoje;
- o TDR de 2 s do Windows não aperta: os kernels continuam pequenos.

## 6. Desenho do decode (T=1)

**O QEngine T=1:**
- um CUDA graph por token (~600-800 nós estimados, 15-20 kernels por camada);
- `cudaStreamSynchronize` por token, EOS e penalidades no host;
- sem lookahead no caminho sem rascunho (`FLASH_AHEAD 0`), sem PDL, sem cooperative groups, sem kernel persistente
  (`flash.cu:10960-11005`, `flash_capi.cpp:6258-6274`);
- resultado: ~5,1 ms.

**O King Engine faz 4,91 ms num lançamento só. Em barreiras e idas ao host o King está à frente**, e não há nada no
QEngine que ataque os ~300 µs/token de barreira do S6.

O que vale anotar:

- **GEMV em tensor core mesmo em T=1:**
  - pesos fragment-packed para ler um fragmento A de `m16n8k16` por carga de 16 B, x em fp16 como B;
  - INT4 vira inteiro fp16 exato pelo truque do 0x6400 (`gemv_h16.cuh:1-60`).

  Em T=1 desperdiça 7/8 do MMA, mas troca dezenas de `dp4a`/FMA por warp por uma instrução de MMA. Como o King é
  limitado pela latência de conta por warp, **vale um microbench isolado** antes de qualquer porte. Ele é também a base
  da fase 0b do §2.6.
- **Dequant por PRMT com a tabela em imediatos:** o KF4 faz sinal + índice de 3 bits com dois PRMT por 4 pesos, ~14
  instruções por palavra de 8 pesos contra ~12 do INT4 (`xh_dequant_kf`, `gemv_h16.cuh:144-158`). O IQ4_NL do King tem
  16 níveis int8: dá para fazer o mesmo com 2 PRMT e uma seleção pelo bit alto. A nota do `ke-moe` diz que "LUT com
  sinal + x permutado" foi tentado sem ganho, então só vale junto com o MMA.
- **MoE em 3 kernels:**
  - roteador, top-k e lista de jobs num kernel, com o padrão "último bloco fecha" (`k_route_f`);
  - gate/up por job;
  - down como um GEMV só sobre todos os jobs, com a soma ponderada embutida (`flash_kernels.cuh:6061-6069`,
    `6309-6320`, `6485-6497`).

  No King isso já está fundido dentro do lançamento.
- **Commit adiado do GDN:** referência para a fase 1 do MTP (§2.3).
- **KV fp8 e4m3:** maior que o q4_0 do King (256 B + escala por linha e cabeça kv), e o tipo de KV não muda a velocidade
  do King. **Sem ganho.**
- **Sampling:** no device, sobre 64 candidatos exatos. O King já amostra no device (~0,05 ms).
- **PLE:**
  - a tabela n-gram inteira fica **pinned no host em INT8** (20,8 GB, linhas de 128 int8 + escala fp16);
  - a GPU busca as 16 linhas por zero-copy dentro do graph (`k_ngram`, `flash_kernels.cuh:7029-7068`).

  Confirma o desenho previsto no `PLAN.md` ("pinned + mapeada"). No King são 10,7 GiB IQ4_NL num host de 32 GiB com
  Windows: pinar tudo é arriscado, e a outra frente decide.

## 7. Quantização

**Formatos (QE):**
- **KF4:** sinal + 8 magnitudes sem zero, níveis {0,046 … 1,0}, escala fp16 por 128, os mesmos bytes do INT4
  (`flash.cu:2007-2092`).
- **INT4 GPTQ g128** e **INT6.**
- **INT8 denso** simétrico g128.

**Qualidade publicada, KL do próximo token contra BF16 / top-1:**

| checkpoint | KL | top-1 |
|---|---|---|
| A-KF | 0,072 | 90,0 % |
| A-INT6 | 0,041 | 92 % |
| A | 0,088 | 88,9 % |
| B (INT4 denso) | 0,131 | 85,4 % |

- O KF4 custa +1-2 % de passo no decode.
- Mesmo com experts BF16 o top-1 fica em ~92 %, porque o KV é fp8.
- O B ganha +6-12 % de decode e perde muita qualidade.

**Para o King: não requantizar.**
- O decode do King não é limitado por banda (62 % do teto). Cortar bytes compra pouco, como já se viu com o tipo do KV.
- O IQ4_XS (4,25 bpw, 16 níveis não uniformes com escalas por 32) já é um formato não uniforme do mesmo tipo do KF4.
  Trocar daria −0,125 bpw nos experts e mais bytes nos densos (Q5_K/Q6_K → INT8).
- O GGUF como fonte é uma decisão de projeto (`PLAN.md`, Decisões).
- Não há referência BF16 do Qwen4 no King para comparar KL. O KLD de 0,009 do King é contra o llama.cpp, não contra
  BF16. Se um dia valer comparar, o caminho é um conjunto de logits BF16 do Qwen4 (não existe público; o do QEngine é
  do Flash-Next).
- A lição útil é outra: **o formato tem de virar int8/fp16 barato dentro do warp para o MMA**, e o IQ4_XS vira (tabela
  int8).

## 8. Plano recomendado (barato e de ganho alto primeiro)

| # | o quê | ganho estimado | esforço | risco | depende de |
|---|---|---|---|---|---|
| 1 | **Fase 0b: verify em tensor core, só o piso.** Densos em IMMA com T colunas no operando B; MoE por jobs (expert, grupo de 128) da união, todas as colunas, peso 0. Medir V(2), V(3), V(6). Portão: V(3) ≤ 6,2 e V(6) ≤ 7,6 ms. | decide 1,45-2,2× (§2.6) | 2-3 dias | médio (dequant IQ4_XS → int8 no warp; fatias fixas do S6) | — |
| 2 | **Cabeça com triagem INT4 + rescore Q6_K**, medindo antes quantas vezes o argmax cai fora do top-16 (CPU, dumps); Q6_K no host pinned | +2,5-3,5 % no decode, −155 MB de VRAM, cabeça de rascunho a ~0,1 ms | 2-3 dias | baixo | — |
| 3 | Se o 1 passar: **S6 com T colunas completo** (HC, colunas Q8_0, GDN com commit adiado à la `k_dn_rec_d`, atenção/QSA por posição, anéis de conv/PLE) + aceite no device + **rascunho por lookup** (n-gram do contexto) | código e edições: grande quando casa (QE: edit15k 627 t/s); base para o resto | 5-7 dias | médio | 1 |
| 4 | **MTP k=1-2 fundido** com cabeça reduzida (65k linhas FR-Spec, triagem INT4) e cadeia pela linha do tronco | prosa ~290-315 t/s (1,45-1,55×) | 3-4 dias | médio (aceitação com IQ4_XS e temperatura) | 1, 3, (2) |
| 5 | **GDN em chunks no prefill** (WY/UT, 64 tokens, MMA) | prefill −15-19 % | 3-5 dias | médio (bit a bit com o decode não; PPL de novo) | — |
| 6 | Histograma de frequência dos experts → decide os **experts no host com cache na cauda do KV** | 256k+ com ~+0-3 % de decode se o prior for bom | 1 + 4-6 dias | médio-alto (roteamento pode ser plano) | — |
| 7 | **DFlash2** (5 camadas, taps 20/24/28/32/36, anel de 2048, seletor), troca automática DFlash2/MTP | código ~410-455 t/s (2,0-2,2×) | 5-8 dias | alto (licença do drafter não declarada; custo do drafter no King) | 1, 3, 4 |
| 8 | Prefill: lote de 2048 no MoE/HC e HC fundido | prefill −12-18 % | 2-4 dias | médio (VRAM do workspace contra o contexto) | — |
| — | **Não fazer:** requantizar para KF4/INT4, KV fp8, decode por CUDA graph com sync por token (o S6 já é melhor) | — | — | — | — |

**Ordem prática:** 1 e 2 em paralelo (independentes, 2-3 dias cada).
- **Se o 1 passar:** 3 → 4 → 7. Primeiro marco útil com lookup e MTP em ~10-14 dias, DFlash2 depois.
- **Se o 1 falhar:** o MTP fica parado de vez, e a frente de velocidade de decode se resume ao 2 e ao trabalho de
  barreiras.
- **5, 6 e 8** correm em paralelo com qualquer um dos dois caminhos.

## 9. Referências no QEngine

| tema | arquivos |
|---|---|
| drafter DFlash2 | `src/flash/flash_dfl.cuh` (cabeçalho 1-17, taps `dfl_tap` 982, contexto `dfl_ctx` 1008, troca 1214-1303) |
| MTP | `src/flash/flash.cu:3100-3125`, `10388-10392`; `server/model_profile.py:127` |
| verify e aceite | `spec_body` `flash.cu:10334`, graphs `10691-10783`, `k_accept` `flash_kernels.cuh:7079` |
| MoE do decode e do verify | `flash.cu:7099-7202`, `k_route_f` `flash_kernels.cuh:6061`, `k_moe_gu` 6309, `k_moe_dn` 6485 |
| GEMV em tensor core | `src/kernels/gemv.cuh:1-40`, `gemv_h16.cuh` |
| commit adiado do GDN | `flash_kernels.cuh:1279-1426` (`k_dn_rec_d`) |
| cabeça INT4 + rescore | `flash.cu:1697-1776`, `7378-7421`, `7626-7654`; `src/kernels/head4r.cu` |
| experts no host e cache | `flash.h:279-344`, `2290`; `flash.cu:4119-4320`, `4595-5276` |
| prefill | `flash.h:113-122`; `flash.cu:6910-7098` (MoE), `6067-6159` (GDN), `6312-6750` (QSA), `9096-9311`; `flash_pfq.cuh`; `src/kernels/dn_chunk.cu` |
| formatos | `flash.cu:2007-2117`; `gemv_h16.cuh:57-197` |
| números | `docs/models/qwen4-35b-a3b.md`, `README.md`; issue club-3090 #2240 |
