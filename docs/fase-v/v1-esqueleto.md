# V1: esqueleto do caminho novo de verificacao (2026-12-13)

Frente V1 da Fase V, branch `ke-v1` (de `main` 9f85213). Entrega o **encanamento** da verificacao de T = 2..8 colunas fora do
S6, com kernels PROVISORIOS (os do prefill chamados com T colunas). O gate da V1 e correcao, nao velocidade: os numeros de
V(T) abaixo (31-44 ms) sao o ponto de partida que a V0a/b/c e a V2 vao derrubar para a meta do seppia (9,1 ms curto, 9,8 ms a 29k;
`docs/fase-v/v0d-seppia-nsys.md` da frente V0d).

`QR_VPATH=1` liga o caminho. Padrao desligado ate a V2: sem a variavel nada muda (S6 em tudo). `QR_VERIFY_EXACT=1` continua indo
para o S6 bit a bit, mesmo com `QR_VPATH=1`.

## 1. Desenho

`Model::verify` (s6.rs), quando `vpath(exact, n)` (variavel ligada, nao exato, sem imagens no estado, 2 <= n <= 8), em vez de
`s6_run{NC}` chama `verify_seq` (`forward/fast/verify.rs`): para cada camada `pf_layer(fw, w, il, T, pos, ...)` do prefill, com
a PLE (`inject_par_h`), a cabeca (`pf_head`) e a cola `verify.cu`. O resto de `verify` (ring do QSA, argmax/ids, aceite) e o mesmo.
`spec_fits` aceita o caminho (sem a regra de cruzar S6_MAX_POS: os kernels do prefill nao tem esse limite).

Pontas do `pf_layer` (so ativas dentro de `verify_seq`, via `fw.vk.get().filter(|v| v.on())`; fora disso o prefill e identico):
- ramo GDN: `VerK::gdn` em vez de `gdn_decode_t(nt = T)`;
- depois do gancho do DFlash2: `VerK::stash_a` (copia a entrada do misturador das camadas de atencao para `acc`).

### Estado compartilhado e rollback (o contrato do S6 "pendente", reproduzido)

O S6 verifica T colunas e deixa o estado **depois da coluna 0**; as entradas das colunas 1..T-1 ficam em `pend` e o `s6_commit(c)`
as aplica. O caminho novo deixa exatamente o mesmo, assim `spec_commit`, `s6_commit`, `s6_ring`/`s6_idx`, `head_in`/`logits_col`,
a cabeca triada, o sorteio na GPU e o `s6_accept` ficam como estao. Nao ha rollback novo.

| estado | o que o caminho novo faz | quem desfaz/aplica |
|---|---|---|
| KV | `pf_layer` grava as T posicoes (posicional: o rejeitado e regravado) | nada |
| GDN S e conv | `gdn_decode_t(nt = 1)` na coluna 0 no estado real; copia conv e S para um estado de rascunho (`VerK::scr`); `gdn_decode_t` das colunas 1..T-1 no rascunho (conta e descarta); `v1_gdn_pend` grava conv cru e beta/decaimento das colunas 1..T-1 em `PD_CONV`/`PD_BD` | `s6_commit(a)` aplica `a` colunas com as contas do T = 1: S avanca a + 1 passos |
| historico da PLE | `inject_par_h(.., nh = 1)` avanca so a coluna 0; `v1_ple_pend` grava o nrm das demais em `PD_PLE` | `s6_commit` fase 1 |
| anel/pools do QSA | `pf_index` grava as T colunas; `v1_stash_a` guarda a entrada do misturador por coluna em `acc` | `s6_ring` (antes) e `s6_idx` do commit, como no S6 (o laco por coluna do `verify` e do S6 e so dele) |
| anel do DFlash2 | o `pf_layer` ja grava (camadas 20..36 passo 4) | `hook_cols` retorna cedo quando o ultimo verify foi pelo caminho novo |
| cabeca | `pf_head` e `v1_head_in`: a entrada da cabeca da coluna j em `acc`, regiao NLAY, `OA`; zera os contadores da cabeca | `launch_v` (cabeca triada) le de la |
| `epoch`/`ctr0` | **nao** se mexe no caminho novo (o `s6_run` seguinte espera `epoch * nsm`) | |

`verify.cu` tem as constantes do layout copiadas de `s6.cu` (`OA`, `LZ`, `LW`, `PD_*`); o teste `glue_constants_match_s6` as confere
contra `s6.cu` e `s6.rs` (um enum que mude em `s6.cu` quebra o teste, nao o decode).

### Sem CUDA graph nesta etapa

A `king-cuda` captura grafos mas nao tem `cuGraphExecKernelNodeSetParams`; os kernels do prefill recebem `pos0` e tamanhos por valor,
entao um grafo por largura congelaria a posicao. Os kernels da V2 devem ler a posicao de um descritor no dispositivo (como o S6
le `pos`) e entao entram num grafo por largura {2, 4, 8} (larguras intermediarias: a seguinte com colunas mortas, medido). Por
ora os ~1750 lancamentos de kernel por verificacao saem direto no stream; no trace do nsys o relogio e 40,5 ms contra 31,7 ms de
soma de kernels (T = 8 curto): ~9 ms de lancamento no host, que o grafo elimina.

## 2. Gancho para a V2 (commit e flush)

O pedido da V0c (rollback do GDN por commit preguicoso, c60d17d `ke-v0c`: o passo de m colunas nao grava S; guarda k, d, delta por
camada e o prologo da rodada seguinte aplica o prefixo aceito `a` lido do dispositivo) encaixa assim:
- **ponto de commit**: `Model::spec_commit(a)` (a aceitacao `a` ja esta no dispositivo em `acc`, `s6_accept`) que hoje lanca `s6_commit`
  junto do proximo `s6_run`. E o unico lugar que aplica `a`; o substituto da V0c entra no lugar do ramo GDN de `s6_commit` (fase 0)
  e dos buffers `pend` `PD_CONV`/`PD_BD` (que passam a ser os k, d, delta por camada).
- **onde o passo grava hoje**: `VerK::gdn` (coluna 0 no estado real + rascunho + `v1_gdn_pend`). Com a V0c ela vira "calcular e guardar
  k, d, delta das m colunas" sem tocar S, e o estado real so muda no prologo seguinte. `VerK::scr` (rascunho) some.
- **flush**: o pendente tem de ser aplicado antes (a) do T = 1 do S6 (`decode_s6` ja aplica o commit pendente no inicio: e o ponto
  unico, hoje `s6_commit` dentro do proprio `s6_run`) e (b) dos retratos de estado do prompt-cache do server (hoje o `spec_commit`
  precede o retrato; a V2 mantem essa ordem ou chama o flush). Nada disso foi alterado na V1: o contrato "estado depois da coluna 0
  + pendente" ja e o contrato de flush.
- a atencao das m colunas da V0c (`sel[col][516]`, PK f16) substitui `pf_fa` + `pf_index` na ponta `pf_layer` (ramo atencao) mantendo
  `stash_a`.

## 3. Interface onde os kernels da V0 entram

Em `forward/fast/prefill.rs`, dentro de `pf_layer`, uma etapa por vez (cada uma vira um kernel de grade cheia sem mexer no resto):
| etapa | hoje (provisorio) | ponta |
|---|---|---|
| HC pre/pos | `hc_split_t`, `hc_post_norm_t` | `pmix`/`pf_layer` |
| densos (qkv, saida, shared, proj. GDN) | `mmq_*` (`gemv_t`) | funcoes `mmq` |
| GDN | `gdn_decode_t` via `VerK::gdn` | `VerK::gdn` |
| atencao | `pf_fa` / `attn.decode_t` e `pf_index` | ramo atencao de `pf_layer` + `stash_a` |
| roteador | `pf_sgemm_nt` (F32) + `moe_route_t` | linha 641 |
| experts | `mmq_moe_group` + `mmq_iq4_xs_m16`/`mmq_q4_k_m16` | MoE agrupado |
| PLE | `pf_sgemm_bf16` (key, value) + `ple_*` | `verify_seq` (no `ple_il`) |
| cabeca | `pf_head` (`pmix`) + `v1_head_in` | fim de `verify_seq` |

`verify_seq(toks, pos, emb, rn, acc, pend, qsa)` e a unica entrada; ela recebe os mesmos ponteiros que o `s6_run`. A assinatura
publica das funcoes do prefill (`Ws`, `PfK::new`, `sgemm`, `tick`, `pf_layer`) so ganhou visibilidade `pub(super)`; a frente P (`ke-pfv`)
pode mudar os kernels sem quebrar a V1 enquanto as assinaturas valerem.

## 4. Fidelidade (criterio relaxado D1: so trocas de argmax com gap >= `QR_VEPS` = 0,05 contam)

`king --vcheck 2,4,8 -n 2000` com `QR_VPATH=1` (o T = 1 de referencia e o S6; a coluna j da verificacao contra o passo T = 1 j):

| caso (T = 2 / 4 / 8) | posicoes | argmax igual | trocas | trocas com gap >= 0,05 | `\|dif\|` top-8, media |
|---|---|---|---|---|---|
| curto | ~2000 | 98,3 / 98,2 / 98,6 % | 34 / 36 / 27 | 27 / 32 / 24 | 0,30 / 0,33 / 0,31 |
| curto, `QR_VREJ=1` | ~2000 | 98,6 / 98,5 / 98,5 % | 28 / 29 / 29 | 24 / 24 / 24 | 0,30 / 0,32 / 0,33 |
| curto, `QR_VREJ=2` | ~2000 | 98,6 / 98,6 / 98,6 % | 28 / 28 / 28 | 24 / 24 / 24 | 0,30 / 0,30 / 0,30 |
| 29k | ~2000 | 97,3 / 97,5 / 97,2 % | 53 / 50 / 56 | 47 / 45 / 49 | 0,44 / 0,44 / 0,45 |
| 29k, `QR_VREJ=1` (-n 1000) | ~1000 | 97,5 / 97,7 / 97,4 % | 25 / 23 / 26 | 25 / 21 / 26 | 0,42 / 0,42 / 0,42 |
| 29k, `QR_VREJ=2` (-n 1000) | ~1000 | 97,5 / 97,5 / 97,5 % | 25 / 25 / 25 | 25 / 25 / 25 | 0,42 / 0,42 / 0,42 |

(logs `logs/v_*.txt` da worktree, nao versionados; ids diferentes do T = 1 contados por posicao.) **O criterio "zero trocas com gap >= 0,05"
NAO passa**: ha ~1,2 % (curto) e ~2,5 % (29k) de posicoes com troca fora do empate. O que isso e e o que nao e:
- o erro e **uniforme em T** (T = 2 igual a T = 8) e igual com e sem rejeicao (`QR_VREJ`): nao e estado do GDN/KV/QSA corrompido pelo
  commit/rollback, e a diferenca numerica entre as contas do prefill (MMQ, `gdn_decode_t`, `pf_fa`) e as do S6 (acumulacao em
  int8/dp4a, GDN fundido), cuja saida inteira difere em todas as posicoes (2048 de 2048 floats ja na posicao 0). O S6 ja tinha o
  mesmo efeito na coluna 0 antes de ficar bit a bit (mtp-plan: argmax trocava em 90 de 1061 posicoes, logits 0,86 de mediana).
- a aceitacao nunca saiu errada (`aceitacao errada` = 0 em todos os logs).
- o que a D1 deve julgar e a qualidade: o golden.

**Golden greedy1000 por verificacao** (`king --vcheck T --check golden/greedy1000/greedy.json`, teacher-forcing do golden em blocos de
T pelo `verify` + `spec_commit`; cada posicao conta uma vez): **T=2 908/999, T=4 919/1000, T=8 913/995** (portao >= 905; o T = 1 do S6 da 906/1000).
Passa.

`king --spec` (lookup + DFlash2) com `QR_VPATH=1`: roda, rollback e aceitacao funcionam (DFlash2 aceita 78-88 %), mas **nao e identico
ao T = 1** (primeira divergencia no token 34, gap de 0,0037 no T = 1: um empate), como previsto na D1. Com 31-44 ms por verificacao o
especulativo fica abaixo do T = 1 (0,85x curto, 0,74x a 29k; o baseline S6 da 1,24x e 1,16x): o criterio de velocidade e da V2.

`tools/server-check.py` com `KING_SPEC=1 QR_VPATH=1`: seed, cache, tools, disconnect, ui, special passam; **basic e ckpt falham**,
porque comparam texto de duas respostas greedy (stream contra nao-stream; retomada de checkpoint) e o relaxado nao e deterministico
entre duas execucoes (a historia do rascunho muda os blocos). Com `QR_VERIFY_EXACT=1` os 8 passam (S6). Esses dois testes precisam de uma
versao relaxada (tolerar divergencia depois de um quase-empate) quando o caminho novo virar padrao.

V(1) do S6, antes e depois: 4,842 ms (curto) e 5,597 ms (29k) sem `QR_VPATH`; 4,846-4,859 e 5,597-5,607 com ele: inalterado.

## 5. V(T) e decomposicao

V(T) medio de `--vcheck` (mediana por lancamento, inclui o commit; ms):

| | V(1) | V(2) | V(4) | V(8) |
|---|---|---|---|---|
| S6, curto | 4,84 | 8,30 | 11,18 | 16,88 |
| **caminho novo, curto** | 4,85 | 31,3 | 32,9 | 35,5 |
| S6, 29k | 5,60 | 9,18 | 12,58 | 19,26 |
| **caminho novo, 29k** | 5,60 | 34,4 | 36,2 | 39,5 |
| seppia (V0d), curto / 29k | 6,0 / 6,3 | 7,6 / 8,2 | 7,2 / 7,8 | 9,1 / 9,8 |

Por etapa, **tempo de kernel por verificacao (nsys, ms; `tools/v1_nsys.py`)**, agrupado nas categorias do doc da V0d para lado a lado.
T = 8 curto / T = 8 29k / T = 2 curto; "seppia" = V0d m=8 curto / 29k:

| categoria (kernels do caminho novo) | T=8 curto | T=8 29k | T=2 curto | seppia curto / 29k |
|---|---|---|---|---|
| MoE roteador (`pf_sgemm_nt` F32, `moe_route_t`, `moe_post_norm4_t`, `mmq_moe_group`, gather) | 8,9 | 9,0 | 8,8 | 0,32 / 0,31 |
| MoE experts (`mmq_iq4_xs_m16` 4,2; `mmq_q4_k_m16` 2,2) | 6,4 | 6,3 | 3,4 | 2,12 + 1,11 (+ 0,08 quantiza) / 2,22 + 1,17 |
| densos (`mmq_q8_0_j32`, `q5_k`, `q6_k`, quantiza, reduce) | 6,6 | 6,6 | 6,4 | ~1,9 (proj. GDN + QKV + saida + shared) |
| cabeca (`s6_head`, `s6_hscr_v8`, argmax) | 4,8 | 5,4 | 1,4 | 0,53 / 0,52 |
| PLE (`pf_sgemm_bf16` key/value) | 2,9 | 2,9 | 2,8 | 0,06 |
| GDN (`gdn_delta_t`, conv, prep, norm, `v1_gdn_pend`) | 1,0 | 1,0 | ~0,9 | 0,75 + 0,15 |
| atencao + indexador QSA | 0,45 | 5,3 | 0,46 | 0,38 / 1,03 (nucleo + indexador) |
| HC (`hc_split_t`, `hc_post_norm_t`) | 0,3 | 0,3 | 0,3 | 1,24 + 0,21 |
| commit (`s6_commit`) + cola `v1_*` | 0,25 | 0,25 | | |
| **soma dos kernels** | **31,7** | **37,1** | **24,5** | **9,1 / 9,8** |
| relogio da GPU no trace (com lancamento do host) | 40,5 | 45,8 | 32,5 | |

Leitura para a V2 (o que falta, em ms, ate o seppia):
- **O roteador F32 e o maior**: `pf_sgemm_nt` leva 195 us por camada (7,8 ms), igual em T = 2 e T = 8 (latencia, nao bytes). O seppia faz 0,3 ms.
- PLE por `sgemm` bf16 (2,9 ms, 12 chamadas de 240 us) contra 0,06 ms: e uma etapa que o S6 faz fundida.
- A cabeca triada (`s6_head` + `s6_hscr`) e a mesma do S6 e custa 4,8 ms em T = 8: o S6 a tem dentro do seu 16,9. O seppia faz 0,5 ms (LM head
  Q6_K lido uma vez para as 8 colunas); aqui ela le por coluna. A V0 de cabeca ataca isto.
- experts + densos: ~13 ms contra ~5,7 do seppia; sao os gemm MMQ do prefill com tile de 16/32 colunas (T = 8 usa meio tile).
- a atencao a 29k custa +4,9 ms (`pf_fa` 490 us por camada x 10) contra +0,35 do seppia; o QSA (indexador) +0,4 ms.
- **~9 ms de lancamento no host** (40,5 de relogio contra 31,7 de kernels): ~1750 kernels por verificacao. O grafo por largura os leva a ~0.
- HC e GDN ja estao abaixo do seppia em soma (HC 0,3 contra 1,4), mas sao kernels pequenos limitados por latencia como la.
- com sync entre categorias (`QR_PF_PROF=1`) o tempo por categoria soma 37 ms (curto): a escala e a do nsys, so mais lenta.

O nsys deste trace corre dentro do `--vcheck` (os lancamentos depois do primeiro kernel `v1_*`): 12, 11 e 41 verificacoes.

## 6. Como reproduzir

Tudo sob o lock da GPU (`KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh ...`), com `KING_MODEL` e >= 1,5 GiB livres.
```sh
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
K=target/release/examples/king; P=E:/DEV/King/logs/at/prompts
QR_CUDA_ARCHS=86 cargo build --release -p king-model --example king -p king-server
$K --vcheck 2,4,8 -n 2000                                    # S6 (V(1) e V(T) de base)
QR_VPATH=1 $K --vcheck 2,4,8 -n 2000                          # curto, caminho novo
QR_VPATH=1 QR_VREJ=1 $K --vcheck 2,4,8 -n 2000                # idem com rollback (QR_VREJ=2: aceita so a coluna 0)
QR_VPATH=1 $K --vcheck 2,4,8 -n 2000 --prompt $P/deep-new.txt --ctx 32768   # 29k
for t in 2 4 8; do QR_VPATH=1 $K --vcheck $t --check golden/greedy1000/greedy.json; done   # golden (E:/DEV/King/golden)
QR_VPATH=1 QR_PF_PROF=1 $K --vcheck 2,4,8 -n 600              # tempo por categoria (com sync)
KING_DFLASH2=E:/models/Qwen4-35B-A3B-Dflash2 QR_VPATH=1 $K --spec --prompt $P/new.txt -n 400
QR_VPATH=1 nsys profile -o logs/nsys_s8 --trace=cuda $K --vcheck 8 -n 80; nsys export -t sqlite logs/nsys_s8.nsys-rep
python tools/v1_nsys.py logs/nsys_s8.sqlite                   # kernel a kernel, por verificacao
KING_SPEC=1 QR_VPATH=1 target/release/king-server --port 8091 & python tools/server-check.py 8091 [basic|seed|...]
cargo test --release -p king-model --lib glue_constants        # constantes de verify.cu x s6.cu
```
