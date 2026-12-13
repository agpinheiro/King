# Fase V, V2: integracao da verificacao fora do S6 (estado parcial)

Ramo `ke-v2`. A verificacao de T = 2..8 colunas fora do megakernel (`QR_VPATH=1`, `verify.rs`) ganhou grafo CUDA por largura e os
kernels da V0. **Os portoes nao fecharam**: o caminho continua atras de `QR_VPATH=1`, S6 segue o padrao.

## Desenho

- Grafo por largura n (`verify_seq`): a posicao vem do descritor no dispositivo (`w.pos`), as copias do hospedeiro (pos, embeddings do PLE
  para `vk.ple_stage`) ficam antes do lancamento; planos e alocacoes (Vdense, Vmoe) sao criados fora da captura. `QR_V_GRAPH=0` desliga.
- Roteador: `V0e::route_s` (`QR_V_ROUTE=0` volta ao sgemm + `moe_route_t`). PLE: `V0e::ple` (`QR_V_PLE=0`).
- MoE: `Vmoe::moe` fundido, roteado + compartilhado, mais `v2_moe_comb` (`QR_V_MOE=0` volta ao MMQ).
- Indexador do QSA: projecao pela Vdense (BF16, K-split) e `pf_ix_qk` soma os planos parciais (`QR_V_IX=0` volta ao sgemm); no modo grafo
  pool/anel/score/select usam `pos` do dispositivo (`pf_ix_pool_d`, `pf_ix_ring_d`).
- Gancho do DFlash: `hook_rows_d` (pos0 do dispositivo).
- Ferramentas: `tools/v2run.sh LOG args` (roda sob o lock), `tools/v2nsys.sh NOME args` (nsys + `tools/v1_nsys.py`).

## V(T) medido (`--vcheck`, mediana, ms; seppia ~9.1-9.8 em T=8)

| | curto T=2 | T=4 | T=8 | 29k T=2 | T=4 | T=8 |
|---|---|---|---|---|---|---|
| V1 (esqueleto) | | | 35.1 | | | |
| V2 agora | 13.6* | 15.0* | 15.7-16.4 | 15.93 | 17.54 | 20.72 |
| S6 (T=8) | | | 16.9 | | | 19.3 |

(*antes do indexador pela Vdense.) T=1 intacto: 4.7 ms curto, 5.57-5.60 ms a 29k. Quebra por etapa em T=8 curto (nsys, us por
verificacao): MoE fundido 4700, mmq_q8_0 2320, mmq_q5_k 2020, cabeca S6 (so no vcheck) ~3200, hscr 1650, mmq_q6_k 690, GDN ~1050,
pf_fa 440, roteador 400, mmq_reduce 350, hc_post_norm 320, indexador 300, quant 230, commit 170, PLE 56. A 29k o `pf_fa` (~4.9 ms) e o
resto da distancia: falta portar a atencao da V0c (kernel exige KV q4_0 do `kvq4.cuh`; o `king` usa KV F16 por padrao e a selecao
aproximada do top-512 difere da exata do T=1) e a cabeca V0e e o GDN preguicoso.

## Fidelidade (criterio D3: so conta troca de argmax com gap >= 0.5 no T=1; `QR_VEPS` padrao 0.5)

Trocas com gap >= 0.5, `--vcheck 8`, curto, 999 posicoes:

| caminho | trocas totais | gap >= 0.5 | por mil | |dif| medio top-8 |
|---|---|---|---|---|
| V1 puro (prefill, todos QR_V_*=0) | 23 | 8 | 8.0 | 0.298 |
| V2 novo | 23 | 9 | 9.0 | 0.320 |

29k (40 posicoes, deep-new): T=2/4/8 uma troca cada, gap 0.133 (0 com >= 0.5), |dif| medio 0.28-0.29. Amostra pequena demais para uma
taxa por mil.

Bisecao (T=8, n=300, desligando uma etapa por vez): MoE=0: 1 troca >= 0.5; ROUTE=0: 2; IX=0: 4; PLE=0: 1; tudo ligado: 3. Nenhuma etapa
isolada limpa as trocas (as posicoes 217-226 trocam ate no caminho V1 antigo). Uma diferenca: o novo tem 3 trocas para um id fora do top-8
do T=1 ("inf"), o V1 puro nenhuma, e MoE=0 tambem nenhuma: o MoE fundido merece olhar do `ke-v2opt`. Nao foi feita a diferenca por camada
contra o S6 (o `QR_VDUMP` so mostra a primeira regiao diferente no primeiro bloco), entao bug fino vs ruido nao esta decidido; a taxa
iguala a da referencia, o que aponta ruido.

Golden (`E:/DEV/King/golden/greedy1000/greedy.json`, top-1 por verificacao): T=2 918/999, T=4 919/1000, T=8 905/995 (portao 905/1000:
T=8 no limite). `QR_VREJ`, PPL, `server-check.py` (modo tolerante) e `QR_VERIFY_EXACT=1` **nao rodados** nesta rodada.

## Portoes

| portao | meta | medido | |
|---|---|---|---|
| V(8) 29k | <= 11.5 ms | 20.7 | nao |
| V(8) curto | <= 10.5 ms | 15.7-16.4 | nao |
| t/s server (new, deep-new, edit, chat) | 330/320/600/>=T=1 | nao medido | |
| fidelidade | D3 | taxa = referencia; golden ok | parcial |

## Pendente

Atencao V0c para 29k; cabeca V0e (so greedy, com `lg` para vcheck/amostragem); GDN preguicoso com descargas (T=1, snapshots do cache de
prompt do server, fim do pedido); politica `KING_SPEC_V` e tamanho do rascunho DFlash2; A/B do `king-server` nos 7 prompts; PPL;
diferenca por camada; merge do `ke-v2opt`.

## Reproduzir

`QR_CUDA_ARCHS=86 cargo build --release --example king`; `tools/v2run.sh logs/x.log --vcheck 2,4,8 -n 300` (29k: `--prompt
E:/DEV/King/logs/at/prompts/deep-new.txt --ctx 32768`); referencia V1 puro: `QR_V_GRAPH=0 QR_V_ROUTE=0 QR_V_PLE=0 QR_V_MOE=0 QR_V_IX=0`;
golden: `--vcheck T --check E:/DEV/King/golden/greedy1000/greedy.json`.
