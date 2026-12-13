# Fase V, frente P: prefill a 29k (branch `ke-pfv`, 2026-12-13)

Base: `main` `9f85213`. Meta: >= 5000 t/s no `king-server` com o prompt `logs/at/prompts/deep-new.txt` (29118 tokens), sem piorar
4k nem o decode. Resultado: **5190-5210 t/s no server sem spec, ~5025 com DFlash2** (base 4620 / 4440), e 5260-5310 no pfbench.

## Reconciliação server x pfbench

A estimativa do estudo da seppia (~2100 t/s no server contra ~4200 no pfbench) estava errada: ela vinha de "tempo total menos
decode" de uma execução com spec/DFlash2, que superestima o prefill. Medido na base `9f85213`, 29k, KV q4_0:

| caminho | t/s |
|---|---|
| `king --pfbench`, T 4096 | 5050 |
| `king --pfbench`, T 2048 | 4815 |
| `king-server`, sem spec (`prompt_ms` do servidor) | 4620-4920 (varia com a carga da máquina) |
| `king-server`, `KING_SPEC=1` + DFlash2 | 4290-4640 |

A perda real do server era só uma: com o DFlash2 carregado a VRAM livre não deixa o `prefill_t_up` subir para 4096, e o server
ficava em T 2048 (-5 % a 29k e mais retratos `ck.at` a cada 4096 tokens). Correção (`558b0aa`): o `prefill_t_up` tenta
4096 sem empréstimo, 4096 com as cópias por colunas do King Engine (605 MiB) emprestadas ao workspace, 2048 e 2048 com empréstimo.
O empréstimo só vale para prompts de 2048 tokens ou mais (~25 ms por pedido). `KING_PF_LEND=0` desliga.

## Perfil a 29k (`QR_PF_PROF=1`, pfbench T 4096)

| etapa | base | depois |
|---|---|---|
| hc (mix/norm/post) | 0,933 s | 0,930 s |
| densos (gemv_t) | 0,977 s | 0,973 s |
| GDN recorrência | 0,563 s | 0,567 s |
| atenção (pf_fa) | 0,832 s | 0,799 s |
| indexer QSA | 0,681 s | 0,478 s |
| roteador | 0,241 s | 0,238 s |
| experts | 1,363 s | 1,256 s |
| shared | 0,124 s | 0,124 s |
| PLE | 0,174 s | 0,177 s |
| total | ~5,9 s | 5,55 s |

nsys na base (2 prefills no traço): `pf_fa` 14 %, `mmq_iq4_xs_m64` 13 %, `mmq_q8_0_j128` 11 %, `mmq_q5_k_j128` 10 %, `mmq_q4_k_m64`
8 %, `pf_ix_score` 7 %, `gdn_chunk_scan` 6 %. O maior item isolado era o `pf_ix_score` (QSA) e depois a atenção e os experts.

## Mudanças (um commit cada; A/B intercalado de pfbench, 2 rodadas, T 4096, 29k)

| commit | o que | desliga com | A/B (t/s, rodada 1 / 2) |
|---|---|---|---|
| `d5aec98` | `pf_ix_score_t`: uma lane por pool, k[128] em registradores, 8 tokens por bloco; mesma árvore de soma por cabeça | `QR_PF_IXS=0` | base 4783 / 4873; com ele 5039 / 5061 (+4 %) |
| `d3f3c3d` | q4_0 do KV dequantizado em half2 no `pf_fa` (`__byte_perm`, `|0x6400`, `-1032`, `*d`) | `QR_PF_Q4H=0` | 5039 / 5061 -> 5129 / 5138 (+1,6 %) |
| `55e10d3` | tile de 128 colunas nos experts quando o bloco tem >= 2048 colunas (`moe_g`: 17..=47 -> 64, mais -> 128) | `QR_MOE_G=64` | 16k T4096: 5224 / 5290 -> 5368 / 5399 (+2,3 %); 29k T2048: 4898 / 4917 -> 4995 / 4986 (+1,6 %); 29k T4096 ruído |
| `558b0aa` | server: bloco 4096 com cópias emprestadas | `KING_PF_LEND=0` | server+DFlash2: 4480-4640 -> 5125-5146 (primeira requisição a frio 4912) |
| `7702472` | `pf_fa` com 1 warp por bloco (mais blocos por SM) | recompilar (`FA_WARPS` no `.cu` e no `.rs`) | 5252 / 5242 -> 5321 / 5347 (+1,7 %) |

Todas as mudanças de kernel são bit a bit iguais à base (testes `pf_ix_score_t_matches`, `pf_fa_matches_pf_attn` com a dequant
half2 comparada bit a bit com a de f32, mais o pfcheck abaixo). Nenhuma assinatura pública do `prefill.rs` mudou: nada a ajustar na V1.

## Resultado final (intercalado base x atual, pfbench T 4096, t/s, 2 rodadas)

| prompt | base | atual | ganho |
|---|---|---|---|
| 4000 (T 4000) | 5391 / 5413 | 5550 / 5517 | +2,6 % |
| 16000 | 5208 / 5177 | 5454 / 5418 | +4,8 % |
| 29000 | 4984 / 4981 | 5312 / 5259 | +5,8 % |

`king-server`, deep-new (29118 tokens, `prompt_ms` do servidor, 3 requisições; 2 execuções intercaladas sem spec):

| configuração | base | atual |
|---|---|---|
| sem spec | 4624-4646 / 4560-4614 | 5190 / 5180 e 5210 / 5198 (a frio 5021 e 5112) |
| `KING_SPEC=1` + DFlash2 | 4290-4449 | 5027 / 5022 (a frio 4759) |

A base mediu menos aqui do que na primeira sessão (4860-4920): a máquina estava compartilhada com outras frentes; as comparações
são sempre intercaladas. A meta de 5000 t/s fica cumprida sem spec e com DFlash2 (a frio, a primeira requisição do processo
fica abaixo por aquecimento).

## Validação

- `king --pfcheck warpeace.txt --pflen 8192 -n 50 --ctx 12288` com `QR_PFCHECK_T="QR_MOE_G=64,QR_PF_IXS=0,QR_PF_Q4H=0,QR_MOE_G=128,QR_PF_IXS=1,QR_PF_Q4H=1"`:
  todas as variantes dão logits cos 1,0000000, max|d| 0, estado GDN idêntico e greedy 50/50 contra a configuração antiga. O
  estado que o prefill deixa serve ao decode do S6 (os 50 tokens greedy são decode do King Engine).
  A comparação com o token a token em 8192 já diverge na base (QSA decide diferente) e não é critério desta frente.
- PPL (`--ppl warpeace.txt --ctx 4096 --chunks 24`): base 5,1209 +/- 0,05279; atual 5,1209 +/- 0,05279 (idêntico).
- `cargo test --release -p king-model`: os dois testes novos passam na GPU.
- O decode não foi tocado (só kernels `pf_*` e o `moe_g` do prefill; o fatbin do S6 não mudou).
- 4k no server: não medido separadamente; o pfbench a 4000 sobe 2,6 % e o empréstimo só entra de 2048 tokens em diante (~25 ms).

## O que falhou ou foi descartado

- Primeira versão do `pf_ix_score_t` (índice `p[l+o]` dinâmico): 128 B de pilha, 4646 contra 4891 da base. Corrigido com os
  estágios da árvore escritos à mão (171 registradores, 0 spills).
- Atenção por união de pares de tokens vizinhos (K/V compartilhados): a sobreposição das seleções QSA entre tokens adjacentes é
  de 49-73 %, a união de 2 tokens fica em 1,27-1,51x os 512 pools; ganho possível ~25-35 % só no `pf_fa`, para muita complexidade. Descartado.
- KV f16 (`QR_KV=f16`): atenção 0,654 s contra 0,832 s; a dequant não é o único gargalo, o `pf_fa` é limitado por ocupação de smem e latência.
- `QR_MOE_G=32` no bloco de 4096: pior (4976 / 4912 contra 5224 / 5290 a 16k). G 128 a 29k com T 4096 não tem ganho acima do ruído.
- Ideia não feita: o scan do GDN usa só 64 blocos (grid 32x2, VS 64) em 82 SMs; VS 32 daria 128 blocos. Fica para depois (GDN = 0,57 s).

## Como reproduzir

Tudo pelo lock da GPU (`KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh ...`).

- Build: `QR_CUDA_ARCHS=86 cargo build --release -p king-model --example king` e `-p king-server` (separados).
- pfbench com variantes por variável: `sh tools/pfab.sh "base|QR_PF_IXS=0 QR_PF_Q4H=0 QR_MOE_G=64" "novo|" -- 29000 4096`
  (`KING_BIN` troca o executável, para comparar com um build da base).
- Server: `sh tools/pfsrv.sh E:/DEV/King/logs/at/prompts/deep-new.txt 3` (sobe o server na porta 8191, manda o prompt N vezes com
  `max_tokens` 1, imprime `prompt_ms` e t/s, mata só o processo que subiu). `KING_SRV` troca o executável; `KING_SPEC=1
  KING_DFLASH2=...` passam ao server.
- Perfil: `QR_PF_PROF=1 QR_PREFILL_T=4096 king --pfbench warpeace.txt --pflen 29000 --ctx 32768`.
