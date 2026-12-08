# King — plano

Runner próprio, Rust + CUDA, só para **Qwen4-35B-A3B (arch `qwen4exp`) numa RTX 3090**, batch 1.
Não é um framework: um modelo, uma placa, um caminho de decode.

## Requisitos (do usuário)

1. **Overhead baixíssimo.**
2. **≥95% da largura de banda em uso** durante o decode.

### O que "95%" quer dizer aqui (medido, 2026-12-04)

`tools/bwtest/bwtest.cu`: leitura pura, blocos de 64 KiB a 640 MiB em ordem embaralhada.

| | GB/s |
|---|---|
| nominal (9751 MHz × 384 bits) | 936 |
| **teto real de leitura** (qualquer tamanho de bloco, unroll 1/4/8) | **884** (94,5% do nominal) |
| memcpy D2D | 808–826 |

95% de 936 = 889 GB/s é **acima do que o hardware entrega**. A régua do projeto é o teto real:
**meta = ≥840 GB/s efetivos** (95% de 884).
**Revista em 2026-12-05 com o usuário: ~80% (≈ 700 GB/s)**, depois da rodada 4 do megakernel e da
revisão independente (ver F4); 95% fica como teto teórico.

**Banda efetiva** = bytes que o token *precisa* ler/escrever ÷ tempo de parede do token medido no
host (launch, sync e sampling incluídos). Bytes lidos a mais (releitura, padding) não contam a favor.

### Bytes por token (do GGUF `UD-IQ4_XS`, 40 camadas, sem MTP)

| grupo | MiB |
|---|---|
| GDN: `attn_qkv_gate` Q5_K + `ssm_out` Q8_0, ×30 | 758 |
| experts roteados: 8 de 256, gate/up IQ4_XS + down Q4_K, ×40 | 520 |
| `output` (vocab 248.320, Q6_K) | 398 |
| hyper-connections: `hc_{attn,ffn}_{up,down_inject}`, ×40 | 304 |
| atenção (q/k/v/o) + indexer, ×10 | 301 |
| shared expert, ×40 | 128 |
| estado GDN f32, lê + escreve (32 heads × 128 × 128 × 4 B = 2 MiB/camada) | 120 |
| roteador `ffn_gate_inp` **F32**, ×40 | 80 |
| `ple_key`/`ple_value` + resto | ~44 |
| **total, contexto curto** | **~2.650 MiB = 2,78 GB** |

KV e chaves do indexer crescem com o contexto (q4_0: ~5,6 KiB por posição só no KV) — entram no
numerador quando forem lidos.

**Teto: 318 t/s a 100%, ~302 t/s a 95%**, sem MTP. Hoje o llama.cpp faz ~110 (≈ 330 GB/s, 37%).

### Por que isso obriga a um desenho específico (medido, `tools/bwtest/synctest.cu`)

| fronteira de dependência | custo |
|---|---|
| kernel fora de grafo (WDDM) | 9–25 µs |
| kernel dentro de CUDA graph | 0,86 µs |
| `grid.sync()` cooperativo | 0,72 µs |
| barreira com atomics, 1 bloco/SM | 0,63 µs |
| 1 launch + evento, isolado | 8,2 µs |

Um token tem ~400 dependências (por camada: hc-pre, norm, projeções, mistura GDN/atenção, hc-post,
roteador, top-k, experts, hc-post). Mesmo a barreira mais barata custa 400 × 0,63 = 0,25 ms = **8%
de um token de 3,15 ms**, e depois de cada barreira a memória leva ~1 µs para voltar a encher o
pipeline. Grafo de kernels, por mais fundido que seja, para em ~85%.

**Conclusão de desenho: a leitura de pesos não pode parar nas dependências.** Pesos não dependem da
ativação; só a conta depende. Então:

- **um kernel persistente por token** (1 bloco/SM, 82 blocos), um launch e um sync por token;
- dentro dele, **warps produtoras** puxam tiles de peso (cp.async para shared memory, prefetch para
  o L2) seguindo uma **agenda estática** gerada na carga do modelo, sem esperar nada;
- **warps consumidoras** esperam só o contador de dependência da tarefa (flag em memória global,
  sem barreira global) e fazem a conta com o tile que já está no chip;
- a única leitura que depende de dado é a dos **experts roteados** (precisa do top-k). Enquanto o
  roteador e o top-k rodam, as produtoras puxam o shared expert e os pesos da próxima camada.
  82 SMs × ~96 KiB de shared + 6 MiB de L2 ≈ 14 MiB em voo — sobra para cobrir essa janela.

É a ideia dos "megakernels" (Hazy Research, Mirage MPK) aplicada a um modelo só, com agenda fixa.
Risco declarado: ninguém publicou 95% fim-a-fim num token de decode. 95% é atingível por GEMV
isolado (o bwtest mostra); fechar a conta inteira depende de esconder as fases que não são de
streaming (top-k, recorrência GDN, atenção, sampling) atrás das leituras.

## Decisões

| decisão | escolha | por quê |
|---|---|---|
| host | Rust, FFI própria ao driver API (`nvcuda.dll` via `raw-dylib`, ~25 funções), kernels `.cu` compilados pelo `build.rs` com nvcc → cubin `sm_86` | sem runtime C++ nem crate de binding no meio; medido: launch pelo Rust custa o mesmo que pelo C e o `read_bw` chega a 887 GB/s |
| formato | GGUF continua sendo a **fonte**; na carga os pesos são **re-arrumados** (mesmos bits quantizados, layout em tiles do kernel) | sem requantizar não há perda nova e a comparação com o llama.cpp vale; re-tiling dá leitura 100% coalescida |
| requantização | **fora** até a fase 6 | mudar bits muda qualidade; primeiro provar a banda com os bits de hoje |
| PLE (tabela n-gram, 160M linhas IQ4_NL, 10,7 GiB) | fica na RAM, **pinned + mapeada**; o megakernel calcula os 16 hashes e lê as 16 linhas (16 × 72 B) direto pelo PCIe enquanto a camada 0 roda | só a camada 1 usa PLE (`docs/qwen4exp-forward.md` §4), então a latência do PCIe some atrás da camada 0 e o host não entra no caminho crítico. Fallback: gather na CPU + cópia de 8 KiB, se pinar 10,7 GiB não for viável |
| sampling | na GPU (argmax/top-k/top-p) dentro do kernel; o host só recebe o id | sem round-trip de logits (vocab 248k × 4 B ≈ 1 MiB) |
| crates | **um crate** `qwen-runner` com módulos; divide só se doer | ponytail: sem abstração antes da hora |
| prefill | kernels separados de GEMM com tensor core (dequant → mma), depois do decode | o decode é o requisito; prefill é outra física (compute-bound) |

## Fases (cada uma com portão medido)

**F0 — Régua.** ✅ teto 884 GB/s; custo de fronteira 0,63–0,86 µs; bytes/token 2,78 GB.

Pontos do forward que mudam o desenho (detalhe em `docs/qwen4exp-forward.md`):
- Não há norm por camada nem `output_norm`: o resíduo são **4 streams `[2048, 4]`** e cada mixer,
  FFN e a cabeça começam por um "HC mix" (RMS por stream → `silu(down@x/4)` → `up@` → sigmoid →
  média) e terminam num "HC combine" com 4 escalares de injeção. São as dependências curtas que
  mais aparecem por camada: o alvo número 1 da sobreposição.
- GDN: a cabeça q/k usada é `h % 16` (não `h/2`); o gate da norm é sigmoid, não SiLU.
- Atenção: q e gate vêm intercalados por head em `attn_q`; IMROPE n_rot 64 seções [11,11,10,0].
- Indexer QSA em toda camada de atenção: pools de 4 posições, top 512 pools + cauda. **Abaixo de
  ~2.048 tokens é exatamente atenção densa causal** — F2–F4 podem ignorá-lo; ele entra em F5.
- O roteador é softmax top-8 renormalizado; o shared expert tem gate `sigmoid(dot(...))`.

Dúvidas abertas herdadas da spec (§9) que F1 resolve empiricamente comparando com os dumps:
desempate do top-k, `swiglu_clamp`/escalas ausentes do GGUF (assumidos default), posições y/x do
IMROPE em texto = `pos`, alinhamento (h, token) do MTP após draft rejeitado.

**F1 — Referência dourada.** Patch/ferramenta no llama.cpp que despeja os tensores intermediários
(por camada: entrada hc, saída da mistura, roteador/top-k, saída da camada; logits) de um prompt
fixo em `.npy`. Também 1.000 tokens greedy de referência.
*Portão:* dumps reproduzíveis bit a bit entre duas execuções.
✅ 2026-12-04: `golden/ref64` (55 tokens de prompt, KV f16, passos prompt/0/1: 5.358 + 2 × 5.390
tensores, 4,8 GiB) — duas execuções idênticas byte a byte. `golden/greedy1000`: 1.000 tokens
greedy em 21 s. Tudo na GPU (42/42 camadas; na CPU só a tabela PLE).

**F2 — Forward correto, sem pressa.** GGUF + mmap, tokenizer, um kernel simples por operação,
dequant ingênuo, tudo f32. Compara camada a camada com F1.
*Portão:* cos ≥ 0,999 por camada; top-1 dos logits igual em ≥ 99% de 1.000 posições; greedy de 256
tokens idêntico ao llama.cpp (ou a divergência explicada pelo q8_1 das ativações do llama.cpp).
✅ 2026-12-04, portão revisto: top-1 ≥ 99% em sequência longa não é alcançável sem aritmética
bit-exata no roteador (256 experts, empates no 8º lugar; nossas duas variantes f32/Q8_1 divergem
entre si tanto quanto do llama.cpp). Valeu **paridade de PPL e KLD** (`king --ppl`, ctx 1024):
warpeace 1,2781 vs 1,2801; texto novo (não memorizado, 10k tokens) 5,328 vs 5,294 (+0,65%,
stderr 2,5%); KLD médio vs llama.cpp 0,009, igual ao piso do próprio llama.cpp batched vs batch-1
(0,007); mesmo top-1 em 99,3%. Armadilha: o `llama-perplexity` lê o arquivo em modo texto (CRLF→LF).
Decode ingênuo Resident: ~40 t/s.

**F3 — GEMV no teto.** Um kernel por formato (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32) e por
forma real do modelo, sobre o layout re-arrumado.
*Portão:* cada um ≥ 860 GB/s isolado (97% do teto), saída idêntica à de F2.
🟡 2026-12-04 (`gemv_fast`, `examples/gemv_bench.rs`, bench sem reuso de L2, GPU quieta): um launch
com todas as cópias chega a **79–96%** de 884 — router 847, Q4_K down 822, attn_q 831, ssm_out 825,
output 812, hc_up 815, Q5_K qkv 798, IQ4_XS experts 787, hc_down 699. Nenhuma forma passa de 860 num
launch: o resto é rampa/cauda por launch (2–17 MiB por matriz), que só o megakernel amortiza. Ativação
x: f32 para Q8_0/Q6_K, int8+dp4a para o resto (medido por tipo). Pendentes: J e (W,P) por forma,
hc_down em f32 (precisa de smem dinâmica > 48 KiB pela FFI).

**F4 — Megakernel.** Agenda estática, produtoras/consumidoras, flags de dependência, experts com
prefetch pós-top-k, sampling na GPU.
*Portão:* ~~≥ 840 GB/s~~ → **~80% de 884 (≈ 700 GB/s)** por passo em contexto curto (revisto 2026-12-05), greedy igual ao de F2.
Medidas intermediárias valem: ≥ 85% já é 2,6× o llama.cpp de hoje.
F4a (referência sem megakernel) 2026-12-05: pesos repacked + `gemv_fast` + **um CUDA graph por
token** (~1.600 nós) → **~125 t/s, 7,8–8,1 ms/token, ~350 GB/s = ~40% de 884**. Bytes/token medidos
das tensores carregadas: 2.642 MiB (bate com a tabela). PPL texto novo 5,344 (F2: 5,328, stderr
0,13); greedy 91,5%. O tempo some em nós dependentes de 2–17 MiB que nunca chegam ao regime e na
cadeia HC (hc_norm/split/pre/post ≈ 37% do token); argmax de 1 bloco ≈ 75 µs. Confirma o desenho:
o ganho tem de vir de manter os pesos fluindo através das dependências, não de GEMV isolado melhor.
F4a-2/3 2026-12-05: embedding na GPU, token t+1 lançado antes do id (wait_flag para a PLE), argmax
multi-bloco; hc_down em f32 (smem 96 KiB), hc_split+hc_up+hc_pre fundidos no epílogo do hc_up,
hc_post+hc_norm fundidos, staging f32 vetorizado, J=4 nos experts → **149 t/s, 6,7 ms/token,
413 GB/s = 46,7% de 884** (bench 300 tokens, quente). PPL texto novo 5,341. Prefetch L2 por ramo
concorrente do graph (`QR_PF`): sem ganho (código removido em 2026-12-06). Pendentes: fusões do GDN e da cadeia
router→top-k→experts; GEMVs pequenos levam 6–9 µs contra ~3 µs de piso.
F4a-4 2026-12-05 (fusoes do graph, medidas por span nsys): swiglu na carga do x dos downs -90 us/token;
moe_out+hc_post_norm ~0; gate do shexp como linha 257 do router f32 -55 us/token (muda a ordem de
soma: PPL 5,3253 vs 5,341, dentro de ±0,13); GDN conv+delta+norm num kernel so: 306 us contra 253
dos tres, REJEITADO (patch em logs/f4-rejected.patch). Total ~-150 us: **151 t/s, 6,61 ms/token,
419 GB/s = 47,4%**. A meta de 80% nao vem de fusao de kernels pequenos.
F4b megakernel (rodadas 1–3, logs em `logs/mk/`; `mk.rs`, `mk.cu`, `mk4.cu`, `mkpro.cu` e os exemplos
`mk_bench`/`mk4_bench` removidos em 2026-12-06): correto, mas 15,1 → 17,7 → **17,2 ms/token**.
A linha do tempo por SM mostrou que o prefetch funciona (pesos pedidos ~70 µs antes do uso); o
custo é o x montado pelo último a chegar (~8 ms/token), o desequilíbrio entre SMs (~5,7 ms) e a
liberação (~2 ms). Mesmo zerando o x a estimativa é ~9 ms, pior que o graph. **Pausado.** Achado
útil: streaming com 16 warps lendo direto (`ld.global.nc`, sem anel) dá 848–868 GB/s (96–98%).
**King Engine (S6, intermediário local) no modelo real, 2026-12-05, `QR_MK=2`:** 5,43 ms f32 (184 t/s) e
**5,09 ms com x int8 nas linhas (`QR_S6_X8R=1`, 197 t/s)** contra 6,52 ms (153 t/s) do graph. PPL f32 5,3387,
int8 linhas 5,3456 (graph 5,3253 ±0,13); top-1 290–291/300; testes passam. Um lançamento por token: imune
a carga de CPU no host (com o rust-analyzer reindexando, o graph caiu para 12 ms e o King Engine ficou em
5,03). **Contexto > 2048 (branch `ke-ctx`, 2026-12-05):** de pos 2048 em diante roda `s6_run_long`
(mesmo corpo, template), com atenção densa por flash-decoding por cabeça kv: os 32 SMs de cada kv dividem
as posições, leem K/V uma vez para as 8 cabeças q, parciais em L2 e combine em cada SM. O "salto de 3 ms"
era o PLE no host (16 page faults por token no shard mmapado), resolvido com `PrefetchVirtualMemory` das
16 linhas (prep 1877 → ~300 µs em texto frio, ~60 µs quente). Mediana X8R, King/graph: 4k 5,56/10,57 ms,
8k 6,23/14,65, 11k 6,01/17,72, 16k 6,22, 31k 7,3–7,5 (o graph para em 12000 células). Inclinação ~52 µs/1k
posições contra ~22 do limite de bytes; custo fixo do `s6_run_long` ~+330 µs. ctx 1024 inalterado
(5042 contra 5041 µs). PPL ctx 4096: 4,4585 f32 e 4,4626 X8R (graph 4,4818). mkdiff 8192: top-1 7784/8192,
cos médio ≥0,989. Sem referência acima de 12000. Pendente para virar padrão: indexer QSA (o MTP não compensa, ver abaixo); KV q4_0 feito (branch `ke-kvq4`, F5 abaixo). Detalhes em
`docs/banda-possibilidades.md` §12–14 e `tools/probe/results/s6_int.txt`.
**MTP sobre o King Engine (branch `ke-mtp`, 2026-12-05): parado no portão do verify, não integrado.** Protótipo
(commits `eba1319` e `58ca92f`, revertidos na ponta da branch; `QR_S6_NC=2/3`): linhas, cabeça e top-k com T colunas
sobre o mesmo x e experts distintos por coluna; HC, colunas Q8_0, GDN, atenção e PLE ainda com uma coluna, ou seja,
um **piso**. Mesma sessão, bench 300, ctx 1024: King Engine puro (X8R) 5,07 ms (194 t/s); protótipo T=1 5,31; **T=2
7,05 ms, T=3 8,44 ms** (portão: T=2 < ~7); verify do graph 6,39 / 8,74 / 11,91 ms (T=1/2/3). Perfil (`QR_S6_PROF`,
µs/token, T=1 → T=2 → T=3): experts gate/up 724 → 1523 → 2435 e down 364 → 712 → 1037 (exatamente T×: bytes e
conta de 8T experts distintos); linhas q/k 440 → 657 → 737; v/z 720 → 745 → 809; router 78 → 113 → 142; cabeça
522 → 519 → 539. As linhas densas quase não pagam pelas colunas extras; os experts pagam tudo. Emitir as cargas de
gate e up juntas (`QR_S6_GU2`) não muda nada: é a conta por warp do IQ4_XS, não a latência de carga. Com o que falta
(janelas do HC ~0,9 ms e colunas/GDN/atenção ~0,7 ms em T=1, retratos do estado GDN) a estimativa é T=2 ≈ 7,6–8,2
ms. Com o rascunho de 1,4 ms e 1,59–1,83 tokens por passo (F6), o passo custa 4,6–5,3 ms por token no piso e
~4,9–6,0 ms na estimativa, contra 5,07 do King Engine puro: ganha no máximo ~3% em texto fácil e perde em
prosa difícil. O King Engine puro (194 t/s) já supera o graph+MTP n=1 (138–163 t/s) nos três prompts do F6. Só volta com
um jeito de não pagar 8T experts (p. ex. experts comuns entre os tokens do lote, que são poucos).
**Fase 0 do `docs/mtp-plan.md` (branch `ke-mtp0`, 2026-12-06): para.** Com a união real dos top-8 de tokens
consecutivos (média 12,34 em T=2, 15,98 em T=3), as fatias de 32 dims balanceadas e o down no lugar, o piso da
verificação ficou em **T=2 = 6,51 ms e T=3 = 7,62 ms** (medianas), contra 4,91 ms de T=1 na mesma sessão. O portão era
continuar se ≤ 6,0 ms e parar se > 6,4 ms. O MoE responde por +0,88 dos +1,30 ms; o down de 32 dims lê o dobro dos
bytes. Otimizado, o piso fica em ~6,1–6,25 ms; com o resto da verificação, o n=1 dá ~1,03–1,15× na média.
Detalhes em `docs/mtp-plan.md` §7, "Fase 0: resultado".
**Fase 0b do `docs/mtp-plan.md` (branch `ke-mtp0b`, 2026-12-06): para.**
- **Desenho.** As linhas densas foram para tensor core (IMMA `m16n8k32`, coluna 0 bit a bit por trecho) e o MoE para
  jobs (expert da união, 64 dims) com o down Q4_K em IMMA.
- **Medido (medianas, curto):** V(1) = 4,88, V(2) = 7,75, **V(3) = 8,48**, V(4) = 9,08, **V(6) = 10,47** ms. O portão
  era continuar com V(3) ≤ 6,2 e V(6) ≤ 7,6, e parar com V(3) > 6,8.
- **Onde está o custo.** As linhas densas escalam bem (v/z/gate +16 % com 3 colunas). Os experts pagam tudo:
  gate/up + down + E6 sobem ×3,4 em T=3, para uma união 1,98× maior, porque os jobs viram degraus de ⌈8U/64⌉ por SM.
  Mesmo um MoE limitado só pela banda da união daria V(3) ≈ 6,3–6,6.
- **Speedup projetado.** Prosa fica em 0,90–1,13×. Código T=6 daria 1,3–1,7×, mas só com a aceitação de 3,57 tokens
  por passo do DFlash2, que o King não tem.
- **Coluna 0.** Igual ao T=1 até 1 ulp; o desvio vem da contração em FMA nas contas escalares e cresce no greedy.
Detalhes em `docs/mtp-plan.md` §7, "Fase 0b: resultado".
**King Engine como padrão (branch `ke-cleanup`, 2026-12-06):** `king` e `king-server` decodificam pelo King Engine com x
int8 nas linhas (`QR_S6_X8R=0` desliga) sem variável nenhuma; `QR_MK=0` volta ao graph, que também é escolhido sozinho
numa GPU com menos de 65 SMs (o lançamento cooperativo precisa de um bloco por SM; ver o parágrafo do `nsm` abaixo). O King Engine não tem limite de
contexto próprio além do KV; quem para em `attn::MAX_CELLS` (24.576) é o graph. `--mtp`, `--mtp-acc` e `--vtest` rodavam
sobre o graph (removidos em 2026-12-06, ver F6).
**Número de SMs em tempo de execução (branch `ke-nsm`, 2026-12-06):** `Cfg.nsm` = SMs do dispositivo (atributo 16),
grade = `nsm` blocos; `QR_S6_NSM=n` força menos. Constantes de compilação são só máximos e o que o modelo fixa: **64
donos** (`NWK`: resíduo 2048 = 64 × 32, 16 cabeças q/k da GDN × 4, 2 cabeças kv × 32 SMs de flash-decoding, 8 experts
× 8 SMs, indexer 640 = 64 × 10) e **até 16 SMs com o shared expert** (`NSH`: 512 dims = 16 blocos Q8_0 de 32). Regra:
os `nsm − 64` restantes são auxiliares; o bloco b do shared expert vai para o aux `b % min(16, nsm − 64)`, e router (257
linhas F32) e cabeça (62.080 tiles) se dividem por todos os `nsm`. Por que não mudar os donos: a fatia de cada dono é
o que mantém o intermediário no SM (dono da linha = consumidor da coluna), e ela vem das dimensões do modelo, não da
placa; mais donos pedem fatias menores (128 donos = 16 por SM), outro desenho. Mínimo **65** (`NSM_MIN`): um aux e o
prefetch do router (`ceil(257/nsm)` linhas de 8 KiB) cabendo em `HCD`. Co-residência conferida pelos atributos do
dispositivo (lançamento cooperativo, threads, registradores e shared por SM, opt-in e reservada); abaixo do mínimo
ou sem co-residência, uma linha no stderr e o graph. Saída idêntica para qualquer `nsm` (uma `red` por (bloco, linha)
em ponto fixo): greedy 64 tokens e ids de 200 tokens após prompt de 7.852 (flash-decoding + QSA) iguais em 65/67/71/76/82,
PPL token a token ctx 4096 **2,3502** em main, 82, 65, 71 e 76. Mediana bench 300 ctx 4096 (µs): 82 → **4898** (main 5050, alternados), 80
4954, 76 4949, 71 4982, 67 5649, 65 7849 (graph 6431); com prompt de 8k: 82 **6226–6279** (main 6426), 76 5848, 71 5717, 65 8443: em
contexto longo menos aux sai mais rápido (−8% em 71), a investigar (barreiras do `s6_run_long` com mais blocos?). O
shared expert vira caminho crítico quando cada aux leva muitos blocos: 3 por aux (71 SMs) custa ~30 µs, 6 (67)
~700 µs, 16 (65) ~2,9 ms; em 65 o King Engine perde para o
graph, mas nenhuma placa de consumo tem 65–66 SMs. O split-K do MMQ usa os SMs do dispositivo (pp4096 3907 contra
3910 t/s). Na 5090 (170 SMs) sobram 106 aux que só aceleram router e cabeça; a medida lá é que decide se vale o
segundo nível de donos.
S4 no modelo real (2026-12-05, `QR_MK=1`, opt-in): correto (PPL 5,3359), mas **7,04 ms contra 6,55 do
graph** na mesma sessão; 54% do token é sincronia e cola. **Removido em 2026-12-06** (`s4.rs`, `s4.cu`; `QR_MK=1` avisa
e roda o King Engine). Detalhes em `docs/banda-possibilidades.md` §9–11.
Rodada 4 (`mk4.cu`, 403 níveis, uma barreira de grade por nível, bytes de cada nível divididos
igualmente entre os 82×16 warps): **só o streaming com barreiras já leva 5,2–5,9 ms** (portão 4,0),
parada antes do cômputo. Custo exposto por dependência medido ≈ 3,7 µs (barreira ≈ 0,9 µs; o resto é
o atraso do SM mais lento e o custo fixo por nível); lookahead em registradores e prefetch L2 não
ajudam. Sem barreira de grade o mesmo streaming dá 83%. Conclusão (com revisão independente e
literatura: megakernels publicados ficam em 62–86%): 95% por passo não é alcançável em batch 1
com ~400 dependências; o teto realista é ~75–85%.

**F5 — Contexto e prefill.** KV q4_0 + chaves do indexer, top-k 2048 do indexer, prefill com
tensor cores em chunks (o TDR do Windows mata kernel > 2 s), cache de prompt.
*Portão:* recall a 96k; prefill ≥ llama.cpp (~3.900 t/s pp512).
*KV q4_0 com rotação de Hadamard (branch `ke-kvq4`, 2026-12-05, opt-in `--kv q4_0` / `QR_KV=q4_0`; f16 segue padrão):*
bloco q4_0 do ggml em regiões separadas (nibbles | escalas, `kvq4.cuh`), q e K rodados por H 256 depois do RoPE, V por
H 64 (um bloco por SM no King Engine), saída desfeita antes do gate; `QR_KV_ROT=0` desliga a rotação. Graph (decode e
`_t`) e King Engine (curto e longo) quantizam na escrita e dequantizam no SM que lê; MTP il=40 no mesmo tipo.
`attn::MAX_CELLS` 12288 → 24576 (smem dinâmica opt-in, teto de 99 KiB do sm_86). f16 com SASS idêntico ao main.
PPL novel (q4 / sem rotação contra f16, mesmo caminho): King Engine ctx 1024 5,3540 / 5,3679 contra 5,3456 (+0,16% /
+0,42%); ctx 4096 4,2086 / 4,2008 contra 4,1840 (+0,59% / +0,40%); graph ctx 1024 5,3828 / 5,3662 contra 5,3253
(+1,08% / +0,77%). Top-1 em 8192 posições contra o f16 do King Engine: 7659 (rotação) / 7636 (sem). Células do il 39
contra o golden: cos 0,997 com rotação, 0,989 sem. MTP: greedy especulativo == normal nos 3 prompts com q4_0.
Velocidade King Engine X8R, mesma sessão, mínimo q4/f16 (µs): ctx 1024 4958/4950, 4k 5564/5465, 8k 5797/5712, 16k
6210/6139, 32k 7077/6966 (+1–2% acima de 2k; as medianas oscilam ±10% entre execuções iguais). Contexto máximo com ≥1,5
GiB livres no nvidia-smi (desktop ~1 GiB): King Engine f16 63.488, q4_0 ~216k (225.280 deixa 1490 MiB); graph+MTP
f16 58.368, q4_0 ~208k pela VRAM, mas o graph para em 24.576 células (MAX_CELLS).
*Indexer QSA no King Engine (branch `ke-qsa`, 2026-12-05, padrão ligado acima de 2048; `QR_QSA=0` volta à densa):* top-512
pools de 4 + cauda, chave pooled f16 (k_raw em anel de 4), q/score/radix select redundantes por SM dentro do attn_gqa;
abaixo de 2048 s6_run/s6_run_q4 com SASS idêntico ao main e top-1 idêntico à densa. Graph e MTP seguem densos. PPL novel
QSA / densa / llama-perplexity: f16 ctx 8192 4,9807 / 5,0253 / 4,9310 (+1,01% / +1,91%); q4_0 8192 4,9805 / 5,0197 /
4,9295 (+1,03% / +1,83%); f16 4096 4,4683 / 4,4585 / 4,4034; q4_0 4096 4,4695 / 4,4658 / 4,4139 (portão de 0,5% não
atingido: o resíduo é deriva de ativação do King, pois a fórmula reproduz os scores do llama a 1,2e-6 e o top_k 512/512
com q/chaves do golden; com as do King no il 39, cos 0,9996 e 501/512). Top-1 QSA contra a densa acima de 2048: 93–95%.
Velocidade X8R f16, mínimo densa/QSA (µs): pos<300 4903/4987 (+1,7%, os 2 kernels de escrita), 4k 5599/5704, 16k
6446/5944 (−8%), 32k 7377/6064 (−18%); q4_0 32k 7439/6035. Custo de VRAM: 640 B/token + pesos; f16 63.488 cai de 1636
para 1501 MiB livres, q4_0 225.280 de 1591 para 1437, então os tetos caem um pouco (guardar pooled em q4_0 recupera).

*Prefill em lote (branch `ke-prefill`, 2026-12-06, padrão em `--prompt` e `--ppl`; `QR_PREFILL=0` volta ao token a token):*
chunks de T = 128 tokens pelas 40 camadas: GEMV denso de 8 colunas, experts agrupados por expert (grupos de 4, `group4`),
`gdn_decode_t`, atenção causal `pf_attn` (8 cabeças q por tile de K/V, f16/q4_0) e indexer QSA de T posições com a mesma
conta do s6.cu; densa até MAX_CELLS sem QSA usa o kernel do decode. Graph (`QR_MK=0`): bit a bit igual ao token a token
(logits, h, estados GDN, greedy, PPL ctx 4096 2,3853 / 2,3853 q4_0). King Engine (`QR_MK=2`, QSA): top-1 igual a 1k/3k/8k
nos dois KV, cos logits 0,991–0,999 (f16) / 0,954–0,998 (q4_0), greedy 64/64 a 1k e diverge cedo a 3k/8k; PPL prefill /
token a token ctx 4096 2,3492 / 2,3703 (q4_0, −0,89%) e 2,3637 / 2,3590 (f16, +0,20%), ctx 8192 3,3031 / 3,2982
(+0,15%) e 3,2889 / 3,2863 (+0,08%); o piso entre dois kernels densos de decode (graph × S6) é 0,32% — portão de ±0,1% só
no graph. Velocidade King Engine f16 (llama-bench `-lm none` na mesma sessão): pp512 382 t/s (3950), pp4096 366 (3916),
32k 311 antes do agrupamento; ~10× abaixo do llama.cpp: hc (norm/down/up) 35%, densos 30%, experts 16%, shared 8% (os
GEMV ainda são por coluna, sem tensor cores). Recall a 95.951 tokens (q4_0, QR_MK=2): prefill 301 s (318 t/s), resposta
"St. Petersburg ... reception hosted by Anna Pávlovna Schérer" — correta. Workspace 58,9 MiB por chamada (liberado no fim).

*MMQ no prefill (branch `ke-mmq`, 2026-12-06):* o MMQ do llama.cpp (mma int8 Turing/Ampere, MIT, `kernels/mmq.cu`) com os
loaders lendo o layout repacked do decode (sem segunda cópia dos pesos), split-K nos densos com poucos tiles; densos, HC
(hc_down, hc_up com a permutação desfeita na escrita), shared e experts (grupos de 16 pares por expert, sem sync com o
host) em MMQ; roteador F32 num GEMM f32 64x64; T = 512. King Engine q4_0/f16, mesma sessão que o llama-bench `-lm none`:
pp512 **2133 t/s** (llama 3881), pp4096 1826 (3971), pp32k 1669 (3093 ± 417): ~5,6x o prefill anterior e 46-55% do llama.
Perfil a 4096: atenção 22%, GDN 21%, experts 20%, hc 12%, PLE 9%, densos 7%, roteador 3%. Graph f16 pfcheck: top-1 igual a
1k/3k/8k, cos 0,9945 / 0,9995 / 0,967 (greedy 16/16, 16/16, 3/16). PPL prefill / token a token: graph q4_0 4096 2,3614 /
2,3853 (−1,0%); King Engine q4_0 4096 2,3323 / 2,3703 (−1,6%), 8192 3,2907 / 3,2982 (−0,23%); f16 4096 2,3604 / 2,3590
(+0,06%), 8192 3,2775 / 3,2863 (−0,27%) — a ativação em int8 (como no llama.cpp) tira o prefill do bit a bit; dois pontos
q4_0/4096 fora da faixa de 0,5%, ambos para baixo. Recall 95.951 tokens: 103 s (930 t/s, antes 301 s), resposta correta (St.
Petersburg, soirée de Anna Pávlovna Schérer). Decode intocado (mediana ctx 4096 5,32 ms contra 5,29 do main na mesma sessão).
Workspace 203 MiB a T = 512 (por chamada, liberado).

*Prefill em chunks (branch `ke-pf`, 2026-12-08, [`docs/prefill-chunks.md`](docs/prefill-chunks.md)):* GDN em chunks de 64
(WY/UT em `mma` f16 com partição alto + baixo onde importa, portado do QEngine), `hc_pre` fundido no MMQ do `hc_up`, `xn`
quantizado no `post_norm` para o `hc_down`, bloco de até 2048 colunas (automático no `king-server` se sobram 1,5 GiB).
A/B intercalado, t/s, `140d075` → bloco 1024 → bloco 2048: 512 3352 → 3653 → 3643; 4096 3803 → 4358 → **4658**; 16k
3606 → 4099 → **4452**; 32k 3466 → 3929 → **4193**; sessão 16k + 8k 3374 → 3830 → **4124**.
PPL warpeace ctx 4096, 24 chunks (49128 tokens): `140d075` 5,1150; GDN em chunks 5,1142; bloco 2048 5,1086; tudo ligado 5,1142 (bloco 1024) / 5,1168 (2048). Piso de caos: só trocar a ordem da soma do roteador dá
5,1057 com o mesmo afastamento por token (mean|ΔNLL| 0,25, top-1 88 %). HC fundido e `xn` quantizado bit a bit.
Perfil depois (`QR_PF_PROF`, 4k, T 1024): experts 26 %, HC 26 %, densos 15 %,
atenção 11 %, GDN 9 % (antes 18 %), roteador 4 %. Golden 906/1000, igual ao `140d075` (o golden e so decode). Falta ~2x para os ~10k do QEngine.

**F6 — MTP e servidor.** Cabeça `blk.40` com verificação de 2–3 tokens no mesmo passo (pesos densos
lidos uma vez); endpoint OpenAI `/v1/chat/completions` com streaming, depois `/v1/messages`.
Só aqui avaliar requantizar a parte densa (2,0 GiB em Q5/Q6/Q8): cada GiB a menos é +40% de teto,
mas exige PPL/KLD contra o original.
*Portão:* > 400 t/s com MTP em prosa.
*F6a/F6b medido (2026-12-05, greedy, 320 tokens, 3 prompts, saida identica ao greedy normal token a token):* aceitacao do MTP
por profundidade 59-83% / 36-64%; tokens por passo 1,59-1,83 (n=1) e 1,85-2,37 (n=2). A primeira versao da verificacao
custava 10,7-13,5 ms em T=2 porque cada operacao por token era lancada T vezes (hc_norm, hc_split, hc_pre, moe_route, dot,
moe_out, hc_post_norm, GDN, atencao, snapshots, embed, PLE): o gargalo era o numero de nos do grafo e o comprimento da
cadeia, nao os bytes dos experts. Agora cada operacao e um unico lancamento sobre as T colunas (gridDim.y, ou laco interno
nas recorrencias GDN/PLE com snapshot por posicao), aritmetica por coluna identica. Verificacao (ms): T=1 6,6; T=2 8,9;
T=3 11,9; T=4 14,4 (decode normal 7,0). T=2/T=1 = 1,35x (meta 1,2x nao atingida). nsys em T=2: ~877 nos, soma dos kernels
8,6 ms; os kernels densos ficam so ~13% mais lentos com 2 colunas, mas os de expert custam mais (iq4_xs gate-up 31,8 us
contra 21,1 us; q4_k down 14,7 contra 11,7 us; ~+1,5 ms por verificacao, pois 16 matrizes de expert distintas sao lidas),
fora ~0,7 ms de host e 1,5 ms por passo de rascunho MTP.
Resultado (t/s, prosa dura/media/facil; greedy normal 133,7/121,4/102,6 nesta rodada, 147 limpo na facil): n=1
138,3/139,6/162,5 (1,03x/1,15x/1,58x); n=2 110,1/117,4/140,6 (0,82x/0,97x/1,37x). n=1 e o otimo; ganho real 1,0-1,15x
em prosa dificil e ~1,1-1,5x em texto facil. O portao de 400 t/s e inalcancavel por esse caminho (teto realista ~1,5x do
greedy, ~220 t/s); so voltaria com o megakernel ou experts compartilhados entre os tokens do lote.
**Codigo do MTP removido em 2026-12-06** (`forward/fast/mtp.rs`, `spec.rs`, os modos `--mtp`, `--mtp-acc` e `--vtest`,
a copia do `h_nextn` e os retratos de estado do GDN/PLE no lote); as medidas acima ficam como historico. O loader le o
GGUF com o `blk.40` normalmente e o King nunca o sobe para a VRAM.
*Servidor medido (2026-12-06, `king-server`, ctx 4096, King Engine):* temp 0 identico ao `king --prompt` (200 tokens);
passo mediano 5,03 ms contra 5,62 do `king --bench` no mesmo prompt e sessao; sampling no host +0,2 ms/token; cache de
prompt 2433 tokens (2413 do cache) em 51 ms contra 1319 ms frio, saida igual.

## Como medir sempre igual

- `qwen-runner bench`: N tokens greedy, imprime t/s, bytes/token da agenda e **% de 884 GB/s**.
- nsys só para diagnóstico; o número do portão é o tempo de parede do host.
- Mesmos prompts do `E:\DEV\turboquant\bench-ab.py` para comparar com o llama-server.

## Fora do escopo

Outros modelos, outras GPUs, batch > 1, multi-GPU, CPU offload, visão/áudio, Linux.
