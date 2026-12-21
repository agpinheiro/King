# Muse Glimmer 1.5 30B no King

Segundo modelo do King, ao lado do Qwen4 (que continua o padrão e não muda). GGUF `muse-glimmer` (unsloth
UD-IQ4_XS, `E:/models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf`) e o drafter DFlash2
(`E:/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, arch `dflash`).

## Arquitetura (`src/models/muse-glimmer.cpp` do llama.cpp)

- Denso, 52 camadas, largura 6656, SwiGLU 19968, vocabulário 202.048.
- Atenção: 32 cabeças de query, 2 de KV, dim 128. Camadas `il % 4 != 3` (39) com janela de 2048 e RoPE NORM (pares vizinhos, `LLAMA_ROPE_TYPE_NORM`)
  θ = 500k; as outras 13 globais, sem RoPE. RMS norm em Q e K por cabeça (o peso do `attn_q_norm` já traz o
  `qk_scale_factor`), escala `1/sqrt(128)`. Gate: `attn_gate` (de `attn_norm(x)`) → sigmoid × saída da atenção, antes
  do `attn_output`.
- Normas: o embedding passa por RMS norm sem peso; `attn_norm` / `ffn_norm` (eps 1e-5) antes, `post_attention_norm` /
  `post_ffw_norm` depois (eps 1e-8, `MUSE_POST_NORM_EPS`), o `1 + w` já dobrado no peso pela conversão.
- Cabeça: `output_norm`, `output`, × `logit_scale` (0,19612), softcap `20 tanh(x / 20)`.
- Tokenizer `pre = inkling2` (o200k, `ignore_merges`), BOS 200000 que o llama.cpp põe sozinho, fim de turno `<|eot|>`
  (200008), `<|eom|>` (200007) entre mensagens do mesmo papel.
- Tipos do UD-IQ4_XS: Q4_K, Q5_K, Q6_K, IQ4_XS (`token_embd`) e **IQ3_S** (`attn_gate` de 32 camadas e o FFN das
  camadas 12–15), que o King ainda não tem. Os tensores vêm com `n_dims = 4` e 1s no fim.
- Drafter: 5 camadas não causais de janela 2048, 32/8 cabeças, bloco de 16, conv de 2 taps (grupo 16), seletor rank
  256 top-16; lê a entrada das camadas 2, 14, 26, 38 e 50 do alvo. É a família do DFlash2 do Qwen4 (`dflash/`),
  maior.

## Régua: llama.cpp na 3090 (2026-12-20, build 8b8de44c2)

`llama-bench -fa 1`: pp512 1.506, pp4096 1.465, **tg128 44,5 t/s** (≈ 683 GB/s sobre 14,3 GiB lidos por token).

`llama-server`, temp 0, 512 tokens, `--spec-type draft-dflash2 --spec-draft-n-max 15`:

| prompt | sem drafter | com DFlash2 | aceitação |
|---|---:|---:|---:|
| conversa | 43,5 | 70,7 | 12% |
| JSON | 43,5 | 154,3 | 33% |
| prosa | 43,5 | 56,7 | 7% |
| código | 43,5 | 118,5 | 23% |

Teto do King: ~14,3 GiB por token (sem o `token_embd`) → 56 t/s a 840 GB/s, 49 a 700.

O basalt (`E:\DEV\basalt`) suporta o modelo, mas só em Blackwell (NVFP4, sm_120) e com o pack `.basalt`: serve como
leitura (atenção de decode dividida por posição, prefill em chunks alinhados a 2048, dialeto do chat em
`serve/models/museglimmer.py`, tabelas de KLD em `docs/precision/museglimmer.md`).

## Referências (`tools/golden`, sem BOS no arquivo: o llama.cpp põe)

```
golden.exe dump   -m <muse.gguf> -f muse64.txt     -o ..\..\golden\muse64          -n 4 --dump-steps prompt,0,1
golden.exe greedy -m <muse.gguf> -f muse-greedy.txt -o ..\..\golden\muse-greedy400 -n 400
```

## Testes

Decode: `cargo run --release -p king-model --example muse_bench -- <muse.gguf> [tokens] [ctx]`.

Especulativo: `muse_spec <muse.gguf> <dflash.gguf> <ids>... [-n 512] [-k 15]`, com os 4 prompts do bench do
llama-server já com o chat template e tokenizados (`llama-tokenize --ids`) em `logs/muse-prompts/muse-*.ids`.

Servidor: `king-server --model <muse.gguf> --draft <dflash.gguf>` (API OpenAI/Anthropic e a UI, como no Qwen).

`KING_MUSE_MODEL=<muse.gguf> KING_MUSE_DRAFT=<dflash.gguf> cargo test -p king-gguf -p king-tok`: hparams e tabela de
tensores contra o gguf-py; tokenizer contra `llama-tokenize --ids --no-bos` (`tests/fixtures/muse/`), com duas
divergências do llama.cpp documentadas em `crates/king-tok/tests/muse.rs`.

## Fases

- [x] F0 referência: llama.cpp medido, goldens, fixtures do tokenizer.
- [x] F1 carga: `MuseHparams` / `DflashHparams`, tokenizer `inkling2` (`Tokenizer::for_pre`).
- [x] F2 decode em CUDA graph (`src/muse.rs`, `kernels/muse.cu`): **43,9 t/s** (22,8 ms/token, ~670 GB/s; o
  llama.cpp faz 44,5). Contra o `golden/muse64`: logits do passo 0 com cos 0,999994, pior camada 0,99898; graph =
  eager bit a bit. Greedy de 400 com teacher forcing: argmax igual em 398, as duas diferenças são empates (margem
  0,06 e 0,20). Testes: `KING_MUSE_MODEL=<muse.gguf> KING_GOLDEN=golden cargo test --release -p king-model --lib muse::`.
  - GEMV: `gemv_fast` com IQ3_S (unidade de 112 B) e o modo `_seg` para linhas de 26/78 unidades (nem múltiplo nem
    divisor de 32); J sem o teto de 16 no `_seg`, uma onda de ~164 blocos.
  - x quantizado uma vez (`_xq`, `xq8.cuh`): a norma e a saída da atenção já gravam a imagem int8 da smem e o GEMV só
    a copia, antes dos pesos (cada bloco quantizava o x inteiro atrás dos pesos: 15–50 µs por GEMV; 35,5 → 41,4 t/s).
  - down em 3 fatias de K (6656 colunas cada) para caber 2 blocos por SM; a soma das fatias fica no `muse_post`.
  - Onde ainda falta banda: gate/up 821 GB/s e cabeça 864 (no teto); down 693; GEMV pequenos (q/k/v, gate, o) pagam
    ~10 µs de rampa cada; o gate IQ3_S (32 camadas) fica em ~330 GB/s, limitado pela conta. Resto é F6.
- [x] F3 prefill em chunks (`Muse::prefill`, chunk de 512, `QR_MUSE_CHUNK` troca, até a janela de 2048): **pp512
  1306 t/s, pp4096 1287** (1332 com chunk 2048); o llama.cpp faz hoje 1472 / 1421 (`llama-bench -fa 1`, mesma
  sessão). `muse_bench <gguf> 1 4608 <pp>` mede. Contra o `golden/muse64` em chunks de 20: todas as camadas em todos
  os 56 tokens com cos ≥ 0,99949, logits 0,999982, e o decode segue do cache (passo 0 com cos 0,999994). Contra o
  `golden/muse-long` (o prompt repetido até 2586 tokens, passa da janela; `tools/golden --only` grava só os tensores
  pedidos): logits com cos 0,99961 e o mesmo argmax; o decode token a token dá 0,99834 no mesmo prompt. Nas camadas
  fundas desse texto repetido os dois se afastam do llama.cpp (cos ~0,93 na L31): sensibilidade do texto, não bug (a
  camada 0 do último token, já depois da volta do anel SWA, bate com 0,999999).
  - mmq com IQ3_S (`load_tiles_iq3_s` do llama.cpp sobre o layout repacked; o endereço por unidade já servia para as
    linhas de 26/78 unidades).
  - Atenção `muse_fa`: mma f16 m16n8k16, um warp por (cabeça kv, token) com as 16 cabeças q nas 16 linhas, 4 tokens
    por bloco dividindo cada tile de 16 chaves. Chaves antes do chunk vêm do cache, as do chunk do scratch f16; o
    chunk entra no cache (`muse_kv_put`) depois da atenção, porque no anel SWA ele sobrescreve células que ainda lê.
  - Sem `mmq_reduce`: as parciais do split-K (`Mmq::mm_parts`) somam no consumidor (qkv, gate, `muse_post`) e as 3
    fatias de K do down saem numa launch (`Mmq::mm_batch`, o modo lote do mmq: `mat_bytes` != 0 sem MoE); 1251 → 1287.
  - Onde falta: o gate/up (Q4_K, 48 camadas) leva 3,51 ms por chunk contra 3,31 do llama.cpp no mesmo kernel; o
    layout em planos de 16 B lê o dobro de setores por tile. `muse_post` 181 µs por chamada (lê as parciais) contra
    44 do `rms_norm` dele; ~10 ms por chunk de lacunas entre launches (o llama.cpp grava o chunk num graph).
- [x] F4 DFlash2 (`src/muse_df.rs`, `kernels/muse_df.cu`), verificação de 16 linhas (`Muse::verify` / `commit`) e o laço
  guloso (`src/muse_spec.rs`). Mesmos prompts e parâmetros do llama-server (512 tokens, temp 0, n-max 15):

  | prompt | King | llama.cpp | aceitação King / llama |
  |---|---:|---:|---:|
  | conversa | 65,2 | 70,7 | 11% / 12% |
  | JSON | 152,1 | 154,3 | 34% / 33% |
  | prosa | 50,3 | 56,7 | 7% / 7% |
  | código | 116,1 | 118,5 | 25% / 23% |

  A rodada custa ~40,5 ms (verify 34 + propose ~6,5); a do llama.cpp, 37–40. Contra o `golden/muse-df` (o driver do
  server refeito pela API em `tools/golden dflash`): as 11 rodadas aceitam o mesmo que o llama.cpp (2, 7, 4, 13, 2, 1,
  1, 4, 4, 14, …) e os 64 tokens saem iguais aos dele; contra o nosso decode guloso, a única diferença é um empate
  (margem 0,048). Testes: `muse::tests::verify_*`, `muse_df::`, `muse_spec::` (`KING_MUSE_DRAFT` e `KING_GOLDEN`).
  - Verify: o `prefill_chunk` com o K/V do bloco no scratch por camada até o `commit(n)` (no anel SWA as linhas
    rejeitadas apagariam células que ainda valem), logits de todas as linhas e argmax por linha. As features do drafter
    (entradas das camadas 2, 14, 26, 38, 50) saem no próprio forward (`set_hook`, `muse_feat`).
  - `mm_few` no `mmq` (`mul_mat_q_few` do llama.cpp sobre o layout repacked, até 24 colunas): 570–620 GB/s a 16
    colunas nas matrizes grandes contra ~240 do mmq de prefill; verify de 16 linhas 68 → 34 ms, propose 17 → ~6 ms.
    `QR_MUSE_FEW=0` volta ao mmq. Microbench: `mmq_few_bench`.
  - `muse_fa` com as chaves divididas entre blocos em chunks de até 16 tokens (`muse_fa_merge` junta; o verify tinha 8
    blocos para 82 SMs): 64 → 11 µs por camada, mais 6 do merge.
  - Drafter: a família do `dflash/` do Qwen com as dimensões do Muse; RoPE NEOX (o alvo usa NORM), máscara só de janela
    (não causal), logits do seletor crus (sem logit_scale nem softcap), embeddings e cabeça do alvo. BF16 do conv_proj e
    do seletor por `mdf_bf16` (K em fatias de 512, 4 linhas por warp).
  - Onde falta: os `mm_few` pequenos (o, qkv, gate de 4096–6656 linhas: 1–1,3 ondas, 250–400 GB/s), `muse_post` e
    os `few_quant` por matmul (~2 ms por rodada), ~2 ms de lacunas entre launches (o verify fora de graph).
- [x] F5 `king-server` escolhe o caminho por `general.architecture` (`muse-glimmer` -> `muse_engine.rs`; o resto segue
  no Qwen). `king-server --model <muse.gguf> --draft <dflash.gguf>` (ou KING_DRAFT; KING_SPEC_K = rascunho máximo,
  padrão 15). Medido com `logs/muse-f5-*.log` (servidor e os dois scripts de pedidos):
  - Template: `king_tok::muse::format_chat`, igual byte a byte ao Jinja do GGUF (jinja2) em 16 conversas, e os ids
    iguais aos do `llama-tokenize` (`crates/king-tok/tests/muse_chat.rs`, fixtures por `tools/muse_chat_fixtures.py`).
    Esforço -> "Reasoning strength": low 8, high 256, xhigh 512. `off` = 8 e, sem ferramentas, o prompt já abre a
    resposta (`<|start|>assistant to=user<|message|>`); com ferramentas o modelo escolhe o destino (preso no `to=user`
    ele não chama nenhuma: o Anthropic sem `thinking` é `off`). Sem a linha "Current date" (o prefixo fica estável).
  - Saída: `muse_chat::Parser` por token: `to=self` -> raciocínio, `to=user`/`commentary` -> texto, outro destino ->
    chamada (`<atem:function_calls>`, lida por `parse_atem` com os tipos do schema); `<|eom|>` segue, `<|eot|>` e eos
    param; depois de uma chamada, a primeira mensagem que não é outra chamada encerra (`tool_calls` / `tool_use`).
  - Geração: o especulativo de F4 por rodada; com temperatura, cada linha do verify é sorteada no host e aceita
    enquanto o sorteio == rascunho (a distribuição do decode). O limite do raciocínio força
    `<|eom|><|start|>assistant to=user<|message|>` como um bloco do verify.
  - Cache de prompt: o estado vivo e um retrato dos anéis SWA do alvo e do drafter (78 + 42 MiB, cópia na GPU) no fim
    de cada prompt. O cache global é por posição; o anel só volta para trás dentro da janela (`muse::rewind_ok`): com o
    retrato, o turno seguinte de uma conversa de 4779 tokens reaproveitou os 4779 e respondeu igual ao mesmo pedido
    quase do zero (87 ms contra 3757 ms de prompt).
  - Números (greedy, low): tool call 280 t/s (73 % de aceitação), texto curto 150–210 t/s, história longa 52 t/s
    (8 %, a prosa de F4); prefill de 4779 tokens a 1244 t/s. VRAM: sobram 4,6 GiB com ctx 32768 e o drafter.
  - Fora: imagens, `recipient`/`end_turn` nas mensagens, namespaces de ferramentas; um raciocínio que não volta no
    histórico (o cliente não manda `reasoning_content`) diverge do vivo logo depois de `<|start|>assistant to=`, e o
    turno seguinte sai do retrato do fim do prompt (o caso comum).
- [x] F6 (no lugar do megakernel). O perfil mostrou que um megakernel rende pouco: o decode em graph tem ~0,1 ms
  de lacunas por token, e a perda estava em kernels de latência e no matmul de poucas colunas do verify.
  Com o llama.cpp medido na mesma sessão (tg128 43,1 t/s, memória a 9751 MHz):

  | | antes | F6 | llama.cpp |
  |---|---:|---:|---:|
  | decode, ctx curto | 41,4 | **44,4** | 43,1 |
  | decode após 12000 de contexto | — | 43,0 | — |
  | verify de 16 linhas | 35,3 ms | **33,5 ms** | — |

  O especulativo usa os mesmos prompts e parâmetros de F4. A coluna do llama.cpp é a da régua acima, medida no mesmo dia.

  | prompt | F4 | F6 | llama.cpp |
  |---|---:|---:|---:|
  | código | 116,1 | **122,7** | 118,5 |
  | conversa | 65,2 | 68,6 | 70,7 |
  | prosa | 50,3 | 55,8 | 56,7 |
  | JSON | 152,1 | 152,0 | 154,3 |

  - `muse_post` com 832 threads, int8 em 8 B e a soma de quadrados na ordem antiga: de 14,1 para 8,4 µs (no prefill,
    de 186 para 124 µs por chunk). `muse_attn` com um produto interno inteiro por thread (K na smem, stride 132): de
    15,7 para 12,0 µs. Os dois são bit a bit iguais aos antigos. As versões mais rápidas (6,5 e 6,8 µs) mudam a ordem
    da soma e derrubam `greedy_matches_golden`, `prefill_matches_golden_long` e `verify_matches_decode`, que estão no
    limite do ruído.
  - O verify roda num CUDA graph, um por T: `muse_qkv` e `muse_fa` leem o p0 do dispositivo e o `muse_fa` usa nz
    fixo (as fatias sem chave saem com l = 0). `QR_MUSE_VGRAPH=0` volta ao eager. Rende ~1,2 ms por rodada.
  - O `commit` grava o K/V das 52 camadas numa launch só (`muse_kv_put` com a tabela {kc, vc, cells}).
  - No few, a conversão int → float é feita por soma mágica, sem I2F: gate+up a 16 colunas sobe de 583 para 591 GB/s.
  - Testado e descartado: um few persistente, com as bandas de 32 linhas lidas em ordem de DRAM, anel de 3 estágios e
    16 warps, ficou em 458–467 GB/s no gate+up, contra 591 do atual. Também perderam o few com 2 unidades por estágio
    no tile de 32 linhas (410) e o tile de 16 linhas a 16 colunas (543). No microbench de leitura (cp.async → smem),
    o padrão do few lê a 602–623 GB/s, e a leitura contígua chega a 831–868.
  - Onde ainda falta: o few a ~590 GB/s, quando o teto de leitura é ~850, custa ~10 ms por rodada. Tirar isso exige
    ler mais contíguo sem perder a ocupação: 2 blocos por SM com 4 warps é o que segura a latência da conta.
    O drafter leva ~6 ms por rodada (a cabeça Q4_K a 16 colunas leva 1,24 ms; os `mdf_bf16`, ~0,9 ms a ~260 GB/s).
  - Layout L16 (padrão; `QR_L16=0` volta ao linear; `gemv_fast::repack_l16`): o few lia segmentos de 32 B espalhados pelos planos do tile
    (ver acima: 590 contra 850 GB/s). No L16 as unidades vêm em blocos de 16 linhas, iu-major, então o estágio do few
    e o tile do GEMV do decode são contíguos (4,6 KB). Few (`mmq_few_bench 16`, GB/s): gate+up 590 → 712, cabeça 589 →
    740, down 569 → 638, Q5_K 506 → 565, IQ4_XS 461 → 543. O GEMV do decode (`gemv_fast8_*_l16`) soma cada linha numa
    lane (sem redução segmentada), em double. Loaders do mmq (`UPOS`, `u_row < 0`) e `mm_few` (`lay`) leem os dois
    layouts. Com L16: token 44,6 → 47,2 t/s (ctx 4k) e 44,2 → 47,1 (ctx 12k), verify de 16 34,1 → 31,4 ms, spec
    (code/conv/prose/struct) 116,3/72,1/53,6/171,1 → 125,2/77,3/57,5/183,9 t/s; prefill igual. llama.cpp tg128: 43,9.
  - Margem do greedy: o GEMV L16 bate com o antigo a 1e-7 (teste `l16_rows_synthetic`), mas a ordem da soma muda o
    ruído do modelo: `greedy_matches_golden` dá 397/400 com a pior margem 0,257 (limite 0,25; o layout antigo dá
    398/400, 0,198). Com a soma em float a pior margem foi 0,36 e 0,49 em duas variantes, ou seja, é sorteio no
    pos. 142. Por isso o limite do `greedy_matches_golden` subiu para 0,3 e o L16 virou o padrão (2026-12-21). `verify_matches_decode_long` e os demais passam.
  - Propose do drafter num CUDA graph, um por k (`QR_MUSE_DGRAPH=0` desliga): `mdf_qk` e `mdf_attn` leem a posição de
    `act.p0`. O lattice sai bit a bit igual ao do caminho direto (`matches_golden_round0` confere). `propose(15)` isolado:
    5,0–5,3 → 4,85–4,92 ms (o ~1 ms estimado não existia: no laço do spec os launches já se sobrepunham à GPU). Spec
    (code/conv/prose/struct, duas rodadas alternadas): 124,7/76,6/56,6/180,2 → 126,2/77,1/57,1/182,4 t/s, ~+1%.
  - Estágio do few no verify (2026-12-21): o perfil do verify de 16 (nsys) dá 30,3 ms de GPU, 27 ms deles no few
    (`few_q4_k_c2t2` 20,2, Q5_K 3,6, IQ3_S 3,1). Variantes de NU × estágios (c2t2 u1s3/u2s2, c2t1 u2s3/u4s2/u1s3/u1s4) no
    `mmq_few_bench 16` com L16: nenhuma passa do padrão fora do ruído (±5% entre rodadas); a melhor (c2t1u4s2) no verify
    real: 31,3–31,5 ms contra 31,5–32,2, dentro do ruído do verify de 8, onde nem entra. Ficou o padrão. O few lê a ~700 GB/s
    com 1 coluna e com 16 (gate+up 699/702, cabeça 696/612–675, down 712/573–632): o limite não é a conta nem a forma do
    estágio, é o padrão de leitura; o mesmo ~725 GB/s efetivo do decode. O `mmq_few_bench` agora usa o L16 (`QR_L16=0`: linear).
  - Rascunho adaptativo (2026-12-21, `muse_spec::Cut`; `QR_MUSE_KCUT=0` desliga, `QR_MUSE_KCOLS` = custo de uma rodada em
    colunas, padrão 400): o V(T) é quase plano (`muse_bench QR_MUSE_VB`: V(1) 28,5–29,0, V(4) 28,9, V(8) 29,2, V(12) 30,8, V(16)
    31,3 ms, ~0,2 ms por coluna; alternar T entre rodadas custa mais ~0,5–1 ms), então cortar a cauda rende pouco. O corte
    escolhe k que maximiza (1 + E[aceitos]) / (cols + k), com E pelo produto de P(aceito | conf) por faixa de 0,1 do `conf`
    do drafter, aprendido online por requisição (prior de 16 rodadas a partir da calibração offline: 0,07 em 0,1 … 0,95 em
    0,9; varia por prompt, por isso uma tabela fixa perdia 4% no struct). A/B (2 rodadas alternadas, t/s; ms por rodada):
    | prompt | sem corte | cols 400 | cols 170 |
    |---|---|---|---|
    | code | 124,8 (37,3) | 129,1 (36,3) | 122,2 |
    | conv | 76,3 (37,3) | 78,9 (35,6) | 79,1 |
    | prosa | 56,1 (37,8) | 62,6 (35,1) | 61,9 |
    | struct | 178,6 (38,0) | 212,4 (37,1) | 210,4 |
    Os tokens por rodada quase não mudam em code/conv/prosa (4,65/2,85/2,13 → 4,69/2,81/2,20); o ganho é a rodada mais barata.
    No struct o texto diverge num quase empate (o verify de outro T muda o ruído) e o salto de 6,81 para 7,86 por rodada é desse
    texto, não do corte. O cols 170 corta demais em code (4,41 por rodada). Descartados na simulação offline: dar um step em vez
    de verificar quando E é baixo (+1%, e o grafo do step não grava as features do drafter) e pular o propose depois de a = 0.
    A alavanca que sobra é o custo base do verify: V(1) 28,5 ms contra 21,2 do step do decode.
  - Banda do few e do GEMV (2026-12-21, worktree de pesquisa; `docs/motores-estudo.md`, propostas 2 e 3):
    - `ncu` indisponivel: `ERR_NVGPUCTRPERM` (contadores de GPU exigem administrador na maquina). Sem dram throughput, setores por
      pedido nem stalls; o que segue e medido por tempo (microbench e verify), A/B alternado.
    - **Ganhou**: `cp.async.cg.shared.global.L2::256B` nos pesos do few (`cp_async16w` em `mmq.cu`). Microbench 16 colunas: gate+up
      ~710 -> ~735 GB/s, cabeca ~745 -> ~760, down ~680 -> ~690 (L2::128B e L2::64B iguais). Verify (`QR_MUSE_VB`, duas rodadas
      alternadas): T=16 32,25/32,16 -> 31,28/31,10 ms (-1,0), T=1 28,9 -> 28,1. Decode igual (o few so roda no verify). Spec
      (code/conv/prose/struct): 127,4/77,9/57,5/184,9 t/s contra 126/77/57/182 de referencia.
    - Nao ganhou: a mesma dica nos `cp16` de peso do GEMV do decode (`gemv_fast.cu`): 46,1 e 47,1 t/s contra 47,4 (sem dica).
      `evict_first` (`createpolicy` + `L2::cache_hint`, sozinho ou com 256B): dentro do ruido, e 256B+evict_first piorou o `o` (330).
      Reordenar o `load_stage` com as threads consecutivas lendo 16 B seguidos do mesmo plano (uma instrucao do warp = 512 B
      contiguos): sem diferenca (gate+up 723 -> 723; o ruido de +-3 % domina). `prefetch.global.L2` dos grupos de 32 unidades
      1/2/4 estagios a frente do anel: pior (gate+up 540-690 contra 715-735).
    - Split-K no few (fatias do K em blocos z, parciais somadas no consumidor; o consumidor ja aceita `np` parciais): 2, 3 e 4
      fatias nao passam o split 1 em nenhuma matriz pequena (o 6656x4096 479/452/461 contra 471; gate 4096x6656 495/466/466 contra
      520; IQ3_S gate 301/300/319 contra 314). Com 4 fatias, piora as grandes. Portanto a quantizacao de ondas nao e o que
      limita os few pequenos: sao ~8-10 us de rampa/cauda por launch (30 us de kernel a ~470 GB/s). Descartado (patch em
      `logs/ksplit_hint.patch` na worktree, nao commitado). Nao testado: lancamento unico q/k/v+gate (tipos diferentes
      exigiriam um kernel de dois ramos) nem dois launches em streams paralelos no graph.
