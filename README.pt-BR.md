[English](README.md) · **Português**

<div align="center">

<img src="docs/king-engine.gif" alt="King Engine" width="498">

# King

**Decode do Qwen4-35B-A3B a ~197 tokens/s numa única RTX 3090; com decodificação especulativa, 190–255 t/s escrevendo
código e ~475 t/s editando.**
**Muse Glimmer 1.5 30B (denso): decode a 47,5 t/s e até 218 t/s com decodificação especulativa, à frente do llama.cpp na
mesma placa ([números](#números-do-muse-glimmer)).**
Runner próprio em Rust + CUDA, sem runtime C++ no meio e sem crate de binding.

</div>

O nome vem do King de *One Punch Man*: o "King Engine" é o barulho que o coração dele faz e que
todo mundo confunde com poder. Aqui o motor existe de verdade.

O King roda exatamente dois modelos: o **Qwen4-35B-A3B** (o principal; os números são dele, exceto onde o Muse Glimmer é citado) e o
**[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)** (denso, só no servidor). Não é um runner genérico de GGUF: qualquer
outra arquitetura é recusada na carga (veja [Uso](#uso)).

## Quick start

### Com o instalador (o jeito fácil)

Precisa de uma RTX 3090 (24 GB), do driver da NVIDIA 580 ou mais novo, de 32 GB de RAM e de ~33 GB de disco para os
modelos. Sem CUDA Toolkit, Rust nem compilador.

**1. Instalar.** O instalador confere o driver, baixa o último [release](https://github.com/agpinheiro/King/releases) e
confere o SHA256. Com `-Models` / `--models` ele baixa também o modelo e o drafter (33 GB; precisa do `hf`:
`pip install -U huggingface_hub`).

```powershell
# Windows (PowerShell): instala em %LOCALAPPDATA%\King, com os modelos
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1))) -Models
# em outra pasta
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1))) -Dir D:\King -Models
```

```sh
# Linux ou WSL2 (glibc 2.35+, p. ex. Ubuntu 22.04): instala em ~/king, com os modelos
curl -fsSL https://raw.githubusercontent.com/agpinheiro/King/main/install.sh | sh -s -- --models
```

**2. Subir.** `king.bat` na pasta da instalação (Windows; dá para abrir com dois cliques) ou `~/king/king.sh` (Linux). A
subida leva ~2 min.

**3. Usar.** Abra `http://127.0.0.1:8090/`. O Claude Code e os clientes OpenAI apontam para o mesmo endereço (veja
[Servidor](#servidor)).

Já tem o modelo? Instale sem `-Models` / `--models` e ajuste `KING_MODEL` (e, para a decodificação especulativa,
`KING_SPEC=1` e `KING_DFLASH2`) no `.env` da pasta da instalação. O instalador só grava o `.env` na primeira
instalação: rodar de novo atualiza os binários e mantém a sua configuração.

### Compilando do código

**Requisitos**

| | |
|---|---|
| GPU | RTX 3090 (24 GB, `sm_86`). O King Engine precisa de ≥ 65 SMs e a decodificação especulativa dos 82 da 3090 |
| Driver | NVIDIA recente, com suporte a CUDA 13 |
| [CUDA Toolkit 13.2](https://developer.nvidia.com/cuda-downloads) | o `build.rs` chama o `nvcc` |
| [Rust stable](https://rustup.rs) | pelo rustup |
| Compilador C++ | Windows: [Build Tools do Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (MSVC); Linux: `gcc` |
| RAM | 32 GB (a tabela PLE do modelo, 10,7 GiB, fica no host) |
| Disco | ~33 GB para os modelos (+17,6 GB com o Muse Glimmer) |

**Modelos** (Hugging Face):

- [unsloth/Qwen4-35B-A3B-GGUF, pasta `UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS):
  os dois shards, 32 GB. É o único arquivo do Qwen4 suportado (veja [Uso](#uso)).
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): o drafter, 754 MB.
  Opcional, para a decodificação especulativa. Os pesos não declaram licença; o King não os redistribui.
- [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF): `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (15,7 GB) e o drafter dele
  `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1,9 GB). Só para o segundo modelo, o
  [Muse Glimmer](#muse-glimmer-15-30b); o instalador não os baixa.

**Passos**

```sh
git clone https://github.com/agpinheiro/King && cd King

# modelos (pip install -U huggingface_hub)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# configuração: copie o exemplo e ajuste no .env
#   KING_MODEL=models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#   KING_CTX (32768 no exemplo; com KV q4_0 cabe bem mais, veja Contexto longo)
#   para a especulativa: KING_SPEC=1 e KING_DFLASH2=models/Qwen4-35B-A3B-Dflash2
cp .env.example .env

# a primeira compilação leva ~10 min (kernels CUDA)
cargo build --release -p king-server
target/release/king-server
```

A web UI abre em `http://127.0.0.1:8090/`, e a API fala OpenAI (`/v1/chat/completions`) e Anthropic (`/v1/messages`),
então o Claude Code e clientes OpenAI apontam direto para ela (veja [Servidor](#servidor)). A subida leva ~2 min (a
tabela PLE vai para o cache de páginas) e recusa carregar sem 1,5 GiB de VRAM livre (`KING_MIN_FREE_MIB` muda essa folga).

## Números

Batch 1, decode greedy, 300 tokens, modelo `Qwen4-35B-A3B-UD-IQ4_XS` (2.640 MiB de pesos lidos por
token), RTX 3090 com o desktop do Windows na mesma placa.

| motor | ms/token | t/s | banda efetiva |
|---|---|---|---|
| llama.cpp (`llama-server`, sem MTP) | ~9,0 | ~110 | ~37 % |
| llama.cpp + MTP n=2 | — | 121–143 | — |
| King, CUDA graph (`QR_MK=0`) | 6,52 | 153 | 48 % |
| **King Engine** (padrão) | **5,09** | **197** | **62 %** |

Lado a lado na mesma sessão (2026-12-05, ctx 4096, 300 tokens, t/s; llama.cpp com KV q4_0 e média
de duas rodadas, King com KV f16):

| prompt | llama.cpp | llama.cpp + MTP n=2 | aceitação do draft | **King Engine** |
|---|---|---|---|---|
| prosa | 107,0 | 120,7 | 52 % | **181,2** |
| código | 106,5 | 136,2 | 62 % | **195,2** |
| lista | 107,0 | 143,3 | 70 % | **195,2** |

A banda é medida contra o teto real de leitura da placa, **884 GB/s** (`tools/bwtest`), e não contra
os 936 GB/s nominais.

Contexto longo (mediana ms/token, King Engine × graph):

| contexto | 4k | 8k | 11k | 15,6k | 31k |
|---|---|---|---|---|---|
| King Engine | 5,56 | 6,23 | 6,01 | 6,22 | 7,3–7,5 |
| graph | 10,57 | 14,65 | 17,72 | — | — |

Prefill em lote (MMQ int8 e flash-attention em tensor core portados do llama.cpp, GDN em chunks portado do QEngine;
t/s, KV q4_0, 2026-12-13, `king --pfbench`, média de duas rodadas; detalhes em [`docs/prefill-chunks.md`](docs/prefill-chunks.md)
e [`docs/fase-v/p-prefill.md`](docs/fase-v/p-prefill.md)):

| prompt | King, bloco 4096 | King, bloco 2048 | King, bloco 1024 | King em 2026-12-08 (bloco 2048) | llama.cpp (`llama-bench -lm none`, 2026-12-06) |
|---|---|---|---|---|---|
| 512 | 3837 | 3816 | 3837 | 3643 | 3958 |
| 4096 | **5460** | 5344 | 4865 | 4658 | 3927 |
| 16k | **5324** | 5142 | 4663 | 4452 | — |
| 32k | **5153** | 4942 | 4503 | 4193 | 3391 |
| sessão: 16k no cache + 8k novos | **5021** | 4899 | 4445 | 4124 | — |

O `king-server` usa o bloco de 4096 quando a VRAM deixa, emprestando ao workspace as cópias por colunas do King Engine
se precisar, e senão cai para 2048 ou 1024 (veja [Contexto longo](#contexto-longo)). Com o DFlash2 carregado, um prompt
de 29k entra a ~5.000 t/s.

Um prompt de 96k tokens entra em 70 s, e o recall da primeira página continua correto. Com o `king-server` em
ctx 262144 (KV q4_0, tudo ligado), 249 334 tokens de *Guerra e Paz* entram em 166,6 s (1497 t/s), o decode a essa
profundidade faz 121 t/s (8,2 ms/token) e a resposta acerta onde a narrativa começa (São Petersburgo, a soirée de
Anna Pávlovna Schérer), ~249k tokens atrás.

Qualidade: PPL (ctx 4096) de 4,4626 no King Engine int8 e 4,4818 no graph. Contra o llama.cpp, o
KLD médio é 0,009, o mesmo piso que o llama.cpp tem entre o próprio batched e o batch 1.

### Decodificação especulativa

O King verifica até 8 tokens de rascunho numa única chamada e aceita o maior prefixo igual ao que o passo normal daria.
Até 4 colunas (3 a partir de 8k de contexto, 2 a partir de 16k) a verificação roda no King Engine e a saída é a mesma, token
por token, em greedy e com sampling (mesma semente). As verificações mais largas rodam fora dele, em kernels de várias
colunas num CUDA graph por largura ([`docs/fase-v/`](docs/fase-v/)): mais rápidas, mas com contas int8 próprias, então o
token pode mudar num quase-empate do argmax (`QR_VERIFY_EXACT=1` deixa tudo idêntico ao passo normal). Há dois rascunhadores:
a busca no contexto (lookup, só no host) e o drafter [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(5 camadas em int8 e uma cabeça de lista curta, ~1,0 ms por rascunho; [detalhes](docs/dflash2-aceitacao.md)). A cada
passo a política escolhe a fonte, o tamanho do rascunho do DFlash2 (3, 5 ou 7 tokens, pela aceitação recente) e
quantos tokens verificar (0 a 7) pela confiança do drafter em cada token. Vale em qualquer posição, com KV f16 ou q4_0.

`king --spec` (2026-12-13, KV q4_0, ctx 32768, greedy, 800 tokens, média de duas rodadas; o texto se separa do passo normal
num quase-empate, entre os tokens 32 e 292):

| prompt | contexto | passo normal | especulativo |
|---|---|---|---|
| código novo (Python) | 3,3k | 178,7 t/s | **251,8 t/s** (1,41×) |
| código novo (Rust) | 11,6k | 171,5 t/s | 192,6 t/s (1,12×) |
| chat curto | 26 tokens | 197,4 t/s¹ | **218,6 t/s** (1,11×) |

¹ uma rodada; na outra o passo normal teve um engasgo (77,8 t/s).

Sessão real no `king-server` (2026-12-07, KV q4_0, ctx 131072, T 0,8, raciocínio off, o contexto crescendo de um
pedido para o outro):

| pedido | contexto | tokens gerados | t/s | de onde vem |
|---|---|---|---|---|
| código novo | 2,5k | 8.107 | **243** | DFlash2 aceita 91 %, 3,55 tokens por verificação |
| código novo | 10,6k | 6.755 | **231** | DFlash2 aceita 92 %, 3,52 tokens por verificação |
| edição | 17k | 6.844 | **304** | lookup: 6,7 tokens por verificação |
| texto | 24k | 760 | 160 | DFlash2 aceita 70 %; empata com o passo normal |
| chat curto | < 2,4k | 2.407 | 199 | quase tudo abaixo da posição 2048, onde ainda não havia especulação com q4_0 (hoje há: tabela acima) |

Prompts de teste a ~29k de contexto (`tools/spec/srv.sh`, 1500 tokens, greedy, 2026-12-13; o passo normal faz ~177 t/s ali):

| tarefa | t/s |
|---|---|
| editar um arquivo que está no contexto | **475** (340–360 em 2026-12-08) |
| código novo, raciocínio off / high | **253** / 231 (224 / 218) |
| explicação, raciocínio off / high | 192 / 210 (192 / 212) |

Em código o DFlash2 acerta quase todo rascunho; com rascunhos de até 7 tokens, o que limita agora é o custo da
verificação. Custo de uma verificação de T colunas, em ms (`king --vcheck`, KV q4_0; * = fora do King Engine):

| | T = 1 | V(2) | V(3) | V(4) | V(6) | V(8) |
|---|---|---|---|---|---|---|
| contexto fundo (29k), 2026-12-13 | 5,41 | 9,00 | 11,15* | 11,09* | 15,39* | **13,32*** |
| contexto fundo, 2026-12-08 (tudo no King Engine) | 5,40 | 8,94 | 10,75 | 12,50 | 16,11 | 19,34 |
| contexto curto, 2026-12-13 | 4,84 | 8,63 | 9,58 | 10,79 | 14,46* | **13,29*** |
| contexto curto, 2026-12-08 (tudo no King Engine) | 4,80 | 8,01 | 9,34 | 10,45 | 13,20 | 15,56 |

Fora do King Engine o argmax troca em 2–3 % das posições contra o passo normal com contexto curto e em 4–6 % a 29k,
quase sempre em quase-empate; com diferença de 0,5 ou mais nos logits, menos de 1 % e ~2 %.

O histórico das fases e dos perfis está em [`docs/mtp-plan.md`](docs/mtp-plan.md). Os estudos dos concorrentes estão em
[`docs/qengine-estudo.md`](docs/qengine-estudo.md) e [`docs/llamampere-estudo.md`](docs/llamampere-estudo.md).

### Números do Muse Glimmer

O segundo modelo, [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) (denso, `UD-IQ4_XS`, ~14,3 GiB de pesos lidos por
token), no `king-server`: RTX 3090, batch 1, greedy, dezembro de 2026, contra o llama.cpp na mesma placa.

| | King | llama.cpp |
|---|---:|---:|
| decode, contexto curto | **47,5 t/s** (21,1 ms/token, ~82 % de 884 GB/s) | 43,9 t/s (~76 %) |
| prefill de 512 / 4096 / 12000 tokens | 1528 / 1460 / 1392 t/s | 1514 / 1448 / 1404 t/s |
| especulativo DFlash2: código / conversa / prosa / JSON | **131 / 80 / 63 / 218 t/s** | 119 / 71 / 57 / 154 t/s |

O prefill empata (os dois rodam MMQ int8 nos tensor cores). No decode e no especulativo o ganho vem do layout de pesos em
blocos de 16 linhas, da verificação e do drafter em CUDA graphs e, no especulativo, do rascunho adaptativo (verificar só
os rascunhos que a confiança do drafter paga) ([`docs/muse-glimmer.md`](docs/muse-glimmer.md)).

## O King Engine

> O dado intermediário fica perto de quem vai consumi-lo.

Num decode batch 1 a GPU passa mais tempo esperando entre kernels do que lendo pesos. Um token deste
modelo tem cerca de 400 fronteiras dependentes (norm, roteador, top-k, experts, mistura HC…). Até a
barreira mais barata custa ~0,63 µs, e depois de cada uma a memória leva ~1 µs para voltar a
encher. Um grafo de kernels, por mais fundido que seja, para em torno de 85 %.

O King Engine (`kernels/s6.cu`, `forward/fast/s6.rs`) roda **um lançamento por token**:

- **64 SMs donos + os auxiliares** (18 na 3090; todos os SMs que sobrarem em outra placa). Quem produz uma linha da saída é quem consome a coluna
  correspondente no passo seguinte, no mesmo SM, então o intermediário não sai do chip.
- **Reduções no L2:** `red.global.add` mais um contador, em vez de barreira de grade.
- **Lookahead com `cp.async`** para a shared memory e top-k compacto dos experts.
- A projeção *down* dos experts é lida **por colunas, no lugar**, a partir do layout por linhas.
  Copiar tudo custaria 6,4 GiB; só as colunas Q8_0 são copiadas (560 MiB).
- O vetor de entrada vira int8 nas linhas Q8_0 e o produto usa `dp4a` (padrão; `QR_S6_X8R=0` volta ao f32).
- Acima de 2048 posições a atenção vira flash-decoding por cabeça kv: 32 SMs por cabeça, parciais
  (m, z, o) no L2.
- **Cabeça com triagem** (`kernels/head4.cuh`, `forward/fast/s6/head.rs`): em vez de ler os 398 MiB da `output.weight`
  Q6_K por token, um kernel cooperativo próprio, lançado logo depois do token, varre um plano de 4 bits tirado dos
  próprios códigos Q6_K (290 MiB) e calcula para cada linha o logit aproximado e um limite de erro demonstrável. Só as
  linhas cujo limite ainda alcança o k'-ésimo melhor são reavaliadas, exatas, na Q6_K (em média ~6 por token no greedy).
  O resultado é o mesmo, bit a bit: o argmax é o da cabeça cheia, e no sampling com `top_k` ≤ 256 (k' = top_k + 1,
  com um 5º bit de 62 MiB para apertar o limite) os logits reavaliados são idênticos e os de fora valem −inf, então o
  sorteio dá o mesmo token para a mesma semente. Sem `top_k` (só top-p) ou com `repeat_penalty` o passo usa a cabeça
  cheia. A cabeça cai de ~560 para ~390 µs por token (`QR_S6_PROF=1`); no bench, mediana de 4,75 ms contra 4,89 e
  p95 de 5,06 contra 5,6–6,7; no servidor, ~203 t/s contra ~198 em temp 0 e ~199 contra ~196 com top-k 40
  (2026-12-06, mesma sessão). Custa 337 MiB de VRAM; `QR_HEAD=full` desliga.

O gargalo hoje é a latência de cálculo por warp, não a banda.

## Uso

Requisitos: RTX 3090 (`sm_86`; a RTX 5090, `sm_120`, compila e carrega, mas não foi medida), CUDA 13.2, Rust stable e
Windows 11 com MSVC ou Linux com gcc. O `build.rs` chama o `nvcc` e gera os cubins. O King Engine é o padrão e usa um bloco
cooperativo por SM do dispositivo, com no mínimo 65 SMs; numa placa com menos o `king` avisa e roda o CUDA graph.

### Download

| arquivo | onde | tamanho | |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` e `-00002-of-00002.gguf` | [unsloth/Qwen4-35B-A3B-GGUF, pasta `UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) | 32 GB | obrigatório |
| `config.json` e `model.safetensors` do DFlash2 | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 754 MB | opcional, para a decodificação especulativa |
| `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 15,7 GB | só para o Muse Glimmer |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 1,9 GB | opcional, o drafter do Muse Glimmer |

Com o [CLI do Hugging Face](https://huggingface.co/docs/huggingface_hub/guides/cli) (`pip install -U huggingface_hub`):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir E:/models
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir E:/models/Qwen4-35B-A3B-Dflash2
# Muse Glimmer (opcional)
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --local-dir E:/models
```

Depois aponte `KING_MODEL` para o primeiro shard e `KING_DFLASH2` para a pasta do DFlash2 (`.env`, veja
[Servidor](#servidor)). Os pesos do DFlash2 não declaram licença: o King não os redistribui, cada um baixa do
repositório original.

**Modelos suportados: exatamente dois**, escolhidos pelo `general.architecture` do GGUF; qualquer outro é recusado na carga.

- **Qwen4-35B-A3B** (`qwen4exp`, o principal): `king`, `king-server` e `king-convert`. Detalhes abaixo.
- **Muse Glimmer 1.5 30B** (`muse-glimmer`, denso): só o `king-server` (sem imagens), com o
  `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` da Unsloth e o drafter `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`. A carga aceita
  os tipos que o GEMV dele conhece e confere formas e tipos de todos os tensores, mas só foi testada com esses dois
  arquivos. Veja [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b).

**Qwen4: só o `Qwen4-35B-A3B-UD-IQ4_XS`** da Unsloth, os dois shards da pasta
[`UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) de
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (32 GB no total:
`-00001-of-00002.gguf`, 20,5 GB, com os pesos; `-00002-of-00002.gguf`, 11,5 GB, com a tabela PLE, que fica no host).
O King não é um runner genérico de GGUF:

- **King Engine (o padrão, os números acima):** é escrito para o layout de tipos deste arquivo, tensor por tensor
  (`output.weight` e `hc_up` em Q6_K, `attn_qkv_gate` em Q5_K, q/k/v e `ssm_beta_alpha` em Q8_0, experts gate/up em
  IQ4_XS e down em Q4_K...). Com qualquer outra quantização, inclusive outro "IQ4_XS" ou o `UD-Q4_K_XL`, que escolhem
  outros tipos por camada, o King Engine recusa no primeiro token com `S6: <tensor> <tipo>, esperado <tipo>`.
- **CUDA graph (`QR_MK=0`, ~25 % mais lento):** aceita os tipos que o `king-quant` conhece (F32, F16, BF16, Q8_0,
  Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS), mas só foi testado com este arquivo. Q2_K/Q3_K, IQ1/IQ2/IQ3, Q4_0/Q5_0 e MXFP4
  não rodam em nenhum caminho.
- **Outras quantizações: converta com o `king-convert`.** Ele lê qualquer GGUF `qwen4exp` (F32/F16/BF16, Q4_0–Q8_0,
  Q2_K–Q6_K, IQ1–IQ4; não MXFP4) e grava exatamente os tipos que o King Engine espera, bit a bit iguais ao quantizador do
  llama.cpp: `king-convert ENTRADA-00001-of-00002.gguf SAIDA-00001-of-00002.gguf`. O shard da PLE, quando idêntico, vira
  hard link. A saída tem sempre o tamanho deste arquivo (20,5 GB + PLE) e no máximo a qualidade da origem. Testado a partir
  do `UD-Q4_K_M` (PPL 4,53, a mesma do `UD-IQ4_XS`) e do `UD-Q2_K_XL`; vem nos pacotes de release. Detalhes e `--imatrix` em
  [`docs/convert.md`](docs/convert.md).

- **Windows:** CUDA 13.2 no caminho padrão e as build tools do MSVC (o `build.rs` acha o `cl.exe` pelo `vswhere`).
- **Linux** (testado no WSL2, Ubuntu 22.04): driver da NVIDIA, `gcc`, CUDA 13.2 em `/usr/local/cuda` (ou `QR_NVCC`
  apontando para o `nvcc`) e o Rust pelo rustup (`curl -sSf https://sh.rustup.rs | sh -s -- -y`). O link usa o
  `libcuda.so` de `lib64/stubs` do toolkit; em tempo de execução entra o `libcuda.so.1` do driver. Os mesmos comandos
  abaixo valem nos dois.

```sh
cargo build --release --example king
K=target/release/examples/king

# gerar a partir de um prompt (o arquivo pode ter tokens especiais literais, como <|im_start|>)
$K --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --prompt prompt.txt -n 128 --ctx 4096

# com KING_MODEL definido, --model pode ficar de fora
export KING_MODEL=/caminho/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# bench de decode (King Engine; com QR_MK=0, o CUDA graph)
$K --bench 300 --ctx 4096 --prompt prompt.txt

# perplexidade sobre um arquivo de texto
$K --ppl texto.txt --ctx 4096
$K --vcheck 2,3,4,6,8 -n 240 --ctx 4096              # verificacao de T colunas contra o T = 1: bits iguais e V(T)
$K --spec --prompt prompt.txt -n 400 --kv q4_0 --ctx 32768   # decodificacao especulativa (lookup) contra o greedy T = 1
```

| variável | efeito |
|---|---|
| `QR_MK=0` | roda o CUDA graph no lugar do King Engine, que é o padrão |
| `QR_GDN16=1` | estado S do GDN em f16 na memória (a conta segue em f32): 60 MiB a menos lidos e escritos por token, retrato do estado pela metade, decode +0,5 %; PPL, golden e `--vcheck`/`--spec` (bit a bit) no ruído do f32; o cache do `king-server` sai igual ao prefill frio |
| `QR_S6_NSM=n` | o King Engine usa só n SMs (65 ≤ n ≤ os do dispositivo): testa o layout de placas menores |
| `QR_S6_X8R=0` | desliga o vetor de entrada em int8 nas linhas Q8_0 (`dp4a`), ligado por padrão |
| `QR_HEAD=full` | desliga a cabeça com triagem (devolve 337 MiB de VRAM); o resultado é o mesmo, só mais lento |
| `QR_HEAD_Q6=host` | com a triagem, a `output.weight` Q6_K fica na RAM pinned e a reavaliação a lê pelo PCIe (398 MiB a menos de VRAM; os passos com a cabeça cheia ficam muito mais lentos) |
| `QR_KV=q4_0` | KV cache em q4_0 com rotação de Hadamard (o mesmo que `--kv q4_0`) |
| `QR_PREFILL=0` / `QR_MMQ=0` | prefill token a token / prefill em lote sem MMQ |
| `QR_PREFILL_T=n` | colunas por bloco do prefill (padrão 1024, máximo 4096; o `king-server` sobe para 4096 ou 2048 se a VRAM deixa): menos VRAM, prefill mais lento; fixa o bloco |
| `KING_PF_LEND=0` | king-server: sem VRAM para o bloco de 2048, não empresta ao workspace as cópias por colunas do King Engine (~560 MiB que só o decode lê; com o empréstimo, prompts de 2048 tokens ou mais vão em blocos de 2048 e as cópias voltam de um espelho em RAM pinned, ~25 ms por pedido) |
| `QR_PF_LEND=n` | `king`: blocos acima de n colunas usam esse empréstimo (prompts de 2048 tokens ou mais; abaixo disso o bloco fica em n) |
| `QR_PF_GDN=0` / `QR_PF_HCE=0` / `QR_PF_HCQ=0` | prefill com a recorrência do GDN token a token / sem o `hc_pre` fundido no `hc_up` / sem o `xn` já quantizado para o `hc_down` |
| `QR_PF_HCM=0` / `QR_PF_GQ=0` | prefill com o `moe_post_norm` antigo de 4 blocos / com a quantização antiga da entrada do MoE por par (os dois bit a bit iguais ao padrão) |
| `QR_VRAM=1` | imprime na carga a VRAM pedida e usada por parte (pesos, KV, King Engine, workspace) |
| `QR_PLE_WARM=1` / `0` | sempre / nunca leva a tabela PLE inteira (10,7 GiB) para o cache de páginas numa thread na carga; sem a variável, só com RAM disponível ≥ 2× a tabela |
| `QR_PLE_PRE=1` | o King Engine volta a montar o `ple_embd` no host antes do lançamento (em vez das 16 linhas cruas com o kernel já rodando), para A/B |
| `QR_CUDA_ARCHS` | arquiteturas compiladas, padrão `86,120` (3090 e 5090); `86` compila na metade do tempo |
| `QR_S6_VER=0` | desliga a verificacao de T colunas (decodificacao especulativa): sem as regioes por coluna (~60 MiB a menos) |
| `QR_S6_FMAD=1` | (build) compila o `s6.cu` com a contracao em FMA do nvcc; o padrao e `-fmad=false`, com os FMA da conta escritos a mao, para cada coluna sair bit a bit igual ao passo T = 1 |
| `QR_VREJ=1` / `QR_VDUMP=1` / `QR_S6_PROF_VER=1` | `king --vcheck`: rejeita o ultimo rascunho de cada bloco (testa o rollback) / despeja os acumuladores / perfil da verificacao |
| `KING_MODEL` | primeiro shard do GGUF; padrão do `--model` no `king`, no `king-server` e no `gemv_bench`, e o modelo dos testes |
| `KING_GOLDEN` | diretório dos dumps do `tools/golden` (`ref64`, `dec160`, `dec8`, `ref600`) e do vocab do tokenizer (`tok/`), usado pelos testes |
| `KING_GPU_LOCK` | caminho do lock dos scripts em `tools/` (padrão `logs/gpu.lock` na raiz do repo) |
| `KING_DFLASH2` | pasta (ou `model.safetensors`) dos pesos do drafter DFlash2; liga o drafter de bloco (`dflash::Config::from_env`). Os pesos não declaram licença: ficam fora do repo |
| `KING_DFLASH2_W=int8` / `bf16` | pesos do drafter: int8 por grupo de 128 colunas, quantizado na carga (padrão, 269 MiB) ou bf16 (521 MiB) |
| `KING_DFLASH2_SEL=1` / `0` | seletor do DFlash2 (reticulado sobre os 16 candidatos por slot, +242,5 MiB de codebooks) ou só o top-1 da cabeça por slot |
| `KING_SPEC=1` | king-server: decodificacao especulativa (lookup e, com `KING_DFLASH2`, o DFlash2). Desligada por padrao. Vale em qualquer posicao, com KV f16 ou q4_0 (o padrao). Um bloco que cruzaria a posicao 2048 vira passo T = 1 |
| `KING_SPEC_SRC=both` / `lookup` / `dflash` | fontes de rascunho do `king --spec` e do king-server (padrao `both`; sem o DFlash2 carregado, `both` = lookup) |
| `KING_SPEC_DMIN=6` | casamento minimo do lookup para ele ter preferencia sobre o DFlash2 |
| `KING_SPEC_V="v1,v2,v3,v4,v6,v8"` | custo medido de uma verificacao de T = 1, 2, 3, 4, 6 e 8 colunas (ms), para a politica escolher k |
| `KING_SPEC_CONF=0` | regra antiga de k do DFlash2 (aceitação média por posição), sem a confiança do drafter por token |
| `KING_SPEC_DFORCE=1` | o DFlash2 em todo passo sem lookup longo, sem a política (só para medir; em raciocínio fica abaixo do passo normal) |
| `KING_DFLASH2_HEAD=full` | cabeça do DFlash2 cheia (Q6_K inteiro, 404 MiB) em vez da lista curta de 49.422 tokens (94 MiB, 0,17 ms) |
| `KING_SPEC_DK=7` | maior rascunho do DFlash2 (a política escolhe 3, 5 ou 7 até esse teto; `3` reproduz a regra anterior) |
| `KING_MIN_FREE_MIB=1536` | folga mínima de VRAM: pré-voo, encolhimento do servidor e DFlash2. Com 1024 o ctx 256000 mantém DFlash2, blocos de 1024 e o retrato na GPU; abaixo de ~1 GiB o WDDM pagina VRAM para a RAM e o Windows engasga |
| `KING_CACHE_EVERY=4096` / `KING_CACHE_MIB=2048` | `king-server`: retrato do estado recorrente a cada N tokens do prefill, até esse tanto de RAM pinned (~33 MiB cada com `QR_GDN16=1`, ~63 sem); `KING_CACHE_MIB=0` desliga |
| `KING_DFLASH2_HOT=8192` | quantos tokens do contexto entram na lista curta da cabeça do DFlash2 (0 desliga) |
| `QR_VERIFY_EXACT=1` | força a verificação com as contas do passo T = 1 (flag 128), no King Engine: tokens idênticos aos sem especulativo |
| `QR_VPATH=1` / `0` / `2` | verificação fora do King Engine (`forward/fast/verify.rs`): `1` (padrão) onde é mais rápida (T ≥ 5; T = 4 com contexto de 8k, T = 3 com 16k), `0` sempre no King Engine, `2` sempre fora (para medir) |
| `QR_VEPS=0,5` | `king --vcheck`: diferença de logit abaixo da qual uma troca de argmax conta como quase-empate |

Sem `KING_MODEL` (ou com o arquivo ausente) os testes que precisam do modelo imprimem `SKIP: ...` e passam; o mesmo
vale para `KING_GOLDEN` nos que comparam com o llama.cpp. O `king` e o `king-server` exigem `--model` ou `KING_MODEL`.

O modelo é o GGUF em dois shards: o segundo guarda a tabela PLE, lida do disco via mmap com prefetch. No King Engine o
host só calcula o hash antes do lançamento; o kernel faz o dequant das 16 linhas cruas (1152 B) que o host põe na
memória pinned. Com RAM sobrando, a tabela inteira vai para o cache de páginas numa thread na carga (~25 s num SSD SATA
frio, ~1 s se já está lá), e daí em diante as linhas são copiadas enquanto a camada 0 roda (o kernel as espera na
camada da PLE) e nenhum token paga falta de página. Antes disso a cópia vem antes do lançamento.
Antes de carregar, o `king` confere a VRAM livre e recusa subir sem 1,5 GiB de folga. Ele não encolhe o bloco do prefill como o
servidor: acima de ~300k de `--ctx`, um prompt que enche o contexto deixa menos de 1,5 GiB livres em blocos de 1024; use
`QR_PREFILL_T=128` (o King Engine recusa subir a partir de ~370k).

## Servidor

```sh
cargo build --release -p king-server
target/release/king-server --ctx 32768 --port 8090
curl localhost:8090/v1/chat/completions -d '{"messages":[{"role":"user","content":"oi"}],"stream":true}'
```

`/v1/chat/completions` (OpenAI) e `/v1/messages` (Anthropic), stream e não-stream, mais `/health`, `/props` e `/v1/models`.
Em `http://127.0.0.1:8090/` fica a web UI do llama.cpp (Llama Chat, build b12994), embutida no binário (2,7 MB em
gzip): conversa, raciocínio com o menu de esforço (Off, Low, High, XHigh; o `/props` anuncia os níveis em
`chat_template_caps` e a UI manda `reasoning_effort`), velocidade ao vivo, progresso do prompt e o botão de pular o
raciocínio (`/v1/chat/completions/control`). Com `--mmproj` a UI aceita anexar imagens (veja [Imagens](#imagens)); fora: áudio, vídeo, ferramentas do servidor, streams retomáveis, `/slots` e o "continuar" de uma resposta. Para trocar a UI por um build novo:
`tools/ui-refresh.sh` (veja THIRD_PARTY.md).
Servidores MCP na UI: com `--ui-mcp-proxy` (ou `KING_MCP_PROXY=1`) o `/props` anuncia `cors_proxy_enabled` e a UI deixa
adicioná-los; as chamadas passam por `/cors-proxy?url=...` (HTTP e SSE; o WebSocket não passa pelo proxy), como no
llama-server. É um proxy aberto para quem alcança a porta: com `KING_HOST=0.0.0.0`, a rede local inteira.
Um modelo, batch 1, pedidos em fila; o decode vai pelo King Engine, como no `king` (`QR_MK=0` troca pelo graph).
Flags: `--model`, `--ctx` (32768; até ~345k, veja [Contexto longo](#contexto-longo)), `--kv q4_0|f16` (q4_0; f16 em ctx 32768 deixa só ~1,4 GiB de VRAM livre), `--host` (127.0.0.1), `--port` (8090), `--alias` (`king`, o nome
em `/v1/models`), `--reasoning off|low|high|xhigh` (esforço de raciocínio quando o pedido não diz nenhum; padrão
`high`), `--temp T` (temperatura quando o pedido não diz nenhuma; 0 = greedy; padrão 0,8), `--think-budget N` (teto de tokens de raciocínio quando o pedido não traz um menor; sem: só o automático
abaixo), `--ui-mcp-proxy` (desligado), `--mmproj GGUF` (sem: só texto).
Tudo isso também pode vir de um `.env` na pasta de onde o servidor roda (ou `--env ARQ`): `KING_MODEL`, `KING_CTX`,
`KING_KV`, `KING_HOST`, `KING_PORT`, `KING_ALIAS`, `KING_REASONING`, `KING_TEMP`, `KING_THINK_BUDGET`, `KING_MCP_PROXY`, `KING_MMPROJ`, `KING_CACHE_*` e qualquer `QR_*`. Modelo em `.env.example`;
prioridade: flag > variável de ambiente > arquivo.

- Raciocínio sai em `reasoning_content` (OpenAI) ou num bloco `thinking` (Anthropic). Esforço por `reasoning_effort`
  (`off`, `low`, `high`, `xhigh`; padrão `high`) ou `chat_template_kwargs.enable_thinking: false`; no Anthropic,
  `thinking.type` `enabled`/`adaptive` liga e a ausência desliga.
- O raciocínio fecha (o servidor troca o próximo token por `</think>`) no menor entre `thinking_budget_tokens`
  (Anthropic: `thinking.budget_tokens`), `--think-budget` e 3/4 do que sobra para gerar (`max_tokens`, ou o resto do
  contexto). O último quarto fica para a resposta: em `xhigh` o modelo às vezes raciocina sem fim (refaz o arquivo
  inteiro, tenta provar o que não dá à mão) e, sem o corte, gastava o limite todo e respondia vazio. Loop de repetição
  não apareceu em 30 gerações de até 32k tokens (6 prompts difíceis × greedy, padrão e a amostragem recomendada).
- Ferramentas: `tools`/`tool_calls` e `tool_use`/`tool_result`, no formato do template do GGUF; `role: "system"` no meio
  das mensagens é aceito.
- Tokens especiais (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`...) só saem da estrutura do template. O texto
  das mensagens (conteúdo, resultados e definições de ferramentas, argumentos, raciocínio do histórico) é sempre texto:
  um `<|im_start|>` dentro de um arquivo lido chega ao modelo como texto, e ele consegue citá-lo num `old_string`.
  Sem esses textos no conteúdo os ids do prompt são os de antes, um por um.
- <a id="imagens"></a>Imagens, com `--mmproj` (o `mmproj-Qwen4-35B-A3B-F16.gguf`, o mesmo do llama.cpp): partes
  `image_url` (OpenAI) ou blocos `image` (Anthropic, também dentro de `tool_result`) em `data:`/base64; PNG, JPEG, WebP,
  GIF e BMP. URL remota é recusada (o servidor não busca nada na rede). O encoder (ViT de 27 camadas, `vision.rs` e
  `kernels/vision.cu`) roda na GPU com os pesos na RAM pinned (847 MiB) indo para a VRAM camada a camada: ~0,2 GiB de
  VRAM só durante o encode, ~130-430 ms por imagem; a saída bate com a do llama.cpp na CPU (cos 0,99999). Cada 32x32
  px vira uma célula do prompt (uma foto 1024x614 dá 608); `KING_IMAGE_MAX_TOKENS` (4096) é o teto de células por
  imagem, que encolhe as maiores. As posições seguem a M-RoPE do Qwen-VL. O cache do prompt vale com imagens: a mesma
  imagem na mesma posição (conferida pelos pixels) não roda o encoder de novo. O KV q4_0 pesa mais em imagem que em
  texto (as distribuições do próximo token se afastam mais das do llama.cpp); `--kv f16` dá respostas mais fiéis
  quando o contexto permite.
- Sampling: `temperature` (0 = argmax da GPU, idêntico ao `king --prompt`), `top_k`, `top_p`, `min_p`, `seed`,
  `repeat_penalty`, `stop`/`stop_sequences`, `max_tokens`. Padrões do llama-server (0,8 / 40 / 0,95 / 0,05).
  O sorteio roda na GPU no lugar do argmax, no mesmo passo (~0,05 ms/token; o host recebe só o id), com o mesmo token
  que o sampling do host daria para a mesma semente; com mais de 8192 candidatos sem top-k nem min-p (raro: T alta e
  distribuição plana) os logits vêm para o host naquele passo. `KING_SAMPLE=host` força o caminho antigo, para comparar.
  Temp 0 e `top_k` ≤ 256 sem `repeat_penalty` usam a [cabeça com triagem](#o-king-engine) (o mesmo token); só top-p, ou
  com penalidade, a cabeça cheia.
- Cache de um slot: se o prompt começa com o anterior inteiro (a conversa cresceu), só o sufixo passa pelo prefill;
  `cached_tokens` (OpenAI) / `cache_read_input_tokens` (Anthropic) dizem quanto veio do cache. O estado recorrente só
  existe nos pontos salvos: o fim do último prompt e um retrato a cada `KING_CACHE_EVERY` tokens do prefill (4096) na
  RAM pinned, até `KING_CACHE_MIB` (2048; acima disso os mais próximos do vizinho saem). Um prompt que muda no meio
  (mensagem editada, regenerar, resultado de ferramenta apagado pelo cliente) volta do retrato antes da mudança; o KV não
  é copiado, então duas conversas que se alternam só dividem o prefixo comum.
- Também aceitos, do formato do llama-server: `n_predict` (0 = só processa o prompt), `max_tokens: -1` (sem limite),
  `thinking_budget_tokens`, `return_progress` (`prompt_progress` a cada bloco do prefill, de 1024 ou 2048 tokens ou menos, ver [Contexto longo](#contexto-longo)) e
  `timings_per_token`; os samplers que o King não tem (`dry_*`, `xtc_*`, `typ_p`, `samplers`, ...) são ignorados.
- Especulativo (`KING_SPEC=1`): o passo verifica [último, d1 .. dk] numa chamada do King Engine e aceita o maior prefixo
  igual ao que o T = 1 daria (cada coluna sorteia com o uniforme que o T = 1 usaria e a penalidade sobre o histórico com os
  rascunhos). A partir de T = 5 colunas (T = 4 com contexto de 8k, T = 3 com 16k) a verificação roda fora do King Engine, em
  kernels de várias colunas (`QR_VPATH`): as contas em int8 não são as do passo T = 1, então o token pode sair diferente do que
  sairia sem especulativo, quase sempre num quase-empate do argmax (medido: trocas com diferença de 0,5 ou mais nos logits em
  menos de 1 % das posições com contexto curto e ~2 % a 29k); `QR_VERIFY_EXACT=1`
  deixa greedy e sampling idênticos ao T = 1. Parar no meio do bloco (stop, `stop`, `max_tokens`,
  orçamento de raciocínio) fecha a verificação no token da parada. Com KV q4_0 só vale acima da posição 2048.
- A política escolhe, a cada passo, entre lookup, DFlash2 e T = 1 pelo custo medido online (V(1) e V(T)). Para o
  DFlash2 ela escolhe k de 0 a 3 pela probabilidade do top-1 de cada token rascunhado, com a aceitação por faixa
  calibrada durante o uso; quando o rascunho não vem pagando, o drafter roda só a cada 8 passos. Uma linha
  `especulativo:` por pedido no log traz a aceitação por fonte e o V(1)/V(4) estimados, e a linha `prompt` mostra os
  parâmetros de sampling recebidos.
- Com `KING_DFLASH2` o drafter carrega na subida (o log mostra ~180 MiB: pesos int8, anel do gancho e a cabeça da lista
  curta) e só fica se sobrar 1,5 GiB livre; na 3090 com o desktop, ctx 131072 + DFlash2 deixa ~2 GiB livres. Se o sorteio de uma coluna cair
  no host (candidatos demais), aquele token sai do sorteio do host sobre a cabeça cheia: mesma lei, não necessariamente
  o mesmo bit.
- `"king_debug": true` devolve o prompt renderizado e os ids gerados. `python tools/server-check.py` confere tudo pela API.

### Contexto longo

```sh
target/release/king-server --ctx 262144 --port 8090
```

Com KV q4_0 cada posição custa ~6,3 KiB (KV de 10 camadas, 5760 B, mais o indexer QSA, 640 B). Na 3090 com o desktop
do Windows (~1,6 GiB ocupados), medido em 2026-12-06:

| `--ctx` | o que fica ligado | VRAM livre depois da carga | durante o maior prefill |
|---|---|---|---|
| 32768 (padrão) | tudo | 3096 MiB | ~2,7 GiB |
| 262144 | tudo | 2193 MiB | 1825 MiB |
| 300000 | tudo | 1907 MiB | ~1,5 GiB |
| 330000 | retrato na RAM, prefill em blocos de 512 | 1824 MiB | ~1,6 GiB |
| 345000 | retrato na RAM, prefill em blocos de 256 | 1676 MiB | ~1,5 GiB |

Depois da carga o servidor confere se o maior prefill ainda deixa a folga mínima livre (`KING_MIN_FREE_MIB`, 1536 por
padrão). Se não deixa, solta o que custa menos
velocidade, nesta ordem, e diz no log o que soltou e quanto liberou:

1. **retrato do estado na RAM pinned** (63 MiB; `QR_SNAP_HOST=1` força): o pedido que reaproveita o cache paga
   ~3 ms a mais para trazer o estado de volta (7k tokens em cache: 66 ms contra 63 ms), e o decode não muda;
2. **bloco do prefill menor** (`QR_PREFILL_T`, 1024 → 512 → 256 → 128): o workspace cai de ~370 para ~90 MiB, mas o
   prefill fica mais lento. Em 32k tokens: 3432 t/s em 1024, 3046 em 512 (−11 %), 2370 em 256 (−31 %), 1719 em 128 (−50 %).

O inverso também vale: se depois de tudo carregado (retrato e DFlash2 incluídos) o bloco de 4096 colunas ainda deixa
1,5 GiB livres, o prefill sobe para ele (1266 MiB de workspace, +934 MiB sobre o 1024); senão tenta o de 2048 (644 MiB,
+311 MiB, ~+7 % de prefill em 4k–32k). O 4096 dá mais 1–4 % sobre o 2048 (4k +1 %, 16k +3,7 %, 32k +4,3 %).
Em ctx 131072 com DFlash2 fica em 1024. `QR_PREFILL_T` fixa o bloco.

Se nem com os dois couber, ele não sobe e diz qual `--ctx` cabe (356000 já não cabe); acima de ~356k o pré-voo recusa
antes de carregar.

A tabela acima é sem a cabeça com triagem, que ocupa 337 MiB a mais. Com ela (o padrão), em 262144 sobram 1741 MiB
depois da carga e o servidor já sobe com o retrato na RAM; o teto de contexto cai uns ~50k. Para devolver o espaço:
`QR_HEAD_Q6=host` tira a `output.weight` Q6_K da VRAM (398 MiB; em 262144 sobram 2218 MiB, mais que sem a triagem) e
mantém a velocidade no greedy (~203 t/s) e com top-k (~189 t/s, −5 %), mas um passo com a cabeça cheia (só top-p, ou
`repeat_penalty`) lê os 398 MiB pelo PCIe e cai para ~27 t/s; `QR_HEAD=full` volta à cabeça de antes.
O decode é o mesmo em qualquer `--ctx`: 121 t/s a 249k tokens de profundidade (contra ~190 com o contexto vazio).

O que liberou o espaço (contra a versão anterior, que parava em ~216k): os pesos vão para arenas de 32 MiB em vez de um
`cuMemAlloc` por tensor (o driver arredonda cada um a 2 MiB: ~1 GiB de sobra em ~700 tensores); a tabela `token_embd`
(350 MiB) fica no host, e o King Engine e o prefill copiam só as linhas dos tokens que chegam (a tabela só sobe para a GPU
com `QR_MK=0`, ou com `QR_TBL=1`); e o HC da cabeça lenta, que o King Engine não usa, é solto depois da carga.
`QR_VRAM=1` imprime na carga quanto cada parte pediu e usou.

## Muse Glimmer 1.5 30B

O segundo modelo, ao lado do Qwen4 (que continua o padrão e não muda): o denso
[Muse Glimmer 1.5 30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`UD-IQ4_XS`, 52 camadas, janela
deslizante de 2048 em 3 de cada 4 camadas) e o drafter DFlash2 dele. O servidor escolhe o caminho pelo `general.architecture`:

```sh
target/release/king-server --model models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
    --draft models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ctx 131072
```

(ou `KING_MODEL` e `KING_DRAFT` no `.env`; `KING_SPEC_K` = rascunho máximo, 15 por padrão, cortado a cada rodada pela confiança do drafter, `QR_MUSE_KCUT=0` desliga o corte; sem imagens.) Só o
`king-server` o roda: o CLI `king` (gerar, bench, `--ppl`), o `king-convert` e o `-Models` / `--models` do instalador são só do
Qwen4. Os arquivos estão em [Download](#download).

Os números contra o llama.cpp estão em [Números do Muse Glimmer](#números-do-muse-glimmer).

Os pesos usam um layout de blocos de 16 linhas (`QR_L16=0` volta ao linear); a verificação de até 16 tokens e o
drafter rodam cada um num CUDA graph. Tudo, com as medidas e o que não compensou, está em
[`docs/muse-glimmer.md`](docs/muse-glimmer.md).

## Estrutura

| caminho | o que é |
|---|---|
| `crates/king-gguf` | leitura do GGUF (2 shards, mmap) e hparams do `qwen4exp` |
| `crates/king-quant` | dequant de referência na CPU (IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32) |
| `crates/king-tok` | tokenizer BPE a partir do GGUF e formato de chat |
| `crates/king-cuda` | FFI própria para o driver API (`nvcuda.dll` / `libcuda.so`) e `build.rs` que compila `kernels/*.cu` |
| `crates/king-model` | forward: CUDA graph (`forward/fast.rs`) e King Engine (`forward/fast/s6.rs`); drafter DFlash2 (`dflash/`, [docs](docs/dflash2-aceitacao.md#11-implementacao-no-king)); Muse Glimmer (`muse*.rs`) |
| `crates/king-server` | servidor HTTP (OpenAI e Anthropic) |
| `tools/bwtest` | mede a banda (884 GB/s) e o custo de sincronização |
| `tools/golden` | dump de tensores intermediários do llama.cpp, usado como referência |

O plano e o histórico de medições estão em [`PLAN.md`](PLAN.md). O forward passo a passo está em
[`docs/qwen4exp-forward.md`](docs/qwen4exp-forward.md) e o estudo de banda em
[`docs/banda-possibilidades.md`](docs/banda-possibilidades.md).

## RTX 5090

Hoje o King compila para a 5090 (`sm_120` no fatbin, `QR_CUDA_ARCHS`) e deve carregar e rodar, mas
**nunca foi executado numa 5090**. O que falta para ela render o que pode:

1. **Rodar e medir antes de mudar.** Sem nenhuma alteração: `cargo test --release`, `king --ppl`
   (comparar com a 3090), `king --bench 300 --ctx 4096` e `tools/bwtest` para achar o teto real de
   leitura da placa (na 3090 são 884 dos 936 GB/s nominais). Isso confirma que os kernels `sm_120`
   estão corretos e dá a linha de base.
2. **King Engine para 170 SMs (feito, falta medir).** O número de SMs é parâmetro de execução
   (`Cfg.nsm` = SMs do dispositivo; `QR_S6_NSM=n` usa menos). Os 64 donos são fixos: a fatia de
   cada um vem do modelo (resíduo 2048 = 64 × 32, 16 cabeças × 4, 8 experts × 8 SMs), então o
   flash-decoding continua com 32 SMs por cabeça kv. Os outros `nsm − 64` são auxiliares: o
   shared expert em até 16 deles e o router e a cabeça divididos por todos. Na 5090 são 106
   auxiliares, que só aceleram router e cabeça; usar a placa inteira no caminho crítico pede
   fatias de dono menores (128 donos), um segundo passo depois da primeira medida. Saída
   idêntica para qualquer `nsm` (as reduções são em ponto fixo por linha); na 3090, de 65 a 82.
3. **Split-K do MMQ (feito).** `mmq.rs` usa o número de SMs do dispositivo.
4. ~~**Linux.**~~ Feito: o King compila e roda no Linux (`libcuda.so`, `nvcc` com o `gcc`,
   `madvise` no prefetch da PLE), testado no WSL2 com saída greedy e PPL idênticas às do Windows
   (veja [Uso](#uso)). No WSL2 o decode fica ~7 % e o prefill ~3 % mais lentos, custo do WSL.
5. **Ajustar a memória.** São 32 GB em vez de 24: o contexto máximo sobe sozinho (a conta de VRAM
   livre é feita na carga), mas vale rever o tamanho do bloco de prefill (`QR_PREFILL_T`).

Estimativa, **não medida**: o decode lê ~2,77 GB por token. Com ~1,79 TB/s nominais o teto é ~650
t/s; com a mesma eficiência que o King Engine tem na 3090 (62 % do teto real), algo entre 350 e 400
t/s. Só os passos 1 e 2 dizem o número de verdade.

## Estado

- [x] Paridade com o llama.cpp (PPL e KLD)
- [x] CUDA graph, um por token
- [x] King Engine, contexto > 2048
- [x] KV cache q4_0 com rotação de Hadamard (`--kv q4_0`): contexto de ~63k (f16) para ~300k com tudo ligado (~345k
  soltando o retrato e encolhendo o bloco do prefill, veja [Contexto longo](#contexto-longo)), PPL +0,16 % (ctx 1k) /
  +0,59 % (ctx 4k), 1–2 % mais lento
- [x] Kernels também para RTX 5090 (sm_120); o King Engine usa todos os SMs da placa, não medido lá (veja [RTX 5090](#rtx-5090))
- [x] Indexer QSA no King Engine (atenção esparsa acima de 2048 tokens; `QR_QSA=0` desliga)
- [x] Prefill em lote com MMQ e flash-attention em tensor core: empata com o llama.cpp em 4k e passa em 32k
- [x] Prefill com GDN em chunks (tensor cores), HC fundido no MMQ e bloco de até 2048: +22 % em 4k–32k (4,2–4,7k t/s)
- [x] Servidor OpenAI/Anthropic com cache de prompt (`king-server`)
- [x] King Engine como padrão (o CUDA graph fica como alternativa, `QR_MK=0`)
- [x] Decodificação especulativa: verificação de até 8 colunas bit a bit numa chamada, rollback do GDN/KV/QSA, lookup
  no contexto e drafter DFlash2 nativo, com política por passo (`KING_SPEC=1`)
- [x] Política por confiança do drafter (+7 a +13 % em texto novo), cabeça do DFlash2 de lista curta (−0,6 ms por
  rascunho) e sampling especulativo idêntico ao T = 1 com a mesma semente
- [x] Especulação abaixo da posição 2048 com KV q4_0 (chat curto de 1,02–1,09× para 1,12–1,35× sobre o T = 1)
- [x] Rascunhos de 3, 5 ou 7 tokens do DFlash2 pela aceitação recente (+1 a +6 % em código, +4 a +7 % em texto novo)
- [x] Prefill com bloco de 4096 e indexer, atenção e experts mais rápidos: 5,2–5,5k t/s em 4k–32k (+17 a +23 %)
- [x] Verificação de 3 a 8 colunas fora do King Engine (kernels de várias colunas, um CUDA graph por largura): V(8) de
  19,3 para 13,3 ms a 29k; edição +35 %, código novo +13 % ([`docs/fase-v/`](docs/fase-v/))
- [x] Muse Glimmer 1.5 30B (denso) com o drafter DFlash2: à frente do llama.cpp no decode (+8 %) e no especulativo, empatado no prefill ([acima](#muse-glimmer-15-30b))
- [ ] Prefill mais rápido: o QEngine chega a ~10k t/s (experts, densos q8_0/q5_K e atenção são o resto;
  [`docs/prefill-chunks.md`](docs/prefill-chunks.md))
- [ ] Verificação mais barata: V(8) em 13,3 ms; o MoE fundido (4,5 ms) e ~1 ms de transições entre kernels são o resto
  ([`docs/fase-v/v2-integracao.md`](docs/fase-v/v2-integracao.md))

A cabeça MTP do próprio modelo não é usada: nas fases 0 e 0b do plano a verificação ainda era cara demais para ela
pagar. Os rascunhadores são o lookup e o DFlash2; as medidas estão em [`docs/mtp-plan.md`](docs/mtp-plan.md).

## Licença

MIT — veja [`LICENSE`](LICENSE). `kernels/mmq.cu` é derivado do ggml/llama.cpp (MIT); o aviso está em
[`THIRD_PARTY.md`](THIRD_PARTY.md).
