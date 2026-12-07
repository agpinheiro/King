# Draft por lookup em codigo: quanto aceita e quanto renderia (2026-12-06, branch `ke-lookup`)

Pergunta: com rascunho tirado do proprio contexto (prompt lookup / n-gramas, sem modelo de draft), quantos tokens por
passo de verify o Qwen4-35B-A3B aceitaria em trabalho de codigo realista, e isso paga a fase 1 do `mtp-plan.md`?

Resposta curta:
- **Em codigo sem raciocinio, ~1,4x no piso** (1,3x com +0,4 ms por coluna).
- **Com raciocinio ligado, ~1,3x no piso** (1,2x com +0,4).
- O ganho vem quase todo das respostas que copiam o contexto: arquivo inteiro reescrito 2,1-3,0x, renomeacao
  1,5-2,0x, Edit no estilo Claude Code 1,3-1,7x.
- Texto novo e raciocinio ficam em 1,0-1,1x.
- **Vale comecar a fase 1 se o verify chegar a T = 6.** Com T <= 3 sobram 1,15-1,25x.
- Politica de k adaptativa: so rascunha em casamento de 2+ tokens e escolhe k pela aceitacao aprendida.

Tudo aqui e simulacao sobre fluxos reais do King. Nenhum verify de T colunas foi rodado, e os custos sao os V(T) da
fase 0b.

## 1. Metodo

### Fluxos

O `king-server` desta branch (`main` + dump opcional de probabilidades) gerou 36 fluxos: 6 tarefas x 6 modos, com
`--ctx 32768`. Os modos:

| modo | amostragem | raciocinio |
|---|---|---|
| `greedy_off` / `greedy_on` | greedy | desligado (`reasoning_effort: off`, prompt termina em `<think></think>`) / `high` |
| `samp_off` / `samp_on` | temp 0,6, top-p 0,95, top-k 20, min-p 0, semente 1234 | off / high |
| `samp2_off` / `samp2_on` | idem, semente 99 | off / high |

Limites de `max_tokens`:
- 4000 sem raciocinio, 16000 com ele;
- 3000 por turno nas tarefas de agente.

Cada fluxo guarda, por turno, os ids do prompt renderizado, os ids gerados e, nos modos amostrados, a distribuicao
cortada (top-k/top-p, renormalizada) de onde cada token saiu.

O dump fica atras de `KING_DUMP_PROBS=1`. Ele forca o sorteio no host e devolve `debug.probs`. Desligado, o caminho
padrao nao muda.

### Simulacao (`tools/lookup/sim.py`)

**Fonte do rascunho.** No passo t o contexto e prompt + gerados[:t]. A simulacao procura o maior sufixo do contexto
(ate 32 tokens) que ja apareceu antes, pega a ocorrencia mais recente e propoe os ate k <= 7 tokens que a seguiam.

**Escopo da busca.**
- "prompt": so ocorrencias dentro do prompt.
- "tudo": prompt + gerados.

**Verify.** O verify tem T = 1 + k colunas. Aceita o maior prefixo do rascunho igual ao fluxo e mais 1 token, o do
proprio verify. O primeiro token sai do prefill, entao os passos comecam em t = 1.

**Custo por passo.** Tres tabelas, todas com T = 1 = 4,75 ms (o passo greedy de hoje) como base:

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| piso (fase 0b, contexto curto) | 4,75 | 7,75 | 8,48 | 9,08 | *9,78* | 10,47 | *11,17* | *11,86* |
| +0,4 ms por coluna extra | 4,75 | 8,15 | 9,28 | 10,28 | *11,38* | 12,47 | *13,57* | *14,66* |
| fundo (fase 0b, prompt de 7809) | 5,66 | 8,65 | 8,66 | 9,09 | *9,68* | 10,27 | *10,86* | *11,45* |

- Em italico: T = 5 interpolado, e T = 7 e 8 extrapolados com a inclinacao entre 4 e 6.
- A tabela "fundo" usa o proprio T = 1 dela (5,66 ms) como base. O x dela nao se compara com os 4,75 do `main`.

**Saidas.** "x" e o tempo do fluxo a 4,75 ms/token dividido pelo tempo simulado. "t/s" e tokens / tempo simulado. A
base do `main` e 210,5 t/s.

**Exatidao.**
- **Greedy: exato.** O argmax do verify e o proprio fluxo gravado, entao a simulacao reproduz token a token o que o
  verify faria. O unico erro e o de V(T).
- **Sampling, acoplamento (MC): exato em lei.** O verify especulativo com rascunho deterministico aceita d com
  probabilidade p(d) e, senao, sorteia do residuo. Isso tem a mesma lei que sortear x ~ p e aceitar se x == d. Por
  isso, simular o lookup sobre o fluxo amostrado e uma amostra exata de Monte Carlo do sistema real. Ha um fluxo por
  semente; foram 2 sementes.
- **Sampling, soma de produtos de prefixo (aproximada).** E sum_j prod_{i<=j} p(d_i), com as probabilidades
  gravadas. Ela usa p ao longo do caminho amostrado, que difere do caminho do rascunho depois do primeiro token
  rejeitado. Por isso e aproximada. Na pratica bate com o MC dentro de 0,1 token (secao 5).

### Politicas

- **fixo k=K n>=N:** rascunha K tokens (ou o que houver) quando o casamento tem N+ tokens.
- **adapt:**
  - aprende online e causalmente, por balde de tamanho do casamento (1, 2, 3, 4-5, 6-8, 9-15, 16+) e por posicao j
    do rascunho, a aceitacao condicional P(aceita j | aceitou j-1). O prior e 0,7 com peso 2.
  - em cada passo escolhe o k que maximiza (1 + sum_j prod p_j) / V(k+1), contra 1 / V(1), que e nao rascunhar.
  - o estado zera a cada turno, o que e conservador.
- **adaptX:** o adapt com duas correcoes.
  - Esquecimento: as contagens do balde sao multiplicadas por 0,97 a cada passo com rascunho.
  - Sonda: depois de 16 casamentos sem rascunho no mesmo balde, rascunha k = 2 para reavaliar.

  Sem isso o adapt trava: um balde que comeca mal (o raciocinio repete frases e erra) para de rascunhar e nunca mais
  atualiza a estimativa. Foi o que derrubou `f_renomeia samp_on` com +0,4 para 1,06x; o adaptX da 1,38x.
- **adaptM:** k em {1, 2, 3, 5}, ou seja, so os T medidos na fase 0b (2, 3, 4, 6).
- **adapt3:** k em {1, 2}, ou seja, T <= 3 (o NC <= 3 do plano da fase 1).
- **oraculo:** sabe quantos tokens vao ser aceitos e so rascunha quando compensa. E um teto, nao uma politica.

## 2. Cargas

Todo o material e do proprio repo (`git show main:<arquivo>`). As tarefas de agente rodam um loop de verdade com as
ferramentas Read, Edit, Write, Grep e Bash, no formato de tool call do Qwen.
- Read, Grep, Edit e Write operam sobre um sistema de arquivos virtual com o conteudo do `main`.
- O Bash so responde a `cargo test/build/clippy`, com saida enlatada.

| tarefa | o que pede | turnos | prompt (ultimo turno) | gerados |
|---|---|---|---|---|
| a_arquivo | adicionar Q4_0 a `king-quant/src/lib.rs` e devolver o arquivo inteiro | 1 | 3,9k | 3,9-5,9k |
| b_edit | 4 mudancas em `king-gguf/src/lib.rs` via Edit no estilo Claude Code (system de agente, Read previo em `cat -n`) | 12-24 | 16-28k | 1,5-7,0k |
| c_novo | modulo novo (`prefix_cache.rs`, LRU com trie) a partir de uma especificacao | 1 | 0,2k | 4-16k |
| d_explica | explicar e revisar `gdn.rs` em prosa (portugues) | 1 | 4,9k | 4-16k |
| e_agente | multi-turno sobre `king-server/src/sample.rs` (`Stopper::reset` + teste, depois `penalty_ids` como iterador) | 10-48 | 13-24k | 1,3-5,6k |
| f_renomeia | renomear campos de `hparams.rs` e introduzir a const `ARCH`, arquivo inteiro | 1 | 2,7k | 2,5-4,2k |

Observacoes sobre as cargas:
- Com raciocinio, `c_novo` e `d_explica` batem nos 16k tokens ainda raciocinando, em 4 dos 6 fluxos com raciocinio
  dessas duas tarefas.
- As trajetorias de agente variam muito entre execucoes. `e_agente` fez 10 turnos no greedy e 48 numa semente. Isso
  muda o ganho mais do que a amostragem em si (secao 3).

## 3. Resultado por tarefa

A tabela usa a politica adaptX n>=2 com escopo prompt+gerados. "fixo sint." e o melhor fixo **sintonizado na propria
tarefa**, que e otimista. O oraculo e no piso.

| tarefa | modo | passos c/ rasc. | aceitos/passo | aceitos/passo c/ rasc. | tok/fwd | t/s piso | t/s +0,4 | x piso | x +0,4 | x fundo | fixo sint. (piso) | oraculo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_arquivo | greedy_off | 99% | 6,32 | 6,36 | 7,32 | 629 | 509 | **2,99x** | 2,42x | 3,68x | k=7 n>=3: 2,99x | 3,10x |
| a_arquivo | greedy_on | 46% | 2,48 | 5,39 | 3,48 | 448 | 395 | **2,13x** | 1,87x | 2,45x | k=7 n>=6: 2,17x | 2,41x |
| a_arquivo | samp_off | 96% | 6,07 | 6,32 | 7,07 | 620 | 505 | **2,94x** | 2,40x | 3,62x | 2,94x | 3,09x |
| a_arquivo | samp_on | 39% | 1,96 | 5,08 | 2,96 | 410 | 364 | **1,95x** | 1,73x | 2,18x | 1,95x | 2,24x |
| a_arquivo | samp2_on | 52% | 2,81 | 5,39 | 3,81 | 469 | 407 | **2,23x** | 1,93x | 2,59x | 2,23x | 2,50x |
| b_edit | greedy_off | 47% | 1,18 | 2,48 | 2,16 | 298 | 261 | **1,42x** | 1,24x | 1,62x | k=5 n>=3: 1,46x | 1,85x |
| b_edit | greedy_on | 26% | 0,64 | 2,48 | 1,64 | 267 | 245 | **1,27x** | 1,16x | 1,40x | 1,28x | 1,61x |
| b_edit | samp_off | 51% | 1,44 | 2,80 | 2,43 | 321 | 276 | **1,53x** | 1,31x | 1,72x | 1,55x | 1,96x |
| b_edit | samp2_off | 67% | 2,05 | 3,04 | 3,02 | 363 | 298 | **1,72x** | 1,42x | 1,99x | 1,72x | 2,14x |
| b_edit | samp_on | 30% | 0,90 | 3,02 | 1,89 | 294 | 263 | **1,40x** | 1,25x | 1,55x | 1,40x | 1,74x |
| b_edit | samp2_on | 26% | 0,73 | 2,74 | 1,72 | 278 | 254 | **1,32x** | 1,21x | 1,44x | 1,31x | 1,63x |
| c_novo | greedy_off | 18% | 0,25 | 1,35 | 1,25 | 225 | 216 | **1,07x** | 1,03x | 1,15x | 1,07x | 1,40x |
| c_novo | greedy_on | 21% | 0,37 | 1,79 | 1,37 | 238 | 225 | **1,13x** | 1,07x | 1,22x | 1,13x | 1,45x |
| c_novo | samp_off / samp_on | 12% / 15% | 0,15 / 0,23 | - | 1,15 / 1,23 | 218 / 225 | 213 / 218 | **1,03x / 1,07x** | 1,01x / 1,04x | - | - | 1,30x / 1,34x |
| d_explica | greedy_off | 14% | 0,23 | 1,68 | 1,23 | 228 | 221 | **1,08x** | 1,05x | 1,16x | 1,09x | 1,34x |
| d_explica | greedy_on | 15% | 0,22 | 1,46 | 1,22 | 224 | 216 | **1,06x** | 1,02x | 1,13x | 1,06x | 1,33x |
| d_explica | samp_off / samp_on | 9% / 7% | 0,15 / 0,08 | - | 1,15 / 1,08 | 220 / 213 | 217 / 210 | **1,05x / 1,01x** | 1,03x / 1,00x | - | - | 1,28x / 1,22x |
| e_agente | greedy_off | 29% | 0,60 | 2,08 | 1,59 | 254 | 240 | **1,20x** | 1,14x | 1,30x | k=5 n>=3: 1,22x | 1,53x |
| e_agente | greedy_on | 22% | 0,40 | 1,88 | 1,40 | 240 | 226 | **1,14x** | 1,07x | 1,23x | 1,15x | 1,42x |
| e_agente | samp_off | 64% | 2,18 | 3,43 | 3,16 | 376 | 317 | **1,78x** | 1,51x | 2,09x | 1,81x | 2,24x |
| e_agente | samp2_off | 45% | 1,51 | 3,33 | 2,48 | 340 | 297 | **1,62x** | 1,41x | 1,81x | 1,66x | 1,99x |
| e_agente | samp_on / samp2_on | 19% / 15% | 0,33 / 0,26 | - | 1,33 / 1,26 | 232 / 230 | 222 / 223 | **1,10x / 1,09x** | 1,06x | - | - | 1,36x / 1,30x |
| f_renomeia | greedy_off | 82% | 3,09 | 3,76 | 4,09 | 419 | 352 | **1,99x** | 1,67x | 2,41x | k=7 n>=1: 1,99x | 2,51x |
| f_renomeia | greedy_on | 44% | 1,48 | 3,36 | 2,48 | 343 | 307 | **1,63x** | 1,46x | 1,92x | 1,61x | 2,06x |
| f_renomeia | samp_off | 81% | 3,05 | 3,75 | 4,05 | 417 | 356 | **1,98x** | 1,69x | 2,40x | 1,93x | 2,47x |
| f_renomeia | samp_on | 34% | 1,17 | 3,40 | 2,17 | 322 | 291 | **1,53x** | 1,38x | 1,75x | 1,52x | 1,91x |

Leitura da tabela:
- **Melhor variante por carga.** O adaptX empata com o melhor fixo sintonizado em cada tarefa, a 0,0-0,04x dele, sem
  sintonia nenhuma. Os fixos que ganham sao todos k = 5-7 com n >= 3.
- **Quanto do teto se pega.** O oraculo mostra quanto ainda se deixa na mesa. Em copia pesada o adaptX ja pega quase
  tudo: a 2,99 de 3,10. Em texto novo pega pouco: c 1,07 de 1,40.
- **Variancia de trajetoria.** `e_agente` vai de 1,20x (greedy, 10 turnos) a 1,78x (semente 1234, 48 turnos). A
  trajetoria longa le e reedita mais coisas que ja estao no contexto. Nao e efeito da temperatura: `b_edit` e
  `f_renomeia` mudam pouco entre greedy e amostrado.

## 4. Uma politica so, todas as tarefas

**Mistura com o mesmo numero de tokens por tarefa**, como media harmonica de x sobre as 6 tarefas. As colunas
`s`/`s2` sao as duas sementes:

| politica | custo | greedy_off | greedy_on | samp_off | samp_on | samp2_off | samp2_on |
|---|---|---|---|---|---|---|---|
| **adaptX n>=2** | piso | **1,42x** | **1,31x** | **1,51x** | **1,27x** | **1,49x** | **1,28x** |
| adaptX n>=2 | +0,4 | 1,30x | 1,22x | 1,37x | 1,20x | 1,35x | 1,20x |
| adaptX n>=2 | fundo | 1,58x | 1,44x | 1,68x | 1,38x | 1,65x | 1,39x |
| adapt n>=2 | piso | 1,41x | 1,30x | 1,51x | 1,26x | 1,49x | 1,26x |
| adapt n>=2 | +0,4 | 1,30x | 1,20x | 1,36x | 1,14x | 1,35x | 1,19x |
| adaptM n>=2 (T <= 6) | piso | 1,39x | 1,27x | 1,47x | 1,24x | 1,46x | 1,24x |
| adaptM n>=2 (T <= 6) | +0,4 | 1,28x | 1,19x | 1,33x | 1,13x | 1,32x | 1,18x |
| adapt3 n>=2 (T <= 3) | piso | 1,23x | 1,17x | 1,27x | 1,14x | 1,26x | 1,15x |
| adapt3 n>=2 (T <= 3) | +0,4 | 1,16x | 1,12x | 1,20x | 1,08x | 1,18x | 1,11x |
| fixo k=7 n>=4 | piso | 1,40x | 1,30x | 1,49x | 1,26x | 1,46x | 1,26x |
| fixo k=7 n>=4 | +0,4 | 1,27x | 1,19x | 1,34x | 1,16x | 1,32x | 1,16x |
| fixo k=5 n>=4 | +0,4 | 1,27x | 1,20x | 1,34x | 1,18x | 1,32x | 1,18x |
| fixo k=3 n>=2 | piso | 1,30x | 1,21x | 1,35x | 1,16x | 1,34x | 1,17x |
| fixo k=1 n>=1 | piso | 1,00x | 0,95x | 1,02x | 0,93x | 1,02x | 0,93x |
| oraculo | piso | 1,78x | 1,63x | 1,86x | 1,56x | 1,83x | 1,56x |
| oraculo | +0,4 | 1,63x | 1,52x | 1,69x | 1,46x | 1,67x | 1,46x |

**Soma dos tokens de cada modo** (adaptX n>=2, prompt+gerados). Aqui os modos com raciocinio pesam mais, porque os
16k de raciocinio de c e d dominam a soma:

| modo | custo | passos c/ rascunho | aceitos/passo | aceitos/passo c/ rascunho | tok/fwd | t/s | x |
|---|---|---|---|---|---|---|---|
| greedy_off | piso / +0,4 | 30% / 23% | 0,91 / 0,74 | 3,01 / 3,28 | 1,91 / 1,74 | 298 / 274 | 1,42x / 1,30x |
| greedy_on | piso / +0,4 | 21% / 16% | 0,47 / 0,36 | 2,24 / 2,30 | 1,47 / 1,36 | 253 / 238 | 1,20x / 1,13x |
| samp_off | piso / +0,4 | 32% / 29% | 1,07 / 0,94 | 3,38 / 3,22 | 2,06 / 1,94 | 315 / 286 | 1,49x / 1,36x |
| samp_on | piso / +0,4 | 16% / 13% | 0,38 / 0,32 | 2,37 / 2,43 | 1,38 / 1,32 | 248 / 236 | 1,18x / 1,12x |

Leitura das duas tabelas:
- **Escopo.** Buscar tambem nos tokens gerados ajuda: adapt n>=2 piso, greedy_off da 1,41x contra 1,35x so no prompt.
  O codigo que o modelo acabou de escrever se repete (nomes, assinaturas, a segunda metade de um bloco).
- **k fixo pequeno perde.** Rascunhar sempre 1 token (k=1 n>=1) fica em 0,89-1,02x. A verificacao a T = 2 custa
  7,75 ms contra 4,75, e casamento de 1 token acerta pouco. O lucro esta em rascunhar pouco e longo.
- **T ate 6 e quase tudo.**
  - adaptM, que vai ate T = 6, fica a 0,02-0,04x do adapt completo, que vai ate T = 8.
  - adapt3, ate T = 3, perde 0,15-0,25x.
  - T = 7 e 8 sao extrapolados, entao o pouco que eles somam e incerto.

## 5. Sampling (temp 0,6 / top-p 0,95 / top-k 20)

A tabela usa fixo k=7 n>=2, prompt+gerados, e conta so os passos com rascunho. As colunas de aceitos sao o MC (exato)
e a soma de produtos de prefixo (aproximada):

| tarefa | modo | passos c/ rasc. | 1o token aceito | aceitos/passo (MC) | soma de produtos |
|---|---|---|---|---|---|
| a_arquivo | samp_off / samp2_off | 529 / 520 | 0,95 / 0,97 | 6,35 / 6,48 | 6,34 / 6,48 |
| a_arquivo | samp_on / samp2_on | 1048 / 745 | 0,72 / 0,80 | 4,01 / 4,78 | 4,00 / 4,76 |
| b_edit | samp_off / samp2_off | 606 / 312 | 0,68 / 0,79 | 3,01 / 3,48 | 2,99 / 3,33 |
| b_edit | samp_on / samp2_on | 1480 / 1288 | 0,60 / 0,58 | 2,59 / 2,30 | 2,57 / 2,28 |
| c_novo | samp_* | 1051-4655 | 0,42-0,46 | 1,05-1,36 | 1,04-1,35 |
| d_explica | samp_* | 975-5183 | 0,36-0,45 | 0,75-1,19 | 0,74-1,18 |
| e_agente | samp_off / samp2_off | 1014 / 562 | 0,78 / 0,72 | 3,95 / 3,62 | 3,92 / 3,52 |
| e_agente | samp_on / samp2_on | 729 / 611 | 0,46 / 0,45 | 1,51 / 1,34 | 1,44 / 1,32 |
| f_renomeia | samp_off / samp2_off | 471 / 536 | 0,83 / 0,79 | 4,06 / 3,64 | 4,06 / 3,64 |
| f_renomeia | samp_on / samp2_on | 810 / 672 | 0,70 / 0,71 | 3,17 / 3,22 | 3,16 / 3,22 |

O que a tabela mostra:
- **As duas estimativas concordam.** MC e produtos de prefixo ficam a 0,0-0,15 token um do outro, e a aproximacao
  sempre sai um pouco abaixo. Para planejar, qualquer uma serve. O numero de referencia e o MC.
- **Sem raciocinio, temp 0,6 quase nao custa aceitacao.** Em copia, o token copiado tem p ~ 1:
  - `a_arquivo` aceita o 1o token em 95% dos passos amostrados, contra ~99% no greedy;
  - os x de `*_off` amostrado ficam iguais ou acima dos do greedy (secao 3).
- **Com raciocinio, a queda vem do raciocinio.** O raciocinio e onde o lookup rascunha e erra (secao 6).
- **Por que a amostragem nao derruba a aceitacao.** Com top-k 20 e top-p 0,95, a p do token do contexto e alta
  justamente nos trechos em que ha casamento longo.

## 6. Raciocinio x resposta

Ganho de cada trecho nos fluxos com raciocinio (adapt n>=2, piso):

| tarefa | raciocinio: tok/fwd, x | resposta: tok/fwd, x |
|---|---|---|
| a_arquivo | 1,13-1,26, 1,00-1,15x | 4,64-4,90, **2,49-2,62x** |
| b_edit | 1,13-1,30, 1,02-1,10x | 2,30-3,01, **1,53-1,83x** |
| c_novo | 1,07-1,22, 1,04-1,10x | 1,13-1,39, 1,05-1,18x |
| d_explica | 1,06-1,12, 1,01-1,04x | 1,06-1,22, 1,01-1,11x |
| e_agente | 1,05-1,13, 0,98-0,99x | 1,53-1,68, 1,21-1,28x |
| f_renomeia | 1,10-1,43, 1,01-1,17x | 2,46-2,87, **1,67-1,80x** |

- **O raciocinio quase nao rende.** Ele e texto novo: 1,0-1,17x.
- **A resposta rende o mesmo com ou sem raciocinio.** Depois do `</think>` o ganho e o mesmo dos modos `_off`.
- **O modo com raciocinio e mais lento em media so pela proporcao.** Ele gasta mais tokens onde o lookup nao ajuda.

## 7. Aceitacao minima para 1,3x e 1,5x

A tabela da quantos tokens por passo (aceitos + 1) e preciso tirar, **em todo passo**, verificando com T colunas:

| T | V piso | 1,3x piso | 1,5x piso | V +0,4 | 1,3x +0,4 | 1,5x +0,4 |
|---|---|---|---|---|---|---|
| 2 | 7,75 | 2,12 (impossivel, maximo 2) | 2,45 (impossivel) | 8,15 | 2,23 (impossivel) | 2,57 (impossivel) |
| 3 | 8,48 | 2,32 | 2,68 | 9,28 | 2,54 | 2,93 |
| 4 | 9,08 | 2,49 | 2,87 | 10,28 | 2,81 | 3,25 |
| 5 | 9,78 | 2,68 | 3,09 | 11,38 | 3,11 | 3,59 |
| 6 | 10,47 | 2,87 | 3,31 | 12,47 | 3,41 | 3,94 |
| 7 | 11,16 | 3,06 | 3,53 | 13,56 | 3,71 | 4,28 |
| 8 | 11,86 | 3,25 | 3,75 | 14,66 | 4,01 | 4,63 |

Para quem tem um custo diferente de V(T):
- a conta geral e x = 4,75 x tok/fwd / (ms medio por passo);
- a fracao de passos sem rascunho custa 4,75 ms e rende 1 token.

O que a tabela diz:
- **T = 2 sozinho nao chega a 1,3x em nenhum caso.**
- **Em media o lookup nao atinge esses numeros; ele ganha por ser seletivo.**
  - Em media rende 2,2-3,4 tokens por passo com rascunho.
  - Rascunha em so 15-30% dos passos, e nos demais o passo custa os 4,75 de hoje.
  - Os 1,3-1,5x da mistura saem de ~3-6 tokens nos passos com casamento longo, que usam T = 6-8.
- **Comparacao com o DFlash2 do plano anterior.**
  - Aquela projecao supunha aceitacao media de 3,57 tokens por passo **em todo passo**: 1,66x no piso e 1,40x com
    +0,4 em T = 6.
  - O lookup fica abaixo disso na media: 1,42x no piso e 1,30x com +0,4, sem raciocinio.
  - Em compensacao nao tem modelo de draft, VRAM nem custo de rascunho.

## 8. Recomendacao

### 8.1 Vale comecar a fase 1 para codigo? Sim, mas com T ate 6, e como entrega do lookup

**Numeros projetados para uma mistura de codigo.**

| | t/s piso | t/s +0,4 | x piso | x +0,4 |
|---|---|---|---|---|
| `main` de hoje | 210 | 210 | 1,00x | 1,00x |
| sem raciocinio | 300-318 | 274-288 | ~1,42-1,51x | ~1,30-1,37x |
| com raciocinio | 267-276 | 253-257 | ~1,27-1,31x | ~1,20-1,22x |

**Por tipo de turno.** Cada linha da o x no piso e, entre parenteses, o x com +0,4:

| turno | x piso (x +0,4) |
|---|---|
| reescrita de arquivo inteiro | 2,1-3,0x (1,7-2,4x) |
| renomeacao | 1,5-2,0x (1,4-1,7x) |
| Edit / tool calls | 1,3-1,7x (1,2-1,4x) |
| agente multi-turno | 1,1-1,8x |
| codigo novo, prosa e raciocinio | 1,0-1,1x |

**Com contexto fundo** a vantagem cresce, porque o T = 1 fica mais caro e as colunas extras, nao:
- 1,58-1,68x sem raciocinio;
- 1,38-1,44x com ele.

**Por que vale.**
- O trabalho do usuario e Claude Code: Edit, Read, reescrita, tool calls. E justamente a carga em que o lookup rende.
- Nao ha modelo de draft, VRAM extra, treino nem dependencia do QEngine.
- O rascunho custa microssegundos na CPU.
- O verify de T colunas e o mesmo que um drafter melhor usaria depois. A fase 1 nao se perde se o lookup for
  substituido.

**Condicoes.**
1. **O verify precisa ir ate T = 6.**
   - Com NC <= 3 (adapt3) a mistura cai para 1,14-1,27x no piso e 1,08-1,20x com +0,4. Isso nao paga 12-17 dias de
     fases 1-4.
   - Os T que importam sao 2, 3, 4 e 6, os mesmos ja medidos na fase 0b.
   - T = 8 soma 0,02-0,04x, e o custo dele ainda e extrapolado.
2. **O custo real tem que ficar perto do piso.**
   - Com +0,4 ms por coluna o ganho sem raciocinio fica em 1,30-1,37x, perto do limite de compensar.
   - O rollback do GDN nos tokens rejeitados nao esta em V(T). O estado da regra delta precisa voltar ao ultimo token
     aceito, por checkpoint por coluna ou recomputacao. Ele entra direto no custo dos passos com rascunho, que sao 15-30%
     dos passos.
3. **Se o portao da fase 1 for "1,3x com +0,4 na mistura", o lookup passa raspando sem raciocinio e nao passa com
   raciocinio.** O caso forte e o de copia, em que ele passa com folga.

### 8.2 Politica de k

**adaptX n>=2**, escopo prompt + gerados. Os parametros:

| parametro | valor |
|---|---|
| baldes de tamanho do casamento | 1, 2, 3, 4-5, 6-8, 9-15, 16+ |
| aceitacao condicional por posicao do rascunho | contadas por balde, prior 0,7 com peso 2 |
| esquecimento | 0,97 por passo com rascunho no balde |
| sonda | k = 2 depois de 16 casamentos sem rascunho no balde |
| escolha de k | o que maximiza (1 + sum_j prod p_j) / V(k+1) contra 1 / V(1), com V(T) medido no proprio King |
| ocorrencia | a mais recente, com sufixo de ate 32 tokens |

Por que essa:
- **Nunca perde de verdade.** O pior caso e 0,99x, em `d_explica samp2_on` com +0,4: quando nao ha casamento bom ela
  nao rascunha.
- **Aproveita o casamento longo.** Nele vai sozinha para k = 5-7.
- **O estado deve persistir entre turnos da mesma conversa.** Na simulacao ele zerava, o que foi conservador.

**Alternativa simples, se a adaptativa atrasar: fixo k=5 ou k=7 com n>=4.**
- Fica a 0,01-0,03x do adaptX, tanto no piso quanto com +0,4.
- Exige T = 6 ou 8 sempre que rascunha.
- Nunca usar k pequeno com n >= 1.

## 9. Ressalvas

- **V(T) e um piso.** Na fase 0b, HC, nucleo do GDN, nucleo da atencao, PLE e cabeca rodaram com uma coluna so. O
  "+0,4" e a estimativa realista, e mesmo ele nao inclui o rollback do GDN. V(5) e interpolado; V(7) e V(8) sao
  extrapolados.
- **Contexto curto.**
  - Os prompts vao ate 28k tokens, com `--ctx 32768`.
  - Em contexto longo de agente (100k+) o casamento acha mais material: o historico inteiro de Reads e Edits.
  - Nesse regime a tabela "fundo" e a mais proxima, e ela da mais ganho. E provavel que os numeros aqui subestimem o
    caso de sessao longa.
- **Trajetoria de agente.**
  - Um fluxo por modo e semente; `b_edit` e `e_agente` variam de 1,2x a 1,8x conforme a trajetoria.
  - Os 24 turnos de `b_edit` sao o limite do loop, nao o fim da tarefa. O agente explora com Read e Grep antes de
    editar.
- **Raciocinio cortado.** `c_novo` e `d_explica` com raciocinio param nos 16k tokens. Isso pesa a soma por modo
  (secao 4, segunda tabela), mas nao a mistura com o mesmo numero de tokens por tarefa.
- **Sampling.** Ha uma amostra MC por fluxo, em 2 sementes. As duas sementes dao mistura de 1,51 e 1,49x (off) e de
  1,27 e 1,28x (on).
- **Achado lateral: token especial dentro de conteudo.**
  - O `king-server` tokeniza o prompt renderizado com `parse_special = true`.
  - Um `<|im_start|>` literal dentro de um arquivo ou resultado de ferramenta vira token de controle. O modelo nao
    consegue reproduzi-lo num `old_string`, e o Edit falha.
  - Aconteceu com `king-tok/src/lib.rs`. A carga b passou a usar `king-gguf/src/lib.rs`.
  - Vale tratar no servidor: tokenizar o conteudo das mensagens sem especiais e so o template com especiais.
  - Corrigido depois (`Tokenizer::encode_prompt`): o texto das mensagens e sempre texto; sem especial no conteudo os
    ids sao os de antes.

## 10. Reproducao

Gerar os fluxos (sobe o servidor desta worktree, que precisa de ~22 GiB livres, grava em `logs/lookup/` e derruba o
servidor no fim):

```sh
cargo build --release --workspace --all-targets
KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/lookup/run.sh \
    greedy_off greedy_on samp_off samp_on samp2_off samp2_on
```

Simular. So usa a stdlib e leva ~2,5 min. As tabelas saem em markdown e o resumo bruto em `logs/lookup/sim.json`:

```sh
python tools/lookup/sim.py logs/lookup > logs/lookup/sim.md
```

Arquivos:
- `tools/lookup/gen.py`: cargas, loop de agente e VFS.
- `tools/lookup/run.sh`: sobe o servidor e gera os fluxos.
- `tools/lookup/sim.py`: simulacao.
- `tools/lookup/opp.py` e `tools/lookup/catn.py`: oportunidade de copia com transformacao (secao 11).
- `crates/king-server`: `KING_DUMP_PROBS=1` e `sample::last_dist`.
- Dados brutos em `logs/lookup/`, ignorado pelo git:
  - `<tarefa>-<modo>.json`;
  - `sim.md` e `sim.json`;
  - `server.log` e `lookup-run*.log`;
  - em `antigos/`, rodadas anteriores com limites menores, descartadas.

## 11. Copy-JSON: sem oportunidade no formato do Qwen4 (2026-12-07, branch `ke-cjson`)

A ideia veio do llamAmpere (`docs/llamampere-estudo.md`, §4.2). Quando a geracao esta dentro de uma string JSON de
tool call, o lookup desfaria o escape do sufixo, procuraria o texto cru no contexto e refaria o escape da continuacao.
**Nao implementado: no King nao ha o que copiar.**

**Por que nao ha.** O formato de tool call do Qwen4 e XML com valor cru, nos dois sentidos:
- **na geracao:** `<parameter=new_string>\n<codigo cru>\n</parameter>`;
- **no historico:** `render_args` (`king-server/src/api.rs`) e `format_chat` (`king-tok/src/chat.rs`) poem argumento
  string cru. Vale para OpenAI (`arguments` como string JSON) e para Anthropic (`input`).

So argumento nao-string (array, objeto) vira `tojson`: o `todos` de um TodoWrite, por exemplo. Ele sai no mesmo formato
no historico e na geracao, entao o lookup atual ja casa. E o que o template oficial do GGUF faz
(`golden/tok/chat_template.jinja`: `arg_value if arg_value is string else arg_value | tojson`). O `old_string`/`new_string`/`content` de Edit e Write, que e onde
estaria o ganho, nunca passa por escape.

**Medido** (`tools/lookup/opp.py`): os 36 fluxos da secao 2, incluindo os 12 de agente (`b_edit`, `e_agente`, 10-48
turnos, Read/Edit/Write/Grep/Bash). O texto gerado foi dividido em janelas de 24 caracteres, e cada janela classificada
contra o contexto (prompt decodificado + o que o turno ja gerou):

| regiao | chars | cru | so com JSON desescapado (inverso) | so com JSON escapado (direto) | so sem o `cat -n` | novo |
|---|---|---|---|---|---|---|
| valores de `<parameter=...>` | 46.344 | 59,5 % | **0,0 %** | **0,0 %** | 4,6 % | 35,9 % |
| resto da resposta | 561.312 | 17,6 % | 0,0 % | 0,0 % | 0,2 % | 82,2 % |

- Nenhum valor de parametro gerado e JSON, e nenhum tem sequencia de escape.
- O caso inverso (arquivo escapado no contexto, copiado cru) so aparece se um resultado de ferramenta ou o usuario
  trouxer codigo dentro de JSON. Exemplos: resposta de MCP em JSON, `.ipynb` cru, um corpo de requisicao colado. Nos
  fluxos ele e zero.
- O llamAmpere liga o copy-JSON no `qwen4exp` por padrao, mas pelo template ele so dispararia nesses casos.

**A transformacao que existe de fato e o `cat -n` do Read.** O Read entrega `     N\t<linha>`, e o `old_string` sai sem
o prefixo. Por isso o lookup quebra em toda fronteira de linha. O teto do ganho foi medido com `tools/lookup/catn.py`:
uma copia retokenizada dos blocos `cat -n` sem prefixo, posta antes do prompt, com o adaptX do `sim.py` (custo piso,
greedy e sampling sem raciocinio).

| fluxo | tok/passo | x |
|---|---|---|
| b_edit greedy_off | 2,16 -> 2,29 | 1,38 -> 1,43 |
| b_edit samp_off | 2,44 -> 2,55 | 1,49 -> 1,53 |
| b_edit samp2_off | 3,09 -> 3,09 | 1,67 -> 1,67 |
| e_agente greedy_off | 1,62 -> 1,65 | 1,18 -> 1,21 |
| e_agente samp_off | 3,20 -> 3,32 | 1,74 -> 1,80 |
| e_agente samp2_off | 2,53 -> 2,55 | 1,58 -> 1,59 |

- O ganho fica em +0 a +4 %, e e um teto: ignora o custo de retokenizar no laco.
- Motivo: o lookup ja recasa 1-2 tokens depois de cada quebra de linha. O que se perde e so o passo da fronteira.
- Nao paga a complexidade agora. Se um dia pagar (sessoes longas, Edits grandes), o lugar e o mesmo: uma fonte a mais no
  `Lookup`, com o indice de uma copia transformada do contexto.
