"""Gera os fluxos de tokens do estudo de aceitacao do DFlash2 (docs/dflash2-aceitacao.md) pelo king-server (so stdlib).

Copia de tools/lookup/gen.py (branch ke-lookup), com as mesmas tarefas de codigo e prompts, mais duas de prosa e o modo
T = 1. Uso: python tools/dflash/gen.py PORTA SAIDA [modo ...]
  modos: greedy_off greedy_on samp_off samp_on t1_off t1_on (padrao: todos)
  samp = T 0,6 / top-p 0,95 / top-k 20 / min-p 0 (a recomendacao da Qwen); t1 = T 1, sem corte nenhum
Cada tarefa vira SAIDA/<tarefa>-<modo>.json com, por turno, prompt_ids e ids (gerados). As probabilidades do alvo nao
vem daqui: o dflash_dump refaz o forward e o tools/dflash/accept.py tira a distribuicao dos estados.

O material sao arquivos do proprio repo, lidos de `git show main:<caminho>` (o estado de main, nao o da worktree).
"""
import http.client
import json
import os
import re
import subprocess
import sys
import time

PORT = int(sys.argv[1])
OUT = sys.argv[2]
MODES = sys.argv[3:] or ["greedy_off", "greedy_on", "samp_off", "samp_on", "t1_off", "t1_on"]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# recomendacao da Qwen para codigo com raciocinio; min_p 0 (o padrao do servidor e 0,05)
SAMP = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 1234}
T1 = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "seed": 1234}
# limite de tokens por resposta: o bastante para 1-2k+ de codigo, sem estourar o disco dos estados
MAXTOK = {False: 3000, True: 4000}


def src(path):
    return subprocess.run(["git", "show", f"main:{path}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def post(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    d = r.read()
    assert r.status == 200, (r.status, d[:500])
    return json.loads(d)


def fence(path, text):
    return f"`{path}`:\n\n```rust\n{text}```"


def numbered(text, offset=1):
    """Como o Read do Claude Code: numero da linha, tab, linha."""
    return "".join(f"{i:6}\t{l}\n" for i, l in enumerate(text.splitlines(), offset))


def tool(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
TOOLS = [
    tool("Read", "Reads a file from the local filesystem. Returns the lines in cat -n format.",
         {"file_path": {**S, "description": "absolute path"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["file_path"]),
    tool("Edit", "Performs exact string replacement in a file. old_string must be unique in the file. Read the file first.",
         {"file_path": S, "old_string": S, "new_string": S, "replace_all": {"type": "boolean"}}, ["file_path", "old_string", "new_string"]),
    tool("Write", "Writes a file to the local filesystem, overwriting it.", {"file_path": S, "content": S}, ["file_path", "content"]),
    tool("Grep", "Searches file contents with a regex. Returns path:line:text.", {"pattern": S, "path": S}, ["pattern"]),
    tool("Bash", "Executes a shell command and returns its output.", {"command": S, "description": S}, ["command"]),
]
AGENT_SYS = ("You are an interactive CLI coding agent working in the repository at E:/DEV/King (a Rust + CUDA LLM inference "
             "runner). Use the tools to read and change files; prefer Edit for targeted changes and keep diffs minimal. "
             "Read a file before editing it. Run the tests after changing code. Be concise in prose. The user writes Portuguese.")


def tasks():
    # sem `<|...|>` no texto: o servidor tokeniza o prompt com os tokens especiais, e um `<|im_start|>` literal dentro de um
    # arquivo vira o token de controle, que o modelo nao consegue reproduzir num old_string
    quant, hp, gg, gdn = (src("crates/king-quant/src/lib.rs"), src("crates/king-gguf/src/hparams.rs"),
                          src("crates/king-gguf/src/lib.rs"), src("crates/king-model/src/gdn.rs"))
    t = {}
    # (a) modificar uma funcao e devolver o arquivo inteiro
    t["a_arquivo"] = [{"role": "user", "content": fence("crates/king-quant/src/lib.rs", quant) +
        "\n\nAdicione suporte ao tipo Q4_0 (id 2 do ggml: blocos de 32 valores, um f16 `d` seguido de 16 bytes; o valor j e "
        "`(q - 8) * d`, com os nibbles baixos nas posicoes 0..16 e os altos em 16..32) em `GgmlType`, `block_size`, "
        "`type_size`, `dequant_row` e `dot_row`. Devolva o arquivo inteiro atualizado num unico bloco de codigo, sem omitir nada."}]
    # (b) edicao pontual no estilo do Claude Code: o arquivo veio de um Read e as mudancas saem em chamadas de Edit
    t["b_edit"] = [
        {"role": "system", "content": AGENT_SYS},
        {"role": "user", "content": "Em crates/king-gguf/src/lib.rs: (1) troque o `Error(String)` por um enum com variantes "
            "para arquivo truncado, magic/versao invalidos, tipo de valor desconhecido e shard ausente, mantendo o `err!`; "
            "(2) de ao `Gguf` um metodo `tensor_names()` que devolva um iterador; (3) faca `Cur::take` dizer no erro quantos "
            "bytes faltam; e (4) documente os metodos de `Value`. Use uma chamada de Edit por mudanca."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "Read",
            "arguments": json.dumps({"file_path": "E:/DEV/King/crates/king-gguf/src/lib.rs"})}}]},
        {"role": "tool", "tool_call_id": "c0", "content": numbered(gg)},
    ]
    # (c) modulo novo a partir de especificacao, sem material para copiar
    t["c_novo"] = [{"role": "user", "content":
        "Escreva um modulo Rust novo, `crates/king-server/src/prefix_cache.rs`, so com std: um cache LRU de retratos de estado "
        "indexado por sequencias de tokens (`Vec<u32>`). Requisitos: `insert(tokens, snapshot, bytes)`; `longest_prefix(&[u32])` "
        "devolve o retrato cujo `tokens` e o maior prefixo do pedido; capacidade em bytes com despejo do menos usado; uma trie "
        "para a busca; `Snapshot` generico. Inclua documentacao e testes unitarios (prefixo vazio, empate, despejo, "
        "reinsercao). Responda so com o arquivo."}]
    # (d) explicar e revisar codigo em prosa
    t["d_explica"] = [{"role": "user", "content": fence("crates/king-model/src/gdn.rs", gdn) +
        "\n\nExplique em detalhes o que este arquivo faz, funcao por funcao, e depois faca uma revisao de codigo: bugs "
        "possiveis, casos de borda, clareza e desempenho. Responda em portugues."}]
    # (f) refatoracao com renomes pelo arquivo todo
    t["f_renomeia"] = [{"role": "user", "content": fence("crates/king-gguf/src/hparams.rs", hp) +
        "\n\nRefatore renomeando: `Qwen4Hparams` -> `ModelHparams`, `Src` -> `MetaReader`, `len_is` -> `check_len`, os campos "
        "`n_embd` -> `hidden_size`, `n_head` -> `num_heads`, `n_head_kv` -> `num_kv_heads`, e a variavel `s` -> `meta`. Troque "
        "o prefixo literal \"qwen4exp.\" das chaves por uma constante `ARCH` usada com `format!`. Devolva o arquivo inteiro."}]
    # (g, h) prosa, para contraste: ensaio e conversa
    t["g_prosa"] = [{"role": "user", "content": "Escreva um ensaio de umas 1500 palavras sobre a navegacao portuguesa no "
        "seculo XV: a escola de Sagres (e o que dela e mito), a caravela, o cabo Bojador, a volta do mar, Bartolomeu Dias e "
        "o que tudo isso mudou na economia europeia. Em portugues, com titulo e secoes."}]
    t["h_chat"] = [{"role": "user", "content": "Vou passar 10 dias no Japao em abril com orcamento moderado, comecando e "
        "terminando em Toquio. Gosto de comida, templos e caminhadas, nao gosto de multidao. Monte um roteiro dia a dia, com "
        "deslocamentos, onde dormir, o que comer e quanto deve custar, e me diga o que evitar na epoca das cerejeiras."}]
    return t


# (e) agente com varios turnos: Read/Grep/Edit de verdade num sistema de arquivos virtual com o estado de main, Bash
# com saida enlatada
AGENT_TASK = [
    "O `Stopper` em crates/king-server/src/sample.rs precisa de um metodo `reset` que limpe o que ficou segurado, e de um "
    "teste que cubra uma string de parada que chega quebrada em tres pushes. Implemente e rode os testes.",
    "Agora faca `penalty_ids` devolver um iterador em vez de `Vec<u32>` se isso nao complicar quem chama; senao explique por "
    "que nao. Rode os testes de novo.",
]


class Vfs:
    def __init__(self):
        self.f = {}

    def path(self, p):
        p = p.replace("\\", "/")
        for pre in ("E:/DEV/King/", "E:/DEV/QwenRunner/"):
            if p.startswith(pre):
                p = p[len(pre):]
        return p

    def get(self, p):
        p = self.path(p)
        if p not in self.f:
            try:
                self.f[p] = src(p)
            except subprocess.CalledProcessError:
                return None
        return self.f[p]

    def run(self, name, a):
        if name == "Read":
            t = self.get(a.get("file_path", ""))
            if t is None:
                return "Error: file does not exist."
            off = int(a.get("offset") or 1)
            lines = t.splitlines()[off - 1:]
            if a.get("limit"):
                lines = lines[:int(a["limit"])]
            return numbered("\n".join(lines), off)
        if name == "Edit":
            p, t = self.path(a.get("file_path", "")), self.get(a.get("file_path", ""))
            o, n = a.get("old_string", ""), a.get("new_string", "")
            if t is None:
                return "Error: file does not exist."
            c = t.count(o) if o else 0
            if c == 0:
                return "Error: old_string not found in file."
            if c > 1 and not a.get("replace_all"):
                return f"Error: old_string matches {c} times; add context or set replace_all."
            self.f[p] = t.replace(o, n) if a.get("replace_all") else t.replace(o, n, 1)
            return f"The file {a['file_path']} has been updated successfully."
        if name == "Write":
            self.f[self.path(a.get("file_path", ""))] = a.get("content", "")
            return f"File created successfully at: {a.get('file_path')}"
        if name == "Grep":
            try:
                rx = re.compile(a.get("pattern", ""))
            except re.error as e:
                return f"Error: {e}"
            base = self.path(a.get("path") or "")
            files = subprocess.run(["git", "ls-tree", "-r", "--name-only", "main"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
            out = []
            for f in files:
                if f.startswith(base) and f.endswith((".rs", ".md", ".toml", ".cu", ".cuh", ".py", ".sh")):
                    for i, l in enumerate((self.get(f) or "").splitlines(), 1):
                        if rx.search(l):
                            out.append(f"{f}:{i}:{l}")
            return "\n".join(out[:60]) or "No matches found"
        if name == "Bash":
            cmd = a.get("command", "")
            if "test" in cmd:
                n = sum(len(re.findall(r"#\[test\]", t)) for p, t in self.f.items() if p.endswith(".rs")) or 12
                return (f"   Compiling king-server v0.1.0 (E:\\DEV\\King\\crates\\king-server)\n    Finished `release` profile [optimized] "
                        f"target(s) in 41.37s\n     Running unittests src\\main.rs\n\nrunning {n} tests\n" +
                        "".join(f"test sample::tests::t{i} ... ok\n" for i in range(min(n, 8))) +
                        f"\ntest result: ok. {n} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.21s\n")
            if "build" in cmd or "clippy" in cmd:
                return "    Finished `release` profile [optimized] target(s) in 38.02s"
            return "Error: this sandbox only runs cargo commands; use Read and Grep to inspect files."
        return f"Error: unknown tool {name}"


def agent(base, msgs, asks, max_turns=24):
    """Laco de agente: gera, executa as ferramentas pedidas no Vfs e devolve o resultado, ate um turno sem ferramenta; depois
    o proximo pedido de `asks`. `msgs` ja pode trazer um Read feito (b_edit)."""
    vfs, msgs, turns = Vfs(), list(msgs), []
    for ask in asks:
        if ask:
            msgs.append({"role": "user", "content": ask})
        for _ in range(max_turns):
            r = post({**base, "messages": msgs, "tools": TOOLS})
            k, m = r["king"], r["choices"][0]["message"]
            turns.append({k2: k[k2] for k2 in ("prompt_ids", "ids", "probs", "text") if k2 in k} | {"finish": r["choices"][0]["finish_reason"]})
            a = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                a["reasoning_content"] = m["reasoning_content"]
            calls = m.get("tool_calls") or []
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
            if not calls:
                break
            for c in calls:
                try:
                    args = json.loads(c["function"]["arguments"])
                except json.JSONDecodeError:
                    args = {}
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": vfs.run(c["function"]["name"], args)})
    return turns


def main():
    os.makedirs(OUT, exist_ok=True)
    ts = tasks()
    for mode in MODES:
        think = mode.endswith("_on")
        samp = SAMP if mode.startswith("samp") else T1 if mode.startswith("t1") else {"temperature": 0}
        base = {"king_debug": True, "max_tokens": MAXTOK[think], "reasoning_effort": "high" if think else "off", **samp}
        for name in list(ts) + ["e_agente"]:
            path = os.path.join(OUT, f"{name}-{mode}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            if name == "e_agente":
                turns = agent({**base, "max_tokens": 3000}, [{"role": "system", "content": AGENT_SYS}], AGENT_TASK)
            elif name == "b_edit":
                turns = agent({**base, "max_tokens": 3000}, ts[name], [None])
            else:
                r = post({**base, "messages": ts[name]})
                k = r["king"]
                turns = [{k2: k[k2] for k2 in ("prompt_ids", "ids", "probs", "text") if k2 in k} | {"finish": r["choices"][0]["finish_reason"]}]
            meta = {"task": name, "mode": mode, "thinking": think, "params": {x: base[x] for x in ("temperature", "top_p", "top_k", "min_p", "seed") if x in base}}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta | {"turns": turns}, f)
            g = sum(len(t["ids"]) for t in turns)
            print(f"{name}-{mode}: {len(turns)} turnos, prompt {len(turns[-1]['prompt_ids'])}, gerados {g}, {time.time() - t0:.0f} s", flush=True)


main()
