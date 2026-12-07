"""Estimativa: quanto o lookup ganharia se o contexto tambem tivesse os blocos `cat -n` do Read sem o prefixo de linha.

Uso: python tools/lookup/catn.py [DIR=logs/lookup] [VOCAB=E:/DEV/King/golden/tok/vocab.json]   (precisa do modulo `regex`)
Roda o adaptX do sim.py (escopo prompt+gerados, custo piso) nos fluxos sem raciocinio de b_edit e e_agente, com e sem
uma copia sem prefixo (retokenizada por um BPE em Python igual ao king-tok, conferido contra os ids gravados) posta
antes do prompt. E um teto: o rascunho cruzaria a fronteira de linha sem custo de retokenizacao no laco.
Resultado em docs/lookup-aceitacao.md, secao 11."""
import glob, json, os, re, sys
import regex
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DIR = ARGS[0] if ARGS else "logs/lookup"
VOCAB = ARGS[1] if len(ARGS) > 1 else "E:/DEV/King/golden/tok/vocab.json"
sys.argv = [sys.argv[0], DIR]
import types
sim = types.ModuleType("sim")
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim.py"), encoding="utf-8").read()
exec(_src[:_src.rindex('if "--k" in sys.argv:')], sim.__dict__)

V = json.load(open(VOCAB, encoding="utf-8"))
TOKS = V["tokenizer.ggml.tokens"]; TYPES = V["tokenizer.ggml.token_type"]
IDS = {t: i for i, t in enumerate(TOKS)}
RANK = {}
for r, m in enumerate(V["tokenizer.ggml.merges"]):
    a, b = m.split(" ", 1)
    RANK.setdefault((a, b), r)
PRE = regex.compile(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
bs = list(range(0x21, 0x7f)) + list(range(0xa1, 0xad)) + list(range(0xae, 0x100))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
B2C = {b: chr(c) for b, c in zip(bs, cs)}; C2B = {chr(c): b for b, c in zip(bs, cs)}
CACHE = {}

def bpe(w):
    if w in IDS: return [IDS[w]]
    if w in CACHE: return CACHE[w]
    s = list(w)
    while len(s) > 1:
        best = min(((RANK.get((s[i], s[i + 1]), 1 << 30), i) for i in range(len(s) - 1)))
        if best[0] == 1 << 30: break
        i = best[1]; s[i:i + 2] = [s[i] + s[i + 1]]
    out = [IDS[x] for x in s if x in IDS]
    CACHE[w] = out
    return out

def enc(text):
    out = []
    for m in PRE.finditer(text):
        out += bpe("".join(B2C[b] for b in m.group().encode()))
    return out

def dec(ids):
    b = bytearray()
    for i in ids:
        b += TOKS[i].encode() if TYPES[i] != 1 else bytes(C2B.get(c, 32) for c in TOKS[i])
    return b.decode("utf-8", errors="replace")

LINE = re.compile(r"^ *\d+\t", re.M)
SEP = IDS["<|endoftext|>"]

def stripped_runs(P):
    t = dec(P); out = []
    for m in re.finditer(r"(?:^ *\d+\t.*\n?)+", t, re.M):
        out += [SEP] + enc(LINE.sub("", m.group()))
    return out

pol = ("adaptX", None, 1)
for task in ("b_edit", "e_agente"):
    for f in sorted(glob.glob(os.path.join(DIR, f"{task}-*_off.json"))):
        d = json.load(open(f, encoding="utf-8"))
        res = {}
        for tag in ("base", "catn"):
            tot = {"steps": 0, "toks": 0, "ms": 0.0, "base_ms": 0.0}
            for tr in d["turns"]:
                P, G = tr["prompt_ids"], tr["ids"]
                if len(G) < 2: continue
                if tag == "catn": P = stripped_runs(P) + P
                st = sim.run_policy(sim.precompute(P, G), "tudo", pol, sim.V, len(G))
                for k in tot: tot[k] += st[k]
            res[tag] = tot
        b, c = res["base"], res["catn"]
        print(f"{os.path.basename(f):28} tok/passo {b['toks']/b['steps']:.2f} -> {c['toks']/c['steps']:.2f}   x {b['base_ms']/b['ms']:.3f} -> {c['base_ms']/c['ms']:.3f}  ({b['toks']} tokens)")
