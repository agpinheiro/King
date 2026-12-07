"""Oportunidade de copia com transformacao (copy-JSON e outras) nos fluxos de tools/lookup/gen.py (so stdlib).

Uso: python tools/lookup/opp.py [DIR=logs/lookup] [VOCAB=E:/DEV/King/golden/tok/vocab.json]

Para cada turno, decodifica o prompt (vocab do GGUF exportado em golden/tok/vocab.json) e classifica o texto gerado em
janelas de W caracteres contra o contexto (prompt + o que o turno ja gerou):
- cru: a janela aparece como esta (o lookup por tokens ja tem chance);
- json-inverso: so aparece no contexto desescapado (contexto com a string JSON escapada, geracao crua);
- json-direto: so aparece no contexto escapado (geracao dentro de uma string JSON, contexto cru);
- cat-n: so aparece no contexto sem o prefixo `     N\t` de linha do Read do Claude Code;
- novo: nenhuma das anteriores.
Separa o texto gerado (`text` do turno: a resposta, sem o raciocinio) em valores de <parameter=...> de tool call e resto.
"""
import glob
import json
import os
import re
import sys

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DIR = ARGS[0] if ARGS else "logs/lookup"
VOCAB = ARGS[1] if len(ARGS) > 1 else "E:/DEV/King/golden/tok/vocab.json"
W = 24


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def esc(s):
    return json.dumps(s, ensure_ascii=False)[1:-1]


def unesc(s):
    if "\\" not in s:
        return s
    return s.replace("\\\\", "\x00").replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\/", "/").replace("\x00", "\\")


CATN = re.compile(r"^ *\d+\t", re.M)


class Idx:
    def __init__(self):
        self.s = {k: set() for k in ("cru", "json-inverso", "json-direto", "cat-n")}

    def add(self, t):
        forms = {"cru": t, "json-inverso": unesc(t) if "\\" in t else "", "json-direto": esc(t) if any(c in t for c in '\n"\\\t') else "",
                 "cat-n": CATN.sub("", t) if "\t" in t else ""}
        for k, x in forms.items():
            S = self.s[k]
            for i in range(0, len(x) - W + 1):
                S.add(hash(x[i:i + W]))

    def cls(self, w):
        h = hash(w)
        for k, S in self.s.items():
            if h in S:
                return k
        return "novo"


def regions(s):
    """(tipo, texto) do texto gerado: param (valor de <parameter=..>) e resto."""
    out, i = [], 0
    pat = re.compile(r"<parameter=\w+>\n(.*?)\n</parameter>", re.S)
    for m in pat.finditer(s):
        out.append(("resto", s[i:m.start()]))
        out.append(("param", m.group(1)))
        i = m.end()
    out.append(("resto", s[i:]))
    return out


def main():
    v = json.load(open(VOCAB, encoding="utf-8"))
    toks, bd = v["tokenizer.ggml.tokens"], byte_decoder()
    types = v["tokenizer.ggml.token_type"]

    def dec(ids):
        b = bytearray()
        for i in ids:
            t = toks[i]
            if types[i] != 1:  # controle/especial: texto literal
                b += t.encode()
            else:
                b += bytes(bd.get(c, 32) for c in t)
        return b.decode("utf-8", errors="replace")

    KINDS = ("cru", "json-inverso", "json-direto", "cat-n", "novo")
    tot = {}
    for f in sorted(glob.glob(os.path.join(DIR, "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        task = d.get("task")
        if not task or not d.get("turns"):
            continue
        for t in d["turns"]:
            ix = Idx()
            ix.add(dec(t["prompt_ids"]))
            for kind, txt in regions(t["text"]):
                c = tot.setdefault((task, kind), dict.fromkeys(KINDS, 0))
                for i in range(0, len(txt) - W + 1, W):
                    c[ix.cls(txt[i:i + W])] += W
                ix.add(txt)
    print(f"| tarefa | regiao | chars | " + " | ".join(KINDS) + " |")
    print("|---|---|---|" + "---|" * len(KINDS))
    agg = {}
    for (task, kind), c in sorted(tot.items()):
        n = sum(c.values())
        if n == 0:
            continue
        a = agg.setdefault(kind, dict.fromkeys(KINDS, 0))
        for k in KINDS:
            a[k] += c[k]
        print(f"| {task} | {kind} | {n} | " + " | ".join(f"{100 * c[k] / n:.1f} %" for k in KINDS) + " |")
    for kind, c in agg.items():
        n = sum(c.values())
        print(f"| **todas** | {kind} | {n} | " + " | ".join(f"{100 * c[k] / n:.1f} %" for k in KINDS) + " |")


main()
