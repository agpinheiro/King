"""Tabela do A/B do king-server (tools/spec/srv.sh): t/s e tokens/passo por caso, e ids iguais entre os lados.
Uso: ab_report.py logs/conf/ab-old-1 logs/conf/ab-new-1 [...]  (prefixos; le .json e .log)"""
import json, re, sys
from collections import defaultdict

def load(pre):
    js = json.load(open(pre + ".json"))
    lines = [l for l in open(pre + ".log", encoding="utf-8", errors="replace") if l.startswith("especulativo: ") and "verificacoes" in l]
    out = {}
    for r, l in zip(js, lines):
        def st(name):
            m = re.search(name + r" (\d+) passos(?:, (\d+) rascunhados, (\d+) aceitos)?", l)
            return [int(x) if x else 0 for x in m.groups()] if m else [0, 0, 0]
        lk, df = st("lookup"), st("dflash2")
        t1 = int(re.search(r"T=1 (\d+) passos", l).group(1))
        steps = lk[0] + df[0] + t1
        out[r["case"]] = dict(tps=r["tps"], n=r["n"], ids=r["ids"], tpp=r["n"] / max(1, steps), df=df, lk=lk, t1=t1)
    return out

runs = [(p, load(p)) for p in sys.argv[1:]]
sides = defaultdict(list)
for p, d in runs: sides["new" if "new" in p.split("/")[-1] else "old"].append(d)
cases = list(runs[0][1])
print(f"| caso | antes t/s | depois t/s | x | antes tok/passo | depois tok/passo | DFlash2 depois (passos, aceitos/rascunhados) | ids iguais |")
print("|---|---|---|---|---|---|---|---|")
for c in cases:
    o = [d[c] for d in sides["old"] if c in d]; n = [d[c] for d in sides["new"] if c in d]
    mo = sum(x["tps"] for x in o) / len(o); mn = sum(x["tps"] for x in n) / len(n)
    po = sum(x["tpp"] for x in o) / len(o); pn = sum(x["tpp"] for x in n) / len(n)
    same = all(x["ids"] == o[0]["ids"] for x in o + n)
    df = n[0]["df"]
    print(f"| {c} | {' / '.join('%.1f' % x['tps'] for x in o)} | {' / '.join('%.1f' % x['tps'] for x in n)} | {mn / mo:.3f} | {po:.2f} | {pn:.2f} | {df[0]}, {df[2]}/{df[1]} | {same} |")
