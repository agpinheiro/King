"""Tabela final: categoria x (T=1 curto, T=1 29k, m=8 curto, m=8 29k), us por lancamento, e o custo marginal (m=8 menos T=1).
uso: nsys_table.py plain-summary.json dflash2-summary.json [m=8]"""
import json, sys
P, D = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); M = sys.argv[3] if len(sys.argv) > 3 else "8"
cols = [("T=1 curto", P["new"]["1"]), ("T=1 29k", P["deep-new"]["1"]), (f"m={M} curto", D["new"][M]), (f"m={M} 29k", D["deep-new"][M])]
cs = sorted({c for _, x in cols for c in x["cats"]}, key=lambda c: -cols[3][1]["cats"].get(c, [0])[0])
print("| categoria | kernels (T=1 / m) | " + " | ".join(n for n, _ in cols) + " | marginal curto | marginal 29k |\n|---|---|" + "---|" * (len(cols) + 2))
g = lambda x, c: x["cats"].get(c, [0, 0])
for c in cs:
    v = [g(x, c)[0] for _, x in cols]
    print(f"| {c} | {g(cols[0][1], c)[1]:.0f} / {g(cols[2][1], c)[1]:.0f} | " + " | ".join(f"{t:.0f}" for t in v) + f" | {v[2]-v[0]:+.0f} | {v[3]-v[1]:+.0f} |")
tot = [sum(a[0] for a in x["cats"].values()) for _, x in cols]; nk = [sum(a[1] for a in x["cats"].values()) for _, x in cols]
print(f"| **total (soma dos kernels)** | {nk[0]:.0f} / {nk[2]:.0f} | " + " | ".join(f"**{t:.0f}**" for t in tot) + f" | {tot[2]-tot[0]:+.0f} | {tot[3]-tot[1]:+.0f} |")
