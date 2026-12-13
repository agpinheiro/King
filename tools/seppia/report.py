"""Tabela do docs/seppia-estudo.md §2 a partir de logs/seppia-cmp/{seppia-plain,seppia-dflash2}.log e
{king-plain,king-spec}.json. Rodada do seppia = gerados / (1 + aceitos por rodada); ms/rodada inclui o rascunho."""
import json, re

D = "logs/seppia-cmp"
CASES = ["new", "edit", "rust", "chat", "deep-new", "deep-explain", "deep-edit"]


def perf(f):
    out = []
    for l in open(f, encoding="utf-8", errors="replace"):
        m = re.search(r"generated=(\d+) accept=([\d.]+)/rnd prefill=([\d.]+)s decode=([\d.]+)s", l)
        if m: out.append(tuple(float(x) for x in m.groups()))
    return out[1:]  # sem o warmup


sp, sd = perf(f"{D}/seppia-plain.log"), perf(f"{D}/seppia-dflash2.log")
kp, ks = json.load(open(f"{D}/king-plain.json"))[1:], json.load(open(f"{D}/king-spec.json"))[1:]
print("| prompt | seppia T=1 | King T=1 | seppia DFlash2 | King especulativo | seppia tokens/rodada | seppia ms/rodada | rodada / T=1 |")
print("|---|---|---|---|---|---|---|---|")
for i, c in enumerate(CASES):
    g, a, _, d = sd[i]
    t1 = sp[i][0] / sp[i][3]
    ms = d / (g / (1 + a)) * 1000
    print(f"| {c} | {t1:.1f} | {kp[i]['king_tps']:.1f} | {g / d:.1f} | {ks[i]['king_tps']:.1f} | {1 + a:.2f} | {ms:.2f} | {ms * t1 / 1000:.2f} |")
for name, p in (("seppia", sp),):
    print(name, "prefill 29k:", [round(29115 / p[i][2]) for i in (4, 5, 6)], "t/s")
