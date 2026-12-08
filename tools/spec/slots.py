"""Aceitacao do DFlash2 por slot (1..7) e calibracao P(aceita j | aceitou j - 1, p1_j) num traco de coleta
(KING_SPEC_COLLECT=1 KING_SPEC_DK=7: todo slot resolvido contra o token que de fato saiu).

Uso: slots.py META.json TRACO [META2.json TRACO2 ...] [--by caso|tudo]
"""
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
from sim_conf import load, EDGES, cbin  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
by_case = "--tudo" not in sys.argv
segs = []
for m, t in zip(args[::2], args[1::2]): segs += load(m, t)

groups = defaultdict(list)
for s in segs: groups[s["case"] if by_case else "tudo"].append(s)
groups["tudo"] = segs if by_case else groups["tudo"]


def stats(ss):
    tried, acc = [0] * 8, [0] * 8
    cal = defaultdict(lambda: [0, 0])
    al = []
    for s in ss:
        for at, (r, n, c) in s["D"].items():
            al.append(min(r, n))
            for j in range(1, min(r + 1, n) + 1):
                tried[j] += 1; acc[j] += j <= r
                if j <= len(c): k = (j, cbin(c[j - 1][0])); cal[k][0] += 1; cal[k][1] += j <= r
    return tried, acc, cal, al


print("| caso | ancoras | " + " | ".join(f"P({j}\\|{j - 1})" for j in range(1, 8)) + " | P(r>=3) | P(r>=5) | P(r=7) |")
print("|---" * 11 + "|")
for g, ss in groups.items():
    tr, ac, cal, al = stats(ss)
    n = len(al)
    ge = lambda x: sum(1 for a in al if a >= x) / max(1, n)
    print(f"| {g} | {n} | " + " | ".join(f"{ac[j] / max(1, tr[j]):.2f}" for j in range(1, 8)) + f" | {ge(3):.2f} | {ge(5):.2f} | {ge(7):.2f} |")

print("\nCalibracao (todos): P(aceita j | j-1, p1) por balde, (tentados)")
_, _, cal, _ = stats(segs)
print("| slot | " + " | ".join(f"[{EDGES[i]:.2f},{EDGES[i + 1]:.2f})" for i in range(len(EDGES) - 1)) + " |")
print("|---" * (len(EDGES)) + "|")
for j in range(1, 8):
    print(f"| {j} | " + " | ".join((f"{cal[(j, i)][1] / cal[(j, i)][0]:.2f} ({cal[(j, i)][0]})" if cal[(j, i)][0] else "-") for i in range(len(EDGES) - 1)) + " |")
