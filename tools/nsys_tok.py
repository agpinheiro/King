"""Quebra um token (graph, --cuda-graph-trace=node) por classe de kernel a partir do .sqlite do nsys.
uso: python tools/nsys_tok.py logs/f4a-prof.sqlite [tokens_a_media=10]"""
import sqlite3, sys, collections
import os
SPLIT = os.environ.get('SPLIT') == '1'
db = sqlite3.connect(sys.argv[1]); n_avg = int(sys.argv[2]) if len(sys.argv) > 2 else 10
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, shortName, gridX*gridY*gridZ, graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
memcpy = db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
ks = [(s, e, names[n], g) for s, e, n, g, _ in rows]
# fronteira de token = kernel argmax_f32
idx = [i for i, k in enumerate(ks) if k[2] == "argmax_mb"]
toks = [(idx[j - 1] + 1, idx[j]) for j in range(1, len(idx))]
toks = toks[-n_avg:]
cls = collections.defaultdict(lambda: [0.0, 0])
span = busy = 0.0
for a, b in toks:
    seg = ks[a:b + 1]
    span += seg[-1][1] - seg[0][0]
    for s, e, nm, g in seg:
        k = f"{nm} g{g}" if nm.startswith("gemv_fast") and not SPLIT else nm
        k = nm + (f" g{g}" if nm.startswith("gemv_fast") else "") if SPLIT else nm
        cls[k][0] += e - s; cls[k][1] += 1; busy += e - s
n = len(toks)
print(f"tokens medidos {n}; por token: span {span/n/1e3:.0f} us, soma dos kernels {busy/n/1e3:.0f} us, vazio (dependencia/lancamento) {(span-busy)/n/1e3:.0f} us")
print(f"{'kernel':28} {'us/tok':>8} {'n/tok':>6} {'us/launch':>10}")
for nm, (t, c) in sorted(cls.items(), key=lambda x: -x[1][0]):
    print(f"{nm:28} {t/n/1e3:8.1f} {c/n:6.1f} {t/c/1e3:10.1f}")
