"""Tempo por kernel da verificacao fora do S6 (QR_VPATH=1) a partir de um .sqlite do nsys (`nsys export -t sqlite`).
Uso: python tools/v1_nsys.py trace.sqlite [N_TOP]
Corta no primeiro kernel v1_* (o loop de verificacao do --vcheck e a ultima coisa do processo) e divide pelo numero de
lancamentos (v1_head_in e um por lancamento). Imprime por nome: chamadas/lancamento, us/lancamento, us/chamada."""
import sqlite3, sys, collections

db = sqlite3.connect(sys.argv[1])
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rows = db.execute("select s.value, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName order by k.start").fetchall()
cut = next(i for i, r in enumerate(rows) if r[0].startswith("v1_"))
rows = rows[cut:]
n = sum(1 for r in rows if r[0] == "v1_head_in")
agg = collections.defaultdict(lambda: [0, 0])
for name, a, b in rows:
    agg[name][0] += 1
    agg[name][1] += b - a
tot = sum(v[1] for v in agg.values())
span = rows[-1][2] - rows[0][1]
print(f"{n} lancamentos; soma dos kernels {tot / n / 1e3:.0f} us/lancamento; relogio (inicio do 1o ao fim do ultimo) {span / n / 1e3:.0f} us/lancamento; kernels/lancamento {len(rows) / n:.0f}")
for name, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:top]:
    print(f"{t / n / 1e3:9.0f} us  {c / n:6.1f} x  {t / c / 1e3:8.1f} us/chamada  {name[:90]}")
