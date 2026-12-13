"""Vazio entre kernels dentro dos grafos de verificacao (largura m) e nos de cada rodada. uso: nsys_gaps.py TRACE.sqlite CASO_INI_S CASO_FIM_S [m=8]
(janela em segundos desde o inicio do trace, so para escolher o pedido; veja o cabecalho de nsys_rounds.py)."""
import collections, sqlite3, sys
db = sqlite3.connect(sys.argv[1]); t0, t1, M = float(sys.argv[2]) * 1e9, float(sys.argv[3]) * 1e9, int(sys.argv[4]) if len(sys.argv) > 4 else 8
q = lambda s: db.execute(s).fetchall()
nm = dict(q("select id,value from StringIds"))
base = q("select min(start) from CUPTI_ACTIVITY_KIND_KERNEL")[0][0]
L = collections.defaultdict(list)
for g, c, s, e, n, gx in q("select graphId,correlationId,start,end,shortName,gridX from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null order by start"):
    L[(g, c)].append((s, e, nm[n], gx))
gaps = []; cnt = 0; nodes = 0
for l in L.values():
    hp = [x for x in l if x[2].startswith("hc_post_combine")]
    if len(hp) < 80 or hp[0][3] // 4 != M or not (t0 <= l[0][0] - base <= t1): continue
    cnt += 1; nodes = len(l)
    for a, b in zip(l, l[1:]): gaps.append(((b[0] - a[1]) / 1e3, a[2], b[2]))
n = cnt
print(f"{cnt} lancamentos de m={M} ({nodes} nos). por lancamento: {len(gaps)/n:.0f} transicoes")
tot = sum(max(g[0], 0) for g in gaps) / n
print(f"vazio positivo total {tot:.0f} us/lancamento; sobreposicao (negativo, PDL) {sum(min(g[0],0) for g in gaps)/n:.0f} us/lancamento")
for lo, hi in ((-9e9, 0), (0, .5), (.5, 1.5), (1.5, 5), (5, 1e9)):
    s = [g for g in gaps if lo <= g[0] < hi]
    print(f"  [{lo:>5},{hi:>5}) us: {len(s)/n:6.1f} por lancamento, {sum(g[0] for g in s)/n:7.1f} us")
big = collections.Counter(); bt = collections.defaultdict(float)
for g in gaps:
    if g[0] >= 1.5: big[(g[1], g[2])] += 1; bt[(g[1], g[2])] += g[0]
print("transicoes com vazio >= 1,5 us (por lancamento, us):")
for k, v in big.most_common(8): print(f"  {v/n:5.1f}  {bt[k]/n:6.1f}  {k[0][:38]} -> {k[1][:38]}")
