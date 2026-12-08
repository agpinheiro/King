"""Simulacao da regra por confianca com o tamanho do rascunho do DFlash2 (dk) variavel: dk em {3, 5, 7} escolhido por passo,
k em {0} U KS ate dk pela calibracao por slot (1..7). Anda sobre os tracos de coleta (KING_SPEC_COLLECT=1 KING_SPEC_DK=7),
como o sim_conf.py; o rascunho de dk slots e o prefixo do de 7 (o drafter e causal dentro do bloco: convolucao com a linha
anterior e atencao causal), entao o traco de 7 da o de qualquer dk.

Regras de dk (--rules):
- fix3, fix5, fix7: dk fixo (fix3 = a regra do main);
- prev: o proximo dk sai do ultimo rascunho: com a aceitacao calibrada dos slots dele como estimativa dos do proximo (o slot
  alem do ultimo repete o ultimo), dk maximiza valor(best k ate dk) - lam * custo(dk). E a regra do spec.rs;
- orac: o mesmo com a confianca do proprio passo (teto: precisaria rascunhar antes de escolher).

Uso: sim_k6.py META.json TRACO [META TRACO ...] [--v1 5.65] [--cd 1.05,1.30,1.60] [--rules fix3,fix7,prev,orac]
     [--vt curto|fundo] [--loo]  (--loo: prior da calibracao sem o caso simulado)
"""
import argparse, math, sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0])
from sim_conf import load, Lk, best_k, cbin, BUCKETS, KS, KMAX, EDGES  # noqa: E402

CS = 7  # slots com calibracao propria


def vtab(kind, v1):
    # fundo (29k, q4_0) e curto (f16) da Fase 1g; T = 5 e 7 interpolados
    # codigo: 3k-12k, q4_0 (ke-k6, --vcheck nos prompts code-py2k e code-rs10k)
    v = {"fundo": (8.94, 10.75, 12.50, 16.1, 19.34), "curto": (8.01, 9.34, 10.45, 13.2, 15.5),
         "codigo": (8.80, 10.42, 12.09, 15.45, 18.41)}[kind]
    v2, v3, v4, v6, v8 = v
    return [0.0, v1, v2, v3, v4, (v4 + v6) / 2, v6, (v6 + v8) / 2, v8]


def calib(segs, cs=CS):
    t = defaultdict(lambda: [0, 0])
    for s in segs:
        for at, (r, n, c) in s["D"].items():
            for j in range(1, min(r + 1, n) + 1):
                if j > len(c): break
                key = (min(j, cs), cbin(c[j - 1][0]))
                t[key][0] += 1; t[key][1] += j <= r
    return t


def prior_of(tab, w=20.0):
    return {k: (w, w * v[1] / v[0]) for k, v in tab.items() if v[0] >= 30}


def best_lam(acc, V, kmax, lam):
    """(k, valor) que maximiza tokens - lam * V(k + 1), k em {0} U KS ate kmax."""
    best, k, prod, e = 1.0 - lam * V[1], 0, 1.0, 1.0
    for j in range(1, kmax + 1):
        prod *= acc[j]; e += prod
        r = e - lam * V[j + 1]
        if j in KS and r > best: best, k = r, j
    return k, best


def run(seg, V, cdk, rule, prior, opt):
    D, L = seg["D"], seg["L"]
    pos, last = seg["first"], seg["last"]
    toks, ms, steps = 0, 0.0, 0
    st = defaultdict(int)
    lk = Lk()
    pend = []
    cal = {}
    lam = 1.0 / V[1]
    gain, skip = 1.0, 0
    prev_acc = None  # aceitacao calibrada dos slots do ultimo rascunho
    dc = dict(cdk)  # custo online por dk

    def acc_of(conf, n):
        a = [0.0]
        for j in range(1, n + 1):
            key = (min(j, CS), cbin(conf[j - 1][0]))
            t, x = cal.get(key) or prior.get(key) or (2.0, 1.4)
            a.append(x / t)
        return a

    def pick_dk(acc_est):
        if rule.startswith("fix"): return int(rule[3:])
        best, bd = -1e9, 3
        for d in (3, 5, 7):
            a = acc_est[:d + 1] + [acc_est[-1]] * max(0, d + 1 - len(acc_est))
            _, v = best_lam(a, V, d, lam)
            v -= lam * dc[d]
            if v > best + 1e-12: best, bd = v, d
        return bd

    while pos <= last and pos in D:
        keep = []
        for p in pend:
            if p[0] <= pos:
                if p[1] == "L": lk.learn(*p[2])
                else:
                    r, n, c = p[2]
                    for j in range(1, min(r + 1, n) + 1):
                        key = (min(j, CS), cbin(c[j - 1][0]))
                        t, a = cal.get(key) or prior.get(key) or (2.0, 1.4)
                        cal[key] = (t * 0.995 + 1, a * 0.995 + (j <= r))
            else: keep.append(p)
        pend = keep
        r7, n7, conf = D[pos]
        lrec = L.get(pos)
        ld, ln = 0, 0
        if lrec:
            b, n_l, r_l = lrec
            ln = BUCKETS[b]
            pend.append((pos + min(r_l + 1, n_l), "L", (b, n_l, r_l)))
            accl = [0] + [lk.accd[b][j] / lk.tried[b][j] for j in range(1, KMAX + 1)]
            ld, _ = best_k(accl, V, n_l, 0.0)
        src, k, extra, dk = None, 0, 0.0, 0
        if rule == "t1":
            pass
        elif ld and ln >= 6:
            src, k = "L", ld
        else:
            if rule == "orac": dk = pick_dk(acc_of(conf, min(7, len(conf))))
            elif rule.startswith("fix") or prev_acc is None: dk = int(rule[3:]) if rule.startswith("fix") else 3
            else: dk = pick_dk(prev_acc)
            want = gain > 0.75 * lam * dc[dk] or skip >= 8
            dk = max(x for x in KS if x <= max(1, min(dk, len(conf), n7)))
            if want:
                skip = 0
                r = min(r7, dk)
                pend.append((pos + min(r + 1, dk), "D", (r, dk, conf[:dk])))
                extra = dc.get(dk, dc[3])
                acc = acc_of(conf, dk)
                if rule.startswith("ema") and prev_acc is not None:
                    al = float(rule[3:])
                    ext = lambda v, j: v[min(j, len(v) - 1)]
                    prev_acc = [al * ext(acc, j) + (1 - al) * ext(prev_acc, j) for j in range(8)]
                else:
                    prev_acc = acc
                kd, dv = best_lam(acc, V, dk, lam)
                gain = 0.9 * gain + 0.1 * (dv - (1.0 - lam * V[1]))
                if ld:
                    accl = [0] + [lk.accd[lrec[0]][j] / lk.tried[lrec[0]][j] for j in range(1, KMAX + 1)]
                    _, lv = best_lam(accl, V, lrec[1], lam)
                    if lv > dv: kd = 0; src, k = "L", ld
                if src is None and kd > 0: src, k = "D", kd
                st[f"dk{dk}"] += 1
            else:
                skip += 1
                if ld: src, k = "L", ld
        if src == "L": a = min(lrec[2], k)
        elif src == "D": a = min(r7, k)
        else: a, k = 0, 0
        t = V[k + 1] + extra
        ms += t; toks += a + 1; steps += 1
        st[src or "T1"] += 1; st[f"k{k}"] += 1
        if src == "D": st["D_a"] += a; st["D_k"] += k
        lam = 0.98 * lam + 0.02 * ((a + 1) / t)
        pos += a + 1
    return toks, ms, steps, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--v1", type=float, default=None)
    ap.add_argument("--vt", default="fundo")
    ap.add_argument("--cd", default="1.05,1.25,1.55")
    ap.add_argument("--rules", default="t1,fix3,fix5,fix7,prev,orac")
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--win", type=int, default=0, help="janelas de N posicoes agrupadas pela aceitacao dos slots 1-3")
    a = ap.parse_args()
    segs = []
    for m, t in zip(a.files[::2], a.files[1::2]): segs += load(m, t)
    v1 = a.v1 or {"fundo": 5.40, "curto": 4.80, "codigo": 5.37}[a.vt]
    V = vtab(a.vt, v1)
    c = [float(x) for x in a.cd.split(",")]
    cdk = {3: c[0], 5: c[1], 7: c[2]}
    rules = a.rules.split(",")
    print(f"V {['%.2f' % x for x in V[1:]]}  rascunho {cdk}")
    if a.win:
        return windows(segs, V, cdk, a.rules.split(","), a.win)
    print(f"| caso | " + " | ".join(rules) + " |")
    print("|---" * (len(rules) + 1) + "|")
    geo = defaultdict(float)
    nseg = 0
    for s in segs:
        if a.only and not any(o in s["case"] for o in a.only.split(",")): continue
        prior = prior_of(calib([x for x in segs if x["case"].split("/")[0] != s["case"].split("/")[0]] if a.loo else segs))
        row, base = [], None
        for rl in rules:
            tk, ms, n, st = run(s, V, cdk, rl, prior, {})
            tps = 1e3 * tk / ms
            if rl == "fix3": base = tps
            row.append((rl, tps, tk / n, st))
        nseg += 1
        cells = []
        for rl, tps, tpp, st in row:
            x = tps / base if base else 1.0
            geo[rl] += math.log(x)
            dks = "/".join(str(st.get(f"dk{d}", 0)) for d in (3, 5, 7)) if rl in ("prev", "orac") else ""
            cells.append(f"{tps:.1f} ({tpp:.2f}{', ' + dks if dks else ''}) {x:.3f}")
        print(f"| {s['case']} | " + " | ".join(cells) + " |")
    print("| media geometrica x fix3 | " + " | ".join(f"{math.exp(geo[r] / max(1, nseg)):.3f}" for r in rules) + " |")


def windows(segs, V, cdk, rules, w):
    """t/s por regra em janelas de w posicoes, agrupadas pela aceitacao do DFlash2 que a regra do main (fix3) teria na
    janela (aceitos / rascunhados verificados, a taxa que o log do king-server mostra): o ganho em funcao da aceitacao, para extrapolar a sessoes mais previsiveis."""
    prior = prior_of(calib(segs))
    edges = [0.0, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]
    agg = defaultdict(lambda: [0, 0.0, 0])
    for s in segs:
        for f in range(s["first"], s["last"] - w // 2, w):
            sub = dict(s, first=f, last=min(s["last"], f + w - 1))
            # a aceitacao que o log do king-server mostra (aceitos / rascunhados verificados) com a regra do main
            _, _, _, st3 = run(sub, V, cdk, "fix3", prior, {})
            if st3["D_k"] < 30: continue
            acc = st3["D_a"] / st3["D_k"]
            g = max(i for i in range(len(edges) - 1) if acc >= edges[i])
            for rl in rules:
                tk, ms, n, st = run(sub, V, cdk, rl, prior, {})
                agg[(g, rl)][0] += tk; agg[(g, rl)][1] += ms
            agg[(g, "n")][2] += 1
    print("| aceitacao fix3 | janelas | " + " | ".join(rules) + " |")
    print("|---" * (len(rules) + 2) + "|")
    for g in range(len(edges) - 1):
        if not agg[(g, "n")][2]: continue
        base = agg[(g, "fix3")][0] / agg[(g, "fix3")][1]
        print(f"| [{edges[g]:.2f}, {min(1, edges[g + 1]):.2f}) | {agg[(g, 'n')][2]} | " + " | ".join(
            f"{1e3 * agg[(g, r)][0] / agg[(g, r)][1]:.1f} ({agg[(g, r)][0] / agg[(g, r)][1] / base:.3f})" for r in rules) + " |")


if __name__ == "__main__":
    main()
