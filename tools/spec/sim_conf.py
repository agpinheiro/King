"""Simulacao offline da politica especulativa sobre tracos do King (KING_SPEC_COLLECT=1, KING_SPEC_TRACE).

O traco tem, para TODA posicao (o coletor rascunha sem verificar), o rascunho do DFlash2 (7 slots) resolvido contra os
tokens emitidos (`r` = quantos bateram) e a confianca por slot (p1 = softmax dos 16 maiores logits crus, margem), e o do
lookup quando ele casa (balde, tamanho, r). Como os tokens emitidos nao dependem de k (greedy; no amostrado o RNG anda
por token emitido), qualquer politica pode ser andada sobre o mesmo traco: um passo em `at` com k rascunhos aceita
min(r, k) e o proximo passo e em at + min(r, k) + 1.

Uso: sim_conf.py logs/conf/collect.json logs/conf/trace.txt [--v1 5.65] [--cd 1.6]
"""
import argparse, json, math, sys
from collections import defaultdict

KS = [1, 2, 3, 5, 7]
KMAX = 7
BUCKETS = [1, 2, 3, 4, 6, 9, 16]


def k_fit(k): return max([x for x in KS if x <= k] or [0])


def cost_table(v1, v2=8.97, v3=10.75, v4=12.51, v6=16.17, v8=19.37):
    return [0.0, v1, v2, v3, v4, (v4 + v6) / 2, v6, (v6 + v8) / 2, v8]


def load(meta_path, trace_path):
    """Segmentos por pedido: {case, D: {at: (r, n, conf[(p1, m)])}, L: {at: (b, n, r)}, first, last}."""
    meta = json.load(open(meta_path))
    raw = open(trace_path, "rb").read()
    segs = []
    for m in meta:
        a, b = m["trace"]
        D, L = {}, {}
        for line in raw[a:b].decode().splitlines():
            f = line.split()
            if not f: continue
            if f[0] == "D":
                at, r, n = int(f[1]), int(f[2]), int(f[3])
                c = [(float(f[4 + 2 * i]), float(f[5 + 2 * i])) for i in range((len(f) - 4) // 2)]
                D[at] = (r, n, c)
            elif f[0] == "L":
                L[int(f[1])] = (int(f[2]), int(f[3]), int(f[4]))
        if not D: continue
        segs.append({"case": m["case"], "D": D, "L": L, "first": min(D), "last": max(D), "n": m["n"], "tps": m["tps"]})
    return segs


# ---------------------------------------------------------------- calibracao: P(aceita j | aceitou j - 1, p1_j)

EDGES = [0.0, 0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995, 1.01]


def cbin(p):
    for i in range(len(EDGES) - 1):
        if p < EDGES[i + 1]: return i
    return len(EDGES) - 2


def calib_table(segs, feat=0):
    """Contagens (tentado, aceito) por balde de p1 (feat 0) ou margem, slot a slot, condicionadas a j-1 aceito."""
    t = defaultdict(lambda: [0, 0])
    for s in segs:
        for at, (r, n, c) in s["D"].items():
            for j in range(1, min(r + 1, n) + 1):
                if j > len(c): break
                x = c[j - 1][feat]
                key = (min(j, 4), cbin(x) if feat == 0 else min(int(x / 1.0), 9))
                t[key][0] += 1
                t[key][1] += j <= r
    return t


# ---------------------------------------------------------------- politicas

class Lk:
    """O adaptX do lookup (spec.rs), aprendendo pelo contrafactual."""
    def __init__(s):
        s.tried = [[2.0] * (KMAX + 1) for _ in BUCKETS]
        s.accd = [[1.0] * (KMAX + 1) for _ in BUCKETS]

    def learn(s, b, n, r):
        tr = min(r + 1, n)
        for j in range(KMAX + 1): s.tried[b][j] *= 0.97; s.accd[b][j] *= 0.97
        for j in range(1, tr + 1): s.tried[b][j] += 1; s.accd[b][j] += j <= r


def best_k(acc, V, kmax, extra, lam=None):
    """O k em KS (ate kmax) que maximiza tokens/ms (lam None, a regra atual) ou tokens - lam * ms; k = 0 e o T = 1.
    `acc[j]` = P(aceita j | aceitou j - 1)."""
    if lam is None:
        best, k, prod, e = 1.0 / V[1], 0, 1.0, 1.0
        for j in range(1, min(kmax, KMAX) + 1):
            prod *= acc[j]; e += prod
            r = e / (V[j + 1] + extra)
            if j in KS and r > best: best, k = r, j
        return k, best
    best, k, prod, e = 1.0 - lam * V[1], 0, 1.0, 1.0
    for j in range(1, min(kmax, KMAX) + 1):
        prod *= acc[j]; e += prod
        r = e - lam * (V[j + 1] + extra)
        if j in KS and r > best: best, k = r, j
    return k, best


def run(seg, V, cd, pol, opt):
    """Anda a politica `pol` pelo segmento. Devolve (tokens, ms, passos, contadores)."""
    D, L = seg["D"], seg["L"]
    pos, last = seg["first"], seg["last"]
    toks, ms, steps = 0, 0.0, 0
    st = defaultdict(int)
    lk = Lk()
    pend = []  # (resolve_em, src, dados)
    # estado do DFlash2 (regra atual)
    d_tried, d_accd, d_skip = [2.0] * (KMAX + 1), [2.0 * opt.get("dprior", 0.7)] * (KMAX + 1), 0
    dk = opt.get("dk", 3)
    # estado da regra por confianca
    cal = {}
    prior = opt.get("prior_cal")
    lam = 1.0 / V[1]
    gain_avg, gate_skip = opt.get("gain0", 0.0), 0
    while pos <= last and pos in D:
        # resolve o que ja chegou (o King resolve no plan seguinte: quando os tokens ate at + tr ja sairam)
        keep = []
        for p in pend:
            if p[0] <= pos:
                if p[1] == "L": lk.learn(*p[2])
                elif p[1] == "D":
                    r, n, c = p[2]
                    tr = min(r + 1, n)
                    if pol == "atual":
                        for j in range(KMAX + 1): d_tried[j] *= 0.9; d_accd[j] *= 0.9
                        for j in range(1, tr + 1): d_tried[j] += 1; d_accd[j] += j <= r
                    else:
                        dec = opt.get("cal_decay", 0.995)
                        for j in range(1, min(tr, len(c)) + 1):
                            key = (min(j, 4), cbin(c[j - 1][0]))
                            t, a = cal.get(key) or ((prior[key][0], prior[key][1]) if prior and key in prior else (2.0, 1.4))
                            cal[key] = (t * dec + 1, a * dec + (j <= r))
            else: keep.append(p)
        pend = keep
        r_d, n_d, conf = D[pos]
        lrec = L.get(pos) if opt.get("lookup", True) else None
        # lookup (igual nas duas regras)
        ld, lr_val, ln = 0, 0.0, 0
        if lrec:
            b, n_l, r_l = lrec
            ln = BUCKETS[b]
            pend.append((pos + min(r_l + 1, n_l), "L", (b, n_l, r_l)))
            acc = [0] + [lk.accd[b][j] / lk.tried[b][j] for j in range(1, KMAX + 1)]
            ld, lr_val = best_k(acc, V, n_l, 0.0)
        src, k, extra = None, 0, 0.0
        if ld and ln >= opt.get("dmin", 6):
            src, k = "L", ld
        elif pol == "t1":
            pass
        elif pol in ("atual", "force"):
            acc = [0] + [d_accd[j] / d_tried[j] for j in range(1, KMAX + 1)]
            kd, dr = best_k(acc, V, min(dk, n_d), cd)
            pays = pol == "force" or (kd > 0 and (not ld or dr > lr_val))
            d_skip = 0 if pays else d_skip + 1
            shadow = not pays and d_skip >= opt.get("shadow", 16)
            if pays or shadow:
                pend.append((pos + min(r_d + 1, 7), "D", (r_d, 7, conf)))
                extra = cd
                if shadow: d_skip = 0; st["sombra"] += 1
                else: src, k = "D", (k_fit(min(dk, n_d)) if pol == "force" else kd)
            if src is None and ld: src, k = "L", ld
        elif pol == "oraculo":
            # sabe r: o melhor entre T = 1, lookup com k = r_l e DFlash2 com k = r_d (por tokens - lam ms, lam = 1 / V1)
            cands = [(1.0 - lam * V[1], None, 0, 0.0)]
            if lrec:
                kk = max([x for x in KS if x <= min(r_l, lrec[1])] or [0])
                if kk: cands.append((kk + 1 - lam * V[kk + 1], "L", kk, 0.0))
            kk = max([x for x in KS if x <= min(r_d, dk)] or [0])
            if kk: cands.append((kk + 1 - lam * (V[kk + 1] + cd), "D", kk, cd))
            _, src, k, extra = max(cands, key=lambda c: c[0])
            if src == "L": pass
        elif pol == "conf":
            # rascunha se o ganho medio recente paga o rascunho (ou a cada `gate_every` passos para nao envelhecer)
            want = gain_avg > opt.get("gate_frac", 1.0) * lam * cd or gate_skip >= opt.get("gate_every", 4)
            if want:
                gate_skip = 0
                pend.append((pos + min(r_d + 1, 7), "D", (r_d, 7, conf)))
                extra = cd
                acc = [0]
                kmx = min(dk, len(conf), n_d)
                for j in range(1, kmx + 1):
                    key = (min(j, 4), cbin(conf[j - 1][0]))
                    t, a = cal.get(key) or ((prior[key][0], prior[key][1]) if prior and key in prior else (2.0, 1.4))
                    acc.append(a / t)
                lam_use = lam if opt.get("lam", True) else None
                kd, dv = best_k(acc, V, kmx, 0.0, lam_use)
                base = 1.0 - lam * V[1]
                kd_l, dv_l = best_k(acc, V, kmx, 0.0, lam)
                g = dv_l - base  # valor de ter rascunhado (antes de pagar cd)
                ga = opt.get("gain_a", 0.1); gain_avg = (1 - ga) * gain_avg + ga * g
                if ld:
                    accl = [0] + [lk.accd[lrec[0]][j] / lk.tried[lrec[0]][j] for j in range(1, KMAX + 1)]
                    _, lv = best_k(accl, V, lrec[1], 0.0, lam)
                    if lv > dv_l: kd = 0; src, k = "L", ld
                if src is None and kd > 0: src, k = "D", kd
                if src is None: st["desiste"] += 1
            else:
                gate_skip += 1
                if ld: src, k = "L", ld
        # o passo
        if src == "L":
            a = min(lrec[2], k)
        elif src == "D":
            a = min(r_d, k)
        else:
            a, k = 0, 0
        t = V[k + 1] + extra
        ms += t; toks += a + 1; steps += 1
        st[src or "T1"] += 1; st[f"{src}_acc"] += a; st[f"{src}_k"] += k
        if pol == "conf" or pol == "oraculo":
            lam = 0.98 * lam + 0.02 * ((a + 1) / t) if opt.get("lam_online", True) else lam
        pos += a + 1
    return toks, ms, steps, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta", nargs="+")
    ap.add_argument("--trace", action="append")
    ap.add_argument("--v1", type=float, default=5.65)
    ap.add_argument("--cd", type=float, default=1.6)
    a = ap.parse_args()
    segs = []
    for m, t in zip(a.meta, a.trace): segs += load(m, t)
    V = cost_table(a.v1)
    print(f"V(T) {['%.2f' % x for x in V[1:]]}, rascunho {a.cd} ms")
    # calibracao global (para o prior e o relatorio)
    tab = calib_table(segs)
    print("\nP(aceita j | j-1, p1) por balde de p1 (tentados):")
    for j in range(1, 5):
        print(f" j={j}: " + "  ".join(f"[{EDGES[i]:.2f},{EDGES[i+1]:.2f}) {tab[(j, i)][1] / max(1, tab[(j, i)][0]):.2f} ({tab[(j, i)][0]})" for i in range(len(EDGES) - 1) if tab[(j, i)][0]))
    prior = {k: (min(v[0], 20) * 1.0, min(v[0], 20) * v[1] / max(1, v[0])) for k, v in tab.items()}
    pols = [("t1", {}), ("atual", {}), ("force", {}), ("conf", {"prior_cal": prior}), ("conf_semprior", {}), ("oraculo", {})]
    print(f"\n{'caso':26s} " + " ".join(f"{p:>16s}" for p, _ in pols))
    tot = defaultdict(lambda: [0, 0.0])
    for s in segs:
        row = []
        for p, o in pols:
            tk, ms, n, st = run(s, V, a.cd, p.split("_")[0], o)
            tot[(s["case"].split("/")[0] + "/" + s["case"].split("/")[1], p)][0] += tk
            tot[(s["case"].split("/")[0] + "/" + s["case"].split("/")[1], p)][1] += ms
            row.append(f"{1e3 * tk / ms:6.1f} {tk / n:4.2f}/p")
        print(f"{s['case']:26s} " + " ".join(f"{x:>16s}" for x in row))


if __name__ == "__main__":
    main()
