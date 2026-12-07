"""Tabelas do estudo do DFlash2 (docs/dflash2-aceitacao.md) a partir dos .npz do accept.py.

  python tools/dflash/report.py RES_DIR [SEQS_DIR] [CSV]

AL = tokens por passo de verificacao, contando o bonus (como no card: tokens de saida / passos de verify).
  proc  simula o processo: ancora em P, aceita a, a proxima ancora e P + a + 1 (as ancoras visitadas dependem de k);
  anc   media sobre todas as ancoras com 7 slots validos de 1 + aceitos (o teacher-forcing classico).
Greedy (alvo T = 0): exato. Amostrado, duas regras de verificacao:
  det   rascunho deterministico (o caminho greedy do seletor), aceita sse y_j = d_j. Simular sobre o fluxo amostrado e
        uma amostra exata do sistema real (`proc`); `rb_det` e a versao Rao-Blackwell (sum_j prod_{i<j} 1(y_i = d_i)
        p(d_j)), com menos variancia;
  q     rascunho amostrado do seletor com q = softmax(S / T) e aceitacao min(1, p/q) (dflash_worker_v2.py:436-470).
        `rb_q` = sum_j prod_{i<j} r_i * sum_c min(p_j(c), q_j(c)), com r_i = min(1, q_i(y_i) / p_i(y_i)): o peso de
        "o token aceito no slot i foi y_i" e min(p, q)(y_i) = p(y_i) r_i, e y_i ~ p no fluxo gravado; `proc_q` e o
        processo com o mesmo acoplamento (aceita o slot i com prob. r_i), media de 20 sorteios.
Projecao de t/s: passo = V(k + 1) + drafter, contra o passo de hoje (STEP1). V nas mesmas leituras do estudo do lookup
(docs/lookup-aceitacao.md, branch ke-lookup): piso medido (V(5) interpolado, V(7) e V(8) pela reta de V(4)-V(6)),
+0,4 ms por coluna extra, e "plano" (V(7) = V(8) = V(6)) como cota otimista.
Politica combinada: o rascunho por lookup no contexto (o maior sufixo de ate 32 tokens que ja apareceu, a ocorrencia
mais recente, como no sim.py do ke-lookup) quando o casamento tem N+ tokens; senao o DFlash2.
"""
import csv
import glob
import os
import sys

import numpy as np

KS = (1, 3, 5, 7)
# custo do passo de verificacao do King com T colunas (ms), docs/mtp-plan.md e fase 0b; T = 1 e o passo de hoje
V = {2: 7.75, 3: 8.48, 4: 9.08, 6: 10.47}
STEP1 = 4.75
DRAFT = {"bf16": 1.30, "int8": 0.95}     # ms por passo do drafter (corpo + cabeca do alvo em 7 posicoes), ver o doc
CTX_ONLY = 0.15                          # ms: so o fc e o K/V de contexto das posicoes aceitas (passo sem o drafter)
HOWS = ("piso", "+0.4", "plano")
MAXLEN = 32


def vcost(t, how="piso"):
    if t == 1:
        return STEP1
    if how == "plano" and t > 6:
        return V[6]
    p = V[t] if t in V else (V[4] + V[6]) / 2 if t == 5 else V[6] + (t - 6) * (V[6] - V[4]) / 2
    return p + 0.4 * (t - 1) if how == "+0.4" else p


def tps(al, k, how, draft):
    """t/s do King com k tokens rascunhados: passo = verificacao com k + 1 colunas + drafter."""
    return al * 1000.0 / (vcost(k + 1, how) + DRAFT[draft])


def limiar(k, how, draft, ganho):
    """AL minimo para `ganho` x o passo de hoje (1000 / STEP1 t/s)."""
    return ganho * (vcost(k + 1, how) + DRAFT[draft]) / STEP1


def by_turn(r):
    t = r["turn"]
    for u in np.unique(t):
        sel = np.where(t == u)[0]
        yield int(u), sel, {int(p): int(i) for i, p in zip(sel, r["P"][sel])}, int(r["n"][sel][0])


def proc(r, k, hit):
    """AL simulando o processo com k slots; hit [N, 7] bool = slot aceito dado que os anteriores foram."""
    out, steps = 0, 0
    for _, sel, idx, n in by_turn(r):
        p = int(r["P"][sel][0])
        while p <= n - 2:
            kk = min(k, n - 1 - p)
            a = int(np.cumprod(hit[idx[p], :kk]).sum())
            out += a + 1
            steps += 1
            p += a + 1
    return out / steps


def rows(res):
    out = []
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(os.path.join(res, "*.npz"))):
        name = os.path.basename(f)[:-4]
        r = np.load(f)
        task, mode = name.rsplit("-", 1)
        samp = "pd" in r.files
        ok = r["ok"].astype(bool)
        full = ok.all(1)
        m = (r["d"] == r["y"]) & ok
        mu = (r["u1"] == r["y"]) & ok
        base = dict(task=task, mode=mode, anchors=int(len(r["P"])), slot1=float(m[full, 0].mean()),
                    slot1_u1=float(mu[full, 0].mean()), top16=float(r["ycand"][full, 0].mean()),
                    san_king=float(r["san_king_eq_py"] / r["san_pos"]), san_next=float(r["san_py_eq_next"] / r["san_pos"]))
        if samp:
            rr = np.minimum(1.0, r["qy"] / np.maximum(r["py"], 1e-30)) * ok
        for k in KS:
            row = dict(base, k=k)
            row["proc"] = proc(r, k, m)
            row["anc"] = 1 + np.cumprod(m[full][:, :k], 1).sum(1).mean()
            row["anc_u1"] = 1 + np.cumprod(mu[full][:, :k], 1).sum(1).mean()
            if samp:
                pre = np.concatenate([np.ones((full.sum(), 1)), np.cumprod(m[full], 1)[:, :-1]], 1)
                row["rb_det"] = 1 + (pre[:, :k] * r["pd"][full][:, :k]).sum(1).mean()
                pre = np.concatenate([np.ones((full.sum(), 1)), np.cumprod(rr[full], 1)[:, :-1]], 1)
                row["rb_q"] = 1 + (pre[:, :k] * r["tv"][full][:, :k]).sum(1).mean()
                row["proc_q"] = float(np.mean([proc(r, k, rng.random(rr.shape) < rr) for _ in range(20)]))
            # AL da projecao: greedy, o processo (exato); amostrado, a melhor das duas regras, cada uma pela simulacao
            # do processo
            row["al"] = max(row["proc"], row["proc_q"]) if samp else row["proc"]
            row["regra"] = ("q" if row["proc_q"] > row["proc"] else "det") if samp else "greedy"
            for how in HOWS:
                for dr in DRAFT:
                    row[f"tps_{how}_{dr}"] = tps(row["al"], k, how, dr)
            out.append(row)
    return out


# ---- politica combinada com lookup ---------------------------------------------------------------------------------
def lookup_drafts(toks, P0, n, kmax=7):
    """Para cada ancora P em P0..n-2: (casamento, rascunho) do maior sufixo de toks[:P+1] (ate MAXLEN) que ja apareceu
    terminando antes de P, na ocorrencia mais recente. Rascunho = o que seguia, ate kmax tokens, so do que ja existe."""
    last = [dict() for _ in range(MAXLEN + 1)]

    def add(i):
        for L in range(1, min(MAXLEN, i + 1) + 1):
            last[L][tuple(toks[i - L + 1:i + 1])] = i

    for i in range(P0):
        add(i)
    out = {}
    for P in range(P0, n - 1):
        best = (0, None)
        lo, hi = 1, min(MAXLEN, P)
        # um sufixo que casa tem todos os sufixos menores casando: busca binaria no tamanho
        while lo <= hi:
            mid = (lo + hi) // 2
            e = last[mid].get(tuple(toks[P - mid + 1:P + 1]))
            if e is not None:
                best = (mid, e)
                lo = mid + 1
            else:
                hi = mid - 1
        L, e = best
        out[P] = (L, toks[e + 1:min(e + 1 + kmax, P + 1)] if L else [])
        add(P)
    return out


POLS = ("dflash3", "dflash7", "lookup", "N2k3", "N4k3", "N8k3", "N4k7", "N8k7", "oraculo")


def combo(res, seqs, hows=("piso", "+0.4"), draft="bf16"):
    """Por (tarefa, modo), com aceitacao deterministica (y_j = d_j; exato no greedy e exato em lei no amostrado): t/s do
    DFlash2 so (k = 3 e 7), do lookup so (qualquer casamento, k <= 7, sem drafter), do lookup quando o casamento tem N+
    tokens e do DFlash2 com k senao ("N<N>k<k>"), e o oraculo por passo (o melhor de DFlash2 k = 3/5/7 e lookup em cada
    ancora; um teto, nao uma politica)."""
    out = []
    for f in sorted(glob.glob(os.path.join(res, "*.npz"))):
        name = os.path.basename(f)[:-4]
        r = np.load(f)
        task, mode = name.rsplit("-", 1)
        lines = [ln.split() for ln in open(os.path.join(seqs, name + ".seq")) if ln.strip()]
        m = (r["d"] == r["y"]) & r["ok"].astype(bool)
        pol = {(h, k): [0, 0.0] for h in hows for k in POLS}
        for u, sel, idx, n in by_turn(r):
            toks = [int(x) for x in lines[u][1:]]
            assert len(toks) == n, (name, u)
            P0 = int(r["P"][sel][0])
            lk = lookup_drafts(toks, P0, n)

            def step(p, use, ctx, how, kd=7):
                kk = min(kd if use == "dflash" else 7, n - 1 - p)
                if use == "dflash":
                    return int(np.cumprod(m[idx[p], :kk]).sum()), vcost(kk + 1, how) + DRAFT[draft]
                g = lk[p][1][:kk]
                if not g:
                    return 0, STEP1 + ctx
                a = 0
                while a < len(g) and toks[p + 1 + a] == g[a]:
                    a += 1
                return a, vcost(len(g) + 1, how) + ctx

            for how, key in pol:
                p, tot, ms = P0, 0, 0.0
                while p <= n - 2:
                    if key.startswith("dflash"):
                        a, c = step(p, "dflash", 0, how, int(key[-1]))
                    elif key == "lookup":
                        a, c = step(p, "lookup", 0, how)
                    elif key == "oraculo":
                        a, c = max([step(p, "dflash", 0, how, kd) for kd in (3, 5, 7)] + [step(p, "lookup", CTX_ONLY, how)],
                                   key=lambda x: (x[0] + 1) / x[1])
                    else:                                       # "N<n>k<kd>"
                        nmin, kd = (int(x) for x in key[1:].split("k"))
                        use = "lookup" if lk[p][0] >= nmin and lk[p][1] else "dflash"
                        a, c = step(p, use, CTX_ONLY, how, kd)
                    tot += a + 1
                    ms += c
                    p += a + 1
                pol[how, key][0] += tot
                pol[how, key][1] += ms
        for h in hows:
            out.append(dict(task=task, mode=mode, how=h, raw={k: v for (hh, k), v in pol.items() if hh == h},
                            **{k: v[0] * 1000.0 / v[1] for (hh, k), v in pol.items() if hh == h}))
    return out


def main():
    res = sys.argv[1]
    seqs = sys.argv[2] if len(sys.argv) > 2 else None
    rs = rows(res)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rs for k in r}))
            w.writeheader()
            w.writerows(rs)
    by = {}
    for r in rs:
        by.setdefault((r["task"], r["mode"]), {})[r["k"]] = r
    order = sorted(by, key=lambda x: (x[1], x[0]))
    x = lambda v: v * STEP1 / 1000  # noqa: E731

    print("## AL e projecao por tarefa (melhor k pelo t/s com +0,4 e bf16)\n")
    print("| tarefa | modo | ancoras | slot 1 | top-16 | AL k=1 | k=3 | k=5 | k=7 | melhor k | t/s piso bf16 / int8 | "
          "t/s +0,4 bf16 / int8 | x piso bf16 | x +0,4 bf16 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in order:
        v = by[key]
        b = max(v.values(), key=lambda r: r["tps_+0.4_bf16"])
        print(f"| {key[0]} | {key[1]} | {b['anchors']} | {b['slot1']:.3f} | {b['top16']:.3f} | "
              + " | ".join(f"{v[k]['al']:.2f}" for k in KS)
              + f" | {b['k']} | {b['tps_piso_bf16']:.0f} / {b['tps_piso_int8']:.0f} | {b['tps_+0.4_bf16']:.0f} / "
              f"{b['tps_+0.4_int8']:.0f} | {x(b['tps_piso_bf16']):.2f}x | {x(b['tps_+0.4_bf16']):.2f}x |")

    print("\n## Amostrado: as duas regras (k = 7)\n")
    print("| tarefa | modo | slot 1 (d = y) | proc det | rb det | proc q | rb q |")
    print("|---|---|---|---|---|---|---|")
    for key in order:
        r = by[key][7]
        if "rb_det" in r:
            print(f"| {key[0]} | {key[1]} | {r['slot1']:.3f} | {r['proc']:.2f} | {r['rb_det']:.2f} | {r['proc_q']:.2f} | "
                  f"{r['rb_q']:.2f} |")

    print("\n## Greedy: processo x media sobre ancoras, e o seletor (k = 7)\n")
    print("| tarefa | modo | proc | anc | anc sem seletor (top-1 da cabeca) | slot 1 | slot 1 sem seletor |")
    print("|---|---|---|---|---|---|---|")
    for key in order:
        r = by[key][7]
        if "rb_det" not in r:
            print(f"| {key[0]} | {key[1]} | {r['proc']:.2f} | {r['anc']:.2f} | {r['anc_u1']:.2f} | {r['slot1']:.3f} | "
                  f"{r['slot1_u1']:.3f} |")

    print("\n## Sanidade: argmax da cabeca em python = King; = token gerado\n")
    print("| tarefa | modo | = King | = gerado |")
    print("|---|---|---|---|")
    for key in order:
        r = by[key][7]
        print(f"| {key[0]} | {key[1]} | {r['san_king']:.4f} | {r['san_next']:.4f} |")

    print(f"\n## AL minimo para 1,3x e 1,5x sobre o passo de hoje ({STEP1} ms, {1000 / STEP1:.0f} t/s)\n")
    print("| k | colunas | V piso / +0,4 / plano | 1,3x piso bf16 | 1,5x piso bf16 | 1,3x +0,4 bf16 | 1,5x +0,4 bf16 | "
          "1,3x +0,4 int8 | 1,5x +0,4 int8 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        vv = " / ".join(f"{vcost(k + 1, h):.2f}" for h in HOWS)
        cells = [limiar(k, h, d, g) for h, d in (("piso", "bf16"), ("+0.4", "bf16"), ("+0.4", "int8")) for g in (1.3, 1.5)]
        print(f"| {k} | {k + 1} | {vv} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")

    if seqs:
        cs = combo(res, seqs)
        for how in ("piso", "+0.4"):
            print(f"\n## Politica combinada com lookup (t/s, V {how}, drafter bf16; aceitacao deterministica)\n")
            print("| tarefa | modo | DFlash2 k=3 | DFlash2 k=7 | lookup so | n>=2, k=3 | n>=4, k=3 | n>=8, k=3 | n>=4, k=7 | "
                  "n>=8, k=7 | oraculo |")
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            for c in sorted((c for c in cs if c["how"] == how), key=lambda c: (c["mode"], c["task"])):
                print(f"| {c['task']} | {c['mode']} | " + " | ".join(f"{c[k]:.0f}" for k in POLS) + " |")
            # mistura de codigo (a-f), ponderada por token: tokens somados / tempo somado, por modo
            for mode in sorted({c["mode"] for c in cs}):
                sel = [c for c in cs if c["how"] == how and c["mode"] == mode and c["task"][0] in "abcdef"]
                if sel:
                    print(f"| **codigo a-f** | {mode} | " + " | ".join(
                        f"**{sum(c['raw'][k][0] for c in sel) * 1000.0 / sum(c['raw'][k][1] for c in sel):.0f}**"
                        for k in POLS) + " |")


if __name__ == "__main__":
    main()
