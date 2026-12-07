"""Simula o draft por lookup (prompt lookup / n-gramas) sobre os fluxos gravados por gen.py (so stdlib).

Uso: python tools/lookup/sim.py [DIR=logs/lookup]   -> tabelas em markdown no stdout e DIR/sim.json

Para o greedy a simulacao e exata: o verify de T colunas aceita o maior prefixo do rascunho igual ao argmax, e o argmax
e o proprio fluxo gravado. No sampling o fluxo amostrado e um acoplamento exato do sampling especulativo com rascunho
deterministico (aceitar d com prob. p(d), senao sortear do residuo, da a mesma lei que sortear x ~ p e aceitar se x == d),
entao a mesma simulacao sobre o fluxo amostrado e uma amostra exata de Monte Carlo. Com as `probs` gravadas calcula-se
tambem a soma dos produtos de prefixo, que e aproximada depois do primeiro token do rascunho que difere do fluxo.
"""
import glob
import json
import os
import sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "logs/lookup"
NMAX = 32  # maior sufixo procurado
KMAX = 7   # maior rascunho (T = 8)
STEP1 = 4.75  # passo normal de hoje (--bench 300 --ctx 4096)
# V(T) da fase 0b (contexto curto); 5 interpolado, 7 e 8 extrapolados com a inclinacao entre 4 e 6
V = {1: STEP1, 2: 7.75, 3: 8.48, 4: 9.08, 5: 9.775, 6: 10.47, 7: 11.165, 8: 11.86}
# contexto fundo da fase 0b (prompt de 7809 tokens): T=1 do prototipo 5,66 ms e a base e ele mesmo
VF = {1: 5.66, 2: 8.65, 3: 8.66, 4: 9.09, 5: 9.68, 6: 10.27, 7: 10.86, 8: 11.45}
COST = {"piso": V, "+0.4": {t: v + 0.4 * (t - 1) if t > 1 else v for t, v in V.items()}, "fundo": VF}
# rascunhos que cada politica adaptativa pode escolher: "adapt" ate KMAX (T = 5, 7, 8 extrapolados), "adaptM" so os T
# medidos na fase 0b (2, 3, 4, 6), "adapt3" so T <= 3 (o NC <= 3 do plano da fase 1). "adaptX" e o "adapt" com
# esquecimento e sonda: sem isso um balde que comecou mal (raciocinio repetitivo, poucas tentativas) para de rascunhar e
# nunca mais atualiza a estimativa, mesmo quando a resposta passa a copiar o contexto
KSET = {"adapt": range(1, KMAX + 1), "adaptM": (1, 2, 3, 5), "adapt3": (1, 2), "adaptX": range(1, KMAX + 1)}
DECAY = 0.97  # adaptX: peso das contagens antigas a cada passo com rascunho no balde
PROBE = 16    # adaptX: depois de tantos casamentos sem rascunho no balde, rascunha k=2 para reavaliar
BUCKETS = [1, 2, 3, 4, 6, 9, 16]  # limites inferiores do tamanho do casamento


def bucket(n):
    return max(i for i, b in enumerate(BUCKETS) if n >= b)


def precompute(P, G):
    """Para cada passo t (1 <= t < len(G); o contexto e P + G[:t]) e cada escopo ('prompt', 'tudo'): (casamento, disponivel,
    aceitos), onde casamento = maior sufixo do contexto (ate NMAX) que ja apareceu antes, disponivel = quantos tokens seguem
    a ocorrencia mais recente (ate KMAX), aceitos = quantos deles batem com G[t:]."""
    ctx = list(P) + list(G)
    n0, m = len(P), len(G)
    last = [dict() for _ in range(NMAX + 1)]  # last[n][ngrama] = fim (exclusivo) da ocorrencia mais recente

    def insert(e):  # n-gramas que terminam em e (exclusivo)
        for n in range(1, min(NMAX, e) + 1):
            last[n][tuple(ctx[e - n:e])] = e

    def find(L, maps, lim):
        for n in range(min(NMAX, L), 0, -1):
            e = maps[n].get(tuple(ctx[L - n:L]))
            if e is not None:
                return n, e
        return 0, None

    for e in range(1, n0):  # o escopo 'prompt': ocorrencias com ao menos um token seguinte no prompt
        insert(e)
    pmaps = [dict(d) for d in last]
    insert(n0)
    out = []
    for t in range(1, m):
        L = n0 + t
        row = {}
        for scope, maps, lim in (("prompt", pmaps, n0), ("tudo", last, L)):
            n, e = find(L, maps, lim)
            if e is None:
                row[scope] = (0, 0, 0)
                continue
            cont = ctx[e:min(e + KMAX, lim)]
            r = 0
            while r < len(cont) and t + r < m and cont[r] == G[t + r]:
                r += 1
            row[scope] = (n, len(cont), r, cont)
        out.append(row)
        insert(L)  # o sufixo atual passa a ser ocorrencia anterior para o proximo passo
    return out


def p_expected(probs, t, cont, k):
    """Soma dos produtos de prefixo das probabilidades do alvo para o rascunho cont[:k] a partir de t (aproximada depois do
    primeiro desvio do fluxo amostrado, porque as distribuicoes gravadas sao as do caminho amostrado)."""
    s, prod = 0.0, 1.0
    for j in range(k):
        if t + j >= len(probs):
            break
        prod *= dict((int(a), b) for a, b in probs[t + j]).get(cont[j], 0.0)
        s += prod
    return s


def run_policy(pre, scope, pol, cost, m, think_end=None, probs=None):
    """Simula um fluxo. pol = ('fixo', k, nmin) | ('adapt', None, nmin) | ('oraculo', None, nmin). Devolve contadores."""
    st = {"steps": 0, "draft_steps": 0, "acc": 0, "toks": 0, "ms": 0.0, "base_ms": 0.0, "pexp": 0.0, "pexp_n": 0, "acc_first": 0,
          "seg": {"raciocinio": [0, 0, 0.0], "resposta": [0, 0, 0.0]}}  # seg: [tokens, passos, ms]
    kind, kfix, nmin = pol
    tried = [[2.0] * (KMAX + 1) for _ in BUCKETS]
    accd = [[1.4] * (KMAX + 1) for _ in BUCKETS]  # prior 0,7 com peso 2
    c1 = cost[1]
    skip = [0] * len(BUCKETS)
    t = 1
    while t < m:
        n, avail, r, *rest = pre[t - 1][scope]
        cont = rest[0] if rest else []
        k = 0
        if n >= nmin and avail > 0:
            if kind == "fixo":
                k = min(kfix, avail)
            elif kind == "oraculo":
                # o melhor k sabendo quantos vao ser aceitos: k = r se compensar
                k = r if r > 0 and (r + 1) / cost[r + 1] > 1 / c1 else 0
            else:
                b = bucket(n)
                best, prod, e = 1 / c1, 1.0, 1.0
                for j in range(1, min(KMAX, avail) + 1):
                    prod *= accd[b][j] / tried[b][j]
                    e += prod
                    if j in KSET[kind] and e / cost[j + 1] > best:
                        best, k = e / cost[j + 1], j
                if kind == "adaptX":
                    skip[b] = skip[b] + 1 if k == 0 else 0
                    if skip[b] >= PROBE:
                        k, skip[b] = min(2, avail), 0
        a = min(r, k)
        got = min(a + 1, m - t)
        ms = cost[k + 1]
        if k:
            st["draft_steps"] += 1
            st["acc_first"] += a > 0
            if kind.startswith("adapt"):
                b = bucket(n)
                if kind == "adaptX":
                    tried[b] = [x * DECAY for x in tried[b]]
                    accd[b] = [x * DECAY for x in accd[b]]
                for j in range(1, min(a + 1, k) + 1):
                    tried[b][j] += 1
                    accd[b][j] += j <= a
            if probs is not None:
                st["pexp"] += p_expected(probs, t, cont, k)
                st["pexp_n"] += 1
        st["steps"] += 1
        st["acc"] += a
        st["toks"] += got
        st["ms"] += ms
        st["base_ms"] += got * c1
        seg = "raciocinio" if think_end is not None and t < think_end else "resposta"
        st["seg"][seg][0] += got
        st["seg"][seg][1] += 1
        st["seg"][seg][2] += ms
        t += got
    return st


def add(a, b):
    for k, v in b.items():
        if isinstance(v, dict):
            for s in v:
                a[k][s] = [x + y for x, y in zip(a[k][s], v[s])]
        else:
            a[k] += v


POLICIES = ([("fixo", k, n) for k in (1, 2, 3, 5, 7) for n in (1, 2, 3, 4, 6, 8, 12)] +
            [(a, None, n) for a in KSET for n in (1, 2, 3, 4)] + [("oraculo", None, n) for n in (1, 2, 3, 4)])


def name(p):
    return f"{p[0]} k={p[1]} n>={p[2]}" if p[0] == "fixo" else f"{p[0]} n>={p[2]}"


def main():
    runs = []
    for f in sorted(glob.glob(os.path.join(DIR, "*.json"))):
        if f.endswith("sim.json"):
            continue
        d = json.load(open(f, encoding="utf-8"))
        runs.append(d)
    think_off = None
    for d in runs:
        if d["mode"].endswith("_off"):
            think_off = d["turns"][0]["prompt_ids"][-1]  # o prompt sem raciocinio termina em <think></think>
            break
    res = {}
    for d in runs:
        key = (d["task"], d["mode"])
        tot = {}
        gen = 0
        for tr in d["turns"]:
            P, G = tr["prompt_ids"], tr["ids"]
            if len(G) < 2:
                continue
            gen += len(G)
            pre = precompute(P, G)
            # fim do raciocinio; sem `</think>` o turno inteiro foi raciocinio (cortado no max_tokens)
            te = (G.index(think_off) if think_off in G else len(G)) if d["thinking"] else None
            for scope in ("prompt", "tudo"):
                for pol in POLICIES:
                    for cn, cost in COST.items():
                        if cn != "piso" and pol[0] == "fixo" and pol[2] not in (1, 2, 4):
                            continue
                        s = run_policy(pre, scope, pol, cost, len(G), te, tr.get("probs"))
                        k2 = (scope, name(pol), cn)
                        if k2 not in tot:
                            tot[k2] = s
                        else:
                            add(tot[k2], s)
        res[key] = {"gen": gen, "turns": len(d["turns"]), "prompt": len(d["turns"][-1]["prompt_ids"]), "sim": tot}
    report(res)
    with open(os.path.join(DIR, "sim.json"), "w") as f:
        json.dump({f"{k[0]}|{k[1]}": {"gen": v["gen"], "sim": {"|".join(k2): s for k2, s in v["sim"].items()}} for k, v in res.items()}, f)


def metrics(s):
    return {"draft": s["draft_steps"] / s["steps"], "acc": s["acc"] / s["steps"],
            "acc_d": s["acc"] / max(1, s["draft_steps"]), "tpf": s["toks"] / s["steps"],
            "tps": s["toks"] / s["ms"] * 1e3, "x": s["base_ms"] / s["ms"],
            "p1": s["acc_first"] / max(1, s["draft_steps"]), "pexp": s["pexp"] / max(1, s["pexp_n"])}


def row(label, s, extra=""):
    m = metrics(s)
    return (f"| {label} | {m['draft']:.0%} | {m['acc']:.2f} | {m['acc_d']:.2f} | {m['tpf']:.2f} | {m['tps']:.0f} | "
            f"{m['x']:.2f}x |{extra}")


def report(res):
    H = "| variante | passos c/ rascunho | aceitos/passo | aceitos/passo c/ rascunho | tokens/forward | t/s | vs 4,75 ms |"
    S = "|---|---|---|---|---|---|---|"
    print("## Fluxos\n\n| tarefa | modo | turnos | prompt (ult.) | gerados |\n|---|---|---|---|---|")
    for (t, mo), v in sorted(res.items()):
        print(f"| {t} | {mo} | {v['turns']} | {v['prompt']} | {v['gen']} |")
    # por tarefa e modo, escopo prompt+gerado: a fixa sintonizada na propria tarefa (otimista), as duas adaptativas com
    # n>=2 (a mesma politica em todas as tarefas) e o oraculo
    print("\n## Por tarefa (escopo prompt+gerado)\n")
    print("| tarefa | modo | melhor fixo (sintonizado) | x piso | adapt: rasc. | aceitos/passo | tok/fwd | t/s piso | x piso | x +0.4 | x fundo "
          "| adaptM: tok/fwd | x piso | x +0.4 | adapt3: x piso | adaptX: x piso | x +0.4 | x fundo | oraculo x piso |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (t, mo), v in sorted(res.items()):
        sim = v["sim"]
        fix = max((k for k in sim if k[0] == "tudo" and k[2] == "piso" and k[1].startswith("fixo")), key=lambda k: metrics(sim[k])["x"])
        orc = max((k for k in sim if k[0] == "tudo" and k[2] == "piso" and k[1].startswith("oraculo")), key=lambda k: metrics(sim[k])["x"])
        a, a4 = metrics(sim[("tudo", "adapt n>=2", "piso")]), metrics(sim[("tudo", "adapt n>=2", "+0.4")])
        m, m4 = metrics(sim[("tudo", "adaptM n>=2", "piso")]), metrics(sim[("tudo", "adaptM n>=2", "+0.4")])
        af, a3 = metrics(sim[("tudo", "adapt n>=2", "fundo")]), metrics(sim[("tudo", "adapt3 n>=2", "piso")])
        x, x4, xf = (metrics(sim[("tudo", "adaptX n>=2", c)]) for c in ("piso", "+0.4", "fundo"))
        print(f"| {t} | {mo} | {fix[1]} | {metrics(sim[fix])['x']:.2f}x | {a['draft']:.0%} | {a['acc']:.2f} | {a['tpf']:.2f} | "
              f"{a['tps']:.0f} | {a['x']:.2f}x | {a4['x']:.2f}x | {af['x']:.2f}x | {m['tpf']:.2f} | {m['x']:.2f}x | {m4['x']:.2f}x | "
              f"{a3['x']:.2f}x | {x['x']:.2f}x | {x4['x']:.2f}x | {xf['x']:.2f}x | {metrics(sim[orc])['x']:.2f}x |")
    # politica unica para tudo: a mesma variante em todas as tarefas
    print("\n## Uma politica so (soma de todas as tarefas de cada modo; escopo, custo)\n")
    modes = sorted({mo for _, mo in res})
    keys = sorted({k for v in res.values() for k in v["sim"]})
    for mo in modes:
        print(f"\n### {mo}\n\n{H}\n{S}")
        agg = {}
        for k in keys:
            for (t, m2), v in res.items():
                if m2 != mo or k not in v["sim"]:
                    continue
                if k not in agg:
                    agg[k] = json.loads(json.dumps(v["sim"][k]))
                else:
                    add(agg[k], v["sim"][k])
        show = [k for k in agg if k[1] in ("fixo k=1 n>=1", "fixo k=2 n>=2", "fixo k=3 n>=2", "fixo k=5 n>=2", "fixo k=7 n>=2",
                                           "fixo k=3 n>=4", "fixo k=5 n>=4", "fixo k=7 n>=4", "fixo k=7 n>=8",
                                           "adapt n>=1", "adapt n>=2", "adapt n>=4", "adaptX n>=2", "adaptX n>=4", "adaptM n>=2", "adapt3 n>=2", "oraculo n>=1")]
        for k in sorted(show, key=lambda k: (k[0], k[2], k[1])):
            print(row(f"{k[1]} ({k[0]}, {k[2]})", agg[k]))
    # sampling: acoplamento (exato) contra a soma de produtos de prefixo (aproximada)
    print("\n## Sampling: aceitos por passo com rascunho, acoplamento x produtos de prefixo (fixo k=7 n>=2, escopo tudo, piso)\n")
    print("| tarefa | modo | passos c/ rascunho | 1o token aceito (MC) | aceitos/passo c/ rasc. (MC, exato) | soma de produtos (aprox.) |")
    print("|---|---|---|---|---|---|")
    for (t, mo), v in sorted(res.items()):
        if not mo.startswith("samp"):
            continue
        s = v["sim"][("tudo", "fixo k=7 n>=2", "piso")]
        m = metrics(s)
        print(f"| {t} | {mo} | {s['draft_steps']} | {m['p1']:.2f} | {m['acc_d']:.2f} | {m['pexp']:.2f} |")
    # raciocinio x resposta com a politica adaptativa
    print("\n## Raciocinio x resposta (adapt n>=2, escopo tudo, piso): tokens/forward e x\n")
    print("| tarefa | modo | raciocinio tok | tok/fwd | x | resposta tok | tok/fwd | x |\n|---|---|---|---|---|---|---|---|")
    for (t, mo), v in sorted(res.items()):
        if not mo.endswith("_on"):
            continue
        sg = v["sim"][("tudo", "adapt n>=2", "piso")]["seg"]
        cells = []
        for s in ("raciocinio", "resposta"):
            tk, st, ms = sg[s]
            cells.append(f"{tk} | {tk / max(1, st):.2f} | {tk * STEP1 / max(1e-9, ms):.2f}x" if st else "0 | - | -")
        print(f"| {t} | {mo} | {cells[0]} | {cells[1]} |")
    # o que precisa para 1,3x e 1,5x
    print("\n## Tokens por passo com rascunho necessarios (T colunas, so passos com rascunho)\n")
    print("| T | V(T) piso | 1,3x piso | 1,5x piso | V(T) +0.4 | 1,3x +0.4 | 1,5x +0.4 |\n|---|---|---|---|---|---|---|")
    for T in range(2, 9):
        a, b = COST["piso"][T], COST["+0.4"][T]
        print(f"| {T} | {a:.2f} | {1.3 * a / STEP1:.2f} | {1.5 * a / STEP1:.2f} | {b:.2f} | {1.3 * b / STEP1:.2f} | {1.5 * b / STEP1:.2f} |")


main()
