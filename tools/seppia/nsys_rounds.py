"""Orcamento por etapa das rodadas do seppia, a partir do .sqlite do nsys (--cuda-graph-trace=node).
uso: python tools/seppia/nsys_rounds.py logs/v0d/dflash2.sqlite warmup,new,deep-new [--kernels M]
  - separa os pedidos por vazio > 2 s na GPU (o prof_client.py dorme 4 s entre eles; pega os ultimos N grupos);
  - uma "rodada de verificacao" = um lancamento de grafo com o forward do alvo (>= 80 hc_post_combine); a largura m
    e a grade do hc_post_combine / 4;
  - categoria por nome do kernel + papel dentro do bloco (blocos entre hc_post_combine), como em docs/fase-v/v0d-seppia-nsys.md.
Imprime, por pedido e por largura: span, soma dos kernels, vazio dentro do grafo, tabela por categoria (us/lancamento),
e, no modo especulativo, o ciclo da rodada (verificacao + rascunhador + resto + copias + vazio)."""
import collections, json, sqlite3, statistics as st, sys

db = sqlite3.connect(sys.argv[1]); cases = sys.argv[2].split(",")
KM = int(sys.argv[sys.argv.index("--kernels") + 1]) if "--kernels" in sys.argv else 0
q = lambda s: db.execute(s).fetchall()
nm = dict(q("select id,value from StringIds"))
K = q("select graphId,correlationId,start,end,shortName,gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL order by start")
K = [(g, c, s, e, nm[n], gx) for g, c, s, e, n, gx, gy, gz in K]
MC = q("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start")
MS = q("select start,end from CUPTI_ACTIVITY_KIND_MEMSET order by start")

# ---- pedidos: grupos de atividade separados por > 2 s
ev = sorted([(s, e) for _, _, s, e, _, _ in K] + [(s, e) for s, e, *_ in MC])
groups, cur = [], [ev[0][0], ev[0][1]]
for s, e in ev[1:]:
    if s - cur[1] > 2e9: groups.append(tuple(cur)); cur = [s, e]
    else: cur[1] = max(cur[1], e)
groups.append(tuple(cur))
reqs = dict(zip(cases, groups[-len(cases):]))

def union(iv):
    t, last = 0, None
    for s, e in sorted(iv):
        if last is None or s > last: t += e - s; last = e
        elif e > last: t += e - last; last = e
    return t

def role(seq):
    """categoria de cada kernel de uma sequencia do forward (lista de (nome, grade))."""
    names = [n for n, _ in seq]
    hp = [i for i, n in enumerate(names) if n.startswith("hc_post_combine")]
    last_hp = hp[-1]
    out = [None] * len(seq)
    bounds = [-1] + hp + [len(seq) - 1]
    for bi in range(len(bounds) - 1):
        a, b = bounds[bi] + 1, bounds[bi + 1]
        blk = range(a, b + 1)
        bn = [names[i] for i in blk]
        gdn = any(n.startswith("recurrent_step") for n in bn)
        attn = any(n.startswith("gqa_decode") for n in bn)
        ffn = any(n.startswith("router") for n in bn)
        seen_silu = seen_rec = seen_qkv = seen_swi = False
        dense_before = 0
        for i in blk:
            n = names[i]
            if i > last_hp and n != "hc_post_combine_vec8_kernel": out[i] = "Cabeca: HC final + LM head"; continue
            if n.startswith("hc_post"): out[i] = "HC pos (combine)"
            elif n.startswith("gemv_silu_q8") or n.startswith("gemv_gated_mix"): out[i] = "HC pre (silu + mistura)"; seen_silu = True
            elif n in ("dequant_tile_rows_kernel", "broadcast_hc_init_kernel", "grouped_rms_norm_bf16_vec8_kernel",
                       "ple_gate_value_kernel", "ple_dilated_conv_k4d3_kernel"): out[i] = "PLE / embedding / norma"
            elif n.startswith("conv1d_decode") or n.startswith("recurrent_step"): out[i] = "GDN: conv1d + recorrencia"; seen_rec = seen_rec or n.startswith("recurrent")
            elif n.startswith("router"): out[i] = "MoE: roteador"
            elif n.startswith("quantize_q8_mma"): out[i] = "MoE: quantiza x"
            elif n.startswith("moe_up"): out[i] = "MoE: gate/up"
            elif n.startswith("moe_down"): out[i] = "MoE: down"
            elif n.startswith("gemv_swiglu"): out[i] = "Expert compartilhado (gate/up + down)"; seen_swi = True
            elif n.startswith("qsa_idx") or n.startswith("qsa_score") or n.startswith("qsa_select"): out[i] = "Indexador QSA"
            elif n.startswith("qsa_qkv") or n.startswith("gqa_") or n.startswith("quantize_x_q8_1"):
                out[i] = "Atencao: nucleo (prep, KV, decode, reduce)"; seen_qkv = True
            elif n.startswith("gemv_"):  # denso generico
                if not seen_silu: out[i] = "PLE / embedding / norma"
                elif gdn:
                    if seen_rec: out[i] = "GDN: proj. saida"
                    else:
                        out[i] = "GDN: proj. entrada (qkvz)" if dense_before == 0 else "GDN: gates (beta/alpha)"; dense_before += 1
                elif attn:
                    if seen_qkv: out[i] = "Atencao: proj. saida"
                    else:
                        out[i] = "Atencao: proj. QKV" if dense_before == 0 else "Indexador QSA"; dense_before += 1
                elif ffn and seen_swi: out[i] = "Expert compartilhado (gate/up + down)"
                else: out[i] = "outro denso"
            else: out[i] = "outro: " + n
    return out

# ---- lancamentos de grafo
launch = collections.defaultdict(list)
for g, c, s, e, n, gx in K:
    if g is not None: launch[(g, c)].append((s, e, n, gx))
fwd = {}
for key, l in launch.items():
    l.sort()
    hp = [x for x in l if x[2].startswith("hc_post_combine")]
    if len(hp) >= 80: fwd[key] = (l, hp[0][3] // 4)

def in_req(t0, r): return r[0] <= t0 <= r[1]
res = {}
for case, r in reqs.items():
    L = sorted(((l[0][0], key, l, m) for key, (l, m) in fwd.items() if in_req(l[0][0], r)), key=lambda x: x[0])
    print(f"\n##### pedido {case}: {(r[1]-r[0])/1e9:.2f} s de GPU, {len(L)} lancamentos do forward")
    if not L: continue
    bym = collections.defaultdict(list)
    for t0, key, l, m in L: bym[m].append((t0, key, l))
    for m in sorted(bym):
        ls = bym[m]
        spans = [(l[-1][1] - l[0][0]) / 1e3 for _, _, l in ls]
        busy = [sum(e - s for s, e, *_ in l) / 1e3 for _, _, l in ls]
        un = [union([(s, e) for s, e, *_ in l]) / 1e3 for _, _, l in ls]
        print(f"  m={m}: {len(ls)} lancamentos, {len(ls[0][2])} nos; span {st.mean(spans):.0f} us (med {st.median(spans):.0f}), "
              f"soma dos kernels {st.mean(busy):.0f}, uniao {st.mean(un):.0f}, vazio no grafo {st.mean(spans)-st.mean(un):.0f} us "
              f"({100*(1-st.mean(un)/st.mean(spans)):.1f} %)")
    # tabela por categoria para cada m (media por lancamento), usando a sequencia do 1o lancamento como molde de papeis
    cat_by_m = {}
    for m in sorted(bym):
        agg = collections.defaultdict(lambda: [0.0, 0]); kn = collections.defaultdict(lambda: [0.0, 0])
        for _, _, l in bym[m]:
            cats = role([(n, gx) for s, e, n, gx in l])
            for (s, e, n, gx), c in zip(l, cats):
                agg[c][0] += (e - s) / 1e3; agg[c][1] += 1; kn[(c, n)][0] += (e - s) / 1e3; kn[(c, n)][1] += 1
        N = len(bym[m])
        cat_by_m[m] = ({c: (v[0] / N, v[1] / N) for c, v in agg.items()}, {k: (v[0] / N, v[1] / N) for k, v in kn.items()})
        if m in (1, 8) or KM == m:
            print(f"\n  -- categorias, m={m} (us por lancamento / kernels por lancamento; {N} lancamentos)")
            for c, (t, n) in sorted(cat_by_m[m][0].items(), key=lambda x: -x[1][0]): print(f"     {c:44} {t:8.1f} {n:6.1f}")
            if KM == m:
                for (c, k), (t, n) in sorted(cat_by_m[m][1].items(), key=lambda x: -x[1][0]): print(f"        {c[:30]:30} {k:44} {t:8.1f} {n:5.1f} {t/n:7.2f}")
    if len(bym) > 1:
        ms = sorted(cat_by_m); cs = sorted({c for m in ms for c in cat_by_m[m][0]}, key=lambda c: -cat_by_m[ms[-1]][0].get(c, (0, 0))[0])
        print("\n  -- matriz categoria x largura (us por lancamento)\n     " + " " * 44 + "".join(f"{'m=%d' % m:>8}" for m in ms))
        for c in cs: print(f"     {c:44}" + "".join(f"{cat_by_m[m][0].get(c, (0, 0))[0]:8.0f}" for m in ms))
        print(f"     {'TOTAL (soma dos kernels)':44}" + "".join(f"{sum(v[0] for v in cat_by_m[m][0].values()):8.0f}" for m in ms))
    res[case] = {m: {"n": len(bym[m]), "cats": {c: v for c, v in cat_by_m[m][0].items()},
                     "kern": {f"{c}|{k}": v for (c, k), v in cat_by_m[m][1].items()}} for m in bym}
    # ---- ciclo da rodada (so quando ha rascunhador: mais de um tipo de grafo)
    if len(L) > 1:
        cyc = collections.defaultdict(list)
        for i in range(len(L) - 1):
            a, b = L[i][0], L[i + 1][0]; m = L[i][3]
            if b - a > 3e7: continue  # lacuna anormal (fim de requisicao, prefill no meio)
            fk = L[i][1]
            parts = collections.defaultdict(float); iv = []
            for (g, c, s, e, n, gx) in K:
                if s < a: continue
                if s >= b: break
                iv.append((s, e))
                if g is not None and (g, c) == fk: parts["verificacao (forward do alvo)"] += e - s
                elif g is not None:
                    nn = len(launch[(g, c)]); parts["rascunhador DFlash2 (grafo de %d nos)" % nn if nn > 20 else "DFlash2: KV do contexto (grafo pequeno)"] += e - s
                else: parts["kernel fora de grafo: " + n] += e - s
            for s, e, bts, ck in MC:
                if s < a: continue
                if s >= b: break
                iv.append((s, e)); parts["copia (kind %d)" % ck] += e - s
            for s, e in MS:
                if a <= s < b: iv.append((s, e)); parts["memset"] += e - s
            parts["CICLO (inicio a inicio)"] = b - a; parts["vazio da GPU no ciclo"] = (b - a) - union(iv)
            cyc[m].append(parts)
        for m in sorted(cyc):
            if len(cyc[m]) < 3: continue
            keys = set(k for p in cyc[m] for k in p)
            print(f"\n  -- ciclo da rodada, m={m} ({len(cyc[m])} rodadas), us medios")
            for k in sorted(keys, key=lambda k: -sum(p.get(k, 0) for p in cyc[m]) if not k.startswith("CICLO") else 1e30):
                print(f"     {k:62} {sum(p.get(k, 0) for p in cyc[m]) / len(cyc[m]) / 1e3:9.1f}  (mediana {st.median(p.get(k, 0) for p in cyc[m]) / 1e3:.1f})")
        # copias por rodada
        t0, t1 = L[0][0], L[-1][0]
        mc = [x for x in MC if t0 <= x[0] < t1]; nr = len(L) - 1
        byk = collections.defaultdict(lambda: [0, 0, 0.0])
        for s, e, b, ck in mc: byk[ck][0] += 1; byk[ck][1] += b; byk[ck][2] += e - s
        print(f"\n  -- copias por rodada ({nr} rodadas): " + "; ".join(f"kind {k}: {v[0]/nr:.1f} copias, {v[1]/nr:.0f} B, {v[2]/nr/1e3:.1f} us" for k, v in sorted(byk.items())))
json.dump(res, open(sys.argv[1].replace(".sqlite", "-summary.json"), "w"))
