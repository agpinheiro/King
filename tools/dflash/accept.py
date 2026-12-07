"""Estudo de aceitacao do DFlash2 sobre o King (docs/dflash2-aceitacao.md), offline e com teacher-forcing.

  python tools/dflash/accept.py prep RUNS SEQS
      cada RUNS/<tarefa>-<modo>.json (tools/dflash/gen.py) vira SEQS/<tarefa>-<modo>.seq, uma linha por turno
      (`n_prompt id ...`), a entrada do dflash_dump
  python tools/dflash/accept.py run DUMPS OUT.npz MODO [--variant mix] [--limit N] [--weights DIR] [--cache DIR]
      roda o drafter de referencia (dflash_ref.py) em toda ancora da geracao dos turnos DUMPS/t*.bin e grava, por ancora
      e slot, o que a analise precisa. MODO: greedy | samp (T 0,6 / top-k 20 / top-p 0,95) | t1 (T 1, sem corte)
      --variant: mix (padrao com dump --full) | mean (padrao sem --full) | s0..s3 (uma corrente) | prev (camadas 18, 22, ... em vez de 19, 23, ...)
                | mix (o HC_MIX de atencao da camada seguinte, a entrada que a camada 20, 24, ... de fato le)

Ancora P (token da posicao P ja conhecido, gerado): o drafter le os estados do alvo nas posicoes < P e propoe d_1..d_7
para as posicoes P+1..P+7; y_j = o token que o alvo de fato gerou ali. Guardado por ancora e slot:
  d (caminho greedy do seletor), u1 (top-1 da cabeca sem seletor), y, ok (y existe), e, nos modos amostrados,
  pd = p(d_j), py = p(y_j), qy = q_j(y_j) e tv = sum_c min(p(c), q_j(c)), com p a distribuicao do alvo depois dos
  cortes do sample.rs na posicao P+j-1 (prefixo real) e q_j a do caminho amostrado do seletor a temperatura do modo,
  na linha do predecessor y_{j-1} (o que vale quando os anteriores foram aceitos).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash_ref import BLOCK, D, WIN, Drafter, hc_mix  # noqa: E402

MODES = {"greedy": None, "samp": (0.6, 20, 0.95), "t1": (1.0, 0, 1.0)}
CUT = 25.0   # sample.rs: logit/T mais de 25 abaixo do maximo fica de fora


def prep(runs, seqs):
    os.makedirs(seqs, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(runs, "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        with open(os.path.join(seqs, os.path.basename(f)[:-5] + ".seq"), "w") as o:
            for t in d["turns"]:
                if len(t["ids"]) >= 2:
                    o.write(" ".join(map(str, [len(t["prompt_ids"])] + t["prompt_ids"] + t["ids"])) + "\n")


def load(path):
    b = open(path, "rb").read()
    h = np.frombuffer(b, np.uint32, 8)
    assert bytes(b[:4]) == b"DFL2", path
    np_, d0, n, full, nl = (int(x) for x in h[2:7])
    o = 32
    lay = np.frombuffer(b, np.uint32, nl, o); o += 4 * nl
    toks = np.frombuffer(b, np.uint32, n, o).astype(np.int64); o += 4 * n
    m = n - 1 - d0
    am = np.frombuffer(b, np.uint32, m, o).astype(np.int64); o += 4 * m
    F = 4 * D if full else D
    feat = np.frombuffer(b, np.float16, m * nl * F, o).reshape(m, nl, F); o += 2 * m * nl * F
    r39 = np.frombuffer(b, np.float16, m * 4 * D, o).reshape(m, 4 * D)
    return dict(np=np_, d0=d0, n=n, full=full, lay=list(lay), toks=toks, am=am, feat=feat, r39=r39)


def features(t, variant, cache="logs/dflash/cache"):
    """[m, 5, 2048] f32 conforme a leitura do gancho."""
    lay, f = t["lay"], t["feat"]
    want = [18, 22, 26, 30, 34] if variant == "prev" else [19, 23, 27, 31, 35]
    sel = f[:, [lay.index(x) for x in want]].astype(np.float32)
    if not t["full"]:
        assert variant == "mean", "variante sem dump --full"
        return torch.from_numpy(sel)
    s = sel.reshape(sel.shape[0], 5, 4, D)
    if variant == "mix":
        out = []
        for i, il in enumerate(want):
            w = [torch.from_numpy(np.load(f"{cache}/mix{il + 1}_{n}.npy")) for n in ("norm", "down", "up")]
            out.append(hc_mix(torch.from_numpy(np.ascontiguousarray(sel[:, i])), *w))
        return torch.stack(out, 1)
    if variant in ("mean", "prev"):
        return torch.from_numpy(s.mean(2))
    return torch.from_numpy(np.ascontiguousarray(s[:, :, int(variant[1])]))


def dist(L, params):
    """Distribuicao do sample.rs sobre uma linha de logits por linha: devolve (ids [R, K], p [R, K]) dos tokens com
    p > 0, ou, sem top-k, (None, logp [R, V])."""
    T, k, tp = params
    mx = L.max(-1, keepdim=True).values
    if k == 0:
        z = (L - mx) / T
        z = z.masked_fill(L < mx - CUT * T, float("-inf"))
        assert tp >= 1.0
        return None, z - torch.logsumexp(z, -1, keepdim=True)
    v, ids = torch.topk(L, k, -1)                       # ordenado, decrescente
    e = torch.exp((v - mx) / T) * (v >= mx - CUT * T)
    s = e.sum(-1, keepdim=True)
    keep = torch.ones_like(e, dtype=torch.bool)
    if tp < 1.0:
        acc = e.cumsum(-1)
        first = (acc >= tp * s).float().argmax(-1, keepdim=True)   # primeiro indice que passa do limite
        keep = torch.arange(k)[None, :] <= first
    e = e * keep
    return ids, e / e.sum(-1, keepdim=True)


def prob_of(dd, ids):
    """p dos tokens `ids` [R, J] na distribuicao `dd` (de `dist`), linha a linha."""
    kid, p = dd
    if kid is None:
        return torch.exp(p.gather(-1, ids))
    hit = ids[:, :, None] == kid[:, None, :]
    return (hit * p[:, None, :]).sum(-1)


def run(dumps, out, mode, variant=None, limit=None, weights=None, cache=None, bs=32):
    params = MODES[mode]
    dr = Drafter(weights or "E:/models/Qwen4-35B-A3B-Dflash2/model.safetensors", cache or "logs/dflash/cache")
    res = {k: [] for k in ("turn", "P", "n", "d", "u1", "y", "ok", "pd", "py", "qy", "tv", "ycand")}
    san = dict(pos=0, king_eq_py=0, py_eq_next=0)
    files = sorted(glob.glob(os.path.join(dumps, "t*.bin")), key=lambda f: int(os.path.basename(f)[1:-4]))
    t0 = time.time()
    na = 0
    for ti, f in enumerate(files):
        t = load(f)
        variant = variant or ("mix" if t["full"] else "mean")
        d0, n, toks = t["d0"], t["n"], t["toks"]
        cpos = torch.arange(d0, n - 1)
        kv = dr.context(features(t, variant, cache or "logs/dflash/cache"), cpos)
        r0 = max(t["np"] - 1, d0) - d0                    # primeira linha cuja distribuicao interessa
        c = torch.zeros(n - 1 - d0, D)
        c[r0:] = dr.target_c(torch.from_numpy(t["r39"][r0:].astype(np.float32)))
        Ps = np.arange(t["np"], n - 1)
        if limit:
            Ps = Ps[:max(0, limit - na)]
        for b0 in range(0, len(Ps), bs):
            P = torch.from_numpy(Ps[b0:b0 + bs])
            A = len(P)
            lo, hi = max(int(P[0]) - WIN, d0), int(P[-1])
            sl = slice(lo - d0, hi - d0)
            hs = dr.block(toks[P.numpy()], P, [(k[sl], v[sl]) for k, v in kv], cpos[sl])
            cand, U, S = dr.select(hs[:, 1:], toks[P.numpy()])
            idx = Drafter.walk(S)
            dd = cand.gather(-1, idx[..., None])[..., 0]
            jj = torch.arange(1, BLOCK)
            pos = P[:, None] + jj                                       # posicao proposta
            ok = pos <= n - 1
            y = torch.from_numpy(toks[np.minimum(pos.numpy(), n - 1)])
            # distribuicao do alvo nas linhas P-1 .. P+6 (prefixo real)
            rows = torch.arange(int(P[0]) - 1, int(P[-1]) + BLOCK - 1).clamp(max=n - 2) - d0
            Lt = dr.logits(c[rows])
            am = Lt.argmax(-1)
            ri = (pos - 1 - d0) - rows[0]                                # [A, 7] linha de Lt de cada slot
            ri = ri.clamp(max=len(rows) - 1)
            # sanidade: argmax da cabeca em python na posicao P-1 de cada ancora, contra o King e contra o token gerado
            kp = am[(P - 1 - d0) - rows[0]]
            san["pos"] += A
            san["king_eq_py"] += int((kp == torch.from_numpy(t["am"][(P - 1 - d0).numpy()])).sum())
            san["py_eq_next"] += int((kp == torch.from_numpy(toks[P.numpy()])).sum())
            ycand = (cand == y[..., None]).any(-1)
            res["turn"].append(np.full(A, ti)); res["P"].append(P.numpy()); res["n"].append(np.full(A, n))
            for k, v in (("d", dd), ("u1", cand[..., 0]), ("y", y), ("ok", ok), ("ycand", ycand)):
                res[k].append(v.numpy())
            if params is not None:
                T = params[0]
                ddist = dist(Lt, params)
                # p dos candidatos, de d e de y em cada slot: [A, 7, 18]
                ids = torch.cat([cand, dd[..., None], y[..., None]], -1)
                pr = torch.zeros(A, BLOCK - 1, ids.shape[-1])
                for j in range(BLOCK - 1):
                    sub = (ddist[0][ri[:, j]] if ddist[0] is not None else None, ddist[1][ri[:, j]])
                    pr[:, j] = prob_of(sub, ids[:, j])
                pc, pd, py = pr[..., :-2], pr[..., -2], pr[..., -1]
                # q do caminho amostrado, ao longo de y: slot 1 da ancora; slot j da linha de y_{j-1}
                yi = (cand == y[..., None]).float().argmax(-1)                 # indice de y no top-16 (lixo se nao esta)
                rowsS = [S[:, 0, 0]] + [S[torch.arange(A), j, yi[:, j - 1]] for j in range(1, BLOCK - 1)]
                q = torch.softmax(torch.stack(rowsS, 1) / T, -1)                # [A, 7, 16]
                qy = (q * (cand == y[..., None])).sum(-1)
                tv = torch.minimum(pc, q).sum(-1)
                for k, v in (("pd", pd), ("py", py), ("qy", qy), ("tv", tv)):
                    res[k].append(v.numpy())
            na += A
        if limit and na >= limit:
            break
        print(f"{os.path.basename(f)}: {len(Ps)} ancoras, {time.time() - t0:.0f} s", flush=True)
    out_d = {k: np.concatenate(v) for k, v in res.items() if v}
    out_d.update({f"san_{k}": np.array(v) for k, v in san.items()})
    np.savez_compressed(out, **out_d)
    print(f"{out}: {na} ancoras em {time.time() - t0:.0f} s; argmax(cabeca python) = King em {san['king_eq_py']}/{san['pos']}, "
          f"= proximo token em {san['py_eq_next']}/{san['pos']}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        prep(a[1], a[2])
    elif a[0] == "run":
        kw = {}
        for i in range(4, len(a), 2):
            kw[a[i].lstrip("-")] = int(a[i + 1]) if a[i] == "--limit" else a[i + 1]
        torch.set_grad_enabled(False)
        run(a[1], a[2], a[3], **kw)
