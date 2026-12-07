"""Proposta do drafter do King (dflash_run --out) contra a referencia: concordancia por slot e AL do processo.

  python tools/dflash/compare.py HK_DIR RUN.bin [OUTRO ...] [--ref REF.npz] [--k 3]
      RUN.bin / OUTRO: saidas do dflash_run (o primeiro e a base da concordancia, ou o --ref se dado);
      REF.npz: referencia com chaves turn, P, d (e u1): o ref_run.py run (ganchos bf16) ou o res/<nome>.npz do estudo.
      Para cada um: AL `proc` (report.py) para k = 1, 3, 5, 7 com y = token gerado (greedy), e a concordancia dos ids
      com a referencia nos k primeiros slots (ancoras com os k slots dentro da geracao).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hook import read  # noqa: E402
from report import proc  # noqa: E402

KS = (1, 3, 5, 7)


def load_run(path):
    b = np.fromfile(path, np.uint32)
    assert b[:1].tobytes() == b"DFR1", path
    k, na = int(b[1]), int(b[2])
    r = b[3:3 + na * 10].reshape(na, 10)
    d = r[:, 3:].astype(np.int64)
    d[d == 0xFFFFFFFF] = -1
    return dict(turn=r[:, 0].astype(np.int64), P=r[:, 1].astype(np.int64), n=r[:, 2].astype(np.int64), d=d, k=k)


def with_y(r, toks):
    """y [N, 7] (token gerado em P + j) e ok (P + j <= n - 1)."""
    pos = r["P"][:, None] + np.arange(1, 8)
    ok = pos <= (r["n"][:, None] - 1)
    y = np.stack([toks[t][np.minimum(p, len(toks[t]) - 1)] for t, p in zip(r["turn"], pos)])
    return dict(r, y=y, ok=ok)


def key(r):
    return {(int(t), int(p)): i for i, (t, p) in enumerate(zip(r["turn"], r["P"]))}


def main(hkdir, runs, ref=None, kk=3):
    files = sorted([f for f in os.listdir(hkdir) if f.endswith(".hk")], key=lambda f: int(f[1:-3]))
    toks = [read(os.path.join(hkdir, f))["toks"] for f in files]
    rs = [(os.path.basename(p), with_y(load_run(p), toks)) for p in runs]
    base = None
    if ref:
        z = np.load(ref)
        base = (os.path.basename(ref), with_y(dict(turn=z["turn"], P=z["P"], n=z["n"], d=z["d"]), toks))
        rs = [base] + rs
    else:
        base = rs[0]
    kb = key(base[1])
    for name, r in rs:
        hit = (r["d"] == r["y"]) & r["ok"]
        als = " ".join(f"k{k} {proc(r, k, hit):.3f}" for k in KS)
        # concordancia com a base nas ancoras comuns e nos kk primeiros slots validos
        idx = [(i, kb[(int(t), int(p))]) for i, (t, p) in enumerate(zip(r["turn"], r["P"])) if (int(t), int(p)) in kb]
        a = np.array([i for i, _ in idx])
        b = np.array([j for _, j in idx])
        full = r["ok"][a, kk - 1]
        same = (r["d"][a, :kk] == base[1]["d"][b, :kk])[full]
        print(f"{name:40s} ancoras {len(r['P']):6d}  AL proc: {als}  | = base nos {kk} slots: "
              f"{same.all(1).mean() * 100:6.2f}% das ancoras, {same.mean() * 100:6.2f}% dos ids, slot 1 {same[:, 0].mean() * 100:6.2f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    if "--ref" in a:
        i = a.index("--ref")
        kw["ref"] = a[i + 1]
        del a[i:i + 2]
    if "--k" in a:
        i = a.index("--k")
        kw["kk"] = int(a[i + 1])
        del a[i:i + 2]
    main(a[0], a[1:], **kw)
