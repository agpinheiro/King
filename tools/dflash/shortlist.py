"""Lista curta da cabeca do DFlash2 (crates/king-model/src/dflash/shortlist.bin) e a avaliacao offline dela.

  python tools/dflash/shortlist.py build --n 49152 --out crates/king-model/src/dflash/shortlist.bin \
      [--corpus counts.u64 ...] [--seqs logs/dflash/seqs]
      Frequencia = media das fontes, cada uma normalizada para soma 1: cada --corpus (u64 [vocab], do
      `vocab_freq`) e os fluxos gerados pelo alvo (logs/dflash/seqs/*.seq, prompt + resposta). Lista = os N mais
      frequentes (empate: menor id) + os ids >= 248044 (especiais); bitmap [vocab / 8] (bit i % 8 do byte i / 8).

  python tools/dflash/shortlist.py eval --n 32768,49152,65536 [--corpus ...] [--seqs ...] [--king DIR]
      Deixa uma tarefa de fora: a lista sai das outras 7 (fluxos) + corpus, e o AL proc do drafter do King
      (logs/dflash2/king/int8-sel0 por padrao) e recalculado com os slots cujo id esta fora da lista + contexto como
      rejeitados (pessimista: o substituto da lista curta poderia acertar).
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

V = 248320
SPEC = 248044


def seq_counts(seqs):
    cnt = {}
    for f in glob.glob(os.path.join(seqs, "*.seq")):
        t = os.path.basename(f).split("-")[0]
        c = cnt.setdefault(t, np.zeros(V))
        for line in open(f).read().split("\n"):
            if line.strip():
                np.add.at(c, np.array(line.split(), np.int64), 1.0)
    return cnt


def freq(corpus, cnt, skip=None):
    src = [np.fromfile(p, np.uint64).astype(np.float64) for p in corpus]
    s = sum(v for k, v in cnt.items() if k != skip)
    if not isinstance(s, int):
        src.append(s)
    return sum(x / x.sum() for x in src) / len(src)


def rank_of(f):
    order = np.lexsort((np.arange(V), -f))
    r = np.empty(V, np.int64)
    r[order] = np.arange(V)
    return r


def build(n, out, corpus, seqs):
    r = rank_of(freq(corpus, seq_counts(seqs)))
    inl = (r < n) | (np.arange(V) >= SPEC)
    np.packbits(inl, bitorder="little").tofile(out)
    print(f"{out}: {inl.sum()} ids ({n} mais frequentes + {V - SPEC} especiais)")


def evaluate(ns, corpus, seqs, kdir, hdir):
    from compare import load_run, with_y
    from report import proc
    cnt = seq_counts(seqs)
    for task in sorted(os.listdir(hdir)):
        r = rank_of(freq(corpus, cnt, skip=task.split("-")[0]))
        files = sorted([f for f in os.listdir(f"{hdir}/{task}") if f.endswith(".hk")], key=lambda f: int(f[1:-3]))
        toks = []
        for f in files:
            b = open(f"{hdir}/{task}/{f}", "rb").read()
            toks.append(np.frombuffer(b, np.uint32, int(np.frombuffer(b, np.uint32, 8)[4]), 32).astype(np.int64))
        run = with_y(load_run(f"{kdir}/{task}.bin"), toks)
        d, y, ok = run["d"], run["y"], run["ok"]
        hit = (d == y) & ok
        hot = np.zeros_like(d, bool)
        for i, (t, p) in enumerate(zip(run["turn"], run["P"])):
            hot[i] = np.isin(d[i], toks[t][:p + 1])
        out = []
        for n in ns:
            inl = (r[np.maximum(d, 0)] < n) | (d >= SPEC) | hot
            h2 = hit & inl
            out.append(f"N {n}: fora {100 * (~inl & ok).sum() / ok.sum():.2f}% k3 {proc(run, 3, h2):.3f} k7 {proc(run, 7, h2):.3f}")
        print(f"{task:22s} k3 {proc(run, 3, hit):.3f} k7 {proc(run, 7, hit):.3f} | " + " | ".join(out), flush=True)


def main(a):
    cmd, a = a[0], a[1:]
    kw = dict(corpus=[], seqs="logs/dflash/seqs", n="49152", out=None, king="logs/dflash2/king/int8-sel0", hooks="logs/dflash2/hooks")
    while a:
        k, v = a[0][2:], a[1]
        if k == "corpus":
            kw["corpus"].append(v)
        else:
            kw[k] = v
        a = a[2:]
    if cmd == "build":
        build(int(kw["n"]), kw["out"], kw["corpus"], kw["seqs"])
    else:
        evaluate([int(x) for x in kw["n"].split(",")], kw["corpus"], kw["seqs"], kw["king"], kw["hooks"])


if __name__ == "__main__":
    main(sys.argv[1:])
