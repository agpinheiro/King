"""Compare two dump dirs (or a dump dir and runner outputs): per-tensor max-abs-err, rel-err, cosine.

  python -I compare.py REF_DIR TEST_DIR [--only SUBSTR] [--cos-min 0.999]

Each dir holds <name>.npy files (a step_<k> dir of golden.exe, or a runner dir with the same names).
Names present in only one dir are listed at the end. Exit code 1 if any cosine < --cos-min.
"""
import sys, os
import numpy as np


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); return 2
    ref, tst = a[0], a[1]
    only = a[a.index("--only") + 1] if "--only" in a else None
    cos_min = float(a[a.index("--cos-min") + 1]) if "--cos-min" in a else 0.999
    names = lambda d: {f[:-4] for f in os.listdir(d) if f.endswith(".npy")}
    nr, nt = names(ref), names(tst)
    bad = 0
    print(f"{'tensor':44s} {'shape':18s} {'max_abs':>10s} {'rel':>10s} {'cos':>9s}")
    for n in sorted(nr & nt):
        if only and only not in n:
            continue
        r = np.load(os.path.join(ref, n + ".npy")).astype(np.float64)
        t = np.load(os.path.join(tst, n + ".npy")).astype(np.float64)
        if r.shape != t.shape:
            if r.size != t.size:
                print(f"{n:44s} SHAPE {r.shape} vs {t.shape}"); bad += 1; continue
            t = t.reshape(r.shape)
        d = np.abs(r - t)
        nrm = np.linalg.norm(r) * np.linalg.norm(t)
        cos = float(np.dot(r.ravel(), t.ravel()) / nrm) if nrm > 0 else float(np.array_equal(r, t))
        rel = float(np.linalg.norm(r - t) / (np.linalg.norm(r) or 1.0))
        flag = "  <--" if cos < cos_min else ""
        bad += cos < cos_min
        print(f"{n:44s} {str(r.shape):18s} {d.max():10.3e} {rel:10.3e} {cos:9.6f}{flag}")
    for label, s in (("only in ref", nr - nt), ("only in test", nt - nr)):
        if s and not only:
            print(f"{label} ({len(s)}): {', '.join(sorted(s)[:12])}{' ...' if len(s) > 12 else ''}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
