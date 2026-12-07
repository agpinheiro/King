"""Dump do dflash_dump (--full) -> arquivo de gancho compacto, como o King escreve no anel: o HC_MIX de atencao das
camadas 20, 24, 28, 32, 36 (a partir de R das camadas 19, 23, ... e dos pesos mix do cache), em bf16.

  python tools/dflash/hook.py DUMPS_DIR OUT_DIR [--cache logs/dflash/cache]

Por turno DUMPS_DIR/t<k>.bin -> OUT_DIR/t<k>.hk:
  8 u32 (magic "DFH1", versao 1, n_prompt, d0, n_tok, m, 0, 0), tokens u32 [n_tok], gancho bf16 [m][5][2048] das
  posicoes d0 .. d0 + m - 1 (m = n_tok - 1 - d0, como no dump).
Lido pelo crates/king-model/examples/dflash_run.rs e pelo ref_run.py.
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from accept import features, load  # noqa: E402

D = 2048


def write(path, t, hook_bf16):
    with open(path, "wb") as f:
        f.write(np.array([int.from_bytes(b"DFH1", "little"), 1, t["np"], t["d0"], t["n"], hook_bf16.shape[0], 0, 0],
                         np.uint32).tobytes())
        f.write(t["toks"].astype(np.uint32).tobytes())
        f.write(hook_bf16.view(torch.int16).numpy().tobytes())


def read(path):
    b = open(path, "rb").read()
    h = np.frombuffer(b, np.uint32, 8)
    assert bytes(b[:4]) == b"DFH1", path
    np_, d0, n, m = (int(x) for x in h[2:6])
    o = 32
    toks = np.frombuffer(b, np.uint32, n, o).astype(np.int64)
    o += 4 * n
    hk = np.frombuffer(b, np.uint16, m * 5 * D, o).reshape(m, 5, D)
    return dict(np=np_, d0=d0, n=n, m=m, toks=toks, hook=hk)


def bf16_to_f32(u16):
    return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32))


def main(dumps, out, cache="logs/dflash/cache"):
    os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(dumps, "t*.bin")), key=lambda f: int(os.path.basename(f)[1:-4])):
        t = load(f)
        assert t["full"], f"{f}: precisa de dump --full"
        feat = torch.cat([features(dict(t, feat=t["feat"][i:i + 512]), "mix", cache) for i in range(0, t["feat"].shape[0], 512)])
        hk = feat.to(torch.bfloat16).contiguous()
        dst = os.path.join(out, os.path.basename(f)[:-4] + ".hk")
        write(dst, t, hk)
        print(f"{dst}: {hk.shape[0]} posicoes (d0 {t['d0']}, prompt {t['np']}, n {t['n']})", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    if "--cache" in a:
        i = a.index("--cache")
        kw["cache"] = a[i + 1]
        del a[i:i + 2]
    torch.set_grad_enabled(False)
    main(a[0], a[1], **kw)
