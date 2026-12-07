"""Referencia (dflash_ref.py, CPU f32) sobre os ganchos bf16 do hook.py: o mesmo dado que o drafter do King le do anel.

  python tools/dflash/ref_run.py trace HK P GPU_DIR [--k 3]
      ancora P do arquivo HK: estado h depois de cada camada, hs, top-16 e K/V do contexto em P - 1, contra o que o
      dflash_run --trace gravou em GPU_DIR. Imprime o erro por camada.
  python tools/dflash/ref_run.py run HK_DIR OUT.npz [--limit N]
      teacher-forcing em toda ancora (como o accept.py, sem a distribuicao do alvo): d (caminho greedy do seletor) e
      u1 (top-1 da cabeca) por ancora e slot, para o compare.py.
  python tools/dflash/ref_run.py fixture HK P OUT_DIR [--ctx 16] [--k 3]
      fixture pequena do teste de GPU (crates/king-model/tests/dflash.rs): os ganchos de ctx posicoes antes de P
      (hook.bf16, u16 cru) e o que a referencia da com so esse contexto (.npy f32/i32: h por camada, hs, candidatos,
      ids, top-1 da cabeca, K/V da ultima posicao do contexto).
Pesos de E:/models/Qwen4-35B-A3B-Dflash2 (KING_DFLASH2), cabeca e embeddings do cache do weights.py (--cache).
"""
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dflash_ref import BLOCK, D, HD, MASK, NH, NKV, WIN, Drafter, conv, rms, rope  # noqa: E402
from hook import bf16_to_f32, read  # noqa: E402

WEIGHTS = os.environ.get("KING_DFLASH2", "E:/models/Qwen4-35B-A3B-Dflash2")
if os.path.isdir(WEIGHTS):
    WEIGHTS = os.path.join(WEIGHTS, "model.safetensors")


def block_trace(dr, anchor, P, kv, cpos):
    """Drafter.block para uma ancora, guardando h depois de cada camada. Devolve (h por camada [5, 8, D], hs [8, D])."""
    x = dr.embed([anchor] * BLOCK)
    x[1:] = dr.embed([MASK])[0]
    x = x[None]
    bpos = torch.tensor([P])[:, None] + torch.arange(BLOCK)
    dq = bpos[:, :, None] - cpos[None, None, :]
    cmask = (cpos[None, None, :] < P) & (dq < WIN)
    bmask = torch.ones(BLOCK, BLOCK, dtype=torch.bool).tril()
    h, out = x, []
    for l, (kc, vc) in zip(dr.L, kv):
        xn = rms(h, l["in"])
        co = (xn @ l["ap"].T).view(1, BLOCK, 2, 2, 128)
        xc = conv(xn, co[:, :, 0], l["ab"][0])
        q = rope(rms((xc @ l["q"].T).view(1, BLOCK, NH, HD), l["qn"]), bpos)
        k = rope(rms((xc @ l["k"].T).view(1, BLOCK, NKV, HD), l["kn"]), bpos)
        v = (xc @ l["v"].T).view(1, BLOCK, NKV, HD)
        rep = NH // NKV
        sc = torch.einsum("ajhd,nhd->ajhn", q, kc.repeat_interleave(rep, 1)) * HD ** -0.5
        sb = torch.einsum("ajhd,akhd->ajhk", q, k.repeat_interleave(rep, 2)) * HD ** -0.5
        sc = sc.masked_fill(~cmask[:, :, None, :], float("-inf"))
        sb = sb.masked_fill(~bmask[None, :, None, :], float("-inf"))
        p = torch.softmax(torch.cat([sc, sb], -1), -1)
        N = kc.shape[0]
        o = torch.einsum("ajhn,nhd->ajhd", p[..., :N], vc.repeat_interleave(rep, 1)) + \
            torch.einsum("ajhk,akhd->ajhd", p[..., N:], v.repeat_interleave(rep, 2))
        h = h + conv(o.reshape(1, BLOCK, NH * HD) @ l["o"].T, co[:, :, 1], l["ab"][1])
        xn = rms(h, l["post"])
        co = (xn @ l["mp"].T).view(1, BLOCK, 2, 2, 128)
        xc = conv(xn, co[:, :, 0], l["mb"][0])
        m = (torch.nn.functional.silu(xc @ l["gate"].T) * (xc @ l["up"].T)) @ l["down"].T
        h = h + conv(m, co[:, :, 1], l["mb"][1])
        out.append(h[0].clone())
    return torch.stack(out), rms(h, dr.norm)[0]


def context_for(dr, t, lo, hi):
    """K/V de contexto das posicoes lo .. hi - 1 (ganchos bf16 do arquivo)."""
    feat = bf16_to_f32(np.ascontiguousarray(t["hook"][lo - t["d0"]:hi - t["d0"]]))
    cpos = torch.arange(lo, hi)
    return dr.context(feat, cpos), cpos


def walk_ids(dr, hs, anchor, k):
    cand, U, S = dr.select(torch.cat([hs[None, 1:k + 1], torch.zeros(1, 7 - k, D)], 1), [anchor])
    idx = Drafter.walk(S)
    return cand[0, :k], U[0, :k], cand[0].gather(-1, idx[0][:, None])[:k, 0]


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30)), float((a - b).abs().max())


def trace(hk, P, gdir, k=3, cache="logs/dflash/cache"):
    dr = Drafter(WEIGHTS, cache)
    t = read(hk)
    lo = max(t["d0"], P - WIN + 1)
    kv, cpos = context_for(dr, t, lo, P)
    hl, hs = block_trace(dr, int(t["toks"][P]), P, kv, cpos)
    nb = k + 1
    g = np.fromfile(f"{gdir}/h_layers.f32", np.float32).reshape(5, nb, D)
    gs = np.fromfile(f"{gdir}/hs.f32", np.float32).reshape(nb - 1, D)
    for l in range(5):
        r, m = rel(torch.from_numpy(g[l]), hl[l, :nb])
        print(f"camada {l}: h erro relativo {r:.2e}, max abs {m:.3e}")
    r, m = rel(torch.from_numpy(gs), hs[1:nb])
    print(f"hs (norma final, slots 1..{k}): erro relativo {r:.2e}, max abs {m:.3e}")
    kvg = np.fromfile(f"{gdir}/kv.f16", np.float16).astype(np.float32).reshape(5, 2, 2, HD)
    for l in range(5):
        kr, vr = kv[l][0][-1], kv[l][1][-1]          # posicao P - 1
        print(f"camada {l}: K(P-1) erro relativo {rel(torch.from_numpy(kvg[l, 0]), kr)[0]:.2e}, "
              f"V(P-1) {rel(torch.from_numpy(kvg[l, 1]), vr)[0]:.2e}")
    cand, U, ids = walk_ids(dr, hs, int(t["toks"][P]), k)
    print("ref ids", ids.tolist(), "| gpu", open(f"{gdir}/ids.txt").read().strip())
    print("ref top-16 do slot 1:", cand[0].tolist())


def run(hkdir, out, limit=None, cache="logs/dflash/cache", bs=32):
    dr = Drafter(WEIGHTS, cache)
    res = {x: [] for x in ("turn", "P", "n", "d", "u1")}
    files = sorted(glob.glob(os.path.join(hkdir, "t*.hk")), key=lambda f: int(os.path.basename(f)[1:-3]))
    t0, na = time.time(), 0
    for ti, f in enumerate(files):
        t = read(f)
        d0, n, toks = t["d0"], t["n"], t["toks"]
        kv, cpos = context_for(dr, t, d0, n - 1)
        Ps = np.arange(max(t["np"], d0 + 1), n - 1)
        if limit:
            Ps = Ps[:max(0, limit - na)]
        for b0 in range(0, len(Ps), bs):
            P = torch.from_numpy(Ps[b0:b0 + bs])
            lo, hi = max(int(P[0]) - WIN, d0), int(P[-1])
            sl = slice(lo - d0, hi - d0)
            hs = dr.block(toks[P.numpy()], P, [(a[sl], b[sl]) for a, b in kv], cpos[sl])
            cand, U, S = dr.select(hs[:, 1:], toks[P.numpy()])
            idx = Drafter.walk(S)
            res["d"].append(cand.gather(-1, idx[..., None])[..., 0].numpy())
            res["u1"].append(cand[..., 0].numpy())
            res["turn"].append(np.full(len(P), ti))
            res["P"].append(P.numpy())
            res["n"].append(np.full(len(P), n))
            na += len(P)
        print(f"{f}: {len(Ps)} ancoras, {time.time() - t0:.0f} s", flush=True)
        if limit and na >= limit:
            break
    np.savez_compressed(out, **{x: np.concatenate(v) for x, v in res.items()})


def fixture(hk, P, outd, ctx=16, k=3, cache="logs/dflash/cache"):
    dr = Drafter(WEIGHTS, cache)
    t = read(hk)
    lo = P - ctx
    kv, cpos = context_for(dr, t, lo, P)
    anchor = int(t["toks"][P])
    hl, hs = block_trace(dr, anchor, P, kv, cpos)
    cand, U, ids = walk_ids(dr, hs, anchor, k)
    lg = dr.logits(hs[1:k + 1])
    u1 = lg.argmax(-1)
    os.makedirs(outd, exist_ok=True)
    nb = k + 1
    np.ascontiguousarray(t["hook"][lo - t["d0"]:P - t["d0"]]).astype("<u2").tofile(f"{outd}/hook.bf16")
    np.save(f"{outd}/meta.npy", np.array([P, lo, anchor, k], np.int32))
    np.save(f"{outd}/h_layers.npy", hl[:, :nb].numpy().astype(np.float32))
    np.save(f"{outd}/hs.npy", hs[1:nb].numpy().astype(np.float32))
    np.save(f"{outd}/cand.npy", cand.numpy().astype(np.int32))
    np.save(f"{outd}/ids.npy", ids.numpy().astype(np.int32))
    np.save(f"{outd}/u1.npy", u1.numpy().astype(np.int32))
    np.save(f"{outd}/kv_last.npy", torch.stack([torch.stack([a[-1], b[-1]]) for a, b in kv]).numpy().astype(np.float32))
    print(f"fixture em {outd}: P {P}, contexto {lo}..{P - 1}, ancora {anchor}, ids {ids.tolist()}, u1 {u1.tolist()}")


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = {}
    for flag, conv_ in (("--k", int), ("--limit", int), ("--cache", str), ("--ctx", int)):
        if flag in a:
            i = a.index(flag)
            kw[flag[2:]] = conv_(a[i + 1])
            del a[i:i + 2]
    torch.set_grad_enabled(False)
    if a[0] == "trace":
        trace(a[1], int(a[2]), a[3], **kw)
    elif a[0] == "run":
        run(a[1], a[2], **kw)
    elif a[0] == "fixture":
        fixture(a[1], int(a[2]), a[3], **kw)
