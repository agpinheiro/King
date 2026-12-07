"""Extrai do GGUF do alvo o que o drafter DFlash2 empresta (docs/dflash2-aceitacao.md): a cabeca (output.weight, Q6_K), o
embedding (token_embd, Q5_K) e o HC_MIX da cabeca (output_hc_*), desquantizados pelo gguf-py do llama.cpp local. Para
o teste de leitura do gancho (accept.py --variant mix), tambem o HC_MIX de atencao das camadas 20, 24, 28, 32 e 36
(mix<il>_norm/down/up.npy; do down_inject so as 256 linhas do down).

Uso: python tools/dflash/weights.py GGUF_SHARD1 CACHE_DIR [GGUF_PY_DIR]
Grava CACHE_DIR/head.npy (f32: a cabeca decide o argmax e tem que ser a do King) e embd.npy (f16), os dois
[248320, 2048], e hc_norm/hc_down/hc_up.npy (f32). Leva menos de um minuto, uma vez.
"""
import os
import sys

import numpy as np

SHARD, CACHE = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else "E:/DEV/turboquant/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

os.makedirs(CACHE, exist_ok=True)
r = GGUFReader(SHARD)
t = {x.name: x for x in r.tensors}
for name, out, dt in [("output_hc_norm.weight", "hc_norm", np.float32), ("output_hc_down.weight", "hc_down", np.float32),
                      ("output_hc_up.weight", "hc_up", np.float32), ("output.weight", "head", np.float32),
                      ("token_embd.weight", "embd", np.float16)] + [
                      (f"blk.{il}.hc_attn_{a}.weight", f"mix{il}_{b}", np.float32)
                      for il in (20, 24, 28, 32, 36) for a, b in (("norm", "norm"), ("down_inject", "down"), ("up", "up"))]:
    path = os.path.join(CACHE, out + ".npy")
    if os.path.exists(path):
        continue
    x = t[name]
    rows = x.data.shape[0]
    if x.data.ndim == 1:
        w = np.asarray(x.data, dtype=np.float32)
    else:
        # em fatias de linhas: a matriz inteira em f32 no meio do caminho seria 2 GiB a mais
        w = np.empty((rows, int(x.shape[0])), dtype=dt)
        step = 8192
        for i in range(0, rows, step):
            w[i:i + step] = dequantize(x.data[i:i + step], x.tensor_type).astype(dt)
    if name.endswith("down_inject.weight"):
        w = w[:256]
    np.save(path, w.astype(dt))
    print(name, x.tensor_type.name, w.shape, w.dtype, flush=True)
