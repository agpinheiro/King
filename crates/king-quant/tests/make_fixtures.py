"""Regenerate tests/fixtures/*.{q,f32}: raw quantized rows + gguf-py's dequantized f32.
Run: python -I crates/king-quant/tests/make_fixtures.py   (reads memmaps, only a few rows).
Env: KING_MODEL = first shard (...-00001-of-00002.gguf); LLAMA_CPP = llama.cpp checkout (for gguf-py)."""
import sys, os
sys.path.insert(0, os.path.join(os.environ["LLAMA_CPP"], "gguf-py"))
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

M = os.environ["KING_MODEL"].replace("-00001-of-", "-%05d-of-")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
# (fixture name, shard, tensor, rows)
JOBS = [
    ("q5_k", 1, "blk.0.attn_qkv_gate.weight", 3),
    ("q8_0", 1, "blk.0.ssm_out.weight", 3),
    ("q6_k", 1, "blk.0.hc_attn_up.weight", 8),
    ("q4_k", 1, "blk.0.ffn_down_exps.weight", 4),
    ("iq4_xs", 1, "blk.0.ffn_gate_exps.weight", 3),
    ("iq4_nl", 2, "per_layer_token_embd.weight", 4),
    ("bf16", 1, "blk.3.indexer.k_proj.weight", 3),
    ("f16", 1, "blk.1.ple_conv1d.weight", 256),
    ("f32", 1, "blk.0.ssm_conv1d.weight", 256),
]
readers = {}
def find(shard, name):
    for s in ([shard] if shard else [1, 2]):
        r = readers.setdefault(s, GGUFReader(M % s))
        for t in r.tensors:
            if t.name == name:
                return t
    raise SystemExit("tensor not found: " + name)

os.makedirs(OUT, exist_ok=True)
for fx, shard, name, rows in JOBS:
    t = find(shard, name)
    n = int(t.shape[0])  # ggml ne0 = row length
    d = t.data  # memmap view; slicing reads only the touched pages
    if d.dtype == np.uint8:
        raw = np.ascontiguousarray(d.reshape(-1, d.shape[-1])[:rows])
    else:  # F32/F16 come typed
        raw = np.ascontiguousarray(d.reshape(-1, n)[:rows])
    f32 = dequantize(raw, t.tensor_type).astype(np.float32).reshape(rows, n)
    raw.tofile(os.path.join(OUT, fx + ".q"))
    f32.tofile(os.path.join(OUT, fx + ".f32"))
    print(f"{fx}: {name} {t.tensor_type.name} n={n} rows={rows} raw={raw.nbytes}B")
