"""Generates crates/king-quant/src/iq_grids.rs from llama.cpp ggml-common.h (the IQ1/IQ2/IQ3 grids)."""
import re
import sys

src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()
TABLES = [("uint8_t", "kmask_iq2xs", "u8"), ("uint8_t", "ksigns_iq2xs", "u8"), ("uint64_t", "iq2xxs_grid", "u64"),
          ("uint64_t", "iq2xs_grid", "u64"), ("uint64_t", "iq2s_grid", "u64"), ("uint32_t", "iq3xxs_grid", "u32"),
          ("uint32_t", "iq3s_grid", "u32"), ("uint64_t", "iq1s_grid", "u64")]
lines = ["//! IQ1/IQ2/IQ3 grids, generated from llama.cpp `ggml/src/ggml-common.h` (MIT, see THIRD_PARTY.md)",
         "//! by tools/quantgold/mkgrids.py; do not edit.", ""]
for cty, name, rty in TABLES:
    m = re.search(r"GGML_TABLE_BEGIN\(" + cty + r", " + name + r", (\w+)\)(.*?)GGML_TABLE_END\(\)", text, re.S)
    body = re.sub(r"//[^\n]*", "", m.group(2))
    vals = [v.strip() for v in body.replace("\n", " ").split(",") if v.strip()]
    vals = [int(v.rstrip("uUlL"), 0) for v in vals]
    n = len(vals)
    size = m.group(1)
    want = 2048 if size == "NGRID_IQ1S" else int(size)
    assert n == want, (name, n, want)
    w = {"u8": 2, "u32": 8, "u64": 16}[rty]
    per = {"u8": 16, "u32": 8, "u64": 4}[rty]
    lines.append(f"pub(crate) const {name.upper()}: [{rty}; {n}] = [")
    for i in range(0, n, per):
        lines.append("    " + ", ".join(f"0x{v:0{w}x}" for v in vals[i:i + per]) + ",")
    lines.append("];")
    lines.append("")
open(out, "w", newline="\n").write("\n".join(lines))
print("ok", out)
