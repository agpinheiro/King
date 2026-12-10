# king-convert

`king-convert` rewrites any `qwen4exp` GGUF (Qwen4-35B-A3B in any llama.cpp quantization) with exactly the tensor types
the King Engine runs: the layout of `Qwen4-35B-A3B-UD-IQ4_XS`, two shards, 1 = weights, 2 = the PLE table. The King
Engine has kernels only for those types (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32), so a model in another quantization
(UD-Q4_K_M, Q8_0, BF16...) runs in King after this conversion.

## Use

```
cargo build --release -p king-quant --bin king-convert

king-convert INPUT.gguf OUTPUT [--imatrix FILE] [--threads N] [--dry-run] [--force] [--no-link]
```

- `INPUT`: the first shard (`<name>-00001-of-0000N.gguf`) or the only file. The other shards are found by name.
- `OUTPUT`: `<name>-00001-of-00002.gguf` (shard 2 gets the same name with `00002`), or an existing directory, where it
  writes `<input name>-KING-00001-of-00002.gguf` and `-00002-`.
- `--imatrix FILE`: importance matrix, a GGUF from `llama-imatrix` or the legacy `.dat`. Used exactly as `llama-quantize`
  uses it (see below).
- `--threads N`: quantization threads (default: all cores).
- `--dry-run`: checks everything and prints the plan (per type pair, how many tensors are copied or requantized) and the
  output sizes. Writes nothing.
- `--force`: overwrites output files that exist.
- `--no-link`: writes every shard. Without it, an output shard identical to an input shard (same header, same tensors,
  everything copied) is a hard link to it (or a copy, when the link fails, e.g. across disks).

Example (UD-Q4_K_M to the King types):

```
king-convert E:/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf E:/models/king-convert/Qwen4-35B-A3B-KING-00001-of-00002.gguf
king --model E:/models/king-convert/Qwen4-35B-A3B-KING-00001-of-00002.gguf --bench 128
```

## What it does

- The target of each tensor (type, shape, shard) is the table `crates/king-quant/src/bin/king-convert/king_types.txt`,
  generated once from the reference GGUF and embedded in the binary. The input must have the architecture `qwen4exp`,
  exactly the 912 tensors of the table, with the same shapes; otherwise it stops and says which tensor and why. An input
  type it cannot read also stops it, naming the tensor and the type (it reads F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q2_K..Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS: every type of the Unsloth UD
  files, the low ones such as UD-Q2_K_XL and UD-IQ1_S..UD-IQ3_S included).
- A tensor already in its target type is copied byte for byte. The others are dequantized to f32 and quantized again by
  a bit-exact port of the llama.cpp quantizers (`crates/king-quant/src/quantize.rs`).
- Metadata: all keys of the input are kept, in order, with `split.*` rewritten, `general.file_type = 30` (IQ4_XS, as the
  reference) and, if anything was requantized, a `king.convert` key saying from what. Alignment is the input's
  (`general.alignment`, default 32).
- Streaming: the input is memory-mapped, the output is written in order through a buffer, the requantized tensors in
  64 MiB slabs over all threads. Each shard is written to `<name>.part` and renamed when complete. Afterwards the output is
  opened again with the full GGUF validation and checked against the table. It prints progress, the time, GiB/s and the
  peak RAM.

## Importance matrix

The K and IQ4 quantizers give better results with an imatrix (the per-column mean of x² over a calibration text). Unsloth
quantized the UD files with `imatrix_unsloth.gguf` from `huggingface.co/unsloth/Qwen4-35B-A3B-GGUF`: the input's metadata
names it (`quantize.imatrix.file`), and `king-convert` prints the file and the repo when `--imatrix` is missing. It does not
download anything.

Without `--imatrix` the result is what `llama-quantize` gives without one (`quantize_row_*_ref`); with it, what
`llama-quantize --imatrix` gives (`quantize_row_*_impl`). Q8_0, F16 and BF16 do not use it. The values are those of
llama.cpp: GGUF `in_sum2 / counts` per matrix (1 where the count is 0), `.dat` `sums / ncall`; a non-finite value or a
size that is not `ne0 * n_expert` is an error. From UD-Q4_K_M, 104 of the 215 requantized tensors are
experts that go to IQ4_XS or Q4_K, where the imatrix matters most; without it the result measured slightly worse than
Unsloth's own UD-IQ4_XS (below), inside the noise of the test.

## Validation

- `cargo test -p king-quant`: `tests/quantize_gold.rs` checks the quantizers (8 types, with and without imatrix) and
  the dequantizers (21 types) against hashes made by llama.cpp's own `ggml-base` (`tools/quantgold`, `quantgold synth`).
- `tools/quantgold`: `quantgold model OUT.gguf IN.gguf [IN2...]` checks a converted file tensor by tensor against
  `ggml_quantize_chunk` (no imatrix) on the input dequantized by ggml: a copied tensor must be byte-identical, a
  requantized one byte-identical to what llama.cpp gives.
- Converting UD-IQ4_XS itself must give the same bytes (everything copied, with the default both shards are hard links).

## Measured (2026-12-09, RTX 3090, models on a disk that reads ~80 MB/s)

| | UD-Q4_K_M -> King (no imatrix) | UD-IQ4_XS (reference) |
|---|---|---|
| conversion | 453 s, shard 1 written (19.11 GiB), shard 2 hard linked; peak RAM 0.21 GiB private | as input: 0.1 s, both shards hard linked; with `--no-link` 378 s and byte-identical files |
| tensors | 696 copied, 215 requantized, all 911 of shard 1 identical to llama.cpp (`quantgold model`) | 912 copied |
| `king --ppl logs/novel.txt --ctx 4096 --chunks 5` | 4.5308 +/- 0.106 | 4.5252 +/- 0.107 |
| `king --check golden/greedy1000` (golden made from UD-IQ4_XS) | top-1 849/1000 | top-1 906/1000 |
| `king --bench 128` | 211.0 t/s | 208.1 t/s |

The time is mostly the disk: a pure copy runs at its ~80 MB/s, and an expert tensor requantized Q4_K -> IQ4_XS takes
~4.6 s, of which reading its ~150 MB and writing ~140 MB at that speed alone would be ~3.7 s (an estimate, not profiled). The golden check compares with tokens of the other model, so a lower
agreement is expected; the PPL is the measure of quality.
