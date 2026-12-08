"""Prompts de codigo novo com 2k-10k tokens de contexto (o caso da sessao do usuario: pedido de codigo com um arquivo do
projeto no contexto, raciocinio off). Gera OUT/<nome>.txt no formato dos prompts de logs/at/prompts (o collect.py tira
so a mensagem do usuario). Os arquivos de contexto sao os deste repositorio no commit atual.

Uso: mk_code.py OUT_DIR
"""
import os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CASES = {
    "code-py2k": ("tools/dflash/ref_run.py", "python",
                  "Using the same conventions as the file above, write a new Python module `trace_tools.py` that implements: "
                  "a reader for a binary trace file (header: magic b'KTRC', u32 version, u32 count; then `count` records of "
                  "u32 position, u8 slot, f32 p1, f32 margin, u8 accepted), a class `Running` with streaming mean, variance "
                  "and P-square quantile estimation, a CLI with argparse and two subcommands (`summary`, `histogram`), and a "
                  "unittest test suite. Reply with the code only."),
    "code-rs4k": ("crates/king-model/src/dflash/target.rs", "rust",
                  "Following the style of the code above, write a new Rust module `lru.rs` implementing a generic "
                  "`LruCache<K: Hash + Eq + Clone, V>` backed by a Vec arena with an index-based doubly linked list (no "
                  "unsafe): `new(cap)`, `get`, `get_mut`, `put` (returns the evicted entry), `remove`, `len`, `iter` from most "
                  "to least recent, and a `#[cfg(test)]` module with eight tests. Reply with the code only."),
    "code-rs6k": ("crates/king-server/src/sample.rs", "rust",
                  "Write a new Rust module `json_guard.rs` for constrained sampling: a `JsonState` that consumes bytes "
                  "incrementally and tracks a JSON value (objects, arrays, strings with escapes, numbers, true/false/null) "
                  "with an explicit stack, `fn feed(&mut self, b: &[u8]) -> Result<(), JsonError>`, `fn allows(&self, b: &[u8]) "
                  "-> bool` (without mutating), `fn is_complete(&self) -> bool`, a `JsonError` enum with Display, and a "
                  "`#[cfg(test)]` module with ten tests. Follow the style of the code above. Reply with the code only."),
    "code-rs10k": ("crates/king-model/src/dflash/mod.rs", "rust",
                   "Write a new Rust module `ngram.rs` with an `NgramDrafter` for speculative decoding: counts of the next "
                   "token after each n-gram of the history (n = 1..=4, keys hashed with FNV-1a), `observe(&mut self, toks: "
                   "&[u32])`, `draft(&self, hist: &[u32], k: usize) -> Vec<u32>` that extends greedily with the most frequent "
                   "continuation of the longest matching n-gram, exponential decay of the counts, a `stats()` method, and a "
                   "`#[cfg(test)]` module with six tests. Follow the style of the code above. Reply with the code only."),
}

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for name, (path, lang, ask) in CASES.items():
    src = open(os.path.join(ROOT, path), encoding="utf-8").read()
    t = f"<|im_start|>user\nThis is `{os.path.basename(path)}` from my project:\n\n```{lang}\n{src}\n```\n\n{ask}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    open(os.path.join(out, name + ".txt"), "w", encoding="utf-8", newline="\n").write(t)
    print(name, len(t), "bytes")
