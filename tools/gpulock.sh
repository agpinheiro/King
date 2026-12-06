#!/bin/sh
# uso: tools/gpulock.sh comando args...  (segura o lock da GPU durante todo o processo; libera ao fim)
# Lock: logs/gpu.lock na raiz do repo; KING_GPU_LOCK troca o caminho (p. ex. um lock so para varias worktrees).
L=${KING_GPU_LOCK:-$(cd "$(dirname "$0")/.." && pwd)/logs/gpu.lock}
mkdir -p "$(dirname "$L")"
until mkdir "$L" 2>/dev/null; do sleep 5; done
trap 'rmdir "$L" 2>/dev/null' EXIT INT TERM
"$@"
