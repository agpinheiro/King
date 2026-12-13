#!/bin/sh
# uso: tools/vbench/v0c/run.sh saida.log exe args...   (segura o lock da GPU so enquanto mede)
cd "$(dirname "$0")/../../.." || exit 1
out=$1; shift
KING_GPU_LOCK=${KING_GPU_LOCK:-E:/DEV/King/logs/gpu.lock} sh tools/gpulock.sh "$@" > "$out" 2>&1
