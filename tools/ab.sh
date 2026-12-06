#!/bin/bash
# uso: tools/ab.sh A.exe B.exe [rodadas=3] -> alterna A,B (1 aquecimento antes), imprime us/token (media) de cada; sob o lock
cd "$(dirname "$0")/.."
L=${KING_GPU_LOCK:-logs/gpu.lock}; mkdir -p "$(dirname "$L")"
until mkdir "$L" 2>/dev/null; do sleep 5; done
trap 'rmdir "$L" 2>/dev/null' EXIT
$1 --bench 300 --ctx 1024 >/dev/null 2>&1
for i in $(seq ${3:-3}); do
  for x in $1 $2; do echo "$x $($x --bench 300 --ctx 1024 2>&1 | sed -n 4p)"; done
done
