#!/bin/bash
# uso: tools/ab.sh A.exe B.exe [rodadas=3] -> alterna A,B (1 aquecimento antes), imprime us/token (media) de cada; sob o lock
cd /e/DEV/QwenRunner
until mkdir logs/gpu.lock 2>/dev/null; do sleep 5; done
trap 'rmdir logs/gpu.lock 2>/dev/null' EXIT
$1 --bench 300 --ctx 1024 >/dev/null 2>&1
for i in $(seq ${3:-3}); do
  for x in $1 $2; do echo "$x $($x --bench 300 --ctx 1024 2>&1 | sed -n 4p)"; done
done
