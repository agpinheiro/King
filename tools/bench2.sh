#!/bin/bash
# uso: tools/bench2.sh NOME  -> 2 benchs de 300 tokens sob o lock (o 1o aquece o page cache da PLE); log em logs/f4a3-NOME.log
cd /e/DEV/QwenRunner
until mkdir logs/gpu.lock 2>/dev/null; do sleep 5; done
./target/release/examples/generate.exe --bench 300 --ctx 1024 > logs/f4a3-$1-warm.log 2>&1
./target/release/examples/generate.exe --bench 300 --ctx 1024 > logs/f4a3-$1.log 2>&1
rmdir logs/gpu.lock
sed -n 4,6p logs/f4a3-$1.log
cmp logs/bench-ids.txt logs/bench-ids-old.txt && echo IDS-SAME
