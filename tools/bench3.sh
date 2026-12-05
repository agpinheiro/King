#!/bin/bash
# uso: tools/bench3.sh NOME  -> 2 benchs de 300 tokens sob o lock (o 1o aquece a PLE); ids em logs/ids-NOME.txt, compara com logs/ids-base.txt
cd /e/DEV/QwenRunner
until mkdir logs/gpu.lock 2>/dev/null; do sleep 5; done
trap 'rmdir logs/gpu.lock 2>/dev/null' EXIT
./target/release/examples/generate.exe --bench 300 --ctx 1024 > logs/f4a4-$1-warm.log 2>&1
./target/release/examples/generate.exe --bench 300 --ctx 1024 > logs/f4a4-$1.log 2>&1
cp logs/bench-ids.txt logs/ids-$1.txt
[ -f logs/ids-base.txt ] && { cmp logs/ids-base.txt logs/ids-$1.txt && echo IDS-SAME; }
tail -4 logs/f4a4-$1.log
