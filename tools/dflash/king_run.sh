#!/bin/sh
# Drafter do King (dflash_run) em teacher-forcing em todos os ganchos de logs/dflash/hooks/, k = 7, uma configuracao
# de pesos por chamada. Rodar pelo lock, com KING_MODEL:
#   KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/king_run.sh int8|bf16 1|0
# Saida em logs/dflash/king/<w>-sel<s>/<nome>.bin; comparar com tools/dflash/compare.py.
cd "$(dirname "$0")/../.." || exit 1
W=${1:-int8}; S=${2:-1}
OUT=logs/dflash/king/$W-sel$S
mkdir -p $OUT
for d in logs/dflash/hooks/*/; do
    n=$(basename $d)
    target/release/examples/dflash_run --hooks $d --k 7 --w $W --sel $S --out $OUT/$n.bin 2> $OUT/$n.log || { tail -3 $OUT/$n.log; exit 1; }
    tail -1 $OUT/$n.log
done
