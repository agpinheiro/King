#!/bin/sh
# Refaz o forward das sequencias de logs/dflash/seqs/*.seq (ou das dadas) pelo dflash_dump, uma saida por sequencia em
# logs/dflash/dumps/<nome>/. Rodar pelo lock, com KING_MODEL:
#   KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/dump.sh [seq ...]
# DUMP_ARGS vai para o dflash_dump; o padrao e --full (as 4 correntes: o gancho do drafter e o HC_MIX da camada
# seguinte, que o accept.py calcula). Para testar outras leituras: "--layers 18,19,22,23,26,27,30,31,34,35 --full".
cd "$(dirname "$0")/../.." || exit 1
# o KV do king-server (q4_0 com rotacao), para refazer exatamente o forward que gerou as sequencias
export QR_KV=${QR_KV:-q4_0}
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE" -lt 22000 ]; then echo "VRAM livre $FREE MiB: pouca para o King"; exit 2; fi
[ $# -gt 0 ] || set -- logs/dflash/seqs/*.seq
# so o que ainda nao tem resultado (logs/dflash/res/<nome>.npz): o accept.py apaga o dump grande depois
for s in "$@"; do
    n=$(basename "$s" .seq)${DUMP_TAG:-}
    [ -e logs/dflash/dumps/$n/done ] && continue
    [ -e logs/dflash/res/$n.npz ] && continue
    # disco: para (e solta o lock) quando os dumps ainda nao analisados passam de DUMP_MAX_GB (padrao 25); rodar de novo
    # depois que o analisa.sh apagar os prontos continua de onde parou
    gb=$(du -sm logs/dflash/dumps 2>/dev/null | cut -f1)
    if [ "${gb:-0}" -gt $(( ${DUMP_MAX_GB:-25} * 1024 )) ]; then echo "dumps com $gb MiB, parando em $n"; exit 3; fi
    mkdir -p logs/dflash/dumps/$n
    target/release/examples/dflash_dump --seq "$s" --out logs/dflash/dumps/$n --ctx 32768 ${DUMP_ARGS:---full} 2> logs/dflash/dumps/$n/log.txt \
        && touch logs/dflash/dumps/$n/done
    tail -2 logs/dflash/dumps/$n/log.txt
done
