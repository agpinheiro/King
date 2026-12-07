#!/bin/sh
# Roda o drafter de referencia (accept.py) em cada dump pronto de logs/dflash/dumps/ e apaga o dump depois que o .npz
# existe (um dump --full de um modo passa de 10 GB). So CPU, nao precisa do lock. Com SEGUE=1, fica esperando os
# dumps que faltam (os de logs/dflash/seqs/*.seq) ate todos terem resultado.
#   sh tools/dflash/analisa.sh
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs/dflash/res
while :; do
    falta=0
    for s in logs/dflash/seqs/*.seq; do
        n=$(basename "$s" .seq)
        [ -e logs/dflash/res/$n.npz ] && continue
        falta=1
        d=logs/dflash/dumps/$n
        [ -e $d/done ] && [ ! -e $d/falhou ] || continue
        case $n in *-greedy_*) m=greedy ;; *-samp_*) m=samp ;; *-t1_*) m=t1 ;; *) echo "modo? $n"; continue ;; esac
        python tools/dflash/accept.py run $d logs/dflash/res/$n.npz $m > logs/dflash/res/$n.log 2>&1 \
            && cp $d/log.txt logs/dflash/res/$n.dump.txt && rm -rf $d || touch $d/falhou
        tail -1 logs/dflash/res/$n.log
    done
    [ $falta = 1 ] && [ "${SEGUE:-0}" = 1 ] || break
    sleep 30
done
