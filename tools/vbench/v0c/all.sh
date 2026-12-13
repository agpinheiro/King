#!/bin/sh
# um aperto de lock so: todas as medicoes (chamado por run.sh)
E=logs/v0c
for c in 29000 4100; do for m in 1 2 4 8; do for S in 16 32; do $E/attn_m.exe $c $m 0.3 $S 10 20 0 | grep TABELA; done; done; done
for sg in 0 1.0 100; do $E/attn_m.exe 29000 8 $sg 16 10 20 0 | grep -E "TABELA|selecao"; done
$E/gdn_m.exe 8 30 20 3 1
for m in 1 2 4; do $E/gdn_m.exe $m 30 20 3 0; done
