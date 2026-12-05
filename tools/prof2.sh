#!/bin/bash
# uso: tools/prof2.sh EXE NOME -> nsys (graph, node trace) de 40 tokens; tabela por kernel em logs/prof-NOME.txt; pega o lock
cd /e/DEV/QwenRunner
NS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
until mkdir logs/gpu.lock 2>/dev/null; do sleep 5; done
trap 'rmdir logs/gpu.lock 2>/dev/null' EXIT
"$NS" profile --trace=cuda --cuda-graph-trace=node --force-overwrite true -o logs/prof-$2 $1 --bench 40 --ctx 1024 > logs/prof-$2.out 2>&1
rmdir logs/gpu.lock; trap - EXIT
"$NS" export --type sqlite --force-overwrite true -o logs/prof-$2.sqlite logs/prof-$2.nsys-rep > /dev/null 2>&1
python tools/nsys_tok.py logs/prof-$2.sqlite 20 > logs/prof-$2.txt
rm -f logs/prof-$2.sqlite logs/prof-$2.nsys-rep
head -1 logs/prof-$2.txt
