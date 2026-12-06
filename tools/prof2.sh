#!/bin/bash
# uso: tools/prof2.sh EXE NOME -> nsys (graph: QR_MK=0, node trace) de 40 tokens; tabela por kernel em logs/prof-NOME.txt; pega o lock
cd "$(dirname "$0")/.."
L=${KING_GPU_LOCK:-logs/gpu.lock}; mkdir -p "$(dirname "$L")"
NS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
until mkdir "$L" 2>/dev/null; do sleep 5; done
trap 'rmdir "$L" 2>/dev/null' EXIT
QR_MK=0 "$NS" profile --trace=cuda --cuda-graph-trace=node --force-overwrite true -o logs/prof-$2 $1 --bench 40 --ctx 1024 > logs/prof-$2.out 2>&1
"$NS" export --type sqlite --force-overwrite true -o logs/prof-$2.sqlite logs/prof-$2.nsys-rep > /dev/null 2>&1
python tools/nsys_tok.py logs/prof-$2.sqlite 20 > logs/prof-$2.txt
rm -f logs/prof-$2.sqlite logs/prof-$2.nsys-rep
head -1 logs/prof-$2.txt
