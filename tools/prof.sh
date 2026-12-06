#!/bin/bash
# nsys do bench (graph: QR_MK=0, node trace) + quebra por kernel. uso: tools/prof.sh [tokens=30] ; pega o lock da GPU
cd "$(dirname "$0")/.."
L=${KING_GPU_LOCK:-logs/gpu.lock}; mkdir -p "$(dirname "$L")"
NS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
until mkdir "$L" 2>/dev/null; do sleep 5; done
QR_MK=0 "$NS" profile --trace=cuda --cuda-graph-trace=node --force-overwrite true -o logs/f4a-prof ./target/release/examples/king.exe --bench ${1:-30} --ctx 1024 > logs/f4a-prof.out 2>&1
rmdir "$L"
rm -f logs/f4a-prof.sqlite
"$NS" export --type sqlite --force-overwrite true -o logs/f4a-prof.sqlite logs/f4a-prof.nsys-rep > /dev/null 2>&1
python tools/nsys_tok.py logs/f4a-prof.sqlite 20
