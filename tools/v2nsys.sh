#!/bin/sh
# uso: tools/v2nsys.sh NOME args-do-king...   nsys (kernels de cada no do graph) de `king args` com QR_VPATH=1 sob o lock; escreve logs/NOME.sqlite
# e a quebra por kernel em logs/NOME.txt (tools/v1_nsys.py)
N=$1; shift
NS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
export KING_MODEL=${KING_MODEL:-E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf} KING_GPU_LOCK=${KING_GPU_LOCK:-E:/DEV/King/logs/gpu.lock}
X=logs/king_nsys_$$.exe
cp target/release/examples/king.exe "$X"
QR_VPATH=${QR_VPATH:-2} sh "$(dirname "$0")/gpulock.sh" "$NS" profile -f true -o logs/$N --trace=cuda --cuda-graph-trace=node "$X" "$@" > logs/$N.run 2>&1
rm -f "$X"
"$NS" export -f true -t sqlite -o logs/$N.sqlite logs/$N.nsys-rep >> logs/$N.run 2>&1
python "$(dirname "$0")/v1_nsys.py" logs/$N.sqlite ${TOP:-40} > logs/$N.txt
head -${HEAD:-45} logs/$N.txt
