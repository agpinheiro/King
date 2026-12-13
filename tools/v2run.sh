#!/bin/sh
# uso: tools/v2run.sh LOG args...   roda o king (copiado para logs/, para o cargo poder recompilar) sob o lock da GPU; QR_VPATH=1 por padrao
L=$1; shift
export KING_MODEL=${KING_MODEL:-E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf} KING_GPU_LOCK=${KING_GPU_LOCK:-E:/DEV/King/logs/gpu.lock}
X=logs/king_run_$$.exe
cp target/release/examples/${BIN:-king}.exe "$X"
QR_VPATH=${QR_VPATH:-1} sh "$(dirname "$0")/gpulock.sh" "$X" "$@" > "$L" 2>&1
rm -f "$X"
tail -${TAILN:-6} "$L"
