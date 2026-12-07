#!/bin/sh
# Sobe o king-server desta worktree, gera os fluxos do estudo de lookup e derruba o servidor. Rodar pelo lock:
#   KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/lookup/run.sh [modos...]
# Saida em logs/lookup/ (json por tarefa e modo, e o log do servidor).
cd "$(dirname "$0")/../.." || exit 1
PORT=${PORT:-8097}
OUT=logs/lookup
mkdir -p $OUT
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE" -lt 22000 ]; then echo "VRAM livre $FREE MiB: pouca para o King, nao sobe"; exit 2; fi
KING_DUMP_PROBS=1 target/release/king-server --ctx 32768 --port $PORT > $OUT/server.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT INT TERM
i=0
until curl -s localhost:$PORT/health > /dev/null; do
    i=$((i + 1))
    if [ $i -gt 120 ] || ! kill -0 $SRV 2>/dev/null; then echo "servidor nao subiu"; tail -20 $OUT/server.log; exit 1; fi
    sleep 2
done
python tools/lookup/gen.py $PORT $OUT "$@"
