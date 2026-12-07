#!/bin/sh
# Sobe o king-server desta worktree, gera os fluxos do estudo do DFlash2 e derruba o servidor. Rodar pelo lock:
#   KING_GPU_LOCK=E:/DEV/King/logs/gpu.lock sh tools/gpulock.sh sh tools/dflash/run.sh [modos...]
# Saida em logs/dflash/runs/ (json por tarefa e modo, e o log do servidor). KING_SAMPLE=host: o sampling e o de
# sample.rs (temperatura, top-k, min-p, top-p), que o accept.py reproduz para ter a distribuicao exata do alvo.
cd "$(dirname "$0")/../.." || exit 1
PORT=${PORT:-8098}
OUT=logs/dflash/runs
mkdir -p $OUT
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$FREE" -lt 22000 ]; then echo "VRAM livre $FREE MiB: pouca para o King, nao sobe"; exit 2; fi
KING_SAMPLE=host target/release/king-server --ctx 32768 --port $PORT > $OUT/server.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT INT TERM
i=0
until curl -s localhost:$PORT/health > /dev/null; do
    i=$((i + 1))
    if [ $i -gt 120 ] || ! kill -0 $SRV 2>/dev/null; then echo "servidor nao subiu"; tail -20 $OUT/server.log; exit 1; fi
    sleep 2
done
python tools/dflash/gen.py $PORT $OUT "$@"
