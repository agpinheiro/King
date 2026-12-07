#!/bin/sh
# uso (sob o lock): tools/spec/srv.sh BIN TAG [n_max] [casos] -> logs/conf/TAG.{log,json}
# KING_SPEC_* no ambiente (KING_SPEC_COLLECT=1 KING_SPEC_DK=7 KING_SPEC_TRACE=... para o traco). q4_0, ctx 32768.
cd "$(dirname "$0")/../.."
export KING_MODEL=E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export KING_DFLASH2=${KING_DFLASH2-E:/models/Qwen4-35B-A3B-Dflash2}
export KING_SPEC=${KING_SPEC:-1}
BIN=$1; T=$2; mkdir -p logs/conf
if tasklist 2>/dev/null | grep -qi "king-server"; then echo "king-server ja rodando (do usuario?): abortando"; exit 1; fi
echo "== GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
$BIN --kv q4_0 --ctx 32768 --port 8099 > logs/conf/$T.log 2>&1 &
P=$!
i=0; until grep -q "ouvindo" logs/conf/$T.log; do i=$((i+1)); if [ $i -gt 300 ] || ! kill -0 $P 2>/dev/null; then echo "server nao subiu"; tail -5 logs/conf/$T.log; kill $P 2>/dev/null; exit 1; fi; sleep 1; done
grep -E "VRAM livre|DFlash2|especulativo:" logs/conf/$T.log | head -4
echo "== GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) com o server"
python tools/spec/collect.py 8099 "${KING_SPEC_TRACE:--}" logs/conf/$T.json ${3:-1500} $4
kill $P; wait $P 2>/dev/null
grep -E "^especulativo:|^gerados|^prompt" logs/conf/$T.log | cut -c1-400
