#!/bin/sh
# uso (sob o lock): tools/gpulock.sh sh tools/seppia/run_srv.sh TAG PORTA comando...  -> logs/seppia-cmp/TAG.{log,json}
# Sobe o servidor, confere >= 1,5 GiB livres, roda tools/seppia/cmp_client.py e derruba o servidor.
cd "$(dirname "$0")/../.."
O=logs/seppia-cmp; mkdir -p $O
T=$1; PORT=$2; shift 2
echo "== $T  GPU antes: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
"$@" > $O/$T.log 2>&1 &
P=$!
i=0
until curl -s -o /dev/null -m 2 http://127.0.0.1:$PORT/v1/models; do
  i=$((i+1)); if [ $i -gt 600 ] || ! kill -0 $P 2>/dev/null; then echo "server nao subiu"; tail -20 $O/$T.log; kill $P 2>/dev/null; exit 1; fi; sleep 1
done
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
echo "== GPU com o server: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), livre $FREE MiB"
if [ "$FREE" -lt 1536 ]; then echo "menos de 1,5 GiB livres: abortando"; kill $P; wait $P 2>/dev/null; exit 1; fi
python tools/seppia/cmp_client.py $PORT $O/$T.json 1500
kill $P; wait $P 2>/dev/null
grep -E "seppia:perf\]" $O/$T.log | cut -c1-400
