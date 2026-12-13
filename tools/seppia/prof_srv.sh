#!/bin/sh
# uso (sob o lock): tools/gpulock.sh sh tools/seppia/prof_srv.sh TAG PORTA "caso:n ..." seppia serve ...
# Roda o servidor sob nsys (--cuda-graph-trace=node), manda os pedidos e para. Saida: logs/v0d/TAG.{nsys-rep,log}
cd "$(dirname "$0")/../.."
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
O=logs/v0d; mkdir -p $O
T=$1; PORT=$2; CASES=$3; shift 3
echo "== $T GPU antes: $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader)"
"$NSYS" profile --session-new=$T --trace=cuda,nvtx --cuda-graph-trace=node --force-overwrite=true -o $O/$T "$@" > $O/$T.log 2>&1 &
P=$!
i=0
until curl -s -o /dev/null -m 2 http://127.0.0.1:$PORT/v1/models; do
  i=$((i+1)); if [ $i -gt 900 ] || ! kill -0 $P 2>/dev/null; then echo "server nao subiu"; tail -20 $O/$T.log; "$NSYS" shutdown --session=$T; exit 1; fi; sleep 1
done
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
echo "== com o server: livre $FREE MiB"
if [ "$FREE" -lt 1536 ]; then echo "menos de 1,5 GiB livres: abortando"; "$NSYS" shutdown --session=$T; exit 1; fi
python tools/seppia/prof_client.py $PORT $CASES
"$NSYS" stop --session=$T
sleep 3
# se o servidor ainda estiver no ar, mata so a arvore que iniciamos
if kill -0 $P 2>/dev/null; then taskkill //T //F //PID $(ps -p $P -o winpid= 2>/dev/null | tr -d ' ') >/dev/null 2>&1; kill $P 2>/dev/null; fi
wait $P 2>/dev/null
ls -la $O/$T*
