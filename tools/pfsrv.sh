#!/bin/sh
# sobe o king-server (so com o lock da GPU), roda o tools/pfsrv.py nele e mata so o processo que subiu.
# uso: KING_GPU_LOCK=... sh tools/gpulock.sh sh tools/pfsrv.sh ARQUIVO_DE_PROMPT [rodadas] [args do king-server]
P=$1; R=${2:-2}; shift; shift
${KING_SRV:-target/release/king-server} --kv q4_0 --ctx 32768 --port 8191 "$@" > logs/pfsrv-server.log 2>&1 &
S=$!
trap 'kill $S 2>/dev/null' EXIT
until grep -q "ouvindo\|listening" logs/pfsrv-server.log 2>/dev/null || ! kill -0 $S 2>/dev/null; do sleep 2; done
python tools/pfsrv.py 8191 "$P" "$R"
