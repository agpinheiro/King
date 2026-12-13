#!/bin/sh
# A/B intercalado do prefill (pfbench): sh tools/gpulock.sh sh tools/pfab.sh "NOME_A|VAR=0 VAR2=0" "NOME_B|" ... -- PFLEN [T]
# Cada variante e "nome|variaveis de ambiente"; 2 rodadas por variante, intercaladas (A B A B). Imprime t/s medido (2a rodada de cada execucao).
# Variaveis: KING_BIN (padrao target/release/examples/king.exe), PFTEXT (padrao warpeace.txt), PFROUNDS (padrao 2).
BIN=${KING_BIN:-target/release/examples/king.exe}
TXT=${PFTEXT:-E:/DEV/turboquant/data/warpeace.txt}
export KING_MODEL=${KING_MODEL:-E:/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf} QR_KV=${QR_KV:-q4_0}
V=""; while [ "$1" != "--" ]; do V="$V
$1"; shift; done; shift
LEN=$1; T=${2:-4096}
for r in $(seq 1 ${PFROUNDS:-2}); do
  echo "$V" | while IFS= read -r line; do
    [ -z "$line" ] && continue
    name=${line%%|*}; envs=${line#*|}
    out=$(env $envs QR_PREFILL_T=$T $BIN --pfbench $TXT --pflen $LEN --ctx 32768 2>&1 | grep "^prefill" | tail -n 1)
    echo "$name rodada $r: $(echo "$out" | sed 's/workspace.*//')"
  done
done
