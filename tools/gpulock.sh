#!/bin/sh
# uso: tools/gpulock.sh comando args...  (segura logs/gpu.lock durante todo o processo; libera ao fim)
L=/e/DEV/QwenRunner/logs/gpu.lock
until mkdir "$L" 2>/dev/null; do sleep 5; done
trap 'rmdir "$L" 2>/dev/null' EXIT INT TERM
"$@"
