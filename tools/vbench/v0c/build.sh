#!/bin/sh
# uso: tools/vbench/v0c/build.sh attn_m|gdn_m   -> logs/v0c/<nome>.exe (sm_86)
cd "$(dirname "$0")/../../.." || exit 1
N="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin"
CL=$(ls -d "/c/Program Files/Microsoft Visual Studio/2022/"*/VC/Tools/MSVC/*/bin/Hostx64/x64 | tail -1)
mkdir -p logs/v0c
"$N/nvcc.exe" -arch=sm_86 -O3 -std=c++17 -lineinfo -Xcompiler /Zc:preprocessor -Icrates/king-cuda/kernels -ccbin "$CL" "${@:2}" \
  -o logs/v0c/$1.exe tools/vbench/v0c/$1.cu || exit 1
