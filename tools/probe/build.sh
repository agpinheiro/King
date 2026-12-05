#!/bin/sh
# uso: tools/probe/build.sh nome   -> compila tools/probe/nome.cu em logs/nome.exe (sm_86) e grava o SASS em logs/nome.sass
cd "$(dirname "$0")/../.." || exit 1
N="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin"
CL=$(ls -d "/c/Program Files/Microsoft Visual Studio/2022/"*/VC/Tools/MSVC/*/bin/Hostx64/x64 | tail -1)
"$N/nvcc.exe" -arch=sm_86 -O3 -std=c++17 -lineinfo -Xcompiler /Zc:preprocessor -Icrates/king-cuda/kernels -ccbin "$CL" "${@:2}" -o logs/$1.exe tools/probe/$1.cu || exit 1
"$N/cuobjdump.exe" -sass logs/$1.exe > logs/$1.sass
