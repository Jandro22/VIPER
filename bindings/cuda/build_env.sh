#!/usr/bin/env bash
# build_env.sh - Linux build of the GPU simulator (viper_cuda_env.so), the counterpart of build_env.ps1 for clusters such as
# ARC.  Same compiler flags (--fmad=false keeps the device arithmetic identical to the CPU simulator's).
#   VIPER_CUDA_ARCHS   compute capabilities, default "80;89;90" (A100; L40S; H100/H200).  Add 100 for B200 with CUDA >= 12.8.
#   extra arguments are passed to nvcc.
set -euo pipefail
cd "$(dirname "$0")"
python gen_device_src.py
archs="${VIPER_CUDA_ARCHS:-80;89;90}"
gencode=()
for a in ${archs//;/ }; do gencode+=(-gencode "arch=compute_${a},code=sm_${a}"); done
nvcc -O3 "${gencode[@]}" --fmad=false "$@" -std=c++17 -diag-suppress 20040 -shared -Xcompiler "-fPIC -O2" \
     -I gen -I ../../core/include viper_cuda_env.cu -o viper_cuda_env.so 2> nvcc_env.log || { grep -i error nvcc_env.log | head -20; exit 1; }
ls -l viper_cuda_env.so
