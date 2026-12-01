#!/usr/bin/env bash
# build_env.sh - Linux build of the GPU simulator (viper_cuda_env.so), the counterpart of build_env.ps1 for clusters such as
# ARC.  --fmad=false and -ffp-contract=off keep the device and host arithmetic identical to the CPU simulator's.
#   VIPER_CUDA_ARCHS   compute capabilities, e.g. "89" or "80;89;90" (A100 / A30; L40S; H100 / H200).  Default: those of
#                      the GPUs nvidia-smi reports here, else "80;89;90".
#   VIPER_MARCH        target CPU of the host-side code (default native: build on the node type that runs it)
#   extra arguments are passed to nvcc.
set -euo pipefail
cd "$(dirname "$0")"
. ../../scripts/cuda_common.sh
"${PYTHON:-$(command -v python || command -v python3)}" gen_device_src.py
viper_cuda_gencode
nvcc -O3 "${VIPER_GENCODE[@]}" --fmad=false "$@" -std=c++17 -diag-suppress 20040 -shared \
     -Xcompiler "-fPIC -O3 -march=${VIPER_MARCH:-native} -ffp-contract=off" \
     -I gen -I ../../core/include viper_cuda_env.cu -o viper_cuda_env.so 2> nvcc_env.log || { grep -i error nvcc_env.log | head -20; exit 1; }
ls -l viper_cuda_env.so
# the helicopter mission, a library of its own (viper_cuda_helo.cu)
nvcc -O3 "${VIPER_GENCODE[@]}" --fmad=false "$@" -std=c++17 -diag-suppress 20040 -shared \
     -Xcompiler "-fPIC -O3 -march=${VIPER_MARCH:-native} -ffp-contract=off" \
     -I gen -I ../../core/include viper_cuda_helo.cu -o viper_cuda_helo.so 2> nvcc_helo.log || { grep -i error nvcc_helo.log | head -20; exit 1; }
ls -l viper_cuda_helo.so
# the war environment, another library of its own (viper_cuda_war.cu)
nvcc -O3 "${VIPER_GENCODE[@]}" --fmad=false "$@" -std=c++17 -diag-suppress 20040 -shared \
     -Xcompiler "-fPIC -O3 -march=${VIPER_MARCH:-native} -ffp-contract=off" \
     -I gen -I ../../core/include viper_cuda_war.cu -o viper_cuda_war.so 2> nvcc_war.log || { grep -i error nvcc_war.log | head -20; exit 1; }
ls -l viper_cuda_war.so
