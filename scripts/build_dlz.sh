#!/usr/bin/env bash
# build_dlz.sh - Linux counterpart of tools/build_dlz.ps1: re-fly the launch-zone table on the GPU through the current
# weapons code and write core/data/dlz_lut.bin and its fingerprint, then check them with test_dlz_drift.  Run when that
# test asks for it: after a change to the missile constants or to how missiles fly.  A new table changes the launch
# probabilities the fire control and the pilots see.
#   scripts/build_dlz.sh [samples per knot = 128, as the shipped table] [out = core/data/dlz_lut.bin]
# environment: VIPER_CUDA_ARCHS, VIPER_MARCH, PYTHON (see build_linux.sh)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALL="$PWD"
cd "$ROOT"
. scripts/cuda_common.sh
SAMPLES="${1:-128}"
OUT="${2:-core/data/dlz_lut.bin}"
if [ $# -ge 2 ] && [[ "$OUT" != /* ]]; then OUT="$CALL/$OUT"; fi          # a given path is relative to where you ran this
PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
BUILD=build/linux
mkdir -p "$BUILD" "$(dirname "$OUT")"

"$PYTHON" bindings/cuda/gen_device_src.py
viper_cuda_gencode
nvcc -O3 "${VIPER_GENCODE[@]}" --fmad=false -std=c++17 -diag-suppress 20040 \
     -Xcompiler "-O3 -march=${VIPER_MARCH:-native} -ffp-contract=off" \
     -I bindings/cuda/gen -I core/include -I bindings/cuda -I tools tools/build_dlz_lut.cu -o "$BUILD/build_dlz_lut" 2> "$BUILD/nvcc_dlz.log" ||
    { grep -i error "$BUILD/nvcc_dlz.log" | head -25; exit 1; }

time "$BUILD/build_dlz_lut" "$OUT.tmp" "$SAMPLES"
mv "$OUT.tmp" "$OUT"

if [ "$(realpath "$OUT")" = "$(realpath core/data/dlz_lut.bin)" ]; then
    cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DVIPER_MARCH="${VIPER_MARCH:-native}" > /dev/null
    cmake --build "$BUILD" --target test_dlz_drift
    "$BUILD/test_dlz_drift" --stamp
else
    echo "wrote $OUT (test_dlz_drift only reads core/data/dlz_lut.bin: copy it there and run it with --stamp)"
fi
