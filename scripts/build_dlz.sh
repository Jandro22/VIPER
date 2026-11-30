#!/usr/bin/env bash
# build_dlz.sh - Linux counterpart of tools/build_dlz.ps1: re-fly the launch-zone table on the GPU through the current
# core/src/viper_weapons.c and write core/data/dlz_lut.bin, then check it with test_dlz_drift.  Run after any change to
# viper_weapons.c.  A new table changes the launch probabilities the fire control and the pilots see.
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
     -I bindings/cuda/gen -I core/include -I bindings/cuda tools/build_dlz_lut.cu -o "$BUILD/build_dlz_lut" 2> "$BUILD/nvcc_dlz.log" ||
    { grep -i error "$BUILD/nvcc_dlz.log" | head -25; exit 1; }

# the table records which weapons source it was flown with; hash-object also works outside a git checkout
HASH=$(git hash-object core/src/viper_weapons.c)
time "$BUILD/build_dlz_lut" "$OUT.tmp" "$HASH" "$SAMPLES"
mv "$OUT.tmp" "$OUT"

if [ "$(realpath "$OUT")" = "$(realpath core/data/dlz_lut.bin)" ]; then
    cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DVIPER_MARCH="${VIPER_MARCH:-native}" > /dev/null
    cmake --build "$BUILD" --target test_dlz_drift
    "$BUILD/test_dlz_drift"
else
    echo "wrote $OUT (test_dlz_drift only reads core/data/dlz_lut.bin: copy it there to check it)"
fi
