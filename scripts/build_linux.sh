#!/usr/bin/env bash
# build_linux.sh - build libviper on Linux.
#   scripts/build_linux.sh [core] [python] [cuda] [test]        (default: core python cuda)
#     core    libviper and the C tests (CMake) into build/linux
#     python  the CPU extension viper_binding, in place (needs numpy and setuptools)
#     cuda    the GPU simulator bindings/cuda/viper_cuda_env.so (needs nvcc)
#     test    the C tests, except the slow flight-controller gate and the DLZ drift check
# environment:
#   VIPER_MARCH       target CPU (default native: run this on the kind of node that will run the code, not on a login node)
#   VIPER_CUDA_ARCHS  GPU compute capabilities (default: those of this machine's GPUs, see cuda_common.sh)
#   PYTHON, JOBS
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export VIPER_MARCH="${VIPER_MARCH:-native}"
export PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
JOBS="${JOBS:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
BUILD=build/linux
steps=("$@")
[ ${#steps[@]} -gt 0 ] || steps=(core python cuda)

if [ "$VIPER_MARCH" = native ] && [ -z "${SLURM_JOB_ID:-}" ] && [[ "$(hostname)" =~ ^(falcon|tinkercliffs)[0-9] ]]; then
    echo "this is a login node: build inside a job on the target node type (scripts/arc/submit.sh), or set VIPER_MARCH" >&2
    exit 1
fi

for s in "${steps[@]}"; do
    echo "== $s (march=$VIPER_MARCH, $(hostname))"
    case "$s" in
    core)
        cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DVIPER_MARCH="$VIPER_MARCH" > /dev/null
        cmake --build "$BUILD" -j "$JOBS" ;;
    python)
        ( cd bindings/puffer && "$PYTHON" setup.py build_ext --inplace --force > build_ext.log 2>&1 ) ||
            { tail -30 bindings/puffer/build_ext.log; exit 1; }
        # import it and fly a few hundred decisions: a bad build crashes here rather than inside a training job
        "$PYTHON" - <<'PY'
import sys
sys.path.insert(0, "bindings/puffer")
from viper_puffer import ViperVecEnv
env = ViperVecEnv(32, 1, "mixed", 2, seed=3, num_threads=4)
env.reset()
for _ in range(300):
    env.step(env.teacher_actions())
env.close()
print("viper_binding: built, 300 x 32 decisions flown")
PY
        ;;
    cuda)
        bash bindings/cuda/build_env.sh ;;
    test)
        ( cd "$BUILD" && ctest --output-on-failure -LE "slow|dlz" ) ;;
    *)
        echo "unknown step: $s (core, python, cuda, test)" >&2; exit 2 ;;
    esac
done
