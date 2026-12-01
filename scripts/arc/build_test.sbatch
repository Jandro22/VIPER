#!/usr/bin/env bash
# build everything on the node and run the checks: C tests, interface pin, C99 pilot parity, CPU / GPU equivalence, training
# resume, the ground-defence operator's and the helicopter pilot's parity and training paths, and the war environment's
# CPU / GPU equivalence and throughput.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> build_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -euo pipefail
: "${VIPER_RUN:?submit with scripts/arc/submit.sh}"
WORK="${TMPDIR:-/tmp}/viper_${SLURM_JOB_ID}"
mkdir -p "$WORK" && tar -xzf "$VIPER_RUN/code.tar.gz" -C "$WORK"
trap 'rm -rf "$WORK"' EXIT
. "$WORK/scripts/arc/job_common.sh"

scripts/build_linux.sh core python cuda test
python tests/test_iface_pin.py
python tests/test_nn_c99.py                                    # every file format, random weights
python tests/test_nn_c99.py train/checkpoints/final/viper_pilot.pt | tee "$VIPER_RUN/logs/parity.txt"
grep -q "C99 PARITY: PASS" "$VIPER_RUN/logs/parity.txt"
python tests/test_cuda_env_equivalence.py 64 100
python tests/test_resume.py
python tests/test_sam_nn.py
python tests/test_sam_returns.py
python tests/test_sam_train.py
python tests/test_helo_nn.py
python tests/test_helo_equivalence.py
python tests/test_helo_train.py
python tests/test_war_equivalence.py
python tests/bench_war.py 3 | tee "$VIPER_RUN/logs/war_bench.txt"
echo "BUILD AND TESTS: PASS"
