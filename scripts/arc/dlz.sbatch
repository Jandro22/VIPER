#!/usr/bin/env bash
# rebuild the launch-zone table from the current weapons code and check it.  The table and its fingerprint land in the run
# folder; commit both into core/data/ to make test_dlz_drift pass everywhere.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> dlz
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -euo pipefail
: "${VIPER_RUN:?submit with scripts/arc/submit.sh}"
WORK="${TMPDIR:-/tmp}/viper_${SLURM_JOB_ID}"
mkdir -p "$WORK" && tar -xzf "$VIPER_RUN/code.tar.gz" -C "$WORK"
trap 'rm -rf "$WORK"' EXIT
. "$WORK/scripts/arc/job_common.sh"

scripts/build_dlz.sh "${VIPER_DLZ_SAMPLES:-128}" "$VIPER_RUN/dlz_lut.bin"
cp "$VIPER_RUN/dlz_lut.bin" core/data/dlz_lut.bin
scripts/build_linux.sh core
build/linux/test_dlz_drift --stamp
cp core/data/dlz_fingerprint.bin "$VIPER_RUN/dlz_fingerprint.bin"
echo "new table: $VIPER_RUN/dlz_lut.bin and $VIPER_RUN/dlz_fingerprint.bin"
