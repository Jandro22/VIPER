# job_common.sh - the start of every ARC job (sourced from the unpacked code snapshot): modules, the partition's Python
# environment, and the optional replacement launch-zone table.  Each job then builds for the node it landed on.
set -euo pipefail
cd "$WORK"
. scripts/arc/env.sh
viper_activate "$SLURM_JOB_PARTITION"
export VIPER_MARCH="${VIPER_MARCH:-native}"
. "$VIPER_RUN/train.env"                                     # the run's training config and options, fixed at submission
if [ -f "$VIPER_RUN/dlz_input.bin" ]; then                   # submitted with VIPER_DLZ=<table>
    cp "$VIPER_RUN/dlz_input.bin" core/data/dlz_lut.bin
fi
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_JOB_PARTITION"
cat "$VIPER_RUN/commit.txt"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
