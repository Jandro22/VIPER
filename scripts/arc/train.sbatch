#!/usr/bin/env bash
# one training seed per array task.  Checkpoints and logs go to the run folder; scratch is purged, so copy what you keep.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> train          (seeds 0-4: VIPER_SEEDS)
#   VIPER_CONFIG     training config (default train/configs/v3_final.yaml)
#   VIPER_TRAIN_ARGS further train_gpu_ppo.py options
#   VIPER_DLZ        a rebuilt launch-zone table to train with (read at submission)
# A run cannot resume: it must finish inside the job's time limit (v3_final stops itself after 720 minutes).
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
set -euo pipefail
: "${VIPER_RUN:?submit with scripts/arc/submit.sh}"
WORK="${TMPDIR:-/tmp}/viper_${SLURM_JOB_ID}"
mkdir -p "$WORK" && tar -xzf "$VIPER_RUN/code.tar.gz" -C "$WORK"
trap 'rm -rf "$WORK"' EXIT
. "$WORK/scripts/arc/job_common.sh"

scripts/build_linux.sh python cuda
SEED="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG="${VIPER_CONFIG:-train/configs/v3_final.yaml}"
NAME="$(basename "$CONFIG" .yaml)_s$SEED"
mkdir -p "$VIPER_RUN/checkpoints"
# shellcheck disable=SC2086
python -u train/train_gpu_ppo.py --config "$CONFIG" --seed "$SEED" --out "$VIPER_RUN/checkpoints/$NAME.pt" \
    --log-jsonl "$VIPER_RUN/logs/$NAME.jsonl" ${VIPER_TRAIN_ARGS:-}
