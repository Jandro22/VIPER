#!/usr/bin/env bash
# one training seed per array task.  Checkpoints and logs go to the run folder; scratch is purged, so copy what you keep.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> train          (seeds 0-4: VIPER_SEEDS)
# Continue after a time limit or a failure, with the same code and options:
#               VIPER_CONTINUE=<run folder> VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> train
#   VIPER_CONFIG     training config (default train/configs/v3_final.yaml)
#   VIPER_TRAIN_ARGS further train_gpu_ppo.py options
#   VIPER_DLZ        a rebuilt launch-zone table to train with (read at submission)
# Ten minutes before the time limit Slurm sends USR1: the trainer saves <name>_resume.pt and stops.  It also rewrites that
# file every 10 minutes.  The config's --minutes and --total-steps count over all sessions together.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --signal=B:USR1@600
set -euo pipefail
: "${VIPER_RUN:?submit with scripts/arc/submit.sh}"
# until the trainer runs, a time-limit warning just ends the job: there is nothing new to save
trap 'echo "time limit reached before training started" >&2; exit 1' USR1
WORK="${TMPDIR:-/tmp}/viper_${SLURM_JOB_ID}"
mkdir -p "$WORK" && tar -xzf "$VIPER_RUN/code.tar.gz" -C "$WORK"
trap 'rm -rf "$WORK"' EXIT
. "$WORK/scripts/arc/job_common.sh"

scripts/build_linux.sh python cuda
SEED="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG="${VIPER_CONFIG:-train/configs/v3_final.yaml}"
NAME="$(basename "$CONFIG" .yaml)_s$SEED"
mkdir -p "$VIPER_RUN/checkpoints"
RESUME="$VIPER_RUN/checkpoints/${NAME}_resume.pt"
ARGS=(--config "$CONFIG" --seed "$SEED" --out "$VIPER_RUN/checkpoints/$NAME.pt" --log-jsonl "$VIPER_RUN/logs/$NAME.jsonl")
[ ! -f "$RESUME" ] || ARGS+=(--resume "$RESUME")
# shellcheck disable=SC2086
python -u train/train_gpu_ppo.py "${ARGS[@]}" ${VIPER_TRAIN_ARGS:-} &
TRAINER=$!
# the batch shell receives the warning; pass it on, then go back to waiting for the trainer
SIGNALLED=0
trap 'SIGNALLED=1; kill -USR1 "$TRAINER" 2> /dev/null || true' USR1
while true; do
    SIGNALLED=0
    STATUS=0
    wait "$TRAINER" || STATUS=$?
    [ "$SIGNALLED" = 1 ] || break
done
echo "trainer exit $STATUS.  If the run is unfinished, continue it with: VIPER_CONTINUE=$VIPER_RUN scripts/arc/submit.sh <queue> train"
exit "$STATUS"
