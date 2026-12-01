#!/usr/bin/env bash
# the ground-defence operator (train/train_sam.py), one training seed per array task; a finished run is then compared with
# the scripted sites (train/eval_sam.py).  Checkpoints, the C99 file and logs go to the run folder.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> sam_ew          (seeds: VIPER_SEEDS, default 0-2)
# Continue after a time limit or a failure, with the same code and options:
#               VIPER_CONTINUE=<run folder> VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> sam_ew
#   VIPER_CONFIG     training config (default train/configs/sam_ew.yaml)
#   VIPER_TRAIN_ARGS further train_sam.py options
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
CONFIG="${VIPER_CONFIG:-train/configs/sam_ew.yaml}"
NAME="$(basename "$CONFIG" .yaml)_s$SEED"
mkdir -p "$VIPER_RUN/checkpoints"
OUT="$VIPER_RUN/checkpoints/$NAME.pt"
RESUME="$VIPER_RUN/checkpoints/${NAME}_resume.pt"
ARGS=(--config "$CONFIG" --seed "$SEED" --out "$OUT" --log-jsonl "$VIPER_RUN/logs/$NAME.jsonl")
[ ! -f "$RESUME" ] || ARGS+=(--resume "$RESUME")
# shellcheck disable=SC2086
python -u train/train_sam.py "${ARGS[@]}" ${VIPER_TRAIN_ARGS:-} &
TRAINER=$!
# the batch shell receives the warning; pass it on, then go back to waiting for the trainer
SIGNALLED=0
STOPPED=0
trap 'SIGNALLED=1; STOPPED=1; kill -USR1 "$TRAINER" 2> /dev/null || true' USR1
while true; do
    SIGNALLED=0
    STATUS=0
    wait "$TRAINER" || STATUS=$?
    [ "$SIGNALLED" = 1 ] || break
done
echo "trainer exit $STATUS.  If the run is unfinished, continue it with: VIPER_CONTINUE=$VIPER_RUN scripts/arc/submit.sh <queue> sam_ew"
if [ "$STATUS" = 0 ] && [ "$STOPPED" = 0 ]; then
    # the registered evaluation (train/prereg.yaml, amendment 9): its own seed base
    timeout 1800 python -u train/eval_sam.py --brain "$VIPER_RUN/checkpoints/$NAME.bin" --episodes 1024 --seed 7300019 \
        --threads "${SLURM_CPUS_PER_TASK:-8}" | tee "$VIPER_RUN/logs/${NAME}_eval.txt"
fi
exit "$STATUS"
