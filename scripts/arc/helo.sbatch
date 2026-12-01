#!/usr/bin/env bash
# the anti-armour helicopter pilot (train/train_helo.py), one training seed per array task; a finished run is then compared
# with the scripted baselines (train/eval_helo.py).  Checkpoints, the C99 file and logs go to the run folder.
# Submit with:  VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> helo            (seeds: VIPER_SEEDS, default 0-2)
# Continue after a time limit or a failure, with the same code and options:
#               VIPER_CONTINUE=<run folder> VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> helo
#   VIPER_CONFIG     training config (default train/configs/helo.yaml)
#   VIPER_TRAIN_ARGS further train_helo.py options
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
CONFIG="${VIPER_CONFIG:-train/configs/helo.yaml}"
NAME="$(basename "$CONFIG" .yaml)_s$SEED"
mkdir -p "$VIPER_RUN/checkpoints"
OUT="$VIPER_RUN/checkpoints/$NAME.pt"
RESUME="$VIPER_RUN/checkpoints/${NAME}_resume.pt"
ARGS=(--config "$CONFIG" --seed "$SEED" --out "$OUT" --log-jsonl "$VIPER_RUN/logs/$NAME.jsonl")
[ ! -f "$RESUME" ] || ARGS+=(--resume "$RESUME")
# shellcheck disable=SC2086
python -u train/train_helo.py "${ARGS[@]}" ${VIPER_TRAIN_ARGS:-} &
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
echo "trainer exit $STATUS.  If the run is unfinished, continue it with: VIPER_CONTINUE=$VIPER_RUN scripts/arc/submit.sh <queue> helo"
if [ "$STATUS" = 0 ] && [ "$STOPPED" = 0 ]; then
    # the scripted baselines and the pilot on seeds of their own, not used in training or in the tests
    timeout 2700 python -u train/eval_helo.py --brain "$VIPER_RUN/checkpoints/$NAME.bin" --episodes 1024 --seed 7500029 \
        | tee "$VIPER_RUN/logs/${NAME}_eval.txt"
fi
exit "$STATUS"
