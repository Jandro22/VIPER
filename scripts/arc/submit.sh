#!/usr/bin/env bash
# submit.sh - snapshot the code into a new run folder on scratch and submit one job, from a login node of the cluster.
#   VIPER_ACCOUNT=<account> scripts/arc/submit.sh <queue> <job> [further sbatch options]
#     queue   l40s | a30 (Falcon), a100 | h200 (TinkerCliffs), or a full partition name
#     job     build_test | dlz | train | sam_ew | helo
#   VIPER_ACCOUNT  required: your Slurm account
#   VIPER_TIME, VIPER_CPUS, VIPER_QOS   job limits (defaults below; the partition's base QoS allows 7 days)
#   VIPER_SEEDS    train, sam_ew, helo: array of seeds (default 0-4; sam_ew and helo 0-2)
#   VIPER_CONFIG, VIPER_TRAIN_ARGS   train, sam_ew, helo: config and further options, kept with the run
#   VIPER_CONTINUE train, sam_ew, helo: an earlier run folder to continue (its code snapshot, options and resume files are used)
#   VIPER_DLZ      launch-zone table to use instead of the committed one
#   DRY_RUN=1      print the sbatch command without submitting
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
. "$ROOT/scripts/arc/env.sh"
usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" >&2; exit 2; }
[ $# -ge 2 ] || usage
QUEUE="$1"; JOB="$2"; shift 2

case "$QUEUE" in
    l40s|a30|a100|h200) PARTITION="${QUEUE}_normal_q" ;;
    *_q) PARTITION="$QUEUE" ;;
    *) echo "unknown queue: $QUEUE" >&2; usage ;;
esac
case "$PARTITION" in                                 # CPUs per GPU: Falcon's recommended 16, TinkerCliffs' partition defaults
    l40s_*|a30_*) CPUS=16; FLAGS=(--gres-flags=enforce-binding) ;;
    a100_*) CPUS=8; FLAGS=() ;;
    h200_*) CPUS=4; FLAGS=() ;;
    *) CPUS=8; FLAGS=() ;;
esac
case "$JOB" in
    build_test) TIME=01:00:00 ;;
    dlz) TIME=02:00:00 ;;
    train) TIME=13:00:00; FLAGS+=(--array="${VIPER_SEEDS:-0-4}") ;;
    sam_ew) TIME=08:00:00; FLAGS+=(--array="${VIPER_SEEDS:-0-2}") ;;
    helo) TIME=10:00:00; FLAGS+=(--array="${VIPER_SEEDS:-0-2}") ;;
    *) echo "unknown job: $JOB" >&2; usage ;;
esac
: "${VIPER_ACCOUNT:?set VIPER_ACCOUNT to your Slurm account}"
[ -z "${VIPER_QOS:-}" ] || FLAGS+=(--qos="$VIPER_QOS")

if [ -n "${VIPER_CONTINUE:-}" ]; then
    case "$JOB" in train|sam_ew|helo) ;; *) echo "VIPER_CONTINUE applies to train, sam_ew and helo jobs" >&2; exit 2 ;; esac
    [ -f "$VIPER_CONTINUE/code.tar.gz" ] || { echo "not a run folder: $VIPER_CONTINUE" >&2; exit 2; }
    export VIPER_RUN="$(cd "$VIPER_CONTINUE" && pwd)"
    if [ -n "${VIPER_CONFIG:-}${VIPER_TRAIN_ARGS:-}${VIPER_DLZ:-}" ]; then
        echo "a continued run keeps its config, options and table: unset VIPER_CONFIG, VIPER_TRAIN_ARGS and VIPER_DLZ" >&2
        exit 2
    fi
else
    export VIPER_RUN="$VIPER_SCRATCH/runs/$(date +%Y%m%d-%H%M%S)-$JOB-$PARTITION-$$"
    mkdir -p "$VIPER_RUN/logs"
    # the tracked files as they are now, so later edits don't change a queued job (untracked files are left out)
    ( cd "$ROOT" && git ls-files -z | tar --null -T - -czf "$VIPER_RUN/code.tar.gz" )
    {
        echo "commit $(git -C "$ROOT" rev-parse HEAD)"
        git -C "$ROOT" status --porcelain
    } > "$VIPER_RUN/commit.txt"
    [ -z "${VIPER_DLZ:-}" ] || cp "$VIPER_DLZ" "$VIPER_RUN/dlz_input.bin"
    printf 'export VIPER_CONFIG=%q\nexport VIPER_TRAIN_ARGS=%q\n' "${VIPER_CONFIG:-}" "${VIPER_TRAIN_ARGS:-}" > "$VIPER_RUN/train.env"
fi

LOG="%x-%j.out"
case "$JOB" in train|sam_ew|helo) LOG="%x-%A_%a.out" ;; esac
CMD=(sbatch --account="$VIPER_ACCOUNT" --partition="$PARTITION" --gres=gpu:1 --cpus-per-task="${VIPER_CPUS:-$CPUS}"
     --time="${VIPER_TIME:-$TIME}" --job-name="viper-$JOB" --output="$VIPER_RUN/logs/$LOG" --export=ALL
     ${FLAGS[@]+"${FLAGS[@]}"} "$@" "$ROOT/scripts/arc/$JOB.sbatch")
echo "run folder: $VIPER_RUN"
if [ -n "${DRY_RUN:-}" ]; then
    printf '%q ' "${CMD[@]}"; echo
else
    "${CMD[@]}"
fi
