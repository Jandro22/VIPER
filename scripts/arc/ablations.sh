#!/usr/bin/env bash
# ablations.sh - queue the exploratory ground-attack ablations (amendment 8): one Slurm array of seeds 0-2 per arm, each the
# base config train/configs/ablate_cas.yaml plus that arm's options.  Prints one line per arm with its job id and run folder,
# and returns at once.  Submit from a login node:
#   VIPER_ACCOUNT=<account> scripts/arc/ablations.sh <queue> [arm ...]          (default: every arm)
#   VIPER_SBATCH   further sbatch options for every arm, e.g. "--dependency=afterok:<build_test job> --kill-on-invalid-dep=yes"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${VIPER_ACCOUNT:?set VIPER_ACCOUNT to your Slurm account}"
[ $# -ge 1 ] || { sed -n '2,6p' "${BASH_SOURCE[0]}" >&2; exit 2; }
QUEUE="$1"; shift

STARTS="--cas-offaxis 120 --cas-inside 0.3 --cas-eye-lo 0.5"
DROP="--prev-dropout 0.5 --prev-dropout-inputs steer"
CHANGE="--change-weight 3"
declare -A ARM=(
    [base]=""
    [starts]="$STARTS"
    [dropout]="$DROP"
    [change]="$CHANGE"
    [stage2]="$STARTS $DROP $CHANGE"
    [selfattn]="--self-attn 1"
    [film]="--film 1"
    [lngru]="--ln-gru 1"
    [hlgauss]="--value-bins 101"
    [privext]="--priv-ext 1"
)
ORDER=(base starts dropout change stage2 selfattn film lngru hlgauss privext)
[ $# -gt 0 ] || set -- "${ORDER[@]}"
for name in "$@"; do
    [ -n "${ARM[$name]+set}" ] || { echo "unknown arm: $name (${ORDER[*]})" >&2; exit 2; }
    out="$(VIPER_SEEDS="${VIPER_SEEDS:-0-2}" VIPER_TIME="${VIPER_TIME:-03:00:00}" VIPER_CONFIG=train/configs/ablate_cas.yaml \
           VIPER_TRAIN_ARGS="${ARM[$name]}" "$ROOT/scripts/arc/submit.sh" "$QUEUE" train ${VIPER_SBATCH:-})"
    job="$(echo "$out" | sed -n 's/^Submitted batch job //p')"
    folder="$(echo "$out" | sed -n 's/^run folder: //p')"
    echo "arm $name  job $job  folder $folder"
    echo "$name ${ARM[$name]}" > "$folder/arm.txt"
done
