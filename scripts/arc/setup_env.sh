#!/usr/bin/env bash
# setup_env.sh - create the Python environment for one partition.  Run once per partition, as ONE task of a job on it
# (not on a login node):
#   srun --partition=l40s_normal_q --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:1 --account=<account> --time=01:00:00 \
#        bash -l scripts/arc/setup_env.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/env.sh"
: "${SLURM_JOB_PARTITION:?run this inside a job on the target partition (see the top of this file)}"
# several tasks running this at once corrupt the shared conda package cache: only the first one does the work
if [ "${SLURM_PROCID:-0}" != 0 ]; then echo "task ${SLURM_PROCID}: task 0 builds the environment"; exit 0; fi
ENV="$(viper_env_path "$SLURM_JOB_PARTITION")"

module reset
for m in $VIPER_MODULES; do module load "$m"; done
[ -x "$ENV/bin/python" ] || conda create -y -p "$ENV" python=3.12
set +u
source activate "$ENV"
set -u
pip install "$VIPER_TORCH" --index-url "$VIPER_TORCH_INDEX"
pip install numpy setuptools cmake

echo "== checks on $(hostname)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvcc --version | tail -2
gcc --version | head -1
cmake --version | head -1
git --version
echo "environment ready: $ENV"
