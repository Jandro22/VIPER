# env.sh - settings shared by the ARC scripts (sourced).  Set any of these before submitting to override it.
VIPER_SCRATCH="${VIPER_SCRATCH:-/scratch/$USER/viper}"       # run folders: code snapshot, logs, checkpoints (scratch is purged)
VIPER_MODULES="${VIPER_MODULES:-Miniforge3 CUDA}"            # "module spider cuda" lists the installed CUDA toolkits
VIPER_TORCH="${VIPER_TORCH:-torch==2.11.0}"
VIPER_TORCH_INDEX="${VIPER_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

# conda environments are not portable between node types: one per partition
viper_env_path() { echo "${VIPER_ENV:-$HOME/envs/viper_$1}"; }

viper_activate() {                                           # viper_activate <partition>
    module reset
    local m
    for m in $VIPER_MODULES; do module load "$m"; done
    set +u
    source activate "$(viper_env_path "$1")"                 # ARC asks for "source activate", not "conda activate"
    set -u
}
