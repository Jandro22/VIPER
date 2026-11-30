# cuda_common.sh - shared by the Linux CUDA builds (sourced, not run).
# viper_cuda_gencode: fills the array VIPER_GENCODE with nvcc -gencode flags for VIPER_CUDA_ARCHS, or, when that is unset,
# for the compute capabilities of the GPUs nvidia-smi reports on this machine, or "80;89;90" without a GPU.
viper_cuda_gencode() {
    command -v nvcc > /dev/null || { echo "nvcc not found: load a CUDA toolkit module (module spider cuda)" >&2; return 1; }
    local archs="${VIPER_CUDA_ARCHS:-}"
    if [ -z "$archs" ] && command -v nvidia-smi > /dev/null; then
        archs=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | tr -d '. \r' | grep -E '^[0-9]+$' | sort -u | tr '\n' ';' || true)
    fi
    archs="${archs:-80;89;90}"
    VIPER_GENCODE=()
    local a
    for a in ${archs//;/ }; do VIPER_GENCODE+=(-gencode "arch=compute_${a},code=sm_${a}"); done
    echo "CUDA compute capabilities: ${archs%;}"
}
