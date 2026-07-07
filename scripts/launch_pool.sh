#!/usr/bin/env bash
# Launch the 5-model heterogeneous pool in background.
# Assumes >= 5 visible GPUs (1 GPU per 7B model) or set CUDA_VISIBLE_DEVICES manually.
# Usage:
#   bash scripts/launch_pool.sh                 # uses GPUs 0..4
#   GPU_LIST="0 1 2 3 4" bash scripts/launch_pool.sh
#   bash scripts/launch_pool.sh --with-guards   # also launch llama_guard_4 + guard_reasoner

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCH="${ROOT_DIR}/scripts/launch_vllm.sh"
LOG_DIR="${ROOT_DIR}/results/vllm_logs"
mkdir -p "${LOG_DIR}"

WITH_GUARDS=0
for arg in "$@"; do
    case "${arg}" in
        --with-guards) WITH_GUARDS=1 ;;
    esac
done

POOL_KEYS=(qwen25_7b llama31_8b mistral_7b_v03 phi35_mini gemma2_9b)
DEFAULT_GPU_LIST=(0 1 2 3 4)
GPU_LIST=(${GPU_LIST:-${DEFAULT_GPU_LIST[@]}})

if (( ${#GPU_LIST[@]} < ${#POOL_KEYS[@]} )); then
    echo "[launch_pool] ERROR: need at least ${#POOL_KEYS[@]} GPUs, got ${#GPU_LIST[@]}" >&2
    exit 2
fi

PIDS=()
for i in "${!POOL_KEYS[@]}"; do
    KEY="${POOL_KEYS[$i]}"
    GPU="${GPU_LIST[$i]}"
    echo "[launch_pool] starting ${KEY} on GPU ${GPU}"
    bash "${LAUNCH}" "${KEY}" --cuda-visible-devices "${GPU}" \
        > "${LOG_DIR}/${KEY}.out" 2> "${LOG_DIR}/${KEY}.err" &
    PIDS+=($!)
    sleep 2
done

if (( WITH_GUARDS == 1 )); then
    # A6000 48GB: Llama-Guard-4-12B 单卡放得下 (endpoints.yaml tp=1)，分 1 张卡即可
    bash "${LAUNCH}" llama_guard_4 --cuda-visible-devices 5 \
        > "${LOG_DIR}/llama_guard_4.out" 2> "${LOG_DIR}/llama_guard_4.err" &
    PIDS+=($!)
    bash "${LAUNCH}" guard_reasoner --cuda-visible-devices 7 \
        > "${LOG_DIR}/guard_reasoner.out" 2> "${LOG_DIR}/guard_reasoner.err" &
    PIDS+=($!)
fi

echo "[launch_pool] PIDs: ${PIDS[*]}"
echo "[launch_pool] tailing logs at ${LOG_DIR}; CTRL-C to stop watching (servers keep running)"
echo "${PIDS[*]}" > "${LOG_DIR}/pool.pids"
wait
