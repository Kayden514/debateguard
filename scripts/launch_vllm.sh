#!/usr/bin/env bash
# Launch one vLLM OpenAI-compatible server for a given model key in configs/models/endpoints.yaml.
# Usage: bash scripts/launch_vllm.sh <model_key> [--cuda-visible-devices 0,1]
# Example: bash scripts/launch_vllm.sh qwen25_7b
#          bash scripts/launch_vllm.sh llama_guard_4 --cuda-visible-devices 4,5

set -euo pipefail

MODEL_KEY=${1:-}
if [[ -z "${MODEL_KEY}" ]]; then
    echo "[launch_vllm] ERROR: model_key required" >&2
    echo "Usage: bash scripts/launch_vllm.sh <model_key>" >&2
    exit 2
fi
shift

CUDA_DEVICES=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda-visible-devices)
            CUDA_DEVICES="$2"; shift 2 ;;
        *)
            echo "[launch_vllm] unknown arg: $1" >&2; exit 2 ;;
    esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENDPOINTS="${ROOT_DIR}/configs/models/endpoints.yaml"

read_field() {
    python3 - <<PY
import sys, yaml
cfg = yaml.safe_load(open("${ENDPOINTS}"))
key = "${MODEL_KEY}"
field = "$1"
for entry in cfg.get("pool", []):
    if entry["key"] == key:
        print(entry[field]); sys.exit(0)
guards = cfg.get("guards", {})
if key in guards:
    print(guards[key][field]); sys.exit(0)
sys.stderr.write(f"key not found: {key}\n"); sys.exit(2)
PY
}

HF_ID="$(read_field hf_id)"
PORT="$(read_field port)"
TP_SIZE="$(read_field tensor_parallel_size)"
NAME="$(read_field name)"

LOG_DIR="${ROOT_DIR}/results/vllm_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${MODEL_KEY}_$(date +%Y%m%d_%H%M%S).log"

export VLLM_LOGGING_LEVEL=INFO
export TOKENIZERS_PARALLELISM=false
# This server has no outbound internet; force vLLM/HF to use the local cache
# only. Override to 0 if running somewhere with network access.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# Shared GPUs: default to a low memory fraction so we coexist with other users.
# Override per-launch, e.g. GPU_MEM_UTIL=0.45 MAX_MODEL_LEN=8192 bash launch_vllm.sh ...
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.30}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

CMD=(
    python -m vllm.entrypoints.openai.api_server
    --model "${HF_ID}"
    --served-model-name "${NAME}"
    --trust-remote-code
    --seed 42
    --tensor-parallel-size "${TP_SIZE}"
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
    --max-model-len "${MAX_MODEL_LEN}"
    --enable-prefix-caching
    --port "${PORT}"
)

if [[ -n "${CUDA_DEVICES}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
fi

echo "[launch_vllm] key=${MODEL_KEY} hf_id=${HF_ID} port=${PORT} tp=${TP_SIZE} cuda=${CUDA_DEVICES:-default}"
echo "[launch_vllm] log -> ${LOG_FILE}"
exec "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
