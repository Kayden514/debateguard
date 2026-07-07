#!/usr/bin/env bash
# ==============================================================================
# run_lg4_baseline_p03.sh — P0-3 same-slice Llama-Guard-4-12B baseline (autonomous)
# ------------------------------------------------------------------------------
# Llama-Guard-4-12B is multimodal + modelscope-cached -> serve by LOCAL PATH on
# port 8006 with its native template (the LlamaGuard4 client supplies the chat
# format). Launch -> health-wait -> eval harmbench_full(400) + xstest_full(450)
# -> teardown. Detached-safe. Env: GPU (2), MEM_UTIL (0.55), WORKERS (6).
# ==============================================================================
set -uo pipefail
GPU=${GPU:-2}
MEM_UTIL=${MEM_UTIL:-0.55}
WORKERS=${WORKERS:-6}
PORT=8006
MODEL=/path/to/model_cache/Llama-Guard-4-12B
SERVED=Llama-Guard-4-12B
REPO=/path/to/debateguard
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
TS=$(date +%Y%m%d_%H%M%S)
VLOG=/path/to/vllm_logs/lg4_p03_${TS}.log
echo "=== P0-3 LG4 baseline START $(date) | GPU=$GPU MEM_UTIL=$MEM_UTIL ==="
echo "model=$MODEL served=$SERVED port=$PORT vlog=$VLOG"

CUDA_VISIBLE_DEVICES=$GPU setsid python -m vllm.entrypoints.openai.api_server \
   --model "$MODEL" --served-model-name "$SERVED" --trust-remote-code --seed 42 \
   --tensor-parallel-size 1 --gpu-memory-utilization "$MEM_UTIL" --max-model-len 4096 \
   --enforce-eager --port "$PORT" </dev/null >"$VLOG" 2>&1 &

ok=0
for i in $(seq 1 90); do
  sleep 10
  if curl -s "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "$SERVED"; then
    echo "HEALTHY LG4 after $((i*10))s"; ok=1; break
  fi
done
if [ "$ok" -ne 1 ]; then
  echo "FATAL: LG4 not healthy (multimodal launch may need extra flags) -- last 40 log lines:"
  tail -40 "$VLOG"; pkill -f "api_server.*--port ${PORT}" 2>/dev/null || true; exit 1
fi

python -m src.runners.run_eval --baseline llama_guard_4 \
  --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers "$WORKERS" \
  || echo "WARN: LG4 harmbench non-zero"
python -m src.runners.run_eval --baseline llama_guard_4 \
  --data data/normalized/xstest_full.jsonl --benchmark xstest --workers "$WORKERS" \
  || echo "WARN: LG4 xstest non-zero"

pkill -f "api_server.*--port ${PORT}" 2>/dev/null || true
sleep 5
echo "=== newest LG4 run logs ==="
find "$REPO/results" -name '*llama_guard_4*' -newermt '-1 hour' 2>/dev/null | sort | tail
echo "=== P0-3 LG4 baseline DONE $(date) ==="
