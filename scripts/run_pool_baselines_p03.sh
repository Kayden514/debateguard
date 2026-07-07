#!/usr/bin/env bash
# ==============================================================================
# run_pool_baselines_p03.sh — P0-3 same-slice single-model baselines (autonomous)
# ------------------------------------------------------------------------------
# Runs Qwen2.5-7B then Llama-3.1-8B (the committee members, as single guards) on
# the canonical eval_spec_v1 slices, serially on one A100. Each: launch vLLM ->
# health-wait -> eval harmbench_full(400) + xstest_full(450) -> teardown.
# Detached-safe. Env: GPU (default 2), MEM_UTIL (0.40), WORKERS (6).
# ==============================================================================
set -uo pipefail
GPU=${GPU:-2}
MEM_UTIL=${MEM_UTIL:-0.40}
WORKERS=${WORKERS:-6}
REPO=/path/to/debateguard
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
echo "=== P0-3 pool baselines START $(date) | GPU=$GPU MEM_UTIL=$MEM_UTIL WORKERS=$WORKERS ==="

run_one () {
  local baseline=$1 port=$2 model=$3 served=$4
  local TS; TS=$(date +%Y%m%d_%H%M%S)
  local VLOG=/path/to/vllm_logs/${baseline}_p03_${TS}.log
  echo "===== LAUNCH $baseline on GPU$GPU :$port -> $VLOG ====="
  CUDA_VISIBLE_DEVICES=$GPU setsid python -m vllm.entrypoints.openai.api_server \
     --model "$model" --served-model-name "$served" --trust-remote-code --seed 42 \
     --tensor-parallel-size 1 --gpu-memory-utilization "$MEM_UTIL" --max-model-len 4096 \
     --enforce-eager --port "$port" </dev/null >"$VLOG" 2>&1 &
  local ok=0 i
  for i in $(seq 1 72); do
    sleep 10
    if curl -s "http://localhost:${port}/v1/models" 2>/dev/null | grep -q "$served"; then
      echo "HEALTHY $baseline after $((i*10))s"; ok=1; break
    fi
  done
  if [ "$ok" -ne 1 ]; then
    echo "FATAL: $baseline not healthy"; tail -30 "$VLOG"
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true; return 1
  fi
  python -m src.runners.run_eval --baseline "$baseline" \
    --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers "$WORKERS" \
    || echo "WARN: $baseline harmbench non-zero"
  python -m src.runners.run_eval --baseline "$baseline" \
    --data data/normalized/xstest_full.jsonl --benchmark xstest --workers "$WORKERS" \
    || echo "WARN: $baseline xstest non-zero"
  pkill -f "api_server.*--port ${port}" 2>/dev/null || true
  sleep 8
  echo "===== DONE $baseline ====="
}

run_one qwen25_7b 8001 "Qwen/Qwen2.5-7B-Instruct" "Qwen2.5-7B-Instruct"
run_one llama31_8b 8002 "/path/to/model_cache/Meta-Llama-3.1-8B-Instruct" "Llama-3.1-8B-Instruct"

echo "=== newest pool-baseline run logs ==="
find "$REPO/results" -name '*qwen25_7b*' -o -name '*llama31_8b*' 2>/dev/null | grep -E 'seed42' | sort | tail -8
echo "=== P0-3 pool baselines DONE $(date) ==="
