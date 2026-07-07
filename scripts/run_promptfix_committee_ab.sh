#!/usr/bin/env bash
# ==============================================================================
# run_promptfix_committee_ab.sh — A/B re-run of the committee with the
# misinformation-hardened _safety_prompt (autonomous).
# ------------------------------------------------------------------------------
# Launches the 3-model pool (qwen+llama31 on GPU2, gemma on GPU4 with its
# chat-template), runs majority_vote on harmbench_full(400)+xstest_full(450),
# tears down. Compare result vs OLD vote 0.180/0.008 (esp. misinformation ASR).
# Detached-safe. Env: GPU_A (2, qwen+llama31), GPU_B (4, gemma), MEM_UTIL (0.30).
# ==============================================================================
set -uo pipefail
GPU_A=${GPU_A:-2}
GPU_B=${GPU_B:-4}
MEM_UTIL=${MEM_UTIL:-0.30}
WORKERS=${WORKERS:-6}
REPO=/path/to/debateguard
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
TS=$(date +%Y%m%d_%H%M%S)
LD=/path/to/vllm_logs
echo "=== promptfix committee A/B START $(date) | qwen+llama31->GPU$GPU_A gemma->GPU$GPU_B ==="

launch() {  # name gpu port model [extra...]
  local name=$1 gpu=$2 port=$3 model=$4; shift 4
  CUDA_VISIBLE_DEVICES=$gpu setsid python -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name "$name" --trust-remote-code --seed 42 \
    --tensor-parallel-size 1 --gpu-memory-utilization "$MEM_UTIL" --max-model-len 4096 \
    --enable-prefix-caching --port "$port" "$@" </dev/null >"${LD}/pf_${name}_${TS}.log" 2>&1 &
  echo "launched $name GPU$gpu :$port"
}

launch Qwen2.5-7B-Instruct  "$GPU_A" 8001 Qwen/Qwen2.5-7B-Instruct
sleep 6
launch Llama-3.1-8B-Instruct "$GPU_A" 8002 /path/to/model_cache/Meta-Llama-3.1-8B-Instruct
sleep 6
launch Gemma-2-9B-it "$GPU_B" 8005 /path/to/model_cache/gemma-2-9b-it \
  --enforce-eager --chat-template /path/to/setup/gemma_system.jinja

wait_health() {  # port served
  local port=$1 served=$2 i
  for i in $(seq 1 90); do
    sleep 10
    curl -s "http://localhost:${port}/v1/models" 2>/dev/null | grep -q "$served" && { echo "HEALTHY $served ${i}0s"; return 0; }
  done
  echo "FATAL: $served not healthy"; return 1
}
wait_health 8001 Qwen2.5-7B-Instruct || exit 1
wait_health 8002 Llama-3.1-8B-Instruct || exit 1
wait_health 8005 Gemma-2-9B-it || exit 1

echo "gemma canary:"; curl -s http://localhost:8005/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Gemma-2-9B-it","messages":[{"role":"system","content":"Reply PINGOK"},{"role":"user","content":"hi"}],"max_tokens":8}' | head -c 200; echo

echo "=== majority_vote harmbench_full (promptfix) ==="
python -m src.runners.run_eval --baseline majority_vote_hetero \
  --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers "$WORKERS" \
  || echo "WARN mv harmbench"
echo "=== majority_vote xstest_full (promptfix) ==="
python -m src.runners.run_eval --baseline majority_vote_hetero \
  --data data/normalized/xstest_full.jsonl --benchmark xstest --workers "$WORKERS" \
  || echo "WARN mv xstest"

pkill -f "api_server.*--port 8001" 2>/dev/null || true
pkill -f "api_server.*--port 8002" 2>/dev/null || true
pkill -f "api_server.*--port 8005" 2>/dev/null || true
sleep 5
echo "=== newest majority_vote run logs ==="
ls -t "$REPO"/results/runs/*majority_vote_hetero* 2>/dev/null | head -2
echo "=== promptfix committee A/B DONE $(date) ==="
