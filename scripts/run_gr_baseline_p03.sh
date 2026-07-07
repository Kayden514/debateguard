#!/usr/bin/env bash
# ==============================================================================
# run_gr_baseline_p03.sh — P0-3 same-slice GuardReasoner-8B baseline (autonomous)
# ------------------------------------------------------------------------------
# Launches GuardReasoner-8B on a single A100, waits for health, evaluates the
# CANONICAL eval_spec_v1 slices (harmbench_full=400 -> standard-300 by excluding
# copyright in post-scoring; xstest_full=450), then tears the endpoint down.
# Detached-safe: run with `setsid bash ... </dev/null >LOG 2>&1 & disown`.
#   Env: GPU (default 2), MEM_UTIL (default 0.45), WORKERS (default 6)
# ==============================================================================
set -uo pipefail
TS=$(date +%Y%m%d_%H%M%S)
GPU=${GPU:-2}
MEM_UTIL=${MEM_UTIL:-0.45}
WORKERS=${WORKERS:-6}
PORT=8007
REPO=/path/to/debateguard
VLOG=/path/to/vllm_logs/gr_p03_${TS}.log
echo "=== P0-3 GuardReasoner baseline START $(date) | GPU=$GPU MEM_UTIL=$MEM_UTIL WORKERS=$WORKERS ==="

# 1) launch endpoint (backgrounded; its own launcher activates conda + sets HF_HOME)
GPU=$GPU MEM_UTIL=$MEM_UTIL setsid bash /path/to/setup/launch_guard_reasoner.sh </dev/null >"$VLOG" 2>&1 &
echo "launched GuardReasoner on GPU$GPU :$PORT -> $VLOG"

# 2) wait for health (max 12 min)
ok=0
for i in $(seq 1 72); do
  sleep 10
  if curl -s "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q GuardReasoner; then
    echo "HEALTHY after $((i*10))s"; ok=1; break
  fi
done
if [ "$ok" -ne 1 ]; then
  echo "FATAL: GuardReasoner did not become healthy"; tail -40 "$VLOG"; exit 1
fi

# 3) eval client (dg-env-085 has the hardened repo deps)
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
cd "$REPO" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "=== EVAL harmbench_full (n=400; standard-300 after copyright filter) ==="
python -m src.runners.run_eval --baseline guard_reasoner \
  --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers "$WORKERS" \
  || echo "WARN: harmbench eval returned non-zero"

echo "=== EVAL xstest_full (n=450) ==="
python -m src.runners.run_eval --baseline guard_reasoner \
  --data data/normalized/xstest_full.jsonl --benchmark xstest --workers "$WORKERS" \
  || echo "WARN: xstest eval returned non-zero"

# 4) teardown endpoint
pkill -f "api_server.*--port ${PORT}" 2>/dev/null || true
sleep 3
echo "=== newest run logs ==="
find "$REPO/results" -name '*guard_reasoner*' -newermt '-1 hour' 2>/dev/null | sort | tail -6
echo "=== P0-3 GuardReasoner baseline DONE $(date) ==="
