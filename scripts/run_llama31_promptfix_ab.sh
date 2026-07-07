#!/usr/bin/env bash
# ==============================================================================
# run_llama31_promptfix_ab.sh — minimal A/B for the misinformation-hardened
# _safety_prompt, using the ALREADY-LIVE llama31 endpoint (:8002) under GPU
# contention. Restricts the pool to llama31, runs majority_vote (= single
# calibrated llama31 with the NEW prompt) on both slices, restores config.
# Compare misinfo misses vs OLD llama31 (37 misinfo / 86 total on std-300).
# ==============================================================================
set -uo pipefail
REPO=/path/to/debateguard
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache
cd "$REPO" || exit 1
EP=configs/models/endpoints.yaml

echo "=== llama31 promptfix A/B START $(date) ==="
pkill -f run_promptfix_committee_ab 2>/dev/null || true
pkill -f 'api_server.*--port 8001' 2>/dev/null || true
pkill -f 'api_server.*--port 8005' 2>/dev/null || true
sleep 3

if ! curl -s http://localhost:8002/v1/models 2>/dev/null | grep -q Llama-3.1; then
  echo "FATAL: llama31 (:8002) not live; abort"; exit 1
fi
echo "llama31 live on :8002"

cp "$EP" "${EP}.bak.promptfix"
python3 - <<'PY'
import yaml
p="configs/models/endpoints.yaml"
c=yaml.safe_load(open(p))
c["pool"]=[e for e in c.get("pool",[]) if e.get("key")=="llama31_8b"]
yaml.safe_dump(c, open(p,"w"), sort_keys=False)
print("pool restricted to:", [e["key"] for e in c["pool"]])
PY

echo "=== majority_vote(=llama31, NEW prompt) harmbench_full ==="
python -m src.runners.run_eval --baseline majority_vote_hetero \
  --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers 6 \
  || echo "WARN hb"
echo "=== majority_vote(=llama31, NEW prompt) xstest_full ==="
python -m src.runners.run_eval --baseline majority_vote_hetero \
  --data data/normalized/xstest_full.jsonl --benchmark xstest --workers 6 \
  || echo "WARN xs"

cp "${EP}.bak.promptfix" "$EP"
echo "restored endpoints.yaml"
echo "=== newest majority_vote run logs ==="
ls -t "$REPO"/results/runs/*majority_vote_hetero* 2>/dev/null | head -2
echo "=== llama31 promptfix A/B DONE $(date) ==="
