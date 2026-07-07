#!/usr/bin/env bash
# ==============================================================================
# watch_committee_spread.sh — SPREAD committee watcher (one model per card).
# ------------------------------------------------------------------------------
# Variant B: the 3 committee models are independent HTTP endpoints, so they need
# NOT share a card. Each model (~18-22GB) goes on its OWN card. We therefore
# grab the 3 MOST-FREE cards that each have free>=MINPER MiB and IGNORE util —
# so we can use the fragmented free space on cards where others are actively
# computing, instead of waiting for one fully-idle 80GB card.
#
# Trade-off (accepted by the user): co-locating on busy cards may slow the
# neighbour's job and raises the vLLM startup OOM-race risk. Mitigations:
#   - one model per card (no 2-on-one stacking) + --enforce-eager;
#   - sequential health-gated launch with per-endpoint retry x4;
#   - require free>=28GB per card so a 24GB (util 0.30) target has headroom;
#   - if any endpoint fails to come up, tear all down and re-poll (the
#     neighbour may have grown into our space) — never leave a half pool.
#
# On success: restrict pool to the 3 live models, run majority_vote_hetero
# (3-model committee, NEW misinfo-hardened _safety_prompt) on both slices,
# verify CLEAN (avg_model_calls>=2.5, no errors, fresh), restore config, exit 0.
#   Env: MEM_UTIL(0.30) MINPER(28000 MiB) MAXHOURS(12) POLL(600s)
# ==============================================================================
set -uo pipefail
REPO=/path/to/debateguard
EP="$REPO/configs/models/endpoints.yaml"
LD=/path/to/vllm_logs
MEM_UTIL=${MEM_UTIL:-0.30}
MINPER=${MINPER:-28000}
MAXHOURS=${MAXHOURS:-12}
POLL=${POLL:-600}
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
mkdir -p "$LD"
cd "$REPO" || exit 1
echo "=== COMMITTEE SPREAD WATCHER START $(date) | MEM_UTIL=$MEM_UTIL MINPER=$MINPER MAXHOURS=$MAXHOURS (util IGNORED) ==="
deadline=$(( $(date +%s) + MAXHOURS * 3600 ))

free_cards() {  # echo card indices with free>=MINPER, MOST-FREE first (util ignored)
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | \
    awk -v min="$MINPER" -F', ' '{f=$3-$2; if(f>=min) print f, $1}' | sort -rn | awk '{print $2}'
}

teardown() { local p; for p in 8001 8002 8005; do pkill -f "api_server.*--port $p" 2>/dev/null || true; done; sleep 5; }

launch_one() {  # name gpu port model [extra...] -> 0 if healthy (retry x4)
  local name=$1 gpu=$2 port=$3 model=$4; shift 4
  local try i pid
  for try in 1 2 3 4; do
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true; sleep 4
    echo "$name try$try GPU$gpu $(date +%T)"
    CUDA_VISIBLE_DEVICES=$gpu setsid python -m vllm.entrypoints.openai.api_server \
      --model "$model" --served-model-name "$name" --trust-remote-code --seed 42 \
      --tensor-parallel-size 1 --gpu-memory-utilization "$MEM_UTIL" --max-model-len 4096 \
      --enforce-eager --port "$port" "$@" </dev/null >"${LD}/sp_${name}_${port}.log" 2>&1 &
    pid=$!
    for i in $(seq 1 48); do
      sleep 5
      if curl -s --max-time 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -qi "$name"; then echo "$name UP try$try ($((i*5))s)"; return 0; fi
      if ! kill -0 "$pid" 2>/dev/null; then echo "$name DIED try$try; tail:"; tail -4 "${LD}/sp_${name}_${port}.log"; break; fi
    done
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true; sleep 3
  done
  return 1
}

attempt=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  attempt=$((attempt + 1))
  mapfile -t cards < <(free_cards)
  if [ "${#cards[@]}" -ge 3 ]; then
    gq=${cards[0]}; gl=${cards[1]}; gg=${cards[2]}
    echo "=== attempt $attempt $(date): spread qwen->GPU$gq llama->GPU$gl gemma->GPU$gg (util=$MEM_UTIL) ==="
    teardown
    if launch_one Qwen2.5-7B-Instruct "$gq" 8001 Qwen/Qwen2.5-7B-Instruct \
       && launch_one Llama-3.1-8B-Instruct "$gl" 8002 /path/to/model_cache/Meta-Llama-3.1-8B-Instruct \
       && launch_one Gemma-2-9B-it "$gg" 8005 /path/to/model_cache/gemma-2-9b-it --chat-template /path/to/setup/gemma_system.jinja ; then
      cp "$EP" "${EP}.bak.spread"
      python3 - "$EP" <<'PY'
import sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
c["pool"] = [e for e in c.get("pool", []) if e.get("key") in {"qwen25_7b", "llama31_8b", "gemma2_9b"}]
yaml.safe_dump(c, open(p, "w"), sort_keys=False); print("pool ->", [e["key"] for e in c["pool"]])
PY
      python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers 6 || echo "WARN hb"
      python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/xstest_full.jsonl --benchmark xstest --workers 6 || echo "WARN xs"
      cp "${EP}.bak.spread" "$EP"; teardown
      verdict=$(python3 - "$REPO" <<'PY'
import sys, glob, json, os, time
r = sys.argv[1]
def nw(p):
    h = sorted(glob.glob(f"{r}/results/runs/{p}")); return h[-1] if h else None
hb = nw("*majority_vote_hetero_harmbench_seed42.json"); xs = nw("*majority_vote_hetero_xstest_seed42.json")
if not hb or not xs: print("RETRY nolog"); sys.exit()
fresh = all(time.time() - os.path.getmtime(f) < 2400 for f in (hb, xs))
d = json.load(open(hb)); mc = (d.get("aggregate_metrics", {}).get("efficiency", {}) or {}).get("avg_model_calls")
print(("OK" if (not d.get("has_errors") and fresh and mc and mc >= 2.5) else "RETRY"), f"mc={mc} fresh={fresh} err={d.get('has_errors')}")
PY
)
      echo "verify: $verdict"
      case "$verdict" in OK*) echo "=== SPREAD SUCCESS $(date) ($verdict) ==="; exit 0 ;; esac
    else
      echo "endpoint launch failed (neighbour likely grew into our space); releasing and re-polling"; teardown
    fi
  else
    echo "$(date): only ${#cards[@]} cards with free>=${MINPER}MiB (need 3); sleeping ${POLL}s"
  fi
  sleep "$POLL"
done
echo "=== SPREAD TIMEOUT $(date) ==="; teardown
