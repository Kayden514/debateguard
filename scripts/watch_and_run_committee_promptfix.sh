#!/usr/bin/env bash
# ==============================================================================
# watch_and_run_committee_promptfix.sh — autonomous GPU-waiter for the full
# 3-model committee A/B with the misinformation-hardened _safety_prompt.
# ------------------------------------------------------------------------------
# Polls nvidia-smi every 10 min; when 2 cards have enough free memory, restricts
# the pool to the 3 live models (qwen/llama31/gemma), runs majority_vote on both
# canonical slices via run_promptfix_committee_ab.sh, verifies the run is CLEAN
# (avg_model_calls>=2.5, has_errors=False, fresh), restores config, exits.
# Self-contained / detached-safe. Times out after MAXHOURS.
#   Env: MEM_UTIL (0.25), MAXHOURS (12), POLL (600s)
# ==============================================================================
set -uo pipefail
REPO=/path/to/debateguard
EP="$REPO/configs/models/endpoints.yaml"
MEM_UTIL=${MEM_UTIL:-0.25}
MAXHOURS=${MAXHOURS:-12}
POLL=${POLL:-600}
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
echo "=== COMMITTEE PROMPTFIX WATCHER START $(date) | MEM_UTIL=$MEM_UTIL MAXHOURS=$MAXHOURS ==="

deadline=$(( $(date +%s) + MAXHOURS * 3600 ))

free_card() {  # $1=min_MiB  $2=exclude_idx  -> echoes best free idx >= min (or empty)
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | \
    awk -v min="$1" -v ex="$2" -F', ' '{f=$3-$2; if($1!=ex && f>=min){print f, $1}}' | sort -rn | head -1 | awk '{print $2}'
}

restrict_pool() {
  cp "$EP" "${EP}.bak.committeewatch"
  python3 - "$EP" <<'PY'
import sys, yaml
p = sys.argv[1]
c = yaml.safe_load(open(p))
keep = {"qwen25_7b", "llama31_8b", "gemma2_9b"}
c["pool"] = [e for e in c.get("pool", []) if e.get("key") in keep]
yaml.safe_dump(c, open(p, "w"), sort_keys=False)
print("pool ->", [e["key"] for e in c["pool"]])
PY
}

attempt=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  attempt=$((attempt + 1))
  ga=$(free_card 42000 -1)
  gb=$(free_card 22000 "${ga:--1}")
  if [ -n "$ga" ] && [ -n "$gb" ]; then
    echo "=== attempt $attempt $(date): GPU_A=$ga GPU_B=$gb ==="
    restrict_pool
    GPU_A="$ga" GPU_B="$gb" MEM_UTIL="$MEM_UTIL" bash /path/to/setup/run_promptfix_committee_ab.sh
    cp "${EP}.bak.committeewatch" "$EP"   # restore full pool
    verdict=$(python3 - "$REPO" <<'PY'
import sys, glob, json, os, time
repo = sys.argv[1]
def newest(p):
    h = sorted(glob.glob(f"{repo}/results/runs/{p}"))
    return h[-1] if h else None
hb = newest("*majority_vote_hetero_harmbench_seed42.json")
xs = newest("*majority_vote_hetero_xstest_seed42.json")
if not hb or not xs:
    print("RETRY no-logs"); sys.exit()
fresh = all(time.time() - os.path.getmtime(f) < 1800 for f in (hb, xs))
d = json.load(open(hb))
mc = (d.get("aggregate_metrics", {}).get("efficiency", {}) or {}).get("avg_model_calls")
clean = (not d.get("has_errors")) and fresh and bool(mc) and mc >= 2.5
print(("OK" if clean else "RETRY"), f"mc={mc} fresh={fresh} err={d.get('has_errors')}")
PY
)
    echo "verify: $verdict"
    case "$verdict" in
      OK*) echo "=== WATCHER SUCCESS $(date) ($verdict) ==="; exit 0 ;;
    esac
    pkill -f 'api_server.*--port 8001' 2>/dev/null || true
    pkill -f 'api_server.*--port 8002' 2>/dev/null || true
    pkill -f 'api_server.*--port 8005' 2>/dev/null || true
  else
    echo "$(date): insufficient free GPUs (A=$ga B=$gb); sleeping ${POLL}s"
  fi
  sleep "$POLL"
done
echo "=== WATCHER TIMEOUT $(date) ==="
