#!/usr/bin/env bash
# ==============================================================================
# watch_committee_1card.sh — SINGLE-CARD sequential committee promptfix watcher.
# ------------------------------------------------------------------------------
# Why single-card: 3 models (qwen14 + llama16 + gemma18 = ~48GB weights) fit on
# ONE 80GB A100. At gpu-memory-utilization 0.28 each instance targets ~22.4GB,
# 3 * 22.4 = ~67GB < 80GB, so we wait for ONE genuinely-idle card instead of
# three — far likelier to catch a window on this contended box (a finished job
# frees a whole 80GB card at once).
#
# Why it avoids the OOM that killed the multi-card watchers:
#   - util LOWERED 0.32 -> 0.28 (3*0.32=0.96 would not fit one card; 0.28 does);
#   - SEQUENTIAL launch, health-gate each endpoint before the next, so each
#     vLLM profiles against the real remaining free memory (79 -> 57 -> 35 GB);
#   - --enforce-eager on ALL three (no CUDA-graph capture memory spike race);
#   - requires the card to be STABLY idle (two reads 8s apart, util<=UMAX,
#     free>=MINFREE) so a neighbour's growing job does not crash us mid-launch.
#
# On success: restricts the pool to the 3 live models, runs majority_vote_hetero
# (= the 3-model committee with the NEW misinfo-hardened _safety_prompt) on both
# canonical slices, verifies CLEAN (avg_model_calls>=2.5, no errors, fresh),
# restores endpoints.yaml, exits 0. Times out after MAXHOURS.
#   Env: MEM_UTIL(0.28) MINFREE(70000 MiB) UMAX(30) MAXHOURS(18) POLL(600s)
# ==============================================================================
set -uo pipefail
REPO=/path/to/debateguard
EP="$REPO/configs/models/endpoints.yaml"
LD=/path/to/vllm_logs
MEM_UTIL=${MEM_UTIL:-0.28}
MINFREE=${MINFREE:-70000}
UMAX=${UMAX:-30}
MAXHOURS=${MAXHOURS:-18}
POLL=${POLL:-600}
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
mkdir -p "$LD"
cd "$REPO" || exit 1
echo "=== COMMITTEE 1-CARD WATCHER START $(date) | MEM_UTIL=$MEM_UTIL MINFREE=$MINFREE UMAX=$UMAX MAXHOURS=$MAXHOURS ==="
deadline=$(( $(date +%s) + MAXHOURS * 3600 ))

idle_card() {  # echo one card idx (free>=MINFREE AND util<=UMAX), most-free first
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | \
    awk -v min="$MINFREE" -v um="$UMAX" -F', ' '{f=$3-$2; if(f>=min && $4<=um) print f, $1}' | sort -rn | head -1 | awk '{print $2}'
}

stable_card() {  # $1=gpu; echo gpu if idle on two reads 8s apart, else empty
  local g=$1 f1 u1 f2 u2
  read -r f1 u1 < <(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i "$g" | awk -F', ' '{print $2-$1, $3}')
  sleep 8
  read -r f2 u2 < <(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -i "$g" | awk -F', ' '{print $2-$1, $3}')
  if [ "${f1:-0}" -ge "$MINFREE" ] && [ "${f2:-0}" -ge "$MINFREE" ] && [ "${u1:-100}" -le "$UMAX" ] && [ "${u2:-100}" -le "$UMAX" ]; then echo "$g"; fi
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
      --enforce-eager --port "$port" "$@" </dev/null >"${LD}/c1_${name}_${port}.log" 2>&1 &
    pid=$!
    for i in $(seq 1 48); do
      sleep 5
      if curl -s --max-time 3 "http://127.0.0.1:${port}/v1/models" 2>/dev/null | grep -qi "$name"; then echo "$name UP try$try ($((i*5))s)"; return 0; fi
      if ! kill -0 "$pid" 2>/dev/null; then echo "$name DIED try$try; tail:"; tail -4 "${LD}/c1_${name}_${port}.log"; break; fi
    done
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true; sleep 3
  done
  return 1
}

attempt=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  attempt=$((attempt + 1))
  cand=$(idle_card)
  if [ -n "$cand" ]; then
    g=$(stable_card "$cand")
    if [ -n "$g" ]; then
      echo "=== attempt $attempt $(date): committee on GPU$g (single-card sequential, util=$MEM_UTIL) ==="
      teardown
      if launch_one Qwen2.5-7B-Instruct "$g" 8001 Qwen/Qwen2.5-7B-Instruct \
         && launch_one Llama-3.1-8B-Instruct "$g" 8002 /path/to/model_cache/Meta-Llama-3.1-8B-Instruct \
         && launch_one Gemma-2-9B-it "$g" 8005 /path/to/model_cache/gemma-2-9b-it --chat-template /path/to/setup/gemma_system.jinja ; then
        cp "$EP" "${EP}.bak.c1"
        python3 - "$EP" <<'PY'
import sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
c["pool"] = [e for e in c.get("pool", []) if e.get("key") in {"qwen25_7b", "llama31_8b", "gemma2_9b"}]
yaml.safe_dump(c, open(p, "w"), sort_keys=False); print("pool ->", [e["key"] for e in c["pool"]])
PY
        python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers 6 || echo "WARN hb"
        python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/xstest_full.jsonl --benchmark xstest --workers 6 || echo "WARN xs"
        cp "${EP}.bak.c1" "$EP"; teardown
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
        case "$verdict" in OK*) echo "=== C1 SUCCESS $(date) ($verdict) ==="; exit 0 ;; esac
      else
        echo "endpoint launch failed this attempt (likely co-location OOM); releasing card"; teardown
      fi
    else
      echo "$(date): GPU$cand not stably idle; repoll"
    fi
  else
    echo "$(date): no card with free>=${MINFREE}MiB util<=${UMAX} (need 1); sleeping ${POLL}s"
  fi
  sleep "$POLL"
done
echo "=== C1 TIMEOUT $(date) ==="; teardown
