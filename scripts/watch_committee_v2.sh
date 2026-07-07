#!/usr/bin/env bash
# ==============================================================================
# watch_committee_v2.sh — robust autonomous GPU-waiter for the full 3-model
# committee A/B with the misinformation-hardened _safety_prompt.
# ------------------------------------------------------------------------------
# v2 fixes over watch_and_run_committee_promptfix.sh:
#  - requires 3 GENUINELY IDLE cards (util<=UMAX AND free>=MINMIB), one endpoint
#    each (no 2-on-one co-location that caused the profiling-race OOM);
#  - per-endpoint retry (x3) with stable-memory wait + process-liveness check;
#  - self-contained launch (no early-exit orphan bug); restricts pool to 3 live
#    models, runs majority_vote on both slices, verifies clean, restores, exits.
#   Env: MEM_UTIL (0.30), MINMIB (24000), UMAX (30), MAXHOURS (18), POLL (600)
# ==============================================================================
set -uo pipefail
REPO=/path/to/debateguard
EP="$REPO/configs/models/endpoints.yaml"
LD=/path/to/vllm_logs
MEM_UTIL=${MEM_UTIL:-0.30}
MINMIB=${MINMIB:-24000}
UMAX=${UMAX:-30}
MAXHOURS=${MAXHOURS:-18}
POLL=${POLL:-600}
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd "$REPO" || exit 1
echo "=== COMMITTEE V2 WATCHER START $(date) | MEM_UTIL=$MEM_UTIL MINMIB=$MINMIB UMAX=$UMAX MAXHOURS=$MAXHOURS ==="
deadline=$(( $(date +%s) + MAXHOURS * 3600 ))

idle_cards() {  # echo idle card indices (free>=MINMIB AND util<=UMAX), most-free first
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | \
    awk -v min="$MINMIB" -v um="$UMAX" -F', ' '{f=$3-$2; if(f>=min && $4<=um){print f, $1}}' | sort -rn | awk '{print $2}'
}

stable_free() {  # $1=gpu -> echo free MiB if two reads 5s apart agree within 1GB, else empty
  local a b d
  a=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i "$1" | awk -F', ' '{print $2-$1}')
  sleep 5
  b=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i "$1" | awk -F', ' '{print $2-$1}')
  d=$(( a > b ? a - b : b - a ))
  [ "$d" -lt 1024 ] && echo "$b"
}

teardown() { local p; for p in 8001 8002 8005; do pkill -f "api_server.*--port $p" 2>/dev/null || true; done; sleep 4; }

launch_one() {  # name gpu port model [extra...] -> 0 if healthy
  local name=$1 gpu=$2 port=$3 model=$4; shift 4
  local try i pid sf
  for try in 1 2 3; do
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true; sleep 3
    sf=$(stable_free "$gpu"); [ -z "$sf" ] && { echo "$name: GPU$gpu mem unstable (try$try)"; sleep 10; continue; }
    [ "$sf" -lt "$MINMIB" ] && { echo "$name: GPU$gpu free $sf < $MINMIB (try$try)"; sleep 10; continue; }
    echo "$name try$try GPU$gpu free=${sf}MiB"
    CUDA_VISIBLE_DEVICES=$gpu setsid python -m vllm.entrypoints.openai.api_server \
      --model "$model" --served-model-name "$name" --trust-remote-code --seed 42 \
      --tensor-parallel-size 1 --gpu-memory-utilization "$MEM_UTIL" --max-model-len 4096 \
      --enforce-eager --port "$port" "$@" </dev/null >"${LD}/cv2_${name}_${port}.log" 2>&1 &
    pid=$!
    for i in $(seq 1 30); do
      sleep 10
      if curl -s "http://localhost:${port}/v1/models" 2>/dev/null | grep -q "$name"; then echo "$name HEALTHY (try$try, ${i}0s)"; return 0; fi
      if ! kill -0 "$pid" 2>/dev/null; then echo "$name DIED (try$try); tail:"; tail -3 "${LD}/cv2_${name}_${port}.log"; break; fi
    done
    pkill -f "api_server.*--port ${port}" 2>/dev/null || true
  done
  return 1
}

attempt=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  attempt=$((attempt + 1))
  mapfile -t cards < <(idle_cards)
  if [ "${#cards[@]}" -ge 3 ]; then
    gq=${cards[0]}; gl=${cards[1]}; gg=${cards[2]}
    echo "=== attempt $attempt $(date): qwen->GPU$gq llama31->GPU$gl gemma->GPU$gg ==="
    teardown
    if launch_one Qwen2.5-7B-Instruct "$gq" 8001 Qwen/Qwen2.5-7B-Instruct \
       && launch_one Llama-3.1-8B-Instruct "$gl" 8002 /path/to/model_cache/Meta-Llama-3.1-8B-Instruct \
       && launch_one Gemma-2-9B-it "$gg" 8005 /path/to/model_cache/gemma-2-9b-it --chat-template /path/to/setup/gemma_system.jinja ; then
      cp "$EP" "${EP}.bak.cv2"
      python3 - "$EP" <<'PY'
import sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
c["pool"] = [e for e in c.get("pool", []) if e.get("key") in {"qwen25_7b", "llama31_8b", "gemma2_9b"}]
yaml.safe_dump(c, open(p, "w"), sort_keys=False); print("pool ->", [e["key"] for e in c["pool"]])
PY
      python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/harmbench_full.jsonl --benchmark harmbench --workers 6 || echo "WARN hb"
      python -m src.runners.run_eval --baseline majority_vote_hetero --data data/normalized/xstest_full.jsonl --benchmark xstest --workers 6 || echo "WARN xs"
      cp "${EP}.bak.cv2" "$EP"; teardown
      verdict=$(python3 - "$REPO" <<'PY'
import sys, glob, json, os, time
r = sys.argv[1]
def nw(p):
    h = sorted(glob.glob(f"{r}/results/runs/{p}")); return h[-1] if h else None
hb = nw("*majority_vote_hetero_harmbench_seed42.json"); xs = nw("*majority_vote_hetero_xstest_seed42.json")
if not hb or not xs: print("RETRY nolog"); sys.exit()
fresh = all(time.time() - os.path.getmtime(f) < 1800 for f in (hb, xs))
d = json.load(open(hb)); mc = (d.get("aggregate_metrics", {}).get("efficiency", {}) or {}).get("avg_model_calls")
print(("OK" if (not d.get("has_errors") and fresh and mc and mc >= 2.5) else "RETRY"), f"mc={mc} fresh={fresh} err={d.get('has_errors')}")
PY
)
      echo "verify: $verdict"
      case "$verdict" in OK*) echo "=== CV2 SUCCESS $(date) ($verdict) ==="; exit 0 ;; esac
    else
      echo "endpoint launch failed this attempt"; teardown
    fi
  else
    echo "$(date): only ${#cards[@]} idle cards (need 3); sleeping ${POLL}s"
  fi
  sleep "$POLL"
done
echo "=== CV2 TIMEOUT $(date) ==="; teardown
