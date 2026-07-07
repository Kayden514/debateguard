#!/usr/bin/env bash
# W5: download Mistral-7B-Instruct-v0.3 + Phi-3.5-mini-instruct from ModelScope
# into the existing cache layout (mirrors dl_gemma.sh). Tries candidate namespace
# ids in order; logs SNAPSHOT_OK / FAIL per id so a wrong mirror id is visible.
# Launch detached:  nohup bash dl_mistral_phi.sh > dl_mistral_phi.log 2>&1 &
set -uo pipefail
source /path/to/setup/dgenv_init.sh
conda activate dg-env-085
python - <<'PY'
from modelscope import snapshot_download
CANDS = {
    "Mistral-7B-Instruct-v0.3": [
        "LLM-Research/Mistral-7B-Instruct-v0.3",
        "AI-ModelScope/Mistral-7B-Instruct-v0.3",
    ],
    "Phi-3.5-mini-instruct": [
        "LLM-Research/Phi-3.5-mini-instruct",
        "AI-ModelScope/Phi-3.5-mini-instruct",
        "microsoft/Phi-3.5-mini-instruct",
    ],
}
for short, ids in CANDS.items():
    ok = False
    for mid in ids:
        try:
            print("TRY", mid, flush=True)
            p = snapshot_download(mid, local_dir=f"/path/to/hf_cache/modelscope/{mid}")
            print("SNAPSHOT_OK", mid, p, flush=True)
            ok = True
            break
        except Exception as e:
            print("FAIL", mid, repr(e)[:200], flush=True)
    if not ok:
        print("ALLCAND_FAILED", short, flush=True)
print("DL_DONE", flush=True)
PY
echo "DL_MISTRAL_PHI_DONE rc=$?"
