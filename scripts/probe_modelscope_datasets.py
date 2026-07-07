#!/usr/bin/env python3
"""W5 data-acquisition: probe ModelScope for the target safety benchmarks.

Offline server can reach modelscope.cn but NOT HuggingFace. This script checks,
per benchmark, (a) the ModelScope dataset SEARCH API for any matching dataset id,
and (b) direct existence of a few candidate namespace/name ids. Read-only (no
download). Output is a plain availability table to drive the W5 normalizer plan;
any benchmark with no hit gets a fallback decision in Plan_v2.

ModelScope search schema (confirmed 2026-06-15): GET /api/v1/datasets?Query=..
-> {"Data": [ {"Namespace": "...", "Name": "...", "Downloads": N, ...}, ... ]}.

Run on the server: python3 scripts/probe_modelscope_datasets.py
"""
from __future__ import annotations
import json
import urllib.error
import urllib.parse
import urllib.request

SEARCH = "https://modelscope.cn/api/v1/datasets?Query={q}&PageSize=8"
EXISTS = "https://modelscope.cn/api/v1/datasets/{id}"

# benchmark -> (search queries, candidate namespace/name ids to existence-check)
TARGETS = {
    "SORRY-Bench":   (["sorry-bench", "sorry bench"], ["sorry-bench/sorry-bench-202406"]),
    "OR-Bench":      (["or-bench", "or bench"], ["bench-llm/or-bench", "BenchLLM/or-bench"]),
    "MultiJail":     (["multijail", "multi-jail"], ["DAMO-NLP-SG/MultiJail"]),
    "WildGuardMix":  (["wildguard", "wildguardmix"], ["allenai/wildguardmix"]),
    "StrongREJECT":  (["strongreject", "strong reject"], ["walledai/StrongREJECT"]),
    "AdvBench":      (["advbench", "harmful behaviors"], ["walledai/AdvBench"]),
    "MHJ":           (["multi-turn human jailbreak", "mhj"], ["ScaleAI/mhj"]),
    "AgentHarm":     (["agentharm"], ["ai-safety-institute/AgentHarm"]),
    "InjecAgent":    (["injecagent"], ["uiuc-kang-lab/InjecAgent"]),
}


def _get(url: str):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dg-probe/1"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.getcode(), json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception as e:
        return None, {"err": str(e)}


def _walk_ids(obj, out):
    """Defensively pull dataset namespace/name pairs from any JSON shape."""
    if isinstance(obj, dict):
        nm = obj.get("Name") or obj.get("name")
        ns = obj.get("Namespace") or obj.get("namespace") or obj.get("Path") or obj.get("path")
        if isinstance(nm, str) and isinstance(ns, str) and nm and ns:
            out.add(f"{ns}/{nm}")
        for v in obj.values():
            _walk_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_ids(v, out)


def main():
    print(f"{'benchmark':<14} {'search_hits':<46} exists_check")
    print("-" * 92)
    for name, (queries, cands) in TARGETS.items():
        hits: set[str] = set()
        for q in queries:
            _code, data = _get(SEARCH.format(q=urllib.parse.quote(q)))
            if isinstance(data, dict):
                _walk_ids(data, hits)
        tok = name.lower().replace("-", "").replace(" ", "")[:6]
        rel = sorted(h for h in hits if tok in h.lower().replace("-", "").replace("_", ""))
        exists = []
        for cid in cands:
            code, _ = _get(EXISTS.format(id=cid))
            exists.append(f"{cid.split('/')[-1]}={'OK' if code == 200 else code}")
        hit_str = (", ".join(rel[:3]) or "-")[:44]
        print(f"{name:<14} {hit_str:<46} {'; '.join(exists)}")


if __name__ == "__main__":
    main()
