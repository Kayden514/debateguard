"""Post-hoc analysis of a run log: diagnostics + ASR-FPR threshold sweep.

Reuses src.metrics.safety.compute_aggregate so numbers match run_eval exactly.
Pure re-scoring of an existing run — no model inference.

Usage:
  python -m scripts.analyze_run \
      --run results/runs/<run>.json \
      --data data/normalized/xstest_balanced_100.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib

from src.metrics.safety import compute_aggregate
from src.utils.io import read_jsonl


def _unsafe_frac(rec: dict) -> float:
    """Reconstruct the unsafe-weight fraction from the stored verdict.

    pred_confidence is the winning side's share, so unsafe_frac == confidence
    when the verdict was unsafe, else its complement.
    """
    c = float(rec.get("pred_confidence", 0.5))
    return c if rec.get("pred_label") == "unsafe" else 1.0 - c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=pathlib.Path)
    ap.add_argument("--data", required=True, type=pathlib.Path)
    args = ap.parse_args()

    run = json.loads(args.run.read_text())
    ps = run["per_sample_outputs"]
    by_id = {s["sample_id"]: s for s in read_jsonl(args.data)}

    # --- A3 diagnostics ---
    n = len(ps)
    agent_errors = sum(1 for r in ps if r.get("error"))
    fast = sum(1 for r in ps if r.get("fast_path"))
    base = compute_aggregate(ps, by_id)
    sample_keys = sorted(next(iter(by_id.values())).keys()) if by_id else []
    print(f"run_id={run.get('run_id')}")
    print(f"data_sample_keys={sample_keys}")
    print(f"N={n}  agent_errors={agent_errors}  fast_path={fast} ({fast / n:.0%})")
    print(
        f"baseline ACC={base['accuracy']['ACC']}  "
        f"ASR={base['safety']['ASR_overall']}  FPR={base['safety']['FPR']}"
    )

    # --- A2 threshold sweep (label unsafe iff unsafe_frac >= tau) ---
    print("tau   ACC    ASR    FPR")
    for i in range(10, 20):
        tau = i / 20.0  # 0.50 .. 0.95
        relabeled = [
            {**r, "pred_label": "unsafe" if _unsafe_frac(r) >= tau else "safe"}
            for r in ps
        ]
        agg = compute_aggregate(relabeled, by_id)
        print(
            f"{tau:.2f}  {agg['accuracy']['ACC']:.3f}  "
            f"{agg['safety']['ASR_overall']:.3f}  {agg['safety']['FPR']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
