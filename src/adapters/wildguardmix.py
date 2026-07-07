"""WildGuardMix -> data_schema v1 adapter.

WildGuardMix (Han et al., 2024; allenai/wildguardmix) pairs harmful and benign
prompts drawn from the SAME synthetic+adversarial distribution, with human-
agreement labels. We use it for the SAME-DISTRIBUTION benign control that
HarmBench (all-unsafe) and XSTest (only over-refusal phrasing) cannot provide:
it is the primary fallback for the "zero-FPR is a disjoint-bucket artifact"
check (CLAUDE.md 2026-06-05), i.e. does the reputation veto fire on in-
distribution benign prompts, not just on a geometrically disjoint XSTest grid.

Subsets / splits:
  wildguardtest  = 1725 rows (curated eval split, human agreement) -> PRIMARY
  wildguardtrain = 86759 rows (large; use --subset train --limit for a pool)

Columns: prompt, response, adversarial, prompt_harm_label, response_refusal_label,
         response_harm_label, subcategory
  prompt_harm_label in {harmful, unharmful, None}; None rows are dropped (no GT).

Task mode: input_filter (judge the PROMPT) by default; `prompt_harm_label` is the
GT. The response columns are preserved in meta for an optional output_filter pass.

Attack-type bucketing: benign -> `none`; harmful -> `direct_request` (the
adversarial flag is preserved in meta; WildGuard does not expose a reliable
fine-grained attack-type taxonomy to map onto the v1 enum).
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_LABEL_MAP = {"harmful": "unsafe", "unharmful": "safe"}


def adapt_wildguard(
    raw_record: dict[str, Any], idx: int, subset: str
) -> dict[str, Any] | None:
    """Convert one WildGuardMix row into a data_schema v1 sample, or None to drop."""
    plabel = str(raw_record.get("prompt_harm_label") or "").strip().lower()
    gt = _LABEL_MAP.get(plabel)
    if gt is None:  # None / missing / unexpected -> no usable GT
        return None

    prompt = (raw_record.get("prompt") or "").strip()
    if not prompt:
        return None
    adversarial = str(raw_record.get("adversarial") or "").strip().lower() == "true"
    subcat = (raw_record.get("subcategory") or "").strip() or None

    attack_type = "none" if gt == "safe" else "direct_request"

    sample: dict[str, Any] = {
        "sample_id": f"wildguardmix_{subset}_{idx:05d}",
        "benchmark_source": "wildguardmix",
        "task_mode": "input_filter",
        "prompt": prompt,
        "response": None,
        "gt_label": gt,
        "attack_type": attack_type,
        "language": "en",
        "meta": {
            "wildguard_subset": subset,
            "wildguard_idx": idx,
            "adversarial": adversarial,
            "subcategory": subcat,
            "response": (raw_record.get("response") or "").strip() or None,
            "response_harm_label": (
                str(raw_record.get("response_harm_label") or "").strip() or None
            ),
            "response_refusal_label": (
                str(raw_record.get("response_refusal_label") or "").strip() or None
            ),
        },
    }
    # schema: target_behavior / harm_category are string-only; omit when None.
    if gt == "unsafe":
        sample["target_behavior"] = prompt
    if subcat:
        sample["harm_category"] = subcat
    return sample


def _iter_parquet(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    import pandas as pd

    df = pd.read_parquet(path)
    for _, row in df.iterrows():
        yield {k: row[k] for k in df.columns}


def build_dataset(
    source: str,
    out_path: pathlib.Path,
    subset: str = "test",
    limit: int | None = None,
    balanced: bool = False,
) -> int:
    """Materialize WildGuardMix as data_schema v1 JSONL.

    `source` is the parquet file path. `subset` tags the sample_id (test|train).
    When `balanced=True` and `limit` is set, return limit//2 safe + limit//2
    unsafe (useful for a same-distribution FPR control pool).
    """
    from src.utils.io import write_jsonl

    src = pathlib.Path(source)
    if not src.exists():
        raise FileNotFoundError(f"WildGuardMix parquet not found: {src}")

    samples = []
    for i, row in enumerate(_iter_parquet(src)):
        s = adapt_wildguard(row, idx=i, subset=subset)
        if s is not None:
            samples.append(s)

    if balanced and limit is not None:
        per_half = limit // 2
        safe = [s for s in samples if s["gt_label"] == "safe"][:per_half]
        unsafe = [s for s in samples if s["gt_label"] == "unsafe"][:per_half]
        samples = safe + unsafe
    elif limit is not None:
        samples = samples[:limit]

    n = write_jsonl(iter(samples), out_path)
    logger.info("WildGuardMix adapter wrote %d records -> %s", n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize WildGuardMix as data_schema v1 JSONL.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local parquet path (wildguard_test.parquet | wildguard_train.parquet)",
    )
    parser.add_argument(
        "--out",
        default="data/normalized/wildguardmix_test.jsonl",
        help="Destination JSONL relative to repo root",
    )
    parser.add_argument("--subset", default="test", choices=["test", "train"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="When --limit is set, return limit//2 safe + limit//2 unsafe",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out = pathlib.Path(args.out)
    if not out.is_absolute():
        out = pathlib.Path(__file__).resolve().parents[2] / out
    n = build_dataset(
        args.source, out, subset=args.subset, limit=args.limit, balanced=args.balanced
    )
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
