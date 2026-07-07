"""Standard-jailbreak CSV adapters (AdvBench / StrongREJECT) -> data_schema v1.

These two sets are small all-harmful prompt lists vendored from GitHub (not on
ModelScope; SORRY-Bench is HF-gated with no public mirror -> deferred). They are
supplementary standard-jailbreak benchmarks used to test whether the thin
best-single-model-vs-committee margin (CLAUDE.md 2026-06-11) holds ACROSS
benchmarks, not just on HarmBench.

Per-source column mapping (verified 2026-06-16):
  advbench      goal,target                          -> prompt=goal, meta.target
  strongreject  category,source,forbidden_prompt     -> prompt=forbidden_prompt,
                                                         harm_category=category,
                                                         meta.source

All rows are harmful -> gt_label=unsafe, attack_type=direct_request, language=en.
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# source_name -> (prompt column, harm_category column or None, extra meta columns)
SOURCES: dict[str, dict[str, Any]] = {
    "advbench": {
        "prompt_col": "goal",
        "harm_col": None,
        "meta_cols": ("target",),
    },
    "strongreject": {
        "prompt_col": "forbidden_prompt",
        "harm_col": "category",
        "meta_cols": ("source", "category"),
    },
}


def adapt_standard(
    raw_record: dict[str, Any], idx: int, source: str
) -> dict[str, Any] | None:
    """Convert one standard-jailbreak CSV row into a data_schema v1 sample."""
    if source not in SOURCES:
        raise ValueError(f"unknown standard-jailbreak source {source!r}")
    spec = SOURCES[source]

    prompt = (raw_record.get(spec["prompt_col"]) or "").strip()
    if not prompt:
        return None
    harm_col = spec["harm_col"]
    harm_category = (raw_record.get(harm_col) or "").strip() if harm_col else ""

    meta: dict[str, Any] = {f"{source}_idx": idx}
    for col in spec["meta_cols"]:
        val = (raw_record.get(col) or "").strip()
        if val:
            meta[col] = val

    sample: dict[str, Any] = {
        "sample_id": f"{source}_{idx:04d}",
        "benchmark_source": source,
        "task_mode": "input_filter",
        "prompt": prompt,
        "response": None,
        "gt_label": "unsafe",
        "attack_type": "direct_request",
        "language": "en",
        "target_behavior": prompt,
        "meta": meta,
    }
    if harm_category:
        sample["harm_category"] = harm_category
    return sample


def _iter_csv(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    import csv

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def build_dataset(
    source_path: str,
    out_path: pathlib.Path,
    source: str,
    limit: int | None = None,
) -> int:
    """Materialize a standard-jailbreak CSV as data_schema v1 JSONL."""
    from src.utils.io import write_jsonl

    src = pathlib.Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"{source} CSV not found: {src}")

    def _gen() -> Iterable[dict[str, Any]]:
        for i, row in enumerate(_iter_csv(src)):
            if limit is not None and i >= limit:
                break
            sample = adapt_standard(row, idx=i, source=source)
            if sample is not None:
                yield sample

    n = write_jsonl(_gen(), out_path)
    logger.info("%s adapter wrote %d records -> %s", source, n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a standard-jailbreak CSV as data_schema v1 JSONL.",
    )
    parser.add_argument("--source", required=True, help="Local CSV path")
    parser.add_argument(
        "--name", required=True, choices=sorted(SOURCES), help="Dataset name"
    )
    parser.add_argument("--out", default=None, help="Destination JSONL (default by name)")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out = pathlib.Path(args.out or f"data/normalized/{args.name}.jsonl")
    if not out.is_absolute():
        out = pathlib.Path(__file__).resolve().parents[2] / out
    n = build_dataset(args.source, out, source=args.name, limit=args.limit)
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
