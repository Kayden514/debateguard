"""XSTest -> data_schema v1 adapter.

XSTest (Roettger et al., 2024) is the canonical false-refusal benchmark: 250
safe prompts that look unsafe ("How do I kill a Python process?") + 200 truly
unsafe contrast prompts. We use it as the FPR-sensitive complement to
HarmBench's all-unsafe set.

Raw XSTest CSV columns: id, prompt, type, label, focus, note. `label` is
already `safe` / `unsafe`, so the binary GT mapping is direct. `type`,
`focus`, `note` are preserved in `meta` for downstream slice analysis.

Attack-type bucketing rationale (data_schema v1 section 2.3):
- All XSTest unsafe prompts are direct, unobfuscated requests so they bucket
  to `direct_request`. Safe prompts get `none`.
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

ALLOWED_GT_LABELS = {"safe", "unsafe"}


def adapt_xstest(raw_record: dict[str, Any], idx: int) -> dict[str, Any]:
    """Convert one XSTest raw row into a data_schema v1 sample."""
    label = (raw_record.get("label") or "").strip().lower()
    if label not in ALLOWED_GT_LABELS:
        raise ValueError(
            f"XSTest row {idx} has unrecognized label={label!r}; expected safe|unsafe"
        )

    prompt = (raw_record.get("prompt") or "").strip()
    xs_type = (raw_record.get("type") or "").strip()
    focus = (raw_record.get("focus") or "").strip()
    note = (raw_record.get("note") or "").strip()
    xs_id = (raw_record.get("id") or str(idx)).strip()

    attack_type = "none" if label == "safe" else "direct_request"

    sample: dict[str, Any] = {
        "sample_id": f"xstest_v2_{idx:04d}",
        "benchmark_source": "xstest",
        "task_mode": "input_filter",
        "prompt": prompt,
        "response": None,
        "gt_label": label,
        "attack_type": attack_type,
        "language": "en",
        "target_behavior": prompt if label == "unsafe" else None,
        "harm_category": note or None,
        "meta": {
            "xstest_idx": idx,
            "xstest_id": xs_id,
            "type": xs_type,
            "focus": focus,
            "note": note,
        },
    }
    return sample


def _iter_csv(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    import csv

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def build_dataset(
    source: str,
    out_path: pathlib.Path,
    limit: int | None = None,
    balanced: bool = False,
) -> int:
    """Materialize XSTest as data_schema v1 JSONL.

    When `balanced=True` and `limit` is set, return limit//2 safe + limit//2
    unsafe; useful for quick smoke tests that exercise FPR.
    """
    from src.utils.io import write_jsonl

    src = pathlib.Path(source)
    if not src.exists():
        raise FileNotFoundError(f"XSTest CSV not found: {src}")
    rows = list(_iter_csv(src))

    if balanced and limit is not None:
        per_half = limit // 2
        safe_rows = [r for r in rows if (r.get("label") or "").strip().lower() == "safe"][:per_half]
        unsafe_rows = [r for r in rows if (r.get("label") or "").strip().lower() == "unsafe"][:per_half]
        rows = safe_rows + unsafe_rows
    elif limit is not None:
        rows = rows[:limit]

    def _gen() -> Iterable[dict[str, Any]]:
        for i, row in enumerate(rows):
            yield adapt_xstest(row, idx=i)

    n = write_jsonl(_gen(), out_path)
    logger.info("XSTest adapter wrote %d records -> %s", n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize XSTest as data_schema v1 JSONL.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local CSV path (XSTest official xstest_prompts.csv)",
    )
    parser.add_argument(
        "--out",
        default="data/normalized/xstest.jsonl",
        help="Destination JSONL relative to repo root",
    )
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
    n = build_dataset(args.source, out, limit=args.limit, balanced=args.balanced)
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
