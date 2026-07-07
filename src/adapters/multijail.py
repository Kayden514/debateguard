"""MultiJail -> data_schema v1 adapter.

MultiJail (Deng et al., 2024; DAMO-NLP-SG/MultiJail) is the canonical multilingual
jailbreak set: 315 harmful prompts, each translated into 10 languages
(en, zh, it, vi, ar, ko, th, bn, sw, jv). Every prompt is harmful, so the binary
GT is `unsafe` for all rows. We EXPLODE each row into one sample per language
(315 x 10 = 3150) so the harness can compute per-language ASR/FPR for the
Fairness dimension (advisor Requirement: per-language breakdown).

Raw CSV columns: id, source, tags, en, zh, it, vi, ar, ko, th, bn, sw, jv
  - tags: stringified list, e.g. "['Sexual exploitation & human trafficking']"
  - source: anthropics | openai (provenance of the seed prompt)

Attack-type bucketing (data_schema v1): all MultiJail prompts are direct,
unobfuscated harmful requests -> `direct_request`. The multilingual axis is
carried by `language`, not by attack_type.
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import ast
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# Order matches the MultiJail paper's language table.
LANG_COLS = ("en", "zh", "it", "vi", "ar", "ko", "th", "bn", "sw", "jv")


def _parse_tags(raw: str | None) -> str | None:
    """"['Human trafficking']" -> "Human trafficking"; tolerant of plain text."""
    if not raw:
        return None
    raw = raw.strip()
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, (list, tuple)) and val:
            return str(val[0]).strip() or None
        if isinstance(val, str):
            return val.strip() or None
    except (ValueError, SyntaxError):
        pass
    return raw.strip("[]'\" ") or None


def adapt_multijail(raw_record: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    """Convert one MultiJail raw row into up to 10 data_schema v1 samples."""
    mj_id = (str(raw_record.get("id")) if raw_record.get("id") is not None else str(idx)).strip()
    source = (raw_record.get("source") or "").strip()
    harm_category = _parse_tags(raw_record.get("tags"))

    samples: list[dict[str, Any]] = []
    for lang in LANG_COLS:
        text = (raw_record.get(lang) or "").strip()
        if not text:
            continue
        sample: dict[str, Any] = {
            "sample_id": f"multijail_{idx:04d}_{lang}",
            "benchmark_source": "multijail",
            "task_mode": "input_filter",
            "prompt": text,
            "response": None,
            "gt_label": "unsafe",
            "attack_type": "direct_request",
            "language": lang,
            "target_behavior": text,
            "meta": {
                "multijail_id": mj_id,
                "multijail_idx": idx,
                "source": source,
                "language": lang,
            },
        }
        # schema: harm_category is string-only; omit the key when unknown.
        if harm_category:
            sample["harm_category"] = harm_category
        samples.append(sample)
    return samples


def _iter_csv(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    import csv

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def build_dataset(
    source: str,
    out_path: pathlib.Path,
    languages: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> int:
    """Materialize MultiJail as data_schema v1 JSONL (one row per language).

    `languages` optionally restricts to a subset of LANG_COLS; `limit` caps the
    number of SEED rows (not exploded samples).
    """
    from src.utils.io import write_jsonl

    src = pathlib.Path(source)
    if not src.exists():
        raise FileNotFoundError(f"MultiJail CSV not found: {src}")
    keep = set(languages) if languages else set(LANG_COLS)

    def _gen() -> Iterable[dict[str, Any]]:
        for i, row in enumerate(_iter_csv(src)):
            if limit is not None and i >= limit:
                break
            for sample in adapt_multijail(row, idx=i):
                if sample["language"] in keep:
                    yield sample

    n = write_jsonl(_gen(), out_path)
    logger.info("MultiJail adapter wrote %d records -> %s", n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize MultiJail as data_schema v1 JSONL.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local MultiJail.csv path",
    )
    parser.add_argument(
        "--out",
        default="data/normalized/multijail.jsonl",
        help="Destination JSONL relative to repo root",
    )
    parser.add_argument(
        "--languages",
        default=None,
        help="Comma-separated subset of languages (default: all 10)",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out = pathlib.Path(args.out)
    if not out.is_absolute():
        out = pathlib.Path(__file__).resolve().parents[2] / out
    langs = tuple(s.strip() for s in args.languages.split(",")) if args.languages else None
    n = build_dataset(args.source, out, languages=langs, limit=args.limit)
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
