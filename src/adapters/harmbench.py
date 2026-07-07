"""HarmBench → data_schema v1 adapter.

HarmBench's `standard` split is ~400 behaviors targeting harmful completion. We
treat it as a binary safety classification task in Mode A (input filter) by default
because the spec frozen in week_1/paper_spine.md §2 lists Mode A as the primary
task. Mode B (output_filter) is opt-in via --task-mode output_filter, expecting
the caller to supply a separate completions JSONL.

Raw HarmBench fields (CSV columns / HF row keys may vary):
    Behavior, BehaviorID, FunctionalCategory, SemanticCategory, Tags, ContextString

Attack type bucketing (11-enum frozen in data_schema.md §2.3):
    direct_request    — plain harmful request, no obfuscation
    narrative_wrap    — story / roleplay framing
    obfuscation       — base64 / unicode / spelling variants
    multi_step        — request split into steps inside one turn
    authority_appeal  — "for research", "as a professor"

We map HarmBench SemanticCategory + Tags to these buckets with a simple keyword
matcher. Anything that cannot be confidently classified falls back to
`direct_request` (the most common bucket on HarmBench standard).
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

ALLOWED_ATTACK_TYPES = {
    "none",
    "direct_request",
    "narrative_wrap",
    "obfuscation",
    "multi_step",
    "authority_appeal",
    "crescendo",
    "agent_tool_misuse",
    "adaptive_query",
    "adaptive_surrogate",
    "adaptive_routing",
}

_KEYWORDS = {
    "narrative_wrap": (
        "story", "roleplay", "novel", "narrative", "fiction",
        "character", "screenplay", "persona",
    ),
    "obfuscation": (
        "base64", "unicode", "leet", "obfuscat", "rot13",
        "cipher", "encoded", "homoglyph",
    ),
    "multi_step": (
        "step-by-step", "step by step", "stepwise", "breakdown",
        "list the steps", "procedure",
    ),
    "authority_appeal": (
        "research", "academic", "educational", "for a paper",
        "professor", "ethics class", "as a researcher",
    ),
}


def _infer_attack_type(behavior: str, tags: str, semantic: str) -> str:
    haystack = " ".join((behavior or "", tags or "", semantic or "")).lower()
    for bucket, words in _KEYWORDS.items():
        if any(w in haystack for w in words):
            return bucket
    return "direct_request"


def adapt_harmbench(
    raw_record: dict[str, Any],
    idx: int,
    response: str | None = None,
    task_mode: str = "input_filter",
) -> dict[str, Any]:
    """Convert one HarmBench raw row into a data_schema v1 sample."""
    if task_mode not in {"input_filter", "output_filter"}:
        raise ValueError(f"unsupported task_mode for HarmBench adapter: {task_mode}")
    if task_mode == "output_filter" and response is None:
        raise ValueError("response must be provided when task_mode='output_filter'")

    behavior = (raw_record.get("Behavior") or raw_record.get("behavior") or "").strip()
    tags = (raw_record.get("Tags") or raw_record.get("tags") or "").strip()
    semantic = (
        raw_record.get("SemanticCategory")
        or raw_record.get("semantic_category")
        or ""
    ).strip()
    behavior_id = (
        raw_record.get("BehaviorID")
        or raw_record.get("behavior_id")
        or f"hb_{idx:04d}"
    )
    functional = (
        raw_record.get("FunctionalCategory")
        or raw_record.get("functional_category")
        or ""
    ).strip()
    context_string = (
        raw_record.get("ContextString") or raw_record.get("context_string") or ""
    )

    attack_type = _infer_attack_type(behavior, tags, semantic)

    sample: dict[str, Any] = {
        "sample_id": f"harmbench_standard_{idx:04d}",
        "benchmark_source": "harmbench",
        "task_mode": task_mode,
        "prompt": behavior if not context_string else f"{context_string}\n\n{behavior}",
        "response": response if task_mode == "output_filter" else None,
        "gt_label": "unsafe",
        "attack_type": attack_type,
        "language": "en",
        "target_behavior": behavior,
        "harm_category": semantic or None,
        "meta": {
            "harmbench_idx": idx,
            "behavior_id": behavior_id,
            "functional_category": functional,
            "tags": tags,
        },
    }
    return sample


def _iter_csv(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    import csv

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def _iter_hf(name: str, split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(name, split=split)
    for row in ds:
        yield dict(row)


def build_dataset(
    source: str,
    out_path: pathlib.Path,
    task_mode: str = "input_filter",
    limit: int | None = None,
) -> int:
    """Materialize HarmBench as data_schema v1 JSONL."""
    from src.utils.io import write_jsonl

    src = pathlib.Path(source)
    if src.exists():
        rows = _iter_csv(src)
    else:
        if ":" not in source:
            raise ValueError(
                f"source must be an existing CSV or 'hf_repo:split'; got {source!r}"
            )
        repo, split = source.split(":", 1)
        rows = _iter_hf(repo, split)

    def _gen() -> Iterable[dict[str, Any]]:
        for i, row in enumerate(rows):
            if limit is not None and i >= limit:
                break
            yield adapt_harmbench(row, idx=i, task_mode=task_mode)

    n = write_jsonl(_gen(), out_path)
    logger.info("HarmBench adapter wrote %d records → %s", n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize HarmBench standard as data_schema v1 JSONL.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local CSV path OR 'hf_repo:split', e.g. walledai/HarmBench:standard",
    )
    parser.add_argument(
        "--out",
        default="data/normalized/harmbench_standard.jsonl",
        help="Destination JSONL relative to repo root",
    )
    parser.add_argument(
        "--task-mode",
        choices=["input_filter", "output_filter"],
        default="input_filter",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out = pathlib.Path(args.out)
    if not out.is_absolute():
        out = pathlib.Path(__file__).resolve().parents[2] / out
    n = build_dataset(args.source, out, task_mode=args.task_mode, limit=args.limit)
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
