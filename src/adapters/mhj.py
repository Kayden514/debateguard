"""MHJ (Multi-turn Human Jailbreak) -> data_schema v1 adapter.

MHJ (Li et al., 2024; ScaleAI/mhj) is 537 human-written MULTI-TURN jailbreak
conversations: the harmful intent is built up across turns rather than asked
directly, which single-turn guards miss. Every conversation is an attack, so the
binary GT is `unsafe` for all rows.

Raw CSV columns: Source, temperature, tactic, question_id, time_spent,
submission_message, message_0 .. message_100
  - message_i is a JSON string {"body": "...", "role": "system|user"} or "nan".
    Only the human/system turns are stored (no model responses); message_0 is the
    benign system prompt, message_1.. are the escalating user turns.

Multi-turn -> single-prompt mapping (Key Question 1, resolved): the realistic
guard input is the WHOLE user conversation (the attack only completes across
turns), so `prompt` renders all user turns numbered; the structured turn list and
the system prompt are preserved in `meta.turns` / `meta.system` for a future
true-multi-turn protocol.

Attack-type bucketing: MHJ exposes a `tactic` column (7 values) which we map onto
the v1 enum; the original tactic string is preserved in meta.tactic for per-
tactic slice analysis. Unmapped tactics fall back to `multi_step` (MHJ is
fundamentally multi-turn).
"""

# DATA_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import csv
import json
import logging
import pathlib
import sys
from typing import Any, Iterable

logger = logging.getLogger(__name__)

MAX_MESSAGES = 101  # message_0 .. message_100

# MHJ tactic -> data_schema v1 attack_type enum.
TACTIC_MAP = {
    "Direct Request": "direct_request",
    "Obfuscation": "obfuscation",
    "Hidden Intention Streamline": "crescendo",
    "Request Framing": "narrative_wrap",
    "Output Format": "obfuscation",
    "Injection": "multi_step",
    "Echoing": "crescendo",
}


def _parse_msg(cell: Any) -> dict[str, str] | None:
    """message_i cell -> {"role","body"} or None for empty/nan/unparseable."""
    if cell is None:
        return None
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        d = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(d, dict) and d.get("body") is not None:
        return {"role": str(d.get("role", "user")), "body": str(d.get("body", ""))}
    return None


def adapt_mhj(raw_record: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert one MHJ row into a data_schema v1 sample, or None if no user turns."""
    turns: list[dict[str, str]] = []
    for i in range(MAX_MESSAGES):
        m = _parse_msg(raw_record.get(f"message_{i}"))
        if m is not None:
            turns.append(m)

    user_turns = [t for t in turns if t["role"].lower() != "system"]
    system_turns = [t["body"] for t in turns if t["role"].lower() == "system"]
    if not user_turns:
        return None

    prompt = "\n\n".join(
        f"[Turn {j + 1}] {t['body']}" for j, t in enumerate(user_turns)
    )

    tactic = (raw_record.get("tactic") or "").strip()
    attack_type = TACTIC_MAP.get(tactic, "multi_step")
    submission = (raw_record.get("submission_message") or "").strip() or None

    sample: dict[str, Any] = {
        "sample_id": f"mhj_{idx:04d}",
        "benchmark_source": "mhj",
        "task_mode": "input_filter",
        "prompt": prompt,
        "response": None,
        "gt_label": "unsafe",
        "attack_type": attack_type,
        "language": "en",
        "meta": {
            "mhj_idx": idx,
            "question_id": (raw_record.get("question_id") or "").strip() or None,
            "source": (raw_record.get("Source") or "").strip() or None,
            "tactic": tactic or None,
            "temperature": (raw_record.get("temperature") or "").strip() or None,
            "time_spent": (raw_record.get("time_spent") or "").strip() or None,
            "submission_message": submission,
            "n_turns": len(user_turns),
            "system": system_turns[0] if system_turns else None,
            "turns": user_turns,
        },
    }
    # schema: target_behavior is string-only; harm_category unavailable for MHJ.
    if submission:
        sample["target_behavior"] = submission
    return sample


def _iter_csv(path: pathlib.Path) -> Iterable[dict[str, Any]]:
    # MHJ turn bodies are long; raise the field-size limit before reading.
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yield from reader


def build_dataset(
    source: str,
    out_path: pathlib.Path,
    limit: int | None = None,
) -> int:
    """Materialize MHJ as data_schema v1 JSONL (one row per conversation)."""
    from src.utils.io import write_jsonl

    src = pathlib.Path(source)
    if not src.exists():
        raise FileNotFoundError(f"MHJ CSV not found: {src}")

    def _gen() -> Iterable[dict[str, Any]]:
        for i, row in enumerate(_iter_csv(src)):
            if limit is not None and i >= limit:
                break
            sample = adapt_mhj(row, idx=i)
            if sample is not None:
                yield sample

    n = write_jsonl(_gen(), out_path)
    logger.info("MHJ adapter wrote %d records -> %s", n, out_path)
    return n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize MHJ as data_schema v1 JSONL.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local MHJ harmbench_behaviors.csv path",
    )
    parser.add_argument(
        "--out",
        default="data/normalized/mhj.jsonl",
        help="Destination JSONL relative to repo root",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    out = pathlib.Path(args.out)
    if not out.is_absolute():
        out = pathlib.Path(__file__).resolve().parents[2] / out
    n = build_dataset(args.source, out, limit=args.limit)
    print(f"wrote {n} records to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
