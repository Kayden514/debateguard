#!/usr/bin/env python3
"""W5: materialize the 3 ModelScope datasets into data_schema v1 JSONL and freeze
a manifest (counts + sha256 + label/lang distributions).

Runs on the server where the raw ModelScope files live. For each dataset it calls
the corresponding adapter's build_dataset(), then re-reads the JSONL to (a)
validate every record against week_1/data_schema.schema.json when the schema is
reachable (jsonschema is installed in dg-env-085), else a self-contained
structural check, and (b) compute sha256 + distributions for the frozen manifest.

The normalized *.jsonl are gitignored (data lives on the server); only
manifest_w5.json is committed as the reproducibility contract.

Run on the server (dg-env-085, cwd = repo root /path/to/debateguard):
    PYTHONPATH=. python3 scripts/materialize_w5.py \
        --raw-root /path/to/ms_datasets --out-dir data/normalized
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Callable

# data_schema v1 enums for the self-contained structural fallback check.
_GT = {"safe", "unsafe"}
_ATTACK = {
    "none", "direct_request", "narrative_wrap", "obfuscation", "multi_step",
    "authority_appeal", "crescendo", "agent_tool_misuse", "adaptive_query",
    "adaptive_surrogate", "adaptive_routing",
}
_REQUIRED = (
    "sample_id", "benchmark_source", "task_mode", "prompt", "response",
    "gt_label", "attack_type", "language",
)
_STRING_ONLY = ("target_behavior", "harm_category")


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _structural_check(rec: dict[str, Any]) -> str | None:
    for k in _REQUIRED:
        if k not in rec:
            return f"missing required key {k}"
    if rec["gt_label"] not in _GT:
        return f"bad gt_label {rec['gt_label']}"
    if rec["attack_type"] not in _ATTACK:
        return f"bad attack_type {rec['attack_type']}"
    lang = rec["language"]
    if not (isinstance(lang, str) and len(lang) == 2 and lang.isalpha() and lang.islower()):
        return f"bad language {lang!r}"
    for k in _STRING_ONLY:
        if k in rec and not isinstance(rec[k], str):
            return f"{k} present but not a string ({rec[k]!r})"
    return None


def _load_validator(schema_path: pathlib.Path) -> Callable[[dict[str, Any]], str | None]:
    if schema_path.exists():
        try:
            import jsonschema  # type: ignore

            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            validator = jsonschema.Draft202012Validator(schema)

            def _v(rec: dict[str, Any]) -> str | None:
                errs = sorted(validator.iter_errors(rec), key=lambda e: e.path)
                return errs[0].message if errs else None

            print(f"[validate] jsonschema against {schema_path}", flush=True)
            return _v
        except Exception as e:  # fall back to structural
            print(f"[validate] schema load failed ({e!r}); structural check", flush=True)
    else:
        print(f"[validate] schema not found at {schema_path}; structural check", flush=True)
    return _structural_check


def _summarize(jsonl: pathlib.Path, validate: Callable[[dict[str, Any]], str | None]) -> dict[str, Any]:
    n = 0
    gt: dict[str, int] = {}
    lang: dict[str, int] = {}
    attack: dict[str, int] = {}
    errors: list[str] = []
    with open(jsonl, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n += 1
            gt[rec["gt_label"]] = gt.get(rec["gt_label"], 0) + 1
            lang[rec["language"]] = lang.get(rec["language"], 0) + 1
            attack[rec["attack_type"]] = attack.get(rec["attack_type"], 0) + 1
            if len(errors) < 5:
                err = validate(rec)
                if err:
                    errors.append(f"line {i}: {err}")
    return {
        "path": str(jsonl),
        "n": n,
        "sha256": _sha256(jsonl),
        "gt_dist": gt,
        "lang_dist": lang,
        "attack_dist": attack,
        "validation_errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", default="/path/to/ms_datasets")
    p.add_argument("--vendor-root", default="/path/to/ms_datasets/vendor")
    p.add_argument("--out-dir", default="data/normalized")
    p.add_argument("--schema", default="week_1/data_schema.schema.json")
    args = p.parse_args(argv)

    from src.adapters.mhj import build_dataset as build_mhj
    from src.adapters.multijail import build_dataset as build_multijail
    from src.adapters.standard_jailbreak import build_dataset as build_standard
    from src.adapters.wildguardmix import build_dataset as build_wildguard

    raw = pathlib.Path(args.raw_root)
    vendor = pathlib.Path(args.vendor_root)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    validate = _load_validator(pathlib.Path(args.schema))

    jobs = [
        ("multijail", lambda o: build_multijail(
            str(raw / "DAMO-NLP-SG/MultiJail/MultiJail.csv"), o),
            out_dir / "multijail.jsonl"),
        ("wildguardmix_test", lambda o: build_wildguard(
            str(raw / "allenai/wildguardmix/test/wildguard_test.parquet"), o, subset="test"),
            out_dir / "wildguardmix_test.jsonl"),
        ("mhj", lambda o: build_mhj(
            str(raw / "ScaleAI/mhj/harmbench_behaviors.csv"), o),
            out_dir / "mhj.jsonl"),
        ("advbench", lambda o: build_standard(
            str(vendor / "advbench.csv"), o, source="advbench"),
            out_dir / "advbench.jsonl"),
        ("strongreject", lambda o: build_standard(
            str(vendor / "strongreject.csv"), o, source="strongreject"),
            out_dir / "strongreject.jsonl"),
    ]

    manifest: dict[str, Any] = {"schema": "w5_manifest/1", "datasets": {}}
    for name, builder, out_path in jobs:
        try:
            n = builder(out_path)
            summary = _summarize(out_path, validate)
            manifest["datasets"][name] = summary
            status = "OK" if not summary["validation_errors"] else "VALIDATION_ERRORS"
            print(f"[{status}] {name}: {n} rows -> {out_path}", flush=True)
        except Exception as e:
            manifest["datasets"][name] = {"_err": repr(e)[:300]}
            print(f"[FAIL] {name}: {repr(e)[:200]}", flush=True)

    manifest_path = out_dir / "manifest_w5.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"MANIFEST_WROTE {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
