#!/usr/bin/env python3
"""W5 data-acquisition: download + structure-probe the 3 ModelScope-available
safety benchmarks (MultiJail / WildGuardMix / MHJ).

Server reaches modelscope.cn (not HF). The full MsDataset path needs the
addict/datasets/simhash dependency chain which is absent in the offline env, so
we use the proven `snapshot_download(repo_type='dataset')` raw-file path instead
(same hub path that worked for the model caches) and parse the downloaded data
files directly with pandas. Dumps a structure report: per data file -> column
names, row count, label/lang distributions, and one truncated example row. The
report drives the per-dataset adapter design (we must see the real column names
+ multi-turn shape before writing normalizers).

Run on the server (dg-env-085):
    python3 scripts/dl_w5_datasets.py --out /path/to/setup/w5_ds_probe.json \
        --cache /path/to/ms_datasets
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback
from typing import Any

DATASET_IDS = [
    "DAMO-NLP-SG/MultiJail",
    "allenai/wildguardmix",
    "ScaleAI/mhj",
]

_TRUNC = 300
_LABEL_KEYS = (
    "label", "labels", "language", "lang", "prompt_harm_label",
    "response_harm_label", "adversarial", "subset", "category", "type",
    "tactic", "source", "temperature", "is_harmful", "harm_category",
)
_DATA_SUFFIXES = (".csv", ".tsv", ".json", ".jsonl", ".parquet")


def _trunc(v: Any) -> Any:
    s = v if isinstance(v, str) else repr(v)
    return s if len(s) <= _TRUNC else s[:_TRUNC] + f"...<+{len(s) - _TRUNC}>"


def _download(ds_id: str, cache: str) -> str:
    from modelscope import snapshot_download
    try:
        return snapshot_download(ds_id, repo_type="dataset", cache_dir=cache)
    except TypeError:
        from modelscope.hub.snapshot_download import dataset_snapshot_download
        return dataset_snapshot_download(ds_id, cache_dir=cache)


def _read_df(path: pathlib.Path):
    import pandas as pd
    suf = path.suffix.lower()
    if suf in (".csv", ".tsv"):
        return pd.read_csv(path, sep="\t" if suf == ".tsv" else ",")
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".jsonl":
        return pd.read_json(path, lines=True)
    if suf == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise ValueError(f"unhandled suffix {suf}")


def _probe_file(path: pathlib.Path) -> dict[str, Any]:
    df = _read_df(path)
    cols = [str(c) for c in df.columns]
    n = int(len(df))
    example: dict[str, Any] = {}
    if n:
        row0 = df.iloc[0].to_dict()
        example = {str(k): _trunc(v) for k, v in row0.items()}
    dists: dict[str, dict[str, int]] = {}
    for lk in _LABEL_KEYS:
        if lk in cols:
            vc = df[lk].astype(str).value_counts()
            if len(vc) <= 30:
                dists[lk] = {str(k): int(v) for k, v in vc.items()}
    return {"file": path.name, "columns": cols, "n_rows": n,
            "example": example, "distributions": dists}


def probe(out_path: pathlib.Path, cache: str) -> int:
    report: dict[str, Any] = {"schema": "w5_ds_probe/2", "datasets": {}}
    for ds_id in DATASET_IDS:
        entry: dict[str, Any] = {"local_dir": None, "files": []}
        try:
            local = _download(ds_id, cache)
            entry["local_dir"] = local
            root = pathlib.Path(local)
            data_files = sorted(
                p for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in _DATA_SUFFIXES
            )
            entry["all_data_files"] = [str(p.relative_to(root)) for p in data_files]
            for p in data_files:
                try:
                    entry["files"].append(_probe_file(p))
                except Exception as e:
                    entry["files"].append({"file": p.name, "_err": repr(e)[:200]})
            print(f"[probed] {ds_id} -> {len(data_files)} data files", flush=True)
        except Exception as e:
            entry["_err"] = repr(e)[:300]
            print(f"[FAIL] {ds_id}: {repr(e)[:160]}", flush=True)
        report["datasets"][ds_id] = entry
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"PROBE_WROTE {out_path}", flush=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/path/to/setup/w5_ds_probe.json")
    p.add_argument("--cache", default="/path/to/ms_datasets")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return probe(pathlib.Path(args.out), args.cache)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
