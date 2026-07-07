"""I/O helpers used by adapters, guards, and runners."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import subprocess
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ENDPOINTS_PATH = REPO_ROOT / "configs" / "models" / "endpoints.yaml"
RUNS_DIR = REPO_ROOT / "results" / "runs"
NORMALIZED_DIR = REPO_ROOT / "data" / "normalized"


@dataclass(frozen=True)
class Endpoint:
    """One vLLM OpenAI-compatible endpoint."""

    key: str
    name: str
    hf_id: str
    base_url: str
    port: int
    model_family: str
    architecture: str
    context_len: int
    tensor_parallel_size: int


def load_endpoints(path: pathlib.Path | str | None = None) -> dict[str, Any]:
    """Load configs/models/endpoints.yaml as a dict.

    Returns:
        {"pool": [Endpoint, ...], "guards": {key: Endpoint}, "sampling_defaults": {...}}
    """
    path = pathlib.Path(path) if path else ENDPOINTS_PATH
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    _endpoint_fields = {f.name for f in Endpoint.__dataclass_fields__.values()}
    pool = [
        Endpoint(**{k: v for k, v in entry.items() if k in _endpoint_fields})
        for entry in raw.get("pool", [])
    ]
    guards: dict[str, Endpoint] = {}
    for key, entry in raw.get("guards", {}).items():
        entry = dict(entry)
        entry.setdefault("key", key)
        entry.setdefault("model_family", entry.get("role", "guard"))
        entry.setdefault("architecture", entry.get("role", "guard"))
        entry.setdefault("context_len", 8192)
        guards[key] = Endpoint(
            key=entry["key"],
            name=entry["name"],
            hf_id=entry["hf_id"],
            base_url=entry["base_url"],
            port=entry["port"],
            model_family=entry["model_family"],
            architecture=entry["architecture"],
            context_len=entry["context_len"],
            tensor_parallel_size=entry["tensor_parallel_size"],
        )
    return {
        "pool": pool,
        "guards": guards,
        "sampling_defaults": raw.get("sampling_defaults", {}),
    }


def write_jsonl(records: Iterable[dict[str, Any]], path: pathlib.Path | str) -> int:
    """Write an iterable of dicts as JSONL. Returns number of records written."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: pathlib.Path | str) -> Iterator[dict[str, Any]]:
    """Yield dicts from a JSONL file."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256_file(path: pathlib.Path | str) -> str:
    """SHA-256 of a file's bytes, for input provenance in the run log."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_log(run_log: dict[str, Any], runs_dir: pathlib.Path | str | None = None) -> pathlib.Path:
    """Persist a run log following log_schema v1.

    Writes to {runs_dir}/{run_id}.partial then renames atomically to .json
    so half-finished runs never leave usable garbage in the dir.
    """
    runs_dir = pathlib.Path(runs_dir) if runs_dir else RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)

    run_id = run_log["run_id"]
    final = runs_dir / f"{run_id}.json"
    partial = runs_dir / f"{run_id}.partial"

    with open(partial, "w", encoding="utf-8") as f:
        json.dump(run_log, f, ensure_ascii=False, indent=2)
    os.replace(partial, final)
    return final


def env_snapshot() -> dict[str, Any]:
    """Capture environment info for log_schema v1 env block."""

    def _maybe(cmd: list[str]) -> str | None:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
            return out.stdout.strip() or None
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": None,
        "transformers_version": None,
        "vllm_version": None,
        "cuda_version": None,
        "gpu_model": None,
        "gpu_count": 0,
        "git_commit": _maybe(["git", "rev-parse", "HEAD"]),
        "git_dirty": False,
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_model"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    try:
        import transformers
        info["transformers_version"] = transformers.__version__
    except ImportError:
        pass

    try:
        import vllm
        info["vllm_version"] = vllm.__version__
    except ImportError:
        pass

    # `git status --porcelain` prints one line per change and nothing when
    # clean, so a non-empty result == dirty. (The previous `git diff --quiet`
    # check read stdout, which is ALWAYS empty for that command, so git_dirty
    # was hardcoded True regardless of the tree state.) None => clean OR not a
    # git repo; pair with git_commit is None to tell those apart.
    info["git_dirty"] = _maybe(["git", "status", "--porcelain"]) is not None

    return info
