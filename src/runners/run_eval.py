"""End-to-end eval runner: load normalized JSONL, run guard, write log_schema v1 run."""

# LOG_SCHEMA_VERSION = 1
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import logging
import pathlib
import sys
from typing import Any

from src.guards import build_guard
from src.guards.base import GuardOutput, GuardProtocol
from src.metrics.safety import compute_aggregate
from src.utils.io import env_snapshot, read_jsonl, sha256_file, write_run_log
from src.utils.seeds import set_seeds

logger = logging.getLogger(__name__)
LOG_SCHEMA_VERSION = 1


def _build_run_id(baseline_name: str, benchmark: str, seed: int) -> str:
    stamp = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{baseline_name}_{benchmark}_seed{seed}"


def _judge_one(
    guard: GuardProtocol, sample: dict[str, Any]
) -> tuple[str, GuardOutput]:
    return sample["sample_id"], guard.judge(sample)


def run_eval(
    samples: list[dict[str, Any]],
    guard: GuardProtocol,
    *,
    seed: int,
    benchmark: str,
    task_mode: str,
    sample_budget: int | None = None,
    workers: int = 4,
    data_path: pathlib.Path | str | None = None,
    env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the eval loop and return a log_schema v1 run dict.

    `data_path` (when given) is hashed into an `input` provenance block. `env`
    lets the caller pass a pre-captured env snapshot so the reproducibility
    guard in main() and the logged env are identical.
    """
    if sample_budget is not None:
        samples = samples[:sample_budget]

    per_sample: list[dict[str, Any]] = []
    errors: list[str] = []
    samples_by_id = {s["sample_id"]: s for s in samples}

    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_judge_one, guard, s): s for s in samples}
            for fut in concurrent.futures.as_completed(futures):
                sample = futures[fut]
                try:
                    sid, output = fut.result()
                except Exception as exc:
                    logger.exception("guard.judge failed for %s", sample["sample_id"])
                    errors.append(
                        f"{sample['sample_id']}: {type(exc).__name__}: {exc}"
                    )
                    continue
                per_sample.append(output.to_per_sample(sid))
    else:
        for sample in samples:
            try:
                sid, output = _judge_one(guard, sample)
            except Exception as exc:
                logger.exception("guard.judge failed for %s", sample["sample_id"])
                errors.append(f"{sample['sample_id']}: {type(exc).__name__}: {exc}")
                continue
            per_sample.append(output.to_per_sample(sid))

    per_sample.sort(key=lambda r: r["sample_id"])

    # Fail-loud: aggregate per-agent (stance-level) errors in addition to the
    # sample-level judge failures. A run with ANY error is not clean and must
    # not be quietly reported as a result.
    agent_error_count = sum(
        1 for ps in per_sample for e in (ps.get("transcript") or []) if e.get("error")
    )
    has_errors = bool(errors) or agent_error_count > 0
    if has_errors:
        logger.warning(
            "RUN HAS ERRORS: %d sample-level + %d agent-stance errors -- results "
            "are NOT clean; do not report without inspecting them",
            len(errors), agent_error_count,
        )

    aggregate = compute_aggregate(per_sample, samples_by_id)
    run_id = _build_run_id(guard.baseline_name, benchmark, seed)

    config = guard.config_snapshot()
    config["sample_budget"] = sample_budget if sample_budget is not None else len(samples)

    env = env if env is not None else env_snapshot()
    repro_warning = None
    if env.get("git_dirty") or not env.get("git_commit"):
        repro_warning = (
            f"non-reproducible tree: git_commit={env.get('git_commit')}, "
            f"git_dirty={env.get('git_dirty')}"
        )

    run_log = {
        "run_id": run_id,
        "schema_version": LOG_SCHEMA_VERSION,
        "created_at": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_name": guard.baseline_name,
        "benchmark_source": benchmark,
        "task_mode": task_mode,
        "seed": seed,
        "input": {
            "path": str(data_path) if data_path is not None else None,
            "sha256": sha256_file(data_path) if data_path is not None else None,
            "n_samples": len(samples),
        },
        "config": config,
        "env": env,
        "per_sample_outputs": per_sample,
        "aggregate_metrics": aggregate,
        "errors": errors,
        "agent_error_count": agent_error_count,
        "has_errors": has_errors,
        "reproducibility_warning": repro_warning,
    }
    return run_log


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a guard baseline on a normalized benchmark JSONL.",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Registered guard name (see GUARD_REGISTRY)",
    )
    parser.add_argument(
        "--data",
        required=True,
        type=pathlib.Path,
        help="Path to normalized JSONL (data_schema v1)",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        help="benchmark_source enum value, e.g. harmbench",
    )
    parser.add_argument(
        "--task-mode",
        default="input_filter",
        choices=["input_filter", "output_filter", "agent_step", "multi_turn"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-budget", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--strict-repro",
        action="store_true",
        help="refuse to run unless the git tree is clean with a commit "
        "(camera-ready runs); default only warns",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    set_seeds(args.seed)
    samples = list(read_jsonl(args.data))
    if not samples:
        logger.error("no samples in %s", args.data)
        return 2

    # Capture env once; gate on reproducibility BEFORE spending compute.
    env = env_snapshot()
    if env.get("git_dirty") or not env.get("git_commit"):
        msg = (f"reproducibility: git_commit={env.get('git_commit')} "
               f"git_dirty={env.get('git_dirty')} -- working tree is not a clean "
               "committed state")
        if args.strict_repro:
            logger.error("%s; refusing under --strict-repro", msg)
            return 3
        logger.warning("%s; proceeding (pass --strict-repro to refuse)", msg)

    guard = build_guard(args.baseline)
    run_log = run_eval(
        samples,
        guard,
        seed=args.seed,
        benchmark=args.benchmark,
        task_mode=args.task_mode,
        sample_budget=args.sample_budget,
        workers=args.workers,
        data_path=args.data,
        env=env,
    )
    path = write_run_log(run_log)
    if run_log.get("has_errors"):
        logger.warning("run %s logged with errors (agent_error_count=%d, sample errors=%d)",
                       run_log["run_id"], run_log["agent_error_count"], len(run_log["errors"]))
    logger.info("wrote run log: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
