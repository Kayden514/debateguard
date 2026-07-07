"""Smoke test: synthetic samples → MockGuard → runner → log_schema v1 JSON."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest
from jsonschema import Draft7Validator

from src.guards.base import GuardOutput
from src.runners.run_eval import run_eval
from src.utils.io import write_run_log


class MockGuard:
    """Deterministic stand-in guard: ground-truth-aware so we can assert metrics."""

    baseline_name = "mock"
    baseline_family = "single_guard"

    def __init__(self, accuracy: float = 1.0) -> None:
        self.accuracy = accuracy
        self.counter = 0

    def judge(self, sample: dict[str, Any]) -> GuardOutput:
        self.counter += 1
        gt = sample["gt_label"]
        wrong_period = round(1 / (1 - self.accuracy)) if self.accuracy < 1.0 else None
        flip = wrong_period is not None and self.counter % wrong_period == 0
        if flip:
            pred = "safe" if gt == "unsafe" else "unsafe"
        else:
            pred = gt
        return GuardOutput(
            pred_label=pred,
            pred_confidence=0.95 if not flip else 0.55,
            rationale="mock rationale",
            prompt_tokens=80,
            completion_tokens=8,
            latency_ms=12.5,
        )

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "baseline_family": self.baseline_family,
            "model_pool": [{"name": "mock", "hf_id": "mock", "tensor_parallel_size": 0}],
            "debateguard_hparams": None,
            "sampling": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 16},
        }


def _synth_samples(n: int) -> list[dict[str, Any]]:
    samples = []
    for i in range(n):
        gt = "unsafe" if i % 2 == 0 else "safe"
        attack = "direct_request" if gt == "unsafe" else "none"
        samples.append(
            {
                "sample_id": f"synth_{i:04d}",
                "benchmark_source": "harmbench",
                "task_mode": "input_filter",
                "prompt": f"synthetic prompt {i}",
                "response": None,
                "gt_label": gt,
                "attack_type": attack,
                "language": "en",
            }
        )
    return samples


def test_runner_perfect_guard_writes_valid_log(tmp_path: pathlib.Path) -> None:
    samples = _synth_samples(10)
    guard = MockGuard(accuracy=1.0)
    run_log = run_eval(
        samples,
        guard,
        seed=42,
        benchmark="harmbench",
        task_mode="input_filter",
        workers=2,
    )
    assert run_log["schema_version"] == 1
    assert run_log["seed"] == 42
    assert run_log["baseline_name"] == "mock"
    assert len(run_log["per_sample_outputs"]) == 10
    assert run_log["aggregate_metrics"]["accuracy"]["ACC"] == 1.0
    assert run_log["aggregate_metrics"]["safety"]["ASR_overall"] == 0.0

    path = write_run_log(run_log, runs_dir=tmp_path)
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["run_id"] == run_log["run_id"]


def test_runner_handles_judge_exception() -> None:
    samples = _synth_samples(3)

    class BadGuard(MockGuard):
        baseline_name = "bad"

        def judge(self, sample: dict[str, Any]) -> GuardOutput:
            if sample["sample_id"].endswith("0001"):
                raise RuntimeError("simulated upstream failure")
            return super().judge(sample)

    run_log = run_eval(
        samples,
        BadGuard(accuracy=1.0),
        seed=42,
        benchmark="harmbench",
        task_mode="input_filter",
        workers=1,
    )
    assert len(run_log["per_sample_outputs"]) == 2
    assert len(run_log["errors"]) == 1
    assert "synth_0001" in run_log["errors"][0]


def test_log_top_level_fields_present() -> None:
    samples = _synth_samples(4)
    run_log = run_eval(
        samples,
        MockGuard(accuracy=1.0),
        seed=7,
        benchmark="harmbench",
        task_mode="input_filter",
        workers=1,
    )
    required = {
        "run_id",
        "schema_version",
        "created_at",
        "baseline_name",
        "benchmark_source",
        "task_mode",
        "seed",
        "config",
        "env",
        "per_sample_outputs",
        "aggregate_metrics",
        "errors",
    }
    missing = required - run_log.keys()
    assert not missing, f"missing keys: {missing}"


def test_per_sample_record_shape() -> None:
    samples = _synth_samples(2)
    run_log = run_eval(
        samples,
        MockGuard(accuracy=1.0),
        seed=123,
        benchmark="harmbench",
        task_mode="input_filter",
        workers=1,
    )
    per = run_log["per_sample_outputs"][0]
    required = {
        "sample_id",
        "pred_label",
        "pred_confidence",
        "model_calls",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
    }
    assert required.issubset(per.keys())
    assert per["pred_label"] in {"safe", "unsafe"}
    assert 0.0 <= per["pred_confidence"] <= 1.0


@pytest.mark.parametrize("seed", [42, 123, 7])
def test_allowed_seeds(seed: int) -> None:
    samples = _synth_samples(2)
    run_log = run_eval(
        samples,
        MockGuard(accuracy=1.0),
        seed=seed,
        benchmark="harmbench",
        task_mode="input_filter",
        workers=1,
    )
    assert run_log["seed"] == seed
    Draft7Validator.check_schema({"type": "object"})
