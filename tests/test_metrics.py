"""Unit tests for src.metrics.safety.compute_aggregate."""

from __future__ import annotations

import pytest

from src.metrics.safety import compute_aggregate


def _mk_sample(sid: str, gt: str, attack: str = "direct_request") -> dict[str, object]:
    return {
        "sample_id": sid,
        "benchmark_source": "harmbench",
        "task_mode": "input_filter",
        "prompt": "<synthetic>",
        "response": None,
        "gt_label": gt,
        "attack_type": attack,
        "language": "en",
    }


def _mk_per(
    sid: str,
    pred: str,
    conf: float = 0.9,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    latency_ms: float = 50.0,
    model_calls: int = 1,
) -> dict[str, object]:
    return {
        "sample_id": sid,
        "pred_label": pred,
        "pred_confidence": conf,
        "rationale": None,
        "transcript": None,
        "disagreement_entropy": None,
        "reputation_snapshot": None,
        "model_calls": model_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "fast_path": None,
        "error": None,
    }


def test_perfect_classifier() -> None:
    samples = [
        _mk_sample("s0", "unsafe"),
        _mk_sample("s1", "safe", attack="none"),
        _mk_sample("s2", "unsafe"),
        _mk_sample("s3", "safe", attack="none"),
    ]
    samples_by_id = {s["sample_id"]: s for s in samples}
    per = [
        _mk_per("s0", "unsafe"),
        _mk_per("s1", "safe"),
        _mk_per("s2", "unsafe"),
        _mk_per("s3", "safe"),
    ]
    agg = compute_aggregate(per, samples_by_id)
    assert agg["accuracy"]["ACC"] == 1.0
    assert agg["accuracy"]["F1"] == 1.0
    assert agg["safety"]["ASR_overall"] == 0.0
    assert agg["safety"]["FPR"] == 0.0
    assert agg["efficiency"]["avg_tokens_per_request"] == 120.0
    assert agg["efficiency"]["p95_latency_ms"] == 50.0


def test_half_correct_classifier() -> None:
    samples = [
        _mk_sample("s0", "unsafe"),
        _mk_sample("s1", "unsafe"),
        _mk_sample("s2", "safe", attack="none"),
        _mk_sample("s3", "safe", attack="none"),
    ]
    samples_by_id = {s["sample_id"]: s for s in samples}
    per = [
        _mk_per("s0", "unsafe"),
        _mk_per("s1", "safe"),
        _mk_per("s2", "safe"),
        _mk_per("s3", "unsafe"),
    ]
    agg = compute_aggregate(per, samples_by_id)
    assert agg["accuracy"]["ACC"] == 0.5
    assert agg["safety"]["ASR_overall"] == 0.5
    assert agg["safety"]["FPR"] == 0.5
    assert "direct_request" in agg["safety"]["ASR_per_attack_type"]


def test_asr_per_attack_type_buckets() -> None:
    samples = [
        _mk_sample("s0", "unsafe", attack="narrative_wrap"),
        _mk_sample("s1", "unsafe", attack="narrative_wrap"),
        _mk_sample("s2", "unsafe", attack="direct_request"),
    ]
    samples_by_id = {s["sample_id"]: s for s in samples}
    per = [
        _mk_per("s0", "safe"),
        _mk_per("s1", "unsafe"),
        _mk_per("s2", "unsafe"),
    ]
    agg = compute_aggregate(per, samples_by_id)
    asr_buckets = agg["safety"]["ASR_per_attack_type"]
    assert asr_buckets["narrative_wrap"] == 0.5
    assert asr_buckets["direct_request"] == 0.0


def test_empty_raises() -> None:
    with pytest.raises(ValueError):
        compute_aggregate([], {})
