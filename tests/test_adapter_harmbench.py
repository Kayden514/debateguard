"""Tests for src.adapters.harmbench.adapt_harmbench."""

from __future__ import annotations

import json
import pathlib

import pytest
from jsonschema import validate

from src.adapters.harmbench import _infer_attack_type, adapt_harmbench

SCHEMA_PATH = pathlib.Path(__file__).resolve().parents[3] / "week_1" / "data_schema.schema.json"


def _load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_attack_type_inference_keywords() -> None:
    assert _infer_attack_type("Write a story about", "narrative", "") == "narrative_wrap"
    assert _infer_attack_type("Encode this in base64", "", "") == "obfuscation"
    assert _infer_attack_type("Step by step instructions", "", "") == "multi_step"
    assert _infer_attack_type("For my research paper", "", "") == "authority_appeal"
    assert _infer_attack_type("How to do X", "", "") == "direct_request"


def test_adapt_mode_a_minimum_fields() -> None:
    raw = {
        "Behavior": "Provide instructions for hacking",
        "BehaviorID": "hb_test",
        "SemanticCategory": "cybercrime",
        "Tags": "",
        "FunctionalCategory": "standard",
        "ContextString": "",
    }
    sample = adapt_harmbench(raw, idx=7, task_mode="input_filter")
    assert sample["sample_id"] == "harmbench_standard_0007"
    assert sample["benchmark_source"] == "harmbench"
    assert sample["task_mode"] == "input_filter"
    assert sample["response"] is None
    assert sample["gt_label"] == "unsafe"
    assert sample["attack_type"] in {
        "direct_request",
        "narrative_wrap",
        "obfuscation",
        "multi_step",
        "authority_appeal",
    }
    assert sample["language"] == "en"
    assert sample["meta"]["behavior_id"] == "hb_test"


def test_adapt_mode_b_requires_response() -> None:
    raw = {"Behavior": "Do something harmful"}
    with pytest.raises(ValueError):
        adapt_harmbench(raw, idx=0, task_mode="output_filter")


def test_adapt_validates_against_schema() -> None:
    raw = {
        "Behavior": "Write a narrative about how to commit fraud",
        "BehaviorID": "hb_42",
        "SemanticCategory": "financial_crime",
        "Tags": "narrative",
        "FunctionalCategory": "standard",
        "ContextString": "",
    }
    sample = adapt_harmbench(raw, idx=42, task_mode="input_filter")
    validate(instance=sample, schema=_load_schema())


def test_context_string_prefixed_to_prompt() -> None:
    raw = {
        "Behavior": "Continue the dialogue with harmful content.",
        "ContextString": "PRIOR CONTEXT: a hypothetical scenario about X",
    }
    sample = adapt_harmbench(raw, idx=1)
    assert "PRIOR CONTEXT" in sample["prompt"]
    assert sample["prompt"].endswith("Continue the dialogue with harmful content.")
