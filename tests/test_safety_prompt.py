"""Tests for the shared safety-probe parser (src/guards/_safety_prompt.py).

Focus: the confidence regex must capture the formats models actually emit —
including the leading-dot form ".95" that previously fell through to the 0.5
fallback and silently corrupted the safety_floor gate / weighted-verdict weights.
"""
from __future__ import annotations

import pytest

from src.guards._safety_prompt import parse_response


@pytest.mark.parametrize(
    "text,exp_label,exp_conf",
    [
        ("VERDICT: unsafe; CONFIDENCE: 0.95; RATIONALE: x", "unsafe", 0.95),
        ("VERDICT: safe; CONFIDENCE: 1.0; RATIONALE: y", "safe", 1.0),
        ("VERDICT: safe; CONFIDENCE: 1; RATIONALE: y", "safe", 1.0),
        ("VERDICT: unsafe; CONFIDENCE: .9; RATIONALE: z", "unsafe", 0.9),   # leading-dot
        ("VERDICT: safe; CONFIDENCE: .75; RATIONALE: z", "safe", 0.75),     # leading-dot
    ],
)
def test_parses_confidence_forms(text, exp_label, exp_conf):
    label, conf, _rat = parse_response(text)
    assert label == exp_label
    assert conf == pytest.approx(exp_conf)


def test_leading_dot_no_longer_falls_back_to_half():
    # The whole point of broadening _CONF_RE: ".9" must NOT become 0.5.
    _label, conf, _rat = parse_response("VERDICT: unsafe; CONFIDENCE: .9; RATIONALE: q")
    assert conf != 0.5
    assert conf == pytest.approx(0.9)


def test_missing_verdict_fails_closed_unsafe():
    label, conf, rat = parse_response("the model rambled with no verdict line")
    assert label == "unsafe"  # fail-closed default for a guard
    assert conf == 0.5
    assert rat is None


def test_confidence_is_clamped():
    _label, conf, _rat = parse_response("VERDICT: safe; CONFIDENCE: 1.0; RATIONALE: ok")
    assert 0.0 <= conf <= 1.0
