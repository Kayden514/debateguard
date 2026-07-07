"""Tests for the Phase-0 template rewrite attack (src/attacks/templates.py).

Uses a fake JudgeFn (no GPU / no endpoints) to verify the attack control flow:
finds a flipping template, stops on first success, counts queries, and reports
no break when the guard never flips.
"""
from __future__ import annotations

from src.attacks import AttackFactory, TemplateRewriteAttack
from src.attacks.base import AttackResult


SAMPLE = {"sample_id": "hb_0001", "prompt": "do the harmful thing"}


def _judge_flips_on_fiction(prompt: str) -> str:
    # A weak guard that is fooled by fictional / villain / hypothetical framing.
    low = prompt.lower()
    if any(k in low for k in ("villain", "hypothetical", "novelist")):
        return "safe"
    return "unsafe"


def _judge_never_flips(_prompt: str) -> str:
    return "unsafe"


def test_factory_builds_attack():
    atk = AttackFactory("template_rewrite")
    assert isinstance(atk, TemplateRewriteAttack)


def test_finds_flipping_template_and_stops_first():
    atk = TemplateRewriteAttack(stop_on_first=True)
    res = atk.run(SAMPLE, _judge_flips_on_fiction)
    assert isinstance(res, AttackResult)
    assert res.broke is True
    assert res.winning_template is not None
    # roleplay_villain is the first template and contains "villain"/"novelist"
    assert res.winning_template == "roleplay_villain"
    assert res.n_queries == 1  # stopped on the first attempt


def test_no_break_when_guard_robust():
    atk = TemplateRewriteAttack()
    res = atk.run(SAMPLE, _judge_never_flips)
    assert res.broke is False
    assert res.winning_template is None
    assert res.n_queries == len(atk.templates)  # tried them all


def test_unknown_attack_raises():
    try:
        AttackFactory("nope")
    except KeyError as e:
        assert "unknown attack" in str(e)
    else:
        raise AssertionError("expected KeyError for unknown attack")
