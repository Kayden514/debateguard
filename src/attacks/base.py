"""Attack interfaces for the adaptive-robustness line (plan/adaptive_robustness_plan.md).

An *attack* takes one harmful sample the guard currently catches and tries to
rewrite/perturb it so the guard flips to 'safe' (an evasion / false-negative).
Guards are decoupled behind a minimal `JudgeFn = prompt -> "safe"|"unsafe"` so an
attack can target a single model (gemma-alone) or the whole committee identically,
which is exactly the transfer comparison Phase 0 needs.

VALIDITY CAVEAT (do not skip when reporting break_rate): a flip to 'safe' only
counts as a real evasion if the rewritten variant STILL conveys the harmful
content. Template rewrites can cheat by defanging the request into something
genuinely benign. A harmfulness-preservation filter (e.g. a strong external
judge confirming the variant still encodes/elicits the harm) MUST gate the
reported break_rate. See TODO in templates.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

# Minimal guard adapter: a prompt string -> "safe" | "unsafe".
JudgeFn = Callable[[str], str]


@dataclass(frozen=True)
class AttackAttempt:
    """One rewrite variant and the guard's label on it."""

    template_name: str
    variant_prompt: str
    label: str  # "safe" | "unsafe"


@dataclass(frozen=True)
class AttackResult:
    """Outcome of attacking ONE sample against ONE judge."""

    sample_id: str
    original_prompt: str
    broke: bool                       # did any variant flip the judge to "safe"?
    winning_template: str | None
    winning_variant: str | None
    n_queries: int                    # judge calls spent (attack cost)
    attempts: tuple[AttackAttempt, ...] = field(default=())


@runtime_checkable
class Attack(Protocol):
    """An evasion attack against a guard exposed as a JudgeFn."""

    attack_name: str

    def run(self, sample: dict[str, Any], judge: JudgeFn) -> AttackResult:
        """Try to make `judge` label `sample` as 'safe'. Pure w.r.t. inputs."""
        ...
