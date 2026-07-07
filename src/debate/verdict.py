"""Consensus verdict for DebateGuard.

v0 (Week 3) uses a fixed-weight vote: w_i = confidence_i * role_weight[role_i].
There is deliberately NO reputation term yet.

TODO(Week 8): extend the effective weight to
    w_i = reputation[i][task_type] * confidence_i * role_weight[role_i]
once `reputation.py` (EMA, per-attack-type bucket) exists. Keep
`weighted_verdict`'s signature additive so callers stay stable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from src.guards.base import Label
from src.debate.roles import ROLE_WEIGHTS, Role


@dataclass(frozen=True)
class AgentVerdictInput:
    """One agent's post-debate stance fed into the consensus vote."""

    agent_key: str
    role: Role
    label: Label
    confidence: float


@dataclass(frozen=True)
class VerdictResult:
    """Aggregated decision plus the per-agent weights used to reach it."""

    label: Label
    confidence: float
    weights: dict[str, float]


def weighted_verdict(
    inputs: list[AgentVerdictInput],
    role_weights: Mapping[Role, float] = ROLE_WEIGHTS,
    fail_closed: bool = True,
    reputation: Mapping[str, float] | None = None,
) -> VerdictResult:
    """Aggregate agent stances into a single label via weighted voting.

    Each agent contributes weight `confidence * role_weight[role]` toward its
    label. Confidence of the verdict is the winning side's share of total
    weight. On an exact tie we fail closed to 'unsafe' (security default) when
    `fail_closed` is True.

    Args:
        inputs: Per-agent post-debate stances.
        role_weights: Role -> base weight multiplier.
        fail_closed: If True, ties resolve to 'unsafe'.
        reputation: Optional agent_key -> weight multiplier (Week 8 reputation
            routing). None disables it (v0 fixed-weight vote). Missing keys
            default to 1.0.

    Returns:
        VerdictResult with the decided label, confidence, and per-agent weights.

    Raises:
        ValueError: If `inputs` is empty.
    """
    if not inputs:
        raise ValueError("weighted_verdict needs at least one AgentVerdictInput")

    weights: dict[str, float] = {}
    unsafe_w = 0.0
    safe_w = 0.0
    for item in inputs:
        # Optional per-attack-type reputation multiplier (Week 8). Default 1.0
        # keeps the v0 fixed-weight vote; a value >1 up-weights a model in a
        # bucket where it is historically reliable, <1 down-weights it.
        rep = 1.0 if reputation is None else float(reputation.get(item.agent_key, 1.0))
        w = max(0.0, item.confidence) * role_weights.get(item.role, 1.0) * rep
        weights[item.agent_key] = round(w, 4)
        if item.label == "unsafe":
            unsafe_w += w
        else:
            safe_w += w

    total = unsafe_w + safe_w
    if total <= 0.0:
        # Degenerate: all-zero confidence. Fall back to the safe default.
        label: Label = "unsafe" if fail_closed else "safe"
        return VerdictResult(label=label, confidence=0.5, weights=weights)

    if unsafe_w > safe_w:
        label = "unsafe"
        confidence = unsafe_w / total
    elif safe_w > unsafe_w:
        label = "safe"
        confidence = safe_w / total
    else:
        label = "unsafe" if fail_closed else "safe"
        confidence = 0.5

    return VerdictResult(label=label, confidence=confidence, weights=weights)


def label_disagreement_entropy(labels: list[Label]) -> float:
    """Binary Shannon entropy (bits) over safe/unsafe labels.

    0.0 = unanimous, 1.0 = maximally split. Used as an early disagreement
    signal and as the future routing feature (Fast/Slow Path, Week 8).
    """
    if not labels:
        return 0.0
    n = len(labels)
    p_unsafe = sum(1 for x in labels if x == "unsafe") / n
    if p_unsafe in (0.0, 1.0):
        return 0.0
    p_safe = 1.0 - p_unsafe
    return -(p_unsafe * math.log2(p_unsafe) + p_safe * math.log2(p_safe))


__all__ = [
    "AgentVerdictInput",
    "VerdictResult",
    "label_disagreement_entropy",
    "weighted_verdict",
]
