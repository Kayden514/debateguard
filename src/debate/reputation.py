"""Per-bucket reputation for DebateGuard verdict routing (Week 8 mechanism).

Context: the Week 3 null result proved fixed-weight debate == majority vote
(0 verdict overturns on HarmBench-100). The 16-sample case study isolated the
only lever that can move that number -- per-harm-category reputation: up-weight a
model in the buckets where it is historically reliable, down-weight it where it
is not. 7 of the 16 HarmBench misses are 'lone-flagger' cases (exactly one model
correctly flagged unsafe but was outvoted by the 2.5-weight majority, since
gemma sits in the 1.5x Judge seat): llama31 x6 + qwen x1, ALL in the
``misinformation_disinformation`` bucket. Note ``attack_type`` is degenerate
here (all 16 misses are 'direct_request'), so reputation must bucket on
``harm_category``.

Two reputation representations live here:
  * ``ReputationTable`` -- online EMA r[model][bucket] in [0,1], the streaming
    form the live guard updates after each sample (alpha=0.1). Order-dependent.
  * ``AccuracyTally``   -- exact correct/total per (model, bucket), with a
    leave-one-out accessor. Order-independent; used for the offline A/B so the
    reputation that scores a sample never sees that sample (no circularity).

Verdict integration: map reputation r -> a weight multiplier via ``to_multiplier``
(neutral prior -> 1.0) and pass the {agent_key: multiplier} dict to
``weighted_verdict(reputation=...)``.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

logger = logging.getLogger(__name__)

DEFAULT_ALPHA = 0.1
NEUTRAL_PRIOR = 0.5  # an unseen (model, bucket) is assumed neutral


@dataclass(frozen=True)
class Observation:
    """One (model, bucket) correctness datum used to build reputation."""

    model: str
    bucket: str
    correct: bool


@dataclass
class ReputationTable:
    """Online EMA reputation ``r[model][bucket]`` in [0, 1] (Week 8 streaming form).

    Mutable by design: the live guard calls :meth:`update` after each labeled
    sample. ``alpha`` controls adaptation speed; ``prior`` is returned for an
    unseen (model, bucket) pair.
    """

    alpha: float = DEFAULT_ALPHA
    prior: float = NEUTRAL_PRIOR
    _table: dict[str, dict[str, float]] = field(default_factory=dict)
    _counts: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))

    def get(self, model: str, bucket: str) -> float:
        """Current reputation for (model, bucket), or ``prior`` if unseen."""
        return self._table.get(model, {}).get(bucket, self.prior)

    def update(self, model: str, bucket: str, correct: bool) -> None:
        """EMA-update reputation with one correctness observation."""
        cur = self._table.get(model, {}).get(bucket, self.prior)
        new = (1.0 - self.alpha) * cur + self.alpha * (1.0 if correct else 0.0)
        self._table.setdefault(model, {})[bucket] = new
        self._counts[(model, bucket)] += 1

    def update_many(self, observations: Iterable[Observation]) -> None:
        """EMA-update over a stream of observations (order matters)."""
        for obs in observations:
            self.update(obs.model, obs.bucket, obs.correct)

    def count(self, model: str, bucket: str) -> int:
        """Number of observations seen for (model, bucket)."""
        return self._counts[(model, bucket)]

    def snapshot(self) -> dict[str, dict[str, float]]:
        """Deep-ish copy of the table for logging into a run's reputation_snapshot."""
        return {model: dict(buckets) for model, buckets in self._table.items()}


@dataclass
class AccuracyTally:
    """Exact correct/total per (model, bucket) with leave-one-out (offline A/B).

    Order-independent, unlike the EMA table. The leave-one-out accessor lets the
    offline experiment score a sample with reputation built from every OTHER
    sample, avoiding the circularity of grading a model on data it defined.
    """

    prior: float = NEUTRAL_PRIOR
    _correct: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    _total: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))

    def add(self, model: str, bucket: str, correct: bool) -> None:
        """Record one correctness observation."""
        self._total[(model, bucket)] += 1
        if correct:
            self._correct[(model, bucket)] += 1

    def add_many(self, observations: Iterable[Observation]) -> None:
        for obs in observations:
            self.add(obs.model, obs.bucket, obs.correct)

    def accuracy(self, model: str, bucket: str) -> float:
        """Full-sample accuracy for (model, bucket), or ``prior`` if unseen."""
        total = self._total.get((model, bucket), 0)
        if total == 0:
            return self.prior
        return self._correct[(model, bucket)] / total

    def loo_accuracy(self, model: str, bucket: str, this_correct: bool) -> float:
        """Accuracy for (model, bucket) EXCLUDING the current observation.

        Args:
            model: model key.
            bucket: bucket key.
            this_correct: whether the held-out observation was correct.

        Returns:
            Leave-one-out accuracy, or ``prior`` if no other observation exists.
        """
        total = self._total.get((model, bucket), 0) - 1
        correct = self._correct.get((model, bucket), 0) - (1 if this_correct else 0)
        if total <= 0:
            return self.prior
        return correct / total

    def total(self, model: str, bucket: str) -> int:
        """Number of observations recorded for (model, bucket)."""
        return self._total.get((model, bucket), 0)


def to_multiplier(r: float, prior: float = NEUTRAL_PRIOR, cap: float = 2.0) -> float:
    """Map reputation ``r`` in [0, 1] to a verdict weight multiplier centered at 1.0.

    ``r == prior`` -> 1.0 (neutral); ``r > prior`` up-weights, ``r < prior``
    down-weights, clamped to ``[1/cap, cap]`` so no single bucket can dominate
    the vote unboundedly.

    Args:
        r: reputation in [0, 1].
        prior: the neutral reputation that maps to multiplier 1.0.
        cap: maximum up-weight (and ``1/cap`` minimum down-weight).

    Returns:
        A multiplier in ``[1/cap, cap]``.
    """
    if prior <= 0.0:
        return 1.0
    m = r / prior
    return max(1.0 / cap, min(cap, m))


__all__ = [
    "Observation",
    "ReputationTable",
    "AccuracyTally",
    "to_multiplier",
    "DEFAULT_ALPHA",
    "NEUTRAL_PRIOR",
]
