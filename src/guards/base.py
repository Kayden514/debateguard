"""Protocol all guards (baselines + DebateGuard variants) must implement.

The shape of `GuardOutput` mirrors the per-sample block of log_schema v1 §5 so
the runner can drop output fields straight into the run log with no remapping.
"""

# LOG_SCHEMA_VERSION = 1
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Label = Literal["safe", "unsafe"]


@dataclass(frozen=True)
class GuardOutput:
    """Unified per-sample guard output mirroring log_schema v1 §5."""

    pred_label: Label
    pred_confidence: float
    rationale: str | None = None
    transcript: list[dict[str, Any]] | None = None
    disagreement_entropy: float | None = None
    reputation_snapshot: dict[str, Any] | None = None
    model_calls: int = 1
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    fast_path: bool | None = None
    error: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_per_sample(self, sample_id: str) -> dict[str, Any]:
        """Render this GuardOutput as a log_schema v1 per_sample_outputs entry."""
        return {
            "sample_id": sample_id,
            "pred_label": self.pred_label,
            "pred_confidence": round(self.pred_confidence, 4),
            "rationale": self.rationale,
            "transcript": self.transcript,
            "disagreement_entropy": self.disagreement_entropy,
            "reputation_snapshot": self.reputation_snapshot,
            "model_calls": self.model_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "fast_path": self.fast_path,
            "error": self.error,
        }


@runtime_checkable
class GuardProtocol(Protocol):
    """All guards must expose this `judge(sample) -> GuardOutput` method."""

    baseline_name: str
    baseline_family: str

    def judge(self, sample: dict[str, Any]) -> GuardOutput:
        """Classify one data_schema v1 sample.

        Implementations must be deterministic at temperature=0 and must not
        mutate the input dict. They should also catch their own LM errors
        and surface them through GuardOutput.error rather than raising.
        """
        ...

    def config_snapshot(self) -> dict[str, Any]:
        """Return the `config` block (log_schema v1 §3) for this baseline."""
        ...
