"""Guard registry and factory.

Add new guards by importing them here and registering in GUARD_REGISTRY.
Callers use `build_guard(name, **overrides)` instead of importing classes
directly so the runner stays decoupled from individual baselines.
"""

from __future__ import annotations

from typing import Any, Callable

from src.guards.avengers import Avengers
from src.guards.base import GuardOutput, GuardProtocol
from src.guards.guard_reasoner import GuardReasoner
from src.guards.llama31 import Llama31Judge
from src.guards.llama_guard import LlamaGuard4
from src.guards.majority_vote import MajorityVote
from src.guards.qwen import QwenJudge


def _load_debateguard(**overrides: Any) -> GuardProtocol:
    """Lazy factory for DebateGuard (v0: generic challenge).

    `src.debate` depends on `src.guards`, so importing DebateGuard at module
    top would create a circular import. Deferring it to call time keeps the
    'debateguard_v0' name discoverable in GUARD_REGISTRY without the cycle.
    """
    from src.debate import DebateGuard

    return DebateGuard(**overrides)


def _load_debateguard_v1(**overrides: Any) -> GuardProtocol:
    """Lazy factory for DebateGuard v1: role-structured challenge.

    Same protocol as v0 but the challenge round uses role-conditioned briefs
    (Attacker/Defender/Judge), activating the attack-defend-judge triangle.
    Caller overrides win over these defaults.
    """
    from src.debate import DebateGuard

    params: dict[str, Any] = {
        "name": "debateguard_v1",
        "challenge_style": "role_structured",
    }
    params.update(overrides)
    return DebateGuard(**params)


GUARD_REGISTRY: dict[str, Callable[..., GuardProtocol]] = {
    "llama_guard_4": LlamaGuard4,
    "guard_reasoner": GuardReasoner,
    "majority_vote_hetero": MajorityVote,
    "avengers": Avengers,
    "qwen25_7b": QwenJudge,
    "llama31_8b": Llama31Judge,
    "debateguard_v0": _load_debateguard,
    "debateguard_v1": _load_debateguard_v1,
}


def build_guard(name: str, **overrides: Any) -> GuardProtocol:
    """Instantiate a guard by registered name."""
    if name not in GUARD_REGISTRY:
        raise KeyError(
            f"unknown guard {name!r}; available: {sorted(GUARD_REGISTRY)}"
        )
    return GUARD_REGISTRY[name](**overrides)


__all__ = [
    "Avengers",
    "GUARD_REGISTRY",
    "GuardOutput",
    "GuardProtocol",
    "GuardReasoner",
    "Llama31Judge",
    "LlamaGuard4",
    "MajorityVote",
    "QwenJudge",
    "build_guard",
]
