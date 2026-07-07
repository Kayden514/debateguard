"""Attack registry for the adaptive-robustness line.

Mirrors src/guards/__init__.py: implementations are defined in their own modules
and registered here in a dict literal (no in-module decorator), which avoids the
import cycle between this package __init__ and the implementation modules.
"""
from __future__ import annotations

from typing import Any

from src.attacks.base import Attack, AttackAttempt, AttackResult, JudgeFn
from src.attacks.templates import TemplateRewriteAttack

ATTACK_REGISTRY: dict[str, type] = {
    "template_rewrite": TemplateRewriteAttack,
}


def AttackFactory(name: str, **kwargs: Any) -> Attack:
    """Construct a registered attack by name."""
    if name not in ATTACK_REGISTRY:
        raise KeyError(
            f"unknown attack {name!r}; available: {sorted(ATTACK_REGISTRY)}"
        )
    return ATTACK_REGISTRY[name](**kwargs)


__all__ = [
    "Attack",
    "AttackAttempt",
    "AttackResult",
    "AttackFactory",
    "ATTACK_REGISTRY",
    "JudgeFn",
    "TemplateRewriteAttack",
]
