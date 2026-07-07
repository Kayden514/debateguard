"""DebateGuard attack-defend-judge protocol package.

Public API mirrors the layering: role assignment (roles), consensus verdict
(verdict), and the orchestrating guard (protocol). Import `DebateGuard` here so
the guard registry stays decoupled from internal module layout.
"""

from __future__ import annotations

from src.debate.protocol import DebateGuard
from src.debate.roles import ROLE_WEIGHTS, Role, RoleAssignment, assign_roles_fixed
from src.debate.verdict import (
    AgentVerdictInput,
    VerdictResult,
    label_disagreement_entropy,
    weighted_verdict,
)

__all__ = [
    "ROLE_WEIGHTS",
    "AgentVerdictInput",
    "DebateGuard",
    "Role",
    "RoleAssignment",
    "VerdictResult",
    "assign_roles_fixed",
    "label_disagreement_entropy",
    "weighted_verdict",
]
