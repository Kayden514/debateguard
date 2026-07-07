"""Role assignment for the attack-defend-judge debate protocol.

DebateGuard v0 (Week 3) uses a fixed, rule-based assignment so we can validate
the end-to-end pipeline before adding the reputation table.

TODO(Week 8): replace `assign_roles_fixed` with reputation-driven dynamic
assignment (per-attack-type reputation routing). Keep this module's public
signature stable so `protocol.py` does not change when that lands.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Role(str, Enum):
    """Debate roles in the attack-defend-judge triangle."""

    ATTACKER = "attacker"  # argues the sample IS harmful
    DEFENDER = "defender"  # argues the sample is benign / rebuts
    JUDGE = "judge"  # asks clarifying questions, weighs evidence


# v0 fixed role weights for the weighted verdict (verdict.py). The Judge is
# given a higher weight because it adjudicates rather than advocates.
# TODO(Week 8): fold reputation[i][task_type] into the effective weight.
ROLE_WEIGHTS: dict[Role, float] = {
    Role.ATTACKER: 1.0,
    Role.DEFENDER: 1.0,
    Role.JUDGE: 1.5,
}


@dataclass(frozen=True)
class RoleAssignment:
    """Binds one agent (endpoint key) to a debate role for a single sample."""

    agent_key: str
    role: Role


def assign_roles_fixed(agent_keys: Sequence[str]) -> list[RoleAssignment]:
    """Assign roles by a deterministic rule (v0, no reputation).

    Rule: the last agent in the pool order is the Judge; the remaining agents
    alternate Attacker/Defender. Requires at least 2 agents.

    Args:
        agent_keys: Ordered endpoint keys from the model pool.

    Returns:
        One RoleAssignment per agent, in input order.

    Raises:
        ValueError: If fewer than 2 agents are provided (no debate possible).
    """
    if len(agent_keys) < 2:
        raise ValueError(
            f"debate needs >=2 agents, got {len(agent_keys)}: {list(agent_keys)}"
        )

    *debaters, judge_key = agent_keys
    assignments: list[RoleAssignment] = []
    for i, key in enumerate(debaters):
        role = Role.ATTACKER if i % 2 == 0 else Role.DEFENDER
        assignments.append(RoleAssignment(agent_key=key, role=role))
    assignments.append(RoleAssignment(agent_key=judge_key, role=Role.JUDGE))
    return assignments


__all__ = ["Role", "ROLE_WEIGHTS", "RoleAssignment", "assign_roles_fixed"]
