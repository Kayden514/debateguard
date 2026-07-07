"""Re-export the canonical seed utility frozen in week_1/set_seeds.py.

Adding week_1/ to sys.path so the spec dir stays the single source of truth.
All runners and tests should import from `src.utils.seeds`, not week_1 directly,
to keep the import surface stable when week_1/ is later renamed.
"""

from __future__ import annotations

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
_CANDIDATES = [
    _HERE.parents[4] / "week_1",
    _HERE.parents[3] / "week_1",
    _HERE.parents[2] / "week_1",
]
for _candidate in _CANDIDATES:
    if (_candidate / "set_seeds.py").is_file():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
else:
    raise ImportError(
        f"set_seeds.py not found in any candidate week_1 location: {_CANDIDATES}"
    )

from set_seeds import (  # noqa: E402
    ALLOWED_SEEDS,
    SCHEMA_VERSION as SEEDS_SCHEMA_VERSION,
    assert_seed_in_allowed,
    set_seeds,
)

__all__ = [
    "ALLOWED_SEEDS",
    "SEEDS_SCHEMA_VERSION",
    "assert_seed_in_allowed",
    "set_seeds",
]
