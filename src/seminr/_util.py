"""Small internal helpers shared across the package (no public API)."""

from __future__ import annotations

from collections.abc import Iterable


def unique(xs: Iterable[str]) -> list[str]:
    """Deduplicate preserving first-seen order, as R's ``unique()``."""
    return list(dict.fromkeys(xs))
