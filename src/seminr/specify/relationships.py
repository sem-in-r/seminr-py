"""Structural-model specification DSL (specify_relationships.R).

Mirrors seminr's ``relationships()`` and ``paths()``. R's ``paths(from, to)``
becomes ``paths(from_, to)`` because ``from`` is a Python keyword; positional
calls are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SMRow:
    """A single directed structural path ``source -> target``."""

    source: str
    target: str


SMMatrix = list[SMRow]


def _as_seq(x: str | Sequence[str]) -> Sequence[str]:
    return [x] if isinstance(x, str) else x


def paths(from_: str | Sequence[str], to: str | Sequence[str]) -> list[SMRow]:
    """All ``source -> target`` combinations in R ``expand.grid`` order.

    The ``from`` vector varies fastest (outer loop over targets), matching
    seminr's ``paths()``.
    """
    sources = _as_seq(from_)
    targets = _as_seq(to)
    return [SMRow(source, target) for target in targets for source in sources]


def relationships(*path_groups: Sequence[SMRow]) -> SMMatrix:
    """Concatenate path groups into a structural model, as ``relationships()``."""
    return [row for group in path_groups for row in group]
