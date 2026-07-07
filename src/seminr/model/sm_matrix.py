"""Structural-model matrix value type and accessors (helpers-smMatrix.R).

``SmMatrix`` is an immutable value class over ``source -> target`` rows. All
reads go through seminr-named accessors; transforms return new instances.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from seminr._util import unique
from seminr.specify.relationships import SMRow


def is_interaction(construct_name: str) -> bool:
    """A construct name denotes an interaction when it contains ``*``."""
    return "*" in construct_name


@dataclass(frozen=True)
class SmMatrix:
    """Immutable structural-model matrix; see module docstring."""

    rows: tuple[SMRow, ...]

    @classmethod
    def from_rows(cls, rows: Sequence[SMRow]) -> SmMatrix:
        return cls(tuple(rows))

    @classmethod
    def from_(cls, x: SmMatrix | Sequence[SMRow]) -> SmMatrix:
        """Normalize plain rows or an existing instance to an instance."""
        return x if isinstance(x, SmMatrix) else cls.from_rows(x)

    def to_rows(self) -> list[SMRow]:
        return list(self.rows)

    def is_empty(self) -> bool:
        return len(self.rows) == 0

    # --- listing accessors -------------------------------------------------

    def all_endogenous(self) -> list[str]:
        """Unique targets."""
        return unique([r.target for r in self.rows])

    def all_exogenous(self) -> list[str]:
        """Unique sources."""
        return unique([r.source for r in self.rows])

    def only_exogenous(self) -> list[str]:
        """Sources that are never targets."""
        targets = {r.target for r in self.rows}
        return [c for c in self.all_exogenous() if c not in targets]

    def only_endogenous(self) -> list[str]:
        """Targets that are never sources."""
        sources = {r.source for r in self.rows}
        return [c for c in self.all_endogenous() if c not in sources]

    def construct_names(self) -> list[str]:
        """All construct names: unique sources then targets."""
        return unique([*(r.source for r in self.rows), *(r.target for r in self.rows)])

    def all_interactions(self) -> list[str]:
        """Interaction construct names appearing in the structural model."""
        return [c for c in self.construct_names() if is_interaction(c)]

    # --- per-construct accessors -------------------------------------------

    def construct_antecedents(self, outcome: str) -> list[str]:
        """Antecedent (source) names of a target, in path order."""
        return [r.source for r in self.rows if r.target == outcome]

    def construct_targets(self, source: str) -> list[str]:
        """Target names of a source, in path order."""
        return [r.target for r in self.rows if r.source == source]

    def has_path(self, source: str, target: str) -> bool:
        return any(r.source == source and r.target == target for r in self.rows)

    def has_interactions(self) -> bool:
        return any(is_interaction(c) for c in self.construct_names())

    # --- transforms (return new instances) ---------------------------------

    def remove_path(self, source: str, target: str) -> SmMatrix:
        """Remove a single ``source -> target`` path, as seminr's ``remove_path()``."""
        return SmMatrix(
            tuple(r for r in self.rows if not (r.source == source and r.target == target))
        )

    def remove_paths_to(self, targets: Sequence[str]) -> SmMatrix:
        return SmMatrix(tuple(r for r in self.rows if r.target not in targets))

    def remove_paths_from(self, sources: Sequence[str]) -> SmMatrix:
        return SmMatrix(tuple(r for r in self.rows if r.source not in sources))

    def append_paths(self, rows: Sequence[SMRow]) -> SmMatrix:
        return SmMatrix((*self.rows, *rows))

    def keep_paths_from(self, sources: Sequence[str]) -> SmMatrix:
        """Keep only paths whose source is among ``sources``, as ``keep_paths_from()``."""
        return SmMatrix(tuple(r for r in self.rows if r.source in sources))

    def map_names(self, fn: Callable[[str], str]) -> SmMatrix:
        """Rename sources and targets (e.g. lavaanify ``*`` -> ``_x_``)."""
        return SmMatrix(tuple(SMRow(source=fn(r.source), target=fn(r.target)) for r in self.rows))
