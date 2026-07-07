"""Measurement-model matrix value type and accessors (helpers-mmMatrix.R).

``MmMatrix`` is an immutable value class over ``[construct, measurement, type]``
rows. All reads go through seminr-named accessors; transforms return new
instances. ``from_``/``from_rows``/``to_rows`` are the escape hatches for
serialization, worker boundaries, and fixture comparisons.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from seminr._util import unique
from seminr.specify.constructs import (
    ConstructType,
    MeasurementModel,
    construct_specs,
)


@dataclass(frozen=True)
class MMRow:
    """A single measurement-model row."""

    construct: str
    measurement: str
    type: ConstructType


@dataclass(frozen=True)
class MmMatrix:
    """Immutable measurement-model matrix; see module docstring."""

    rows: tuple[MMRow, ...]

    @classmethod
    def from_measurement_model(cls, mm: MeasurementModel) -> MmMatrix:
        """Flatten construct specs into rows, as ``mm2matrix()`` (interactions excluded)."""
        rows: list[MMRow] = []
        for entry in construct_specs(mm):
            for item in entry.items:
                rows.append(MMRow(construct=entry.name, measurement=item, type=entry.type))
        return cls(tuple(rows))

    @classmethod
    def from_rows(cls, rows: Sequence[MMRow]) -> MmMatrix:
        return cls(tuple(rows))

    @classmethod
    def from_(cls, x: MmMatrix | Sequence[MMRow]) -> MmMatrix:
        """Normalize plain rows or an existing instance to an instance."""
        return x if isinstance(x, MmMatrix) else cls.from_rows(x)

    def to_rows(self) -> list[MMRow]:
        return list(self.rows)

    # --- transforms (return new instances) ---------------------------------

    def append_rows(self, rows: Sequence[MMRow]) -> MmMatrix:
        """Append rows, as seminr's ``append_mm_rows()``."""
        return MmMatrix((*self.rows, *rows))

    def rows_for_items(self, items: Sequence[str]) -> MmMatrix:
        """Rows whose measurement is among ``items``, as ``mmMatrix_for_items()``."""
        wanted = set(items)
        return MmMatrix(tuple(r for r in self.rows if r.measurement in wanted))

    def map_names(self, fn: Callable[[str], str]) -> MmMatrix:
        """Rename construct and measurement fields (e.g. lavaanify ``*`` -> ``_x_``)."""
        return MmMatrix(
            tuple(
                MMRow(construct=fn(r.construct), measurement=fn(r.measurement), type=r.type)
                for r in self.rows
            )
        )

    # --- per-construct accessors -------------------------------------------

    def construct_items(self, construct: str) -> list[str]:
        return [r.measurement for r in self.rows if r.construct == construct]

    def construct_mode(self, construct: str) -> ConstructType:
        for r in self.rows:
            if r.construct == construct:
                return r.type
        raise ValueError(f"Unknown construct: {construct}")

    def construct_of_item(self, item: str) -> str | None:
        """Reverse lookup: the construct that owns an item."""
        for r in self.rows:
            if r.measurement == item:
                return r.construct
        return None

    def is_reflective(self, construct: str) -> bool:
        return self.construct_mode(construct) == "C"

    def is_mode_a(self, construct: str) -> bool:
        """Mode A weighting family: A or HOCA."""
        return self.construct_mode(construct) in ("A", "HOCA")

    def is_mode_b(self, construct: str) -> bool:
        """Mode B weighting family: B or HOCB."""
        return self.construct_mode(construct) in ("B", "HOCB")

    def is_unit_weighted(self, construct: str) -> bool:
        return self.construct_mode(construct) == "UNIT"

    def is_hoc(self, construct: str) -> bool:
        return self.construct_mode(construct) in ("HOCA", "HOCB")

    def is_single_item(self, construct: str) -> bool:
        return len(self.construct_items(construct)) == 1

    # --- listing accessors -------------------------------------------------

    def all_constructs(self) -> list[str]:
        return unique([r.construct for r in self.rows])

    def all_constructs_of_mode(self, mode: ConstructType) -> list[str]:
        return unique([r.construct for r in self.rows if r.type == mode])

    def all_hoc(self) -> list[str]:
        return [*self.all_constructs_of_mode("HOCA"), *self.all_constructs_of_mode("HOCB")]

    def all_loc(self) -> list[str]:
        hoc = set(self.all_hoc())
        return [c for c in self.all_constructs() if c not in hoc]

    def all_items(self) -> list[str]:
        return unique([r.measurement for r in self.rows])


def measurement_model_items(mm: MeasurementModel) -> list[str]:
    """Unique measured (lower-order) item names, as seminr's ``all_LOC_items()``.

    Excludes higher-order composite dimension entries and interactions; used to
    subset data before estimation.
    """
    items: list[str] = []
    for entry in construct_specs(mm):
        if entry.type in ("HOCA", "HOCB") or entry.method == "two_stage":
            continue
        items.extend(entry.items)
    return unique(items)
