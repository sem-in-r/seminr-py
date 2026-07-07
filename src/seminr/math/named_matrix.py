"""Name-addressable matrix wrapper (mirrors R's ``dimnames``).

A :class:`NamedMatrix` pairs a 2-D float64 array with immutable row- and
column-name tuples. It is the value class every estimation result uses so cells
stay addressable by construct/indicator name. Instances are treated as
immutable: :meth:`set` returns a new matrix rather than mutating in place
(frozen dataclasses do not freeze the wrapped ndarray, so we never write through
``values`` after construction).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class NamedMatrix:
    """A 2-D float64 matrix with named rows and columns."""

    rows: tuple[str, ...]
    cols: tuple[str, ...]
    values: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.rows), len(self.cols)):
            raise ValueError(
                f"values shape {self.values.shape} does not match names "
                f"({len(self.rows)} rows, {len(self.cols)} cols)"
            )

    @classmethod
    def zeros(cls, rows: tuple[str, ...], cols: tuple[str, ...]) -> NamedMatrix:
        """Build an all-zero matrix of the given named shape."""
        return cls(rows, cols, np.zeros((len(rows), len(cols)), dtype=np.float64))

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.cols))

    def _row_index(self, row: str) -> int:
        try:
            return self.rows.index(row)
        except ValueError:
            raise KeyError(f"Unknown row name: {row}") from None

    def _col_index(self, col: str) -> int:
        try:
            return self.cols.index(col)
        except ValueError:
            raise KeyError(f"Unknown column name: {col}") from None

    def get(self, row: str, col: str) -> float:
        """Read the cell at ``(row, col)`` addressed by name."""
        return float(self.values[self._row_index(row), self._col_index(col)])

    def column(self, col: str) -> npt.NDArray[np.float64]:
        """Return the named column as a 1-D array (a copy)."""
        return np.ascontiguousarray(self.values[:, self._col_index(col)])

    def set(self, row: str, col: str, value: float) -> NamedMatrix:
        """Return a new matrix with ``(row, col)`` set to ``value`` (functional)."""
        i, j = self._row_index(row), self._col_index(col)
        updated = self.values.copy()
        updated[i, j] = value
        return NamedMatrix(self.rows, self.cols, updated)

    def select_rows(self, rows: tuple[str, ...]) -> NamedMatrix:
        """Return a new matrix with the named rows, in the given order (a copy)."""
        idx = [self._row_index(r) for r in rows]
        return NamedMatrix(rows, self.cols, np.ascontiguousarray(self.values[idx, :]))

    def matmul(self, other: NamedMatrix) -> NamedMatrix:
        """Matrix product, keeping ``self``'s rows and ``other``'s columns."""
        return NamedMatrix(self.rows, other.cols, self.values @ other.values)

    def transpose(self) -> NamedMatrix:
        """Transpose, swapping row and column names."""
        return NamedMatrix(self.cols, self.rows, self.values.T.copy())
