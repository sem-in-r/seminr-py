"""Column-named float64 data container and flexible intake (clean_data.R).

``Dataset`` is the internal observation-by-variable matrix used throughout
estimation: a float64 C-order ndarray paired with column-name tuples (NaN marks
a missing cell). ``as_dataset`` normalizes the accepted input shapes -- an
existing ``Dataset``, a pandas-like frame (duck-typed via ``.columns`` +
``.to_numpy()``), a mapping of column name to values, or a
``(columns, 2-D array)`` pair -- always forcing float64 to guard against silent
integer arrays from CSV parsing (Python pitfall 4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class Dataset:
    """Observations (rows) by named variables (columns), float64."""

    columns: tuple[str, ...]
    values: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != len(self.columns):
            raise ValueError(
                f"values shape {self.values.shape} does not match {len(self.columns)} column names"
            )

    @property
    def n_obs(self) -> int:
        return int(self.values.shape[0])


@runtime_checkable
class _FrameLike(Protocol):
    """Minimal pandas ``DataFrame`` surface used for duck-typed intake."""

    @property
    def columns(self) -> Sequence[str]: ...

    def to_numpy(self) -> npt.NDArray[np.generic]: ...


DatasetLike = (
    Dataset
    | _FrameLike
    | Mapping[str, Sequence[float]]
    | tuple[Sequence[str], Sequence[Sequence[float]]]
)


def as_dataset(data: DatasetLike) -> Dataset:
    """Coerce any accepted input into a :class:`Dataset` with float64 values."""
    if isinstance(data, Dataset):
        return data
    if isinstance(data, Mapping):
        columns = tuple(str(k) for k in data)
        cols = [np.asarray(v, dtype=np.float64) for v in data.values()]
        values = np.column_stack(cols) if cols else np.empty((0, 0), dtype=np.float64)
        return Dataset(columns=columns, values=np.ascontiguousarray(values, dtype=np.float64))
    if isinstance(data, tuple) and len(data) == 2 and not isinstance(data[0], str):
        names, matrix = data
        return Dataset(
            columns=tuple(str(n) for n in names),
            values=np.ascontiguousarray(np.asarray(matrix, dtype=np.float64)),
        )
    if isinstance(data, _FrameLike):
        return Dataset(
            columns=tuple(str(c) for c in data.columns),
            values=np.ascontiguousarray(data.to_numpy(), dtype=np.float64),
        )
    raise TypeError(f"Unsupported data input: {type(data)!r}")


def column_index(dataset: Dataset, name: str) -> int:
    """Position of a named column, as R's ``match()``. Raises on unknown names."""
    try:
        return dataset.columns.index(name)
    except ValueError:
        raise ValueError(f"Unknown column: {name}") from None


def get_column(dataset: Dataset, name: str) -> npt.NDArray[np.float64]:
    """Extract one column by name (a copy)."""
    return np.ascontiguousarray(dataset.values[:, column_index(dataset, name)])


def select_columns(dataset: Dataset, names: Sequence[str]) -> Dataset:
    """Subset (and reorder) columns by name, as seminr's data subsetting."""
    idx = [column_index(dataset, n) for n in names]
    return Dataset(
        columns=tuple(names),
        values=np.ascontiguousarray(dataset.values[:, idx]),
    )
