"""Load the R-generated golden fixtures and compare matrices at parity tolerances.

This is the Python counterpart of ``../seminr-ts/tests/helpers/fixtures.ts`` plus
``../seminr-ts/tests/cbsem/helpers.ts``. The loader decodes the row-major
``{rows, cols, values}`` matrices (re-boxing jsonlite's ``auto_unbox`` collapse
of length-1 vectors, mapping R ``NA`` -> ``NaN``, converting 1-based R index
matrices to 0-based). The comparators implement the tiered tolerances from the
plan's tolerance table.

The loader returns the real ``seminr.math.NamedMatrix`` value class (Slice 2
swapped this over from the earlier local ``FixtureMatrix`` stand-in).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from seminr.math import NamedMatrix

if TYPE_CHECKING:
    from seminr.estimate.data import Dataset

# --- Tolerance constants (plan "Canonical fixture models and tolerances") ---

PLS_TOL = 1e-5
"""All PLS quantities (M1-M12): per-cell absolute tolerance."""

CBSEM_POINT_TOL = 1e-5
"""CBSEM point estimates: mean-relative-difference tolerance per matrix."""

CBSEM_ABS_CAP = 5e-5
"""CBSEM point estimates: per-cell absolute cap flagging localized blowups."""

RIDGE_TOL = 5e-5
"""CBSEM ridge matrices (C3 beta/psi/std-beta/pathCoef): mean-relative tolerance."""

SE_TOL = 1e-4
"""CBSEM standard/robust SEs: relative tolerance."""

RIDGE_SE_TOL = 5e-4
"""CBSEM C3 ridge standard/robust SEs: relative tolerance."""

FIT_TOL = 2e-4
"""CBSEM fit measures (C3): relative tolerance."""

# --- Paths ------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
EXPECTED_DIR = FIXTURES_DIR / "expected"
DATA_DIR = FIXTURES_DIR / "data"


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _cell(x: object) -> float:
    """R ``NA`` arrives as the string ``"NA"`` or JSON ``null`` (Python ``None``)."""
    if x is None or x == "NA":
        return math.nan
    return float(x)  # type: ignore[arg-type]


def _rebox(node: dict[str, Any]) -> tuple[list[str], list[str], list[list[Any]]]:
    """Undo jsonlite ``auto_unbox``: re-inflate scalar names and collapsed vectors.

    A length-1 vector becomes a bare scalar, so a single-row / single-column
    matrix loses a dimension. Mirrors seminr-ts' ``normalizeMatrices``.
    """
    rows = node["rows"]
    cols = node["cols"]
    values = node["values"]
    if len(values) > 0 and _is_number(values[0]):
        # Whole matrix collapsed to a flat vector: one scalar per row (k x 1).
        values_2d = [[v] for v in values]
    else:
        values_2d = [[row] if _is_number(row) else list(row) for row in values]
    # R matrices without dimnames (e.g. observation-indexed score heads) serialize
    # ``rows``/``cols`` as null; synthesize positional labels of the right count.
    n_cols = len(values_2d[0]) if values_2d else 0
    cols_list = (
        [cols]
        if isinstance(cols, str)
        else list(cols)
        if cols is not None
        else [str(j) for j in range(n_cols)]
    )
    rows_list = (
        [rows]
        if isinstance(rows, str)
        else list(rows)
        if rows is not None
        else [str(i) for i in range(len(values_2d))]
    )
    return rows_list, cols_list, values_2d


def to_matrix(node: dict[str, Any]) -> NamedMatrix:
    """Decode a ``{rows, cols, values}`` fixture node into a ``NamedMatrix``."""
    rows, cols, values = _rebox(node)
    if values:
        arr = np.array([[_cell(c) for c in row] for row in values], dtype=np.float64)
    else:
        arr = np.empty((0, len(cols)), dtype=np.float64)
    if arr.shape != (len(rows), len(cols)):
        raise ValueError(
            f"decoded matrix shape {arr.shape} does not match names "
            f"({len(rows)} rows, {len(cols)} cols)"
        )
    return NamedMatrix(tuple(rows), tuple(cols), arr)


def to_index_matrix(node: list[list[int]]) -> npt.NDArray[np.intp]:
    """Convert a 1-based R resample-index matrix (list of lists) to 0-based."""
    arr = np.array(node, dtype=np.intp)
    return arr - 1


def load_fixture(name: str) -> dict[str, Any]:
    """Parse ``tests/fixtures/expected/<name>.json`` (raw; matrices decoded on demand)."""
    text = (EXPECTED_DIR / f"{name}.json").read_text()
    result: dict[str, Any] = json.loads(text)
    return result


def load_mobi() -> Dataset:
    """Load the bundled ``mobi`` dataset (250x24) as a :class:`Dataset`.

    The import is deferred so tests that never touch estimation are unaffected
    by the estimate package's availability.
    """
    from seminr.estimate.data import Dataset

    with (DATA_DIR / "mobi.csv").open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        values = np.array([[float(v) for v in row] for row in reader], dtype=np.float64)
    return Dataset(columns=tuple(header), values=values)


def _as_values(actual: NamedMatrix | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    if isinstance(actual, NamedMatrix):
        return actual.values
    return np.asarray(actual, dtype=np.float64)


def _is_missing(x: float | str | None) -> bool:
    return x is None or x == "NA" or (isinstance(x, float) and math.isnan(x))


# --- Comparators ------------------------------------------------------------


def expect_testthat_equal(
    actual: NamedMatrix | npt.NDArray[np.float64],
    expected: NamedMatrix,
    tol: float = CBSEM_POINT_TOL,
    abs_cap: float = CBSEM_ABS_CAP,
    label: str = "",
) -> None:
    """testthat-style comparison: mean relative difference plus a per-cell cap.

    ``sum(|a-b|)/sum(|b|) < tol`` (seminr's own ``expect_equal`` semantics) with
    a per-cell absolute cap flagging localized blowups. lavaan's nlminb stops
    ~1.5e-5 from the exact optimum, so exact per-cell 1e-5 agreement against
    lavaan output is unattainable by construction. Ported from
    ``../seminr-ts/tests/cbsem/helpers.ts``. Fixture ``NA`` cells require ``NaN``.
    """
    a = _as_values(actual)
    e = expected.values
    if a.shape != e.shape:
        raise AssertionError(f"{label}: shape {a.shape} != expected {e.shape}")
    sum_abs_diff = 0.0
    sum_abs_ref = 0.0
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            ref = e[i, j]
            got = a[i, j]
            if math.isnan(ref):
                if not math.isnan(got):
                    raise AssertionError(
                        f"{label}[{expected.rows[i]}, {expected.cols[j]}]: got {got}, expected NA"
                    )
                continue
            if abs(got - ref) > abs_cap:
                raise AssertionError(
                    f"{label}[{expected.rows[i]}, {expected.cols[j]}]: |{got} - {ref}| > {abs_cap}"
                )
            sum_abs_diff += abs(got - ref)
            sum_abs_ref += abs(ref)
    mean_rel = sum_abs_diff if sum_abs_ref == 0 else sum_abs_diff / sum_abs_ref
    if not mean_rel < tol:
        raise AssertionError(f"{label}: mean relative difference {mean_rel} >= {tol}")


def expect_matrix_close(
    actual: NamedMatrix | npt.NDArray[np.float64],
    expected: NamedMatrix,
    tolerance: float,
    label: str = "",
) -> None:
    """Assert every cell matches within an absolute ``tolerance`` (no NA handling)."""
    a = _as_values(actual)
    e = expected.values
    if a.shape != e.shape:
        raise AssertionError(f"{label}: shape {a.shape} != expected {e.shape}")
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            if abs(a[i, j] - e[i, j]) > tolerance:
                raise AssertionError(
                    f"{label}[{expected.rows[i]}, {expected.cols[j]}]: "
                    f"got {a[i, j]}, expected {e[i, j]} (|diff| > {tolerance})"
                )


def expect_matrix_close_na(
    actual: NamedMatrix | npt.NDArray[np.float64],
    expected: NamedMatrix,
    tolerance: float,
    label: str = "",
) -> None:
    """Like :func:`expect_matrix_close` but fixture ``NaN`` <-> actual ``NaN``."""
    a = _as_values(actual)
    e = expected.values
    if a.shape != e.shape:
        raise AssertionError(f"{label}: shape {a.shape} != expected {e.shape}")
    for i in range(e.shape[0]):
        for j in range(e.shape[1]):
            got = a[i, j]
            ref = e[i, j]
            cell = f"{label}[{expected.rows[i]}, {expected.cols[j]}]"
            if math.isnan(ref):
                if not math.isnan(got):
                    raise AssertionError(f"{cell}: got {got}, expected NA")
            elif math.isnan(got) or abs(got - ref) > tolerance:
                raise AssertionError(f"{cell}: got {got}, expected {ref} (|diff| > {tolerance})")


def expect_record_close(
    actual: dict[str, dict[str, float]],
    expected: dict[str, dict[str, float | None]],
    tolerance: float,
    label: str = "",
) -> None:
    """Assert a nested record (e.g. VIF lists) matches: same keys/order, NA <-> NaN."""
    if list(actual.keys()) != list(expected.keys()):
        raise AssertionError(
            f"{label}: group keys {list(actual.keys())} != {list(expected.keys())}"
        )
    for group, entries in expected.items():
        if list(actual[group].keys()) != list(entries.keys()):
            raise AssertionError(f"{label}[{group}]: inner keys differ")
        for key, ref in entries.items():
            got = actual[group][key]
            cell = f"{label}[{group}][{key}]"
            if _is_missing(ref):
                if not math.isnan(got):
                    raise AssertionError(f"{cell}: got {got}, expected NA")
            elif math.isnan(got) or abs(got - float(ref)) > tolerance:  # type: ignore[arg-type]
                raise AssertionError(f"{cell}: got {got}, expected {ref} (|diff| > {tolerance})")
