"""Linear solving wrappers: ``solve``, ``inverse``, and OLS.

Thin wrappers over ``numpy.linalg`` that re-raise NumPy's ``LinAlgError`` as a
``ValueError`` mentioning "singular", matching R's ``solve()`` behaviour and the
error contract the seminr inner regressions rely on.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def solve(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Solve ``A x = b`` for square ``A``, as R's ``solve()``. Raises if singular."""
    am = np.asarray(a, dtype=np.float64)
    bm = np.asarray(b, dtype=np.float64)
    try:
        return np.asarray(np.linalg.solve(am, bm), dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cannot solve: matrix is singular") from exc


def inverse(a: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Invert a square matrix. Raises if singular."""
    am = np.asarray(a, dtype=np.float64)
    try:
        return np.asarray(np.linalg.inv(am), dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cannot invert: matrix is singular") from exc


def ols(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """OLS coefficients ``solve(X'X, X'y)``, as seminr's inner regressions."""
    xm = np.asarray(x, dtype=np.float64)
    ym = np.asarray(y, dtype=np.float64)
    return solve(xm.T @ xm, xm.T @ ym)
