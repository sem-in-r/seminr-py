"""Statistical primitives pinned to R semantics (n-1 denominators, type-7 quantiles).

This is the ONLY module allowed to call ``np.std``/``np.cov``/``np.corrcoef``
and friends: every R-convention numeric (sample SD, covariance/correlation with
the n-1 denominator, z-score standardization, type-7 quantiles) is funneled
through here so the conventions live in one place. See the port plan's
"Python-specific pitfalls": ``np.std``/``np.var`` default to ddof=0 and
``np.cov``/``np.corrcoef`` default to ``rowvar=True`` -- both are overridden here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def _as_1d(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64).ravel()


def _as_2d(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


def mean(x: npt.ArrayLike) -> float:
    """Arithmetic mean."""
    return float(np.mean(_as_1d(x)))


def sd(x: npt.ArrayLike) -> float:
    """Sample standard deviation (n-1 denominator), as R's ``sd()``."""
    return float(np.std(_as_1d(x), ddof=1))


@dataclass(frozen=True)
class Standardized:
    """Result of :func:`standardize`: z-scored values plus the column means/sds."""

    values: npt.NDArray[np.float64]
    means: npt.NDArray[np.float64]
    sds: npt.NDArray[np.float64]


def standardize(values: npt.ArrayLike, col_names: tuple[str, ...] | None = None) -> Standardized:
    """Z-score each column (sample SD), as seminr's ``standardize_safely``.

    Returns the standardized matrix along with the column means and sds used, so
    callers can un-standardize later (e.g. PLSpredict). Raises on any
    zero-variance column, naming it when ``col_names`` is given.
    """
    data = _as_2d(values)
    means = np.mean(data, axis=0)
    sds = np.std(data, axis=0, ddof=1)
    zero = np.flatnonzero(sds == 0)
    if zero.size:
        j = int(zero[0])
        name = col_names[j] if col_names is not None else f"column {j}"
        raise ValueError(f"Cannot standardize: zero variance in {name}")
    return Standardized(values=(data - means) / sds, means=means, sds=sds)


def cov(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Sample covariance (n-1 denominator), as R's ``cov(x, y)``."""
    return float(np.cov(_as_1d(x), _as_1d(y), ddof=1)[0, 1])


def cor(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Pearson correlation, as R's ``cor(x, y)``."""
    return float(np.corrcoef(_as_1d(x), _as_1d(y))[0, 1])


def col_cov(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Column-wise cross-covariance matrix (n-1), as R's ``cov(a, b)``.

    Result cell ``[i, j]`` is ``cov(a[:, i], b[:, j])``; shape is
    ``(a.ncol, b.ncol)``.
    """
    am = _as_2d(a)
    bm = _as_2d(b)
    n = am.shape[0]
    ac = am - np.mean(am, axis=0)
    bc = bm - np.mean(bm, axis=0)
    return np.asarray((ac.T @ bc) / (n - 1), dtype=np.float64)


def col_cor(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Column-wise cross-correlation matrix, as R's ``cor(a, b)``."""
    am = _as_2d(a)
    bm = _as_2d(b)
    covariance = col_cov(am, bm)
    sa = np.std(am, axis=0, ddof=1)
    sb = np.std(bm, axis=0, ddof=1)
    return np.asarray(covariance / np.outer(sa, sb), dtype=np.float64)


def quantile(x: npt.ArrayLike, p: float) -> float:
    """Quantile using R's default type-7 interpolation (== numpy ``method="linear"``)."""
    return float(np.quantile(_as_1d(x), p, method="linear"))
