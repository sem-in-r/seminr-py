"""Outer (measurement) modes and inner weighting schemes (library.R:22-61, 132-188).

Each outer mode maps one construct's normalized item columns and current scores
to a weight vector; ``construct_mode_fn`` dispatches on the mmMatrix type code.
The inner schemes build the constructs-by-constructs path-weighting matrix from
the current construct-score correlations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from seminr.estimate.data import Dataset, get_column, select_columns
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import ols, solve
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix

#: One construct's outer weights from normalized data and current scores.
OuterModeFn = Callable[[MmMatrix, str, Dataset, Dataset], npt.NDArray[np.float64]]

#: The inner paths matrix from current construct scores.
InnerWeightsFn = Callable[[SmMatrix, Dataset, Sequence[str], NamedMatrix], NamedMatrix]


def mode_a(
    mm_matrix: MmMatrix, construct: str, norm_data: Dataset, construct_scores: Dataset
) -> npt.NDArray[np.float64]:
    """Mode A: covariance of each item with the construct score."""
    items = mm_matrix.construct_items(construct)
    item_values = select_columns(norm_data, items).values
    score = get_column(construct_scores, construct).reshape(-1, 1)
    return stats.col_cov(item_values, score).ravel()


def mode_b(
    mm_matrix: MmMatrix, construct: str, norm_data: Dataset, construct_scores: Dataset
) -> npt.NDArray[np.float64]:
    """Mode B: ``solve(cor(items), cor(items, score))``."""
    items = mm_matrix.construct_items(construct)
    item_values = select_columns(norm_data, items).values
    item_cors = stats.col_cor(item_values, item_values)
    score = get_column(construct_scores, construct).reshape(-1, 1)
    item_score_cors = stats.col_cor(item_values, score).ravel()
    return solve(item_cors, item_score_cors)


def unit_weights_fn(
    mm_matrix: MmMatrix, construct: str, norm_data: Dataset, construct_scores: Dataset
) -> npt.NDArray[np.float64]:
    """Unit weights: all ones."""
    return np.ones(len(mm_matrix.construct_items(construct)), dtype=np.float64)


def construct_mode_fn(mm_matrix: MmMatrix, construct: str) -> OuterModeFn:
    """Map a construct to its outer mode function, as seminr's ``construct_mode_fn``.

    Reflective (C) and mode-A families use :func:`mode_a`; B families use
    :func:`mode_b`; UNIT uses :func:`unit_weights_fn`.
    """
    if mm_matrix.is_mode_b(construct):
        return mode_b
    if mm_matrix.is_unit_weighted(construct):
        return unit_weights_fn
    return mode_a


def path_weighting(
    sm_matrix: SmMatrix,
    construct_scores: Dataset,
    dependant: Sequence[str],
    paths_matrix: NamedMatrix,
) -> NamedMatrix:
    """Path-weighting scheme: correlations on outgoing cells, OLS betas on incoming cells."""
    names = paths_matrix.rows
    cors = stats.col_cor(construct_scores.values, construct_scores.values)
    # cell [i, j] keeps the correlation when there is a path j -> i (t(paths) mask)
    inner = cors * paths_matrix.values.T
    result = NamedMatrix(names, names, np.ascontiguousarray(inner))
    for dv in dependant:
        antecedents = sm_matrix.construct_antecedents(dv)
        x = np.column_stack([get_column(construct_scores, a) for a in antecedents])
        betas = ols(x, get_column(construct_scores, dv))
        for k, iv in enumerate(antecedents):
            result = result.set(iv, dv, float(betas[k]))
    return result


def path_factorial(
    sm_matrix: SmMatrix,
    construct_scores: Dataset,
    dependant: Sequence[str],
    paths_matrix: NamedMatrix,
) -> NamedMatrix:
    """Factorial scheme: symmetric correlations masked by ``paths + t(paths)``."""
    names = paths_matrix.rows
    cors = stats.col_cor(construct_scores.values, construct_scores.values)
    mask = paths_matrix.values + paths_matrix.values.T
    return NamedMatrix(names, names, np.ascontiguousarray(cors * mask))
