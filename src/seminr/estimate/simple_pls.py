"""Core simplePLS estimation loop (seminr estimate_simplePLS.R:73-199).

Standardize the measured items, seed the outer weights with the 0/1 membership
mask, then iterate {scores -> standardize -> inner paths -> scores -> standardize
-> outer-mode update -> RMS-rescale weights} until the summed absolute weight
change drops below ``10**-stop_criterion`` (or ``max_it`` is reached). Post-loop:
loadings are the item/score covariances masked to own-construct cells, path
coefficients are per-endogenous OLS, and R-squared comes from the inverse of the
score-correlation submatrix.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from seminr.estimate.constants import DEFAULT_MAX_IT, DEFAULT_STOP_CRITERION
from seminr.estimate.data import Dataset, get_column, select_columns
from seminr.estimate.schemes import (
    InnerWeightsFn,
    OuterModeFn,
    construct_mode_fn,
    path_weighting,
)
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import inverse, ols
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix, is_interaction


@dataclass(frozen=True)
class SimplePlsModel:
    """Result record of :func:`simple_pls` (snake_case mirror of seminr's fields)."""

    mean_data: dict[str, float]
    sd_data: dict[str, float]
    sm_matrix: SmMatrix
    mm_matrix: MmMatrix
    constructs: list[str]
    mm_variables: list[str]
    outer_loadings: NamedMatrix
    outer_weights: NamedMatrix
    path_coef: NamedMatrix
    iterations: int
    weight_diff: float
    construct_scores: NamedMatrix
    r_squared: NamedMatrix
    inner_weights: InnerWeightsFn


def initial_outer_weights(
    mm_matrix: MmMatrix,
    mm_variables: Sequence[str],
    constructs: Sequence[str],
) -> NamedMatrix:
    """Items-by-constructs 0/1 membership matrix (the loadings mask)."""
    m = NamedMatrix.zeros(tuple(mm_variables), tuple(constructs))
    values = m.values.copy()
    for j, construct in enumerate(constructs):
        for item in mm_matrix.construct_items(construct):
            values[mm_variables.index(item), j] = 1.0
    return NamedMatrix(m.rows, m.cols, values)


def initial_paths_matrix(sm_matrix: SmMatrix, constructs: Sequence[str]) -> NamedMatrix:
    """Constructs-by-constructs 0/1 matrix with 1 at ``[source, target]``."""
    m = NamedMatrix.zeros(tuple(constructs), tuple(constructs))
    values = m.values.copy()
    for j, target in enumerate(constructs):
        for source in sm_matrix.construct_antecedents(target):
            values[constructs.index(source), j] = 1.0
    return NamedMatrix(m.rows, m.cols, values)


def _standardize_outer_weights(
    norm_values: npt.NDArray[np.float64], weights: NamedMatrix
) -> NamedMatrix:
    """Rescale each weight column by the RMS of its score, as R's ``scale(center=FALSE)``.

    Divides by ``sqrt(sum(score^2) / (n - 1))`` -- an n-1 root-mean-square, *not*
    the standard deviation (the scores are not re-centred here).
    """
    scores = norm_values @ weights.values
    n = scores.shape[0]
    rms = np.sqrt(np.sum(scores**2, axis=0) / (n - 1))
    return NamedMatrix(weights.rows, weights.cols, weights.values / rms)


def _calculate_loadings(
    weights_mask: NamedMatrix,
    norm_values: npt.NDArray[np.float64],
    score_values: npt.NDArray[np.float64],
) -> NamedMatrix:
    """``outer_loadings = cov(normData, scores)`` masked to own-construct cells."""
    covs = stats.col_cov(norm_values, score_values)
    return NamedMatrix(weights_mask.rows, weights_mask.cols, covs * weights_mask.values)


def adjust_interaction(
    constructs: Sequence[str],
    mm_matrix: MmMatrix,
    outer_loadings: NamedMatrix,
    scores: npt.NDArray[np.float64],
    obs_data: Dataset,
) -> npt.NDArray[np.float64]:
    """Scale interaction-construct scores by a loading-weighted mean of raw item SDs.

    Henseler & Chin (2010) variance adjustment (library.R:67-88). No interaction
    constructs exist in the composite slice, so this is a no-op there; the hook
    is kept for the interactions slice.
    """
    adjusted = scores.copy()
    for j, construct in enumerate(constructs):
        if not is_interaction(construct):
            continue
        adjustment = 0.0
        denom = 0.0
        for item in mm_matrix.construct_items(construct):
            loading = abs(outer_loadings.get(item, construct))
            adjustment += stats.sd(get_column(obs_data, item)) * loading
            denom += loading
        adjusted[:, j] *= adjustment / denom
    return adjusted


def estimate_path_coef(
    sm_matrix: SmMatrix,
    scores: Dataset,
    dependant: Sequence[str],
    paths_matrix: NamedMatrix,
) -> NamedMatrix:
    """OLS betas for each endogenous construct written into a copy of the paths matrix."""
    coef = NamedMatrix(paths_matrix.rows, paths_matrix.cols, paths_matrix.values.copy())
    for dv in dependant:
        antecedents = sm_matrix.construct_antecedents(dv)
        x = np.column_stack([get_column(scores, a) for a in antecedents])
        betas = ols(x, get_column(scores, dv))
        for k, iv in enumerate(antecedents):
            coef = coef.set(iv, dv, float(betas[k]))
    return coef


def metrics_insample(
    n_obs: int,
    sm_matrix: SmMatrix,
    dependant: Sequence[str],
    score_cors: NamedMatrix,
) -> NamedMatrix:
    """R-squared and adjusted R-squared per endogenous construct (evaluate_model.R:4-19)."""
    out = NamedMatrix.zeros(("Rsq", "AdjRsq"), tuple(dependant))
    for dv in dependant:
        involved = [*sm_matrix.construct_antecedents(dv), dv]
        idx = [score_cors.rows.index(c) for c in involved]
        sub = score_cors.values[np.ix_(idx, idx)]
        inv = inverse(sub)
        rsq = 1.0 - 1.0 / inv[-1, -1]
        p = len(involved) - 1
        adj = 1.0 - (1.0 - rsq) * (n_obs - 1) / (n_obs - p - 1)
        out = out.set("Rsq", dv, rsq).set("AdjRsq", dv, adj)
    return out


def _standardize_scores(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return stats.standardize(values).values


def simple_pls(
    obs_data: Dataset,
    sm_matrix: SmMatrix,
    mm_matrix: MmMatrix,
    *,
    inner_weights: InnerWeightsFn = path_weighting,
    max_it: int = DEFAULT_MAX_IT,
    stop_criterion: int = DEFAULT_STOP_CRITERION,
    measurement_mode_scheme: dict[str, OuterModeFn] | None = None,
) -> SimplePlsModel:
    """Estimate a composite PLS-SEM model on standardized data; see module docstring."""
    constructs = sm_matrix.construct_names()
    construct_set = set(constructs)
    mm_ordered = [c for c in mm_matrix.all_constructs() if c in construct_set]
    mm_variables = [item for c in mm_ordered for item in mm_matrix.construct_items(c)]

    mode_scheme: dict[str, OuterModeFn] = dict(measurement_mode_scheme or {})
    for c in constructs:
        mode_scheme.setdefault(c, construct_mode_fn(mm_matrix, c))

    subset = select_columns(obs_data, mm_variables)
    standardized = stats.standardize(subset.values, tuple(mm_variables))
    norm_data = Dataset(columns=tuple(mm_variables), values=standardized.values)
    mean_data = {v: float(standardized.means[j]) for j, v in enumerate(mm_variables)}
    sd_data = {v: float(standardized.sds[j]) for j, v in enumerate(mm_variables)}

    dependant = sm_matrix.all_endogenous()
    outer_weights = initial_outer_weights(mm_matrix, mm_variables, constructs)
    weights_mask = outer_weights
    paths_matrix = initial_paths_matrix(sm_matrix, constructs)

    n_obs = norm_data.values.shape[0]
    threshold = 10.0 ** (-stop_criterion)
    weight_diff = math.inf

    # seminr's fixed-count loop with an early break: run up to max_it+1 passes,
    # reporting the last completed iteration index (max_it when unconverged).
    iterations = 0
    while True:
        scores = _standardize_scores(norm_data.values @ outer_weights.values)
        inner = inner_weights(
            sm_matrix, Dataset(tuple(constructs), scores), dependant, paths_matrix
        )
        scores = _standardize_scores(scores @ inner.values)
        score_ds = Dataset(tuple(constructs), scores)

        last = outer_weights.values.copy()
        new_values = outer_weights.values.copy()
        for j, c in enumerate(constructs):
            weights = mode_scheme[c](mm_matrix, c, norm_data, score_ds)
            for item, w in zip(mm_matrix.construct_items(c), weights, strict=True):
                new_values[mm_variables.index(item), j] = w
        outer_weights = _standardize_outer_weights(
            norm_data.values, NamedMatrix(outer_weights.rows, outer_weights.cols, new_values)
        )

        weight_diff = float(np.sum(np.abs(outer_weights.values - last)))
        if weight_diff < threshold or iterations >= max_it:
            break
        iterations += 1

    final_scores = norm_data.values @ outer_weights.values

    # the pre-adjustment loadings pass only feeds adjust_interaction; both are
    # no-ops without interaction constructs (seminr e33fb49)
    if any(is_interaction(c) for c in constructs):
        pre_loadings = _calculate_loadings(weights_mask, norm_data.values, final_scores)
        final_scores = adjust_interaction(
            constructs, mm_matrix, pre_loadings, final_scores, obs_data
        )

    final_ds = Dataset(tuple(constructs), final_scores)
    outer_loadings = _calculate_loadings(weights_mask, norm_data.values, final_scores)
    path_coef = estimate_path_coef(sm_matrix, final_ds, dependant, paths_matrix)

    score_cors = NamedMatrix(
        tuple(constructs), tuple(constructs), stats.col_cor(final_scores, final_scores)
    )
    r_squared = metrics_insample(n_obs, sm_matrix, dependant, score_cors)

    row_names = tuple(str(i + 1) for i in range(final_scores.shape[0]))
    construct_scores = NamedMatrix(row_names, tuple(constructs), final_scores)

    return SimplePlsModel(
        mean_data=mean_data,
        sd_data=sd_data,
        sm_matrix=sm_matrix,
        mm_matrix=mm_matrix,
        constructs=constructs,
        mm_variables=mm_variables,
        outer_loadings=outer_loadings,
        outer_weights=outer_weights,
        path_coef=path_coef,
        iterations=iterations,
        weight_diff=weight_diff,
        construct_scores=construct_scores,
        r_squared=r_squared,
        inner_weights=inner_weights,
    )
