"""PLS effect-size and structural reporting (evaluate_effects.R, compute_metrics.R).

f-squared (via model re-estimation), the paths report with R^2 rows, total
indirect effects, AIC/BIC information criteria, and Akaike weights.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from seminr.bootstrap import total_effects
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import solve
from seminr.model.sm_matrix import is_interaction

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def total_indirect_effects(path_coef: NamedMatrix) -> NamedMatrix:
    """Total effects minus direct effects."""
    total = total_effects(path_coef)
    return NamedMatrix(path_coef.rows, path_coef.cols, total.values - path_coef.values)


def f_squared(model: PlsModel, iv: str, dv: str) -> float:
    """Cohen's f-squared for one iv -> dv path (re-estimate without the path)."""
    from seminr.estimate.estimate_pls import estimate_pls

    if len(model.constructs) == 2:
        rsq = model.r_squared.get("Rsq", dv)
        return rsq / (1 - rsq)
    without_sm = model.sm_matrix.remove_path(iv, dv)
    with_r2 = model.r_squared.get("Rsq", dv)
    without_r2 = 0.0
    if without_sm.construct_antecedents(dv):
        without_model = estimate_pls(
            model.rawdata,
            model.measurement_model,
            without_sm,
            inner_weights=model.inner_weights,
            missing=model.missing,
            missing_value=model.settings.missing_value,
            max_it=model.settings.max_it,
            stop_criterion=model.settings.stop_criterion,
        )
        without_r2 = without_model.r_squared.get("Rsq", dv)
    return (with_r2 - without_r2) / (1 - with_r2)


def model_fsquares(model: PlsModel) -> NamedMatrix:
    """f-squared for every exogenous x endogenous pair, path_coef-shaped.

    Components of an interaction targeting a dv get NaN for that dv (omitting them
    would make estimation fail).
    """
    sm = model.sm_matrix
    out = NamedMatrix(model.path_coef.rows, model.path_coef.cols, model.path_coef.values.copy())
    for dv in sm.all_endogenous():
        interactions = [c for c in sm.construct_antecedents(dv) if is_interaction(c)]
        int_components = {part for name in interactions for part in name.split("*")}
        for iv in sm.all_exogenous():
            if iv in int_components:
                continue
            out = out.set(iv, dv, f_squared(model, iv, dv))
        for component in int_components:
            out = out.set(component, dv, math.nan)
    return out


def report_paths(model: PlsModel) -> NamedMatrix:
    """Paths report: R^2 and AdjR^2 rows above the nonzero path coefficients (NaN elsewhere)."""
    sm = model.sm_matrix
    endogenous = sm.all_endogenous()
    exogenous = sm.all_exogenous()
    rows = ("R^2", "AdjR^2", *exogenous)
    out = NamedMatrix(
        rows, tuple(endogenous), np.full((len(rows), len(endogenous)), np.nan, dtype=np.float64)
    )
    for dv in endogenous:
        out = out.set("R^2", dv, model.r_squared.get("Rsq", dv))
        out = out.set("AdjR^2", dv, model.r_squared.get("AdjRsq", dv))
        for iv in exogenous:
            coef = model.path_coef.get(iv, dv)
            if coef != 0:
                out = out.set(iv, dv, coef)
    return out


def _cor_rsq(cor: NamedMatrix, dv: str, ivs: Sequence[str]) -> float:
    """R-squared of a dv from a correlation matrix: d' inv(R_iv) d."""
    sub = [[cor.get(a, b) for b in ivs] for a in ivs]
    d = np.array([cor.get(a, dv) for a in ivs], dtype=np.float64)
    beta = solve(sub, d)
    return float(d @ beta)


def it_criteria(model: PlsModel) -> NamedMatrix:
    """AIC and BIC per endogenous construct from construct-score regressions."""
    scores = model.construct_scores
    cor = NamedMatrix(scores.cols, scores.cols, stats.col_cor(scores.values, scores.values))
    n = scores.values.shape[0]
    endogenous = model.sm_matrix.all_endogenous()
    out = NamedMatrix.zeros(("AIC", "BIC"), tuple(endogenous))
    values = out.values.copy()
    for j, dv in enumerate(endogenous):
        antecedents = model.sm_matrix.construct_antecedents(dv)
        pk = len(antecedents)
        rsq = _cor_rsq(cor, dv, antecedents)
        variance = stats.sd(scores.column(dv)) ** 2
        log_mse = n * math.log(((1 - rsq) * variance * (n - 1)) / n)
        values[0, j] = 2 * (pk + 1) + log_mse
        values[1, j] = log_mse + (pk + 1) * math.log(n)
    return NamedMatrix(out.rows, out.cols, values)


def compute_itcriteria_weights(it_criteria_values: Sequence[float]) -> list[float]:
    """Akaike weights over IT-criterion values (compute_metrics.R:102-107).

    Deliberate deviation (mirrors seminr-ts): seminr's ``min()`` is poisoned by any
    NA (its ``na.rm = TRUE`` only guards the sum); here NaN entries are skipped in
    both the minimum and the sum, so a NaN entry yields a NaN weight without
    corrupting the others.
    """
    finite = [v for v in it_criteria_values if not math.isnan(v)]
    minimum = min(finite)
    rel_likelihoods = [math.exp(-0.5 * (v - minimum)) for v in it_criteria_values]
    total = sum(r for r in rel_likelihoods if not math.isnan(r))
    return [r / total for r in rel_likelihoods]
