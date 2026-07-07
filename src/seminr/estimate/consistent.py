"""PLSc consistency correction for reflective constructs (feature_consistent.R:48-120).

rho_A per construct (Dijkstra & Henseler 2015; compute_metrics.R:78-94) is 1 for
mode-B, single-item, and interaction constructs and otherwise
``(w'w)^2 * (w'Sw) / (w'AAw)`` with ``S = cor(items)`` and ``AA = ww'`` both
diagonal-zeroed. PLSc then rescales the score correlations by
``sqrt(rho_i * rho_j)`` (unit diagonal), re-runs the per-endogenous OLS on the
adjusted correlations, recomputes R-squared from them, and rescales the
reflective loadings by ``sqrt(rho_i) / (w'w)``. ``model_consistent`` applies the
correction whenever any reflective ("C") construct is present, as seminr's
``model_consistent()``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from seminr.estimate.data import select_columns
from seminr.estimate.simple_pls import metrics_insample
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import solve
from seminr.model.sm_matrix import is_interaction

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def _construct_weight_vector(model: PlsModel, construct: str) -> list[float]:
    return [
        model.outer_weights.get(item, construct)
        for item in model.mm_matrix.construct_items(construct)
    ]


def rho_a(model: PlsModel, constructs: Sequence[str]) -> NamedMatrix:
    """rho_A reliability per construct; 1 for mode B, single-item, interactions."""
    rho = NamedMatrix.zeros(tuple(constructs), ("rhoA",))
    for construct in constructs:
        if (
            model.mm_matrix.is_mode_b(construct)
            or model.mm_matrix.is_single_item(construct)
            or is_interaction(construct)
        ):
            rho = rho.set(construct, "rhoA", 1.0)
            continue

        items = model.mm_matrix.construct_items(construct)
        w = _construct_weight_vector(model, construct)
        indicators = stats.standardize(
            select_columns(model.data, items).values, tuple(items)
        ).values
        s = stats.col_cov(indicators, indicators)

        # quadratic forms with zeroed diagonals
        wtw = 0.0
        w_s_w = 0.0
        w_aa_w = 0.0
        for i in range(len(w)):
            wtw += w[i] * w[i]
            for j in range(len(w)):
                if i == j:
                    continue
                w_s_w += w[i] * s[i][j] * w[j]
                w_aa_w += w[i] * (w[i] * w[j]) * w[j]
        rho = rho.set(construct, "rhoA", wtw * wtw * (w_s_w / w_aa_w))
    return rho


def plsc(model: PlsModel) -> PlsModel:
    """Apply the PLSc adjustment, as seminr's ``PLSc()``; returns an adjusted model."""
    constructs = model.constructs
    rho = rho_a(model, constructs)

    def rho_of(c: str) -> float:
        return 1.0 if is_interaction(c) else rho.get(c, "rhoA")

    score_cors = stats.col_cor(model.construct_scores.values, model.construct_scores.values)
    adj_cors = NamedMatrix.zeros(tuple(constructs), tuple(constructs))
    adj_values = adj_cors.values.copy()
    for i, ci in enumerate(constructs):
        for j, cj in enumerate(constructs):
            adjustment = 1.0 if i == j else math.sqrt(rho_of(ci) * rho_of(cj))
            adj_values[i, j] = score_cors[i, j] / adjustment
    adj_cors = NamedMatrix(adj_cors.rows, adj_cors.cols, adj_values)

    dependant = model.sm_matrix.all_endogenous()
    path_coef = model.path_coef
    for dv in dependant:
        exogenous = model.sm_matrix.construct_antecedents(dv)
        sub_cors = np.array([[adj_cors.get(a, b) for b in exogenous] for a in exogenous])
        rhs = np.array([adj_cors.get(a, dv) for a in exogenous])
        betas = solve(sub_cors, rhs)
        for k, iv in enumerate(exogenous):
            path_coef = path_coef.set(iv, dv, float(betas[k]))

    r_squared = metrics_insample(model.data.values.shape[0], model.sm_matrix, dependant, adj_cors)

    sm_constructs = set(constructs)
    reflectives = [c for c in model.mm_matrix.all_constructs_of_mode("C") if c in sm_constructs]
    outer_loadings = model.outer_loadings
    for construct in reflectives:
        items = model.mm_matrix.construct_items(construct)
        w = _construct_weight_vector(model, construct)
        wtw = sum(v * v for v in w)
        factor = math.sqrt(rho_of(construct)) / wtw
        for k, item in enumerate(items):
            outer_loadings = outer_loadings.set(item, construct, w[k] * factor)

    return replace(model, path_coef=path_coef, outer_loadings=outer_loadings, r_squared=r_squared)


def model_consistent(model: PlsModel) -> PlsModel:
    """Apply PLSc when the model has reflective ("C") constructs (``model_consistent()``)."""
    has_reflective = len(model.mm_matrix.all_constructs_of_mode("C")) > 0
    return plsc(model) if has_reflective else model
