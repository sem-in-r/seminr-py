"""Summary objects for CFA/CBSEM models, mirroring seminr's ``summary()`` shape.

Carries the fit-measure vector plus a curated quality table (a metric/scaled/
robust three-column layout; the scaled/robust columns are NaN until the MLR
robust layer lands in Slice 17), composite reliability (rhoC/AVE), loadings, the
standardized/parameter solution tables, and -- for CBSEM -- the R^2 + path
coefficients, antecedent VIFs, and construct correlations. Ports
``../seminr-ts/src/cbsem/{summary,summarize}.ts``.

``rho_c_ave`` and ``antecedent_vifs`` live in ``evaluate/_shared.py`` (the PLS
evaluation suite reuses them); they are re-exported here so ``cbsem`` consumers
import them from one place, per the plan's Slice 10 note.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from seminr.cbsem.estimate_cbsem import CbsemModel
from seminr.cbsem.estimate_cfa import CbsemEstimation, CfaModel
from seminr.cbsem.lavaan_syntax import lavaanify_name
from seminr.cbsem.sigma import Matrix
from seminr.cbsem.standard_errors import (
    SolutionRow,
    StandardizedRow,
    parameter_estimates_table,
    standardized_solution_table,
)
from seminr.evaluate._shared import antecedent_vifs, rho_c_ave
from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import SmMatrix

__all__ = [
    "CbsemSummary",
    "CfaSummary",
    "antecedent_vifs",
    "rho_c_ave",
    "summarize_cbsem",
    "summarize_cfa",
]

#: Curated fit metrics reported in the quality table, in display order.
_CURATED_FIT_METRICS = (
    "npar",
    "df",
    "chisq",
    "pvalue",
    "cfi",
    "tli",
    "rmsea",
    "rmsea.ci.lower",
    "rmsea.ci.upper",
    "srmr",
    "aic",
    "bic",
)


@dataclass(frozen=True)
class CfaSummary:
    """Summary of a :class:`~seminr.cbsem.estimate_cfa.CfaModel`."""

    #: Raw fit-measure vector (all ~21 measures, keyed by lavaan name).
    fit: dict[str, float]
    #: Curated fit table: rows = metrics, cols = (metric, scaled, robust).
    quality_fit: NamedMatrix
    reliability: NamedMatrix
    loadings: NamedMatrix
    #: Standardized-solution rows (est.std/se/z/p/ci) for all parameters.
    solution: list[StandardizedRow]
    estimates: list[SolutionRow]


@dataclass(frozen=True)
class CbsemSummary(CfaSummary):
    """Summary of a :class:`~seminr.cbsem.estimate_cbsem.CbsemModel`."""

    #: R^2 row + standardized coefficients (seminr keeps lavaanified row names).
    paths_coefficients: NamedMatrix
    #: Standardized rows; filter ``op == "~"`` for the structural paths.
    paths: list[StandardizedRow]
    antecedent_vifs: dict[str, dict[str, float]]
    construct_correlations: NamedMatrix


def _quality_fit_table(fit: dict[str, float]) -> NamedMatrix:
    """Curated metric/scaled/robust table; scaled/robust NaN absent a robust fit."""
    values = np.full((len(_CURATED_FIT_METRICS), 3), np.nan, dtype=np.float64)
    for i, metric in enumerate(_CURATED_FIT_METRICS):
        values[i, 0] = fit.get(metric, np.nan)
        values[i, 1] = fit.get(f"{metric}.scaled", np.nan)
        values[i, 2] = fit.get(f"{metric}.robust", np.nan)
    return NamedMatrix(_CURATED_FIT_METRICS, ("metric", "scaled", "robust"), values)


def _reliability_of(model: CfaModel | CbsemModel) -> NamedMatrix:
    """rhoC/AVE per declared construct (factor-loading columns are lavaanified)."""
    rel = rho_c_ave(model.factor_loadings, [lavaanify_name(c) for c in model.constructs])
    return NamedMatrix(tuple(model.constructs), rel.cols, rel.values)


def _robust_overrides(
    est: CbsemEstimation,
) -> tuple[npt.NDArray[np.float64] | None, Matrix | None]:
    """``(se_override, vcov_override)`` for the solution tables: robust under MLR, else ``None``."""
    robust = est.robust
    if robust is None:
        return None, None
    return robust.se, robust.vcov


def summarize_cfa(model: CfaModel) -> CfaSummary:
    """Summarize a CFA model.

    Under MLR the robust sandwich VCOV/SEs override the expected-information
    inference in both solution tables (``est.robust`` is ``None`` under ML).
    """
    est = model.estimation
    se_override, vcov_override = _robust_overrides(est)
    return CfaSummary(
        fit=est.fit_measures,
        quality_fit=_quality_fit_table(est.fit_measures),
        reliability=_reliability_of(model),
        loadings=model.factor_loadings,
        solution=standardized_solution_table(est.par_table, est.fit, est.n, vcov_override),
        estimates=parameter_estimates_table(est.par_table, est.fit, est.n, se_override),
    )


def _paths_coefficients(model: CbsemModel, lav_sm: SmMatrix) -> NamedMatrix:
    """R^2 row + standardized path coefficients (lavaanified names, as seminr)."""
    std = model.estimation.std
    assert std.beta is not None
    latents = model.estimation.par_table.latents
    antecedents = lav_sm.all_exogenous()
    outcomes = lav_sm.all_endogenous()
    values = np.full((1 + len(antecedents), len(outcomes)), np.nan, dtype=np.float64)
    for c, outcome in enumerate(outcomes):
        values[0, c] = std.r2.get(outcome, np.nan)
    for r, source in enumerate(antecedents):
        for c, target in enumerate(outcomes):
            if lav_sm.has_path(source, target):
                values[r + 1, c] = std.beta[latents.index(target), latents.index(source)]
    return NamedMatrix(("R^2", *antecedents), tuple(outcomes), values)


def summarize_cbsem(model: CbsemModel) -> CbsemSummary:
    """Summarize a CBSEM model.

    Under MLR the robust sandwich VCOV/SEs override the expected-information
    inference in both solution tables (``est.robust`` is ``None`` under ML).
    """
    est = model.estimation
    se_override, vcov_override = _robust_overrides(est)
    lav_sm = model.sm_matrix.map_names(lavaanify_name)
    latents = tuple(est.par_table.latents)
    cor_lv = NamedMatrix(latents, latents, est.std.cor_lv)
    solution = standardized_solution_table(est.par_table, est.fit, est.n, vcov_override)
    return CbsemSummary(
        fit=est.fit_measures,
        quality_fit=_quality_fit_table(est.fit_measures),
        reliability=_reliability_of(model),
        loadings=model.factor_loadings,
        solution=solution,
        estimates=parameter_estimates_table(est.par_table, est.fit, est.n, se_override),
        paths_coefficients=_paths_coefficients(model, lav_sm),
        paths=solution,
        antecedent_vifs=antecedent_vifs(lav_sm, cor_lv),
        construct_correlations=cor_lv,
    )
