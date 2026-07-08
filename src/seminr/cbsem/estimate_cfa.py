"""Confirmatory factor analysis, mirroring seminr's ``estimate_cfa``.

The seminr model syntax resolves to the same ``MmMatrix`` the PLS routines use,
then the from-scratch ML estimator (lavaan-equivalent under ``std.lv=TRUE``) fits
it. Ports ``../seminr-ts/src/cbsem/estimateCfa.ts``.

Point estimates are identical under ``estimator="ML"`` and ``"MLR"`` (as in
lavaan); the estimator selects only the inference layer. ``"MLR"`` -- seminr's
default -- adds the robust layer (sandwich SEs + Yuan-Bentler-Mplus scaled/robust
fit); ``"ML"`` opts out to the standard expected-information inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from seminr.cbsem.fit_measures import fit_measures
from seminr.cbsem.hoc import combine_hoc_loadings
from seminr.cbsem.lavaan_syntax import lavaan_model_syntax
from seminr.cbsem.ml_fit import MlFitResult, fit_ml
from seminr.cbsem.partable import CbsemParTable, build_par_table
from seminr.cbsem.robust import RobustLayer, robust_layer
from seminr.cbsem.sigma import Matrix, sample_covariance
from seminr.cbsem.standardize import StandardizedSolution, standardized_solution
from seminr.cbsem.ten_berge import ten_berge_scores
from seminr.estimate.data import Dataset, DatasetLike, as_dataset, select_columns
from seminr.math.named_matrix import NamedMatrix
from seminr.model.mm_matrix import MmMatrix
from seminr.specify.associations import ItemAssociations
from seminr.specify.constructs import MeasurementModel, construct_specs
from seminr.specify.specify_model import SpecifiedModel, extract_models

CbsemEstimator = Literal["ML", "MLR"]
"""Inference layer selector: ``"ML"`` (standard) or ``"MLR"`` (robust, Slice 17)."""


@dataclass(frozen=True)
class CbsemEstimation:
    """Internal estimation details (replaces seminr's opaque ``lavaan_output``)."""

    par_table: CbsemParTable
    sample_cov: Matrix
    fit: MlFitResult
    std: StandardizedSolution
    n: int
    fit_measures: dict[str, float]
    #: Which inference layer was estimated.
    estimator: CbsemEstimator
    #: Robust sandwich + Yuan-Bentler-Mplus layer; present only under ``"MLR"``.
    robust: RobustLayer | None = None


@dataclass(frozen=True)
class CfaModel:
    """A fitted confirmatory factor-analysis model."""

    #: Estimation data (observed model variables).
    data: Dataset
    measurement_model: MeasurementModel
    mm_matrix: MmMatrix
    constructs: list[str]
    #: Standardized loadings; for HOC models, merged with second-order rows.
    factor_loadings: NamedMatrix
    #: Ten Berge factor scores (n x latents).
    construct_scores: NamedMatrix
    #: Ten Berge score weights (observed x latents).
    item_weights: NamedMatrix
    lavaan_model: str
    estimation: CbsemEstimation
    kind: Literal["cfa"] = field(default="cfa")


def construct_names_of(mm: MeasurementModel) -> list[str]:
    """Construct names as seminr's ``construct_names()``: interactions excluded."""
    return [entry.name for entry in construct_specs(mm)]


def hoc_names_of(mm: MeasurementModel) -> list[str]:
    """Names of the higher-order (``higher_reflective``) constructs."""
    return [entry.name for entry in construct_specs(mm) if entry.higher_order]


def estimate_cfa(
    data: DatasetLike,
    measurement_model: MeasurementModel | None = None,
    item_associations: ItemAssociations | None = None,
    *,
    model: SpecifiedModel | None = None,
    estimator: CbsemEstimator = "MLR",
) -> CfaModel:
    """Fit a CFA by ML (``std.lv=TRUE`` semantics), returning a :class:`CfaModel`.

    Accepts either the component form or a bundled ``model=`` from
    :func:`specify_model` (explicit components override the bundle). Under
    ``estimator="MLR"`` (seminr's default) the returned estimation carries the
    robust sandwich SEs and the Yuan-Bentler-Mplus scaled/robust fit columns.
    """
    extracted = extract_models(model, measurement_model, None, item_associations)
    if extracted.measurement_model is None:
        raise ValueError("estimate_cfa requires a measurement_model (directly or via model=)")
    measurement_model = extracted.measurement_model
    item_associations = extracted.item_associations
    dataset = as_dataset(data)
    mm_matrix = MmMatrix.from_measurement_model(measurement_model)
    lavaan_model = lavaan_model_syntax(mm_matrix, item_associations=item_associations)
    par_table = build_par_table(mm_matrix, item_associations=item_associations)
    est_data = select_columns(dataset, par_table.observed)
    sample_cov = sample_covariance(est_data)
    fit = fit_ml(par_table, sample_cov)
    std = standardized_solution(par_table, fit.matrices)
    n = est_data.n_obs
    robust = robust_layer(par_table, fit, sample_cov, est_data) if estimator == "MLR" else None

    hocs = hoc_names_of(measurement_model)
    factor_loadings = (
        combine_hoc_loadings(par_table, std, hocs)
        if hocs
        else NamedMatrix(tuple(par_table.observed), tuple(par_table.latents), std.lambda_)
    )
    ten_berge = ten_berge_scores(par_table, fit.matrices, std, est_data)

    return CfaModel(
        data=est_data,
        measurement_model=measurement_model,
        mm_matrix=mm_matrix,
        constructs=construct_names_of(measurement_model),
        factor_loadings=factor_loadings,
        construct_scores=ten_berge.scores,
        item_weights=ten_berge.weights,
        lavaan_model=lavaan_model,
        estimation=CbsemEstimation(
            par_table=par_table,
            sample_cov=sample_cov,
            fit=fit,
            std=std,
            n=n,
            fit_measures=fit_measures(par_table, sample_cov, fit, n, robust),
            estimator=estimator,
            robust=robust,
        ),
    )
