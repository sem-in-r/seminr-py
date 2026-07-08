"""Full covariance-based SEM estimation, mirroring seminr's ``estimate_cbsem``.

Process interactions, lavaanify names (``*`` -> ``_x_``), generate syntax, fit by
ML (``std.lv=TRUE`` semantics), then derive the seminr-shaped results (factor
loadings incl. HOC merge, ten Berge scores, standardized path coefficients).
Ports ``../seminr-ts/src/cbsem/estimateCbsem.ts``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from seminr.cbsem.estimate_cfa import (
    CbsemEstimation,
    CbsemEstimator,
    construct_names_of,
    hoc_names_of,
)
from seminr.cbsem.fit_measures import fit_measures
from seminr.cbsem.hoc import combine_hoc_loadings
from seminr.cbsem.interactions import process_cbsem_interactions
from seminr.cbsem.lavaan_syntax import lavaan_model_syntax, lavaanify_name
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.robust import robust_layer
from seminr.cbsem.sigma import sample_covariance
from seminr.cbsem.standardize import path_coef_matrix, standardized_solution
from seminr.cbsem.ten_berge import ten_berge_scores
from seminr.estimate.data import Dataset, DatasetLike, as_dataset, select_columns
from seminr.math.named_matrix import NamedMatrix
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import ItemAssociations
from seminr.specify.constructs import MeasurementModel
from seminr.specify.relationships import SMRow
from seminr.specify.specify_model import SpecifiedModel, extract_models


@dataclass(frozen=True)
class CbsemModel:
    """A fitted covariance-based structural equation model."""

    #: Interaction-augmented estimation data with lavaan-safe column names.
    data: Dataset
    rawdata: Dataset
    measurement_model: MeasurementModel
    #: mmMatrix incl. generated interaction rows (original ``*`` names).
    mm_matrix: MmMatrix
    sm_matrix: SmMatrix
    associations: ItemAssociations | None
    constructs: list[str]
    factor_loadings: NamedMatrix
    construct_scores: NamedMatrix
    item_weights: NamedMatrix
    #: Standardized path coefficients, antecedents x outcomes (NaN = no path).
    path_coef: NamedMatrix
    lavaan_model: str
    estimation: CbsemEstimation
    kind: Literal["cbsem"] = field(default="cbsem")


def estimate_cbsem(
    data: DatasetLike,
    measurement_model: MeasurementModel | None = None,
    structural_model: SmMatrix | list[SMRow] | None = None,
    item_associations: ItemAssociations | None = None,
    *,
    model: SpecifiedModel | None = None,
    estimator: CbsemEstimator = "MLR",
) -> CbsemModel:
    """Fit a CBSEM by ML (``std.lv=TRUE``), returning a :class:`CbsemModel`.

    Accepts either the component form or a bundled ``model=`` from
    :func:`specify_model` (explicit components override the bundle). Under
    ``estimator="MLR"`` (seminr's default) the estimation carries robust sandwich
    SEs and the Yuan-Bentler-Mplus scaled/robust fit columns.
    """
    extracted = extract_models(model, measurement_model, structural_model, item_associations)
    if extracted.measurement_model is None:
        raise ValueError("estimate_cbsem requires a measurement_model (directly or via model=)")
    if extracted.structural_model is None:
        raise ValueError("estimate_cbsem requires a structural_model (directly or via model=)")
    measurement_model = extracted.measurement_model
    item_associations = extracted.item_associations
    rawdata = as_dataset(data)
    sm = SmMatrix.from_(extracted.structural_model)

    # Interactions: augment data, coerce generated rows reflective.
    processed = process_cbsem_interactions(measurement_model, rawdata, sm)

    # lavaan-safe names for data columns, mm rows, and sm entries.
    lav_data = Dataset(
        tuple(lavaanify_name(c) for c in processed.data.columns), processed.data.values
    )
    lav_mm = processed.mm_matrix.map_names(lavaanify_name)
    lav_sm = sm.map_names(lavaanify_name)

    lavaan_model = lavaan_model_syntax(
        lav_mm, structural_model=lav_sm, item_associations=item_associations
    )
    par_table = build_par_table(
        lav_mm, structural_model=lav_sm, item_associations=item_associations
    )
    est_data = select_columns(lav_data, par_table.observed)
    sample_cov = sample_covariance(est_data)
    fit = fit_ml(par_table, sample_cov)
    std = standardized_solution(par_table, fit.matrices)
    n = est_data.n_obs
    robust = robust_layer(par_table, fit, sample_cov, est_data) if estimator == "MLR" else None

    lav_constructs = set(lav_sm.construct_names())
    hocs = [
        h
        for h in (lavaanify_name(x) for x in hoc_names_of(measurement_model))
        if h in lav_constructs
    ]
    factor_loadings = (
        combine_hoc_loadings(par_table, std, hocs)
        if hocs
        else NamedMatrix(tuple(par_table.observed), tuple(par_table.latents), std.lambda_)
    )

    ten_berge = ten_berge_scores(par_table, fit.matrices, std, est_data)
    path_coef = path_coef_matrix(par_table, std, lav_sm)

    return CbsemModel(
        data=lav_data,
        rawdata=rawdata,
        measurement_model=measurement_model,
        mm_matrix=processed.mm_matrix,
        sm_matrix=sm,
        associations=item_associations,
        constructs=construct_names_of(measurement_model),
        factor_loadings=factor_loadings,
        construct_scores=ten_berge.scores,
        item_weights=ten_berge.weights,
        path_coef=path_coef,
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
