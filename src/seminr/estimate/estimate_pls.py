"""estimate_pls orchestration (estimate_pls.R:103-206) and missing-data handling.

Convert missing markers to NaN, subset to the measured (lower-order) items,
apply the missing-data strategy (mean replacement by default, warning above 5%
per column), validate, run :func:`simple_pls`, attach the cleaned/raw data,
model specifications, and settings, then apply the PLSc consistency correction
when any reflective ("C") construct is present. Higher-order constructs and
interactions land in later slices; those hooks are noted inline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Literal

import numpy as np

from seminr.estimate.consistent import model_consistent
from seminr.estimate.constants import (
    DEFAULT_MAX_IT,
    DEFAULT_STOP_CRITERION,
    MISSING_WARNING_SHARE,
)
from seminr.estimate.data import Dataset, DatasetLike, as_dataset, select_columns
from seminr.estimate.higher_order import (
    combine_first_order_second_order_matrices,
    hoc_specs,
    prepare_higher_order_model,
)
from seminr.estimate.schemes import InnerWeightsFn, path_weighting
from seminr.estimate.simple_pls import SimplePlsModel, simple_pls
from seminr.model.mm_matrix import MmMatrix, measurement_model_items
from seminr.model.sm_matrix import SmMatrix
from seminr.model.validate import missing_data_report, validate_single_item_mode_b
from seminr.specify.constructs import MeasurementModel
from seminr.specify.interactions import (
    InteractionParams,
    InteractionSpec,
    process_interactions,
)
from seminr.specify.relationships import SMRow
from seminr.specify.specify_model import SpecifiedModel, extract_models


@dataclass(frozen=True)
class CleanedData:
    """Result of a missing-data strategy: the cleaned data and any warnings."""

    data: Dataset
    warnings: list[str]


#: A missing-data strategy maps a dataset to cleaned data plus warnings.
MissingDataStrategy = Callable[[Dataset], CleanedData]


def mean_replacement(data: Dataset) -> CleanedData:
    """Replace missing (NaN) cells with the column mean, as seminr's ``mean_replacement``.

    Warns when a column is more than 5% missing. Complete data is returned
    unchanged (the fast path bootstrap replications hit every resample).
    """
    if not bool(np.isnan(data.values).any()):
        return CleanedData(data, [])

    warnings: list[str] = []
    n = data.values.shape[0]
    values = data.values.copy()
    for j, name in enumerate(data.columns):
        col = values[:, j]
        mask = np.isnan(col)
        missing = int(mask.sum())
        if missing == 0:
            continue
        if missing / n > MISSING_WARNING_SHARE:
            warnings.append(
                f"{(missing / n) * 100:.1f}% of data missing for indicator {name}. "
                "Mean replacement may have reduced variability."
            )
        col[mask] = float(np.mean(col[~mask]))
    return CleanedData(Dataset(data.columns, values), warnings)


def na_omit(data: Dataset) -> CleanedData:
    """Drop rows with any missing (NaN) cell, as passing ``stats::na.omit`` to seminr."""
    keep = ~np.isnan(data.values).any(axis=1)
    return CleanedData(Dataset(data.columns, np.ascontiguousarray(data.values[keep])), [])


@dataclass(frozen=True)
class PlsSettings:
    """Estimation settings kept structured-clone safe for the worker bootstrap."""

    missing_value: float | None
    max_it: int
    stop_criterion: int


@dataclass(frozen=True)
class PlsModel(SimplePlsModel):
    """Estimated composite PLS-SEM model (extends the simplePLS result record)."""

    data: Dataset
    rawdata: Dataset
    measurement_model: MeasurementModel
    structural_model: SmMatrix
    settings: PlsSettings
    missing: MissingDataStrategy
    warnings: list[str]
    #: Per-interaction parameters (iv/moderator names, ortho coefficients), when present.
    interaction_params: dict[str, InteractionParams] | None = None
    #: First-stage model when the model contains higher-order constructs.
    first_stage_model: PlsModel | None = None
    #: True when the model contains higher-order constructs.
    hoc: bool = False
    kind: Literal["pls"] = "pls"


def _replace_missing_markers(data: Dataset, missing_value: float | None) -> Dataset:
    if missing_value is None:
        return data
    values = data.values.copy()
    values[values == missing_value] = np.nan
    return Dataset(data.columns, values)


def estimate_pls(
    data: DatasetLike,
    measurement_model: MeasurementModel | None = None,
    structural_model: SmMatrix | list[SMRow] | None = None,
    *,
    model: SpecifiedModel | None = None,
    inner_weights: InnerWeightsFn = path_weighting,
    missing: MissingDataStrategy = mean_replacement,
    missing_value: float | None = None,
    max_it: int = DEFAULT_MAX_IT,
    stop_criterion: int = DEFAULT_STOP_CRITERION,
) -> PlsModel:
    """Estimate a PLS-SEM model, as seminr's ``estimate_pls()``.

    Accepts either the component form (``measurement_model``, ``structural_model``)
    or a bundled ``model=`` from :func:`specify_model`; explicit components override
    the bundle (extract_models).
    """
    extracted = extract_models(model, measurement_model, structural_model)
    if extracted.measurement_model is None:
        raise ValueError("estimate_pls requires a measurement_model (directly or via model=)")
    if extracted.structural_model is None:
        raise ValueError("estimate_pls requires a structural_model (directly or via model=)")
    measurement_model = extracted.measurement_model
    dataset = as_dataset(data)
    sm = SmMatrix.from_(extracted.structural_model)

    warnings: list[str] = []
    rawdata = _replace_missing_markers(dataset, missing_value)

    # subset to measured (lower-order) items only, then clean
    measured_items = measurement_model_items(measurement_model)
    cleaned = missing(select_columns(rawdata, measured_items))
    warnings.extend(cleaned.warnings)
    estimation_data = cleaned.data

    # two-stage higher-order constructs: the first stage replaces each HOC with
    # its dimensions; the dimension scores become observable columns for stage two
    hocs = hoc_specs(measurement_model, sm)
    first_stage_model: PlsModel | None = None
    if hocs:
        prepared = prepare_higher_order_model(
            estimation_data, measurement_model, sm, inner_weights, max_it, stop_criterion
        )
        estimation_data = prepared.data
        first_stage_model = prepared.first_stage_model

    mm_matrix = MmMatrix.from_measurement_model(measurement_model)

    # interactions: closures append generated item columns to the data and rows
    # to the mmMatrix (process_interactions; specify_interactions.R)
    interactions = [e for e in measurement_model if isinstance(e, InteractionSpec)]
    processed = process_interactions(interactions, estimation_data, mm_matrix, sm, inner_weights)
    estimation_data = processed.data
    mm_matrix = processed.mm_matrix

    validate_single_item_mode_b(mm_matrix)
    # report on the data AFTER the missing strategy ran (evaluate_warnings.R)
    warnings.append(missing_data_report(estimation_data.values, estimation_data.columns, mm_matrix))

    core = simple_pls(
        estimation_data,
        sm,
        mm_matrix,
        inner_weights=inner_weights,
        max_it=max_it,
        stop_criterion=stop_criterion,
    )

    core_fields = {f.name: getattr(core, f.name) for f in fields(SimplePlsModel)}
    fitted = PlsModel(
        **core_fields,
        data=estimation_data,
        rawdata=dataset if missing_value is None else rawdata,
        measurement_model=measurement_model,
        structural_model=sm,
        settings=PlsSettings(missing_value, max_it, stop_criterion),
        missing=missing,
        warnings=warnings,
        interaction_params=processed.interaction_params if interactions else None,
    )
    # PLSc consistency correction, auto-applied when any reflective "C" construct
    # is present (feature_consistent.R model_consistent()).
    consistent = model_consistent(fitted)
    if first_stage_model is None:
        return consistent

    # merge the first-order (stage 1) and second-order (stage 2) loadings/weights
    combined = combine_first_order_second_order_matrices(first_stage_model, consistent, mm_matrix)
    return replace(
        consistent,
        outer_loadings=combined.outer_loadings,
        outer_weights=combined.outer_weights,
        first_stage_model=first_stage_model,
        hoc=True,
    )
