"""Two-stage higher-order constructs (feature_higher_order.R:7-149).

The first stage estimates the model with each higher-order composite (HOC)
replaced by paths to/from its first-order dimensions; those dimension scores are
appended to the data as observable columns. Stage two then estimates normally,
with HOCA/HOCB behaving as Mode A/B over the score columns.
``combine_first_order_second_order_matrices`` merges the two stages' loadings and
weights into full item-by-construct matrices.

``estimate_pls`` and this module form an intentional circular dependency (the
first stage re-runs the full ``estimate_pls``); the back-edge is a local import
inside :func:`prepare_higher_order_model`, mirroring seminr-ts' runtime-only cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from seminr._util import unique
from seminr.estimate.data import Dataset
from seminr.estimate.schemes import InnerWeightsFn
from seminr.estimate.simple_pls import SimplePlsModel
from seminr.math.named_matrix import NamedMatrix
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import ConstructSpec, MeasurementModel, construct_specs
from seminr.specify.relationships import paths

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def hoc_specs(
    measurement_model: MeasurementModel, structural_model: SmMatrix | None = None
) -> list[ConstructSpec]:
    """Higher-order composite specs (``method == "two_stage"``), optionally in the sm."""
    sm_names = set(structural_model.construct_names()) if structural_model is not None else None
    return [
        e
        for e in construct_specs(measurement_model)
        if e.method == "two_stage" and (sm_names is None or e.name in sm_names)
    ]


@dataclass(frozen=True)
class ExpandedHoc:
    sm: SmMatrix
    dimensions: list[str]


def expand_hoc_to_locs(hoc: ConstructSpec, sm: SmMatrix) -> ExpandedHoc:
    """Replace paths into/out of a HOC with paths into/out of each of its dimensions."""
    dimensions = list(hoc.items)
    rewired = sm

    antecedents = rewired.construct_antecedents(hoc.name)
    if antecedents:
        rewired = rewired.append_paths(paths(antecedents, dimensions)).remove_paths_to([hoc.name])

    outcomes = rewired.construct_targets(hoc.name)
    if outcomes:
        rewired = rewired.append_paths(paths(dimensions, outcomes)).remove_paths_from([hoc.name])

    return ExpandedHoc(rewired, dimensions)


@dataclass(frozen=True)
class HigherOrderPreparation:
    data: Dataset
    first_stage_model: PlsModel


def prepare_higher_order_model(
    data: Dataset,
    measurement_model: MeasurementModel,
    structural_model: SmMatrix,
    inner_weights: InnerWeightsFn,
    max_it: int,
    stop_criterion: int,
) -> HigherOrderPreparation:
    """Estimate the first-stage model and append its dimension scores to the data."""
    # local import breaks the estimate_pls <-> higher_order cycle (runtime only)
    from seminr.estimate.estimate_pls import estimate_pls

    first_stage_mm: MeasurementModel = [
        e for e in construct_specs(measurement_model) if e.method != "two_stage"
    ]
    first_stage_mm_matrix = MmMatrix.from_measurement_model(first_stage_mm)

    sm = structural_model
    sm_names = set(structural_model.construct_names())
    dimensions: list[str] = []
    for hoc in hoc_specs(measurement_model):
        if hoc.name not in sm_names:
            continue
        expanded = expand_hoc_to_locs(hoc, sm)
        sm = expanded.sm
        dimensions.extend(expanded.dimensions)

    # drop paths from constructs absent from the first-stage mm (removes interactions)
    sm = sm.keep_paths_from(first_stage_mm_matrix.all_constructs())

    first_stage_model = estimate_pls(
        data,
        first_stage_mm,
        sm,
        inner_weights=inner_weights,
        max_it=max_it,
        stop_criterion=stop_criterion,
    )

    scores = first_stage_model.construct_scores
    score_cols = [scores.column(d) for d in dimensions]
    augmented_values = np.column_stack([data.values, *score_cols]) if score_cols else data.values
    augmented = Dataset((*data.columns, *dimensions), np.ascontiguousarray(augmented_values))
    return HigherOrderPreparation(augmented, first_stage_model)


@dataclass(frozen=True)
class CombinedMatrices:
    outer_weights: NamedMatrix
    outer_loadings: NamedMatrix


def combine_first_order_second_order_matrices(
    stage1: SimplePlsModel,
    stage2: SimplePlsModel,
    mm_matrix: MmMatrix,
) -> CombinedMatrices:
    """Merge stage-1 and stage-2 loadings/weights into full item+construct matrices.

    Stage-2 variables/constructs come first; stage-1-only items and constructs
    (the HOC dimensions and their lower-order indicators) are appended.
    """
    appended_vars = unique([*stage2.mm_variables, *stage1.mm_variables])
    appended_constructs = unique([*stage2.constructs, *stage1.constructs])
    stage2_vars = set(stage2.mm_variables)
    stage2_constructs = set(stage2.constructs)
    hoc_items = [v for v in stage1.mm_variables if v not in stage2_vars]
    hoc_constructs = [c for c in stage1.constructs if c not in stage2_constructs]

    var_idx = {v: i for i, v in enumerate(appended_vars)}
    con_idx = {c: j for j, c in enumerate(appended_constructs)}

    # base membership: the 0/1 loading mask over all appended vars/constructs
    membership = np.zeros((len(appended_vars), len(appended_constructs)), dtype=np.float64)
    for construct in appended_constructs:
        if construct not in con_idx:
            continue
        for item in mm_matrix.construct_items(construct):
            if item in var_idx:
                membership[var_idx[item], con_idx[construct]] = 1.0

    def combine(stage1_matrix: NamedMatrix, stage2_matrix: NamedMatrix) -> NamedMatrix:
        out = membership.copy()
        for row in stage2_matrix.rows:
            for col in stage2_matrix.cols:
                out[var_idx[row], con_idx[col]] = stage2_matrix.get(row, col)
        for row in hoc_items:
            for col in hoc_constructs:
                out[var_idx[row], con_idx[col]] = stage1_matrix.get(row, col)
        return NamedMatrix(tuple(appended_vars), tuple(appended_constructs), out)

    return CombinedMatrices(
        outer_weights=combine(stage1.outer_weights, stage2.outer_weights),
        outer_loadings=combine(stage1.outer_loadings, stage2.outer_loadings),
    )
