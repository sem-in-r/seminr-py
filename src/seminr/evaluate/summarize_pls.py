"""PLS model summary (report_summary.R:3-33), mirroring summary.seminr_model.

Assembles the paths report, total (indirect) effects, loadings/weights, validity
and reliability blocks, composite scores, f-squared, descriptives, information
criteria, and the missing-data report (compute_metrics.R:114-152). Data objects
only -- formatting (NaN rendered as ".") lives in the demos layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from seminr.bootstrap import total_effects
from seminr.estimate.estimate_pls import na_omit
from seminr.evaluate.constructs_in_model import constructs_in_model
from seminr.evaluate.descriptives import PlsDescriptives, descriptives
from seminr.evaluate.effects import (
    it_criteria,
    model_fsquares,
    report_paths,
    total_indirect_effects,
)
from seminr.evaluate.reliability import reliability_table
from seminr.evaluate.validity import (
    cross_loadings,
    fl_criteria_table,
    htmt,
    item_vifs,
    pls_antecedent_vifs,
)
from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import is_interaction
from seminr.specify.constructs import ConstructType

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


@dataclass(frozen=True)
class SummaryMeta:
    engine: str
    version: str


@dataclass(frozen=True)
class PlsValiditySummary:
    vif_items: dict[str, dict[str, float]]
    #: HTMT stored transposed (lower triangle), as summary.seminr_model does.
    htmt: NamedMatrix
    fl_criteria: NamedMatrix
    cross_loadings: NamedMatrix


@dataclass(frozen=True)
class MissingVariableSummary:
    variable: str
    missing_count: int
    missing_proportion: float


@dataclass(frozen=True)
class MissingDataSummary:
    method: str
    summary: list[MissingVariableSummary]
    #: Rows dropped by an omitting strategy (None for mean replacement).
    n_removed: int | None = None


@dataclass(frozen=True)
class PlsSummary:
    meta: SummaryMeta
    iterations: int
    paths: NamedMatrix
    total_effects: NamedMatrix
    total_indirect_effects: NamedMatrix
    loadings: NamedMatrix
    weights: NamedMatrix
    validity: PlsValiditySummary
    reliability: NamedMatrix
    composite_scores: NamedMatrix | None
    vif_antecedents: dict[str, dict[str, float]]
    f_square: NamedMatrix
    descriptives: PlsDescriptives
    it_criteria: NamedMatrix
    missing_data: MissingDataSummary


def _composite_scores(model: PlsModel) -> NamedMatrix | None:
    """Scores of composite-mode constructs only; None when the model has none."""
    composite_modes: tuple[ConstructType, ...] = ("A", "B", "HOCA", "HOCB", "UNIT")
    mm_composites = {
        c for mode in composite_modes for c in model.mm_matrix.all_constructs_of_mode(mode)
    }
    used = [c for c in model.constructs if c in mm_composites]
    if not used:
        return None
    scores = model.construct_scores
    columns = np.column_stack([scores.column(c) for c in used])
    return NamedMatrix(scores.rows, tuple(used), columns)


def report_missing(model: PlsModel) -> MissingDataSummary:
    """Missing-data report, as seminr's ``report_missing()``."""
    method = "na.omit" if model.missing is na_omit else "mean_replacement"
    mm_variables = (
        model.first_stage_model.mm_variables if model.first_stage_model else model.mm_variables
    )
    raw_columns = set(model.rawdata.columns)
    variables = [v for v in mm_variables if not is_interaction(v) and v in raw_columns]

    n = model.rawdata.values.shape[0]
    summary: list[MissingVariableSummary] = []
    for variable in variables:
        j = model.rawdata.columns.index(variable)
        missing = int(np.isnan(model.rawdata.values[:, j]).sum())
        summary.append(MissingVariableSummary(variable, missing, missing / n))

    n_removed = None if method == "mean_replacement" else n - model.data.values.shape[0]
    return MissingDataSummary(method=method, summary=summary, n_removed=n_removed)


def summarize_pls(model: PlsModel) -> PlsSummary:
    """Summarize a fitted PLS model, as seminr's ``summary()`` on a pls_model."""
    from seminr import __version__

    mc = constructs_in_model(model)
    return PlsSummary(
        meta=SummaryMeta(engine="seminr", version=__version__),
        iterations=model.iterations,
        paths=report_paths(model),
        total_effects=total_effects(model.path_coef),
        total_indirect_effects=total_indirect_effects(model.path_coef),
        loadings=model.outer_loadings,
        weights=model.outer_weights,
        validity=PlsValiditySummary(
            vif_items=item_vifs(model, mc),
            htmt=htmt(model).transpose(),
            fl_criteria=fl_criteria_table(model, mc),
            cross_loadings=cross_loadings(model, mc),
        ),
        reliability=reliability_table(model),
        composite_scores=_composite_scores(model),
        vif_antecedents=pls_antecedent_vifs(model, mc),
        f_square=model_fsquares(model),
        descriptives=descriptives(model),
        it_criteria=it_criteria(model),
        missing_data=report_missing(model),
    )
