"""Construct names and scores for the evaluation suite (helpers-model.R:82-99).

For higher-order models the names are the union of the second- and first-stage
structural models, and the scores gain the first-stage-only construct columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from seminr._util import unique
from seminr.math.named_matrix import NamedMatrix

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


@dataclass(frozen=True)
class ConstructsInModel:
    """Construct names in the model and their score matrix."""

    names: list[str]
    scores: NamedMatrix


def constructs_in_model(model: PlsModel) -> ConstructsInModel:
    """Names (structural constructs present in the mm) and their scores."""
    mm_constructs = set(model.mm_matrix.all_constructs())
    model_scores = model.construct_scores

    if not model.hoc or model.first_stage_model is None:
        names = [c for c in model.sm_matrix.construct_names() if c in mm_constructs]
        return ConstructsInModel(names=names, scores=model_scores)

    first_stage = model.first_stage_model
    sm_names = model.sm_matrix.construct_names()
    first_stage_names = first_stage.sm_matrix.construct_names()
    union = unique([*sm_names, *first_stage_names])
    names = [c for c in union if c in mm_constructs]

    sm_name_set = set(sm_names)
    first_stage_only = [c for c in first_stage_names if c not in sm_name_set]
    cols = (*model_scores.cols, *first_stage_only)
    extra = np.column_stack([first_stage.construct_scores.column(c) for c in first_stage_only])
    values = np.hstack([model_scores.values, extra])
    return ConstructsInModel(names=names, scores=NamedMatrix(model_scores.rows, cols, values))
