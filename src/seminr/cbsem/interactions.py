"""CBSEM interaction processing.

Mirrors seminr's ``process_cbsem_interactions``: ``product_indicator`` and
``orthogonal`` reuse the shared PLS closures (they only read data + mmMatrix);
``two_stage`` runs a first-stage CFA (forced to ML) and multiplies its ten Berge
scores into a single product column. Every generated measurement row is coerced
reflective (type ``C``). Ports ``../seminr-ts/src/cbsem/interactions.ts``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seminr.estimate.data import Dataset
from seminr.estimate.schemes import path_weighting
from seminr.model.mm_matrix import MmMatrix, MMRow
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import (
    MeasurementModel,
    interaction_specs,
    non_interaction_specs,
)
from seminr.specify.interactions import InteractionContext, InteractionSpec


@dataclass(frozen=True)
class CbsemInteractionOutput:
    """Interaction-augmented data plus the mmMatrix carrying interaction rows."""

    data: Dataset
    mm_matrix: MmMatrix


def process_cbsem_interactions(
    mm: MeasurementModel, data: Dataset, structural_model: SmMatrix
) -> CbsemInteractionOutput:
    """Augment ``data`` with interaction columns; coerce generated rows reflective."""
    specs = [e for e in interaction_specs(mm) if isinstance(e, InteractionSpec)]
    base_mm = MmMatrix.from_measurement_model(mm)
    if not specs:
        return CbsemInteractionOutput(data, base_mm)

    # Local import: interactions -> estimate_cfa is a chain (estimate_cfa never
    # imports back), but the first-stage CFA is only needed for two_stage.
    from seminr.cbsem.estimate_cfa import estimate_cfa

    columns = list(data.columns)
    blocks = [data.values]
    mm_matrix = base_mm

    for spec in specs:
        if spec.method_name == "two_stage":
            main_effects_mm = non_interaction_specs(mm)
            # Only the ten Berge scores (point estimates) are consumed here.
            first_stage = estimate_cfa(data, main_effects_mm, estimator="ML")
            iv = first_stage.construct_scores.column(spec.iv)
            moderator = first_stage.construct_scores.column(spec.moderator)
            name = f"{spec.iv}*{spec.moderator}_intxn"
            columns.append(name)
            blocks.append((iv * moderator).reshape(-1, 1))
            mm_matrix = mm_matrix.append_rows([MMRow(spec.name, name, "C")])
        else:
            # product_indicator / orthogonal closures only read data + mmMatrix.
            ctx = InteractionContext(data, base_mm, structural_model, path_weighting)
            result = spec.build(ctx)
            columns.extend(result.data.columns)
            blocks.append(result.data.values)
            mm_matrix = mm_matrix.append_rows(
                [MMRow(r.construct, r.measurement, "C") for r in result.mm]
            )

    augmented = Dataset(tuple(columns), np.ascontiguousarray(np.column_stack(blocks)))
    return CbsemInteractionOutput(augmented, mm_matrix)
