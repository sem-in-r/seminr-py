"""Public model-traversal helpers, as seminr's exported accessors.

``all_factors``/``all_composites`` (helpers-model.R:123-137),
``construct_names`` (helpers-model.R:19-29), ``construct_items``
(helpers-model.R:33-35), ``construct_type`` (helpers-model.R:50-64),
``construct_mode`` (helpers-mmMatrix.R:107-109), and ``all_non_interactions``
(helpers-mmMatrix.R:235) — the measurement-model interaction filter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import is_interaction
from seminr.specify.constructs import (
    ConstructSpec,
    ConstructType,
    MeasurementModel,
    non_interaction_specs,
)

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def construct_mode(mm_matrix: MmMatrix, construct: str) -> ConstructType:
    """Measurement mode (mm type code) of a construct from the measurement-model matrix."""
    return mm_matrix.construct_mode(construct)


def all_factors(model: PlsModel) -> list[str]:
    """Constructs estimated as common factors (reflective measurement)."""
    reflective = set(model.mm_matrix.all_constructs_of_mode("C"))
    return [c for c in model.constructs if c in reflective]


def all_composites(model: PlsModel) -> list[str]:
    """Constructs estimated as composites (i.e. not reflective common factors)."""
    factors = set(all_factors(model))
    return [c for c in model.constructs if c not in factors]


def construct_names(model: PlsModel) -> list[str]:
    """Construct names: structural ∩ measurement, unioning first-stage names for HOC models."""
    from seminr.evaluate.constructs_in_model import constructs_in_model

    return constructs_in_model(model).names


def construct_items(model: PlsModel, construct: str) -> list[str]:
    """Measured item names of a construct."""
    return model.mm_matrix.construct_items(construct)


def construct_type(model: PlsModel, construct: str) -> ConstructType | str:
    """User-facing measurement type of a construct: mm type code, or ``"interaction"``."""
    if is_interaction(construct):
        return "interaction"
    for entry in model.measurement_model:
        if isinstance(entry, ConstructSpec) and entry.name == construct:
            return entry.type
    raise ValueError(f"Unknown construct: {construct}")


def all_non_interactions(measurement_model: MeasurementModel) -> MeasurementModel:
    """Filter interaction constructs from a measurement model, as ``all_non_interactions()``."""
    return non_interaction_specs(measurement_model)
