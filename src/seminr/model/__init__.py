"""Immutable model-matrix value classes and specification validation.

``MmMatrix``/``SmMatrix`` wrap the measurement- and structural-model matrices
with seminr-named accessors (helpers-mmMatrix.R, helpers-smMatrix.R);
``validate`` holds the pre-estimation checks (evaluate_model.R).
"""

from __future__ import annotations

from seminr.model.helpers import construct_mode
from seminr.model.mm_matrix import MmMatrix, MMRow, measurement_model_items
from seminr.model.sm_matrix import SmMatrix, is_interaction
from seminr.model.validate import assess_model_specification, validate_single_item_mode_b

__all__ = [
    "MMRow",
    "MmMatrix",
    "SmMatrix",
    "assess_model_specification",
    "construct_mode",
    "is_interaction",
    "measurement_model_items",
    "validate_single_item_mode_b",
]
