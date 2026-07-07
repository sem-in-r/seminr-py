"""Model-specification DSL, mirroring seminr's ``specify_*`` functions.

Implements the measurement-model DSL (``constructs``/``composite``/
``reflective``/``higher_composite``/``multi_items``/``single_item``) and the
structural-model DSL (``relationships``/``paths``). Associations and reflective
coercion arrive in later slices.

The interaction DSL (``interaction_term``/``quadratic_term`` and the three
methods) lives in :mod:`seminr.specify.interactions` but is intentionally NOT
re-exported here: those builders straddle specify and estimate (``two_stage``
runs a first-stage :func:`~seminr.estimate.simple_pls.simple_pls`), so importing
them during this package's eager init would form a specify<->estimate import
cycle. They are re-exported from the top-level :mod:`seminr` package, which is
imported only after ``estimate`` is fully initialized.
"""

from __future__ import annotations

from seminr.specify.constructs import (
    ConstructSpec,
    ConstructType,
    MeasurementModel,
    MeasurementModelEntry,
    WeightMarker,
    composite,
    construct_specs,
    constructs,
    correlation_weights,
    higher_composite,
    interaction_specs,
    mode_A,
    mode_B,
    mode_plsc,
    multi_items,
    non_interaction_specs,
    reflective,
    regression_weights,
    single_item,
    unit_weights,
)
from seminr.specify.relationships import SMMatrix, SMRow, paths, relationships

__all__ = [
    "ConstructSpec",
    "ConstructType",
    "MeasurementModel",
    "MeasurementModelEntry",
    "SMMatrix",
    "SMRow",
    "WeightMarker",
    "composite",
    "construct_specs",
    "constructs",
    "correlation_weights",
    "higher_composite",
    "interaction_specs",
    "mode_A",
    "mode_B",
    "mode_plsc",
    "multi_items",
    "non_interaction_specs",
    "paths",
    "reflective",
    "regression_weights",
    "relationships",
    "single_item",
    "unit_weights",
]
