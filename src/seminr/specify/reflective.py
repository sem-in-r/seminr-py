"""Reflective coercion and higher-order reflective constructs for CBSEM.

Mirrors seminr's ``as.reflective()`` (helpers-mmMatrix.R:273-363) and
``higher_reflective()`` (specify_constructs.R:210-214).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from seminr.specify.constructs import (
    ConstructSpec,
    MeasurementModel,
    reflective,
)


def as_reflective(mm: MeasurementModel) -> MeasurementModel:
    """Coerce every construct in a measurement model to reflective type ``C``.

    Interaction specs pass through unchanged (seminr coerces their generated mm
    rows at estimation time instead). The input list is not mutated.
    """
    out: MeasurementModel = []
    for entry in mm:
        if isinstance(entry, ConstructSpec):
            out.append(dataclasses.replace(entry, type="C"))
        else:
            out.append(entry)
    return out


def higher_reflective(construct_name: str, dimensions: Sequence[str]) -> ConstructSpec:
    """Second-order reflective construct whose "items" are first-order names.

    Renders as ``HOC =~ FirstOrder1 + ...`` in lavaan syntax.
    """
    return dataclasses.replace(reflective(construct_name, dimensions), higher_order=True)
