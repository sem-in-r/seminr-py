"""Bundled model specification and component extraction (specify_models.R:21-43).

Mirrors seminr's ``specify_model()``/``extract_models()``: bundle the
measurement, structural, and (CBSEM) association components into a single
``SpecifiedModel`` that the estimators accept via their ``model=`` argument, and
resolve a bundle against explicit component overrides (explicit args win).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import ItemAssociations
from seminr.specify.constructs import MeasurementModel
from seminr.specify.relationships import SMRow

#: Either a built structural matrix or the raw path rows the estimators accept.
StructuralModelInput = SmMatrix | list[SMRow]


@dataclass(frozen=True)
class SpecifiedModel:
    """A bundled model specification, as seminr's ``specify_model()`` result."""

    measurement_model: MeasurementModel
    structural_model: StructuralModelInput | None = None
    item_associations: ItemAssociations | None = None
    kind: Literal["specified"] = "specified"


def specify_model(
    measurement_model: MeasurementModel,
    structural_model: StructuralModelInput | None = None,
    item_associations: ItemAssociations | None = None,
) -> SpecifiedModel:
    """Bundle model components, as seminr's ``specify_model()``."""
    return SpecifiedModel(
        measurement_model=measurement_model,
        structural_model=structural_model,
        item_associations=item_associations,
    )


def is_specified_model(x: object) -> bool:
    """True when ``x`` is a bundled :class:`SpecifiedModel`."""
    return isinstance(x, SpecifiedModel)


@dataclass(frozen=True)
class ExtractedModels:
    """Resolved model components (a bundle plus any explicit overrides)."""

    measurement_model: MeasurementModel | None
    structural_model: StructuralModelInput | None
    item_associations: ItemAssociations | None


def extract_models(
    model: SpecifiedModel | None,
    measurement_model: MeasurementModel | None = None,
    structural_model: StructuralModelInput | None = None,
    item_associations: ItemAssociations | None = None,
) -> ExtractedModels:
    """Resolve components against a bundle, explicit args winning (extract_models)."""
    return ExtractedModels(
        measurement_model=measurement_model
        if measurement_model is not None
        else (model.measurement_model if model is not None else None),
        structural_model=structural_model
        if structural_model is not None
        else (model.structural_model if model is not None else None),
        item_associations=item_associations
        if item_associations is not None
        else (model.item_associations if model is not None else None),
    )
