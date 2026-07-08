"""By-name serialization of a fitted model's estimation inputs for workers.

Everything crossing the process boundary must be picklable plain data. The
measurement model may hold :class:`InteractionSpec` closures (not picklable), and
the interaction methods + missing/inner-weights strategies must pass BY NAME so a
worker can rebuild them; a custom (non-built-in) callable raises a clear error.
Mirrors seminr-ts ``workers/spec.ts`` + ``specify/serialize.ts``, adapted to
Python's pickle-based ``ProcessPoolExecutor`` (a frozen dataclass suffices where
seminr-ts needed a plain-object schema).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from seminr.estimate.estimate_pls import (
    MissingDataStrategy,
    PlsModel,
    PlsSettings,
    mean_replacement,
    na_omit,
)
from seminr.estimate.schemes import InnerWeightsFn, path_factorial, path_weighting
from seminr.specify.constructs import ConstructSpec, MeasurementModel, WeightMarker
from seminr.specify.interactions import (
    InteractionMethodName,
    InteractionSpec,
    interaction_method_from_name,
    interaction_term,
)

MissingStrategyName = Literal["mean_replacement", "na_omit"]
InnerWeightsName = Literal["path_weighting", "path_factorial"]

_MISSING_FROM_NAME: dict[str, MissingDataStrategy] = {
    "mean_replacement": mean_replacement,
    "na_omit": na_omit,
}
_MISSING_TO_NAME: dict[MissingDataStrategy, MissingStrategyName] = {
    mean_replacement: "mean_replacement",
    na_omit: "na_omit",
}
_INNER_FROM_NAME: dict[str, InnerWeightsFn] = {
    "path_weighting": path_weighting,
    "path_factorial": path_factorial,
}
_INNER_TO_NAME: dict[InnerWeightsFn, InnerWeightsName] = {
    path_weighting: "path_weighting",
    path_factorial: "path_factorial",
}


def missing_strategy_name(strategy: MissingDataStrategy) -> MissingStrategyName:
    """Name of a built-in missing-data strategy; custom callables raise."""
    try:
        return _MISSING_TO_NAME[strategy]
    except (KeyError, TypeError):
        raise ValueError(
            "A custom missing-data strategy cannot cross the parallel worker boundary; "
            "pass a built-in strategy (mean_replacement / na_omit) by name."
        ) from None


def missing_strategy_from_name(name: MissingStrategyName) -> MissingDataStrategy:
    """Resolve a missing-data strategy by name."""
    return _MISSING_FROM_NAME[name]


def inner_weights_name(scheme: InnerWeightsFn) -> InnerWeightsName:
    """Name of a built-in inner-weighting scheme; custom callables raise."""
    try:
        return _INNER_TO_NAME[scheme]
    except (KeyError, TypeError):
        raise ValueError(
            "A custom inner-weighting scheme cannot cross the parallel worker boundary; "
            "pass a built-in scheme (path_weighting / path_factorial) by name."
        ) from None


def inner_weights_from_name(name: InnerWeightsName) -> InnerWeightsFn:
    """Resolve an inner-weighting scheme by name."""
    return _INNER_FROM_NAME[name]


@dataclass(frozen=True)
class SerializedInteraction:
    """Picklable stand-in for an :class:`InteractionSpec` (its ``build`` closure dropped)."""

    iv: str
    moderator: str
    weights: WeightMarker
    method_name: InteractionMethodName
    kind: Literal["serialized_interaction"] = "serialized_interaction"


#: A measurement-model entry that survives pickling.
SerializedEntry = ConstructSpec | SerializedInteraction


def serialize_measurement_model(mm: MeasurementModel) -> list[SerializedEntry]:
    """Replace interaction specs with picklable name-carrying stand-ins.

    Non-interaction specs (``ConstructSpec``) are already picklable and pass
    through unchanged. A custom interaction method (``method_name is None``) raises.
    """
    out: list[SerializedEntry] = []
    for entry in mm:
        if isinstance(entry, InteractionSpec):
            if entry.method_name is None:
                raise ValueError(
                    "A custom interaction method cannot cross the parallel worker boundary; "
                    "pass a built-in method (product_indicator / orthogonal / two_stage) by name."
                )
            out.append(
                SerializedInteraction(
                    iv=entry.iv,
                    moderator=entry.moderator,
                    weights=entry.weights,
                    method_name=entry.method_name,
                )
            )
        elif isinstance(entry, ConstructSpec):
            out.append(entry)
        else:  # pragma: no cover - measurement models only hold these two kinds
            raise TypeError(f"Cannot serialize measurement-model entry: {entry!r}")
    return out


def deserialize_measurement_model(serialized: list[SerializedEntry]) -> MeasurementModel:
    """Rebuild a measurement model from its serialized form (worker side)."""
    out: MeasurementModel = []
    for entry in serialized:
        if isinstance(entry, SerializedInteraction):
            out.append(
                interaction_term(
                    entry.iv,
                    entry.moderator,
                    interaction_method_from_name(entry.method_name),
                    entry.weights,
                )
            )
        else:
            out.append(entry)
    return out


@dataclass(frozen=True)
class SerializedEstimationSpec:
    """The estimation inputs a fitted model contributes to a worker request."""

    measurement_model: list[SerializedEntry]
    settings: PlsSettings
    inner_weights: InnerWeightsName
    missing: MissingStrategyName


def serialize_estimation_spec(model: PlsModel) -> SerializedEstimationSpec:
    """Serialize a fitted PLS model's estimation inputs (raises on custom callables)."""
    return SerializedEstimationSpec(
        measurement_model=serialize_measurement_model(model.measurement_model),
        settings=model.settings,
        inner_weights=inner_weights_name(model.inner_weights),
        missing=missing_strategy_name(model.missing),
    )


@dataclass(frozen=True)
class ResolvedEstimationOptions:
    """Fully-resolved estimation options (every field concrete)."""

    inner_weights: InnerWeightsFn
    missing: MissingDataStrategy
    missing_value: float | None
    max_it: int
    stop_criterion: int


@dataclass(frozen=True)
class EstimationInputs:
    """Rebuilt measurement model + options a chunk runner needs."""

    measurement_model: MeasurementModel
    options: ResolvedEstimationOptions


def estimation_inputs(spec: SerializedEstimationSpec) -> EstimationInputs:
    """Rebuild the estimation inputs a chunk runner needs from a serialized spec."""
    return EstimationInputs(
        measurement_model=deserialize_measurement_model(spec.measurement_model),
        options=ResolvedEstimationOptions(
            inner_weights=inner_weights_from_name(spec.inner_weights),
            missing=missing_strategy_from_name(spec.missing),
            missing_value=spec.settings.missing_value,
            max_it=spec.settings.max_it,
            stop_criterion=spec.settings.stop_criterion,
        ),
    )
