"""Measurement-model specification DSL (specify_constructs.R).

Mirrors seminr's ``constructs()``, ``composite()``, ``reflective()``,
``higher_composite()``, ``multi_items()`` and ``single_item()``. Specs are plain
frozen dataclasses (picklable, immutable) so they can cross the worker boundary
as data in later slices.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

#: mmMatrix type codes (helpers-mmMatrix.R). ``C`` triggers PLSc; ``A``/``B`` are
#: composite correlation/regression weights; ``HOCA``/``HOCB`` are higher-order.
ConstructType = Literal["C", "A", "B", "UNIT", "HOCA", "HOCB"]

#: Outer-weighting markers, as seminr's weight functions used by name.
WeightMarker = Literal["correlation_weights", "regression_weights", "unit_weights", "mode_plsc"]

correlation_weights: WeightMarker = "correlation_weights"
regression_weights: WeightMarker = "regression_weights"
unit_weights: WeightMarker = "unit_weights"
#: Mode A weights + PLSc disattenuation (type ``C``); equivalent to ``reflective()``.
mode_plsc: WeightMarker = "mode_plsc"
#: Alias for :data:`correlation_weights` (Mode A). Mixed case mirrors seminr's `mode_A`.
mode_A: WeightMarker = correlation_weights  # noqa: N816
#: Alias for :data:`regression_weights` (Mode B). Mixed case mirrors seminr's `mode_B`.
mode_B: WeightMarker = regression_weights  # noqa: N816

_WEIGHT_TO_TYPE: dict[WeightMarker, ConstructType] = {
    "correlation_weights": "A",
    "regression_weights": "B",
    "unit_weights": "UNIT",
    "mode_plsc": "C",
}


@dataclass(frozen=True)
class ConstructSpec:
    """A single construct in the measurement model.

    ``items`` holds indicator names, or first-order construct names for a
    higher-order composite. ``method`` is set only on higher-order composites;
    ``higher_order`` flags CBSEM second-order factors (a later slice).
    """

    name: str
    items: tuple[str, ...]
    type: ConstructType
    method: Literal["two_stage"] | None = None
    higher_order: bool = False
    kind: Literal["construct"] = "construct"


@runtime_checkable
class MeasurementModelEntry(Protocol):
    """Common shape of measurement-model list entries.

    A :class:`ConstructSpec` today; the union widens to include interaction
    specs (``kind == "interaction"``) in the interactions slice. The members are
    read-only properties so a narrower ``kind`` (e.g. ``Literal["construct"]``)
    still satisfies the protocol.
    """

    @property
    def kind(self) -> str: ...

    @property
    def name(self) -> str: ...


MeasurementModel = list[MeasurementModelEntry]


def multi_items(
    item_name: str,
    item_numbers: Iterable[int],
    *,
    prefix: str = "",
    mid: str = "",
    suffix: str = "",
) -> list[str]:
    """Generate numbered indicator names, as seminr's ``multi_items()``.

    ``prefix``/``mid``/``suffix`` mirror R's affix arguments passed via ``...``.
    """
    return [f"{prefix}{item_name}{mid}{n}{suffix}" for n in item_numbers]


def single_item(item: str) -> list[str]:
    """Wrap a single indicator name, as seminr's ``single_item()``."""
    return [item]


def composite(
    construct_name: str,
    item_names: Sequence[str],
    weights: WeightMarker = correlation_weights,
) -> ConstructSpec:
    """Composite construct (Mode A by default), as seminr's ``composite()``."""
    return ConstructSpec(
        name=construct_name,
        items=tuple(item_names),
        type=_WEIGHT_TO_TYPE[weights],
    )


def reflective(construct_name: str, item_names: Sequence[str]) -> ConstructSpec:
    """Reflective (common-factor) construct, estimated via PLSc; type ``C``."""
    return ConstructSpec(name=construct_name, items=tuple(item_names), type="C")


def higher_composite(
    construct_name: str,
    dimensions: Sequence[str],
    method: Literal["two_stage"] = "two_stage",
    weights: WeightMarker = correlation_weights,
) -> ConstructSpec:
    """Higher-order composite over first-order constructs, as ``higher_composite()``.

    ``unit_weights`` collapses to ``UNIT`` (a seminr edge case); otherwise
    regression weights give ``HOCB`` and correlation weights ``HOCA``.
    """
    if weights == regression_weights:
        hoc_type: ConstructType = "HOCB"
    elif weights == unit_weights:
        hoc_type = "UNIT"
    else:
        hoc_type = "HOCA"
    return ConstructSpec(
        name=construct_name,
        items=tuple(dimensions),
        type=hoc_type,
        method=method,
    )


def constructs(*specs: MeasurementModelEntry) -> MeasurementModel:
    """Aggregate construct (and interaction) specs into a measurement model."""
    return list(specs)


def construct_specs(mm: MeasurementModel) -> list[ConstructSpec]:
    """Construct entries of a measurement model, narrowed to :class:`ConstructSpec`."""
    return [e for e in mm if isinstance(e, ConstructSpec)]


def interaction_specs(mm: MeasurementModel) -> list[MeasurementModelEntry]:
    """Interaction entries of a measurement model (``kind == "interaction"``)."""
    return [e for e in mm if e.kind == "interaction"]


def non_interaction_specs(mm: MeasurementModel) -> MeasurementModel:
    """Entries that are not interactions, as seminr's ``all_non_interactions()``."""
    return [e for e in mm if e.kind != "interaction"]
