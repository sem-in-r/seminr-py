"""Failing tests for the measurement-model DSL (Slice 3.1a).

Ported from ``../seminr-ts/tests/specify/constructs.test.ts``; adapted to R's
argument names (``construct_name``/``item_names``/``weights``) which Python
keyword arguments give natively (no named-form overloads needed).
"""

import pytest

from seminr.specify.constructs import (
    ConstructSpec,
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


class _FakeInteraction:
    """Stand-in for a later-slice InteractionSpec placeholder in a mm list."""

    kind = "interaction"

    def __init__(self, iv: str, moderator: str) -> None:
        self.iv = iv
        self.moderator = moderator
        self.name = f"{iv}*{moderator}"


# --- multi_items / single_item -------------------------------------------------


def test_multi_items_generates_numbered_names() -> None:
    assert multi_items("IMAG", [1, 2, 3]) == ["IMAG1", "IMAG2", "IMAG3"]


def test_multi_items_supports_affixes() -> None:
    assert multi_items("item", [0, 1], prefix="X_", mid=".", suffix="_") == [
        "X_item.0_",
        "X_item.1_",
    ]


def test_multi_items_accepts_a_range() -> None:
    assert multi_items("CUEX", range(1, 4)) == ["CUEX1", "CUEX2", "CUEX3"]


def test_single_item_wraps_one_name() -> None:
    assert single_item("CUSCO") == ["CUSCO"]


# --- composite / reflective / higher_composite type codes ----------------------


def test_composite_defaults_to_correlation_weights_type_a() -> None:
    c = composite("Image", multi_items("IMAG", [1, 2]))
    assert c == ConstructSpec(name="Image", items=("IMAG1", "IMAG2"), type="A")
    assert c.kind == "construct"


def test_composite_regression_weights_is_type_b() -> None:
    assert composite("Value", ["PERV1"], regression_weights).type == "B"


def test_composite_unit_weights_is_type_unit() -> None:
    assert composite("Value", ["PERV1"], unit_weights).type == "UNIT"


def test_composite_accepts_mode_a_mode_b_aliases() -> None:
    assert composite("X", ["x1"], mode_A).type == "A"
    assert composite("X", ["x1"], mode_B).type == "B"
    assert mode_A == correlation_weights
    assert mode_B == regression_weights


def test_composite_mode_plsc_is_type_c_equal_to_reflective() -> None:
    c = composite("Image", multi_items("IMAG", [1, 2]), mode_plsc)
    assert c.type == "C"
    assert c == reflective("Image", multi_items("IMAG", [1, 2]))


def test_composite_accepts_keyword_arguments() -> None:
    assert composite(construct_name="Value", item_names=["PERV1"], weights=regression_weights) == (
        composite("Value", ["PERV1"], regression_weights)
    )


def test_reflective_produces_type_c() -> None:
    assert reflective("Image", ["IMAG1", "IMAG2"]) == ConstructSpec(
        name="Image", items=("IMAG1", "IMAG2"), type="C"
    )


def test_higher_composite_defaults_to_two_stage_hoca() -> None:
    hoc = higher_composite("Satisfaction", ["Image", "Value"])
    assert hoc == ConstructSpec(
        name="Satisfaction",
        items=("Image", "Value"),
        type="HOCA",
        method="two_stage",
    )


def test_higher_composite_regression_weights_is_hocb() -> None:
    assert higher_composite("S", ["A", "B"], weights=regression_weights).type == "HOCB"


def test_higher_composite_unit_weights_is_unit() -> None:
    # seminr edge case: unit_weights under higher_composite collapses to UNIT.
    assert higher_composite("S", ["A", "B"], weights=unit_weights).type == "UNIT"


# --- constructs aggregation + spec accessors -----------------------------------


def test_constructs_aggregates_specs() -> None:
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2])),
        reflective("Value", ["PERV1", "PERV2"]),
    )
    assert len(mm) == 2
    assert mm[0].name == "Image"
    assert mm[1].type == "C"


def test_constructs_accepts_interaction_placeholders() -> None:
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2])),
        reflective("Expectation", multi_items("CUEX", [1, 2])),
        _FakeInteraction("Image", "Expectation"),
    )
    assert [s.name for s in construct_specs(mm)] == ["Image", "Expectation"]
    assert all(s.kind == "construct" for s in construct_specs(mm))
    assert [e.name for e in interaction_specs(mm)] == ["Image*Expectation"]
    assert [e.name for e in non_interaction_specs(mm)] == ["Image", "Expectation"]


def test_construct_spec_is_immutable() -> None:
    c = composite("Image", ["IMAG1"])
    with pytest.raises((AttributeError, TypeError)):
        c.name = "Other"  # type: ignore[misc]
