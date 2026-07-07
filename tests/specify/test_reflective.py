"""Tests for as_reflective()/higher_reflective() (helpers-mmMatrix.R, specify_constructs.R)."""

from __future__ import annotations

from seminr.specify.constructs import (
    ConstructSpec,
    composite,
    constructs,
    multi_items,
    reflective,
    regression_weights,
    single_item,
    unit_weights,
)
from seminr.specify.interactions import interaction_term
from seminr.specify.reflective import as_reflective, higher_reflective


class TestAsReflective:
    def test_coerces_every_composite_construct_type_to_c(self) -> None:
        mm = constructs(
            composite("Image", multi_items("IMAG", [1, 2, 3])),
            composite("Value", ["PERV1", "PERV2"], regression_weights),
            composite("Unit", ["U1"], unit_weights),
            reflective("Loyalty", multi_items("CUSL", [1, 2])),
        )
        out = as_reflective(mm)
        for entry in out:
            assert isinstance(entry, ConstructSpec)
            assert entry.type == "C"
        assert out[0].name == "Image"  # type: ignore[union-attr]
        assert out[1].items == ("PERV1", "PERV2")  # type: ignore[union-attr]

    def test_passes_interactions_through_unchanged_and_does_not_mutate_input(self) -> None:
        intxn = interaction_term("Image", "Expectation")
        image = composite("Image", ["IMAG1"])
        mm = constructs(image, intxn)
        out = as_reflective(mm)
        assert out[1] is intxn
        assert image.type == "A"  # input untouched
        assert out is not mm


class TestHigherReflective:
    def test_creates_reflective_construct_over_first_order_names(self) -> None:
        hoc = higher_reflective("ImageSat", ["Image", "Satisfaction"])
        assert hoc.kind == "construct"
        assert hoc.type == "C"
        assert hoc.items == ("Image", "Satisfaction")
        assert hoc.higher_order is True

    def test_plain_reflective_carries_no_higher_order_tag(self) -> None:
        assert reflective("Image", single_item("IMAG1")).higher_order is False
