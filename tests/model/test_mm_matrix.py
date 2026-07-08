"""Failing tests for MmMatrix (Slice 3.1b).

Ported from ``../seminr-ts/tests/model/mmMatrix.test.ts``, adapted to a frozen
Python value class (transforms return new instances; ``from_`` replaces the
reserved ``from``).
"""

import pytest

from seminr.model.mm_matrix import MmMatrix, MMRow, measurement_model_items
from seminr.specify.constructs import (
    composite,
    constructs,
    higher_composite,
    multi_items,
    reflective,
    regression_weights,
    single_item,
)

mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3])),
    composite("Value", multi_items("PERV", [1, 2]), regression_weights),
    reflective("Expectation", multi_items("CUEX", [1, 2])),
    composite("Complaints", single_item("CUSCO")),
    higher_composite("Satisfaction", ["Image", "Value"]),
)
mm_matrix = MmMatrix.from_measurement_model(mm)


def test_from_measurement_model_flattens_rows() -> None:
    rows = mm_matrix.to_rows()
    assert rows[0] == MMRow("Image", "IMAG1", "A")
    assert len(rows) == 3 + 2 + 2 + 1 + 2
    assert rows[-1] == MMRow("Satisfaction", "Value", "HOCA")


def test_construct_items() -> None:
    assert mm_matrix.construct_items("Image") == ["IMAG1", "IMAG2", "IMAG3"]


def test_construct_mode() -> None:
    assert mm_matrix.construct_mode("Value") == "B"
    assert mm_matrix.construct_mode("Expectation") == "C"


def test_construct_mode_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown construct: Nope"):
        mm_matrix.construct_mode("Nope")


def test_construct_of_item() -> None:
    assert mm_matrix.construct_of_item("PERV2") == "Value"
    assert mm_matrix.construct_of_item("NOPE") is None


def test_mode_predicates() -> None:
    assert mm_matrix.is_mode_a("Image") is True
    assert mm_matrix.is_mode_a("Satisfaction") is True  # HOCA counts as mode A
    assert mm_matrix.is_mode_b("Value") is True
    assert mm_matrix.is_mode_a("Expectation") is False
    assert mm_matrix.is_reflective("Expectation") is True
    assert mm_matrix.is_unit_weighted("Image") is False


def test_hoc_and_single_item_predicates() -> None:
    assert mm_matrix.is_hoc("Satisfaction") is True
    assert mm_matrix.is_hoc("Image") is False
    assert mm_matrix.is_single_item("Complaints") is True
    assert mm_matrix.is_single_item("Image") is False


def test_listing_accessors() -> None:
    assert mm_matrix.all_constructs() == [
        "Image",
        "Value",
        "Expectation",
        "Complaints",
        "Satisfaction",
    ]
    assert mm_matrix.all_constructs_of_mode("C") == ["Expectation"]
    assert mm_matrix.all_hoc() == ["Satisfaction"]
    assert mm_matrix.all_loc() == ["Image", "Value", "Expectation", "Complaints"]
    assert "CUSCO" in mm_matrix.all_items()


def test_append_rows_is_functional() -> None:
    appended = mm_matrix.append_rows([MMRow("Image*Expectation", "Image*Expectation", "C")])
    assert appended is not mm_matrix
    assert "Image*Expectation" in appended.all_constructs()
    assert len(appended.to_rows()) == len(mm_matrix.to_rows()) + 1
    assert "Image*Expectation" not in mm_matrix.all_constructs()


def test_rows_for_items_preserves_order() -> None:
    subset = mm_matrix.rows_for_items(["PERV2", "IMAG1", "CUSCO"])
    assert subset.to_rows() == [
        MMRow("Image", "IMAG1", "A"),
        MMRow("Value", "PERV2", "B"),
        MMRow("Complaints", "CUSCO", "A"),
    ]


def test_map_names_renames_fields() -> None:
    with_int = mm_matrix.append_rows([MMRow("Image*Expectation", "Image*Expectation", "C")])
    renamed = with_int.map_names(lambda name: name.replace("*", "_x_"))
    assert "Image_x_Expectation" in renamed.all_constructs()
    assert renamed.construct_items("Image_x_Expectation") == ["Image_x_Expectation"]
    assert renamed.construct_items("Image") == ["IMAG1", "IMAG2", "IMAG3"]
    assert "Image*Expectation" in with_int.all_constructs()


def test_from_normalizes_rows_or_instance() -> None:
    assert MmMatrix.from_(mm_matrix.to_rows()).to_rows() == mm_matrix.to_rows()
    assert MmMatrix.from_(mm_matrix) is mm_matrix


def test_round_trips_through_from_rows() -> None:
    revived = MmMatrix.from_rows(mm_matrix.to_rows())
    assert revived.to_rows() == mm_matrix.to_rows()


def test_measurement_model_items_excludes_hoc_dimensions() -> None:
    assert measurement_model_items(mm) == [
        "IMAG1",
        "IMAG2",
        "IMAG3",
        "PERV1",
        "PERV2",
        "CUEX1",
        "CUEX2",
        "CUSCO",
    ]
