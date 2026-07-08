"""Tests for the public model-traversal helpers.

``construct_mode`` is buildable from the specification slice; the PlsModel-scoped
helpers (``all_factors``/``all_composites``/``construct_names``/``construct_items``/
``construct_type``) and the measurement-model filter ``all_non_interactions`` are
the seminr-named public accessors exposed in Slice 18 (seminr-ts ``model/helpers.ts``
+ ``constructs.ts::nonInteractionSpecs``).
"""

from evaluate.models import m1_model, m3_model, m4pi_model, m5_model
from seminr.model.helpers import (
    all_composites,
    all_factors,
    all_non_interactions,
    construct_items,
    construct_mode,
    construct_names,
    construct_type,
)
from seminr.model.mm_matrix import MmMatrix
from seminr.specify.constructs import (
    composite,
    constructs,
    interaction_specs,
    multi_items,
    regression_weights,
)


def test_construct_mode_reads_type_code() -> None:
    mm_matrix = MmMatrix.from_measurement_model(
        constructs(
            composite("Image", multi_items("IMAG", [1, 2])),
            composite("Value", multi_items("PERV", [1, 2]), regression_weights),
        )
    )
    assert construct_mode(mm_matrix, "Image") == "A"
    assert construct_mode(mm_matrix, "Value") == "B"


def test_all_factors_and_all_composites() -> None:
    m1 = m1_model()
    assert all_factors(m1) == []
    assert all_composites(m1) == ["Image", "Expectation", "Value", "Satisfaction"]

    m3 = m3_model()
    assert all_factors(m3) == ["Image", "Expectation", "Value", "Satisfaction"]
    assert all_composites(m3) == []


def test_construct_names_intersects_structural_and_measurement() -> None:
    assert construct_names(m1_model()) == ["Image", "Expectation", "Value", "Satisfaction"]


def test_construct_names_unions_first_stage_for_hoc() -> None:
    names = construct_names(m5_model())
    assert "Satisfaction" in names  # the HOC itself
    assert "Image" in names  # first-stage dimension
    assert "Value" in names


def test_construct_items_returns_measured_items() -> None:
    assert construct_items(m1_model(), "Image") == [
        "IMAG1",
        "IMAG2",
        "IMAG3",
        "IMAG4",
        "IMAG5",
    ]


def test_construct_type_reads_dsl_code_and_flags_interactions() -> None:
    m4 = m4pi_model()
    assert construct_type(m4, "Image") == "A"
    assert construct_type(m4, "Image*Expectation") == "interaction"
    assert construct_type(m3_model(), "Image") == "C"


def test_all_non_interactions_filters_interaction_constructs() -> None:
    m4 = m4pi_model()
    filtered = all_non_interactions(m4.measurement_model)
    names = [e.name for e in filtered]
    assert names == ["Image", "Expectation", "Value", "Satisfaction"]
    # the interaction spec is present in the full measurement model
    assert [e.name for e in interaction_specs(m4.measurement_model)] == ["Image*Expectation"]
