"""Failing tests for model-specification validation (Slice 3.1c).

Ported from ``../seminr-ts/tests/model/validate.test.ts``.
"""

import pytest

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.model.validate import assess_model_specification, validate_single_item_mode_b
from seminr.specify.constructs import (
    composite,
    constructs,
    multi_items,
    regression_weights,
    single_item,
)
from seminr.specify.relationships import paths, relationships

mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2])),
    composite("Expectation", multi_items("CUEX", [1, 2])),
    composite("Satisfaction", multi_items("CUSA", [1, 2])),
)
data_columns = ["IMAG1", "IMAG2", "CUEX1", "CUEX2", "CUSA1", "CUSA2"]


def test_accepts_well_specified_model() -> None:
    sm = SmMatrix.from_rows(relationships(paths(["Image", "Expectation"], "Satisfaction")))
    assess_model_specification(mm, sm, data_columns)  # does not raise


def test_rejects_structural_construct_missing_from_mm() -> None:
    sm = SmMatrix.from_rows(relationships(paths("Imagine", "Satisfaction")))
    with pytest.raises(ValueError, match="construct names"):
        assess_model_specification(mm, sm, data_columns)


def test_ignores_interactions_in_spelling_check_but_requires_direct_effects() -> None:
    sm_ok = SmMatrix.from_rows(
        relationships(paths(["Image", "Expectation", "Image*Expectation"], "Satisfaction"))
    )
    assess_model_specification(mm, sm_ok, data_columns)  # does not raise

    sm_missing = SmMatrix.from_rows(
        relationships(paths(["Image", "Image*Expectation"], "Satisfaction"))
    )
    with pytest.raises(ValueError, match="direct effects"):
        assess_model_specification(mm, sm_missing, data_columns)


def test_rejects_construct_name_colliding_with_item_name() -> None:
    colliding_mm = constructs(
        composite("IMAG1", multi_items("IMAG", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2])),
    )
    sm = SmMatrix.from_rows(relationships(paths("IMAG1", "Satisfaction")))
    with pytest.raises(ValueError, match="collide"):
        assess_model_specification(colliding_mm, sm, data_columns)


def test_rejects_indicator_missing_from_data_columns() -> None:
    sm = SmMatrix.from_rows(relationships(paths(["Image", "Expectation"], "Satisfaction")))
    with pytest.raises(ValueError, match="mismatch"):
        assess_model_specification(mm, sm, ["IMAG1", "IMAG2", "CUEX1", "CUEX2"])


def test_single_item_mode_b_rejected() -> None:
    bad_mm = MmMatrix.from_measurement_model(
        constructs(composite("Complaints", single_item("CUSCO"), regression_weights))
    )
    with pytest.raises(ValueError, match=r"single item.*mode B"):
        validate_single_item_mode_b(bad_mm)


def test_single_item_mode_a_accepted() -> None:
    ok_mm = MmMatrix.from_measurement_model(
        constructs(composite("Complaints", single_item("CUSCO")))
    )
    validate_single_item_mode_b(ok_mm)  # does not raise
