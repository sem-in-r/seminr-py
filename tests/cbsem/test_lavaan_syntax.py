"""Byte-exact lavaan model-syntax generation vs fixtures (lavaan_syntax.R)."""

from __future__ import annotations

import pytest

from helpers.fixtures import load_fixture
from seminr.cbsem.lavaan_syntax import (
    lavaan_item_associations,
    lavaan_mm_syntax,
    lavaan_model_syntax,
    lavaan_sm_syntax,
    lavaanify_name,
    unlavaanify_name,
)
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    composite,
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.reflective import higher_reflective
from seminr.specify.relationships import paths, relationships

c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
c1_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

c3_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    reflective("Complaints", single_item("CUSCO")),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
)
c3_am = associations(item_errors(["PERQ1", "PERQ2"], "IMAG1"))
c3_sm = SmMatrix.from_rows(
    relationships(
        paths(["Image", "Quality"], ["Value", "Satisfaction"]),
        paths(["Value", "Satisfaction"], ["Complaints", "Loyalty"]),
        paths("Complaints", "Loyalty"),
    )
)


class TestLavaanifyName:
    def test_maps_star_to_underscore_x_and_back(self) -> None:
        assert lavaanify_name("Image*Expectation") == "Image_x_Expectation"
        assert unlavaanify_name("Image_x_Expectation") == "Image*Expectation"
        assert lavaanify_name("Image") == "Image"


class TestLavaanMmSyntax:
    def test_errors_on_non_reflective_constructs(self) -> None:
        mm = MmMatrix.from_measurement_model(constructs(composite("Image", ["IMAG1", "IMAG2"])))
        with pytest.raises(ValueError, match="Image must be a reflective construct for a CBSEM"):
            lavaan_mm_syntax(mm)


class TestLavaanModelSyntaxParity:
    def test_reproduces_c1_cfa_byte_for_byte(self) -> None:
        fx = load_fixture("cbsem-C1_cfa_demo")
        syntax = lavaan_model_syntax(
            MmMatrix.from_measurement_model(c1_mm), item_associations=c1_am
        )
        assert syntax == fx["lavaanModel"]

    def test_reproduces_c3_cbsem_byte_for_byte(self) -> None:
        fx = load_fixture("cbsem-C3_ecsi")
        syntax = lavaan_model_syntax(
            MmMatrix.from_measurement_model(c3_mm),
            structural_model=c3_sm,
            item_associations=c3_am,
        )
        assert syntax == fx["lavaanModel"]

    def test_reproduces_c5_hoc_higher_reflective_flattens_like_reflective(self) -> None:
        fx = load_fixture("cbsem-C5_hoc")
        c5_mm = constructs(
            reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
            higher_reflective("ImageSat", ["Image", "Satisfaction"]),
            reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
            reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
        )
        c5_sm = SmMatrix.from_rows(
            relationships(paths(["ImageSat", "Satisfaction", "Expectation"], "Loyalty"))
        )
        syntax = lavaan_model_syntax(MmMatrix.from_measurement_model(c5_mm), structural_model=c5_sm)
        assert syntax == fx["lavaanModel"]
        assert "ImageSat =~ Image + Satisfaction" in syntax

    def test_reproduces_association_free_c4_first_stage_with_trailing_separator(self) -> None:
        fx = load_fixture("cbsem-C4_first_stage_cfa")
        mm = constructs(
            reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            reflective("Expectation", single_item("CUEX3")),
            reflective("Value", multi_items("PERV", [1, 2])),
            reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        )
        syntax = lavaan_model_syntax(MmMatrix.from_measurement_model(mm))
        assert syntax == fx["lavaanModel"]
        assert syntax.endswith("\n\n")
        assert "CUEX3 ~~ 0*CUEX3" in syntax


class TestBlockGenerators:
    def test_associations_block_renders_lines_under_header(self) -> None:
        assert lavaan_item_associations(c1_am) == (
            "# Residual Covariances\nCUEX3 ~~ PERQ1\nCUEX3 ~~ PERQ2\nCUEX2 ~~ IMAG1"
        )

    def test_associations_block_none_for_empty_or_absent(self) -> None:
        assert lavaan_item_associations(None) is None
        assert lavaan_item_associations([]) is None

    def test_regressions_render_one_line_per_endogenous_in_target_order(self) -> None:
        assert lavaan_sm_syntax(c3_sm) == (
            "# Regressions\nValue ~ Image + Quality\n"
            "Satisfaction ~ Image + Quality\n"
            "Complaints ~ Value + Satisfaction\n"
            "Loyalty ~ Value + Satisfaction + Complaints"
        )
