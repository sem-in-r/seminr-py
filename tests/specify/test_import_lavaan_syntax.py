"""Tests for ``csem2seminr``/``lavaan2seminr`` (lavaan-syntax import).

Port of seminr-ts ``tests/specify/importLavaanSyntax.test.ts`` (seminr
``import_lavaan_syntax.R:28-92``): a minimal parser for the ``=~``/``<~``/``~``
operators that bundles a ``specify_model`` result; ``<~`` maps to mode-B
composites (the cSEM convention), ``=~`` to reflective constructs, ``~`` to
structural paths. Parameter constraints/labels are rejected.
"""

import pytest

from helpers.fixtures import load_mobi
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import composite, constructs, mode_B, multi_items, reflective
from seminr.specify.import_lavaan_syntax import csem2seminr, lavaan2seminr
from seminr.specify.relationships import paths, relationships

# seminr's csem2seminr doc example (import_lavaan_syntax.R:15-27)
ECSI_SYNTAX = """
# Composite model
 Image <~ IMAG1 + IMAG2 + IMAG3 + IMAG4 + IMAG5
 Expectation <~ CUEX1 + CUEX2 + CUEX3
 Value  <~ PERV1  + PERV2
 Satisfaction <~ CUSA1 + CUSA2 + CUSA3

 # Structural model
 Satisfaction ~ Image + Expectation + Value """


def test_composite_operator_maps_to_mode_b() -> None:
    model = csem2seminr("Image <~ IMAG1 + IMAG2")
    assert model.kind == "specified"
    assert model.measurement_model == [composite("Image", ["IMAG1", "IMAG2"], mode_B)]


def test_reflective_operator_maps_to_reflective() -> None:
    model = csem2seminr("Image =~ IMAG1 + IMAG2 + IMAG3")
    assert model.measurement_model == [reflective("Image", ["IMAG1", "IMAG2", "IMAG3"])]


def test_structural_operator_maps_to_paths() -> None:
    model = csem2seminr(
        """
        Satisfaction <~ CUSA1
        Satisfaction ~ Image + Value
        """
    )
    assert model.structural_model == relationships(
        paths("Image", "Satisfaction"), paths("Value", "Satisfaction")
    )


def test_handles_comments_blanks_semicolons_and_continuations() -> None:
    model = csem2seminr(
        """
        # a comment
        Image <~ IMAG1 + IMAG2 +
                 IMAG3   # trailing comment
        Value <~ PERV1; Satisfaction <~ CUSA1
        """
    )
    assert model.measurement_model == [
        composite("Image", ["IMAG1", "IMAG2", "IMAG3"], mode_B),
        composite("Value", ["PERV1"], mode_B),
        composite("Satisfaction", ["CUSA1"], mode_B),
    ]


def test_merges_repeated_statements_for_same_construct() -> None:
    model = csem2seminr(
        """
        Image <~ IMAG1
        Image <~ IMAG2
        """
    )
    assert model.measurement_model == [composite("Image", ["IMAG1", "IMAG2"], mode_B)]


def test_rejects_missing_operator_and_constraint_modifiers() -> None:
    with pytest.raises(ValueError, match="operator"):
        csem2seminr("Image IMAG1 + IMAG2")
    with pytest.raises(ValueError, match=r"(?i)constraint"):
        csem2seminr("Image <~ 1*IMAG1")


def test_reproduces_directly_specified_ecsi_model_and_estimates() -> None:
    model = csem2seminr(ECSI_SYNTAX)
    direct_mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5]), mode_B),
        composite("Expectation", multi_items("CUEX", [1, 2, 3]), mode_B),
        composite("Value", multi_items("PERV", [1, 2]), mode_B),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3]), mode_B),
    )
    direct_sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))
    assert model.measurement_model == direct_mm
    assert model.structural_model == direct_sm

    mobi = load_mobi()
    imported = estimate_pls(mobi, model=model)
    direct = estimate_pls(mobi, direct_mm, direct_sm)
    assert (imported.path_coef.values == direct.path_coef.values).all()
    assert (imported.outer_loadings.values == direct.outer_loadings.values).all()


def test_lavaan2seminr_aliases_csem2seminr() -> None:
    assert lavaan2seminr is csem2seminr
