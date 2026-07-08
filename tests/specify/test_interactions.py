"""Interaction-method unit tests (Slice 7.1a).

Ported from ``../seminr-ts/tests/specify/interactions.test.ts``. Exercises the
three generation methods against the M4 fixtures (product-indicator items,
orthogonal residuals + ortho_coefs, two-stage score column), the
``interaction_term``/``quadratic_term`` builders (incl. quadratic's two_stage
default and the ``Image*Image`` name), and the raw-SD interaction-score
adjustment on a hand-built case.
"""

import numpy as np

from helpers.fixtures import PLS_TOL, load_fixture, load_mobi, to_matrix
from seminr.estimate.data import Dataset, select_columns
from seminr.estimate.schemes import path_weighting
from seminr.estimate.simple_pls import adjust_interaction
from seminr.math.named_matrix import NamedMatrix
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import composite, constructs, multi_items
from seminr.specify.interactions import (
    InteractionContext,
    InteractionResult,
    interaction_term,
    orthogonal,
    product_indicator,
    quadratic_term,
    two_stage,
)
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()

_base_mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    composite("Expectation", multi_items("CUEX", [1, 2, 3])),
    composite("Value", multi_items("PERV", [1, 2])),
    composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_m4_sm = SmMatrix.from_rows(
    relationships(paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"))
)
_measured_items = [
    *multi_items("IMAG", [1, 2, 3, 4, 5]),
    *multi_items("CUEX", [1, 2, 3]),
    *multi_items("PERV", [1, 2]),
    *multi_items("CUSA", [1, 2, 3]),
]


def _ctx() -> InteractionContext:
    return InteractionContext(
        data=select_columns(_mobi, _measured_items),
        mm_matrix=MmMatrix.from_measurement_model(_base_mm),
        structural_model=_m4_sm,
        inner_weights=path_weighting,
    )


def _columns_of(result: InteractionResult) -> dict[str, np.ndarray]:
    return {c: result.data.values[:, j] for j, c in enumerate(result.data.columns)}


def _expect_head_matches(actual: dict[str, np.ndarray], head: NamedMatrix) -> None:
    for j, col in enumerate(head.cols):
        assert col in actual, f"column {col} missing"
        for i in range(len(head.rows)):
            assert abs(actual[col][i] - head.values[i, j]) < PLS_TOL, f"{col} row {i + 1}"


def test_product_indicator_generates_scaled_pairwise_products():
    fx = load_fixture("M4_interaction_product_indicator")
    result = product_indicator("Image", "Expectation")(_ctx())
    assert result.name == "Image*Expectation"
    assert list(result.data.columns) == fx["interactionItemNames"]
    assert result.data.columns[0] == "IMAG1*CUEX1"
    assert all(r.construct == "Image*Expectation" and r.type == "A" for r in result.mm)
    _expect_head_matches(_columns_of(result), to_matrix(fx["interactionDataHead"]))


def test_orthogonal_replaces_products_with_residuals():
    fx = load_fixture("M4_interaction_orthogonal")
    result = orthogonal("Image", "Expectation")(_ctx())
    assert list(result.data.columns) == fx["interactionItemNames"]
    _expect_head_matches(_columns_of(result), to_matrix(fx["interactionDataHead"]))


def test_orthogonal_keeps_regression_coefficients():
    fx = load_fixture("M4_interaction_orthogonal")
    result = orthogonal("Image", "Expectation")(_ctx())
    assert result.ortho_coefs is not None
    for item, coefs in fx["orthoCoefs"].items():
        for name, value in coefs.items():
            assert abs(result.ortho_coefs[item][name] - value) < PLS_TOL, (
                f"orthoCoefs[{item}][{name}]"
            )


def test_two_stage_creates_single_score_product_column():
    fx = load_fixture("M4_interaction_two_stage")
    result = two_stage("Image", "Expectation")(_ctx())
    assert list(result.data.columns) == ["Image*Expectation_intxn"]
    assert list(result.data.columns) == fx["interactionItemNames"]
    _expect_head_matches(_columns_of(result), to_matrix(fx["interactionDataHead"]))


def test_interaction_term_builds_named_spec():
    spec = interaction_term("Image", "Expectation")
    assert spec.kind == "interaction"
    assert spec.name == "Image*Expectation"


def test_quadratic_term_is_construct_with_itself():
    assert quadratic_term("Image").name == "Image*Image"


def test_quadratic_term_defaults_to_two_stage():
    assert quadratic_term("Image").method_name == "two_stage"


def test_interaction_term_records_method_name_and_weights():
    named = interaction_term("Image", "Expectation", two_stage)
    assert named.name == "Image*Expectation"
    assert named.method_name == "two_stage"
    assert named.weights == "correlation_weights"


def test_quadratic_term_accepts_explicit_method():
    named = quadratic_term("Image", product_indicator)
    assert named.name == "Image*Image"
    assert named.method_name == "product_indicator"


def test_adjust_interaction_scales_by_loading_weighted_raw_sds():
    mm = MmMatrix.from_measurement_model(constructs(composite("A*B", ["p1", "p2"])))
    # raw items p1 (sd 2) and p2 (sd 4); loadings 0.5 and 1
    obs = Dataset(("p1", "p2"), np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]]))
    loadings = NamedMatrix(("p1", "p2"), ("A*B",), np.array([[0.5], [1.0]]))
    scores = np.array([[1.0], [2.0], [3.0]])
    adjusted = adjust_interaction(["A*B"], mm, loadings, scores, obs)
    # adjustment = (2*0.5 + 4*1) / (0.5 + 1) = 5 / 1.5
    factor = 5 / 1.5
    assert np.allclose(adjusted[:, 0], [factor, 2 * factor, 3 * factor])
