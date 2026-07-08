"""M4 interaction parity with seminr, all three methods (Slice 7.1b).

Ported from ``../seminr-ts/tests/estimate/parity-interactions.test.ts``. Each of
product_indicator / orthogonal / two_stage estimates the M4 model
(Image + Expectation + Value + Image*Expectation -> Satisfaction) and matches the
R-generated fixtures at 1e-5 on paths, loadings, weights, R-squared, and the
iteration count.
"""

import pytest

from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, load_mobi, to_matrix
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import composite, constructs, multi_items
from seminr.specify.interactions import (
    interaction_term,
    orthogonal,
    product_indicator,
    two_stage,
)
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()
_sm = relationships(paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"))

_VARIANTS = [
    ("M4_interaction_product_indicator", product_indicator),
    ("M4_interaction_orthogonal", orthogonal),
    ("M4_interaction_two_stage", two_stage),
]


@pytest.mark.parametrize(("fixture_name", "method"), _VARIANTS)
def test_m4_interaction_parity(fixture_name, method):
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        interaction_term("Image", "Expectation", method),
    )
    fx = load_fixture(fixture_name)
    model = estimate_pls(_mobi, mm, _sm)

    expect_matrix_close(
        model.path_coef, to_matrix(fx["pathCoef"]), PLS_TOL, f"{fixture_name}.paths"
    )
    expect_matrix_close(
        model.outer_loadings, to_matrix(fx["outerLoadings"]), PLS_TOL, f"{fixture_name}.loadings"
    )
    expect_matrix_close(
        model.outer_weights, to_matrix(fx["outerWeights"]), PLS_TOL, f"{fixture_name}.weights"
    )
    expect_matrix_close(
        model.r_squared, to_matrix(fx["rSquared"]), PLS_TOL, f"{fixture_name}.rSquared"
    )
    assert model.iterations == fx["iterations"]
