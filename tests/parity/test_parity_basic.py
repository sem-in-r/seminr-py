"""M1 + M2 composite-model parity with seminr (Slice 4.1c).

Ported from ``../seminr-ts/tests/estimate/parity-basic.test.ts``. All exported
estimates match the R-generated fixtures at 1e-5: path coefficients, outer
loadings/weights, R-squared, iteration count, the first five construct-score
rows, and per-construct |score| column-mean checksums.
"""

import numpy as np

from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, load_mobi, to_matrix
from seminr.estimate.estimate_pls import estimate_pls
from seminr.math.named_matrix import NamedMatrix
from seminr.specify.constructs import (
    composite,
    constructs,
    multi_items,
    regression_weights,
    single_item,
)
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()


def _expect_model_matches_fixture(model, fx, label):
    expect_matrix_close(model.path_coef, to_matrix(fx["pathCoef"]), PLS_TOL, f"{label}.pathCoef")
    expect_matrix_close(
        model.outer_loadings, to_matrix(fx["outerLoadings"]), PLS_TOL, f"{label}.outerLoadings"
    )
    expect_matrix_close(
        model.outer_weights, to_matrix(fx["outerWeights"]), PLS_TOL, f"{label}.outerWeights"
    )
    expect_matrix_close(model.r_squared, to_matrix(fx["rSquared"]), PLS_TOL, f"{label}.rSquared")
    assert model.iterations == fx["iterations"]

    head_expected = to_matrix(fx["constructScoresHead"])
    head_actual = NamedMatrix(
        head_expected.rows,
        model.construct_scores.cols,
        model.construct_scores.values[:5, :],
    )
    expect_matrix_close(head_actual, head_expected, PLS_TOL, f"{label}.constructScoresHead")

    for col, expected in fx["constructScoresAbsMean"].items():
        j = model.construct_scores.cols.index(col)
        abs_mean = float(np.mean(np.abs(model.construct_scores.values[:, j])))
        assert abs(abs_mean - expected) < PLS_TOL, f"{label}.absMean[{col}]"


def test_m1_basic_composite_parity():
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2]), regression_weights),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))
    fx = load_fixture("M1_basic_composite")
    model = estimate_pls(_mobi, mm, sm)
    _expect_model_matches_fixture(model, fx, "M1")


def test_m2_full_ecsi_parity():
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    sm = relationships(
        paths("Image", ["Expectation", "Satisfaction", "Loyalty"]),
        paths("Expectation", ["Quality", "Value", "Satisfaction"]),
        paths("Quality", ["Value", "Satisfaction"]),
        paths("Value", ["Satisfaction"]),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
        paths("Complaints", ["Loyalty"]),
    )
    fx = load_fixture("M2_full_ecsi")
    model = estimate_pls(_mobi, mm, sm)
    _expect_model_matches_fixture(model, fx, "M2")
