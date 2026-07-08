"""Higher-order construct parity with seminr (Slice 8.1b).

Ported from ``../seminr-ts/tests/estimate/parity-hoc.test.ts``. M5 (two-stage HOC)
matches stage-2 paths, combined loadings/weights, R-squared, iterations, and the
first-stage model at 1e-5; M5b combines a HOC with a two-stage interaction. A
smoke test bootstraps the HOC model with fixed indices and checks the boot
arrays keep the model's matrix dimensions.
"""

import numpy as np

from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, load_mobi, to_matrix
from seminr.bootstrap import bootstrap_model
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import (
    composite,
    constructs,
    higher_composite,
    multi_items,
    single_item,
)
from seminr.specify.interactions import interaction_term, two_stage
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()


def _m5_model():
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        higher_composite("Satisfaction", ["Image", "Value"]),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    sm = relationships(
        paths(["Expectation", "Quality"], "Satisfaction"),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
    )
    return estimate_pls(_mobi, mm, sm)


def test_m5_hoc_two_stage_parity():
    fx = load_fixture("M5_hoc_two_stage")
    model = _m5_model()

    expect_matrix_close(model.path_coef, to_matrix(fx["pathCoef"]), PLS_TOL, "M5.pathCoef")
    expect_matrix_close(
        model.outer_loadings, to_matrix(fx["outerLoadings"]), PLS_TOL, "M5.outerLoadings"
    )
    expect_matrix_close(
        model.outer_weights, to_matrix(fx["outerWeights"]), PLS_TOL, "M5.outerWeights"
    )
    expect_matrix_close(model.r_squared, to_matrix(fx["rSquared"]), PLS_TOL, "M5.rSquared")
    assert model.iterations == fx["iterations"]

    assert model.first_stage_model is not None
    fs = model.first_stage_model
    first = fx["firstStage"]
    expect_matrix_close(fs.path_coef, to_matrix(first["pathCoef"]), PLS_TOL, "M5.fs.pathCoef")
    expect_matrix_close(
        fs.outer_weights, to_matrix(first["outerWeights"]), PLS_TOL, "M5.fs.outerWeights"
    )
    assert fs.iterations == first["iterations"]


def test_m5b_hoc_plus_two_stage_interaction_parity():
    fx = load_fixture("M5b_hoc_two_stage_interaction")
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5])),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2])),
        higher_composite("Nick", ["Quality", "Loyalty"]),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        interaction_term("Image", "Expectation", two_stage),
    )
    sm = relationships(
        paths(["Image", "Expectation", "Value", "Nick", "Image*Expectation"], "Satisfaction")
    )
    model = estimate_pls(_mobi, mm, sm)

    expect_matrix_close(model.path_coef, to_matrix(fx["pathCoef"]), PLS_TOL, "M5b.pathCoef")
    expect_matrix_close(
        model.outer_loadings, to_matrix(fx["outerLoadings"]), PLS_TOL, "M5b.outerLoadings"
    )
    expect_matrix_close(
        model.outer_weights, to_matrix(fx["outerWeights"]), PLS_TOL, "M5b.outerWeights"
    )
    expect_matrix_close(model.r_squared, to_matrix(fx["rSquared"]), PLS_TOL, "M5b.rSquared")


def test_hoc_bootstrap_smoke():
    model = _m5_model()
    n = _mobi.values.shape[0]
    rng = np.random.Generator(np.random.PCG64(42))
    indices = rng.integers(0, n, size=(5, n), dtype=np.intp)
    boot = bootstrap_model(model, nboot=5, indices=indices)
    assert boot.boots == 5
    assert boot.boot_paths[0].rows == model.path_coef.rows
    assert boot.boot_loadings[0].rows == model.outer_loadings.rows
    assert boot.boot_weights[0].cols == model.outer_weights.cols
