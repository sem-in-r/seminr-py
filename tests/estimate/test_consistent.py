"""PLSc consistency correction: rho_A and the M3 reflective-model parity (Slice 5).

Ported from ``../seminr-ts/tests/estimate/consistent.test.ts``. ``rho_A`` per
construct matches the M3 fixture; ``estimate_pls`` auto-applies PLSc whenever a
reflective ("C") construct is present, so M3's paths/loadings/weights/rSquared
match the R fixture and differ measurably from the uncorrected composite fit.
"""

from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, load_mobi, to_matrix
from seminr.estimate.consistent import rho_a
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import composite, constructs, multi_items, reflective
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()

_reflective_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_composite_mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    composite("Expectation", multi_items("CUEX", [1, 2, 3])),
    composite("Value", multi_items("PERV", [1, 2])),
    composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))


def test_rho_a_matches_m3_fixture():
    fx = load_fixture("M3_reflective_plsc")
    model = estimate_pls(_mobi, _reflective_mm, _sm)
    rho = rho_a(model, model.constructs)
    expect_matrix_close(rho, to_matrix(fx["rhoA"]), PLS_TOL, "M3.rhoA")


def test_m3_plsc_parity_with_seminr():
    fx = load_fixture("M3_reflective_plsc")
    model = estimate_pls(_mobi, _reflective_mm, _sm)
    expect_matrix_close(model.path_coef, to_matrix(fx["pathCoef"]), PLS_TOL, "M3.pathCoef")
    expect_matrix_close(
        model.outer_loadings, to_matrix(fx["outerLoadings"]), PLS_TOL, "M3.outerLoadings"
    )
    expect_matrix_close(
        model.outer_weights, to_matrix(fx["outerWeights"]), PLS_TOL, "M3.outerWeights"
    )
    expect_matrix_close(model.r_squared, to_matrix(fx["rSquared"]), PLS_TOL, "M3.rSquared")
    assert model.iterations == fx["iterations"]


def test_plsc_differs_from_uncorrected_composite():
    raw = estimate_pls(_mobi, _composite_mm, _sm)
    corrected = estimate_pls(_mobi, _reflective_mm, _sm)
    diff = abs(
        raw.path_coef.get("Image", "Satisfaction")
        - corrected.path_coef.get("Image", "Satisfaction")
    )
    assert diff > 1e-3
