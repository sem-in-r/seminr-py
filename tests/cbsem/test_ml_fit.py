"""ML objective, analytic gradient, and cold-start fit parity (ml_fit.py)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from cbsem.support import fixture_free_estimates
from helpers.fixtures import expect_testthat_equal, load_fixture, load_mobi, to_matrix
from seminr.cbsem.ml_fit import fit_ml, ml_gradient, ml_objective, starting_values
from seminr.cbsem.partable import CbsemParTable, build_par_table
from seminr.cbsem.sigma import implied_sigma, sample_covariance
from seminr.estimate.data import select_columns
from seminr.model.mm_matrix import MmMatrix
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    constructs,
    multi_items,
    reflective,
    single_item,
)

c3cfa_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
)
c3cfa_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
c1_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

mobi = load_mobi()
c3cfa_fx = load_fixture("cbsem-C3_cfa_doc")
c1_fx = load_fixture("cbsem-C1_cfa_demo")
c3cfa_pt = build_par_table(MmMatrix.from_measurement_model(c3cfa_mm), item_associations=c3cfa_am)
c1_pt = build_par_table(MmMatrix.from_measurement_model(c1_mm), item_associations=c1_am)


def _numeric_gradient(
    f, theta: npt.NDArray[np.float64], h: float = 1e-6
) -> npt.NDArray[np.float64]:
    out = np.zeros_like(theta)
    for i in range(len(theta)):
        up = theta.copy()
        dn = theta.copy()
        up[i] += h
        dn[i] -= h
        out[i] = (f(up) - f(dn)) / (2 * h)
    return out


class TestSampleAndObjective:
    def test_reproduces_lavaan_fmin_c3_doc_cfa(self) -> None:
        s = sample_covariance(select_columns(mobi, c3cfa_pt.observed))
        theta = np.array(fixture_free_estimates(c3cfa_fx), dtype=np.float64)
        assert abs(ml_objective(c3cfa_pt, s, theta) - c3cfa_fx["ml"]["fitMeasures"]["fmin"]) < 5e-10

    def test_reproduces_lavaan_fmin_with_association_only_vars_c1(self) -> None:
        s = sample_covariance(select_columns(mobi, c1_pt.observed))
        theta = np.array(fixture_free_estimates(c1_fx), dtype=np.float64)
        assert abs(ml_objective(c1_pt, s, theta) - c1_fx["ml"]["fitMeasures"]["fmin"]) < 5e-10

    def test_returns_positive_infinity_for_non_pd_sigma(self) -> None:
        s = sample_covariance(select_columns(mobi, c3cfa_pt.observed))
        theta = starting_values(c3cfa_pt, s).copy()
        for i, fp in enumerate(c3cfa_pt.free_params):
            if fp.matrix == "theta":
                theta[i] = 0.0
        assert ml_objective(c3cfa_pt, s, theta) == math.inf


class TestMlGradient:
    def test_matches_central_difference_at_starts_c3_doc_cfa(self) -> None:
        s = sample_covariance(select_columns(mobi, c3cfa_pt.observed))
        theta = starting_values(c3cfa_pt, s)
        analytic = ml_gradient(c3cfa_pt, s, theta)
        numeric = _numeric_gradient(lambda t: ml_objective(c3cfa_pt, s, t), theta)
        np.testing.assert_allclose(analytic, numeric, atol=1e-6)

    def test_matches_numeric_gradient_away_from_optimum_c1(self) -> None:
        s = sample_covariance(select_columns(mobi, c1_pt.observed))
        base = np.array(fixture_free_estimates(c1_fx), dtype=np.float64)
        theta = base + np.array([0.017 * ((i % 3) - 1) for i in range(len(base))])
        analytic = ml_gradient(c1_pt, s, theta)
        numeric = _numeric_gradient(lambda t: ml_objective(c1_pt, s, t), theta)
        np.testing.assert_allclose(analytic, numeric, atol=1e-6)

    def test_vanishes_at_lavaan_optimum_c3_doc_cfa(self) -> None:
        s = sample_covariance(select_columns(mobi, c3cfa_pt.observed))
        g = ml_gradient(c3cfa_pt, s, np.array(fixture_free_estimates(c3cfa_fx)))
        assert np.max(np.abs(g)) < 1e-5


def _check_fit(pt: CbsemParTable, fx: dict) -> None:
    s = sample_covariance(select_columns(mobi, pt.observed))
    fit = fit_ml(pt, s)
    assert fit.converged
    expect_testthat_equal(fit.matrices.lambda_, to_matrix(fx["ml"]["unstd"]["lambda"]))
    expect_testthat_equal(fit.matrices.theta, to_matrix(fx["ml"]["unstd"]["theta"]))
    expect_testthat_equal(fit.matrices.psi, to_matrix(fx["ml"]["unstd"]["psi"]))
    assert abs(fit.objective - fx["ml"]["fitMeasures"]["fmin"]) < 5e-9
    sigma = implied_sigma(fit.matrices)
    assert abs(sigma[0, 1] - sigma[1, 0]) < 1e-12


class TestFitMlParity:
    def test_recovers_c3_doc_cfa_from_cold_start(self) -> None:
        _check_fit(c3cfa_pt, c3cfa_fx)

    def test_recovers_c1_demo_cfa_extra_observed_vars(self) -> None:
        _check_fit(c1_pt, c1_fx)
