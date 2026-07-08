"""MLR robust layer parity (Slice 17, tasks 17.1a/17.1b).

Ports ``../seminr-ts/tests/cbsem/robust.test.ts``: the sandwich (robust.huber.white)
SEs on parameterEstimates + standardizedSolution, the Yuan-Bentler-Mplus scaled
chisq, and the ``.scaled``/``.robust`` fit-measure columns -- all vs the ``mlr``
key of the R-generated fixtures. Plus 17.1a unit tests for the observed-info
Hessian, the casewise-score meat (diagonal-halving), and the sandwich identity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from helpers.fixtures import load_fixture, load_mobi
from seminr.cbsem.estimate_cbsem import CbsemModel, estimate_cbsem
from seminr.cbsem.estimate_cfa import CfaModel, estimate_cfa
from seminr.cbsem.ml_fit import ml_gradient
from seminr.cbsem.robust import (
    a1_matrix,
    casewise_scores,
    gamma_matrix,
    observed_information,
    robust_layer,
)
from seminr.cbsem.sigma import implied_sigma
from seminr.cbsem.standard_errors import delta_matrix
from seminr.estimate.data import Dataset
from seminr.math.solve import inverse
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.interactions import (
    interaction_term,
    product_indicator,
    two_stage,
)
from seminr.specify.reflective import higher_reflective
from seminr.specify.relationships import paths, relationships
from seminr.summarize import summarize

mobi = load_mobi()

# C3 ECSI sits on a flat ridge (plan Q7): the observed-information Hessian and
# casewise scores there are optimum-position-sensitive, bounding robust-SE parity
# at ~4e-4 rel even though well-conditioned models agree to 1e-4 and
# position-insensitive quantities (Gamma, A1, baseline scaling) to 1e-11.
RIDGE_SE_TOL = 5e-4


def _to_close(digits: int) -> float:
    """``toBeCloseTo(x, digits)`` absolute tolerance: ``0.5 * 10**-digits``."""
    return 0.5 * 10.0 ** (-digits)


def expect_rel_close(actual: float, expected: float, tol: float) -> None:
    denom = max(abs(expected), 1e-12)
    if abs(actual - expected) / denom >= tol:
        raise AssertionError(f"|{actual} - {expected}| / {denom} >= {tol}")


# ---------------------------------------------------------------------------
# model setups (identical to the estimateCbsem/summarize parity tests)
# ---------------------------------------------------------------------------

_c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
_c1_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

_c3_cfa_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
)
_c3_cfa_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

_c3_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    reflective("Complaints", single_item("CUSCO")),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
)
_c3_am = associations(item_errors(["PERQ1", "PERQ2"], "IMAG1"))
_c3_sm = relationships(
    paths(["Image", "Quality"], ["Value", "Satisfaction"]),
    paths(["Value", "Satisfaction"], ["Complaints", "Loyalty"]),
    paths("Complaints", "Loyalty"),
)

_c2_mm = [*_c1_mm, interaction_term("Image", "Expectation", product_indicator)]
_c2_sm = relationships(
    paths(["Image", "Expectation"], ["Value", "Loyalty"]),
    paths(["Complaints", "Image*Expectation"], "Loyalty"),
)

_c4_partial_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", single_item("CUEX3")),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_c4_sm = relationships(
    paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"),
)
_c4_mm = [*_c4_partial_mm, interaction_term("Image", "Expectation", two_stage)]

_c5_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    higher_reflective("ImageSat", ["Image", "Satisfaction"]),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
)
_c5_sm = relationships(paths(["ImageSat", "Satisfaction", "Expectation"], "Loyalty"))


# Models built once at module load (mirrors seminr-ts' top-level awaits).
_c1_model = estimate_cfa(mobi, _c1_mm, _c1_am, estimator="MLR")
_c3_cfa_model = estimate_cfa(mobi, _c3_cfa_mm, _c3_cfa_am, estimator="MLR")
_c3_model = estimate_cbsem(mobi, _c3_mm, _c3_sm, _c3_am, estimator="MLR")
_c2_model = estimate_cbsem(mobi, _c2_mm, _c2_sm, _c1_am, estimator="MLR")
_c4_model = estimate_cbsem(mobi, _c4_mm, _c4_sm, estimator="MLR")
_c5_model = estimate_cbsem(mobi, _c5_mm, _c5_sm, estimator="MLR")


# ---------------------------------------------------------------------------
# comparison helpers (ported from robust.test.ts)
# ---------------------------------------------------------------------------


def expect_robust_partable_ses(
    model: CfaModel | CbsemModel, lav: dict[str, Any], se_tol: float = 1e-4
) -> None:
    """Robust parameter-table SEs vs the fixture parTable (free rows only)."""
    robust = model.estimation.robust
    assert robust is not None
    pt = lav["parTable"]
    for i in range(len(pt["free"])):
        if pt["free"][i] > 0:
            expect_rel_close(robust.se[pt["free"][i] - 1], pt["se"][i], se_tol)


def expect_robust_tables(
    model: CfaModel | CbsemModel,
    lav: dict[str, Any],
    se_tol: float = 1e-4,
    p_digits: int = 5,
) -> None:
    """Robust solution tables via summarize (estimates + standardized)."""
    summary = summarize(model)
    pe = lav["parameterEstimates"]
    assert len(summary.estimates) == len(pe["lhs"])
    for i, row in enumerate(summary.estimates):
        assert row.lhs == pe["lhs"][i]
        assert row.rhs == pe["rhs"][i]
        assert abs(row.est - pe["est"][i]) < _to_close(4)
        if row.se > 0:
            expect_rel_close(row.se, pe["se"][i], se_tol)
            assert row.z is not None and abs(row.z - pe["z"][i]) < _to_close(2)
            assert row.pvalue is not None
            assert abs(row.pvalue - pe["pvalue"][i]) < _to_close(p_digits)
            # CI-bound error is driven by the SE error, so scale the tolerance by
            # the parameter's magnitude (ridge variances reach |est| ~ 15).
            ci_tol = 2.5 * se_tol * max(abs(row.est), row.se, 1)
            assert abs(row.ci_lower - pe["ci.lower"][i]) < ci_tol
            assert abs(row.ci_upper - pe["ci.upper"][i]) < ci_tol

    ss = lav["standardizedSolution"]
    assert len(summary.solution) == len(ss["lhs"])
    for i, row in enumerate(summary.solution):
        assert abs(row.est_std - ss["est.std"][i]) < _to_close(4)
        se_fx = ss["se"][i]
        if se_fx > 0:
            expect_rel_close(row.se, se_fx, se_tol)
        else:
            # Fixed rows (e.g. single-item residuals): lavaan reports exactly 0;
            # our delta-method Jacobian leaves numerical dust.
            assert row.se < 1e-6


def expect_robust_fit(
    model: CfaModel | CbsemModel,
    lav: dict[str, Any],
    rel_tol: float = 1e-4,
    p_digits: int = 5,
) -> None:
    """All YB-Mplus scaled/robust fit columns vs mlr.fitMeasures."""
    fit = model.estimation.fit_measures
    fx = lav["fitMeasures"]

    assert abs(fit["df.scaled"] - fx["df.scaled"]) < _to_close(8)
    assert abs(fit["baseline.df.scaled"] - fx["baseline.df.scaled"]) < _to_close(8)
    for key in (
        "pvalue.scaled",
        "baseline.pvalue.scaled",
        "rmsea.pvalue.scaled",
        "rmsea.notclose.pvalue.scaled",
        "rmsea.pvalue.robust",
        "rmsea.notclose.pvalue.robust",
    ):
        assert abs(fit[key] - fx[key]) < _to_close(p_digits), key

    for key in (
        "chisq.scaled",
        "chisq.scaling.factor",
        "baseline.chisq.scaled",
        "baseline.chisq.scaling.factor",
        "scaling.factor.h1",
        "scaling.factor.h0",
        "cfi.scaled",
        "tli.scaled",
        "cfi.robust",
        "tli.robust",
        "nnfi.scaled",
        "rfi.scaled",
        "nfi.scaled",
        "pnfi.scaled",
        "ifi.scaled",
        "rni.scaled",
        "nnfi.robust",
        "rni.robust",
        "rmsea.scaled",
        "rmsea.ci.lower.scaled",
        "rmsea.ci.upper.scaled",
        "rmsea.robust",
        "rmsea.ci.lower.robust",
        "rmsea.ci.upper.robust",
    ):
        ref = fx[key]
        if ref is None or (isinstance(ref, float) and math.isnan(ref)):
            continue
        expect_rel_close(fit[key], ref, rel_tol)


# ---------------------------------------------------------------------------
# 17.1a unit tests: observed info, casewise-score meat, sandwich identity
# ---------------------------------------------------------------------------


class TestObservedInformation:
    def test_symmetric_and_matches_gradient_jacobian(self) -> None:
        est = _c1_model.estimation
        obs = observed_information(est.par_table, est.sample_cov, est.fit.theta)
        # exactly symmetric (seminr-ts symmetrizes)
        assert np.allclose(obs, obs.T, atol=0.0, rtol=0.0)

        # numeric Hessian of the analytic gradient: reproduce via an independent
        # 2-point central difference and compare (validates it IS d g / d theta).
        theta = np.asarray(est.fit.theta, dtype=np.float64)
        npar = len(theta)
        h = 1e-5
        ref = np.zeros((npar, npar))
        for j in range(npar):
            up = theta.copy()
            dn = theta.copy()
            up[j] += h
            dn[j] -= h
            gj = (
                ml_gradient(est.par_table, est.sample_cov, up)
                - ml_gradient(est.par_table, est.sample_cov, dn)
            ) / (2 * h)
            ref[:, j] = gj
        ref = (ref + ref.T) / 2
        assert np.allclose(obs, ref, rtol=1e-3, atol=1e-5)


class TestCasewiseScores:
    def test_diagonal_columns_halved(self) -> None:
        data = Dataset(("a", "b"), np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
        sigma_inv = np.array([[2.0, 0.5], [0.5, 1.0]])
        means = np.array([3.0, 4.0])
        sc = casewise_scores(data, sigma_inv, means)
        assert sc.shape == (3, 3)  # vech pairs (0,0),(1,0),(1,1)
        # centered row (Yc = 0): diagonal cols = -sigmaInv_jj / 2, off-diag = -sigmaInv_10
        assert np.allclose(sc[1], [-1.0, -0.5, -0.5])
        # first row: W = [-5, -3]; (0,0)=(25-2)/2, (1,0)=15-0.5, (1,1)=(9-1)/2
        assert np.allclose(sc[0], [11.5, 14.5, 4.0])


class TestSandwichIdentity:
    def test_vcov_reconstructs_from_pieces(self) -> None:
        est = _c1_model.estimation
        pt, s, fit = est.par_table, est.sample_cov, est.fit
        n = est.n
        p = s.shape[0]
        pstar = p * (p + 1) // 2
        df = pstar - len(fit.theta)

        e_inv = inverse(observed_information(pt, s, fit.theta))
        sigma_inv = inverse(implied_sigma(fit.matrices))
        means = np.asarray(_c1_model.data.values).mean(axis=0)
        sc = casewise_scores(_c1_model.data, sigma_inv, means)
        delta = delta_matrix(pt, fit.matrices)
        sc_theta = sc @ delta
        b0 = sc_theta.T @ sc_theta / n
        vcov_expected = e_inv @ b0 @ e_inv / n

        layer = robust_layer(pt, fit, s, _c1_model.data)
        assert np.allclose(layer.vcov, vcov_expected, rtol=1e-10, atol=1e-14)
        assert np.allclose(layer.se, np.sqrt(np.maximum(np.diag(layer.vcov), 0.0)))
        # scaling factor c = trace.UGamma / df
        assert abs(layer.scaling_factor - layer.trace_u_gamma / df) < 1e-12
        assert abs(layer.trace_u_gamma - (layer.trace_h1 - layer.trace_h0)) < 1e-9

    def test_gamma_and_a1_are_symmetric(self) -> None:
        gamma = gamma_matrix(_c1_model.data)
        a1 = a1_matrix(inverse(_c1_model.estimation.sample_cov))
        assert np.allclose(gamma, gamma.T)
        assert np.allclose(a1, a1.T)


# ---------------------------------------------------------------------------
# estimator option (task 17.2 default flip)
# ---------------------------------------------------------------------------


class TestEstimatorOption:
    def test_explicit_ml_has_no_robust_or_scaled(self) -> None:
        model = estimate_cfa(mobi, _c3_cfa_mm, _c3_cfa_am, estimator="ML")
        assert model.estimation.estimator == "ML"
        assert model.estimation.robust is None
        assert "chisq.scaled" not in model.estimation.fit_measures

    def test_defaults_to_mlr(self) -> None:
        model = estimate_cfa(mobi, _c3_cfa_mm, _c3_cfa_am)
        assert model.estimation.estimator == "MLR"
        assert model.estimation.robust is not None
        assert "chisq.scaled" in model.estimation.fit_measures

    def test_mlr_point_estimates_equal_ml(self) -> None:
        ml = estimate_cfa(mobi, _c3_cfa_mm, _c3_cfa_am, estimator="ML")
        mlr = estimate_cfa(mobi, _c3_cfa_mm, _c3_cfa_am, estimator="MLR")
        assert abs(mlr.estimation.fit.objective - ml.estimation.fit.objective) < 5e-11
        assert np.allclose(mlr.estimation.fit.theta, ml.estimation.fit.theta, atol=5e-9)


# ---------------------------------------------------------------------------
# 17.1b parity: robust SEs (robust.huber.white sandwich)
# ---------------------------------------------------------------------------


class TestRobustSes:
    def test_c1_demo_cfa(self) -> None:
        fx = load_fixture("cbsem-C1_cfa_demo")
        expect_robust_partable_ses(_c1_model, fx["mlr"])
        expect_robust_tables(_c1_model, fx["mlr"])

    def test_c3_doc_cfa(self) -> None:
        fx = load_fixture("cbsem-C3_cfa_doc")
        expect_robust_partable_ses(_c3_cfa_model, fx["mlr"])
        expect_robust_tables(_c3_cfa_model, fx["mlr"])

    def test_c3_ecsi_sem_ridge(self) -> None:
        fx = load_fixture("cbsem-C3_ecsi")
        expect_robust_partable_ses(_c3_model, fx["mlr"], RIDGE_SE_TOL)
        expect_robust_tables(_c3_model, fx["mlr"], RIDGE_SE_TOL, 3)

    def test_c2_pi_interaction(self) -> None:
        fx = load_fixture("cbsem-C2_demo_pi_interaction")
        expect_robust_partable_ses(_c2_model, fx["mlr"])

    def test_c4_two_stage(self) -> None:
        fx = load_fixture("cbsem-C4_intxn_2stage")
        expect_robust_partable_ses(_c4_model, fx["mlr"])

    def test_c5_higher_order(self) -> None:
        fx = load_fixture("cbsem-C5_hoc")
        expect_robust_partable_ses(_c5_model, fx["mlr"])


# ---------------------------------------------------------------------------
# 17.1b parity: scaled/robust fit measures (Yuan-Bentler-Mplus)
# ---------------------------------------------------------------------------


class TestScaledRobustFit:
    def test_c1_demo_cfa(self) -> None:
        fx = load_fixture("cbsem-C1_cfa_demo")
        expect_robust_fit(_c1_model, fx["mlr"])

    def test_c3_doc_cfa(self) -> None:
        fx = load_fixture("cbsem-C3_cfa_doc")
        expect_robust_fit(_c3_cfa_model, fx["mlr"])

    def test_c3_ecsi_sem_ridge(self) -> None:
        fx = load_fixture("cbsem-C3_ecsi")
        expect_robust_fit(_c3_model, fx["mlr"], 2e-4, 3)

    def test_c2_pi_interaction(self) -> None:
        fx = load_fixture("cbsem-C2_demo_pi_interaction")
        expect_robust_fit(_c2_model, fx["mlr"])

    def test_c4_two_stage(self) -> None:
        fx = load_fixture("cbsem-C4_intxn_2stage")
        expect_robust_fit(_c4_model, fx["mlr"])

    def test_c5_higher_order(self) -> None:
        fx = load_fixture("cbsem-C5_hoc")
        expect_robust_fit(_c5_model, fx["mlr"])


class TestPlainFitMeasuresForScaledFamily:
    def test_c3_ecsi_plain_extras(self) -> None:
        fx = load_fixture("cbsem-C3_ecsi")
        model = estimate_cbsem(mobi, _c3_mm, _c3_sm, _c3_am, estimator="ML")
        fit = model.estimation.fit_measures
        for key in ("nnfi", "rfi", "nfi", "pnfi", "ifi", "rni"):
            expect_rel_close(fit[key], fx["ml"]["fitMeasures"][key], 1e-5)
        assert fit["rmsea.ci.level"] == 0.9
        assert fit["rmsea.close.h0"] == 0.05
        assert fit["rmsea.notclose.h0"] == 0.08
        ml_fx = fx["ml"]["fitMeasures"]
        assert abs(fit["rmsea.notclose.pvalue"] - ml_fx["rmsea.notclose.pvalue"]) < _to_close(5)
