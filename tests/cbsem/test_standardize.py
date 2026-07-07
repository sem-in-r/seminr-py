"""Standardized solution, cor.lv, R2, and seminr's path_coef (standardize.py)."""

from __future__ import annotations

from helpers.fixtures import (
    RIDGE_TOL,
    expect_testthat_equal,
    load_fixture,
    load_mobi,
    to_matrix,
)
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import sample_covariance
from seminr.cbsem.standardize import path_coef_matrix, standardized_solution
from seminr.estimate.data import select_columns
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.relationships import paths, relationships

mobi = load_mobi()

# --- C1 CFA (no structural part): std.all lambda/theta/psi + sign normalization ---
c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
c1_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))
c1_fx = load_fixture("cbsem-C1_cfa_demo")
c1_pt = build_par_table(MmMatrix.from_measurement_model(c1_mm), item_associations=c1_am)
c1_fit = fit_ml(c1_pt, sample_covariance(select_columns(mobi, c1_pt.observed)))
c1_std = standardized_solution(c1_pt, c1_fit.matrices)

# --- C3 ECSI (full SEM): exercises beta/psi ridge, r2, pathCoef ---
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
c3_fx = load_fixture("cbsem-C3_ecsi")
c3_pt = build_par_table(
    MmMatrix.from_measurement_model(c3_mm), structural_model=c3_sm, item_associations=c3_am
)
c3_fit = fit_ml(c3_pt, sample_covariance(select_columns(mobi, c3_pt.observed)))
c3_std = standardized_solution(c3_pt, c3_fit.matrices)


class TestC1StandardizedSolution:
    def test_sign_normalized_first_loading_positive(self) -> None:
        # every latent's first =~ loading is >= 0 after normalization
        for j in range(len(c1_pt.latents)):
            col = c1_fit.matrices.lambda_[:, j]
            first = next(v for v in col if v != 0.0)
            assert first >= 0.0

    def test_matches_lavaan_std_all_lambda_theta_psi(self) -> None:
        expect_testthat_equal(c1_std.lambda_, to_matrix(c1_fx["ml"]["std"]["lambda"]))
        expect_testthat_equal(c1_std.theta, to_matrix(c1_fx["ml"]["std"]["theta"]))
        expect_testthat_equal(c1_std.psi, to_matrix(c1_fx["ml"]["std"]["psi"]))

    def test_matches_lavaan_cor_lv(self) -> None:
        expect_testthat_equal(c1_std.cor_lv, to_matrix(c1_fx["ml"]["corLv"]))


class TestC3FullSemParity:
    def test_converges_and_recovers_unstd_matrices(self) -> None:
        assert c3_fit.converged
        expect_testthat_equal(c3_fit.matrices.lambda_, to_matrix(c3_fx["ml"]["unstd"]["lambda"]))
        expect_testthat_equal(
            c3_fit.matrices.beta, to_matrix(c3_fx["ml"]["unstd"]["beta"]), RIDGE_TOL
        )
        expect_testthat_equal(
            c3_fit.matrices.psi, to_matrix(c3_fx["ml"]["unstd"]["psi"]), RIDGE_TOL
        )
        expect_testthat_equal(c3_fit.matrices.theta, to_matrix(c3_fx["ml"]["unstd"]["theta"]))
        assert abs(c3_fit.objective - c3_fx["ml"]["fitMeasures"]["fmin"]) < 5e-8

    def test_matches_lavaan_std_all(self) -> None:
        expect_testthat_equal(c3_std.lambda_, to_matrix(c3_fx["ml"]["std"]["lambda"]))
        expect_testthat_equal(c3_std.beta, to_matrix(c3_fx["ml"]["std"]["beta"]), RIDGE_TOL)
        expect_testthat_equal(c3_std.psi, to_matrix(c3_fx["ml"]["std"]["psi"]), RIDGE_TOL)
        expect_testthat_equal(c3_std.theta, to_matrix(c3_fx["ml"]["std"]["theta"]))

    def test_matches_lavaan_r2(self) -> None:
        expected = c3_fx["ml"].get("r2")
        if expected is None:  # r2 optional in older fixture shape
            return
        assert set(c3_std.r2) == {"Value", "Satisfaction", "Complaints", "Loyalty"}
        for name, value in c3_std.r2.items():
            assert abs(value - expected[name]) < 1e-4

    def test_reproduces_seminr_path_coef(self) -> None:
        pc = path_coef_matrix(c3_pt, c3_std, c3_sm)
        assert pc.rows == tuple(c3_fx["pathCoef"]["rows"])
        assert pc.cols == tuple(c3_fx["pathCoef"]["cols"])
        expect_testthat_equal(pc, to_matrix(c3_fx["pathCoef"]), RIDGE_TOL)
