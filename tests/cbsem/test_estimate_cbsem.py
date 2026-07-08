"""End-to-end estimate_cfa / estimate_cbsem orchestration (C2/C4/C5/C6).

Ports ``../seminr-ts/tests/cbsem/estimateCbsem.test.ts`` and the point-estimate
parts of ``orthogonalInteraction.test.ts`` (C6). The MLR robust assertions in
those TS files land with Slice 17; here every model is estimated ``estimator="ML"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from helpers.fixtures import expect_testthat_equal, load_fixture, load_mobi, to_matrix
from seminr.cbsem.estimate_cbsem import CbsemModel, estimate_cbsem
from seminr.cbsem.estimate_cfa import CfaModel, estimate_cfa
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.interactions import (
    interaction_term,
    orthogonal,
    product_indicator,
    two_stage,
)
from seminr.specify.reflective import higher_reflective
from seminr.specify.relationships import paths, relationships
from seminr.summarize import summarize

mobi = load_mobi()
RIDGE = 5e-5


def _expect_scores(model: CfaModel | CbsemModel, fx: dict[str, Any], tol: float = 1e-5) -> None:
    scores = model.construct_scores
    head = to_matrix(fx["tenBerge"]["scoresHead"])
    assert scores.cols == head.cols
    expect_testthat_equal(scores.values[:5], head, tol)
    abs_means = np.mean(np.abs(scores.values), axis=0)
    for j, name in enumerate(scores.cols):
        assert abs(abs_means[j] - fx["tenBerge"]["scoresAbsMean"][name]) < 5e-4


class TestEstimateCfa:
    def test_c4_first_stage_cfa_end_to_end(self) -> None:
        fx = load_fixture("cbsem-C4_first_stage_cfa")
        model = estimate_cfa(
            mobi,
            constructs(
                reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
                reflective("Expectation", single_item("CUEX3")),
                reflective("Value", multi_items("PERV", [1, 2])),
                reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
            ),
            estimator="ML",
        )
        assert model.lavaan_model == fx["lavaanModel"]
        assert model.constructs == ["Image", "Expectation", "Value", "Satisfaction"]
        assert model.factor_loadings.rows == tuple(fx["factorLoadings"]["rows"])
        expect_testthat_equal(model.factor_loadings, to_matrix(fx["factorLoadings"]))
        expect_testthat_equal(model.item_weights, to_matrix(fx["tenBerge"]["weights"]))
        _expect_scores(model, fx)


_c2_c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
_c2_mm = [*_c2_c1_mm, interaction_term("Image", "Expectation", product_indicator)]
_c2_sm = relationships(
    paths(["Image", "Expectation"], ["Value", "Loyalty"]),
    paths(["Complaints", "Image*Expectation"], "Loyalty"),
)
_c2_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))


class TestEstimateCbsemC2:
    def test_matches_fixture(self) -> None:
        fx = load_fixture("cbsem-C2_demo_pi_interaction")
        model = estimate_cbsem(mobi, _c2_mm, _c2_sm, _c2_am, estimator="ML")

        assert model.lavaan_model == fx["lavaanModel"]
        intxn_cols = [c for c in model.data.columns if c not in mobi.columns]
        assert intxn_cols == fx["interactionItemNames"]

        m = model.estimation.fit.matrices
        expect_testthat_equal(m.lambda_, to_matrix(fx["ml"]["unstd"]["lambda"]), RIDGE)
        expect_testthat_equal(m.beta, to_matrix(fx["ml"]["unstd"]["beta"]), RIDGE)
        expect_testthat_equal(m.psi, to_matrix(fx["ml"]["unstd"]["psi"]), RIDGE)
        expect_testthat_equal(m.theta, to_matrix(fx["ml"]["unstd"]["theta"]), RIDGE)

        assert model.path_coef.rows == tuple(fx["pathCoef"]["rows"])
        assert model.path_coef.cols == tuple(fx["pathCoef"]["cols"])
        expect_testthat_equal(model.path_coef, to_matrix(fx["pathCoef"]), RIDGE)
        expect_testthat_equal(model.item_weights, to_matrix(fx["tenBerge"]["weights"]), RIDGE)
        _expect_scores(model, fx, RIDGE)


_c4_partial_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", single_item("CUEX3")),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_c4_sm = relationships(
    paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"),
)


class TestEstimateCbsemC4:
    def test_product_indicator(self) -> None:
        fx = load_fixture("cbsem-C4_intxn_pi")
        mm = [*_c4_partial_mm, interaction_term("Image", "Expectation", product_indicator)]
        model = estimate_cbsem(mobi, mm, _c4_sm, estimator="ML")
        assert model.lavaan_model == fx["lavaanModel"]
        expect_testthat_equal(model.factor_loadings, to_matrix(fx["factorLoadings"]), RIDGE)
        expect_testthat_equal(model.path_coef, to_matrix(fx["pathCoef"]), RIDGE)
        _expect_scores(model, fx, RIDGE)

    def test_two_stage(self) -> None:
        fx = load_fixture("cbsem-C4_intxn_2stage")
        mm = [*_c4_partial_mm, interaction_term("Image", "Expectation", two_stage)]
        model = estimate_cbsem(mobi, mm, _c4_sm, estimator="ML")
        assert model.lavaan_model == fx["lavaanModel"]

        intxn_cols = [c for c in model.data.columns if c not in mobi.columns]
        assert intxn_cols == ["Image_x_Expectation_intxn"]
        col_idx = model.data.columns.index("Image_x_Expectation_intxn")
        head = model.data.values[:5, col_idx : col_idx + 1]
        expect_testthat_equal(head, to_matrix(fx["interactionDataHead"]), RIDGE)

        expect_testthat_equal(model.factor_loadings, to_matrix(fx["factorLoadings"]), RIDGE)
        expect_testthat_equal(model.path_coef, to_matrix(fx["pathCoef"]), RIDGE)
        _expect_scores(model, fx, RIDGE)


class TestEstimateCbsemC5Hoc:
    def test_combined_loadings_and_paths(self) -> None:
        fx = load_fixture("cbsem-C5_hoc")
        mm = constructs(
            reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
            higher_reflective("ImageSat", ["Image", "Satisfaction"]),
            reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
            reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
        )
        sm = relationships(paths(["ImageSat", "Satisfaction", "Expectation"], "Loyalty"))
        model = estimate_cbsem(mobi, mm, sm, estimator="ML")
        assert model.lavaan_model == fx["lavaanModel"]
        assert model.factor_loadings.rows == tuple(fx["factorLoadings"]["rows"])
        assert model.factor_loadings.cols == tuple(fx["factorLoadings"]["cols"])
        expect_testthat_equal(model.factor_loadings, to_matrix(fx["factorLoadings"]), RIDGE)
        expect_testthat_equal(model.path_coef, to_matrix(fx["pathCoef"]), RIDGE)
        _expect_scores(model, fx, RIDGE)


_c6_partial_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", single_item("CUEX3")),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_c6_sm = relationships(
    paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"),
)
_c6_mm = [*_c6_partial_mm, interaction_term("Image", "Expectation", orthogonal)]


class TestEstimateCbsemC6Orthogonal:
    def test_syntax_and_orthogonalized_items(self) -> None:
        fx = load_fixture("cbsem-C6_intxn_orthogonal")
        model = estimate_cbsem(mobi, _c6_mm, _c6_sm, estimator="ML")
        assert model.lavaan_model == fx["lavaanModel"]
        intxn_cols = [c for c in model.data.columns if c not in mobi.columns]
        assert intxn_cols == fx["interactionItemNames"]
        col_idx = [model.data.columns.index(c) for c in intxn_cols]
        head = model.data.values[np.ix_(range(5), col_idx)]
        expect_testthat_equal(head, to_matrix(fx["interactionDataHead"]), RIDGE)

    def test_loadings_paths_scores(self) -> None:
        fx = load_fixture("cbsem-C6_intxn_orthogonal")
        model = estimate_cbsem(mobi, _c6_mm, _c6_sm, estimator="ML")
        expect_testthat_equal(model.factor_loadings, to_matrix(fx["factorLoadings"]), RIDGE)
        expect_testthat_equal(model.path_coef, to_matrix(fx["pathCoef"]), RIDGE)
        expect_testthat_equal(model.item_weights, to_matrix(fx["tenBerge"]["weights"]), RIDGE)

    def test_summary_reliability_and_paths(self) -> None:
        # Ports the summarizeCbsem block of seminr-ts orthogonalInteraction.test.ts:
        # the orthogonal interaction construct flows through the CBSEM summary.
        fx = load_fixture("cbsem-C6_intxn_orthogonal")
        model = estimate_cbsem(mobi, _c6_mm, _c6_sm, estimator="ML")
        summary = summarize(model)
        expected_paths = to_matrix(fx["pathsCoefficients"])
        assert summary.reliability.rows == tuple(fx["reliability"]["rows"])
        expect_testthat_equal(summary.reliability, to_matrix(fx["reliability"]), RIDGE)
        assert summary.paths_coefficients.rows == expected_paths.rows
        assert summary.paths_coefficients.cols == expected_paths.cols
        expect_testthat_equal(summary.paths_coefficients, expected_paths, RIDGE)
