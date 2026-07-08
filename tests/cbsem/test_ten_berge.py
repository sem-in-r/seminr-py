"""Ten Berge correlation-preserving factor scores (ten_berge.py).

Ports ``../seminr-ts/tests/cbsem/tenBerge.test.ts``: C3 doc CFA + C3 ECSI SEM
weights/scores vs seminr's ``calc_ten_berge_scores`` (N-denominator item SDs).
"""

from __future__ import annotations

import numpy as np

from helpers.fixtures import RIDGE_TOL, expect_testthat_equal, load_fixture, load_mobi, to_matrix
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import sample_covariance
from seminr.cbsem.standardize import standardized_solution
from seminr.cbsem.ten_berge import ten_berge_scores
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


def _run(fixture_name, mm, am=None, sm=None):  # type: ignore[no-untyped-def]
    fx = load_fixture(fixture_name)
    pt = build_par_table(
        MmMatrix.from_measurement_model(mm),
        structural_model=SmMatrix.from_rows(sm) if sm is not None else None,
        item_associations=am,
    )
    data = select_columns(mobi, pt.observed)
    fit = fit_ml(pt, sample_covariance(data))
    std = standardized_solution(pt, fit.matrices)
    tb = ten_berge_scores(pt, fit.matrices, std, data)
    return fx, pt, tb


def _abs_means(scores: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(scores), axis=0)


class TestTenBergeScores:
    def test_c3_doc_cfa(self) -> None:
        fx, pt, tb = _run(
            "cbsem-C3_cfa_doc",
            constructs(
                reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
                reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
                reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
            ),
            associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2")),
        )
        assert tb.weights.rows == tuple(fx["tenBerge"]["weights"]["rows"])
        assert tb.weights.cols == tuple(fx["tenBerge"]["weights"]["cols"])
        expect_testthat_equal(tb.weights, to_matrix(fx["tenBerge"]["weights"]))
        assert tb.scores.cols == tuple(pt.latents)
        expect_testthat_equal(tb.scores.values[:5], to_matrix(fx["tenBerge"]["scoresHead"]))
        abs_means = _abs_means(tb.scores.values)
        for j, latent in enumerate(pt.latents):
            assert abs(abs_means[j] - fx["tenBerge"]["scoresAbsMean"][latent]) < 5e-6

    def test_c3_ecsi_sem(self) -> None:
        fx, pt, tb = _run(
            "cbsem-C3_ecsi",
            constructs(
                reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
                reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
                reflective("Value", multi_items("PERV", [1, 2])),
                reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
                reflective("Complaints", single_item("CUSCO")),
                reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
            ),
            associations(item_errors(["PERQ1", "PERQ2"], "IMAG1")),
            relationships(
                paths(["Image", "Quality"], ["Value", "Satisfaction"]),
                paths(["Value", "Satisfaction"], ["Complaints", "Loyalty"]),
                paths("Complaints", "Loyalty"),
            ),
        )
        expect_testthat_equal(tb.weights, to_matrix(fx["tenBerge"]["weights"]), RIDGE_TOL)
        expect_testthat_equal(
            tb.scores.values[:5], to_matrix(fx["tenBerge"]["scoresHead"]), RIDGE_TOL
        )
        abs_means = _abs_means(tb.scores.values)
        for j, latent in enumerate(pt.latents):
            assert abs(abs_means[j] - fx["tenBerge"]["scoresAbsMean"][latent]) < 5e-5
