"""summarize(cfa_model) / summarize(cbsem_model) structure (cbsem/summary.py).

Ports ``../seminr-ts/tests/cbsem/summarize.test.ts``: C1 CFA reliability/fit/
loadings and C2 CBSEM quality + paths tables. Robust (scaled/robust) columns are
NaN under ML until Slice 17.
"""

from __future__ import annotations

import math

from helpers.fixtures import expect_testthat_equal, load_fixture, load_mobi, to_matrix
from seminr.cbsem.estimate_cbsem import estimate_cbsem
from seminr.cbsem.estimate_cfa import estimate_cfa
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.interactions import interaction_term, product_indicator
from seminr.specify.relationships import paths, relationships
from seminr.summarize import summarize

mobi = load_mobi()

c1_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    reflective("Value", multi_items("PERV", [1, 2])),
    reflective("Complaints", single_item("CUSCO")),
)
c1_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))


class TestSummarizeCfa:
    def test_c1_reliability_fit_loadings(self) -> None:
        fx = load_fixture("cbsem-C1_cfa_demo")
        model = estimate_cfa(mobi, c1_mm, c1_am, estimator="ML")
        summary = summarize(model)
        assert summary.reliability.rows == tuple(fx["reliability"]["rows"])
        expect_testthat_equal(summary.reliability, to_matrix(fx["reliability"]))
        assert abs(summary.fit["chisq"] - fx["ml"]["fitMeasures"]["chisq"]) < 5e-5
        assert abs(summary.fit["cfi"] - fx["ml"]["fitMeasures"]["cfi"]) < 5e-7
        assert summary.loadings.rows == tuple(fx["factorLoadings"]["rows"])
        # curated 3-column quality table: scaled/robust are NaN until Slice 17
        assert summary.quality_fit.cols == ("metric", "scaled", "robust")
        assert not math.isnan(summary.quality_fit.get("chisq", "metric"))
        assert math.isnan(summary.quality_fit.get("cfi", "scaled"))
        assert math.isnan(summary.quality_fit.get("cfi", "robust"))


_c2_mm = [*c1_mm, interaction_term("Image", "Expectation", product_indicator)]
_c2_sm = relationships(
    paths(["Image", "Expectation"], ["Value", "Loyalty"]),
    paths(["Complaints", "Image*Expectation"], "Loyalty"),
)


class TestSummarizeCbsem:
    def test_c2_quality_and_paths(self) -> None:
        fx = load_fixture("cbsem-C2_demo_pi_interaction")
        model = estimate_cbsem(mobi, _c2_mm, _c2_sm, c1_am, estimator="ML")
        summary = summarize(model)

        assert summary.reliability.rows == tuple(fx["reliability"]["rows"])
        expect_testthat_equal(summary.reliability, to_matrix(fx["reliability"]), 5e-5)

        assert summary.paths_coefficients.rows == tuple(fx["pathsCoefficients"]["rows"])
        assert summary.paths_coefficients.cols == tuple(fx["pathsCoefficients"]["cols"])
        expect_testthat_equal(summary.paths_coefficients, to_matrix(fx["pathsCoefficients"]), 5e-5)

        expected = fx["antecedentVifs"]
        assert list(summary.antecedent_vifs.keys()) == list(expected.keys())
        for outcome, by_antecedent in expected.items():
            for antecedent, vif in by_antecedent.items():
                assert abs(summary.antecedent_vifs[outcome][antecedent] - vif) / vif < 1e-4

        expect_testthat_equal(summary.construct_correlations, to_matrix(fx["ml"]["corLv"]), 5e-5)

        path_rows = [r for r in summary.paths if r.op == "~"]
        assert len(path_rows) == len(_c2_sm)
        for row in path_rows:
            assert row.se > 0
            assert row.pvalue is not None and math.isfinite(row.pvalue)
