"""rhoC/AVE and antecedent VIFs for CBSEM (cbsem/summary.py).

Ports ``../seminr-ts/tests/cbsem/summary.test.ts``. The formulas are hosted in
``evaluate/_shared.py`` and re-exported from ``cbsem/summary`` (plan Slice 10 note).
"""

from __future__ import annotations

import math

from helpers.fixtures import expect_testthat_equal, load_fixture, load_mobi, to_matrix
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import sample_covariance
from seminr.cbsem.standardize import standardized_solution
from seminr.cbsem.summary import antecedent_vifs, rho_c_ave
from seminr.estimate.data import select_columns
from seminr.math.named_matrix import NamedMatrix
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
c3_std = standardized_solution(
    c3_pt, fit_ml(c3_pt, sample_covariance(select_columns(mobi, c3_pt.observed))).matrices
)


class TestRhoCAve:
    def test_matches_c3_reliability(self) -> None:
        loadings = NamedMatrix(tuple(c3_pt.observed), tuple(c3_pt.latents), c3_std.lambda_)
        rel = rho_c_ave(loadings, c3_pt.latents)
        assert rel.rows == tuple(c3_fx["reliability"]["rows"])
        assert rel.cols == ("rhoC", "AVE")
        expect_testthat_equal(rel, to_matrix(c3_fx["reliability"]))

    def test_single_indicator_is_one(self) -> None:
        loadings = NamedMatrix(
            ("a", "b"), ("A", "B"), __import__("numpy").array([[0.9, 0.0], [0.0, 0.8]])
        )
        rel = rho_c_ave(loadings, ["A", "B"])
        assert tuple(rel.values[0]) == (1.0, 1.0)
        assert tuple(rel.values[1]) == (1.0, 1.0)


class TestAntecedentVifs:
    def test_matches_c3_vifs(self) -> None:
        cor = NamedMatrix(tuple(c3_pt.latents), tuple(c3_pt.latents), c3_std.cor_lv)
        vifs = antecedent_vifs(c3_sm, cor)
        expected = c3_fx["antecedentVifs"]
        assert list(vifs.keys()) == list(expected.keys())
        for outcome, by_antecedent in expected.items():
            assert list(vifs[outcome].keys()) == list(by_antecedent.keys())
            for antecedent, vif in by_antecedent.items():
                assert abs(vifs[outcome][antecedent] - vif) / vif < 5e-5

    def test_single_antecedent_is_nan(self) -> None:
        import numpy as np

        sm = SmMatrix.from_rows(relationships(paths("A", "B")))
        cor = NamedMatrix(("A", "B"), ("A", "B"), np.array([[1.0, 0.5], [0.5, 1.0]]))
        vifs = antecedent_vifs(sm, cor)
        assert math.isnan(vifs["B"]["A"])
