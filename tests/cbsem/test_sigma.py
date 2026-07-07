"""LISREL Sigma assembly and the N-denominator sample covariance (sigma.py)."""

from __future__ import annotations

import numpy as np

from helpers.fixtures import load_fixture, load_mobi
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import build_model_matrices, sample_covariance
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


class TestSampleCovariance:
    def test_uses_n_denominator_matches_lavaan_sampstat(self) -> None:
        mobi = load_mobi()
        fx = load_fixture("cbsem-C3_cfa_doc")
        pt = build_par_table(MmMatrix.from_measurement_model(c3cfa_mm), item_associations=c3cfa_am)
        s = sample_covariance(select_columns(mobi, pt.observed))
        expected = fx["ml"]["sampleCov"]["values"]
        np.testing.assert_allclose(s, np.array(expected, dtype=np.float64), atol=1e-10)


class TestBuildModelMatrices:
    def test_bakes_fixed_values_psi_diag_one_single_item_theta_zero(self) -> None:
        mobi = load_mobi()
        from seminr.cbsem.ml_fit import starting_values

        pt = build_par_table(MmMatrix.from_measurement_model(c1_mm), item_associations=c1_am)
        s = sample_covariance(select_columns(mobi, pt.observed))
        m = build_model_matrices(pt, starting_values(pt, s))
        li = pt.latents.index("Image")
        assert m.psi[li, li] == 1.0
        cusco = pt.observed.index("CUSCO")
        assert m.theta[cusco, cusco] == 0.0
