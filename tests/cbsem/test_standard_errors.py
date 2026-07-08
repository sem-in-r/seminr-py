"""Expected-information SEs, delta-method std SEs, and the solution tables.

Ports ``../seminr-ts/tests/cbsem/standardErrors.test.ts``. The C3 doc CFA and the
C3 ECSI SEM are estimated once at module load (mirroring the TS top-level
awaits); SEs are compared to lavaan ``se="standard"`` at the tiered tolerances.
"""

from __future__ import annotations

import numpy as np

from helpers.fixtures import load_fixture, load_mobi
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import (
    build_model_matrices,
    implied_sigma,
    sample_covariance,
)
from seminr.cbsem.standard_errors import (
    delta_matrix,
    ml_standard_errors,
    parameter_estimates_table,
    standardized_solution_table,
)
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

# --- C3 doc CFA -------------------------------------------------------------
c3cfa_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
    reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
)
c3cfa_am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))
c3cfa_fx = load_fixture("cbsem-C3_cfa_doc")
c3cfa_pt = build_par_table(MmMatrix.from_measurement_model(c3cfa_mm), item_associations=c3cfa_am)
c3cfa_data = select_columns(mobi, c3cfa_pt.observed)
c3cfa_s = sample_covariance(c3cfa_data)
c3cfa_fit = fit_ml(c3cfa_pt, c3cfa_s)

# --- C3 ECSI SEM ------------------------------------------------------------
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
c3_s = sample_covariance(select_columns(mobi, c3_pt.observed))
c3_fit = fit_ml(c3_pt, c3_s)


def _vech(m: np.ndarray) -> np.ndarray:
    p = m.shape[0]
    return np.concatenate([m[j:, j] for j in range(p)])


class TestDeltaMatrix:
    def test_matches_numeric_vech_sigma_differentiation(self) -> None:
        theta = c3_fit.theta
        delta = delta_matrix(c3_pt, c3_fit.matrices)
        h = 1e-6
        for k in range(len(theta)):
            up = theta.copy()
            dn = theta.copy()
            up[k] += h
            dn[k] -= h
            v_up = _vech(implied_sigma(build_model_matrices(c3_pt, up)))
            v_dn = _vech(implied_sigma(build_model_matrices(c3_pt, dn)))
            d_sigma = (v_up - v_dn) / (2 * h)
            assert np.max(np.abs(delta[:, k] - d_sigma)) < 1e-5


class TestMlStandardErrors:
    def test_c3_doc_cfa_se_standard(self) -> None:
        se = ml_standard_errors(c3cfa_pt, c3cfa_fit.matrices, 250).se
        pt = c3cfa_fx["ml"]["parTable"]
        for i in range(len(pt["free"])):
            if pt["free"][i] > 0:
                ours = se[pt["free"][i] - 1]
                assert abs(ours - pt["se"][i]) / pt["se"][i] < 1e-4

    def test_c3_ecsi_sem_se_standard(self) -> None:
        se = ml_standard_errors(c3_pt, c3_fit.matrices, 250).se
        pt = c3_fx["ml"]["parTable"]
        for i in range(len(pt["free"])):
            if pt["free"][i] > 0:
                ours = se[pt["free"][i] - 1]
                # C3 ridge SEs inherit the sqrt-scale stopping error.
                assert abs(ours - pt["se"][i]) / pt["se"][i] < 5e-4


class TestParameterEstimatesTable:
    def test_c3_doc_cfa_rows_with_z_p_ci(self) -> None:
        rows = parameter_estimates_table(c3cfa_pt, c3cfa_fit, 250)
        pe = c3cfa_fx["ml"]["parameterEstimates"]
        assert len(rows) == len(pe["lhs"])
        for i, row in enumerate(rows):
            assert row.lhs == pe["lhs"][i]
            assert row.op == pe["op"][i]
            assert row.rhs == pe["rhs"][i]
            assert abs(row.est - pe["est"][i]) < 5e-5
            assert abs(row.se - pe["se"][i]) < 5e-5
            if row.se > 0:
                assert abs(row.z - pe["z"][i]) < 5e-4
                assert abs(row.pvalue - pe["pvalue"][i]) < 5e-6
                assert abs(row.ci_lower - pe["ci.lower"][i]) < 5e-5
                assert abs(row.ci_upper - pe["ci.upper"][i]) < 5e-5


class TestStandardizedSolutionTable:
    def test_c3_doc_cfa_std_solution_with_delta_se(self) -> None:
        rows = standardized_solution_table(c3cfa_pt, c3cfa_fit, 250)
        ss = c3cfa_fx["ml"]["standardizedSolution"]
        assert len(rows) == len(ss["lhs"])
        for i, row in enumerate(rows):
            assert row.lhs == ss["lhs"][i]
            assert abs(row.est_std - ss["est.std"][i]) < 5e-5
            assert abs(row.se - ss["se"][i]) < 5e-5
            if row.se > 0:
                assert abs(row.ci_lower - ss["ci.lower"][i]) < 5e-5
                assert abs(row.ci_upper - ss["ci.upper"][i]) < 5e-5

    def test_c3_ecsi_sem_regression_rows(self) -> None:
        rows = standardized_solution_table(c3_pt, c3_fit, 250)
        ss = c3_fx["ml"]["standardizedSolution"]
        for i, row in enumerate(rows):
            if row.op == "~":
                assert abs(row.est_std - ss["est.std"][i]) < 5e-4
                assert abs(row.se - ss["se"][i]) < 5e-4
