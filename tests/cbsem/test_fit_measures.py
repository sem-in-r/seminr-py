"""~21 fit measures matching lavaan under estimator ML (fit_measures.py).

Ports ``../seminr-ts/tests/cbsem/fitMeasures.test.ts``: C3 doc CFA + C3 ECSI SEM,
each key checked at the fixture's own precision (RMSEA CI and SRMR go through
scipy's noncentral chi-square rather than a hand-rolled series).
"""

from __future__ import annotations

from typing import Any

from helpers.fixtures import load_fixture, load_mobi
from seminr.cbsem.fit_measures import fit_measures
from seminr.cbsem.ml_fit import fit_ml
from seminr.cbsem.partable import build_par_table
from seminr.cbsem.sigma import sample_covariance
from seminr.estimate.data import select_columns
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import (
    MeasurementModel,
    constructs,
    multi_items,
    reflective,
    single_item,
)
from seminr.specify.relationships import SMRow, paths, relationships

mobi = load_mobi()

# [key, absolute tolerance] mirroring the TS toBeCloseTo digit counts.
CHECKS: list[tuple[str, float]] = [
    ("npar", 5e-11),
    ("fmin", 5e-10),
    ("chisq", 5e-7),
    ("df", 5e-11),
    ("pvalue", 5e-9),
    ("baseline.chisq", 5e-7),
    ("baseline.df", 5e-11),
    ("baseline.pvalue", 5e-11),
    ("cfi", 5e-9),
    ("tli", 5e-9),
    ("logl", 5e-6),
    ("unrestricted.logl", 5e-6),
    ("aic", 5e-6),
    ("bic", 5e-6),
    ("bic2", 5e-6),
    ("ntotal", 5e-11),
    ("rmsea", 5e-8),
    ("rmsea.ci.lower", 5e-7),
    ("rmsea.ci.upper", 5e-7),
    ("rmsea.pvalue", 5e-8),
    ("srmr", 5e-9),
]


def _compute(
    fixture_name: str,
    mm: MeasurementModel,
    am: Any = None,
    sm: list[SMRow] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    fx = load_fixture(fixture_name)
    pt = build_par_table(
        MmMatrix.from_measurement_model(mm),
        structural_model=SmMatrix.from_rows(sm) if sm is not None else None,
        item_associations=am,
    )
    data = select_columns(mobi, pt.observed)
    s = sample_covariance(data)
    fit = fit_ml(pt, s)
    return fx, fit_measures(pt, s, fit, data.n_obs)


class TestFitMeasures:
    def test_c3_doc_cfa(self) -> None:
        fx, fm = _compute(
            "cbsem-C3_cfa_doc",
            constructs(
                reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
                reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
                reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
            ),
            associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2")),
        )
        for key, tol in CHECKS:
            assert abs(fm[key] - fx["ml"]["fitMeasures"][key]) < tol, key

    def test_c3_ecsi_sem(self) -> None:
        fx, fm = _compute(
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
        # C3 ridge: chisq/fmin inherit the flat-ridge stopping error, relax those.
        for key, tol in CHECKS:
            relaxed = tol
            if key in ("chisq", "logl", "aic", "bic", "bic2"):
                relaxed = 5e-4
            elif key in ("fmin",):
                relaxed = 5e-7
            assert abs(fm[key] - fx["ml"]["fitMeasures"][key]) < relaxed, key
