"""Parameter-table construction vs lavaan's flat table (std.lv semantics)."""

from __future__ import annotations

from cbsem.support import fixture_tuples
from helpers.fixtures import load_fixture
from seminr.cbsem.partable import build_par_table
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


def _row_tuples(pt: object) -> list[tuple[str, str, str, int]]:
    from seminr.cbsem.partable import CbsemParTable

    assert isinstance(pt, CbsemParTable)
    return [(r.lhs, r.op, r.rhs, r.free) for r in pt.rows]


class TestBuildParTable:
    def test_matches_lavaan_flat_table_for_c3_doc_cfa(self) -> None:
        fx = load_fixture("cbsem-C3_cfa_doc")
        pt = build_par_table(MmMatrix.from_measurement_model(c3cfa_mm), item_associations=c3cfa_am)
        assert _row_tuples(pt) == fixture_tuples(fx)
        assert pt.latents == list(fx["ml"]["unstd"]["lambda"]["cols"])
        assert pt.observed == list(fx["ml"]["unstd"]["lambda"]["rows"])
        assert len(pt.free_params) == fx["ml"]["npar"]

    def test_handles_association_only_observed_vars_c1(self) -> None:
        fx = load_fixture("cbsem-C1_cfa_demo")
        pt = build_par_table(MmMatrix.from_measurement_model(c1_mm), item_associations=c1_am)
        assert _row_tuples(pt) == fixture_tuples(fx)
        # 16 observed = 13 mm items + 3 association-only (CUSCO is mm single-item;
        # PERQ1/PERQ2 join at the end)
        assert pt.observed == list(fx["ml"]["unstd"]["lambda"]["rows"])
        assert pt.observed[-2:] == ["PERQ1", "PERQ2"]
        assert len(pt.observed) == 16
        assert len(pt.free_params) == fx["ml"]["npar"]
        assert fx["ml"]["df"] == 94

    def test_frees_only_exogenous_latent_covariances_c3_ecsi(self) -> None:
        fx = load_fixture("cbsem-C3_ecsi")
        pt = build_par_table(
            MmMatrix.from_measurement_model(c3_mm),
            structural_model=c3_sm,
            item_associations=c3_am,
        )
        assert _row_tuples(pt) == fixture_tuples(fx)
        assert len(pt.free_params) == fx["ml"]["npar"]  # 53: one free psi off-diagonal
        psi_off = [
            (r.id, r.lhs, r.op, r.rhs, r.free)
            for r in pt.rows
            if r.op == "~~" and r.lhs in pt.latents and r.lhs != r.rhs
        ]
        assert psi_off == [(60, "Image", "~~", "Quality", 53)]
