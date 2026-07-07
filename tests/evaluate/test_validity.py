"""Validity parity: HTMT, Fornell-Larcker, cross-loadings, item/antecedent VIFs."""

from __future__ import annotations

import pytest

from evaluate.models import EVAL_MODEL_CASES, EvalModelCase
from helpers.fixtures import (
    PLS_TOL,
    expect_matrix_close_na,
    expect_record_close,
    load_fixture,
    to_matrix,
)
from seminr.evaluate.constructs_in_model import constructs_in_model
from seminr.evaluate.validity import (
    cross_loadings,
    fl_criteria_table,
    htmt,
    item_vifs,
    pls_antecedent_vifs,
)


@pytest.mark.parametrize("case", EVAL_MODEL_CASES, ids=lambda c: c.fixture)
def test_validity_parity(case: EvalModelCase) -> None:
    fx = load_fixture(case.fixture)
    model = case.model()
    mc = constructs_in_model(model)

    expect_matrix_close_na(htmt(model), to_matrix(fx["htmt"]), PLS_TOL, f"{case.fixture}.htmt")
    expect_matrix_close_na(
        fl_criteria_table(model, mc), to_matrix(fx["flCriteria"]), PLS_TOL, f"{case.fixture}.fl"
    )
    expect_matrix_close_na(
        cross_loadings(model, mc),
        to_matrix(fx["crossLoadings"]),
        PLS_TOL,
        f"{case.fixture}.crossLoadings",
    )
    expect_record_close(item_vifs(model, mc), fx["itemVifs"], PLS_TOL, f"{case.fixture}.itemVifs")
    expect_record_close(
        pls_antecedent_vifs(model, mc),
        fx["antecedentVifs"],
        PLS_TOL,
        f"{case.fixture}.antecedentVifs",
    )
