"""Reliability-table parity (alpha | rhoA | rhoC | AVE) vs the M7 fixtures."""

from __future__ import annotations

import pytest

from evaluate.models import EVAL_MODEL_CASES, EvalModelCase
from helpers.fixtures import PLS_TOL, expect_matrix_close_na, load_fixture, to_matrix
from seminr.evaluate.reliability import reliability_table


@pytest.mark.parametrize("case", EVAL_MODEL_CASES, ids=lambda c: c.fixture)
def test_reliability_table_parity(case: EvalModelCase) -> None:
    fx = load_fixture(case.fixture)
    table = reliability_table(case.model())
    expect_matrix_close_na(
        table, to_matrix(fx["reliability"]), PLS_TOL, f"{case.fixture}.reliability"
    )
