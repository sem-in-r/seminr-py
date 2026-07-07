"""Descriptives parity: item/construct statistics and correlation matrices."""

from __future__ import annotations

import pytest

from evaluate.models import EVAL_MODEL_CASES, EvalModelCase
from helpers.fixtures import PLS_TOL, expect_matrix_close_na, load_fixture, to_matrix
from seminr.evaluate.descriptives import descriptives


@pytest.mark.parametrize("case", EVAL_MODEL_CASES, ids=lambda c: c.fixture)
def test_descriptives_parity(case: EvalModelCase) -> None:
    fx = load_fixture(case.fixture)["descriptives"]
    d = descriptives(case.model())

    expect_matrix_close_na(
        d.statistics.items,
        to_matrix(fx["itemStatistics"]),
        PLS_TOL,
        f"{case.fixture}.itemStatistics",
    )
    expect_matrix_close_na(
        d.statistics.constructs,
        to_matrix(fx["constructStatistics"]),
        PLS_TOL,
        f"{case.fixture}.constructStatistics",
    )
    expect_matrix_close_na(
        d.correlations.items,
        to_matrix(fx["itemCorrelations"]),
        PLS_TOL,
        f"{case.fixture}.itemCorrelations",
    )
    expect_matrix_close_na(
        d.correlations.constructs,
        to_matrix(fx["constructCorrelations"]),
        PLS_TOL,
        f"{case.fixture}.constructCorrelations",
    )
