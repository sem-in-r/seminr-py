"""Effects parity: paths report, fSquare, total (indirect) effects, AIC/BIC."""

from __future__ import annotations

import math

import pytest

from evaluate.models import EVAL_MODEL_CASES, EvalModelCase
from helpers.fixtures import PLS_TOL, expect_matrix_close_na, load_fixture, to_matrix
from seminr.bootstrap import total_effects
from seminr.evaluate.effects import (
    compute_itcriteria_weights,
    it_criteria,
    model_fsquares,
    report_paths,
    total_indirect_effects,
)


@pytest.mark.parametrize("case", EVAL_MODEL_CASES, ids=lambda c: c.fixture)
def test_effects_parity(case: EvalModelCase) -> None:
    fx = load_fixture(case.fixture)
    model = case.model()

    expect_matrix_close_na(
        report_paths(model), to_matrix(fx["pathsReport"]), PLS_TOL, f"{case.fixture}.pathsReport"
    )
    expect_matrix_close_na(
        total_effects(model.path_coef),
        to_matrix(fx["totalEffects"]),
        PLS_TOL,
        f"{case.fixture}.totalEffects",
    )
    expect_matrix_close_na(
        total_indirect_effects(model.path_coef),
        to_matrix(fx["totalIndirectEffects"]),
        PLS_TOL,
        f"{case.fixture}.totalIndirectEffects",
    )
    expect_matrix_close_na(
        it_criteria(model), to_matrix(fx["itCriteria"]), PLS_TOL, f"{case.fixture}.itCriteria"
    )
    expect_matrix_close_na(
        model_fsquares(model), to_matrix(fx["fSquare"]), PLS_TOL, f"{case.fixture}.fSquare"
    )


def test_compute_itcriteria_weights_softmax() -> None:
    w = compute_itcriteria_weights([10.0, 12.0])
    assert abs(w[0] - 0.7310585786300049) < 1e-12
    assert abs(w[1] - 0.2689414213699951) < 1e-12


def test_compute_itcriteria_weights_skips_nan() -> None:
    w = compute_itcriteria_weights([10.0, math.nan, 12.0])
    assert abs(w[0] - 0.7310585786300049) < 1e-12
    assert math.isnan(w[1])
    assert abs(w[2] - 0.2689414213699951) < 1e-12
