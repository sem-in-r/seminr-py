"""predict_pls parity with seminr (M8 fixtures) + guards."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from evaluate.models import (
    m1_model,
    m2_model,
    m4ortho_model,
    m4pi_model,
    m4ts_model,
    m5_model,
)
from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, to_matrix
from seminr.estimate.estimate_pls import PlsModel
from seminr.predict.metrics import summarize_pls_predict
from seminr.predict.predict_pls import predict_pls
from seminr.predict.techniques import PredictTechnique, predict_DA, predict_EA


@dataclass(frozen=True)
class PredictCase:
    fixture: str
    model: Callable[[], PlsModel]
    technique: PredictTechnique


CASES = [
    PredictCase("M8_predict_m1_da", m1_model, predict_DA),
    PredictCase("M8_predict_m2_da", m2_model, predict_DA),
    PredictCase("M8_predict_m2_ea", m2_model, predict_EA),
    PredictCase("M8_predict_m4pi_da", m4pi_model, predict_DA),
    PredictCase("M8_predict_m4ortho_da", m4ortho_model, predict_DA),
    PredictCase("M8_predict_m4ts_da", m4ts_model, predict_DA),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.fixture)
def test_predict_pls_parity(case: PredictCase) -> None:
    fx = load_fixture(case.fixture)
    ordering = [i - 1 for i in fx["shuffleOrder"][0]]  # R indices are 1-based
    pred = predict_pls(case.model(), technique=case.technique, no_folds=10, ordering=ordering)

    expect_matrix_close(
        pred.composites.composite_out_of_sample,
        to_matrix(fx["compositesOutOfSample"]),
        PLS_TOL,
        f"{case.fixture}.compositesOOS",
    )
    expect_matrix_close(
        pred.composites.composite_in_sample,
        to_matrix(fx["compositesInSample"]),
        PLS_TOL,
        f"{case.fixture}.compositesIS",
    )
    expect_matrix_close(
        pred.items.pls_out_of_sample, to_matrix(fx["itemsOutOfSample"]), PLS_TOL, "itemsOOS"
    )
    expect_matrix_close(
        pred.items.pls_in_sample, to_matrix(fx["itemsInSample"]), PLS_TOL, "itemsIS"
    )
    expect_matrix_close(
        pred.items.lm_out_of_sample, to_matrix(fx["lmOutOfSample"]), PLS_TOL, "lmOOS"
    )
    expect_matrix_close(pred.items.lm_in_sample, to_matrix(fx["lmInSample"]), PLS_TOL, "lmIS")

    summary = summarize_pls_predict(pred)
    expect_matrix_close(
        summary.pls_in_sample, to_matrix(fx["plsMetricsInSample"]), PLS_TOL, "plsMetricsIS"
    )
    expect_matrix_close(
        summary.pls_out_of_sample,
        to_matrix(fx["plsMetricsOutOfSample"]),
        PLS_TOL,
        "plsMetricsOOS",
    )
    expect_matrix_close(
        summary.lm_in_sample, to_matrix(fx["lmMetricsInSample"]), PLS_TOL, "lmMetricsIS"
    )
    expect_matrix_close(
        summary.lm_out_of_sample,
        to_matrix(fx["lmMetricsOutOfSample"]),
        PLS_TOL,
        "lmMetricsOOS",
    )
    expect_matrix_close(
        summary.construct_error, to_matrix(fx["constructError"]), PLS_TOL, "constructError"
    )


def test_predict_pls_rejects_higher_order_models() -> None:
    with pytest.raises(ValueError, match="higher-order"):
        predict_pls(m5_model(), no_folds=10)


def test_predict_pls_loocv_default_is_finite() -> None:
    fx = load_fixture("M8_predict_m1_da")
    ordering = [i - 1 for i in fx["shuffleOrder"][0]]
    pred = predict_pls(m1_model(), ordering=ordering)  # no no_folds -> LOOCV
    assert np.isfinite(pred.items.pls_out_of_sample.values).all()


def test_predict_pls_default_shuffle_is_seed_reproducible() -> None:
    # No ordering -> the default seeded shuffle; same seed reproduces fold assignment.
    a = predict_pls(m1_model(), no_folds=5, seed=42)
    b = predict_pls(m1_model(), no_folds=5, seed=42)
    assert np.array_equal(
        a.composites.composite_out_of_sample.values,
        b.composites.composite_out_of_sample.values,
    )


def test_summarize_dispatches_predict_pls() -> None:
    from seminr import summarize

    fx = load_fixture("M8_predict_m1_da")
    ordering = [i - 1 for i in fx["shuffleOrder"][0]]
    pred = predict_pls(m1_model(), no_folds=10, ordering=ordering)
    summary = summarize(pred)
    expect_matrix_close(
        summary.construct_error, to_matrix(fx["constructError"]), PLS_TOL, "constructError"
    )
