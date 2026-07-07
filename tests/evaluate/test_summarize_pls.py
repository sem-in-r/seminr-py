"""summarize_pls structure parity and summarize() pls dispatch."""

from __future__ import annotations

import math

from evaluate.models import m1_model, m3_model
from helpers.fixtures import PLS_TOL, expect_matrix_close_na, load_fixture, to_matrix
from seminr.evaluate.summarize_pls import summarize_pls
from seminr.evaluate.validity import htmt
from seminr.summarize import summarize


def test_summarize_pls_shape_for_m1() -> None:
    fx = load_fixture("M7_evaluation_m1")
    model = m1_model()
    summary = summarize_pls(model)

    assert summary.iterations == model.iterations
    expect_matrix_close_na(summary.paths, to_matrix(fx["pathsReport"]), PLS_TOL, "summary.paths")
    expect_matrix_close_na(
        summary.reliability, to_matrix(fx["reliability"]), PLS_TOL, "summary.reliability"
    )
    expect_matrix_close_na(
        summary.total_indirect_effects,
        to_matrix(fx["totalIndirectEffects"]),
        PLS_TOL,
        "summary.totalIndirectEffects",
    )
    assert summary.loadings is model.outer_loadings
    assert summary.weights is model.outer_weights

    # htmt is stored transposed, as summary.seminr_model does
    raw = htmt(model)
    assert summary.validity.htmt.rows == raw.cols
    assert (
        abs(summary.validity.htmt.get("Expectation", "Image") - raw.get("Image", "Expectation"))
        < 1e-12
    )
    assert math.isnan(summary.validity.htmt.get("Image", "Expectation"))

    # all-composite model: compositeScores are the construct scores
    assert summary.composite_scores is not None
    assert summary.composite_scores.cols == model.construct_scores.cols

    assert summary.missing_data.method == "mean_replacement"
    assert [s.variable for s in summary.missing_data.summary] == list(model.mm_variables)
    assert all(s.missing_count == 0 for s in summary.missing_data.summary)


def test_summarize_pls_null_composite_scores_for_reflective() -> None:
    summary = summarize_pls(m3_model())
    assert summary.composite_scores is None


def test_summarize_dispatches_on_pls_kind() -> None:
    model = m1_model()
    summary = summarize(model)
    assert summary.iterations == model.iterations
    assert summary.validity.fl_criteria.rows == model.construct_scores.cols
