"""Bootstrap summary-table parity (M6, M6b) and summarize() boot dispatch."""

from __future__ import annotations

import math

from evaluate.models import m1_model, m2_model
from helpers.fixtures import (
    PLS_TOL,
    expect_matrix_close,
    expect_matrix_close_na,
    load_fixture,
    to_index_matrix,
    to_matrix,
)
from seminr.bootstrap.bootstrap import bootstrap_model
from seminr.bootstrap.summarize import summarize_pls_boot
from seminr.summarize import summarize


def _indices(name: str):
    return to_index_matrix(load_fixture(name)["indices"])


def test_m6_bootstrap_htmt_and_summary_parity() -> None:
    fx = load_fixture("M6_bootstrap")
    boot = bootstrap_model(m1_model(), nboot=200, indices=_indices("boot_indices"))

    assert len(boot.boot_htmt) == fx["boots"]
    expect_matrix_close_na(
        boot.htmt_descriptives, to_matrix(fx["HTMTDescriptives"]), PLS_TOL, "M6.htmtDescriptives"
    )

    summary = summarize_pls_boot(boot)
    assert summary.nboot == fx["boots"]
    bs = fx["bootSummary"]
    expect_matrix_close_na(summary.bootstrapped_paths, to_matrix(bs["paths"]), PLS_TOL, "M6.paths")
    expect_matrix_close_na(
        summary.bootstrapped_weights, to_matrix(bs["weights"]), PLS_TOL, "M6.weights"
    )
    expect_matrix_close_na(
        summary.bootstrapped_loadings, to_matrix(bs["loadings"]), PLS_TOL, "M6.loadings"
    )
    expect_matrix_close_na(summary.bootstrapped_htmt, to_matrix(bs["htmt"]), PLS_TOL, "M6.htmt")
    expect_matrix_close_na(
        summary.bootstrapped_total_paths, to_matrix(bs["totalPaths"]), PLS_TOL, "M6.totalPaths"
    )
    # M1 has no indirect effects
    assert bs["totalIndirectPaths"] == "No indirect effects"
    assert summary.bootstrapped_total_indirect_paths is None


def test_m6b_ecsi_bootstrap_summary_parity() -> None:
    fx = load_fixture("M6b_bootstrap_ecsi")
    boot = bootstrap_model(m2_model(), nboot=100, indices=_indices("boot_indices_m2"))

    assert boot.boots == fx["boots"]
    expect_matrix_close(
        boot.paths_descriptives, to_matrix(fx["pathsDescriptives"]), PLS_TOL, "M6b.paths"
    )
    expect_matrix_close_na(
        boot.htmt_descriptives, to_matrix(fx["HTMTDescriptives"]), PLS_TOL, "M6b.htmtDescriptives"
    )

    summary = summarize_pls_boot(boot)
    bs = fx["bootSummary"]
    expect_matrix_close_na(summary.bootstrapped_paths, to_matrix(bs["paths"]), PLS_TOL, "M6b.paths")
    expect_matrix_close_na(
        summary.bootstrapped_weights, to_matrix(bs["weights"]), PLS_TOL, "M6b.weights"
    )
    expect_matrix_close_na(
        summary.bootstrapped_loadings, to_matrix(bs["loadings"]), PLS_TOL, "M6b.loadings"
    )
    expect_matrix_close_na(summary.bootstrapped_htmt, to_matrix(bs["htmt"]), PLS_TOL, "M6b.htmt")
    expect_matrix_close_na(
        summary.bootstrapped_total_paths, to_matrix(bs["totalPaths"]), PLS_TOL, "M6b.totalPaths"
    )
    assert summary.bootstrapped_total_indirect_paths is not None
    expect_matrix_close_na(
        summary.bootstrapped_total_indirect_paths,
        to_matrix(bs["totalIndirectPaths"]),
        PLS_TOL,
        "M6b.totalIndirectPaths",
    )


def test_summarize_dispatches_on_boot_kind() -> None:
    boot = bootstrap_model(m1_model(), nboot=20, indices=_indices("boot_indices")[:20])
    summary = summarize(boot)
    assert summary.nboot == 20
    assert "T Stat." in summary.bootstrapped_paths.cols
    # sanity: t-stat cutoff renders as NaN only past ~1e9, not here
    assert not any(math.isnan(v) for v in summary.bootstrapped_paths.column("T Stat."))
