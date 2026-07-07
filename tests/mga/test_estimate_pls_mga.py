"""PLS-MGA parity with seminr (M9, CUEX1 < 8) + J-truncation unit test."""

from __future__ import annotations

import numpy as np
import pytest

from evaluate.models import m2_model
from helpers.fixtures import PLS_TOL, load_fixture, load_mobi
from seminr.estimate.data import get_column
from seminr.mga.estimate_pls_mga import estimate_pls_mga, henseler_p


def test_mga_parity_with_seminr() -> None:
    fx = load_fixture("M9_mga_ecsi")
    idx = load_fixture("mga_indices")
    group1_indices = [[i - 1 for i in row] for row in idx["group1"]]
    group2_indices = [[i - 1 for i in row] for row in idx["group2"]]

    mobi = load_mobi()
    condition = get_column(mobi, "CUEX1") < 8
    assert int(condition.sum()) == fx["settings"]["group1N"]

    result = estimate_pls_mga(
        m2_model(),
        condition,
        nboot=fx["settings"]["nboot"],
        group1_indices=group1_indices,
        group2_indices=group2_indices,
    )

    assert [r.source for r in result] == fx["source"][0]
    assert [r.target for r in result] == fx["target"][0]

    columns = {
        "estimate": [r.estimate for r in result],
        "group1_beta": [r.group1_beta for r in result],
        "group2_beta": [r.group2_beta for r in result],
        "diff": [r.diff for r in result],
        "group1_beta_mean": [r.group1_beta_mean for r in result],
        "group2_beta_mean": [r.group2_beta_mean for r in result],
        "pls_mga_p": [r.pls_mga_p for r in result],
    }
    fixture_keys = {
        "estimate": "estimate",
        "group1_beta": "group1Beta",
        "group2_beta": "group2Beta",
        "diff": "diff",
        "group1_beta_mean": "group1BetaMean",
        "group2_beta_mean": "group2BetaMean",
        "pls_mga_p": "plsMgaP",
    }
    for key, actual in columns.items():
        expected = fx[fixture_keys[key]][0]
        for got, exp in zip(actual, expected, strict=True):
            assert abs(got - exp) < PLS_TOL, f"{key}: {got} != {exp}"


def test_henseler_p_vectorized_matches_definition() -> None:
    rng = np.random.default_rng(0)
    boot1 = rng.normal(size=25)
    boot2 = rng.normal(size=25)
    mean1, mean2 = float(np.mean(boot1)), float(np.mean(boot2))
    j = len(boot1)
    favorable = sum(1 for b1 in boot1 for b2 in boot2 if 2 * mean1 - b1 - 2 * mean2 + b2 > 0)
    expected = 1 - favorable / (j * j)
    assert henseler_p(boot1, boot2) == pytest.approx(expected)


def test_mga_truncates_to_min_successful_boots() -> None:
    # Group betas averaged over J = min(boots) rows; feed unequal-length draws.
    mobi = load_mobi()
    condition = get_column(mobi, "CUEX1") < 8
    n1 = int(condition.sum())
    n2 = int((~condition).sum())
    # 6 boots for group 1, 4 for group 2 -> J = 4
    g1 = [[(r + i) % n1 for r in range(n1)] for i in range(6)]
    g2 = [[(r + i) % n2 for r in range(n2)] for i in range(4)]
    result = estimate_pls_mga(m2_model(), condition, nboot=6, group1_indices=g1, group2_indices=g2)
    # p-values are well-defined (no NaN) despite unequal boot counts
    assert all(np.isfinite(r.pls_mga_p) for r in result)


def test_mga_accepts_callable_condition() -> None:
    mobi = load_mobi()
    idx = load_fixture("mga_indices")
    g1 = [[i - 1 for i in row] for row in idx["group1"]]
    g2 = [[i - 1 for i in row] for row in idx["group2"]]
    array_result = estimate_pls_mga(
        m2_model(), get_column(mobi, "CUEX1") < 8, nboot=100, group1_indices=g1, group2_indices=g2
    )
    callable_result = estimate_pls_mga(
        m2_model(),
        lambda data: get_column(data, "CUEX1") < 8,
        nboot=100,
        group1_indices=g1,
        group2_indices=g2,
    )
    assert [r.pls_mga_p for r in callable_result] == [r.pls_mga_p for r in array_result]
