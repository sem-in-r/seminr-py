"""Failing tests for ``seminr.math.solve`` (Slice 2.1b).

Ported from ``../seminr-ts/tests/math/solve.test.ts`` plus an R-verifiable OLS
case. ``solve`` raises on a singular matrix; ``ols`` computes solve(X'X, X'y).
"""

import numpy as np
import pytest

from seminr.math import solve as solve_mod


def test_solve_2x2_system() -> None:
    # 2x + y = 3; x + 3y = 5  =>  x = 0.8, y = 1.4
    x = solve_mod.solve(np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([3.0, 5.0]))
    assert x[0] == pytest.approx(0.8, abs=1e-12)
    assert x[1] == pytest.approx(1.4, abs=1e-12)


def test_solve_handles_zero_pivot() -> None:
    x = solve_mod.solve(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([2.0, 3.0]))
    assert x[0] == pytest.approx(3.0, abs=1e-12)
    assert x[1] == pytest.approx(2.0, abs=1e-12)


def test_solve_near_singular_but_solvable() -> None:
    eps = 1e-10
    x = solve_mod.solve(np.array([[1.0, 1.0], [1.0, 1.0 + eps]]), np.array([2.0, 2.0 + eps]))
    assert x[0] == pytest.approx(1.0, abs=1e-4)
    assert x[1] == pytest.approx(1.0, abs=1e-4)


def test_solve_raises_on_singular_matrix() -> None:
    with pytest.raises(ValueError, match="singular"):
        solve_mod.solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([1.0, 2.0]))


def test_inverse_matches_manual_2x2() -> None:
    a = np.array([[4.0, 7.0], [2.0, 6.0]])
    inv = solve_mod.inverse(a)
    # det = 10; inverse = [[0.6, -0.7], [-0.2, 0.4]]
    np.testing.assert_allclose(inv, [[0.6, -0.7], [-0.2, 0.4]], atol=1e-12)
    np.testing.assert_allclose(a @ inv, np.eye(2), atol=1e-12)


def test_inverse_raises_on_singular_matrix() -> None:
    with pytest.raises(ValueError, match="singular"):
        solve_mod.inverse(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_ols_hand_computed() -> None:
    # X = [[1,0],[0,1],[1,1]], y = [1,2,3] => beta = [1, 2] (hand-computed)
    beta = solve_mod.ols(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0, 3.0]))
    assert beta[0] == pytest.approx(1.0, abs=1e-12)
    assert beta[1] == pytest.approx(2.0, abs=1e-12)


def test_ols_matches_r_lm_no_intercept_regression() -> None:
    # R: lm(c(2,2,4) ~ x) with intercept column [1,1,1] and slope [1,2,3]:
    #   coef = (0.6666666666666666, 1.0)  (solve([[3,6],[6,14]], [8,18]))
    x = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = np.array([2.0, 2.0, 4.0])
    beta = solve_mod.ols(x, y)
    assert beta[0] == pytest.approx(0.6666666666666666, abs=1e-12)
    assert beta[1] == pytest.approx(1.0, abs=1e-12)
