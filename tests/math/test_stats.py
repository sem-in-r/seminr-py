"""Failing tests for ``seminr.math.stats`` (Slice 2.1a).

R-reference values ported from ``../seminr-ts/tests/math/stats.test.ts`` (these are
R-computed at high precision). All denominators are n-1 (R's ``sd``/``cov``/
``cor``); zero-variance standardization raises.
"""

import numpy as np
import pytest

from seminr.math import stats


def test_mean_arithmetic() -> None:
    assert stats.mean(np.array([1.0, 2.0, 3.0, 4.0])) == 2.5
    assert stats.mean(np.array([7.0])) == 7.0


def test_sd_uses_sample_denominator() -> None:
    # R: sd(c(1,2,3,4)) == 1.2909944487358056
    assert stats.sd(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(1.2909944487358056, abs=1e-12)


def test_sd_of_constant_is_zero() -> None:
    assert stats.sd(np.array([5.0, 5.0, 5.0])) == 0.0


def test_standardize_z_scores_columns_and_returns_stats() -> None:
    result = stats.standardize(np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]))
    np.testing.assert_allclose(result.values, [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(result.means, [2.0, 20.0])
    np.testing.assert_allclose(result.sds, [1.0, 10.0])


def test_standardize_raises_on_zero_variance_column_naming_it() -> None:
    with pytest.raises(ValueError, match="b"):
        stats.standardize(np.array([[1.0, 5.0], [2.0, 5.0]]), col_names=("a", "b"))


# R references: x <- c(1,2,4,7); y <- c(2,1,5,6)
X = np.array([1.0, 2.0, 4.0, 7.0])
Y = np.array([2.0, 1.0, 5.0, 6.0])
# m <- cbind(a=x, b=y, c=c(1,1,2,3)) as rows
M = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 1.0], [4.0, 5.0, 2.0], [7.0, 6.0, 3.0]])


def test_cov_sample_denominator() -> None:
    assert stats.cov(X, Y) == pytest.approx(5.666666666666667, abs=1e-12)


def test_cor_pearson() -> None:
    assert stats.cor(X, Y) == pytest.approx(0.899735410842437, abs=1e-12)


def test_col_cov_matches_r_cov_matrix() -> None:
    c = stats.col_cov(M, M)
    assert c.shape == (3, 3)
    assert c[0, 0] == pytest.approx(7.0, abs=1e-12)
    assert c[0, 1] == pytest.approx(5.666666666666667, abs=1e-12)
    assert c[1, 2] == pytest.approx(2.1666666666666665, abs=1e-12)
    assert c[2, 2] == pytest.approx(0.9166666666666666, abs=1e-12)


def test_col_cor_matches_r_cor_matrix() -> None:
    c = stats.col_cor(M, M)
    assert c[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert c[0, 2] == pytest.approx(0.9869275424396534, abs=1e-12)
    assert c[1, 2] == pytest.approx(0.9506541513652698, abs=1e-12)


def test_col_cov_rectangular_cross_covariance() -> None:
    scores = M[:, [2]]
    c = stats.col_cov(M, scores)
    assert c.shape == (3, 1)
    assert c[1, 0] == pytest.approx(2.1666666666666665, abs=1e-12)


# R references: quantile(c(3,1,4,1,5,9,2,6), p) with default type-7
V = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])


def test_quantile_type7_matches_r() -> None:
    assert stats.quantile(V, 0.25) == pytest.approx(1.75, abs=1e-12)
    assert stats.quantile(V, 0.5) == pytest.approx(3.5, abs=1e-12)
    assert stats.quantile(V, 0.975) == pytest.approx(8.475000000000001, abs=1e-12)
    assert stats.quantile(V, 0.0) == 1.0
    assert stats.quantile(V, 1.0) == 9.0


def test_quantile_equivalent_to_numpy_linear_method() -> None:
    # Pin the R type-7 <-> numpy "linear" equivalence once, per the plan.
    for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.975, 1.0):
        assert stats.quantile(V, p) == float(np.quantile(V, p, method="linear"))
