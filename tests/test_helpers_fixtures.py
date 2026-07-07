"""Unit tests for the fixture loader and comparators (Slice 1.3).

These test the test-helpers themselves against hand-built cases before any
parity fixture depends on them.
"""

import math

import numpy as np
import pytest

from helpers.fixtures import (
    CBSEM_ABS_CAP,
    CBSEM_POINT_TOL,
    expect_matrix_close,
    expect_matrix_close_na,
    expect_testthat_equal,
    load_fixture,
    to_index_matrix,
    to_matrix,
)
from seminr.math import NamedMatrix

# --- to_matrix: shape, reboxing, NA handling -------------------------------


def test_to_matrix_plain_nested() -> None:
    node = {"rows": ["a", "b"], "cols": ["x", "y"], "values": [[1.0, 2.0], [3.0, 4.0]]}
    m = to_matrix(node)
    assert isinstance(m, NamedMatrix)
    assert m.rows == ("a", "b")
    assert m.cols == ("x", "y")
    assert m.values.shape == (2, 2)
    assert m.values.dtype == np.float64
    np.testing.assert_array_equal(m.values, [[1.0, 2.0], [3.0, 4.0]])


def test_to_matrix_reboxes_collapsed_column_vector() -> None:
    # jsonlite auto_unbox: a k x 1 matrix serializes as a scalar `cols` and a
    # flat `values` vector (one scalar per row). Mirrors M1's rSquared node.
    node = {"rows": ["Rsq", "AdjRsq"], "cols": "Satisfaction", "values": [0.5953, 0.5904]}
    m = to_matrix(node)
    assert m.rows == ("Rsq", "AdjRsq")
    assert m.cols == ("Satisfaction",)
    assert m.values.shape == (2, 1)
    np.testing.assert_allclose(m.values, [[0.5953], [0.5904]])


def test_to_matrix_reboxes_scalar_row_names() -> None:
    node = {"rows": "OnlyRow", "cols": ["x", "y"], "values": [[1.0, 2.0]]}
    m = to_matrix(node)
    assert m.rows == ("OnlyRow",)
    assert m.cols == ("x", "y")
    assert m.values.shape == (1, 2)


def test_to_matrix_na_string_and_null_become_nan() -> None:
    node = {"rows": ["a", "b"], "cols": ["x", "y"], "values": [["NA", 2.0], [None, 4.0]]}
    m = to_matrix(node)
    assert math.isnan(m.values[0, 0])
    assert m.values[0, 1] == 2.0
    assert math.isnan(m.values[1, 0])
    assert m.values[1, 1] == 4.0


def test_to_matrix_shape_matches_names() -> None:
    node = {"rows": ["a", "b", "c"], "cols": ["x"], "values": [[1.0], [2.0], [3.0]]}
    m = to_matrix(node)
    assert m.shape == (3, 1)


# --- load_fixture: real files -----------------------------------------------


def test_load_fixture_reads_m1() -> None:
    fx = load_fixture("M1_basic_composite")
    assert fx["iterations"] == 5
    path = to_matrix(fx["pathCoef"])
    assert path.shape == (4, 4)
    assert path.rows == ("Image", "Expectation", "Value", "Satisfaction")
    # Image -> Satisfaction path coefficient from the fixture.
    assert path.values[0, 3] == pytest.approx(0.431236929186939, abs=1e-12)


def test_load_fixture_rsquared_column_vector_reboxed() -> None:
    fx = load_fixture("M1_basic_composite")
    rsq = to_matrix(fx["rSquared"])
    assert rsq.shape == (2, 1)
    assert rsq.rows == ("Rsq", "AdjRsq")
    assert rsq.values[0, 0] == pytest.approx(0.595311110826057, abs=1e-12)


def test_load_fixture_htmt_has_nan_upper_triangle() -> None:
    fx = load_fixture("M7_evaluation_m2")
    htmt = to_matrix(fx["htmt"])
    # First column of the first row is an R NA (null) -> NaN.
    assert math.isnan(htmt.values[0, 0])


# --- to_index_matrix: 1-based R indices -> 0-based --------------------------


def test_to_index_matrix_converts_to_zero_based() -> None:
    fx = load_fixture("boot_indices")
    raw = fx["indices"]
    idx = to_index_matrix(raw)
    assert idx.dtype.kind == "i"
    # R indices are 1..n; after conversion range is 0..n-1.
    assert idx.min() == 0
    assert idx.max() == fx["settings"]["n"] - 1
    # Spot-check the very first R index 65 -> 64.
    assert idx[0, 0] == raw[0][0] - 1


# --- expect_testthat_equal: tiered tolerance --------------------------------


def _fm(values: list[list[float]]) -> NamedMatrix:
    arr = np.array(values, dtype=np.float64)
    rows = tuple(str(i) for i in range(arr.shape[0]))
    cols = tuple(str(j) for j in range(arr.shape[1]))
    return NamedMatrix(rows, cols, arr)


def test_testthat_equal_identical_passes() -> None:
    m = _fm([[1.0, 2.0], [3.0, 4.0]])
    expect_testthat_equal(m.values, m)


def test_testthat_equal_within_mean_rel_passes() -> None:
    fixture = _fm([[1.0, 2.0], [3.0, 4.0]])
    # Tiny per-cell perturbations, each below the abs cap and mean-rel below tol.
    actual = fixture.values + np.array([[1e-6, -1e-6], [1e-6, -1e-6]])
    expect_testthat_equal(actual, fixture, tol=CBSEM_POINT_TOL, abs_cap=CBSEM_ABS_CAP)


def test_testthat_equal_single_cell_over_abs_cap_raises() -> None:
    fixture = _fm([[1.0, 2.0], [3.0, 4.0]])
    actual = fixture.values.copy()
    actual[0, 0] += 1e-4  # exceeds abs_cap 5e-5 even though mean-rel is tiny
    with pytest.raises(AssertionError):
        expect_testthat_equal(actual, fixture, tol=CBSEM_POINT_TOL, abs_cap=CBSEM_ABS_CAP)


def test_testthat_equal_mean_rel_over_tol_raises() -> None:
    fixture = _fm([[1.0, 1.0], [1.0, 1.0]])
    # Each diff 3e-5 < abs cap 5e-5, but mean-rel = 3e-5 > tol 1e-5.
    actual = fixture.values + 3e-5
    with pytest.raises(AssertionError):
        expect_testthat_equal(actual, fixture, tol=CBSEM_POINT_TOL, abs_cap=CBSEM_ABS_CAP)


def test_testthat_equal_na_cell_requires_nan_actual() -> None:
    fixture = NamedMatrix(("a",), ("x", "y"), np.array([[math.nan, 2.0]]))
    good = np.array([[math.nan, 2.0]])
    expect_testthat_equal(good, fixture)
    bad = np.array([[0.0, 2.0]])  # NA position is a real number -> fail
    with pytest.raises(AssertionError):
        expect_testthat_equal(bad, fixture)


def test_testthat_equal_accepts_fixture_matrix_actual() -> None:
    fixture = _fm([[1.0, 2.0]])
    expect_testthat_equal(fixture, fixture)


# --- expect_matrix_close / _na: per-cell -----------------------------------


def test_matrix_close_passes_within_tol() -> None:
    fixture = _fm([[1.0, 2.0]])
    actual = fixture.values + np.array([[5e-6, -5e-6]])
    expect_matrix_close(actual, fixture, 1e-5)


def test_matrix_close_fails_outside_tol() -> None:
    fixture = _fm([[1.0, 2.0]])
    actual = fixture.values + np.array([[2e-5, 0.0]])
    with pytest.raises(AssertionError):
        expect_matrix_close(actual, fixture, 1e-5)


def test_matrix_close_na_requires_matching_nan() -> None:
    fixture = NamedMatrix(("a",), ("x", "y"), np.array([[math.nan, 2.0]]))
    expect_matrix_close_na(np.array([[math.nan, 2.0]]), fixture, 1e-5)
    with pytest.raises(AssertionError):
        expect_matrix_close_na(np.array([[1.0, 2.0]]), fixture, 1e-5)
    with pytest.raises(AssertionError):
        # actual NaN where fixture has a real number must also fail
        expect_matrix_close_na(np.array([[math.nan, math.nan]]), fixture, 1e-5)
