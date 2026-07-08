"""Failing tests for ``seminr.math.NamedMatrix`` (Slice 2.1b).

Ported from ``../seminr-ts/tests/math/matrix.test.ts`` (name-addressable get/set,
matmul, transpose, zeros), adapted to a frozen, functionally-updated value class:
``set`` returns a new matrix rather than mutating in place.
"""

import numpy as np
import pytest

from seminr.math import NamedMatrix


def test_zeros_builds_named_zero_matrix() -> None:
    m = NamedMatrix.zeros(("a", "b"), ("x", "y", "z"))
    assert m.shape == (2, 3)
    np.testing.assert_array_equal(m.values, np.zeros((2, 3)))
    assert m.get("b", "z") == 0.0


def test_get_reads_cell_by_name() -> None:
    m = NamedMatrix(("r1",), ("c1", "c2"), np.array([[7.0, 8.0]]))
    assert m.get("r1", "c2") == 8.0
    assert m.get("r1", "c1") == 7.0


def test_set_is_functional_and_leaves_original_unchanged() -> None:
    m = NamedMatrix(("a", "b"), ("x", "y"), np.zeros((2, 2)))
    m2 = m.set("a", "y", 3.5)
    assert m2.get("a", "y") == 3.5
    assert m2.values[0, 1] == 3.5
    # original untouched
    assert m.get("a", "y") == 0.0
    assert m2 is not m


def test_get_and_set_raise_on_unknown_names() -> None:
    m = NamedMatrix(("a",), ("x",), np.array([[1.0]]))
    with pytest.raises(KeyError, match="nope"):
        m.get("nope", "x")
    with pytest.raises(KeyError, match="nope"):
        m.get("a", "nope")
    with pytest.raises(KeyError, match="nope"):
        m.set("a", "nope", 1.0)


def test_construction_rejects_shape_name_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        NamedMatrix(("a", "b"), ("x",), np.array([[1.0]]))


def test_matmul_multiplies_and_preserves_outer_names() -> None:
    a = NamedMatrix(("r1", "r2"), ("k1", "k2"), np.array([[1.0, 2.0], [3.0, 4.0]]))
    b = NamedMatrix(("k1", "k2"), ("c1", "c2"), np.array([[5.0, 6.0], [7.0, 8.0]]))
    out = a.matmul(b)
    assert out.rows == ("r1", "r2")
    assert out.cols == ("c1", "c2")
    np.testing.assert_array_equal(out.values, [[19.0, 22.0], [43.0, 50.0]])


def test_matmul_rectangular() -> None:
    a = NamedMatrix(("r1", "r2"), ("k1", "k2", "k3"), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    b = NamedMatrix(("k1", "k2", "k3"), ("c1",), np.array([[1.0], [0.0], [2.0]]))
    out = a.matmul(b)
    assert out.shape == (2, 1)
    np.testing.assert_array_equal(out.values, [[7.0], [16.0]])


def test_transpose_swaps_names_and_values() -> None:
    m = NamedMatrix(("r1", "r2"), ("c1", "c2", "c3"), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    t = m.transpose()
    assert t.rows == ("c1", "c2", "c3")
    assert t.cols == ("r1", "r2")
    np.testing.assert_array_equal(t.values, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])


def test_select_rows_reorders_and_subsets() -> None:
    m = NamedMatrix(("a", "b", "c"), ("x", "y"), np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    sub = m.select_rows(("c", "a"))
    assert sub.rows == ("c", "a")
    assert sub.cols == ("x", "y")
    np.testing.assert_array_equal(sub.values, [[5.0, 6.0], [1.0, 2.0]])
