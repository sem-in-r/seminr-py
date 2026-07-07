"""Failing tests for the estimation data container and intake (Slice 4.2).

``Dataset`` is the internal column-named float64 container; ``as_dataset`` accepts
a pandas DataFrame (duck-typed), a dict of columns, or a ``(columns, 2-D array)``
pair, always producing a float64 C-order matrix (pitfall 19).
"""

import numpy as np
import pytest

from seminr.estimate.data import (
    Dataset,
    as_dataset,
    column_index,
    get_column,
    select_columns,
)


def test_get_column_and_index_by_name():
    ds = Dataset(columns=("a", "b"), values=np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert column_index(ds, "b") == 1
    assert list(get_column(ds, "a")) == [1.0, 3.0]


def test_column_index_unknown_name_raises():
    ds = Dataset(columns=("a",), values=np.array([[1.0]]))
    with pytest.raises(ValueError, match="Unknown column"):
        column_index(ds, "z")


def test_select_columns_subsets_and_reorders():
    ds = Dataset(columns=("a", "b", "c"), values=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    sub = select_columns(ds, ["c", "a"])
    assert sub.columns == ("c", "a")
    assert sub.values.tolist() == [[3.0, 1.0], [6.0, 4.0]]


def test_as_dataset_passthrough():
    ds = Dataset(columns=("a",), values=np.array([[1.0]]))
    assert as_dataset(ds) is ds


def test_as_dataset_from_dict_of_columns():
    ds = as_dataset({"a": [1, 2, 3], "b": [4, 5, 6]})
    assert ds.columns == ("a", "b")
    assert ds.values.dtype == np.float64
    assert ds.values.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]


def test_as_dataset_from_columns_and_matrix_pair():
    ds = as_dataset((["a", "b"], [[1, 2], [3, 4]]))
    assert ds.columns == ("a", "b")
    assert ds.values.dtype == np.float64
    assert ds.values.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_as_dataset_duck_types_pandas_like_frame():
    class FakeFrame:
        columns = ("a", "b")

        def to_numpy(self):
            return np.array([[1, 2], [3, 4]], dtype=np.int64)

    ds = as_dataset(FakeFrame())
    assert ds.columns == ("a", "b")
    # integer input from a CSV/frame is coerced to float64 (pitfall 19)
    assert ds.values.dtype == np.float64
    assert ds.values.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_dataset_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        Dataset(columns=("a", "b"), values=np.array([[1.0]]))
