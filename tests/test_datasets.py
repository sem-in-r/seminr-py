"""Tests for the bundled dataset loaders in :mod:`seminr.datasets`."""

from __future__ import annotations

import numpy as np


def test_load_corp_rep_shape_and_columns() -> None:
    from seminr.datasets import load_corp_rep

    corp_rep = load_corp_rep()
    assert corp_rep.values.shape == (344, 41)
    assert corp_rep.columns[0] == "servicetype"
    assert corp_rep.columns[1] == "serviceprovider"
    assert corp_rep.columns[2] == "cusa"
    assert corp_rep.columns[-1] == "switch_4"
    assert len(corp_rep.columns) == 41


def test_load_corp_rep_exact_cells() -> None:
    from seminr.datasets import load_corp_rep

    corp_rep = load_corp_rep()
    cols = corp_rep.columns
    values = corp_rep.values

    # Cross-checked against the R data (corp_rep_data, seminr).
    assert values[0, cols.index("cusa")] == 5.0
    assert values[343, cols.index("switch_4")] == 4.0
    assert values[0, 0] == 2.0
    assert values[0, 1] == 3.0


def test_load_corp_rep_preserves_missing_code_minus99() -> None:
    from seminr.datasets import load_corp_rep

    corp_rep = load_corp_rep()
    # -99 is R seminr's raw missing-value code; it must survive verbatim
    # (downstream passes missing_value="-99" explicitly).
    assert np.count_nonzero(corp_rep.values == -99) == 11
    # First -99 in the R data is at row 178, column "cusa" (1-based).
    assert corp_rep.values[177, corp_rep.columns.index("cusa")] == -99.0
