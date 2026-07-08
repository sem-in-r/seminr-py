"""Failing tests for outer modes and inner weighting schemes (Slice 4.1b).

R-computed reference values ported verbatim from
``../seminr-ts/tests/estimate/schemes.test.ts``.
"""

import numpy as np
import pytest

from estimate.tiny import tiny_data, tiny_mm_matrix, tiny_sm
from seminr.estimate.data import Dataset
from seminr.estimate.schemes import (
    construct_mode_fn,
    mode_a,
    mode_b,
    path_factorial,
    path_weighting,
    unit_weights_fn,
)
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix

# Reproduce the state after initialization: normData = scale(data),
# scores0 = scale(normData %*% unit weights), then one inner-path pass.
_norm_values = stats.standardize(tiny_data.values, tiny_data.columns).values
_norm_data = Dataset(columns=tiny_data.columns, values=_norm_values)

_init_weights = np.array(
    [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]],
    dtype=np.float64,
)
_construct_names = ("X", "M", "Y")
_scores0 = Dataset(
    columns=_construct_names,
    values=stats.standardize(_norm_values @ _init_weights).values,
)

_paths_matrix = NamedMatrix(
    _construct_names,
    _construct_names,
    np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]], dtype=np.float64),
)

_ABS = 1e-12


def test_path_weighting_outgoing_correlations_incoming_betas():
    inner = path_weighting(tiny_sm, _scores0, ["Y"], _paths_matrix)
    assert inner.get("Y", "X") == pytest.approx(0.8948867664472078, abs=_ABS)
    assert inner.get("Y", "M") == pytest.approx(0.9412228841496683, abs=_ABS)
    assert inner.get("X", "Y") == pytest.approx(0.2996689070217557, abs=_ABS)
    assert inner.get("M", "Y") == pytest.approx(0.6782333196260708, abs=_ABS)
    assert inner.get("X", "M") == 0


def test_path_factorial_symmetric_correlations():
    inner = path_factorial(tiny_sm, _scores0, ["Y"], _paths_matrix)
    assert inner.get("X", "Y") == pytest.approx(0.8948867664472078, abs=_ABS)
    assert inner.get("Y", "X") == pytest.approx(0.8948867664472078, abs=_ABS)
    assert inner.get("M", "Y") == pytest.approx(0.9412228841496683, abs=_ABS)
    assert inner.get("X", "M") == 0


# scores after the first inner-path update, standardized
_inner1 = path_weighting(tiny_sm, _scores0, ["Y"], _paths_matrix)
_scores1 = Dataset(
    columns=_construct_names,
    values=stats.standardize(_scores0.values @ _inner1.values).values,
)


def test_mode_a_returns_item_score_covariances():
    w = mode_a(tiny_mm_matrix, "X", _norm_data, _scores1)
    assert w[0] == pytest.approx(0.9380357664567567, abs=_ABS)
    assert w[1] == pytest.approx(0.7733150581391607, abs=_ABS)


def test_mode_b_returns_regression_weights():
    w = mode_b(tiny_mm_matrix, "M", _norm_data, _scores1)
    assert w[0] == pytest.approx(0.4129241782709729, abs=_ABS)
    assert w[1] == pytest.approx(0.5823100206154758, abs=_ABS)


def test_unit_weights_returns_ones():
    assert list(unit_weights_fn(tiny_mm_matrix, "X", _norm_data, _scores1)) == [1, 1]


def test_construct_mode_fn_dispatch():
    assert construct_mode_fn(tiny_mm_matrix, "X") is mode_a
    assert construct_mode_fn(tiny_mm_matrix, "M") is mode_b
