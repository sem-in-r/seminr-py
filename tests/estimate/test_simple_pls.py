"""Failing tests for the simplePLS core loop (Slice 4.1a/4.1b).

R-computed reference values ported verbatim from
``../seminr-ts/tests/estimate/simplePls.test.ts`` (tiny 3-construct model).
"""

import pytest

from estimate.tiny import tiny_data, tiny_mm_matrix, tiny_sm
from seminr.estimate.data import Dataset
from seminr.estimate.simple_pls import (
    initial_outer_weights,
    initial_paths_matrix,
    simple_pls,
)

_MM_VARIABLES = ("x1", "x2", "m1", "m2", "y1", "y2")
_CONSTRUCTS = ("X", "M", "Y")
_ABS10 = 1e-10
_ABS12 = 1e-12


def test_initial_outer_weights_membership_mask():
    w = initial_outer_weights(tiny_mm_matrix, _MM_VARIABLES, _CONSTRUCTS)
    assert w.rows == _MM_VARIABLES
    assert w.cols == _CONSTRUCTS
    assert w.get("x1", "X") == 1
    assert w.get("x1", "M") == 0
    assert w.get("m2", "M") == 1
    assert w.get("y2", "Y") == 1


def test_initial_paths_matrix_source_target_ones():
    p = initial_paths_matrix(tiny_sm, _CONSTRUCTS)
    assert p.get("X", "Y") == 1
    assert p.get("M", "Y") == 1
    assert p.get("Y", "X") == 0
    assert p.get("X", "M") == 0


def test_single_iteration_matches_r_maxit_zero():
    fit = simple_pls(tiny_data, tiny_sm, tiny_mm_matrix, max_it=0)
    assert fit.iterations == 0
    assert fit.outer_weights.get("x1", "X") == pytest.approx(0.5729950410596034, abs=_ABS12)
    assert fit.outer_weights.get("x2", "X") == pytest.approx(0.4723761175591433, abs=_ABS12)
    assert fit.outer_weights.get("m1", "M") == pytest.approx(0.4379620542718445, abs=_ABS12)
    assert fit.outer_weights.get("m2", "M") == pytest.approx(0.6176186967779735, abs=_ABS12)
    assert fit.outer_weights.get("y1", "Y") == pytest.approx(0.5680866515517199, abs=_ABS12)
    assert fit.outer_weights.get("y2", "Y") == pytest.approx(0.5001991752822789, abs=_ABS12)
    assert fit.weight_diff == pytest.approx(2.830762263497437, abs=1e-10)


def test_converges_to_r_solution_default_settings():
    fit = simple_pls(tiny_data, tiny_sm, tiny_mm_matrix)
    assert fit.iterations == 8

    assert fit.outer_weights.get("x1", "X") == pytest.approx(0.5733511349587112, abs=_ABS10)
    assert fit.outer_weights.get("m1", "M") == pytest.approx(0.4504418580777681, abs=_ABS10)
    assert fit.outer_weights.get("y2", "Y") == pytest.approx(0.5029103546056903, abs=_ABS10)

    assert fit.path_coef.get("X", "Y") == pytest.approx(0.2832609788944624, abs=_ABS10)
    assert fit.path_coef.get("M", "Y") == pytest.approx(0.6885087884685204, abs=_ABS10)
    assert fit.path_coef.get("Y", "X") == 0

    assert fit.outer_loadings.get("x1", "X") == pytest.approx(0.9644480475882252, abs=_ABS10)
    assert fit.outer_loadings.get("m2", "M") == pytest.approx(0.9609108670926607, abs=_ABS10)
    assert fit.outer_loadings.get("x1", "M") == 0

    assert fit.r_squared.get("Rsq", "Y") == pytest.approx(0.907743448408207, abs=_ABS10)
    assert fit.r_squared.get("AdjRsq", "Y") == pytest.approx(0.8462390806803449, abs=_ABS10)

    # first construct-scores row (name "1"), and M for row "2"
    assert fit.construct_scores.get("1", "X") == pytest.approx(-1.144625436754309, abs=_ABS10)
    assert fit.construct_scores.get("2", "M") == pytest.approx(-0.7587415052972847, abs=_ABS10)

    assert fit.mean_data["m2"] == pytest.approx(4.0, abs=_ABS12)
    assert fit.sd_data["y1"] == pytest.approx(1.722401424368508, abs=_ABS12)
    assert fit.constructs == list(_CONSTRUCTS)
    assert fit.mm_variables == list(_MM_VARIABLES)


def test_iterations_equal_maxit_when_not_converged():
    fit = simple_pls(tiny_data, tiny_sm, tiny_mm_matrix, max_it=2)
    assert fit.iterations == 2


def test_zero_variance_item_raises():
    const_values = tiny_data.values.copy()
    const_values[:, 0] = 5.0
    const_data = Dataset(columns=tiny_data.columns, values=const_values)
    with pytest.raises(ValueError, match=r"(?i)variance"):
        simple_pls(const_data, tiny_sm, tiny_mm_matrix)
