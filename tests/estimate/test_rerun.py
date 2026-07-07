"""rerun(model, ...) faithful re-estimation with selective overrides."""

from __future__ import annotations

import numpy as np

from helpers.fixtures import load_mobi
from seminr import (
    composite,
    constructs,
    estimate_pls,
    multi_items,
    na_omit,
    paths,
    reflective,
    relationships,
)
from seminr.estimate.rerun import rerun


def _same_matrix(a, b) -> bool:
    return a.rows == b.rows and a.cols == b.cols and np.array_equal(a.values, b.values)


def _m1():
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))
    return estimate_pls(mobi, mm, sm)


def test_rerun_reproduces_original_when_nothing_overridden() -> None:
    model = _m1()
    again = rerun(model)
    assert _same_matrix(again.path_coef, model.path_coef)
    assert _same_matrix(again.outer_loadings, model.outer_loadings)
    assert _same_matrix(again.outer_weights, model.outer_weights)
    assert _same_matrix(again.construct_scores, model.construct_scores)
    assert again.iterations == model.iterations


def test_rerun_with_overridden_measurement_model() -> None:
    model = _m1()
    mobi = load_mobi()
    reflective_mm = constructs(
        reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
        reflective("Value", multi_items("PERV", [1, 2])),
        reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    direct = estimate_pls(mobi, reflective_mm, model.structural_model)
    again = rerun(model, measurement_model=reflective_mm)
    assert _same_matrix(again.path_coef, direct.path_coef)
    assert _same_matrix(again.outer_loadings, direct.outer_loadings)


def test_rerun_carries_non_default_settings() -> None:
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    sm = relationships(paths("Image", "Satisfaction"))
    values = mobi.values.copy()
    imag1 = mobi.columns.index("IMAG1")
    values[2, imag1] = np.nan
    with_holes = type(mobi)(columns=mobi.columns, values=values)
    model = estimate_pls(with_holes, mm, sm, missing=na_omit, max_it=150, stop_criterion=5)
    again = rerun(model)
    assert again.settings == model.settings
    assert again.missing is na_omit
    assert again.data.values.shape[0] == model.data.values.shape[0]  # na_omit row drop preserved
    assert _same_matrix(again.path_coef, model.path_coef)


def test_rerun_with_data_override_reestimates() -> None:
    model = _m1()
    subset = type(model.rawdata)(columns=model.rawdata.columns, values=model.rawdata.values[:100])
    again = rerun(model, data=subset)
    assert again.data.values.shape[0] == 100
    assert not _same_matrix(again.path_coef, model.path_coef)
