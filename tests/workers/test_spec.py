"""Tests for the process-boundary serialization (workers/spec.py).

Everything crossing to a worker must be picklable plain data; interaction
methods and missing/inner-weights strategies pass BY NAME (custom callables
raise a clear error). Ports the intent of seminr-ts ``workers/spec.ts`` +
``specify/serialize.ts``, adapted to Python multiprocessing (pickle, not
structured clone).
"""

import pickle

import numpy as np
import pytest

from helpers.fixtures import load_mobi
from seminr.estimate.estimate_pls import estimate_pls, mean_replacement, na_omit
from seminr.estimate.schemes import path_factorial, path_weighting
from seminr.specify.constructs import composite, constructs, multi_items
from seminr.specify.interactions import interaction_term, product_indicator
from seminr.specify.relationships import paths, relationships
from seminr.workers.spec import (
    deserialize_measurement_model,
    estimation_inputs,
    inner_weights_from_name,
    inner_weights_name,
    missing_strategy_from_name,
    missing_strategy_name,
    serialize_estimation_spec,
    serialize_measurement_model,
)

_mobi = load_mobi()
_mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    composite("Expectation", multi_items("CUEX", [1, 2, 3])),
    composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    interaction_term("Image", "Expectation", product_indicator),
)
_sm = relationships(
    paths(["Image", "Expectation", "Image*Expectation"], "Satisfaction"),
)


def test_missing_strategy_by_name_round_trips() -> None:
    assert missing_strategy_name(mean_replacement) == "mean_replacement"
    assert missing_strategy_name(na_omit) == "na_omit"
    assert missing_strategy_from_name("mean_replacement") is mean_replacement
    assert missing_strategy_from_name("na_omit") is na_omit


def test_inner_weights_by_name_round_trips() -> None:
    assert inner_weights_name(path_weighting) == "path_weighting"
    assert inner_weights_name(path_factorial) == "path_factorial"
    assert inner_weights_from_name("path_weighting") is path_weighting
    assert inner_weights_from_name("path_factorial") is path_factorial


def test_custom_missing_strategy_raises_clear_error() -> None:
    def custom(data: object) -> object:  # pragma: no cover - only its name matters
        raise AssertionError

    with pytest.raises(ValueError, match=r"(?i)by name"):
        missing_strategy_name(custom)  # type: ignore[arg-type]


def test_serialize_rejects_custom_interaction_method() -> None:
    def custom_method(iv: str, moderator: str, weights: object):  # pragma: no cover
        raise AssertionError

    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        interaction_term("Image", "Expectation", custom_method),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match=r"(?i)by name"):
        serialize_measurement_model(mm)


def test_measurement_model_round_trip_reproduces_estimates() -> None:
    serialized = serialize_measurement_model(_mm)
    # The serialized form must be picklable plain data.
    reloaded = pickle.loads(pickle.dumps(serialized))
    restored = deserialize_measurement_model(reloaded)

    direct = estimate_pls(_mobi, _mm, _sm)
    via_serialized = estimate_pls(_mobi, restored, _sm)
    assert np.array_equal(direct.path_coef.values, via_serialized.path_coef.values)
    assert np.array_equal(direct.outer_loadings.values, via_serialized.outer_loadings.values)


def test_estimation_spec_is_picklable_and_reconstructs_options() -> None:
    model = estimate_pls(_mobi, _mm, _sm)
    spec = serialize_estimation_spec(model)
    reloaded = pickle.loads(pickle.dumps(spec))
    inputs = estimation_inputs(reloaded)
    assert inputs.options.inner_weights is path_weighting
    assert inputs.options.missing is mean_replacement
    assert inputs.options.max_it == model.settings.max_it
    # the restored measurement model reproduces the fit
    via = estimate_pls(_mobi, inputs.measurement_model, _sm)
    assert np.array_equal(via.path_coef.values, model.path_coef.values)
