"""Parallel bootstrap must equal the sequential bootstrap EXACTLY (Slice 19).

Same descriptives, per-replication order preserved across chunks, fail counting
preserved. Ports the intent of seminr-ts ``bootstrap/parallel.ts`` +
``bootstrap/chunk.ts``, adapted to ``concurrent.futures.ProcessPoolExecutor``
(spawn). Worker counts and nboot are kept small for speed/determinism.
"""

import numpy as np

from helpers.fixtures import load_fixture, load_mobi, to_index_matrix
from seminr.bootstrap.bootstrap import BootModel, bootstrap_model
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import composite, constructs, multi_items, regression_weights
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()
_mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    composite("Expectation", multi_items("CUEX", [1, 2, 3])),
    composite("Value", multi_items("PERV", [1, 2]), regression_weights),
    composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))


def _assert_boot_equal(a: BootModel, b: BootModel) -> None:
    assert a.boots == b.boots
    assert a.fails == b.fails
    for name in (
        "paths_descriptives",
        "loadings_descriptives",
        "weights_descriptives",
        "htmt_descriptives",
        "total_paths_descriptives",
    ):
        ma = getattr(a, name)
        mb = getattr(b, name)
        assert ma.rows == mb.rows and ma.cols == mb.cols, name
        assert np.array_equal(ma.values, mb.values, equal_nan=True), name
    # per-replication arrays preserved in order across chunks
    assert len(a.boot_paths) == len(b.boot_paths)
    for x, y in zip(a.boot_paths, b.boot_paths, strict=True):
        assert np.array_equal(x.values, y.values)


def test_parallel_equals_sequential_with_injected_indices() -> None:
    model = estimate_pls(_mobi, _mm, _sm)
    indices = to_index_matrix(load_fixture("boot_indices")["indices"])[:24]
    sequential = bootstrap_model(model, nboot=24, indices=indices)
    parallel = bootstrap_model(model, nboot=24, indices=indices, cores=2)
    _assert_boot_equal(sequential, parallel)


def test_parallel_equals_sequential_with_seed() -> None:
    model = estimate_pls(_mobi, _mm, _sm)
    sequential = bootstrap_model(model, nboot=16, seed=123)
    parallel = bootstrap_model(model, nboot=16, seed=123, cores=3)
    _assert_boot_equal(sequential, parallel)
    assert parallel.seed == 123


def test_parallel_preserves_fail_counting_across_chunks() -> None:
    model = estimate_pls(_mobi, _mm, _sm)
    good = to_index_matrix(load_fixture("boot_indices")["indices"])[:10].tolist()
    n = _mobi.values.shape[0]
    degenerate = [0] * n  # a single-row resample -> zero variance -> failed replication
    # interleave failures so both chunks see one
    indices = [good[0], degenerate, good[1], good[2], degenerate, good[3]]
    sequential = bootstrap_model(model, nboot=len(indices), indices=indices)
    parallel = bootstrap_model(model, nboot=len(indices), indices=indices, cores=2)
    assert sequential.fails == 2
    _assert_boot_equal(sequential, parallel)


def test_cores_one_is_sequential() -> None:
    model = estimate_pls(_mobi, _mm, _sm)
    seq = bootstrap_model(model, nboot=8, seed=7)
    one = bootstrap_model(model, nboot=8, seed=7, cores=1)
    _assert_boot_equal(seq, one)
