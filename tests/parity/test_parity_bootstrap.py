"""M6 bootstrap parity with seminr, plus total_effects on M2 (Slice 6).

Ported from ``../seminr-ts/tests/bootstrap/parity-bootstrap.test.ts``. Feeding the
R-exported resample-index matrix reproduces seminr's paths/loadings/weights/
total-paths descriptives at 1e-5; ``total_effects`` matches M2's fixture.
"""

from helpers.fixtures import (
    PLS_TOL,
    expect_matrix_close,
    load_fixture,
    load_mobi,
    to_index_matrix,
    to_matrix,
)
from seminr.bootstrap.bootstrap import bootstrap_model, total_effects
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.constructs import (
    composite,
    constructs,
    multi_items,
    regression_weights,
    single_item,
)
from seminr.specify.relationships import paths, relationships

_mobi = load_mobi()

_m1_mm = constructs(
    composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
    composite("Expectation", multi_items("CUEX", [1, 2, 3])),
    composite("Value", multi_items("PERV", [1, 2]), regression_weights),
    composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
)
_m1_sm = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))


def _load_boot_indices():
    return to_index_matrix(load_fixture("boot_indices")["indices"])


def test_m6_bootstrap_parity_with_seminr():
    fx = load_fixture("M6_bootstrap")
    model = estimate_pls(_mobi, _m1_mm, _m1_sm)
    boot = bootstrap_model(model, nboot=200, indices=_load_boot_indices())

    assert boot.boots == fx["boots"]
    expect_matrix_close(
        boot.paths_descriptives, to_matrix(fx["pathsDescriptives"]), PLS_TOL, "M6.paths"
    )
    expect_matrix_close(
        boot.loadings_descriptives, to_matrix(fx["loadingsDescriptives"]), PLS_TOL, "M6.loadings"
    )
    expect_matrix_close(
        boot.weights_descriptives, to_matrix(fx["weightsDescriptives"]), PLS_TOL, "M6.weights"
    )
    expect_matrix_close(
        boot.total_paths_descriptives,
        to_matrix(fx["totalPathsDescriptives"]),
        PLS_TOL,
        "M6.totalPaths",
    )


def test_total_effects_matches_m2_fixture():
    fx = load_fixture("M2_full_ecsi")
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    sm = relationships(
        paths("Image", ["Expectation", "Satisfaction", "Loyalty"]),
        paths("Expectation", ["Quality", "Value", "Satisfaction"]),
        paths("Quality", ["Value", "Satisfaction"]),
        paths("Value", ["Satisfaction"]),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
        paths("Complaints", ["Loyalty"]),
    )
    model = estimate_pls(_mobi, mm, sm)
    expect_matrix_close(
        total_effects(model.path_coef), to_matrix(fx["totalEffects"]), PLS_TOL, "M2"
    )
