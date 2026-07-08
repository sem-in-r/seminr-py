"""Bootstrap mechanics on the tiny model + summary helpers (Slice 6).

Ported from ``../seminr-ts/tests/bootstrap/bootstrap.test.ts``: index injection,
descriptives math (mean/SD across replications), failed-replication dropping and
counting, default-resampler seed reproducibility, the named-argument form, and
``total_effects`` / ``boot_t_values`` / ``boot_percentile_cis`` /
``boot_p_values`` summary helpers.
"""

import math

import numpy as np

from estimate.tiny import tiny_data, tiny_mm, tiny_sm
from seminr.bootstrap.bootstrap import (
    boot_p_values,
    boot_percentile_cis,
    boot_t_values,
    bootstrap_model,
    total_effects,
)
from seminr.estimate.estimate_pls import estimate_pls
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix

_model = estimate_pls(tiny_data, tiny_mm, tiny_sm)
_IDENTITY = [0, 1, 2, 3, 4, 5]


def test_total_effects_sums_powers_of_the_path_matrix():
    # X -> M -> Y with direct X -> Y
    b = NamedMatrix(
        ("X", "M", "Y"),
        ("X", "M", "Y"),
        np.array([[0, 0.5, 0.2], [0, 0, 0.4], [0, 0, 0]], dtype=np.float64),
    )
    total = total_effects(b)
    assert math.isclose(total.get("X", "M"), 0.5, abs_tol=1e-12)
    assert math.isclose(total.get("M", "Y"), 0.4, abs_tol=1e-12)
    # direct 0.2 + indirect 0.5*0.4 = 0.4
    assert math.isclose(total.get("X", "Y"), 0.4, abs_tol=1e-12)


def test_injected_indices_pick_rows_per_replication():
    # identity resampling -> every replication equals the original fit, so
    # Boot SD is 0 and Boot Mean equals the PLS estimate
    boot = bootstrap_model(_model, nboot=3, indices=[_IDENTITY, _IDENTITY, _IDENTITY])
    assert boot.boots == 3
    est = boot.paths_descriptives.get("X", "Y PLS Est.")
    assert math.isclose(est, _model.path_coef.get("X", "Y"), abs_tol=1e-12)
    assert math.isclose(boot.paths_descriptives.get("X", "Y Boot Mean"), est, abs_tol=1e-12)
    assert math.isclose(boot.paths_descriptives.get("X", "Y Boot SD"), 0.0, abs_tol=1e-12)


def test_descriptives_are_mean_and_sd_across_replications():
    boot = bootstrap_model(
        _model,
        nboot=3,
        indices=[[0, 1, 2, 3, 4, 5], [0, 0, 2, 3, 4, 5], [1, 1, 2, 3, 4, 4]],
    )
    reps = [rep.get("X", "Y") for rep in boot.boot_paths]
    assert len(reps) == 3
    assert math.isclose(
        boot.paths_descriptives.get("X", "Y Boot Mean"), stats.mean(reps), abs_tol=1e-12
    )
    assert math.isclose(
        boot.paths_descriptives.get("X", "Y Boot SD"), stats.sd(reps), abs_tol=1e-12
    )


def test_failed_replications_are_dropped_and_counted():
    # a constant column cannot be standardized -> that replication fails
    degenerate = [0, 0, 0, 0, 0, 0]
    boot = bootstrap_model(_model, nboot=3, indices=[_IDENTITY, degenerate, [1, 1, 2, 3, 4, 4]])
    assert boot.boots == 2
    assert boot.fails == 1
    assert len(boot.boot_paths) == 2


def test_default_resampler_is_reproducible_for_a_seed():
    a = bootstrap_model(_model, nboot=5, seed=7)
    b = bootstrap_model(_model, nboot=5, seed=7)
    assert a.paths_descriptives.get("X", "Y Boot Mean") == b.paths_descriptives.get(
        "X", "Y Boot Mean"
    )


def test_seed_is_recorded_only_for_the_default_resampler():
    assert bootstrap_model(_model, nboot=3, seed=7).seed == 7
    # injecting indices bypasses the seeded resampler
    assert bootstrap_model(_model, nboot=3, indices=[_IDENTITY] * 3).seed is None


def test_t_values_are_estimate_over_boot_sd():
    boot = bootstrap_model(_model, nboot=5, seed=7)
    t = boot_t_values(boot.paths_descriptives)
    est = boot.paths_descriptives.get("X", "Y PLS Est.")
    sd = boot.paths_descriptives.get("X", "Y Boot SD")
    assert math.isclose(t.get("X", "Y"), est / sd, rel_tol=1e-12)


def test_percentile_cis_use_type7_quantiles():
    reps = [NamedMatrix(("A",), ("B",), np.array([[v]])) for v in (0.1, 0.2, 0.4)]
    ci = boot_percentile_cis(reps, alpha=0.1)
    assert math.isclose(
        ci.lower.get("A", "B"), stats.quantile([0.1, 0.2, 0.4], 0.05), abs_tol=1e-12
    )
    assert math.isclose(
        ci.upper.get("A", "B"), stats.quantile([0.1, 0.2, 0.4], 0.95), abs_tol=1e-12
    )


def test_boot_p_values_are_two_min_of_tail_shares():
    # 4 reps: one <= 0, three > 0 -> p = 2 * min(1/4, 3/4) = 0.5
    reps = [NamedMatrix(("A",), ("B",), np.array([[v]])) for v in (-0.1, 0.2, 0.3, 0.4)]
    p = boot_p_values(reps)
    assert math.isclose(p.get("A", "B"), 0.5, abs_tol=1e-12)
