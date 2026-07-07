"""Parallel PLS-MGA must equal the sequential result EXACTLY (Slice 19).

``cores`` threads into each group's bootstrap; the group-boot distributions and
Henseler p-values are unchanged. Uses the injected R index matrices so both runs
are deterministic.
"""

from evaluate.models import m2_model
from helpers.fixtures import load_fixture, load_mobi
from seminr.estimate.data import get_column
from seminr.mga.estimate_pls_mga import estimate_pls_mga


def test_mga_parallel_equals_sequential() -> None:
    fx = load_fixture("M9_mga_ecsi")
    idx = load_fixture("mga_indices")
    group1_indices = [[i - 1 for i in row] for row in idx["group1"]]
    group2_indices = [[i - 1 for i in row] for row in idx["group2"]]

    mobi = load_mobi()
    condition = get_column(mobi, "CUEX1") < 8
    kwargs = dict(
        nboot=fx["settings"]["nboot"],
        group1_indices=group1_indices,
        group2_indices=group2_indices,
    )
    sequential = estimate_pls_mga(m2_model(), condition, **kwargs)
    parallel = estimate_pls_mga(m2_model(), condition, cores=2, **kwargs)

    assert len(sequential) == len(parallel)
    for a, b in zip(sequential, parallel, strict=True):
        assert a.source == b.source and a.target == b.target
        assert a.group1_beta == b.group1_beta
        assert a.group2_beta == b.group2_beta
        assert a.group1_beta_mean == b.group1_beta_mean
        assert a.group2_beta_mean == b.group2_beta_mean
        assert a.pls_mga_p == b.pls_mga_p
