"""PLS-MGA: significance of path differences between two data subgroups.

Ports seminr-ts ``src/mga/estimatePlsMga.ts`` (seminr's ``estimate_pls_mga``,
estimate_pls_mga.R:45-120; Henseler, Ringle & Sinkovics 2009). The data is split
by a boolean ``condition`` (TRUE rows = group 1); each group is re-estimated
(:func:`seminr.estimate.rerun.rerun`) and bootstrapped, then per declared path
the two bootstrap distributions give a nonparametric p-value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from seminr.bootstrap.bootstrap import BootModel, IndexMatrix, bootstrap_model
from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import PlsModel
from seminr.estimate.rerun import rerun
from seminr.math import stats

#: A condition selecting group 1 rows: a boolean mask or a Dataset row-predicate.
MgaCondition = Sequence[bool] | npt.NDArray[np.bool_] | Callable[[Dataset], npt.ArrayLike]


@dataclass(frozen=True)
class PlsMgaPath:
    """One declared structural path's MGA result row."""

    source: str
    target: str
    #: Path estimate on the full sample.
    estimate: float
    group1_beta: float
    group2_beta: float
    diff: float
    group1_beta_mean: float
    group2_beta_mean: float
    pls_mga_p: float


def henseler_p(boot1: npt.ArrayLike, boot2: npt.ArrayLike) -> float:
    """Henseler's nonparametric p-value from two bootstrap path distributions.

    ``p = 1 - (1/J²) Σ_{j,k} Θ(2μ₁ - β₁ⱼ - 2μ₂ + β₂ₖ)``, Θ the unit step. The two
    inputs must already be truncated to the common ``J`` successful boots.
    """
    b1 = np.asarray(boot1, dtype=np.float64)
    b2 = np.asarray(boot2, dtype=np.float64)
    j = b1.shape[0]
    left = 2 * float(np.mean(b1)) - b1 - 2 * float(np.mean(b2))  # (J,)
    grid = left[:, None] + b2[None, :]  # (J, J)
    favorable = int(np.count_nonzero(grid > 0))
    return float(1 - favorable / (j * j))


def _resolve_condition(model: PlsModel, condition: MgaCondition) -> npt.NDArray[np.bool_]:
    mask = condition(model.rawdata) if callable(condition) else condition
    keep = np.asarray(mask, dtype=bool)
    if keep.shape != (model.rawdata.values.shape[0],):
        raise ValueError("condition must have one entry per data row")
    return keep


def _subset_rows(data: Dataset, keep: npt.NDArray[np.bool_], invert: bool) -> Dataset:
    mask = ~keep if invert else keep
    return Dataset(data.columns, np.ascontiguousarray(data.values[mask]))


def _boot_path_column(boot: BootModel, source: str, target: str, j: int) -> npt.NDArray[np.float64]:
    """Per-replication coefficients of one declared path, truncated to ``j`` boots."""
    return np.array([rep.get(source, target) for rep in boot.boot_paths[:j]], dtype=np.float64)


def estimate_pls_mga(
    model: PlsModel,
    condition: MgaCondition,
    *,
    nboot: int = 2000,
    seed: int | None = None,
    group1_indices: IndexMatrix | None = None,
    group2_indices: IndexMatrix | None = None,
    cores: int | None = None,
) -> list[PlsMgaPath]:
    """PLS-MGA over a boolean ``condition`` (TRUE rows = group 1).

    Returns one row per declared structural path. Pass ``group1_indices`` /
    ``group2_indices`` (0-based resample matrices within each group's rows) for
    exact R parity, or rely on the seeded default resampler. ``cores`` threads
    into each group's bootstrap (spawn-based process pool); the group-boot
    distributions and Henseler p-values are identical to the sequential run.
    """
    keep = _resolve_condition(model, condition)
    group1_model = rerun(model, data=_subset_rows(model.rawdata, keep, invert=False))
    group2_model = rerun(model, data=_subset_rows(model.rawdata, keep, invert=True))

    group1_boot = bootstrap_model(
        group1_model, nboot, seed=seed, indices=group1_indices, cores=cores
    )
    group2_boot = bootstrap_model(
        group2_model, nboot, seed=seed, indices=group2_indices, cores=cores
    )

    # PLSc may not resolve in some resamples -- truncate both groups to J boots.
    j = min(group1_boot.boots, group2_boot.boots)

    rows: list[PlsMgaPath] = []
    for path in model.sm_matrix.to_rows():
        source, target = path.source, path.target
        boot1 = _boot_path_column(group1_boot, source, target, j)
        boot2 = _boot_path_column(group2_boot, source, target, j)
        group1_beta = group1_model.path_coef.get(source, target)
        group2_beta = group2_model.path_coef.get(source, target)
        rows.append(
            PlsMgaPath(
                source=source,
                target=target,
                estimate=model.path_coef.get(source, target),
                group1_beta=group1_beta,
                group2_beta=group2_beta,
                diff=group1_beta - group2_beta,
                group1_beta_mean=stats.mean(boot1),
                group2_beta_mean=stats.mean(boot2),
                pls_mga_p=henseler_p(boot1, boot2),
            )
        )
    return rows
