"""Bootstrapped-model summary tables (report_paths_and_intervals.R:271-357).

One row per nonzero original cell with original estimate, boot mean/SD, t,
percentile CI bounds, and the bootstrap p-value. ``parse_boot_array_htmt`` is the
HTMT variant (t tests distance from 1); ``boot_paths_df`` is the replication-by-
path draw matrix (boot_utils.R:30-45).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from seminr.bootstrap.bootstrap import BootModel, total_effects
from seminr.evaluate.effects import total_indirect_effects
from seminr.evaluate.validity import htmt
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix

#: seminr renders t-statistics past this magnitude as NA (division by ~zero SD).
_T_STAT_CUTOFF = 999999999

_COLUMN_STEM = (
    "Original Est.",
    "Bootstrap Mean",
    "Bootstrap SD",
    "T Stat.",
)


def _parse_boot(
    original: NamedMatrix,
    replications: Sequence[NamedMatrix],
    alpha: float,
    t_numerator: Callable[[float], float] = lambda o: o,
    p_reference: float = 0.0,
) -> NamedMatrix:
    lower_pct = (100 * alpha) / 2
    labels: list[str] = []
    values: list[list[float]] = []
    for i in range(len(original.rows)):
        for j in range(len(original.cols)):
            cell = float(original.values[i, j])
            estimate = 0.0 if math.isnan(cell) else cell
            if estimate == 0:
                continue
            reps = [float(rep.values[i, j]) for rep in replications]
            boot_sd = stats.sd(reps)
            t_stat = t_numerator(estimate) / boot_sd
            if p_reference == 0:
                below = sum(1 for v in reps if v <= 0)
            else:
                below = sum(1 for v in reps if v < p_reference)
            p_low = below / len(reps)
            p_value = 2 * min(p_low, 1 - p_low)
            labels.append(f"{original.rows[i]}  ->  {original.cols[j]}")
            values.append(
                [
                    estimate,
                    stats.mean(reps),
                    boot_sd,
                    math.nan if t_stat > _T_STAT_CUTOFF else t_stat,
                    stats.quantile(reps, alpha / 2),
                    stats.quantile(reps, 1 - alpha / 2),
                    p_value,
                ]
            )
    cols = (
        *_COLUMN_STEM,
        f"{lower_pct}% CI",
        f"{100 - lower_pct}% CI",
        "Bootstrap P Val",
    )
    arr = np.array(values, dtype=np.float64).reshape(len(labels), len(cols))
    return NamedMatrix(tuple(labels), cols, arr)


def parse_boot_array(
    original: NamedMatrix, replications: Sequence[NamedMatrix], alpha: float = 0.05
) -> NamedMatrix:
    """Boot summary table over the nonzero cells of an original matrix."""
    return _parse_boot(original, replications, alpha)


def parse_boot_array_htmt(
    original: NamedMatrix, replications: Sequence[NamedMatrix], alpha: float = 0.05
) -> NamedMatrix:
    """HTMT variant: t tests distance from 1, p-value counts replicates below/above 1."""
    return _parse_boot(original, replications, alpha, t_numerator=lambda o: 1 - o, p_reference=1.0)


def boot_paths_df(boot: BootModel) -> NamedMatrix:
    """Replication-by-path draw matrix (boot_paths_df, boot_utils.R:30-45)."""
    paths = boot.model.sm_matrix.to_rows()
    rows = tuple(str(k + 1) for k in range(len(boot.boot_paths)))
    cols = tuple(f"{p.source} -> {p.target}" for p in paths)
    values = np.array(
        [[rep.get(p.source, p.target) for p in paths] for rep in boot.boot_paths],
        dtype=np.float64,
    ).reshape(len(rows), len(cols))
    return NamedMatrix(rows, cols, values)


@dataclass(frozen=True)
class PlsBootSummary:
    """Bootstrapped-model summary tables, as seminr's ``summary.boot_seminr_model``."""

    nboot: int
    bootstrapped_paths: NamedMatrix
    bootstrapped_weights: NamedMatrix
    bootstrapped_loadings: NamedMatrix
    bootstrapped_htmt: NamedMatrix
    bootstrapped_total_paths: NamedMatrix
    #: None when the model has no indirect effects (seminr's "No indirect effects").
    bootstrapped_total_indirect_paths: NamedMatrix | None


def summarize_pls_boot(boot: BootModel, alpha: float = 0.05) -> PlsBootSummary:
    """Summarize a bootstrapped PLS model, as seminr's ``summary()`` on a boot model."""
    path_coef = boot.model.path_coef
    total_indirect = total_indirect_effects(path_coef)
    has_indirect = bool(np.any(total_indirect.values != 0))
    indirect_replications = [
        NamedMatrix(tp.rows, tp.cols, tp.values - boot.boot_paths[k].values)
        for k, tp in enumerate(boot.boot_total_paths)
    ]
    return PlsBootSummary(
        nboot=boot.boots,
        bootstrapped_paths=parse_boot_array(path_coef, boot.boot_paths, alpha),
        bootstrapped_weights=parse_boot_array(boot.model.outer_weights, boot.boot_weights, alpha),
        bootstrapped_loadings=parse_boot_array(
            boot.model.outer_loadings, boot.boot_loadings, alpha
        ),
        bootstrapped_htmt=parse_boot_array_htmt(htmt(boot.model), boot.boot_htmt, alpha),
        bootstrapped_total_paths=parse_boot_array(
            total_effects(path_coef), boot.boot_total_paths, alpha
        ),
        # deliberate deviation (mirrors seminr-ts): seminr's total-indirect parser
        # hardcodes alpha = 0.05; we honor the caller's alpha here too.
        bootstrapped_total_indirect_paths=(
            parse_boot_array(total_indirect, indirect_replications, alpha) if has_indirect else None
        ),
    )
