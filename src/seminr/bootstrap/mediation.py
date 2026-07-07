"""Bootstrap mediation helpers (report_paths_and_intervals.R:165-215,263-270).

Per-replication products of path draws along a mediation chain, with percentile
CIs and bootstrap p-values (``specific_effect_significance``), and the percentile
CI of a total indirect effect (``total_indirect_ci``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from seminr.bootstrap.bootstrap import BootModel
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix


@dataclass(frozen=True)
class SpecificEffect:
    """Significance of a specific (direct or serial-mediated) effect."""

    path: str
    original_est: float
    bootstrap_mean: float
    bootstrap_sd: float
    t_stat: float
    ci_lower: float
    ci_upper: float
    bootstrap_p: float


def specific_effect_significance(
    boot: BootModel,
    *,
    from_: str,
    to: str,
    through: Sequence[str] = (),
    alpha: float = 0.05,
) -> SpecificEffect:
    """Significance of the effect ``from_ -> through... -> to`` (max 4 mediators)."""
    if len(through) > 4:
        raise ValueError("Currently only serial mediation with 4 mediating variables is allowed")
    chain = [from_, *through, to]

    def product(matrix: NamedMatrix) -> float:
        value = 1.0
        for s in range(len(chain) - 1):
            value *= matrix.get(chain[s], chain[s + 1])
        return value

    original_est = product(boot.model.path_coef)
    coefficients = [product(rep) for rep in boot.boot_paths]

    boot_sd = stats.sd(coefficients)
    below = sum(1 for v in coefficients if v <= 0)
    p_low = below / len(coefficients)
    return SpecificEffect(
        path=" -> ".join(chain),
        original_est=original_est,
        bootstrap_mean=stats.mean(coefficients),
        bootstrap_sd=boot_sd,
        t_stat=original_est / boot_sd,
        ci_lower=stats.quantile(coefficients, alpha / 2),
        ci_upper=stats.quantile(coefficients, 1 - alpha / 2),
        bootstrap_p=2 * min(p_low, 1 - p_low),
    )


@dataclass(frozen=True)
class TotalIndirectCi:
    """Percentile confidence-interval bounds of a total indirect effect."""

    lower: float
    upper: float


def total_indirect_ci(
    boot: BootModel, *, from_: str, to: str, alpha: float = 0.05
) -> TotalIndirectCi:
    """Percentile CI of the total indirect effect: ``(total - direct)`` per replication."""
    coefficients = [
        total.get(from_, to) - boot.boot_paths[k].get(from_, to)
        for k, total in enumerate(boot.boot_total_paths)
    ]
    return TotalIndirectCi(
        lower=stats.quantile(coefficients, alpha / 2),
        upper=stats.quantile(coefficients, 1 - alpha / 2),
    )
