"""Reliability/VIF formulas shared between PLS evaluation and CBSEM summaries.

In seminr-ts these live in ``src/cbsem/summary.ts`` and the PLS evaluation suite
reuses them. The CBSEM module lands in Phase 3 of this port, so the formulas are
hosted here for now; ``cbsem/summary.py`` will import them (or they move) when
that slice arrives. Both mirror seminr: rhoC/AVE from nonzero loadings
(``compute_metrics.R``) and antecedent VIFs from a construct correlation matrix
(``evaluate_validity.R:24-36``).
"""

from __future__ import annotations

import math

from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import inverse
from seminr.model.sm_matrix import SmMatrix


def rho_c_ave(factor_loadings: NamedMatrix, constructs: list[str] | tuple[str, ...]) -> NamedMatrix:
    """rhoC and AVE per construct from its nonzero loadings; single-indicator -> 1/1.

    rhoC = ``(sum L)^2 / ((sum L)^2 + sum(1 - L^2))``, AVE = ``sum(L^2)/n``.
    """
    out = NamedMatrix.zeros(tuple(constructs), ("rhoC", "AVE"))
    values = out.values.copy()
    for i, construct in enumerate(constructs):
        col = factor_loadings.column(construct)
        lambdas = [float(v) for v in col if v != 0]
        if len(lambdas) <= 1:
            values[i, 0] = 1.0
            values[i, 1] = 1.0
            continue
        total = sum(lambdas)
        sum_sq = sum(v * v for v in lambdas)
        denom = total * total + sum(1 - v * v for v in lambdas)
        values[i, 0] = (total * total) / denom
        values[i, 1] = sum_sq / len(lambdas)
    return NamedMatrix(out.rows, out.cols, values)


def antecedent_vifs(sm: SmMatrix, cor_lv: NamedMatrix) -> dict[str, dict[str, float]]:
    """VIF of each antecedent per endogenous construct; single-antecedent -> NaN.

    Diagonal of the inverse of the antecedents' sub-correlation matrix.
    """
    out: dict[str, dict[str, float]] = {}
    for outcome in sm.all_endogenous():
        antecedents = sm.construct_antecedents(outcome)
        by_antecedent: dict[str, float] = {}
        if len(antecedents) == 1:
            by_antecedent[antecedents[0]] = math.nan
        else:
            sub = [[cor_lv.get(a, b) for b in antecedents] for a in antecedents]
            inv = inverse(sub)
            for i, a in enumerate(antecedents):
                by_antecedent[a] = float(inv[i, i])
        out[outcome] = by_antecedent
    return out
