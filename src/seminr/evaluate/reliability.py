"""PLS reliability metrics (evaluate_reliability.R).

Cronbach's alpha over the cleaned estimation data and the
``alpha | rhoA | rhoC | AVE`` table (evaluate_measurement_model.R:12-23). rhoC/AVE
reuse the shared loading-based formula; rhoA comes from the PLSc machinery.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from seminr.estimate.consistent import rho_a
from seminr.estimate.data import select_columns
from seminr.evaluate._shared import rho_c_ave
from seminr.evaluate.constructs_in_model import constructs_in_model
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def cronbachs_alpha(model: PlsModel, constructs: Sequence[str] | None = None) -> NamedMatrix:
    """Cronbach's alpha per construct over the estimation data; single-item -> 1.

    ``alpha = (k/(k-1)) (1 - k/sum(R))`` on the item correlation matrix (the
    diagonal of a correlation matrix sums to ``k``). ``constructs`` defaults to
    the model's constructs-in-model (seminr's ``cronbachs_alpha(model)``).
    """
    if constructs is None:
        constructs = constructs_in_model(model).names
    out = NamedMatrix.zeros(tuple(constructs), ("alpha",))
    values = out.values.copy()
    for i, construct in enumerate(constructs):
        items = model.mm_matrix.construct_items(construct)
        if len(items) <= 1:
            values[i, 0] = 1.0
            continue
        item_values = select_columns(model.data, items).values
        r = stats.col_cor(item_values, item_values)
        k = len(items)
        total = float(r.sum())
        diag = float(r.trace())
        values[i, 0] = (k / (k - 1)) * (1 - diag / total)
    return NamedMatrix(out.rows, out.cols, values)


def rho_A(model: PlsModel, constructs: Sequence[str] | None = None) -> NamedMatrix:  # noqa: N802
    """Dijkstra-Henseler rho_A per construct, as seminr's exported ``rho_A()``.

    ``constructs`` defaults to the model's constructs-in-model. This exposes the
    estimation-internal :func:`seminr.estimate.consistent.rho_a` publicly, the
    same statistic the reliability table's ``rhoA`` column carries.
    """
    names = constructs_in_model(model).names if constructs is None else list(constructs)
    return rho_a(model, names)


def rhoC_AVE(model: PlsModel, constructs: Sequence[str] | None = None) -> NamedMatrix:  # noqa: N802
    """Composite reliability (rhoC) and AVE per construct, as seminr's ``rhoC_AVE()``.

    Computed from the model's outer loadings; ``constructs`` defaults to the
    model's constructs-in-model.
    """
    names = constructs_in_model(model).names if constructs is None else list(constructs)
    return rho_c_ave(model.outer_loadings, names)


def reliability_table(model: PlsModel) -> NamedMatrix:
    """Reliability table: constructs x (alpha | rhoA | rhoC | AVE)."""
    names = constructs_in_model(model).names
    alpha = cronbachs_alpha(model, names)
    rho = rho_a(model, names)
    rca = rho_c_ave(model.outer_loadings, names)
    out = NamedMatrix.zeros(tuple(names), ("alpha", "rhoA", "rhoC", "AVE"))
    values = out.values.copy()
    for i, c in enumerate(names):
        values[i, 0] = alpha.get(c, "alpha")
        values[i, 1] = rho.get(c, "rhoA")
        values[i, 2] = rca.get(c, "rhoC")
        values[i, 3] = rca.get(c, "AVE")
    return NamedMatrix(out.rows, out.cols, values)
