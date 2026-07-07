"""PLS validity metrics (evaluate_validity.R, evaluate_measurement_model.R).

HTMT (data-level, upper triangle only), Fornell-Larcker criteria, cross-loadings,
item VIFs, and antecedent VIFs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from seminr._util import unique
from seminr.estimate.data import select_columns
from seminr.evaluate._shared import antecedent_vifs, rho_c_ave
from seminr.evaluate.constructs_in_model import ConstructsInModel, constructs_in_model
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import inverse
from seminr.specify.constructs import construct_specs

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel


def _nan_matrix(rows: tuple[str, ...], cols: tuple[str, ...]) -> NamedMatrix:
    return NamedMatrix(rows, cols, np.full((len(rows), len(cols)), np.nan, dtype=np.float64))


def htmt(model: PlsModel) -> NamedMatrix:
    """Heterotrait-monotrait ratio over construct pairs; upper triangle only.

    Single-item monotrait blocks count as 1; other cells are NaN.
    """
    names = constructs_in_model(model).names
    out = _nan_matrix(tuple(names), tuple(names))
    values = out.values

    blocks = [
        (items, select_columns(model.data, items).values)
        for items in (model.mm_matrix.construct_items(c) for c in names)
    ]

    monotrait: list[float] = []
    for items, block in blocks:
        if len(items) <= 1:
            monotrait.append(1.0)
            continue
        r = stats.col_cor(block, block)
        k = len(items)
        total = 0.0
        for a in range(k):
            for b in range(a + 1, k):
                total += abs(r[a, b])
        monotrait.append((2 / (k * (k - 1))) * total)

    for i in range(len(names) - 1):
        for j in range(i + 1, len(names)):
            r = stats.col_cor(blocks[i][1], blocks[j][1])
            heterotrait = float(np.abs(r).sum()) / (r.shape[0] * r.shape[1])
            # IEEE semantics for a degenerate monotrait denominator (x/0 -> inf,
            # 0/0 -> nan), matching R; real data never hits this, but a bootstrap
            # resample of a synthetic model can.
            denom = math.sqrt(monotrait[i] * monotrait[j])
            with np.errstate(divide="ignore", invalid="ignore"):
                values[i, j] = np.float64(heterotrait) / np.float64(denom)
    return NamedMatrix(out.rows, out.cols, values)


def fl_criteria_table(model: PlsModel, mc: ConstructsInModel) -> NamedMatrix:
    """Fornell-Larcker: score correlations (lower triangle), sqrt(AVE) diagonal, NaN above."""
    cols = mc.scores.cols
    r = stats.col_cor(mc.scores.values, mc.scores.values)
    ave = rho_c_ave(model.outer_loadings, list(cols))
    values = np.full((len(cols), len(cols)), np.nan, dtype=np.float64)
    for i, row_name in enumerate(cols):
        for j in range(len(cols)):
            if i == j:
                values[i, j] = math.sqrt(ave.get(row_name, "AVE"))
            elif i > j:
                values[i, j] = r[i, j]
    return NamedMatrix(cols, cols, values)


def cross_loadings(model: PlsModel, mc: ConstructsInModel) -> NamedMatrix:
    """Correlations of every measured item with every construct score."""
    if model.hoc:
        items = unique([item for s in construct_specs(model.measurement_model) for item in s.items])
    else:
        items = list(model.mm_variables)
    item_values = select_columns(model.data, items).values
    return NamedMatrix(tuple(items), mc.scores.cols, stats.col_cor(item_values, mc.scores.values))


def item_vifs(model: PlsModel, mc: ConstructsInModel) -> dict[str, dict[str, float]]:
    """VIF of each item on its construct's other items; single-item -> 1."""
    out: dict[str, dict[str, float]] = {}
    for construct in mc.names:
        items = model.mm_matrix.construct_items(construct)
        by_item: dict[str, float] = {}
        if len(items) == 1:
            by_item[items[0]] = 1.0
        else:
            values = select_columns(model.data, items).values
            inv = inverse(stats.col_cor(values, values))
            for i, item in enumerate(items):
                by_item[item] = float(inv[i, i])
        out[construct] = by_item
    return out


def pls_antecedent_vifs(model: PlsModel, mc: ConstructsInModel) -> dict[str, dict[str, float]]:
    """VIF of each antecedent per endogenous construct from score correlations."""
    cor = NamedMatrix(
        mc.scores.cols, mc.scores.cols, stats.col_cor(mc.scores.values, mc.scores.values)
    )
    return antecedent_vifs(model.sm_matrix, cor)
