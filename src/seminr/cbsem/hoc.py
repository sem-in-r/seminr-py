"""Higher-order (second-order factor) loading merge.

Mirrors seminr's ``combine_first_order_second_order_loadings_cbsem``: item
loadings come from ``lambda``; each first-order construct that measures a HOC
gets a row carrying its loading on that HOC from ``beta``. Ports
``../seminr-ts/src/cbsem/hoc.ts``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.standardize import StandardizedSolution
from seminr.math.named_matrix import NamedMatrix


def hoc_measure_constructs(pt: CbsemParTable, hocs: Sequence[str]) -> list[str]:
    """First-order constructs measuring the given HOCs, in free-parameter order."""
    out: list[str] = []
    for fp in pt.free_params:
        if fp.matrix == "beta" and fp.op == "=~" and fp.lhs in hocs and fp.rhs not in out:
            out.append(fp.rhs)
    return out


def combine_hoc_loadings(
    pt: CbsemParTable, std: StandardizedSolution, hocs: Sequence[str]
) -> NamedMatrix:
    """Merge item loadings (lambda) with first-order-on-HOC loadings (beta)."""
    measures = hoc_measure_constructs(pt, hocs)
    rows = [*pt.observed, *measures]
    values = np.vstack([std.lambda_, np.zeros((len(measures), len(pt.latents)), dtype=np.float64)])
    assert std.beta is not None
    for fp in pt.free_params:
        if fp.matrix == "beta" and fp.op == "=~" and fp.lhs in hocs:
            row_idx = len(pt.observed) + measures.index(fp.rhs)
            values[row_idx, fp.col] = std.beta[fp.row, fp.col]
    return NamedMatrix(tuple(rows), tuple(pt.latents), np.ascontiguousarray(values))
