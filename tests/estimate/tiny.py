"""Tiny synthetic 3-construct model shared by the Slice 4 unit tests.

All expected values were computed with seminr internals in R (digits = 16) and
are carried verbatim from ``../seminr-ts/tests/estimate/tiny.ts``.
"""

from __future__ import annotations

import numpy as np

from seminr.estimate.data import Dataset
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import composite, constructs, regression_weights
from seminr.specify.relationships import paths, relationships

TINY_COLUMNS = ("x1", "x2", "m1", "m2", "y1", "y2")

tiny_data = Dataset(
    columns=TINY_COLUMNS,
    values=np.array(
        [
            [1, 2, 1, 2, 1, 3],
            [2, 1, 3, 2, 2, 1],
            [3, 4, 2, 4, 2, 3],
            [4, 3, 5, 4, 4, 5],
            [5, 6, 4, 5, 5, 4],
            [6, 5, 6, 7, 5, 6],
        ],
        dtype=np.float64,
    ),
)

tiny_mm = constructs(
    composite("X", ["x1", "x2"]),
    composite("M", ["m1", "m2"], regression_weights),
    composite("Y", ["y1", "y2"]),
)

tiny_mm_matrix = MmMatrix.from_measurement_model(tiny_mm)

tiny_sm = SmMatrix.from_rows(relationships(paths(["X", "M"], "Y")))
