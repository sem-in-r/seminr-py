"""Plain-text result rendering for the demos.

A pure aligned-table renderer plus the ``format_pls_*`` helpers that lay
PLSpredict / PLS-MGA results out like seminr's ``print.summary.*`` methods
(report_summary.R), with NaN cells printed as ``"."`` (R's ``na.print``
default). Ported from ``../seminr-ts/demos/lib/print.ts``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from seminr import PlsMgaPath
from seminr.math.named_matrix import NamedMatrix
from seminr.predict.metrics import PlsPredictSummary


def heading(title: str) -> str:
    """A blank-line-prefixed ``== title ==`` section header."""
    return f"\n== {title} =="


def format_matrix(m: NamedMatrix, digits: int = 3, na_print: str = ".") -> str:
    """Render a :class:`NamedMatrix` as an aligned text table; NaN cells as ``na_print``."""
    header = ["", *m.cols]
    body = [
        [
            row,
            *(na_print if math.isnan(float(v)) else f"{float(v):.{digits}f}" for v in m.values[i]),
        ]
        for i, row in enumerate(m.rows)
    ]
    table = [header, *body]
    widths = [max(len(line[j]) for line in table) for j in range(len(header))]
    return "\n".join(
        "  ".join(cell.rjust(widths[j]) for j, cell in enumerate(line)) for line in table
    )


def format_pls_predict_summary(summary: PlsPredictSummary, digits: int = 3) -> str:
    """seminr's ``print.summary.predict_pls_model`` layout (items + construct metrics)."""
    return "\n".join(
        [
            "PLS in-sample metrics:",
            format_matrix(summary.pls_in_sample, digits),
            "",
            "PLS out-of-sample metrics:",
            format_matrix(summary.pls_out_of_sample, digits),
            "",
            "LM in-sample metrics:",
            format_matrix(summary.lm_in_sample, digits),
            "",
            "LM out-of-sample metrics:",
            format_matrix(summary.lm_out_of_sample, digits),
            "",
            "Construct-level metrics:",
            format_matrix(summary.construct_error, digits),
        ]
    )


def format_pls_mga(rows: Sequence[PlsMgaPath], digits: int = 3) -> str:
    """seminr's ``print.seminr_pls_mga`` layout: from | -> | to | group1 | group2 | p."""
    table = [
        ["from", "", "to", "group1", "group2", "p"],
        *[
            [
                r.source,
                "->",
                r.target,
                f"{r.group1_beta:.{digits}f}",
                f"{r.group2_beta:.{digits}f}",
                f"{r.pls_mga_p:.{digits}f}",
            ]
            for r in rows
        ],
    ]
    widths = [max(len(line[j]) for line in table) for j in range(len(table[0]))]
    body = "\n".join(
        "  ".join(cell.rjust(widths[j]) for j, cell in enumerate(line)) for line in table
    )
    return f"PLS-MGA results:\n{body}"
