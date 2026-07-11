"""Bundled datasets shipped with seminr.

``mobi`` (the 250x24 ECSI mobile-phone customer-satisfaction dataset that seminr
uses throughout its documentation and demos) and ``corp_rep_data`` (the 344x41
corporate-reputation dataset used by the seminrExtras evaluation tools) are
bundled. seminr's remaining dataset (``influencer_data``) is intentionally not
bundled; see ``.claude/FUTURE.md`` (Q14). Each CSV is loaded through
``importlib.resources`` so it resolves inside a wheel/zip install, not just an
editable checkout.
"""

from __future__ import annotations

import csv
import io
from importlib.resources import files
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from seminr.estimate.data import Dataset

__all__ = ["load_corp_rep", "load_mobi"]


def load_mobi() -> Dataset:
    """Load the bundled ``mobi`` dataset (250 rows x 24 indicators) as a ``Dataset``.

    The ECSI mobile-phone dataset from seminr, ready to pass straight to
    ``estimate_pls`` / ``estimate_cbsem``::

        from seminr import estimate_pls
        from seminr.datasets import load_mobi

        mobi = load_mobi()
    """
    from seminr.estimate.data import Dataset

    text = files("seminr.datasets").joinpath("mobi.csv").read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    values = np.array([[float(v) for v in row] for row in reader], dtype=np.float64)
    return Dataset(columns=tuple(header), values=values)


def load_corp_rep() -> Dataset:
    """Load the bundled ``corp_rep_data`` dataset (344 rows x 41 columns) as a ``Dataset``.

    The corporate-reputation dataset from seminr, used by the seminrExtras
    evaluation tools::

        from seminr import estimate_pls
        from seminr.datasets import load_corp_rep

        corp_rep = load_corp_rep()

    Missing values are shipped verbatim as R seminr's ``-99`` sentinel code (not
    converted to NaN); pass ``missing_value="-99"`` downstream to handle them.
    """
    from seminr.estimate.data import Dataset

    text = files("seminr.datasets").joinpath("corp_rep_data.csv").read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    values = np.array([[float(v) for v in row] for row in reader], dtype=np.float64)
    return Dataset(columns=tuple(header), values=values)
