"""Item and construct descriptive statistics (report_descriptives.R:2-14).

seminr's ``desc()`` stat set (library.R:247-282): raw-data item statistics,
construct-score statistics, and both correlation matrices. Kurtosis is
moment-based (non-excess) and skewness uses population moments -- neither is a
library default (see the plan's pitfalls 2/18).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from seminr.estimate.data import Dataset, select_columns
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.model.mm_matrix import measurement_model_items

if TYPE_CHECKING:
    from seminr.estimate.estimate_pls import PlsModel

_DESC_STATS: tuple[str, ...] = (
    "No.",
    "Missing",
    "Mean",
    "Median",
    "Min",
    "Max",
    "Std.Dev.",
    "Kurtosis",
    "Skewness",
)


def _moments(x: npt.NDArray[np.float64], m: float) -> tuple[float, float]:
    """Moment-based (non-excess) kurtosis and population skewness, as seminr's kurt/skew."""
    n = x.shape[0]
    d = x - m
    s2 = float(np.sum(d * d))
    s3 = float(np.sum(d * d * d))
    s4 = float(np.sum(d * d * d * d))
    kurtosis = (n * s4) / (s2 * s2)
    skewness = (s3 / n) / ((s2 / n) ** 1.5)
    return kurtosis, skewness


def desc(data: Dataset) -> NamedMatrix:
    """Per-column descriptive statistics table (rows = variables), NaN-tolerant."""
    rows = data.columns
    values = np.zeros((len(rows), len(_DESC_STATS)), dtype=np.float64)
    for j in range(len(rows)):
        raw = data.values[:, j]
        present = raw[~np.isnan(raw)]
        m = float(np.mean(present))
        kurtosis, skewness = _moments(present, m)
        values[j] = [
            j + 1,
            raw.shape[0] - present.shape[0],
            m,
            float(np.median(present)),
            float(np.min(present)),
            float(np.max(present)),
            stats.sd(present),
            kurtosis,
            skewness,
        ]
    return NamedMatrix(rows, _DESC_STATS, values)


@dataclass(frozen=True)
class DescriptiveStatistics:
    """Item and construct descriptive-statistics tables."""

    items: NamedMatrix
    constructs: NamedMatrix


@dataclass(frozen=True)
class DescriptiveCorrelations:
    """Item and construct correlation matrices."""

    items: NamedMatrix
    constructs: NamedMatrix


@dataclass(frozen=True)
class PlsDescriptives:
    """Descriptive statistics and correlations, as seminr's ``descriptives()``."""

    statistics: DescriptiveStatistics
    correlations: DescriptiveCorrelations


def descriptives(model: PlsModel) -> PlsDescriptives:
    """Item and construct statistics and correlations."""
    loc_items = measurement_model_items(model.measurement_model)
    item_data = select_columns(model.rawdata, loc_items)
    scores = model.construct_scores
    return PlsDescriptives(
        statistics=DescriptiveStatistics(
            items=desc(item_data),
            constructs=desc(Dataset(columns=scores.cols, values=scores.values)),
        ),
        correlations=DescriptiveCorrelations(
            items=NamedMatrix(
                model.data.columns,
                model.data.columns,
                stats.col_cor(model.data.values, model.data.values),
            ),
            constructs=NamedMatrix(
                scores.cols, scores.cols, stats.col_cor(scores.values, scores.values)
            ),
        ),
    )
