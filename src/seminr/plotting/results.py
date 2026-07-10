"""Statistical (non-DOT) plots, ported from seminr's base-R graphics to matplotlib.

Ports ``plot_results.R`` (``plot_scores``, ``plot.reliability_table``,
``plot_interaction``/``slope_analysis``) and the PLSpredict error-density plot
of ``report_summary.R``. matplotlib is imported lazily inside each function
(it ships with the ``seminr[plot]`` extra); every function returns the
``matplotlib.figure.Figure``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from seminr.math import NamedMatrix

#: R legend keywords -> matplotlib legend locations.
_LEGEND_LOCATIONS = {
    "bottomright": "lower right",
    "bottomleft": "lower left",
    "topright": "upper right",
    "topleft": "upper left",
    "bottom": "lower center",
    "top": "upper center",
    "left": "center left",
    "right": "center right",
    "center": "center",
}

_POINT_GREY = (0.5, 0.5, 0.5, 0.6)  # R rgb(0.5, 0.5, 0.5, alpha = 0.6)


def _new_figure(**kwargs: Any) -> Figure:
    from matplotlib.figure import Figure

    return Figure(**kwargs)


def _r_grid(ax: Any) -> None:
    """R ``grid(col = "lightgray", lty = "dotted")`` analogue."""
    ax.grid(True, color="lightgray", linestyle=":")


def plot_scores(seminr_model: Any, constructs: list[str] | None = None) -> Figure:
    """Scatterplot matrix of construct scores, as ``plot_scores`` (plot_results.R:2)."""
    if constructs is None:
        constructs = list(seminr_model.constructs)

    scores = seminr_model.construct_scores
    columns = {c: scores.column(c) for c in constructs}
    k = len(constructs)

    fig = _new_figure(figsize=(2.0 * k, 2.0 * k))
    axes = fig.subplots(k, k, squeeze=False)
    for i, row_construct in enumerate(constructs):
        for j, col_construct in enumerate(constructs):
            ax = axes[i][j]
            if i == j:
                ax.text(0.5, 0.5, row_construct, ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.scatter(columns[col_construct], columns[row_construct],
                           color=_POINT_GREY, s=12)
                if i < k - 1:
                    ax.set_xticklabels([])
                if j > 0:
                    ax.set_yticklabels([])
    return fig


def plot_reliability_table(table: NamedMatrix) -> Figure:
    """Reliability chart (alpha/rhoA/rhoC per construct), as ``plot.reliability_table``.

    Mirrors plot_results.R:44 — rhoA as the anchor bar with alpha and rhoC
    hanging off it, plus the 0.708 threshold line.
    """
    n = len(table.rows)
    x = np.arange(1, n + 1, dtype=float)
    cols = list(table.cols)
    alpha = table.values[:, cols.index("alpha")]
    rho_a = table.values[:, cols.index("rhoA")]
    rho_c = table.values[:, cols.index("rhoC")]

    all_values = table.values[np.isfinite(table.values)]
    lower_lim = 0.6 if float(all_values.min()) - 0.2 >= 0.6 else float(all_values.min()) - 0.2
    upper_lim = float(all_values.max())

    fig = _new_figure()
    ax = fig.subplots()
    ax.set_xlim(0.7, n + 0.2)
    ax.set_ylim(lower_lim, upper_lim)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _r_grid(ax)

    # rhoA anchor bar and square
    ax.hlines(rho_a, x - 0.2, x + 0.2, color="black")
    ax.scatter(x, rho_a, marker="s", color="black", label="rhoA")
    # alpha stem and circle
    ax.vlines(x - 0.1, rho_a, alpha, color="black")
    ax.scatter(x - 0.1, alpha, marker="o", color="black", label="alpha")
    # rhoC stem and triangle
    ax.vlines(x + 0.1, rho_a, rho_c, color="black")
    ax.scatter(x + 0.1, rho_c, marker="^", color="black", label="rhoC")

    # threshold
    ax.axhline(0.708, linestyle="--", color="blue")

    ax.set_xticks(x)
    ax.set_xticklabels(table.rows, rotation=35, ha="right")

    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("alpha"), labels.index("rhoA"), labels.index("rhoC")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower center", ncols=3, frameon=False)
    return fig


def slope_analysis(
    moderated_model: Any,
    dv: str,
    moderator: str,
    iv: str,
    leg_place: str = "bottomright",
) -> Figure:
    """Simple-slopes interaction plot, as ``slope_analysis`` (plot_results.R:185)."""
    mat = np.array(
        [
            [-1, 1, -1], [-1, 0, 0], [-1, -1, 1],
            [0, 0, -1], [0, 0, 0], [0, 0, 1],
            [1, -1, -1], [1, 0, 0], [1, 1, 1],
        ],
        dtype=float,
    )
    coefs = np.array(
        [
            moderated_model.path_coef.get(iv, dv),
            moderated_model.path_coef.get(f"{iv}*{moderator}", dv),
            moderated_model.path_coef.get(moderator, dv),
        ]
    )
    res = mat @ coefs

    xs = [-1, 0, 1]
    fig = _new_figure()
    ax = fig.subplots()
    ax.plot(xs, res[[0, 3, 6]], linestyle="--", color="black",
            label=f"{moderator} at -1SD")
    ax.plot(xs, res[[1, 4, 7]], linestyle="-", color="black",
            label=f"{moderator} at Mean")
    ax.plot(xs, res[[2, 5, 8]], linestyle=":", color="black",
            label=f"{moderator} at +1SD")
    ax.set_xlabel(iv)
    ax.set_ylabel(dv)
    ax.set_xlim(-1, 1)
    ax.set_ylim(float(res.min()), float(res.max()))
    ax.grid(True)
    ax.legend(  # type: ignore[call-overload]
        loc=_LEGEND_LOCATIONS.get(leg_place, "lower right"), frameon=False, fontsize="small"
    )
    return fig


def plot_interaction(
    moderated_model: Any, intxn: str, dv: str, legend: str = "bottomright"
) -> Figure:
    """Interaction plot for a moderated model, as ``plot_interaction`` (plot_results.R:132)."""
    iv, moderator = intxn.split("*", 1)
    return slope_analysis(moderated_model, dv=dv, moderator=moderator, iv=iv,
                          leg_place=legend)


def _nrd0_bandwidth(values: np.ndarray) -> float:
    """R's ``bw.nrd0`` default density bandwidth."""
    n = len(values)
    sd = float(np.std(values, ddof=1))
    q75, q25 = np.percentile(values, [75, 25])
    iqr = float(q75 - q25)
    spread = min(sd, iqr / 1.34)
    if spread == 0:
        spread = sd or abs(float(values[0])) or 1.0
    return float(0.9 * spread * n ** (-1 / 5))


def plot_predict_error(prediction_summary: Any, indicator: str) -> Figure:
    """Density of an indicator's out-of-sample predictive error.

    Port of ``plot.summary.predict_pls_model`` (report_summary.R:208); accepts
    the PLSpredict summary (or anything exposing ``prediction_error``).
    """
    from scipy.stats import gaussian_kde

    errors = np.asarray(prediction_summary.prediction_error.column(indicator), dtype=float)
    bw = _nrd0_bandwidth(errors)
    kde = gaussian_kde(errors, bw_method=bw / float(np.std(errors, ddof=1)))

    # R plots density over the data range extended by cut=3 bandwidths, n=512
    grid = np.linspace(errors.min() - 3 * bw, errors.max() + 3 * bw, 512)
    density = kde(grid)

    fig = _new_figure()
    ax = fig.subplots()
    ax.plot(grid, density, color="black")
    ax.set_title(f"Distribution of predictive error of {indicator}")
    ax.set_xlabel(f"N = {len(errors)}   Bandwidth = {bw:.4g}")
    ax.set_ylabel("Density")
    _r_grid(ax)
    return fig
