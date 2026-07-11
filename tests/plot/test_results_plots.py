"""Tests for the matplotlib statistical plots (plot plan 6.1a).

Ports of seminr's base-R-graphics plots (plot_results.R + the PLSpredict error
density of report_summary.R). Assertions are figure-structure level (axes,
series data), not pixel parity.
"""

import numpy as np
import pytest

from helpers.fixtures import load_mobi
from seminr import (
    composite,
    constructs,
    estimate_pls,
    interaction_term,
    multi_items,
    orthogonal,
    paths,
    predict_pls,
    relationships,
    reliability_table,
    summarize,
)
from seminr.plotting import (
    plot_interaction,
    plot_predict_error,
    plot_reliability_table,
    plot_scores,
    slope_analysis,
)

matplotlib = pytest.importorskip("matplotlib")

mobi = load_mobi()


@pytest.fixture(scope="module")
def m1_model():
    mm = constructs(
        composite("Image", multi_items("IMAG", range(1, 6))),
        composite("Expectation", multi_items("CUEX", range(1, 4))),
        composite("Value", multi_items("PERV", range(1, 3))),
        composite("Satisfaction", multi_items("CUSA", range(1, 4))),
    )
    sm = relationships(paths(from_=["Image", "Expectation", "Value"], to="Satisfaction"))
    return estimate_pls(data=mobi, measurement_model=mm, structural_model=sm)


@pytest.fixture(scope="module")
def moderated_model():
    mm = constructs(
        composite("Image", multi_items("IMAG", range(1, 6))),
        composite("Expectation", multi_items("CUEX", range(1, 4))),
        composite("Value", multi_items("PERV", range(1, 3))),
        composite("Satisfaction", multi_items("CUSA", range(1, 4))),
        interaction_term(iv="Image", moderator="Expectation", method=orthogonal),
    )
    sm = relationships(
        paths(
            from_=["Image", "Expectation", "Value", "Image*Expectation"],
            to="Satisfaction",
        )
    )
    return estimate_pls(data=mobi, measurement_model=mm, structural_model=sm)


class TestPlotScores:
    def test_pairs_grid_over_all_constructs(self, m1_model) -> None:
        fig = plot_scores(m1_model)
        k = len(m1_model.constructs)
        assert len(fig.axes) == k * k

    def test_construct_subset(self, m1_model) -> None:
        fig = plot_scores(m1_model, constructs=["Image", "Satisfaction"])
        assert len(fig.axes) == 4

    def test_offdiagonal_scatter_has_n_points(self, m1_model) -> None:
        fig = plot_scores(m1_model, constructs=["Image", "Satisfaction"])
        off_diag = fig.axes[1]  # row 0, col 1
        (collection,) = off_diag.collections
        assert collection.get_offsets().shape[0] == m1_model.construct_scores.shape[0]


class TestPlotReliability:
    def test_figure_structure(self, m1_model) -> None:
        table = reliability_table(m1_model)
        fig = plot_reliability_table(table)
        (ax,) = fig.axes
        # threshold line at 0.708
        assert any(
            np.allclose(line.get_ydata(), 0.708)
            for line in ax.get_lines()
            if len(set(line.get_ydata())) == 1
        )
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        assert labels == list(table.rows)

    def test_marker_series_match_table(self, m1_model) -> None:
        table = reliability_table(m1_model)
        fig = plot_reliability_table(table)
        (ax,) = fig.axes
        scatter_y = [c.get_offsets()[:, 1] for c in ax.collections]
        alpha = table.values[:, list(table.cols).index("alpha")]
        rho_a = table.values[:, list(table.cols).index("rhoA")]
        rho_c = table.values[:, list(table.cols).index("rhoC")]
        assert any(np.allclose(y, alpha) for y in scatter_y)
        assert any(np.allclose(y, rho_a) for y in scatter_y)
        assert any(np.allclose(y, rho_c) for y in scatter_y)


class TestSlopeAnalysis:
    def test_three_lines_match_r_computation(self, moderated_model) -> None:
        fig = slope_analysis(moderated_model, "Satisfaction", "Expectation", "Image", "bottomright")
        (ax,) = fig.axes
        coefs = np.array(
            [
                moderated_model.path_coef.get("Image", "Satisfaction"),
                moderated_model.path_coef.get("Image*Expectation", "Satisfaction"),
                moderated_model.path_coef.get("Expectation", "Satisfaction"),
            ]
        )
        mat = np.array(
            [
                [-1, 1, -1],
                [-1, 0, 0],
                [-1, -1, 1],
                [0, 0, -1],
                [0, 0, 0],
                [0, 0, 1],
                [1, -1, -1],
                [1, 0, 0],
                [1, 1, 1],
            ]
        )
        res = mat @ coefs
        lines = [line.get_ydata() for line in ax.get_lines()[:3]]
        assert np.allclose(lines[0], res[[0, 3, 6]])
        assert np.allclose(lines[1], res[[1, 4, 7]])
        assert np.allclose(lines[2], res[[2, 5, 8]])
        assert ax.get_xlabel() == "Image"
        assert ax.get_ylabel() == "Satisfaction"

    def test_plot_interaction_delegates(self, moderated_model) -> None:
        fig = plot_interaction(moderated_model, "Image*Expectation", "Satisfaction", "bottomright")
        (ax,) = fig.axes
        assert ax.get_xlabel() == "Image"
        assert len(ax.get_lines()) >= 3


class TestPredictErrorDensity:
    def test_density_figure(self, m1_model) -> None:
        prediction = predict_pls(m1_model, no_folds=5, seed=42)
        smry = summarize(prediction)
        fig = plot_predict_error(smry, "CUSA1")
        (ax,) = fig.axes
        assert "CUSA1" in ax.get_title()
        line = ax.get_lines()[0]
        assert len(line.get_xdata()) > 10  # a density curve, not a point
