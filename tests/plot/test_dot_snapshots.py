"""DOT snapshot parity tests for estimated PLS models (plot plan 1.3a/1.4a).

Each test compares ``dot_graph()`` output byte-for-byte against the R-generated
fixture in ``tests/fixtures/plots/`` (which the generator script asserted equal
to seminr's committed testthat snapshots).
"""

from plot.conftest import assert_dot_equal
from seminr.plotting import (
    dot_graph,
    seminr_theme_academic,
    seminr_theme_create,
    seminr_theme_dark,
    seminr_theme_smart,
)


class TestEstimatedPlsSnapshots:
    def test_basic_reflective(self, basic_reflective_model) -> None:
        assert_dot_equal(dot_graph(basic_reflective_model), "estimated_basic_reflective")

    def test_mixed_composite(self, mixed_composite_model) -> None:
        assert_dot_equal(dot_graph(mixed_composite_model), "estimated_mixed_composite")

    def test_interaction(self, interaction_model) -> None:
        assert_dot_equal(dot_graph(interaction_model), "estimated_interaction")

    def test_hoc(self, hoc_model) -> None:
        assert_dot_equal(dot_graph(hoc_model), "estimated_hoc")

    def test_title(self, basic_reflective_model) -> None:
        assert_dot_equal(
            dot_graph(basic_reflective_model, title="PLS-Model plot"),
            "estimated_basic_title",
        )


class TestThemeVariantSnapshots:
    def test_academic(self, basic_reflective_model) -> None:
        assert_dot_equal(
            dot_graph(basic_reflective_model, theme=seminr_theme_academic()),
            "theme_academic",
        )

    def test_smart(self, basic_reflective_model) -> None:
        assert_dot_equal(
            dot_graph(basic_reflective_model, theme=seminr_theme_smart()),
            "theme_smart",
        )

    def test_dark(self, basic_reflective_model) -> None:
        assert_dot_equal(
            dot_graph(basic_reflective_model, theme=seminr_theme_dark()),
            "theme_dark",
        )

    def test_custom(self, basic_reflective_model) -> None:
        custom = seminr_theme_create(
            plot_adj=True,
            plot_specialcharacters=False,
            plot_rounding=2,
            plot_title_fontsize=30,
            plot_bgcolor="white",
            sm_edge_label_all_betas=False,
            sm_node_fill="lightcyan",
            mm_edge_label_show=False,
        )
        assert_dot_equal(
            dot_graph(basic_reflective_model, title="Custom theme", theme=custom),
            "theme_custom",
        )
