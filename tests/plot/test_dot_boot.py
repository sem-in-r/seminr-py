"""DOT parity tests for bootstrapped models (plot plan 2.2a).

The boot model is the M6 configuration (M1, nboot=200, seed=123 in R),
reproduced exactly by injecting R's resample-index matrix.
"""

from plot.conftest import assert_dot_equal
from seminr.plotting import dot_graph, edge_template_default, seminr_theme_create


class TestBootstrappedSnapshots:
    def test_default_alpha(self, m6_boot) -> None:
        assert_dot_equal(dot_graph(m6_boot), "boot_default")

    def test_alpha_01(self, m6_boot) -> None:
        assert_dot_equal(dot_graph(m6_boot, alpha=0.01), "boot_alpha01")

    def test_full_labels(self, m6_boot) -> None:
        theme = seminr_theme_create(
            sm_edge_boot_show_t_value=True,
            sm_edge_boot_show_p_value=True,
            sm_edge_boot_show_p_stars=True,
            sm_edge_boot_show_ci=True,
            mm_edge_boot_show_t_value=True,
            mm_edge_boot_show_p_value=True,
            mm_edge_boot_show_p_stars=True,
            mm_edge_boot_show_ci=True,
            mm_edge_boot_template=edge_template_default(),
        )
        assert_dot_equal(dot_graph(m6_boot, theme=theme), "boot_full_labels")
