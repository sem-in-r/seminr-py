"""Plotting layer: DOT/Graphviz path diagrams and themes (port of seminr's plot_*.R)."""

from seminr.plotting.dot_graph import dot_graph
from seminr.plotting.htmt import dot_graph_htmt
from seminr.plotting.plot import (
    SeminrPlot,
    last_seminr_plot,
    plot,
    plot_htmt,
    save_plot,
    set_last_seminr_plot,
)
from seminr.plotting.results import (
    plot_interaction,
    plot_predict_error,
    plot_reliability_table,
    plot_scores,
    slope_analysis,
)
from seminr.plotting.theme import (
    SeminrTheme,
    edge_template_default,
    edge_template_minimal,
    node_endo_template_default,
    node_exo_template_default,
    seminr_theme_academic,
    seminr_theme_create,
    seminr_theme_dark,
    seminr_theme_default,
    seminr_theme_get,
    seminr_theme_set,
    seminr_theme_smart,
)

__all__ = [
    "SeminrPlot",
    "SeminrTheme",
    "dot_graph",
    "dot_graph_htmt",
    "edge_template_default",
    "edge_template_minimal",
    "last_seminr_plot",
    "node_endo_template_default",
    "node_exo_template_default",
    "plot",
    "plot_htmt",
    "plot_interaction",
    "plot_predict_error",
    "plot_reliability_table",
    "plot_scores",
    "save_plot",
    "seminr_theme_academic",
    "seminr_theme_create",
    "seminr_theme_dark",
    "seminr_theme_default",
    "seminr_theme_get",
    "seminr_theme_set",
    "seminr_theme_smart",
    "set_last_seminr_plot",
    "slope_analysis",
]
