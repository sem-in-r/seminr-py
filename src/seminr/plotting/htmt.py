"""HTMT discriminant-validity network plot, ported from seminr's ``plot_htmt.R``.

An undirected construct graph on a bootstrapped model: edge labels carry the
bootstrapped HTMT mean and its 95% CI, and edges whose (mean or CI-upper)
value exceeds the threshold render red/solid; sub-threshold edges are hidden
by default.
"""

from __future__ import annotations

import copy
from typing import Any

from seminr.plotting._metrics import get_construct_element_size
from seminr.plotting._rformat import r_num
from seminr.plotting.theme import SeminrTheme, seminr_theme_get


def dot_graph_htmt(
    model: Any,
    title: str = "HTMT Plot",
    theme: SeminrTheme | None = None,
    htmt_threshold: float = 1,
    omit_threshold_edges: bool = True,
    use_ci: bool = False,
) -> str:
    """DOT string of the HTMT construct network (plot_htmt.R:22)."""
    from seminr.bootstrap import BootModel

    if not isinstance(model, BootModel):
        raise TypeError("Plotting HTMT models only works with bootstrapped models")

    thm = copy.copy(seminr_theme_get() if theme is None else theme)
    thm.plot_title = title

    global_style = get_global_htmt_style(thm)

    width, height = get_construct_element_size(model.model.constructs, thm)
    thm.sm_node_width = width
    thm.sm_node_height = height

    htmt_component = dot_component_htmt(
        model, thm, htmt_threshold, omit_threshold_edges, use_ci
    )

    return f"graph G {{\n\n{global_style}\n\n{htmt_component}\n}}"


def get_global_htmt_style(theme: SeminrTheme, layout: str = "dot") -> str:
    """Global graph settings for the HTMT plot (plot_htmt.R:86)."""
    return (
        "// ----------------------\n"
        "// General graph settings\n"
        "// ----------------------\n"
        "graph [\n"
        'charset = "UTF-8",\n'
        f"layout = {layout},\n"
        f'label = "{theme.plot_title}",\n'
        f"fontsize = {r_num(theme.plot_title_fontsize)},\n"
        f"fontname = {theme.plot_fontname},\n"
        "rankdir = LR,\n"
        "labelloc = t,\n"
        "ranksep = 0.5,\n"
        "nodesep = 0.5,\n"
        f"splines = {'TRUE' if theme.plot_splines else 'FALSE'}\n"
        "]"
    )


def get_htmt_node_style(theme: SeminrTheme) -> str:
    """Node style block (plot_htmt.R:222)."""
    return (
        "shape = ellipse,\n"
        f"color = {theme.sm_node_color},\n"
        f"fillcolor = {theme.sm_node_fill},\n"
        "style = filled,\n"
        f"fontsize = {r_num(theme.sm_node_label_fontsize)},\n"
        f"height = {r_num(theme.sm_node_height)},\n"
        f"width = {r_num(theme.sm_node_width)},\n"
        f"fontname = {theme.plot_fontname},\n"
        "fixedsize = true"
    )


def get_htmt_edge_style(theme: SeminrTheme) -> str:
    """Edge style block (plot_htmt.R:176)."""
    minlen_str = ""
    if theme.sm_edge_minlen is not None:
        minlen_str = f"minlen = {r_num(theme.sm_edge_minlen)},"
    return (
        f"color = {theme.sm_edge_positive_color},\n"
        f"fontsize = {r_num(theme.sm_edge_label_fontsize)},\n"
        f"fontname = {theme.plot_fontname},\n"
        f"{minlen_str}"
        "dir = both,\n"
        "arrowhead = none,\n"
        "arrowtail = none"
    )


def extract_htmt_edges(
    model: Any,
    theme: SeminrTheme,
    htmt_threshold: float = 1,
    omit_threshold_edges: bool = True,
    use_ci: bool = False,
) -> str:
    """Upper-triangle HTMT edges with CI labels and threshold styling (plot_htmt.R:106)."""
    from seminr.bootstrap.summarize import summarize_pls_boot

    constructs = model.model.constructs
    smry = summarize_pls_boot(model)
    htmt_tbl = smry.bootstrapped_htmt

    gr = ""
    for i in range(len(constructs) - 1):
        for j in range(i + 1, len(constructs)):
            smry_index = f"{constructs[i]}  ->  {constructs[j]}"
            row = htmt_tbl.rows.index(smry_index)

            value = round(float(htmt_tbl.values[row, 1]), theme.plot_rounding)
            cilower = round(float(htmt_tbl.values[row, 4]), theme.plot_rounding)
            ciupper = round(float(htmt_tbl.values[row, 5]), theme.plot_rounding)

            cistring = f"95% CI [{r_num(cilower)}; {r_num(ciupper)}]"

            cmp_value = ciupper if use_ci else value

            edge_label = f"{r_num(value)}<BR/>{cistring}"
            penwidth = value * theme.mm_edge_width_multiplier + 0.2

            if cmp_value > htmt_threshold:
                edgecolor = "red"
                edgestyle = theme.sm_edge_positive_style
            else:
                edgecolor = "black"
                edgestyle = theme.sm_edge_negative_style

            if not omit_threshold_edges or cmp_value > htmt_threshold:
                weight = round(len(constructs) / value, theme.plot_rounding)
                gr += (
                    f'"{constructs[i]}" -- "{constructs[j]}"'
                    f" [label = <{edge_label}>"
                    f", penwidth = {r_num(penwidth)}"
                    f", weight = {r_num(weight)}"
                    f", color = {edgecolor}"
                    f", style = {edgestyle}"
                    "]"
                    "\n"
                )
    return gr


def dot_component_htmt(
    model: Any,
    theme: SeminrTheme,
    htmt_threshold: float,
    omit_threshold_edges: bool,
    use_ci: bool,
) -> str:
    """The HTMT graph body: node/edge styles and edges (plot_htmt.R:236)."""
    htmt_edges = extract_htmt_edges(model, theme, htmt_threshold, omit_threshold_edges, use_ci)
    return (
        "// --------------------\n"
        "// The htmt model\n"
        "// --------------------\n"
        "node [\n"
        f"{get_htmt_node_style(theme)}\n"
        "]\n"
        "edge [\n"
        f"{get_htmt_edge_style(theme)}\n"
        "]\n"
        f"{htmt_edges}\n"
    )
