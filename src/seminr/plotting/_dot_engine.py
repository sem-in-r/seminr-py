"""Internal DOT-generation engine, ported from seminr's ``plot_dot.R``.

Every string here is byte-parity-matched against R-generated fixtures
(``tests/fixtures/plots/``). R builds these strings with ``glue`` templates
whose trailing newline gets trimmed; the Python port writes the post-trim
strings directly, so take care when editing whitespace.

R-source line references point at ``../seminr/R/plot_dot.R``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from seminr.model.helpers import construct_type
from seminr.model.sm_matrix import is_interaction
from seminr.plotting._metrics import get_construct_element_size, get_manifest_element_size
from seminr.plotting._rformat import psignr, pvalr, r_num
from seminr.plotting.theme import SeminrTheme

if TYPE_CHECKING:
    from seminr.math import NamedMatrix

if TYPE_CHECKING:
    from seminr.model.mm_matrix import MmMatrix

# Type of any model-shaped object the engine draws: an estimated PlsModel, a
# bootstrapped model, or the artificial unit-valued stand-ins used for
# specification-only plots. Structural typing keeps one rendering path (the
# R code's "artificial model" trick).
PlotModel = Any


def r_bool(value: bool) -> str:
    """Render a logical the way R interpolates it into strings."""
    return "TRUE" if value else "FALSE"


# ---------------------------------------------------------------------------
# Graph options (plot_dot.R:666-812)
# ---------------------------------------------------------------------------


def get_global_style(theme: SeminrTheme, layout: str = "dot") -> str:
    """Global graph settings block (plot_dot.R:673)."""
    return (
        "// ----------------------\n"
        "// General graph settings\n"
        "// ----------------------\n"
        "graph [\n"
        'charset = "UTF-8",\n'
        f"layout = {layout},\n"
        f'label = "{theme.plot_title}",\n'
        f"fontsize = {r_num(theme.plot_title_fontsize)},\n"
        f"fontcolor = {theme.plot_title_fontcolor},\n"
        f"fontname = {theme.plot_fontname},\n"
        "rankdir = LR,\n"
        "labelloc = t,\n"
        f"splines = {r_bool(theme.plot_splines)}\n"
        f"bgcolor = {theme.plot_bgcolor}\n"
        "]"
    )


def resize_theme_nodes(model: PlotModel, theme: SeminrTheme) -> None:
    """Rewrite theme node sizes from text metrics (plot_dot.R:626-631)."""
    c_width, c_height = get_construct_element_size(model.constructs, theme)
    theme.sm_node_width = c_width
    theme.sm_node_height = c_height * 2  # two lines (name + R^2)
    m_width, m_height = get_manifest_element_size(model.mm_variables, theme)
    theme.mm_node_width = m_width
    theme.mm_node_height = m_height


# ---------------------------------------------------------------------------
# Edge label formatting (plot_dot.R:748-761)
# ---------------------------------------------------------------------------


def format_edge_boot_label(
    template: str,
    variable: str,
    value: float,
    tvalue: str,
    pvalue: str,
    stars: str,
    civalue: str,
) -> str:
    """Format an edge label from a theme template (plot_dot.R:751)."""
    content = template.format(
        variable=variable,
        value=r_num(value),
        tvalue=tvalue,
        pvalue=pvalue,
        stars=stars,
        civalue=civalue,
    )
    return f", label = < {content} >"


def extract_bootstrapped_values(
    ltbl: NamedMatrix, row_index: str, theme: SeminrTheme
) -> dict[str, float]:
    """Bootstrapped edge statistics from a summary table row (plot_dot.R:770).

    Column positions follow seminr's boot summary tables: original estimate,
    boot mean, boot SD, t, lower CI, upper CI, empirical bootstrap p (used for
    stars/p so plots agree with summary tables; seminr issue #412).
    """
    i = ltbl.rows.index(row_index)
    vals = ltbl.values[i]
    return {
        "mean": round(float(vals[0]), theme.plot_rounding),
        "lower": round(float(vals[4]), theme.plot_rounding),
        "upper": round(float(vals[5]), theme.plot_rounding),
        "tvalue": round(float(vals[3]), theme.plot_rounding),
        "p": float(vals[6]),
    }


def _boot_summary(model: PlotModel, alpha: float) -> Any:
    from seminr.bootstrap.summarize import summarize_pls_boot

    return summarize_pls_boot(model.boot, alpha=alpha)


# ---------------------------------------------------------------------------
# 1. Structural model (plot_dot.R:817-1157)
# ---------------------------------------------------------------------------


def dot_component_sm(
    model: PlotModel,
    theme: SeminrTheme,
    structure_only: bool = False,
    alpha: float = 0.05,
) -> str:
    """The structural-model subgraph (plot_dot.R:821)."""
    return (
        "// --------------------\n"
        "// The structural model\n"
        "// --------------------\n"
        "subgraph sm {\n"
        "rankdir = LR;\n"
        "node [\n"
        f"{get_sm_node_style(theme)}\n"
        "]\n"
        f"{extract_sm_nodes(model, theme, structure_only=structure_only)}\n"
        "edge [\n"
        f"{get_sm_edge_style(theme)}\n"
        "]\n"
        f"{extract_sm_edges(model, theme, alpha=alpha)}\n"
        "}"
    )


def dot_component_sm_parts(model: PlotModel, theme: SeminrTheme) -> str:
    """SM nodes only — used when plotting measurement models (plot_dot.R:844)."""
    return (
        "// --------------------\n"
        "// The structural model\n"
        "// --------------------\n"
        "subgraph sm {\n"
        "rankdir = LR;\n"
        "node [\n"
        f"{get_sm_node_style(theme)}\n"
        "]\n"
        f"{extract_sm_nodes(model, theme)}\n"
        "}"
    )


def extract_sm_nodes(
    model: PlotModel, theme: SeminrTheme, structure_only: bool = False
) -> str:
    """All construct nodes, plus HOC dimension nodes (plot_dot.R:875)."""
    sm_nodes: list[str] = list(model.constructs)
    for construct in model.constructs:
        if not structure_only and _is_hoc(model.mm_matrix, construct):
            sm_nodes.extend(model.mm_matrix.construct_items(construct))
    return "\n".join(format_sm_node(node, model, theme) for node in sm_nodes)


def format_sm_node(construct: str, model: PlotModel, theme: SeminrTheme) -> str:
    """One construct node with its (adj.) R^2 label when endogenous (plot_dot.R:904)."""
    squared_symbol = "\u00b2" if theme.plot_specialcharacters else "^2"

    if theme.plot_adj:
        r_index = 1  # rSquared row 2: AdjRsq
        r_string = "adj. "
    else:
        r_index = 0  # rSquared row 1: Rsq
        r_string = ""

    shape_string = get_sm_node_shape(model, construct, theme)

    r_squared = getattr(model, "r_squared", None)
    if r_squared is not None and construct in r_squared.cols:
        value = round(r_squared.get(r_squared.rows[r_index], construct), theme.plot_rounding)
        rstring = f"R{squared_symbol} = {r_num(value)}"
        rstring = f"{r_string}{rstring}"
        label_string = theme.sm_node_endo_template.format(name=construct, rstring=rstring)
    else:
        label_string = theme.sm_node_exo_template.format(name=construct)
    return f'"{construct}" [label=<{label_string}>{shape_string}]'


def get_sm_node_style(theme: SeminrTheme) -> str:
    """Style block for all SM nodes (plot_dot.R:950)."""
    return (
        "shape = ellipse,\n"
        f"color = {theme.sm_node_color},\n"
        f"fillcolor = {theme.sm_node_fill},\n"
        "style = filled,\n"
        f"fontsize = {r_num(theme.sm_node_label_fontsize)},\n"
        f"fontcolor = {theme.sm_node_label_fontcolor},\n"
        f"height = {r_num(theme.sm_node_height)},\n"
        f"width = {r_num(theme.sm_node_width)},\n"
        f"fontname = {theme.plot_fontname},\n"
        "fixedsize = true"
    )


def get_sm_node_shape(model: PlotModel, construct: str, theme: SeminrTheme) -> str:
    """Shape attribute for a construct node by its type (plot_dot.R:971)."""
    c_type = construct_type(model, construct)
    shapes = {
        "interaction": "ellipse",
        "C": theme.construct_reflective_shape,
        "B": theme.construct_compositeB_shape,
        "A": theme.construct_compositeA_shape,
        "HOCA": theme.construct_compositeA_shape,
        "HOCB": theme.construct_compositeB_shape,
        "UNIT": theme.construct_compositeB_shape,
    }
    return f", shape = {shapes[c_type]}"


def extract_sm_edges(
    model: PlotModel, theme: SeminrTheme, weights: float = 1, alpha: float = 0.05
) -> str:
    """One DOT edge per structural path (plot_dot.R:1013)."""
    if theme.plot_specialcharacters:
        beta, gamma = "\u03b2", "\u03b3"  # small beta / gamma (plot_dot.R:1024)
    else:
        beta, gamma = "beta", "gamma"

    r_squared = getattr(model, "r_squared", None)
    endogenous = set(r_squared.cols) if r_squared is not None else set()

    is_boot = getattr(model, "boot", None) is not None
    smry = _boot_summary(model, alpha) if is_boot else None

    sm_edges: list[str] = []
    for row in model.sm_matrix.rows:
        source, target = row.source, row.target

        if theme.sm_edge_label_all_betas:
            letter = beta
        else:
            # purely-exogenous sources take gamma
            letter = gamma if source not in endogenous else beta

        if smry is not None:
            row_index = f"{source}  ->  {target}"
            boot_values = extract_bootstrapped_values(
                smry.bootstrapped_paths, row_index, theme
            )

            if theme.sm_edge_boot_show_t_value:
                tvalue = f"t = {r_num(round(boot_values['tvalue'], theme.plot_rounding))}"
            else:
                tvalue = ""
            if theme.sm_edge_boot_show_p_value:
                pvalue = f"p {pvalr(boot_values['p'], html=True)}"
            else:
                pvalue = ""
            stars = psignr(boot_values["p"], html=True) if theme.sm_edge_boot_show_p_stars else ""
            if theme.sm_edge_boot_show_ci:
                cl = (1 - alpha) * 100  # confidence level
                civalue = (
                    f"{r_num(cl)}% CI "
                    f"[{r_num(boot_values['lower'])}, {r_num(boot_values['upper'])}]"
                )
            else:
                civalue = ""

            coef = boot_values["mean"]
            penwidth = abs(coef * theme.sm_edge_width_multiplier) + theme.sm_edge_width_offset
        else:
            tvalue = pvalue = civalue = stars = ""
            coef = round(model.path_coef.get(source, target), theme.plot_rounding)
            penwidth = abs(coef * theme.sm_edge_width_multiplier) + theme.sm_edge_width_offset

        edge_width = f", penwidth = {r_num(penwidth)}"
        edge_style = get_value_dependent_sm_edge_style(coef, theme)

        if theme.sm_edge_label_show:
            edge_label = format_edge_boot_label(
                theme.sm_edge_boot_template, letter, coef, tvalue, pvalue, stars, civalue
            )
        else:
            edge_label = ""

        edge_weight = f"weight = {r_num(weights)}"
        sm_edges.append(
            f'"{source}" -> {{"{target}"}}[{edge_weight}{edge_label}{edge_width}{edge_style}]'
        )
    return "\n".join(sm_edges)


def get_sm_edge_style(theme: SeminrTheme) -> str:
    """Style block for all SM edges (plot_dot.R:1126)."""
    minlen_str = ""
    if theme.sm_edge_minlen is not None:
        minlen_str = f"minlen = {r_num(theme.sm_edge_minlen)},"
    return (
        f"color = {theme.sm_edge_positive_color},\n"
        f"fontsize = {r_num(theme.sm_edge_label_fontsize)},\n"
        f"fontcolor = {theme.sm_edge_label_fontcolor},\n"
        f"fontname = {theme.plot_fontname},\n"
        f"{minlen_str}"
        "dir = both,\n"
        "arrowhead = normal,\n"
        "arrowtail = none"
    )


def get_value_dependent_sm_edge_style(value: float, theme: SeminrTheme) -> str:
    """Sign-dependent style/color for an SM edge (plot_dot.R:1149)."""
    if value < 0:
        return f", style = {theme.sm_edge_negative_style}, color = {theme.sm_edge_negative_color}"
    return f", style = {theme.sm_edge_positive_style}, color = {theme.sm_edge_positive_color}"


# ---------------------------------------------------------------------------
# 2. Measurement model (plot_dot.R:1161-1629)
# ---------------------------------------------------------------------------


def _is_hoc(mm_matrix: MmMatrix, construct: str) -> bool:
    return mm_matrix.is_hoc(construct)


def extract_mm_coding(model: PlotModel) -> list[tuple[str, str]]:
    """(name, type) pairs for constructs in the model (plot_dot.R:1279).

    Mirrors R's ``constructs_in_model()`` name logic: structural constructs
    that appear in the measurement model, unioned with first-stage names for
    HOC models.
    """
    mm_constructs = set(model.mm_matrix.all_constructs())
    sm_names = model.sm_matrix.construct_names()
    if getattr(model, "hoc", False) and getattr(model, "first_stage_model", None) is not None:
        first_stage_names = model.first_stage_model.sm_matrix.construct_names()
        seen = set()
        union = []
        for name in [*sm_names, *first_stage_names]:
            if name not in seen:
                seen.add(name)
                union.append(name)
        sm_names = union
    names = [c for c in sm_names if c in mm_constructs]
    return [(name, str(construct_type(model, name))) for name in names]


def is_only_endogenous(model: PlotModel, index: int) -> bool:
    """Whether the index-th construct is a pure sink (plot_dot.R:1173).

    ``index`` is 1-based, as in R.
    """
    mm_coding = extract_mm_coding(model)
    name, c_type = mm_coding[index - 1]

    # Lower-order constructs measured by a HOC can never be sinks.
    parent_construct = model.mm_matrix.construct_of_item(name)
    if parent_construct is not None and _is_hoc(model.mm_matrix, parent_construct):
        return False

    exogenous = set(model.sm_matrix.all_exogenous())
    # R checks the whole mm_coding row (name and type) for membership.
    return not (name in exogenous or c_type in exogenous)


def dot_component_mm(model: PlotModel, theme: SeminrTheme) -> str:
    """The full measurement-model component (plot_dot.R:1201)."""
    sub_components = [
        "// ---------------------\n// The measurement model\n// ---------------------\n"
    ]
    mm_count = len(extract_mm_coding(model))
    for index in range(1, mm_count + 1):
        sub_components.append(dot_subcomponent_mm(index, model, theme))
    return "\n".join(sub_components)


def dot_subcomponent_mm(index: int, model: PlotModel, theme: SeminrTheme) -> str:
    """The measurement subgraph for one construct (plot_dot.R:1228). 1-based index."""
    mm_coding = extract_mm_coding(model)
    _name, c_type = mm_coding[index - 1]

    # no measurement subgraph for interaction terms
    if c_type == "interaction":
        return ""

    node_style = get_mm_node_style(theme)
    flip = is_only_endogenous(model, index)
    edge_style = get_mm_edge_style(theme, c_type, flip)
    nodes = extract_mm_nodes(index, model, theme)
    edges = extract_mm_edges(index, model, theme)

    return (
        f"subgraph construct_{index} {{\n"
        "node [\n"
        f"{node_style}\n"
        "]\n"
        f"{nodes}\n"
        "edge [\n"
        f"{edge_style}\n"
        "]\n"
        f"{edges}\n"
        "}"
    )


def get_mm_node_style(theme: SeminrTheme) -> str:
    """Style block for MM nodes (plot_dot.R:1298)."""
    return (
        "shape = box,\n"
        f"color = {theme.mm_node_color},\n"
        f"fillcolor = {theme.mm_node_fill},\n"
        "style = filled,\n"
        f"fontsize = {r_num(theme.mm_node_label_fontsize)},\n"
        f"fontcolor = {theme.mm_node_label_fontcolor},\n"
        f"height = {r_num(theme.mm_node_height)},\n"
        f"width = {r_num(theme.mm_node_width)},\n"
        f"fontname = {theme.plot_fontname},\n"
        "fixedsize = true"
    )


def extract_mm_nodes(index: int, model: PlotModel, theme: SeminrTheme) -> str:
    """Item nodes of a construct's measurement subgraph (plot_dot.R:1318)."""
    mm_coding = extract_mm_coding(model)
    name, _ = mm_coding[index - 1]
    items = model.mm_matrix.construct_items(name)
    shape = get_mm_node_shape(model, name, theme)
    return "\n".join(f'"{item}" [label = "{item}"{shape}]' for item in items)


def get_mm_node_shape(model: PlotModel, construct: str, theme: SeminrTheme) -> str:
    """Shape attribute for manifest nodes by construct type (plot_dot.R:1340)."""
    c_type = construct_type(model, construct)
    shapes = {
        "interaction": "ellipse",
        "C": theme.manifest_reflective_shape,
        "B": theme.manifest_compositeB_shape,
        "A": theme.manifest_compositeA_shape,
        "HOCA": theme.manifest_compositeA_shape,
        "HOCB": theme.manifest_compositeB_shape,
        "UNIT": theme.construct_compositeB_shape,
    }
    return f", shape = {shapes[c_type]}"


def get_mm_edge_style(theme: SeminrTheme, c_type: str, flip: bool = False) -> str:
    """Per-construct-type MM edge style, with sink flip (plot_dot.R:1366)."""
    if c_type == "C":
        direction = theme.construct_reflective_arrow
    elif c_type in ("A", "HOCA"):
        direction = theme.construct_compositeA_arrow
    else:  # B, HOCB, UNIT
        direction = theme.construct_compositeB_arrow

    if flip:
        if direction == "forward":
            direction = "backward"
        elif direction == "backward":
            direction = "forward"

    if direction == "forward":
        arrowhead, arrowtail = "normal", "none"
    elif direction == "backward":
        arrowhead, arrowtail = "none", "normal"
    else:
        arrowhead, arrowtail = "none", "none"

    if theme.mm_edge_minlen is not None:
        minlen_str = f"minlen = {r_num(theme.mm_edge_minlen)},"
    else:
        minlen_str = ""

    return "\n".join(
        [
            f"color = {theme.mm_edge_positive_color},",
            f"fontsize = {r_num(theme.mm_edge_label_fontsize)},",
            f"fontcolor = {theme.mm_edge_label_fontcolor},",
            f"fontname = {theme.plot_fontname},",
            minlen_str,
            "dir = both",
            f"arrowhead = {arrowhead}",
            f"arrowtail = {arrowtail}",
        ]
    )


def use_construct_weights(theme: SeminrTheme, c_type: str) -> bool:
    """Whether a construct type labels edges with weights (plot_dot.R:1466)."""
    if c_type == "C":
        return theme.construct_reflective_use_weights
    if c_type in ("A", "HOCA"):
        return theme.construct_compositeA_use_weights
    return theme.construct_compositeB_use_weights  # B, HOCB, UNIT


def extract_mm_edge_value(
    model: PlotModel, theme: SeminrTheme, indicator: str, construct: str
) -> float:
    """Loading or weight for an MM edge (plot_dot.R:1428)."""
    if use_construct_weights(theme, str(construct_type(model, construct))):
        value = float(model.outer_weights.get(indicator, construct))
    else:
        value = float(model.outer_loadings.get(indicator, construct))
    return round(value, theme.plot_rounding)


def extract_mm_edges(
    index: int, model: PlotModel, theme: SeminrTheme, weights: float = 1000
) -> str:
    """All MM edges of one construct's subgraph (plot_dot.R:1487). Ends with newline."""
    mm_coding = extract_mm_coding(model)
    construct, _ = mm_coding[index - 1]
    items = model.mm_matrix.construct_items(construct)

    lam = "\u03bb" if theme.plot_specialcharacters else "lambda"

    # R calls summary(model) here with its default alpha, so MM boot labels
    # always report the 95% interval regardless of the plot's alpha.
    is_boot = getattr(model, "boot", None) is not None
    smry = _boot_summary(model, 0.05) if is_boot else None

    edges = ""
    for manifest_variable in items:
        # interaction product terms carry no measurement edge
        if is_interaction(manifest_variable):
            continue

        use_weights = use_construct_weights(theme, str(construct_type(model, construct)))
        letter = "w" if use_weights else lam

        if smry is not None:
            row_index = f"{manifest_variable}  ->  {construct}"
            ltbl = smry.bootstrapped_weights if use_weights else smry.bootstrapped_loadings
            boot_values = extract_bootstrapped_values(ltbl, row_index, theme)

            tvalue = pvalue = stars = civalue = ""
            if theme.mm_edge_boot_show_t_value:
                tvalue = f"t = {r_num(round(boot_values['tvalue'], theme.plot_rounding))}"
            if theme.mm_edge_boot_show_p_value:
                pvalue = f"p {pvalr(boot_values['p'], html=True)}"
            if theme.mm_edge_boot_show_p_stars:
                stars = psignr(boot_values["p"], html=True)
            if theme.mm_edge_boot_show_ci:
                civalue = (
                    f"95% CI [{r_num(boot_values['lower'])}, {r_num(boot_values['upper'])}]"
                )
        else:
            tvalue = pvalue = stars = civalue = ""

        loading = extract_mm_edge_value(
            model, theme, indicator=manifest_variable, construct=construct
        )

        if theme.mm_edge_label_show:
            edge_label = format_edge_boot_label(
                theme.mm_edge_boot_template, letter, loading, tvalue, pvalue, stars, civalue
            )
        else:
            edge_label = ""

        edge_style = get_value_dependent_mm_edge_style(loading, theme)

        if is_only_endogenous(model, index):
            source_node, target_node = construct, manifest_variable
        else:
            source_node, target_node = manifest_variable, construct

        penwidth = abs(loading * theme.mm_edge_width_multiplier) + theme.mm_edge_width_offset
        edges += (
            f'"{source_node}" -> {{"{target_node}"}}'
            f"[weight = {r_num(weights)}{edge_label}, penwidth = {r_num(penwidth)}{edge_style}]\n"
        )
    return edges


def get_value_dependent_mm_edge_style(value: float, theme: SeminrTheme) -> str:
    """Sign-dependent style/color for an MM edge (plot_dot.R:1621)."""
    if value < 0:
        return f", style = {theme.mm_edge_negative_style}, color = {theme.mm_edge_negative_color}"
    return f", style = {theme.mm_edge_positive_style}, color = {theme.mm_edge_positive_color}"
