# ruff: noqa: N803, N815 -- compositeA/compositeB option names mirror seminr's R API
"""Plotting theme system, as seminr's ``theme.R``/``theme_defaults.R``/``theme_current.R``.

R's dotted option names (``plot.title.fontsize``) become underscored field and
keyword-argument names (``plot_title_fontsize``). Label templates keep R's glue
placeholders (``{name}``, ``{value}``, ...), which are also valid ``str.format``
fields on the Python side.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields

from seminr.plotting._r_colors import R_COLORS

_ARROW_OPTIONS = ("forward", "backward", "none")


def node_endo_template_default() -> str:
    """Default template for labeling endogenous construct nodes (theme.R:272)."""
    return "<B>{name} </B><BR /><FONT POINT-SIZE='10'>{rstring}</FONT>"


def node_exo_template_default() -> str:
    """Default template for labeling exogenous construct nodes (theme.R:282)."""
    return "<B>{name} </B>"


def edge_template_default() -> str:
    """Default template for labeling bootstrapped edges (theme.R:291)."""
    return (
        "{variable} = {value}{stars}"
        "<BR /><FONT POINT-SIZE='7'>{civalue} {tvalue} {pvalue} </FONT>"
    )


def edge_template_minimal() -> str:
    """Minimal bootstrapped-edge template: bootstrapped mean only (theme.R:302)."""
    return "{variable} = {value}{stars}"


@dataclass
class SeminrTheme:
    """A seminr plotting theme (the ``seminr_theme`` list of theme.R:195-262).

    Mutable by design: the DOT engine rewrites node sizes and, for
    specification-only plots, edge multipliers/label visibility on a copy.
    """

    plot_title: str = ""
    plot_title_fontcolor: str = "black"
    plot_title_fontsize: float = 24
    plot_fontname: str = "helvetica"
    plot_splines: bool = True
    plot_rounding: int = 3
    plot_adj: bool = False
    plot_specialcharacters: bool = True
    plot_randomizedweights: bool = False
    plot_bgcolor: str = "transparent"
    mm_node_color: str = "dimgrey"
    mm_node_fill: str = "white"
    mm_node_label_fontsize: float = 8
    mm_node_label_fontcolor: str = "black"
    mm_node_height: float = 1
    mm_node_width: float = 1
    mm_edge_positive_color: str = "dimgrey"
    mm_edge_negative_color: str = "dimgrey"
    mm_edge_positive_style: str = "solid"
    mm_edge_negative_style: str = "dashed"
    mm_edge_label_fontsize: float = 7
    mm_edge_label_fontcolor: str = "black"
    mm_edge_label_show: bool = True
    mm_edge_width_multiplier: float = 3
    mm_edge_width_offset: float = 0.5
    mm_edge_minlen: int | None = 1
    mm_edge_use_outer_weights: bool = True
    mm_edge_boot_show_t_value: bool = False
    mm_edge_boot_show_p_value: bool = False
    mm_edge_boot_show_p_stars: bool = True
    mm_edge_boot_show_ci: bool = False
    mm_edge_boot_template: str = ""
    sm_node_color: str = "black"
    sm_node_fill: str = "white"
    sm_node_label_fontsize: float = 12
    sm_node_label_fontcolor: str = "black"
    sm_node_height: float = 1
    sm_node_width: float = 1
    sm_node_endo_template: str = ""
    sm_node_exo_template: str = ""
    sm_edge_positive_color: str = "black"
    sm_edge_negative_color: str = "black"
    sm_edge_positive_style: str = "solid"
    sm_edge_negative_style: str = "dashed"
    sm_edge_label_fontsize: float = 9
    sm_edge_label_fontcolor: str = "black"
    sm_edge_label_show: bool = True
    sm_edge_label_all_betas: bool = True
    sm_edge_boot_show_t_value: bool = False
    sm_edge_boot_show_p_value: bool = False
    sm_edge_boot_show_p_stars: bool = True
    sm_edge_boot_show_ci: bool = True
    sm_edge_boot_template: str = ""
    sm_edge_width_multiplier: float = 5
    sm_edge_width_offset: float = 0.5
    sm_edge_minlen: int | None = None  # R: NA_integer_
    construct_reflective_shape: str = "ellipse"
    construct_reflective_arrow: str = "backward"
    construct_reflective_use_weights: bool = False
    construct_compositeA_shape: str = "hexagon"
    construct_compositeA_arrow: str = "backward"
    construct_compositeA_use_weights: bool = False
    construct_compositeB_shape: str = "hexagon"
    construct_compositeB_arrow: str = "forward"
    construct_compositeB_use_weights: bool = True
    manifest_reflective_shape: str = "box"
    manifest_compositeA_shape: str = "box"
    manifest_compositeB_shape: str = "box"

    def __post_init__(self) -> None:
        if not self.mm_edge_boot_template:
            self.mm_edge_boot_template = edge_template_minimal()
        if not self.sm_node_endo_template:
            self.sm_node_endo_template = node_endo_template_default()
        if not self.sm_node_exo_template:
            self.sm_node_exo_template = node_exo_template_default()
        if not self.sm_edge_boot_template:
            self.sm_edge_boot_template = edge_template_default()


_THEME_FIELD_NAMES = {f.name for f in fields(SeminrTheme)}


def _require(condition: bool, message: str) -> None:
    """R ``stopifnot`` analogue: raise ``ValueError`` when a check fails."""
    if not condition:
        raise ValueError(message)


def _is_numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def seminr_theme_create(
    *,
    plot_title_fontsize: float = 24,
    plot_title_fontcolor: str = "black",
    plot_fontname: str = "helvetica",
    plot_splines: bool = True,
    plot_rounding: int = 3,
    plot_adj: bool = False,
    plot_specialcharacters: bool = True,
    plot_randomizedweights: bool = False,
    plot_bgcolor: str = "transparent",
    mm_node_color: str = "dimgrey",
    mm_node_fill: str = "white",
    mm_node_label_fontsize: float = 8,
    mm_node_label_fontcolor: str = "black",
    mm_edge_positive_color: str = "dimgrey",
    mm_edge_negative_color: str = "dimgrey",
    mm_edge_positive_style: str = "solid",
    mm_edge_negative_style: str = "dashed",
    mm_edge_label_fontsize: float = 7,
    mm_edge_label_fontcolor: str = "black",
    mm_edge_label_show: bool = True,
    mm_edge_minlen: int | None = 1,
    mm_edge_width_multiplier: float = 3,
    mm_edge_width_offset: float = 0.5,
    mm_edge_use_outer_weights: bool = True,
    mm_edge_boot_show_t_value: bool = False,
    mm_edge_boot_show_p_value: bool = False,
    mm_edge_boot_show_p_stars: bool = True,
    mm_edge_boot_show_ci: bool = False,
    mm_edge_boot_template: str | None = None,
    sm_node_color: str = "black",
    sm_node_fill: str = "white",
    sm_node_label_fontsize: float = 12,
    sm_node_label_fontcolor: str = "black",
    sm_node_endo_template: str | None = None,
    sm_node_exo_template: str | None = None,
    sm_edge_boot_show_t_value: bool = False,
    sm_edge_boot_show_p_value: bool = False,
    sm_edge_boot_show_p_stars: bool = True,
    sm_edge_boot_show_ci: bool = True,
    sm_edge_boot_template: str | None = None,
    sm_edge_positive_color: str = "black",
    sm_edge_negative_color: str = "black",
    sm_edge_positive_style: str = "solid",
    sm_edge_negative_style: str = "dashed",
    sm_edge_label_fontsize: float = 9,
    sm_edge_label_fontcolor: str = "black",
    sm_edge_label_show: bool = True,
    sm_edge_label_all_betas: bool = True,
    sm_edge_minlen: int | None = None,
    sm_edge_width_offset: float = 0.5,
    sm_edge_width_multiplier: float = 5,
    construct_reflective_shape: str = "ellipse",
    construct_reflective_arrow: str = "backward",
    construct_reflective_use_weights: bool = False,
    construct_compositeA_shape: str = "hexagon",
    construct_compositeA_arrow: str = "backward",
    construct_compositeA_use_weights: bool = False,
    construct_compositeB_shape: str = "hexagon",
    construct_compositeB_arrow: str = "forward",
    construct_compositeB_use_weights: bool = True,
    manifest_reflective_shape: str = "box",
    manifest_compositeA_shape: str = "box",
    manifest_compositeB_shape: str = "box",
    **unused: object,
) -> SeminrTheme:
    """Create a plotting theme, as seminr's ``seminr_theme_create()`` (theme.R:88).

    Unknown keyword options warn (as R does) rather than error.
    """
    if " " in plot_fontname:
        plot_fontname = f"'{plot_fontname}'"

    _require(
        construct_reflective_arrow in _ARROW_OPTIONS
        and construct_compositeA_arrow in _ARROW_OPTIONS
        and construct_compositeB_arrow in _ARROW_OPTIONS,
        "Arrows can be one of: forward, backward, none.",
    )
    _require(
        mm_node_color in R_COLORS
        and sm_node_color in R_COLORS
        and mm_edge_positive_color in R_COLORS
        and mm_edge_negative_color in R_COLORS
        and sm_edge_positive_color in R_COLORS
        and sm_edge_negative_color in R_COLORS
        and mm_node_fill in R_COLORS
        and sm_node_fill in R_COLORS,
        "Illegal color-value. Use grDevices::colors() to find legal colors.",
    )
    _require(_is_numeric(plot_rounding), "plot_rounding must be numeric")
    _require(
        _is_numeric(plot_title_fontsize)
        and _is_numeric(mm_node_label_fontsize)
        and _is_numeric(sm_node_label_fontsize)
        and _is_numeric(mm_edge_label_fontsize)
        and _is_numeric(sm_edge_label_fontsize),
        "font sizes must be numeric",
    )
    _require(isinstance(plot_splines, bool), "plot_splines must be logical")
    _require(isinstance(plot_adj, bool), "plot_adj must be logical")
    _require(
        isinstance(mm_edge_use_outer_weights, bool)
        and isinstance(sm_edge_boot_show_t_value, bool)
        and isinstance(sm_edge_boot_show_p_value, bool)
        and isinstance(sm_edge_boot_show_ci, bool),
        "edge boot options must be logical",
    )

    if unused:
        details = "\n".join(f"   - {k} = {v}" for k, v in unused.items())
        warnings.warn(
            "The following parameters are unused or ignored: \n"
            f"{details}.\n Either check for typos or remove them to suppress this warning.",
            stacklevel=2,
        )

    return SeminrTheme(
        plot_title="",
        plot_title_fontcolor=plot_title_fontcolor,
        plot_title_fontsize=plot_title_fontsize,
        plot_fontname=plot_fontname,
        plot_splines=plot_splines,
        plot_rounding=plot_rounding,
        plot_adj=plot_adj,
        plot_specialcharacters=plot_specialcharacters,
        plot_randomizedweights=plot_randomizedweights,
        plot_bgcolor=plot_bgcolor,
        mm_node_color=mm_node_color,
        mm_node_fill=mm_node_fill,
        mm_node_label_fontsize=mm_node_label_fontsize,
        mm_node_label_fontcolor=mm_node_label_fontcolor,
        mm_node_height=1,
        mm_node_width=1,
        mm_edge_positive_color=mm_edge_positive_color,
        mm_edge_negative_color=mm_edge_negative_color,
        mm_edge_positive_style=mm_edge_positive_style,
        mm_edge_negative_style=mm_edge_negative_style,
        mm_edge_label_fontsize=mm_edge_label_fontsize,
        mm_edge_label_fontcolor=mm_edge_label_fontcolor,
        mm_edge_label_show=mm_edge_label_show,
        mm_edge_width_multiplier=mm_edge_width_multiplier,
        mm_edge_width_offset=mm_edge_width_offset,
        mm_edge_minlen=mm_edge_minlen,
        mm_edge_use_outer_weights=mm_edge_use_outer_weights,
        mm_edge_boot_show_t_value=mm_edge_boot_show_t_value,
        mm_edge_boot_show_p_value=mm_edge_boot_show_p_value,
        mm_edge_boot_show_p_stars=mm_edge_boot_show_p_stars,
        mm_edge_boot_show_ci=mm_edge_boot_show_ci,
        mm_edge_boot_template=(
            edge_template_minimal() if mm_edge_boot_template is None else mm_edge_boot_template
        ),
        sm_node_color=sm_node_color,
        sm_node_fill=sm_node_fill,
        sm_node_label_fontsize=sm_node_label_fontsize,
        sm_node_label_fontcolor=sm_node_label_fontcolor,
        sm_node_height=1,
        sm_node_width=1,
        sm_node_endo_template=(
            node_endo_template_default() if sm_node_endo_template is None else sm_node_endo_template
        ),
        sm_node_exo_template=(
            node_exo_template_default() if sm_node_exo_template is None else sm_node_exo_template
        ),
        sm_edge_positive_color=sm_edge_positive_color,
        sm_edge_negative_color=sm_edge_negative_color,
        sm_edge_positive_style=sm_edge_positive_style,
        sm_edge_negative_style=sm_edge_negative_style,
        sm_edge_label_fontsize=sm_edge_label_fontsize,
        sm_edge_label_fontcolor=sm_edge_label_fontcolor,
        sm_edge_label_show=sm_edge_label_show,
        sm_edge_label_all_betas=sm_edge_label_all_betas,
        sm_edge_boot_show_t_value=sm_edge_boot_show_t_value,
        sm_edge_boot_show_p_value=sm_edge_boot_show_p_value,
        sm_edge_boot_show_p_stars=sm_edge_boot_show_p_stars,
        sm_edge_boot_show_ci=sm_edge_boot_show_ci,
        sm_edge_boot_template=(
            edge_template_default() if sm_edge_boot_template is None else sm_edge_boot_template
        ),
        sm_edge_width_multiplier=sm_edge_width_multiplier,
        # Faithful to theme.R:249, which hardcodes 0.5 and ignores the
        # sm.edge.width_offset argument.
        sm_edge_width_offset=0.5,
        sm_edge_minlen=sm_edge_minlen,
        construct_reflective_shape=construct_reflective_shape,
        construct_reflective_arrow=construct_reflective_arrow,
        construct_reflective_use_weights=construct_reflective_use_weights,
        construct_compositeA_shape=construct_compositeA_shape,
        construct_compositeA_arrow=construct_compositeA_arrow,
        construct_compositeA_use_weights=construct_compositeA_use_weights,
        construct_compositeB_shape=construct_compositeB_shape,
        construct_compositeB_arrow=construct_compositeB_arrow,
        construct_compositeB_use_weights=construct_compositeB_use_weights,
        manifest_reflective_shape=manifest_reflective_shape,
        manifest_compositeA_shape=manifest_compositeA_shape,
        manifest_compositeB_shape=manifest_compositeB_shape,
    )


def seminr_theme_default(
    plot_title_fontsize: float = 24,
    mm_node_label_fontsize: float = 8,
    sm_node_label_fontsize: float = 12,
    mm_edge_label_fontsize: float = 7,
    sm_edge_label_fontsize: float = 9,
    construct_reflective_shape: str = "ellipse",
    construct_compositeA_shape: str = "hexagon",
    construct_compositeB_shape: str = "hexagon",
    construct_reflective_arrow: str = "backward",
    construct_compositeA_arrow: str = "backward",
    construct_compositeB_arrow: str = "forward",
    **kwargs: object,
) -> SeminrTheme:
    """The default seminr theme (theme_defaults.R:90)."""
    return seminr_theme_create(
        plot_title_fontsize=plot_title_fontsize,
        mm_node_label_fontsize=mm_node_label_fontsize,
        sm_node_label_fontsize=sm_node_label_fontsize,
        mm_edge_label_fontsize=mm_edge_label_fontsize,
        sm_edge_label_fontsize=sm_edge_label_fontsize,
        construct_reflective_shape=construct_reflective_shape,
        construct_compositeA_shape=construct_compositeA_shape,
        construct_compositeB_shape=construct_compositeB_shape,
        construct_reflective_arrow=construct_reflective_arrow,
        construct_compositeA_arrow=construct_compositeA_arrow,
        construct_compositeB_arrow=construct_compositeB_arrow,
        **kwargs,  # type: ignore[arg-type]
    )


def seminr_theme_academic(
    plot_title_fontsize: float = 24,
    mm_node_label_fontsize: float = 8,
    sm_node_label_fontsize: float = 12,
    mm_edge_label_fontsize: float = 7,
    sm_edge_label_fontsize: float = 9,
) -> SeminrTheme:
    """A basic black/white theme (theme_defaults.R:15)."""
    return seminr_theme_create(
        plot_title_fontsize=plot_title_fontsize,
        mm_node_label_fontsize=mm_node_label_fontsize,
        sm_node_label_fontsize=sm_node_label_fontsize,
        mm_edge_label_fontsize=mm_edge_label_fontsize,
        sm_edge_label_fontsize=sm_edge_label_fontsize,
        construct_reflective_shape="ellipse",
        construct_reflective_arrow="backward",
        construct_reflective_use_weights=False,
        construct_compositeA_shape="ellipse",
        construct_compositeA_arrow="backward",
        construct_compositeA_use_weights=False,
        construct_compositeB_shape="ellipse",
        construct_compositeB_arrow="forward",
        construct_compositeB_use_weights=True,
        manifest_reflective_shape="box",
        manifest_compositeA_shape="box",
        manifest_compositeB_shape="box",
    )


def seminr_theme_smart(
    plot_title_fontsize: float = 24,
    mm_node_label_fontsize: float = 8,
    sm_node_label_fontsize: float = 12,
    mm_edge_label_fontsize: float = 7,
    sm_edge_label_fontsize: float = 9,
) -> SeminrTheme:
    """A colored theme (theme_defaults.R:49)."""
    return seminr_theme_create(
        plot_title_fontsize=plot_title_fontsize,
        mm_node_label_fontsize=mm_node_label_fontsize,
        sm_node_label_fontsize=sm_node_label_fontsize,
        mm_edge_label_fontsize=mm_edge_label_fontsize,
        sm_edge_label_fontsize=sm_edge_label_fontsize,
        sm_node_fill="lightcyan",
        mm_node_fill="lightgoldenrodyellow",
        construct_compositeA_arrow="backward",
        construct_compositeB_arrow="forward",
        construct_compositeA_use_weights=False,
        construct_compositeB_use_weights=True,
    )


def seminr_theme_dark(
    plot_title_fontsize: float = 24,
    mm_node_label_fontsize: float = 8,
    sm_node_label_fontsize: float = 12,
    mm_edge_label_fontsize: float = 7,
    sm_edge_label_fontsize: float = 9,
) -> SeminrTheme:
    """An inverted theme on black background (theme_defaults.R:134)."""
    return seminr_theme_create(
        plot_title_fontsize=plot_title_fontsize,
        mm_node_label_fontsize=mm_node_label_fontsize,
        sm_node_label_fontsize=sm_node_label_fontsize,
        mm_edge_label_fontsize=mm_edge_label_fontsize,
        sm_edge_label_fontsize=sm_edge_label_fontsize,
        plot_bgcolor="black",
        plot_title_fontcolor="white",
        sm_node_color="white",
        sm_node_fill="darkslategray",
        sm_node_label_fontcolor="white",
        sm_edge_label_fontcolor="white",
        sm_edge_negative_color="firebrick",
        sm_edge_positive_color="white",
        mm_node_color="lightgray",
        mm_node_fill="darkgoldenrod4",
        mm_node_label_fontcolor="white",
        mm_edge_label_fontcolor="lightgray",
        mm_edge_positive_color="lightgray",
        mm_edge_negative_color="firebrick",
    )


# Active theme (theme_current.R): a module-global mutable slot, as R's
# seminr_global$theme_current environment.
_theme_current: SeminrTheme = seminr_theme_create()


def seminr_theme_get() -> SeminrTheme:
    """Get the active theme applied to every plot (theme_current.R:12)."""
    return _theme_current


def seminr_theme_set(new: SeminrTheme) -> SeminrTheme:
    """Set the active theme; returns the previous one (theme_current.R:19)."""
    global _theme_current
    old = _theme_current
    _theme_current = new
    return old
