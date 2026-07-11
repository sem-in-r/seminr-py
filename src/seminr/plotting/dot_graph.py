"""``dot_graph()`` — convert seminr models to Graphviz DOT (plot_dot.R:245-658).

R dispatches via S3 on model class; the Python port dispatches on the model's
runtime type inside one function with the same parameters.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.plotting import _dot_engine as engine
from seminr.plotting.theme import SeminrTheme, seminr_theme_get
from seminr.specify.constructs import ConstructSpec
from seminr.specify.relationships import SMRow

if TYPE_CHECKING:
    from seminr.math import NamedMatrix
    from seminr.specify.constructs import MeasurementModel


@dataclass
class _ArtificialModel:
    """Engine-shaped stand-in: spec-only unit models and CBSEM/CFA adapters."""

    measurement_model: MeasurementModel
    mm_matrix: MmMatrix
    sm_matrix: SmMatrix
    outer_weights: NamedMatrix
    outer_loadings: NamedMatrix
    path_coef: NamedMatrix
    constructs: list[str]
    mm_variables: list[str]
    r_squared: Any = None
    hoc: bool = False
    first_stage_model: Any = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class _FirstStageStub:
    """Minimal first-stage stand-in: only its structural names are read."""

    sm_matrix: SmMatrix


class _BootPlotModel:
    """Boot model adapter: base-model attributes plus the boot tables.

    R's ``boot_seminr_model`` *is* the pls_model list with extra fields; the
    Python :class:`BootModel` wraps its base model instead, so this adapter
    restores R's flat access for the engine (which detects boot models via
    the ``boot`` attribute).
    """

    def __init__(self, boot: Any) -> None:
        self.boot = boot

    def __getattr__(self, name: str) -> Any:
        return getattr(self.boot.model, name)


def _ones(rows: list[str], cols: list[str]) -> NamedMatrix:
    from seminr.math import NamedMatrix

    return NamedMatrix(tuple(rows), tuple(cols), np.ones((len(rows), len(cols))))


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def dot_graph(
    model: Any,
    title: str = "",
    theme: SeminrTheme | None = None,
    *,
    measurement_only: bool = False,
    structure_only: bool = False,
    alpha: float = 0.05,
) -> str:
    """Generate the DOT representation of a seminr model (plot_dot.R:245).

    Supports estimated and bootstrapped PLS models, specification-only
    measurement/structural/specified models, and CFA/CBSEM models (a net-new
    DOT design — R delegates those to semPlot).
    """
    from seminr.bootstrap import BootModel
    from seminr.cbsem.estimate_cbsem import CbsemModel
    from seminr.cbsem.estimate_cfa import CfaModel
    from seminr.estimate import PlsModel
    from seminr.specify.specify_model import SpecifiedModel

    if isinstance(model, (CfaModel, CbsemModel)):
        return _dot_graph_cbsem_family(model, title=title, theme=theme)
    if isinstance(model, BootModel):
        return _dot_graph_pls(
            _BootPlotModel(model),
            title=title,
            theme=theme,
            measurement_only=measurement_only,
            structure_only=structure_only,
            alpha=alpha,
        )
    if isinstance(model, PlsModel):
        return _dot_graph_pls(
            model,
            title=title,
            theme=theme,
            measurement_only=measurement_only,
            structure_only=structure_only,
            alpha=alpha,
        )
    if isinstance(model, SpecifiedModel):
        return _dot_graph_specified(
            model,
            title=title,
            theme=theme,
            measurement_only=measurement_only,
            structure_only=structure_only,
        )
    if isinstance(model, SmMatrix) or (
        isinstance(model, list) and model and all(isinstance(entry, SMRow) for entry in model)
    ):
        return _dot_graph_structural(SmMatrix.from_(model), title=title, theme=theme)
    if isinstance(model, list) and model:
        return _dot_graph_measurement(model, title=title, theme=theme)
    raise TypeError(
        "Whoops. This shouldn't have happened. Did you use a SEMinR model? "
        "If yes, please let us know if this happens and how."
    )


def _dot_graph_measurement(
    model: MeasurementModel, title: str = "", theme: SeminrTheme | None = None
) -> str:
    """DOT for a measurement-model spec via an artificial model (plot_dot.R:326)."""
    thm = copy.copy(seminr_theme_get() if theme is None else theme)

    mm = MmMatrix.from_measurement_model(model)
    constructs = _unique([row.construct for row in mm.rows])
    mm_variables = _unique([row.measurement for row in mm.rows])
    ones = _ones(mm_variables, constructs)

    a_model = _ArtificialModel(
        measurement_model=model,
        mm_matrix=mm,
        # every construct maps to itself so each shows up in the sm part
        sm_matrix=SmMatrix.from_rows([SMRow(c, c) for c in constructs]),
        outer_weights=ones,
        outer_loadings=ones,
        path_coef=_ones(constructs, constructs),
        constructs=constructs,
        mm_variables=mm_variables,
        hoc=any(
            isinstance(entry, ConstructSpec) and entry.type in ("HOCA", "HOCB") for entry in model
        ),
    )

    # correct the theme for the artificial unit values
    thm.mm_edge_width_multiplier = 1
    thm.mm_edge_label_show = False
    return _dot_graph_pls(a_model, title=title, theme=thm, measurement_only=True)


def _dot_graph_structural(
    model: SmMatrix, title: str = "", theme: SeminrTheme | None = None
) -> str:
    """DOT for a structural-model spec via an artificial model (plot_dot.R:415)."""
    from seminr.specify.constructs import reflective

    thm = copy.copy(seminr_theme_get() if theme is None else theme)

    sm_constructs = model.construct_names()
    measurement_model: MeasurementModel = [reflective(c, [f"{c}_dummy"]) for c in sm_constructs]
    mm = MmMatrix.from_measurement_model(measurement_model)
    constructs = _unique([row.construct for row in mm.rows])
    mm_variables = _unique([row.measurement for row in mm.rows])
    ones = _ones(mm_variables, constructs)

    a_model = _ArtificialModel(
        measurement_model=measurement_model,
        mm_matrix=mm,
        sm_matrix=model,
        outer_weights=ones,
        outer_loadings=ones,
        path_coef=_ones(sm_constructs, sm_constructs),
        constructs=constructs,
        mm_variables=mm_variables,
    )

    thm.sm_edge_width_multiplier = 1
    thm.sm_edge_label_show = False
    return _dot_graph_pls(a_model, title=title, theme=thm, structure_only=True)


def _dot_graph_specified(
    model: Any,
    title: str = "",
    theme: SeminrTheme | None = None,
    measurement_only: bool = False,
    structure_only: bool = False,
) -> str:
    """DOT for a bundled (unestimated) model spec (plot_dot.R:486)."""
    thm = copy.copy(seminr_theme_get() if theme is None else theme)

    measurement_model = model.measurement_model
    mm = MmMatrix.from_measurement_model(measurement_model)
    constructs = _unique([row.construct for row in mm.rows])
    mm_variables = _unique([row.measurement for row in mm.rows])
    ones = _ones(mm_variables, constructs)

    a_model = _ArtificialModel(
        measurement_model=measurement_model,
        mm_matrix=mm,
        sm_matrix=SmMatrix.from_(model.structural_model),
        outer_weights=ones,
        outer_loadings=ones,
        path_coef=_ones(constructs, constructs),
        constructs=constructs,
        mm_variables=mm_variables,
    )

    thm.sm_edge_width_multiplier = 1
    thm.sm_edge_label_show = False
    thm.mm_edge_width_multiplier = 1
    thm.mm_edge_label_show = False
    return _dot_graph_pls(
        a_model,
        title=title,
        theme=thm,
        measurement_only=measurement_only,
        structure_only=structure_only,
    )


def _dot_graph_pls(
    model: engine.PlotModel,
    title: str = "",
    theme: SeminrTheme | None = None,
    measurement_only: bool = False,
    structure_only: bool = False,
    alpha: float = 0.05,
) -> str:
    """DOT for an estimated (or bootstrapped) PLS model (plot_dot.R:602)."""
    thm = copy.copy(seminr_theme_get() if theme is None else theme)

    if thm.plot_title == "":
        thm.plot_title = title

    global_style = engine.get_global_style(theme=thm)
    engine.resize_theme_nodes(model, thm)

    # do not change the order: some artificial models only work with one path
    if measurement_only:
        sm = engine.dot_component_sm_parts(model=model, theme=thm)
    else:
        sm = engine.dot_component_sm(
            model=model, theme=thm, structure_only=structure_only, alpha=alpha
        )
    mm = "" if structure_only else engine.dot_component_mm(model=model, theme=thm)

    return f"digraph G {{\n\n{global_style}\n\n{sm}\n{mm}\n}}"


def _dot_graph_cbsem_family(model: Any, title: str = "", theme: SeminrTheme | None = None) -> str:
    """DOT for CFA/CBSEM models — a net-new design on the shared engine.

    R seminr delegates these plots to ``semPlot``, so there is no DOT to port;
    this follows the plan's Q4/D4 design: standardized loadings on measurement
    edges, standardized paths plus R² on the structural part (CBSEM), and
    dashed, non-constraining ``dir=both`` covariance edges for the nonzero
    latent (psi) and item-error (theta) covariances. Residual variances are
    omitted.
    """
    import math

    from seminr.math import NamedMatrix

    thm = copy.copy(seminr_theme_get() if theme is None else theme)
    if thm.plot_title == "":
        thm.plot_title = title

    is_cfa = model.kind == "cfa"
    mm = model.mm_matrix
    latent_set = set(mm.all_constructs())
    mm_variables = _unique(
        [row.measurement for row in mm.rows if row.measurement not in latent_set]
    )

    r_squared = None
    r2 = dict(model.estimation.std.r2)
    if not is_cfa and r2:
        # CBSEM has no adjusted R²; the AdjRsq row is NaN (shown only with plot_adj)
        cols = tuple(r2)
        values = np.array([[r2[c] for c in cols], [math.nan] * len(cols)])
        r_squared = NamedMatrix(("Rsq", "AdjRsq"), cols, values)

    if is_cfa:
        # the R structural-spec trick: self-loops put every construct in the sm part
        sm_matrix = SmMatrix.from_rows([SMRow(c, c) for c in model.constructs])
    else:
        sm_matrix = model.sm_matrix

    has_hoc = any(mm.is_hoc(c) for c in mm.all_constructs())
    first_stage = None
    if has_hoc:
        # union in dimension constructs so their measurement subgraphs render
        first_stage = _FirstStageStub(
            SmMatrix.from_rows([SMRow(c, c) for c in mm.all_constructs()])
        )

    a_model = _ArtificialModel(
        measurement_model=model.measurement_model,
        mm_matrix=mm,
        sm_matrix=sm_matrix,
        outer_weights=model.factor_loadings,
        outer_loadings=model.factor_loadings,
        path_coef=(model.path_coef if not is_cfa else _ones(model.constructs, model.constructs)),
        constructs=list(model.constructs),
        mm_variables=mm_variables,
        r_squared=r_squared,
        hoc=has_hoc,
        first_stage_model=first_stage,
    )

    global_style = engine.get_global_style(theme=thm)
    engine.resize_theme_nodes(a_model, thm)

    if is_cfa:
        sm = engine.dot_component_sm_parts(model=a_model, theme=thm)
    else:
        sm = engine.dot_component_sm(model=a_model, theme=thm)
    mm_part = engine.dot_component_mm(model=a_model, theme=thm)
    cov = _dot_component_covariances(model, thm)

    return f"digraph G {{\n\n{global_style}\n\n{sm}\n{mm_part}\n{cov}\n}}"


def _dot_component_covariances(model: Any, theme: SeminrTheme) -> str:
    """Covariance subgraph: dashed bidirectional arcs for psi/theta off-diagonals."""
    from seminr.plotting._rformat import r_num

    std = model.estimation.std
    latents = model.estimation.par_table.latents
    observed = model.estimation.par_table.observed

    def edge(
        a: str, b: str, raw: float, multiplier: float, offset: float, pos_color: str, neg_color: str
    ) -> str:
        value = round(raw, theme.plot_rounding)
        penwidth = abs(value * multiplier) + offset
        color = neg_color if value < 0 else pos_color
        return (
            f'"{a}" -> {{"{b}"}}'
            f"[label = < {r_num(value)} >"
            f", penwidth = {r_num(penwidth)}"
            ", constraint = false"
            ", style = dashed"
            f", color = {color}]\n"
        )

    edges = ""
    for i in range(len(latents) - 1):
        for j in range(i + 1, len(latents)):
            raw = float(std.psi[i, j])
            if raw == 0 or raw != raw:  # skip structural zeros and NaN
                continue
            edges += edge(
                latents[i],
                latents[j],
                raw,
                theme.sm_edge_width_multiplier,
                theme.sm_edge_width_offset,
                theme.sm_edge_positive_color,
                theme.sm_edge_negative_color,
            )
    for i in range(len(observed) - 1):
        for j in range(i + 1, len(observed)):
            raw = float(std.theta[i, j])
            if raw == 0 or raw != raw:
                continue
            edges += edge(
                observed[i],
                observed[j],
                raw,
                theme.mm_edge_width_multiplier,
                theme.mm_edge_width_offset,
                theme.mm_edge_positive_color,
                theme.mm_edge_negative_color,
            )

    return (
        "// ---------------------\n"
        "// The covariances\n"
        "// ---------------------\n"
        "subgraph covariances {\n"
        "edge [\n"
        f"color = {theme.sm_edge_positive_color},\n"
        f"fontsize = {r_num(theme.sm_edge_label_fontsize)},\n"
        f"fontcolor = {theme.sm_edge_label_fontcolor},\n"
        f"fontname = {theme.plot_fontname},\n"
        "dir = both,\n"
        "arrowhead = normal,\n"
        "arrowtail = normal\n"
        "]\n"
        f"{edges}"
        "}"
    )
