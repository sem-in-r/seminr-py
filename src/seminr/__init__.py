"""seminr: a Python port of the seminr R package (PLS-SEM and CBSEM/CFA).

This package reimplements the non-plotting surface of the seminr R package,
targeting numerical parity with R-generated golden fixtures. The public API
mirrors seminr's R names (already snake_case).

The port is under active construction, one vertical slice at a time; see
``PLAN.port-seminr.md`` for the current state.
"""

# Bootstrapping: bootstrap_model + the BootModel record + total_effects helper,
# plus the mediation helpers and the replication-by-path draw matrix.
from seminr.bootstrap import (
    BootModel,
    bootstrap_model,
    total_effects,
)
from seminr.bootstrap.mediation import (
    specific_effect_significance,
    total_indirect_ci,
)
from seminr.bootstrap.summarize import boot_paths_df

# Covariance-based SEM (CBSEM/CFA): the specification extensions
# (associations/item_errors residual covariances, as_reflective/higher_reflective)
# and the ML estimator entry points estimate_cfa/estimate_cbsem (+ their model
# records). Imported from submodules for the same reason as the interaction
# builders (they depend on `estimate`, already loaded above).
from seminr.cbsem.estimate_cbsem import CbsemModel, estimate_cbsem
from seminr.cbsem.estimate_cfa import CfaModel, estimate_cfa

# Estimation: estimate_pls + the PlsModel record, the missing-data strategies
# (mean_replacement/na_omit), the inner-weighting schemes, and rerun (faithful
# re-estimation with selective overrides).
from seminr.estimate import (
    PlsModel,
    estimate_pls,
    mean_replacement,
    na_omit,
    path_factorial,
    path_weighting,
)
from seminr.estimate.rerun import rerun

# Evaluation suite (assessment metrics behind summary.seminr_model).
from seminr.evaluate import (
    compute_itcriteria_weights,
    cronbachs_alpha,
    cross_loadings,
    descriptives,
    f_squared,
    fl_criteria_table,
    htmt,
    it_criteria,
    item_vifs,
    model_fsquares,
    pls_antecedent_vifs,
    reliability_table,
    report_paths,
    rho_A,
    rhoC_AVE,
    total_indirect_effects,
)
from seminr.evaluate.summarize_pls import report_missing

# PLS-MGA: multi-group analysis (Henseler path-difference p-values).
from seminr.mga import PlsMgaPath, estimate_pls_mga

# Model-traversal accessors (seminr's exported helpers-model.R / helpers-mmMatrix.R
# functions), operating on estimated models or (all_non_interactions) a measurement
# model. Imported from the submodule rather than the model package aggregate:
# construct_names reaches into the evaluation suite lazily.
from seminr.model.helpers import (
    all_composites,
    all_factors,
    all_non_interactions,
    construct_items,
    construct_mode,
    construct_names,
    construct_type,
)

# Plotting layer: DOT path diagrams (plot/dot_graph/save_plot), HTMT network
# plots, and the theme system. The subpackage is named ``plotting`` (as sympy
# does) so the R-style ``plot()`` function can live at the top level without
# shadowing it.
from seminr.plotting import (
    SeminrPlot,
    SeminrTheme,
    dot_graph,
    dot_graph_htmt,
    last_seminr_plot,
    plot,
    plot_htmt,
    plot_interaction,
    plot_predict_error,
    plot_reliability_table,
    plot_scores,
    save_plot,
    seminr_theme_academic,
    seminr_theme_create,
    seminr_theme_dark,
    seminr_theme_default,
    seminr_theme_get,
    seminr_theme_set,
    seminr_theme_smart,
    slope_analysis,
)

# PLSpredict: cross-validated + direct out-of-sample prediction, DA/EA techniques.
from seminr.predict import (
    PlsPrediction,
    PredictedModel,
    predict,
    predict_DA,
    predict_EA,
    predict_pls,
)

# Specification DSL: measurement model (composite/reflective/higher_composite +
# multi_items/single_item), structural model (relationships/paths), and the
# weight markers (mode_A/mode_B/mode_plsc + their correlation/regression aliases).
from seminr.specify import (
    composite,
    constructs,
    correlation_weights,
    higher_composite,
    mode_A,
    mode_B,
    mode_plsc,
    multi_items,
    paths,
    reflective,
    regression_weights,
    relationships,
    single_item,
    unit_weights,
)
from seminr.specify.associations import associations, item_errors
from seminr.specify.import_lavaan_syntax import csem2seminr, lavaan2seminr

# Interaction builders are imported from the submodule rather than the specify
# package aggregate: they depend on `estimate`, so re-exporting them from
# `specify/__init__` would create a specify<->estimate import cycle. By the time
# this line runs, `estimate` is already loaded (via the bootstrap import above).
from seminr.specify.interactions import (
    interaction_term,
    orthogonal,
    product_indicator,
    quadratic_term,
    two_stage,
)
from seminr.specify.reflective import as_reflective, higher_reflective
from seminr.specify.specify_model import (
    SpecifiedModel,
    is_specified_model,
    specify_model,
)

# Polymorphic summary dispatch (pls/boot/predict/cfa/cbsem). Imported last: it
# pulls in the evaluation suite and the CBSEM summaries, which reach back into
# bootstrap (total_effects) and estimate -- both fully loaded by this point.
from seminr.summarize import summarize

__version__ = "0.2.0"

# The public Phase-1 surface. Grouped, commented import blocks above document
# each cluster (estimated-model records, estimation/bootstrap, the measurement-,
# interaction-, and structural-model DSLs, weight markers, and estimation
# settings); __all__ stays a flat sorted list per the linter's convention.
__all__ = [
    "BootModel",
    "CbsemModel",
    "CfaModel",
    "PlsMgaPath",
    "PlsModel",
    "PlsPrediction",
    "PredictedModel",
    "SeminrPlot",
    "SeminrTheme",
    "SpecifiedModel",
    "__version__",
    "all_composites",
    "all_factors",
    "all_non_interactions",
    "as_reflective",
    "associations",
    "boot_paths_df",
    "bootstrap_model",
    "composite",
    "compute_itcriteria_weights",
    "construct_items",
    "construct_mode",
    "construct_names",
    "construct_type",
    "constructs",
    "correlation_weights",
    "cronbachs_alpha",
    "cross_loadings",
    "csem2seminr",
    "descriptives",
    "dot_graph",
    "dot_graph_htmt",
    "estimate_cbsem",
    "estimate_cfa",
    "estimate_pls",
    "estimate_pls_mga",
    "f_squared",
    "fl_criteria_table",
    "higher_composite",
    "higher_reflective",
    "htmt",
    "interaction_term",
    "is_specified_model",
    "it_criteria",
    "item_errors",
    "item_vifs",
    "last_seminr_plot",
    "lavaan2seminr",
    "mean_replacement",
    "mode_A",
    "mode_B",
    "mode_plsc",
    "model_fsquares",
    "multi_items",
    "na_omit",
    "orthogonal",
    "path_factorial",
    "path_weighting",
    "paths",
    "plot",
    "plot_htmt",
    "plot_interaction",
    "plot_predict_error",
    "plot_reliability_table",
    "plot_scores",
    "pls_antecedent_vifs",
    "predict",
    "predict_DA",
    "predict_EA",
    "predict_pls",
    "product_indicator",
    "quadratic_term",
    "reflective",
    "regression_weights",
    "relationships",
    "reliability_table",
    "report_missing",
    "report_paths",
    "rerun",
    "rhoC_AVE",
    "rho_A",
    "save_plot",
    "seminr_theme_academic",
    "seminr_theme_create",
    "seminr_theme_dark",
    "seminr_theme_default",
    "seminr_theme_get",
    "seminr_theme_set",
    "seminr_theme_smart",
    "single_item",
    "slope_analysis",
    "specific_effect_significance",
    "specify_model",
    "summarize",
    "total_effects",
    "total_indirect_ci",
    "total_indirect_effects",
    "two_stage",
    "unit_weights",
]
