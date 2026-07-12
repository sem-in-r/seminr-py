# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-07-12

### Added

- **`corp_rep_data` dataset**: the corporate-reputation dataset (344×41,
  exported verbatim from R seminr 2.5.0.9000) now ships in the package,
  loadable via `seminr.datasets.load_corp_rep()` — the same way `mobi` is
  bundled. Added for the downstream **seminrExtras-py** port, which needs it
  for its corp_rep-family parity fixtures.

## [0.2.0] - 2026-07-11

The plotting layer: Graphviz-DOT path diagrams (string-identical to seminr's),
the theme system, HTMT and CBSEM/CFA diagrams, the matplotlib statistical plots,
and a rendered getting-started notebook.

### Added

- **Plotting layer** (port of seminr's `plot_dot.R` / `theme*.R` /
  `plot_htmt.R` / `plot_results.R`): `plot(model)` returning a `SeminrPlot`
  (inline Jupyter SVG, `.dot` source, `.save()` to svg/png/pdf/ps/webp/dot/gv),
  `save_plot()` with R's last-plot cache, and `dot_graph()` for
  specified/estimated/bootstrapped PLS models — the generated DOT is
  string-identical to R seminr's (verified against R-generated fixtures in
  `tests/fixtures/plots/`, including seminr's own committed testthat
  snapshots).
- **Theme system**: `seminr_theme_create()` (full ~60-option surface with R's
  validation), `seminr_theme_default/academic/smart/dark()`, and
  `seminr_theme_get/set()`.
- **HTMT plot**: `plot_htmt()` / `dot_graph_htmt()` discriminant-validity
  network for bootstrapped models (threshold coloring, `use_ci`,
  `omit_threshold_edges`).
- **CBSEM/CFA path diagrams**: net-new DOT design on the shared engine
  (standardized loadings and paths, R² on endogenous constructs, dashed
  bidirectional covariance arcs for latent and item-error covariances) — R
  seminr delegates these to semPlot, so there is no R-parity contract here.
- **Statistical plots** (matplotlib): `plot_scores`, `plot_reliability_table`,
  `plot_interaction` / `slope_analysis`, `plot_predict_error`.
- **`seminr[plot]` extra**: `pygraphviz` (bundled-Graphviz wheels) +
  `matplotlib`. Rendering falls back to a system `dot` executable; the DOT
  source never requires a renderer.
- **Getting-started notebook** (`notebooks/getting-started.ipynb`): a rendered
  end-to-end PLS walkthrough on the ECSI `mobi` dataset (specify → estimate →
  inspect → plot, plus bootstrapping and HTMT), with a `notebooks` dependency
  group for authoring/executing it.

## [0.1.0] - 2026-07-08

First public release: a functionally complete Python port of the
[seminr](https://github.com/sem-in-r/seminr) R package (the full non-plotting
surface), numerically verified against R-generated golden fixtures on the
bundled `mobi`/ECSI dataset.

### Added

- **Specification DSL** — `constructs`, `composite` / `reflective`,
  `higher_composite` / `higher_reflective`, `multi_items` / `single_item`,
  `relationships` / `paths`; weight markers (`correlation_weights`,
  `regression_weights`, `unit_weights`, `mode_A`, `mode_B`, `mode_plsc`); all
  three interaction methods (`interaction_term` / `quadratic_term` via
  `product_indicator`, `orthogonal`, `two_stage`); `associations` / `item_errors`;
  `as_reflective`; `specify_model` / `extract_models`; and
  `csem2seminr` / `lavaan2seminr` lavaan-syntax import.
- **PLS-SEM estimation** — `estimate_pls` (path-weighting and factorial schemes,
  mode A/B/unit weights, PLSc for reflective constructs, two-stage higher-order
  constructs, interactions, missing-data handling), and `rerun`.
- **Bootstrapping** — `bootstrap_model` with t-values, percentile CIs, and
  `total_effects`; mediation helpers `specific_effect_significance` and
  `total_indirect_ci`; `boot_paths_df`.
- **Assessment** — polymorphic `summarize()` for every model kind; reliability
  (Cronbach's alpha, rho_A, rhoC, AVE), validity (HTMT, Fornell-Larcker,
  cross-loadings, item and antecedent VIFs), f², AIC/BIC with Akaike weights,
  and descriptives.
- **Prediction** — `predict_pls` (k-fold / LOOCV, DA and EA techniques, LM
  benchmark) and direct `predict`.
- **Multi-group analysis** — `estimate_pls_mga` with the Henseler PLS-MGA
  p-value.
- **CBSEM / CFA** — `estimate_cbsem` / `estimate_cfa`, a from-scratch ML/MLR
  estimator matching `lavaan::sem`/`cfa(std.lv=TRUE)` (lavaan 0.6-21): LISREL
  model, analytic gradient, ~21 fit measures, expected-information and
  Huber-White robust standard errors, the Yuan-Bentler-Mplus scaled test, and
  ten Berge factor scores. Supports CBSEM interactions and higher-order
  constructs.
- **Parallelism** — opt-in `cores=` argument on `bootstrap_model`, `predict_pls`,
  and `estimate_pls_mga` (process-pool fan-out; results bit-identical to the
  sequential path).
- **Data** — the `mobi` (ECSI) dataset bundled and loadable via
  `seminr.datasets.load_mobi`.
- Runnable demo scripts under `demos/` and a benchmark harness under `benchmark/`.

### Notes

- Runtime dependencies are NumPy and SciPy only; pandas is an optional extra
  (`seminr[pandas]`) used for duck-typed DataFrame input and `.to_dataframe()`.
- The default bootstrap resampler is deterministic within Python for a given
  `seed` but is **not** identical to seminr's R Mersenne-Twister resampling;
  inject `indices=` for exact parity with a specific R run.
- Out of scope (mirrors the sibling TypeScript port): the plotting/presentation
  layer, FIML/missing-data for CBSEM, and means/intercepts.

[Unreleased]: https://github.com/sem-in-r/seminr-py/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/sem-in-r/seminr-py/releases/tag/v0.1.0
