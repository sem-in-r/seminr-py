# Deferred work and known gaps

> Consolidated list of items deliberately deferred from the port plan (`.claude/plans/PLAN.port-seminr.md`). Check before proposing new scope; update when deferring or shipping an item. Mirrors the structure of `../seminr-ts/.claude/FUTURE.md`.

## Out of scope for the port (decided up front, plan Q13 + Scope)

- ~~Plotting/presentation layer~~ — **SHIPPED** (branch `plot`, `.claude/plans/PLAN.plot.md`): `dot_graph*` engine + themes, `plot()`/`save_plot()`, `plot_htmt`, CBSEM/CFA diagrams (net-new design), and the matplotlib statistical plots, string-parity-verified against R fixtures. Still deferred from that plan: **console print formatters** (report_summary.R pretty-printing), **`browse_plot()`** (edotor.net launcher) and **`get_theme_doc()`** (Rd scraper) — both R/RStudio-specific — plus any interactive/HTML widget layer (DiagrammeR-equivalent). `plot.randomizedweights` is accepted but ignored (no layout-jitter RNG parity claim; seminr default is FALSE). `save_plot(width=, height=)` maps to Graphviz `size` at 96 dpi rather than rsvg pixel rasterization.
- **CBSEM follow-ups** (also absent from seminr-ts): FIML/missing data, means/intercepts, parameter bounds/constraints DSL, multi-group SEM, `higher_composite` under CBSEM (unsupported in seminr itself).
- **R-bit-identical default RNG** — default resampler is NumPy PCG64; exact parity is via injected R index fixtures only.

## Deliberate exclusions from the seminr surface (Slice 18.2, mirroring seminr-ts FUTURE.md)

These are seminr-exported (or seminr-internal) behaviors intentionally NOT ported. They are non-gaps: each is either a plotting-layer helper, a no-op argument, or a documented numeric deviation.

- **`predict_pls`'s `reps` argument** — re-runs cross-validation on the same fold assignment (there is no RNG inside `prediction_matrices`), so it only averages identical matrices. Not ported; `predict_pls` has no `reps` parameter.
- **`is_only_endogenous`** — NAMESPACE-exported by seminr but defined in `plot_dot.R` against the dot-graph coding; now implemented inside the plotting engine (`seminr.plotting._dot_engine.is_only_endogenous`) but not re-exported at the top level.
- **`compute_itcriteria_weights` NaN handling (deviation, shipped)** — seminr's implementation is NA-poisoned: its `min()` over the IT criteria is unguarded (`na.rm` only shields the sum), so a single NA criterion collapses the Akaike weights to NA. This port (like seminr-ts) skips NaNs in both the `min` and the sum, honoring the `na.rm` intent. `compute_itcriteria_weights` IS exported; only the NaN-edge numerics deviate — documented at the source.
- **`csem2seminr`/`lavaan2seminr` parser depth** — the shipped minimal parser (`specify/import_lavaan_syntax.py`) covers `=~`/`<~`/`~` and rejects parameter constraints/labels (as seminr's experimental `lavaanify`-backed importer effectively does), silently dropping `~~` covariance statements. Extend only if users bring richer lavaan syntax.
- **`construct_name` (singular)** — seminr exports a singular `construct_name` alongside `construct_names`; seminr-ts did not port it and this port follows suit (the plural `construct_names` covers the need). Revisit only if a demo/consumer needs the scalar form.
- **`estimate_lavaan_ten_berge`** — seminr exports a standalone ten-Berge entry point; the equivalent scoring is already computed inside `estimate_cfa`/`estimate_cbsem` (`cbsem/ten_berge.py`) and surfaced on the model records, so the free function was not separately exposed (matches seminr-ts).

## Deferred deliverables

- **`corp_rep_data2` / `influencer_data` datasets** — not bundled (Slice 20 / Q14). `mobi` and, since 2026-07-11, `corp_rep_data` ship in the package (`seminr.datasets.load_mobi` / `load_corp_rep` — the latter added for the seminrExtras-py port, its plan Slice 1.3). Add the rest the same way (CSV under `src/seminr/datasets/` + a loader) if a future demo or user workflow calls for them — the seminrExtras-py primer-chapter demos (its plan Q6) are the likely trigger.
- **ECSI Jupyter notebook** — deferred (Slice 20.3, decide-with-user). Not added to avoid a notebook/nbconvert dependency in the test path; the 8 runnable demo scripts cover the same workflows.

## Open questions (tracked in the plan)

- ~~Q14: bundle `corp_rep_data`/`influencer_data` CSVs~~ — **Resolved (Slice 20):** only `mobi` bundled; others deferred (see above). **Amended 2026-07-11:** `corp_rep_data` now bundled for the seminrExtras-py port; `corp_rep_data2`/`influencer_data` still deferred.
- Q15: PyPI release timing (after Phase 1 vs after Phase 4) — **pending user decision** (Slice 21 held for explicit go).
