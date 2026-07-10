# Fixture provenance

These golden fixtures and the `mobi` dataset were **copied verbatim** on
2026-07-06 from the sibling seminr-ts repository (the completed TypeScript port):

- Source: `../seminr-ts/tests/fixtures/`
- seminr-ts commit at copy time: `14a22f298ed1d5e194ae07d89624c69a78d77c3d`

The fixtures are not regenerated here. They are the shared test contract for
both ports and are committed as-is. The R generator scripts that produced them
live in [`../../scripts/`](../../scripts) (`generate-fixtures.R`,
`generate-cbsem-fixtures.R`), also copied verbatim from seminr-ts.

## Upstream generation pins

Per `expected/META.json` and `expected/META-cbsem.json`, the fixtures were
generated against:

- **seminr** 2.5.0.9000 @ `b9410fe9155c373fd19891c4a880fc638cba7ab3`
- **R** 4.5.3 (2026-03-11)
- **lavaan** 0.6-21 (CBSEM fixtures only)

CBSEM fixtures were generated forwarding `optim.method="BFGS"`,
`control=list(reltol=1e-15, maxit=1e5)` through seminr's `...` — the ridge
polish that lavaan's default nlminb does not reach. If these fixtures are ever
regenerated, that override is mandatory (see the plan's CBSEM tolerance notes).

## Inventory

- `data/mobi.csv` — the canonical 250×24 ECSI mobile-phone dataset.
- `expected/*.json` — 40 files: PLS models M1–M12 (+ M6b bootstrap ECSI,
  M7 evaluation suite, M8 prediction), CBSEM/CFA C1–C6, R resample-index
  matrices (`boot_indices*.json`, `mga_indices.json`), and the two META files.
- `plots/*.dot` + `plots/META-plots.json` — DOT-string golden fixtures for the
  plotting layer, generated in this repo on 2026-07-10 by
  [`../../scripts/generate-plot-fixtures.R`](../../scripts/generate-plot-fixtures.R)
  against the same pinned seminr checkout (2.5.0.9000 @ `b9410fe`, R 4.5.3).
  Exact string parity is the test contract (plan Q5). The four
  `estimated_*` cases that duplicate seminr's committed testthat snapshots
  (`tests/testthat/_snaps/plot-dot-snapshots.md`) are asserted byte-identical
  to the snapshot bodies by the generator script. Boot/HTMT cases use the M6
  bootstrap configuration (M1, nboot=200, seed=123, cores=1), so the Python
  side reproduces the numbers by injecting `boot_indices.json` resamples.

Matrices serialize row-major as `{rows, cols, values}`. `jsonlite`'s
`auto_unbox` collapses length-1 vectors to scalars, so single-row / single-column
matrices need re-boxing on load (handled by the fixture loader). R `NA` appears
as the string `"NA"` or JSON `null` and maps to `NaN`. R resample-index matrices
are 1-based and are converted to 0-based on load.
