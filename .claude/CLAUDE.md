# seminr-py

Python implementation of SEM (Structural Equation Modeling) estimation — PLS-SEM and covariance-based SEM (CBSEM/CFA) — ported from the [seminr](https://github.com/sem-in-r/seminr) R package (sibling repo at `../seminr/`), in the same vein as the completed TypeScript port `../seminr-ts/`.

## Project Status

**Complete and released — `seminr` 0.1.0 is published on PyPI (2026-07-08).** The full in-scope surface is implemented, fixture-verified, and shipped. The port plan `.claude/plans/PLAN.port-seminr.md` (referenced from `CLAUDE.local.md`) is now **closed** and retained as the historical record — read it for context, but there is no open work tracked there. Deferred work and known gaps live in `.claude/FUTURE.md` — check it before proposing new scope, and update it when deferring or shipping an item. Releases go out via a `v*` tag → `.github/workflows/release.yml` (OIDC trusted publishing); bump `__version__` in `src/seminr/__init__.py` and add a `CHANGELOG.md` entry first.

## Scope (planned)

Full non-plotting seminr surface: specification DSL (constructs, composite/reflective, higher-order, interactions ×3 methods, associations, lavaan-syntax import), PLS estimation (simplePLS, PLSc, rerun), bootstrapping (+ mediation helpers), the PLS evaluation suite (reliability/validity/effects/descriptives, summaries), PLSpredict, PLS-MGA, and a from-scratch CBSEM/CFA ML+MLR estimator with lavaan parity (fit measures, robust SEs, ten Berge scores). Out of scope: plotting/presentation layer, FIML/missing data for CBSEM. See the plan's Scope section for the authoritative list.

## Reference implementations

- `../seminr/R/` — authoritative R source for behavior (pin: seminr 2.5.0.9000 @ b9410fe). Key files: `estimate_simplePLS.R`, `estimate_pls.R`, `estimate_bootstrap.R`, `specify_constructs.R`, `specify_interactions.R`, `feature_higher_order.R`, `feature_plspredict.R`; for CBSEM: `estimate_cbsem.R`, `lavaan_syntax.R`, `compute_ten_berge.R`.
- `../seminr-ts/src/` — completed TypeScript port; the architecture and algorithm template for this port. Its plans in `../seminr-ts/.claude/plans/` carry the full algorithm digests (required reading per phase — see this repo's plan).

## Downstream dependents

- `../seminrExtras-py/` — Python port of seminrExtras (CVPAT, PCM, IPMA, NCA, …), built on this package as its estimation engine. It consumes the public API and bundled datasets (e.g. `load_corp_rep`), so weigh its needs when changing public surface, and re-release (patch bump) when it needs a newly bundled dataset or fix.

Numerical parity with seminr on the bundled `mobi` dataset is the acceptance bar — golden fixtures (copied from seminr-ts, R-generated) live in `tests/fixtures/`; tolerances are tiered per the plan.

## Development

- TDD is mandatory: write failing tests before implementation (red → green). See the plan's task ordering.
- Toolchain: uv exclusively (`uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run mypy src`). Python ≥ 3.11, src layout, hatchling backend, `py.typed`. Runtime deps are NumPy + SciPy only; pandas is an optional extra (duck-typed input).
- All R-convention numerics (ddof, quantile type, named matrices) go through `src/seminr/math/` — never call `np.std`/`np.cov` etc. directly elsewhere.
- Keep the public API named exactly like seminr's R API (`constructs()`, `composite()`, `estimate_pls()`, `bootstrap_model()`, …) — R's snake_case is already idiomatic Python.

## Conventions

- Plans live in `.claude/plans/` (gitignored, synced across machines via Sideways).
- No AI coauthor references in commits, PRs, or issues.
