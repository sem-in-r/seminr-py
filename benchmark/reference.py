"""Reference timings for the benchmark comparison columns.

Two external references are transcribed here, keyed by the scenario ``key`` used
in :mod:`benchmark.run`:

* ``SEMINR_REFERENCE`` -- seminr's own performance report medians (R 4.5.3 on an
  Apple M1 Pro), ``baseline`` = ``develop`` @ ``b9410fe`` (pre-optimization),
  ``optimized`` = the ``performance`` branch (PR #419, bit-identical outputs).
* ``SEMINR_TS_REFERENCE`` -- the completed TypeScript/Bun port's optimized medians
  (from the seminr-ts port's committed final-commit benchmark results, same
  scenarios/params).

These are *reference columns only* -- different runtimes (R over compiled BLAS,
Bun/JS JIT, CPython over NumPy/BLAS) on possibly different machines. Treat them
as order-of-magnitude context for seminr-py's own numbers, not a controlled
cross-runtime benchmark. Sub-10 ms rows are timer noise on every runtime.
"""

from __future__ import annotations

#: seminr medians (seconds), transcribed from its performance report.
#: ``baseline`` = develop @ b9410fe; ``optimized`` = performance branch (PR #419).
SEMINR_REFERENCE: dict[str, dict[str, float]] = {
    "estimate_composite": {"baseline": 0.007, "optimized": 0.006},
    "estimate_plsc": {"baseline": 0.009, "optimized": 0.007},
    "estimate_largeN": {"baseline": 0.025, "optimized": 0.018},
    "bootstrap": {"baseline": 2.989, "optimized": 1.436},
    "bootstrap_parallel": {"baseline": 1.625, "optimized": 0.929},
    "boot_summary": {"baseline": 0.028, "optimized": 0.024},
    "predict_kfold": {"baseline": 0.55, "optimized": 0.212},
    "predict_loocv": {"baseline": 12.351, "optimized": 4.258},
    "mga": {"baseline": 5.93, "optimized": 2.681},
    "bootstrap_interaction": {"baseline": 6.32, "optimized": 3.969},
}

#: seminr-ts (TypeScript/Bun) optimized medians (seconds), transcribed from the
#: seminr-ts port's committed benchmark results at its final commit.
SEMINR_TS_REFERENCE: dict[str, float] = {
    "estimate_composite": 0.005,
    "estimate_plsc": 0.004,
    "estimate_largeN": 0.022,
    "bootstrap": 0.647,
    "bootstrap_parallel": 0.388,
    "boot_summary": 0.006,
    "predict_kfold": 0.039,
    "predict_loocv": 1.135,
    "mga": 0.813,
    "bootstrap_interaction": 1.352,
}

SEMINR_ENV = {
    "machine": "Apple M1 Pro, 10 cores, 32 GB",
    "os": "macOS (Darwin 25.4.0)",
    "runtime": "R 4.5.3 (aarch64), R-bundled reference BLAS/LAPACK",
    "baseline_commit": "b9410fe (develop, seminr 2.5.0.9000)",
    "optimized_ref": "performance branch, PR #419",
}
