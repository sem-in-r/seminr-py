#!/usr/bin/env python
"""seminr-py performance benchmark -- mirrors seminr's ``bench/benchmark.R`` and
the seminr-ts ``benchmark/run.ts`` scenario-for-scenario, so the Python port's
wall-clock lands directly beside seminr's R baselines and the TypeScript port's
optimized medians.

    uv run python benchmark/run.py                 # default params (match seminr)
    uv run python benchmark/run.py --nboot 500     # heavier bootstrap
    uv run python benchmark/run.py --reps 10
    uv run python benchmark/run.py --core-only     # skip the long/large scenarios
    uv run python benchmark/run.py --no-json       # print table only

Flags (defaults chosen to match seminr's report):
    --reps N     timing repetitions for fast ops   (default 5)
    --nboot N    bootstrap replications             (default 200)
    --folds N    k-fold CV folds                    (default 10)
    --largeN N   synthetic large-N row count        (default 2000)
    --warmup N   untimed warmup runs per op         (default 1)
    --cores N    worker count for the parallel row  (default 2)
    --core-only  run only the fast/core scenarios
    --no-json    skip writing the results JSON

Outputs:
    benchmark/results/seminr-py-<host>-<stamp>.json   raw medians (git-ignored)

This is a dev harness. It measures only wall-clock medians -- it does NOT assert
parity (the golden-fixture test suite is the correctness contract, and
``benchmark/equivalence.py`` is the tolerance-0 refactor-safety contract).

The reference columns (``sr-base``/``sr-opt`` = seminr develop/performance,
``ts-ref`` = the TypeScript port) come from :mod:`benchmark.reference`. They are
different runtimes on possibly different machines -- order-of-magnitude context,
not a controlled cross-runtime benchmark. Sub-10 ms rows are timer noise.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

# Allow ``python benchmark/run.py`` from the repo root without an install:
# repo root (for the ``benchmark`` namespace package) + ``src`` (for ``seminr``).
_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

from benchmark.models import (  # noqa: E402
    cuex1_below_8,
    interaction_mm,
    interaction_sm,
    make_large_n,
    mobi_data,
    mobi_mm,
    mobi_mm_plsc,
    mobi_sm,
)
from benchmark.reference import (  # noqa: E402
    SEMINR_ENV,
    SEMINR_REFERENCE,
    SEMINR_TS_REFERENCE,
)

from seminr import bootstrap_model, estimate_pls, estimate_pls_mga, predict_pls  # noqa: E402
from seminr.bootstrap.summarize import summarize_pls_boot  # noqa: E402


@dataclass
class Opts:
    reps: int = 5
    nboot: int = 200
    folds: int = 10
    large_n: int = 2000
    warmup: int = 1
    cores: int = 2
    core_only: bool = False
    json: bool = True


@dataclass
class Result:
    key: str
    label: str
    scenario: str
    median: float
    min: float
    max: float
    reps: int


def parse_args(argv: list[str]) -> Opts:
    p = argparse.ArgumentParser(description="seminr-py performance benchmark")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--nboot", type=int, default=200)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--largeN", dest="large_n", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--core-only", dest="core_only", action="store_true")
    p.add_argument("--no-json", dest="json", action="store_false")
    ns = p.parse_args(argv)
    return Opts(
        reps=ns.reps,
        nboot=ns.nboot,
        folds=ns.folds,
        large_n=ns.large_n,
        warmup=ns.warmup,
        cores=ns.cores,
        core_only=ns.core_only,
        json=ns.json,
    )


def bench(
    key: str,
    label: str,
    scenario: str,
    fn: Callable[[], object],
    *,
    warmup: int,
    reps: int,
) -> Result:
    """Median-of-``reps`` wall-clock timing with untimed warmup.

    GC is disabled inside each timed region (and a full collection forced before
    it) so a stray collection cannot land inside one sample and skew the median.
    ``time.perf_counter`` is the monotonic high-resolution clock.
    """
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(reps):
        gc.collect()
        gc.disable()
        try:
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        finally:
            gc.enable()
    med = median(times)
    print(
        f"  {label:<46} median = {med:>8.3f} s  (range {min(times):.3f}-{max(times):.3f}, n={reps})"
    )
    return Result(key, label, scenario, med, min(times), max(times), reps)


def run(opts: Opts) -> list[Result]:
    mobi = mobi_data()
    mm = mobi_mm()
    sm = mobi_sm()
    mm_plsc = mobi_mm_plsc()
    int_mm = interaction_mm()
    int_sm = interaction_sm()

    # Pre-estimated models reused across the bootstrap/predict/mga scenarios.
    mobi_pls = estimate_pls(mobi, mm, sm)
    mobi_pls_int = estimate_pls(mobi, int_mm, int_sm)
    condition = cuex1_below_8(mobi)
    boot_pls = bootstrap_model(mobi_pls, opts.nboot, seed=42)

    results: list[Result] = []

    results.append(
        bench(
            "estimate_composite",
            "estimate_pls [composite]",
            "mobi ECSI, 250 obs",
            lambda: estimate_pls(mobi, mm, sm),
            warmup=opts.warmup,
            reps=opts.reps,
        )
    )
    results.append(
        bench(
            "estimate_plsc",
            "estimate_pls [PLSc/reflective]",
            "mobi ECSI",
            lambda: estimate_pls(mobi, mm_plsc, sm),
            warmup=opts.warmup,
            reps=opts.reps,
        )
    )
    results.append(
        bench(
            "bootstrap",
            f"bootstrap_model [nboot={opts.nboot}]",
            f"nboot {opts.nboot}, seq, seed 42",
            lambda: bootstrap_model(mobi_pls, opts.nboot, seed=42),
            warmup=opts.warmup,
            reps=opts.reps,
        )
    )
    results.append(
        bench(
            "boot_summary",
            "summarize_pls_boot(boot)",
            f"nboot {opts.nboot}",
            lambda: summarize_pls_boot(boot_pls),
            warmup=opts.warmup,
            reps=opts.reps,
        )
    )
    results.append(
        bench(
            "predict_kfold",
            f"predict_pls [{opts.folds}-fold]",
            f"{opts.folds}-fold CV, seed 42",
            lambda: predict_pls(mobi_pls, no_folds=opts.folds, seed=42),
            warmup=opts.warmup,
            reps=min(opts.reps, 3),
        )
    )

    if not opts.core_only:
        mobi_large = make_large_n(opts.large_n)
        results.append(
            bench(
                "estimate_largeN",
                f"estimate_pls [composite, N={opts.large_n}]",
                f"synthetic {opts.large_n} obs",
                lambda: estimate_pls(mobi_large, mm, sm),
                warmup=opts.warmup,
                reps=opts.reps,
            )
        )
        results.append(
            bench(
                "bootstrap_parallel",
                f"bootstrap_model [nboot={opts.nboot}, cores={opts.cores}]",
                f"nboot {opts.nboot}, {opts.cores} cores",
                lambda: bootstrap_model(mobi_pls, opts.nboot, seed=42, cores=opts.cores),
                warmup=opts.warmup,
                reps=min(opts.reps, 3),
            )
        )
        results.append(
            bench(
                "predict_loocv",
                "predict_pls [LOOCV]",
                "250 folds (default)",
                lambda: predict_pls(mobi_pls, seed=42),
                warmup=0,
                reps=1,
            )
        )
        results.append(
            bench(
                "mga",
                f"estimate_pls_mga [nboot={opts.nboot}]",
                f"nboot {opts.nboot}/group",
                lambda: estimate_pls_mga(mobi_pls, condition, nboot=opts.nboot, seed=42),
                warmup=0,
                reps=1,
            )
        )
        results.append(
            bench(
                "bootstrap_interaction",
                f"bootstrap_model [interaction, nboot={opts.nboot}]",
                f"orthogonal, nboot {opts.nboot}",
                lambda: bootstrap_model(mobi_pls_int, opts.nboot, seed=42),
                warmup=opts.warmup,
                reps=min(opts.reps, 3),
            )
        )

    return results


def print_comparison(results: list[Result]) -> None:
    import numpy as np

    print("\n" + "=" * 78)
    print("COMPARISON (median seconds; ratio = seminr baseline / seminr-py)")
    print("=" * 78)
    header = f"  {'Scenario':<24}{'sem-py':>9}{'sr-base':>9}{'sr-opt':>9}{'ts-ref':>9}  vs sr-base"
    print(header)
    print("-" * 78)
    for r in results:
        ref = SEMINR_REFERENCE.get(r.key)
        ts_ref = SEMINR_TS_REFERENCE.get(r.key)
        base = ref["baseline"] if ref else float("nan")
        opt = ref["optimized"] if ref else float("nan")
        ratio = base / r.median if ref and r.median > 0 else float("nan")
        tag = f"x{ratio:.2f} {'faster' if ratio >= 1 else 'slower'}" if np.isfinite(ratio) else "-"
        print(
            f"  {r.key:<24}{r.median:>9.3f}{base:>9.3f}"
            f"{opt:>9.3f}{(ts_ref if ts_ref is not None else float('nan')):>9.3f}  {tag}"
        )
    print(
        "\n  sem-py = this run | sr-base/sr-opt = seminr develop/performance"
        " | ts-ref = TS port (all reference)"
    )


def write_json(opts: Opts, results: list[Result]) -> Path:
    host = socket.gethostname().split(".")[0]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seminr-py-{host}-{stamp}.json"
    payload = {
        "env": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": f"{platform.system()}/{platform.machine()}",
            "host": host,
            "timestamp": stamp,
        },
        "opts": asdict(opts),
        "seminr_env": SEMINR_ENV,
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


def main(argv: list[str]) -> int:
    opts = parse_args(argv)
    print("=" * 78)
    print("seminr-py Performance Benchmark")
    print("=" * 78)
    print(f"  Runtime:    {platform.python_implementation()} {platform.python_version()}")
    print(f"  Platform:   {platform.system()}/{platform.machine()}")
    print(f"  Reps:       {opts.reps} (long ops fewer)   Warmup: {opts.warmup}")
    print(
        f"  Bootstrap:  {opts.nboot}    CV folds: {opts.folds}    "
        f"Large N: {opts.large_n}    Cores: {opts.cores}"
    )
    print("-" * 78 + "\n")

    results = run(opts)
    print_comparison(results)

    if opts.json:
        out_path = write_json(opts, results)
        print(f"\nRaw results -> {out_path.relative_to(Path.cwd())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
