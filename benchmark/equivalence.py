#!/usr/bin/env python
"""Bit-identical equivalence guard for the performance pass -- the Python analog
of seminr's ``bench/equivalence.R`` and seminr-ts' ``benchmark/equivalence.ts``.

Runs every heavy PLS routine over the mobi/ECSI models with fixed seeds/indices,
serializes all numeric outputs, and compares them against a captured baseline at
**tolerance 0** (every bit must match).

    uv run python benchmark/equivalence.py --capture   # write the baseline
    uv run python benchmark/equivalence.py             # compare current code vs baseline

The baseline (``benchmark/equivalence-baseline.json``, git-ignored, machine
independent -- pure fp arithmetic) is captured before any optimization and kept
for the life of the pass. Any optimization that changes a single bit of any
output fails the compare -- that is the safety net that lets us reject
fp-order-changing "optimizations" (plan pitfall 15, seminr-ts Q1).

R parity remains the job of the golden-fixture test suite (``uv run pytest``);
this guards refactor safety only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# Allow ``python benchmark/equivalence.py`` from the repo root without an install:
# repo root (for the ``benchmark`` namespace package) + ``src`` (for ``seminr``).
_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

from benchmark.models import (  # noqa: E402
    cuex1_below_8,
    hoc_mm,
    hoc_sm,
    interaction_mm,
    interaction_sm,
    mobi_data,
    mobi_mm,
    mobi_mm_mode_b,
    mobi_mm_plsc,
    mobi_sm,
)

from seminr import (  # noqa: E402
    bootstrap_model,
    estimate_pls,
    estimate_pls_mga,
    predict,
    predict_pls,
    product_indicator,
    summarize,
    two_stage,
)
from seminr.bootstrap import boot_percentile_cis  # noqa: E402
from seminr.bootstrap.summarize import summarize_pls_boot  # noqa: E402
from seminr.estimate.data import Dataset  # noqa: E402
from seminr.math.named_matrix import NamedMatrix  # noqa: E402

BASELINE_PATH = Path(__file__).resolve().parent / "equivalence-baseline.json"
NAN_SENTINEL = "__NaN__"


# ---------------------------------------------------------------------------
# Serialization: plain-data views, NaN preserved via sentinel, bit-exact floats
# ---------------------------------------------------------------------------
def nm(m: NamedMatrix) -> dict[str, Any]:
    """A plain-data view of a named matrix (row/col names + raw values)."""
    return {"rows": list(m.rows), "cols": list(m.cols), "values": m.values.tolist()}


def _normalize(obj: Any) -> Any:
    """Recursively convert to JSON-safe plain data with a NaN sentinel.

    Floats are kept as Python floats (``json`` round-trips float64 losslessly via
    ``repr``), so the compare is bit-exact; NaN becomes a sentinel string because
    JSON has no NaN and ``NaN != NaN`` would spuriously fail every compare.
    """
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return NAN_SENTINEL if math.isnan(f) else f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _normalize(obj.tolist())
    return obj


def model_payload(model: Any) -> dict[str, Any]:
    payload = {
        "iterations": model.iterations,
        "weight_diff": model.weight_diff,
        "path_coef": nm(model.path_coef),
        "outer_loadings": nm(model.outer_loadings),
        "outer_weights": nm(model.outer_weights),
        "r_squared": nm(model.r_squared),
        "construct_scores": nm(model.construct_scores),
    }
    if model.first_stage_model is not None:
        payload["first_stage"] = {
            "path_coef": nm(model.first_stage_model.path_coef),
            "outer_weights": nm(model.first_stage_model.outer_weights),
            "iterations": model.first_stage_model.iterations,
        }
    return payload


def summary_payload(model: Any) -> dict[str, Any]:
    s = summarize(model)
    return {
        "iterations": s.iterations,
        "paths": nm(s.paths),
        "total_effects": nm(s.total_effects),
        "total_indirect_effects": nm(s.total_indirect_effects),
        "loadings": nm(s.loadings),
        "weights": nm(s.weights),
        "reliability": nm(s.reliability),
        "f_square": nm(s.f_square),
        "it_criteria": nm(s.it_criteria),
        "htmt": nm(s.validity.htmt),
        "fl_criteria": nm(s.validity.fl_criteria),
        "cross_loadings": nm(s.validity.cross_loadings),
    }


def boot_payload(boot: Any) -> dict[str, Any]:
    return {
        "boots": boot.boots,
        "fails": boot.fails,
        "seed": boot.seed,
        "paths_descriptives": nm(boot.paths_descriptives),
        "loadings_descriptives": nm(boot.loadings_descriptives),
        "weights_descriptives": nm(boot.weights_descriptives),
        "htmt_descriptives": nm(boot.htmt_descriptives),
        "total_paths_descriptives": nm(boot.total_paths_descriptives),
    }


def mga_payload(rows: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "source": r.source,
            "target": r.target,
            "estimate": r.estimate,
            "group1_beta": r.group1_beta,
            "group2_beta": r.group2_beta,
            "diff": r.diff,
            "group1_beta_mean": r.group1_beta_mean,
            "group2_beta_mean": r.group2_beta_mean,
            "pls_mga_p": r.pls_mga_p,
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Scenarios (ECSI on mobi; fixed seeds/indices for determinism)
# ---------------------------------------------------------------------------
def _scenarios() -> dict[str, Callable[[], Any]]:
    mobi = mobi_data()
    sm = mobi_sm()
    condition = cuex1_below_8(mobi)

    def estimate_composite() -> Any:
        return model_payload(estimate_pls(mobi, mobi_mm(), sm))

    def estimate_plsc() -> Any:
        return model_payload(estimate_pls(mobi, mobi_mm_plsc(), sm))

    def estimate_mode_b() -> Any:
        return model_payload(estimate_pls(mobi, mobi_mm_mode_b(), sm))

    def estimate_int_orthogonal() -> Any:
        return model_payload(estimate_pls(mobi, interaction_mm(), interaction_sm()))

    def estimate_int_product_indicator() -> Any:
        return model_payload(
            estimate_pls(mobi, interaction_mm(product_indicator), interaction_sm())
        )

    def estimate_int_two_stage() -> Any:
        return model_payload(estimate_pls(mobi, interaction_mm(two_stage), interaction_sm()))

    def estimate_hoc() -> Any:
        return model_payload(estimate_pls(mobi, hoc_mm(), hoc_sm()))

    def summarize_pls() -> Any:
        return summary_payload(estimate_pls(mobi, mobi_mm(), sm))

    def summarize_plsc() -> Any:
        return summary_payload(estimate_pls(mobi, mobi_mm_plsc(), sm))

    def bootstrap() -> Any:
        model = estimate_pls(mobi, mobi_mm(), sm)
        boot = bootstrap_model(model, 30, seed=42)
        cis = boot_percentile_cis(boot.boot_paths)
        payload = boot_payload(boot)
        payload["path_ci_lower"] = nm(cis.lower)
        payload["path_ci_upper"] = nm(cis.upper)
        payload["summary_paths"] = nm(summarize_pls_boot(boot).bootstrapped_paths)
        return payload

    def bootstrap_interaction() -> Any:
        model = estimate_pls(mobi, interaction_mm(), interaction_sm())
        return boot_payload(bootstrap_model(model, 20, seed=42))

    def predict_kfold() -> Any:
        model = estimate_pls(mobi, mobi_mm(), sm)
        p = predict_pls(model, no_folds=10, seed=42)
        return {
            "composite_out_of_sample": nm(p.composites.composite_out_of_sample),
            "composite_in_sample": nm(p.composites.composite_in_sample),
            "pls_out_of_sample": nm(p.items.pls_out_of_sample),
            "pls_in_sample": nm(p.items.pls_in_sample),
            "lm_out_of_sample": nm(p.items.lm_out_of_sample),
            "lm_in_sample": nm(p.items.lm_in_sample),
            "pls_out_of_sample_residuals": nm(p.items.pls_out_of_sample_residuals),
            "lm_out_of_sample_residuals": nm(p.items.lm_out_of_sample_residuals),
        }

    def predict_loocv() -> Any:
        model = estimate_pls(mobi, mobi_mm(), sm)
        p = predict_pls(model, seed=42)
        return {
            "composite_out_of_sample": nm(p.composites.composite_out_of_sample),
            "pls_out_of_sample": nm(p.items.pls_out_of_sample),
            "lm_out_of_sample": nm(p.items.lm_out_of_sample),
        }

    def predict_direct() -> Any:
        model = estimate_pls(mobi, mobi_mm(), sm)
        test = Dataset(mobi.columns, np.ascontiguousarray(mobi.values[:30]))
        p = predict(model, test)
        return {
            "predicted_items": nm(p.predicted_items),
            "item_residuals": nm(p.item_residuals),
            "predicted_composite_scores": nm(p.predicted_composite_scores),
            "composite_residuals": nm(p.composite_residuals),
            "actual_star": nm(p.actual_star),
        }

    def mga() -> Any:
        model = estimate_pls(mobi, mobi_mm(), sm)
        return mga_payload(estimate_pls_mga(model, condition, nboot=30, seed=42))

    return {
        "estimate_composite": estimate_composite,
        "estimate_plsc": estimate_plsc,
        "estimate_mode_b": estimate_mode_b,
        "estimate_int_orthogonal": estimate_int_orthogonal,
        "estimate_int_product_indicator": estimate_int_product_indicator,
        "estimate_int_two_stage": estimate_int_two_stage,
        "estimate_hoc": estimate_hoc,
        "summarize_pls": summarize_pls,
        "summarize_plsc": summarize_plsc,
        "bootstrap": bootstrap,
        "bootstrap_interaction": bootstrap_interaction,
        "predict_kfold": predict_kfold,
        "predict_loocv": predict_loocv,
        "predict_direct": predict_direct,
        "mga": mga,
    }


# ---------------------------------------------------------------------------
# Capture / compare
# ---------------------------------------------------------------------------
def run_all(scenarios: dict[str, Callable[[], Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, fn in scenarios.items():
        t0 = time.perf_counter()
        out[name] = _normalize(fn())
        print(f"  {name:<34} {time.perf_counter() - t0:.2f}s")
    return out


def diff_paths(a: Any, b: Any, path: str, out: list[str], limit: int = 5) -> None:
    if len(out) >= limit:
        return
    if a == b:
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if len(out) >= limit:
                return
            diff_paths(x, y, f"{path}[{i}]", out, limit)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if len(out) >= limit:
                return
            diff_paths(a.get(k), b.get(k), f"{path}.{k}", out, limit)
        return
    out.append(f"{path}: {a!r} vs {b!r}")


def main(argv: list[str]) -> int:
    capture = "--capture" in argv
    scenarios = _scenarios()
    print("Capturing equivalence baseline..." if capture else "Running equivalence check...")
    current = run_all(scenarios)

    if capture:
        BASELINE_PATH.write_text(json.dumps(current))
        print(f"\nBaseline written -> {BASELINE_PATH}")
        return 0

    if not BASELINE_PATH.exists():
        print(
            f"No baseline at {BASELINE_PATH} -- run with --capture first "
            "(on the pre-change working tree).",
            file=sys.stderr,
        )
        return 2

    baseline = json.loads(BASELINE_PATH.read_text())
    failed = 0
    print("")
    for name in scenarios:
        diffs: list[str] = []
        diff_paths(baseline.get(name), current[name], name, diffs)
        if diffs:
            failed += 1
            print(f"  x {name}")
            for d in diffs:
                print(f"      {d}")
        else:
            print(f"  ok {name}")
    if failed:
        print(f"\n{failed} scenario(s) diverged from baseline.")
    else:
        print(f"\nAll {len(scenarios)} scenarios bit-identical to baseline (tolerance 0).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
