"""Bootstrapping of a PLS model (estimate_bootstrap.R:69-346) and total effects.

Each replication resamples rows (with replacement), re-runs the full
``estimate_pls``, and keeps the path coefficients, outer loadings, outer
weights, and total paths -- carried as lists of :class:`NamedMatrix`, not R's
3-D flattening. Failed replications (e.g. a degenerate resample with a
zero-variance column) are dropped and counted. Descriptives are
``[PLS Est., Boot Mean, Boot SD]``; paths/total-paths get R's zero row/column
filtering, loadings/weights/HTMT do not.

Each replication also carries HTMT (:func:`seminr.evaluate.validity.htmt`), the
same statistic seminr's boot vector holds. The evaluation suite is imported
lazily inside the replication/summary functions so this module and
:mod:`seminr.evaluate` can import each other without a load-time cycle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from seminr.bootstrap.rng import Resampler, default_resampler
from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import PlsModel, estimate_pls
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import MeasurementModel
from seminr.workers.spec import ResolvedEstimationOptions

#: Explicit 0-based index matrix (nboot x n), as a 2-D array or nested sequence.
IndexMatrix = npt.NDArray[np.intp] | Sequence[Sequence[int]]


@dataclass(frozen=True)
class BootReplication:
    """The statistics kept from one bootstrap replication."""

    paths: NamedMatrix
    loadings: NamedMatrix
    weights: NamedMatrix
    htmt: NamedMatrix
    total_paths: NamedMatrix


@dataclass(frozen=True)
class BootModel:
    """Bootstrapped PLS model (seminr's ``bootstrap_model`` result).

    Carries the base :class:`PlsModel`, the per-replication statistic arrays, the
    four descriptive tables, and the run bookkeeping. ``seed`` is populated only
    when the default seeded resampler was used (``None`` for injected indices or
    a custom resampler).
    """

    model: PlsModel
    boot_paths: list[NamedMatrix]
    boot_loadings: list[NamedMatrix]
    boot_weights: list[NamedMatrix]
    boot_htmt: list[NamedMatrix]
    boot_total_paths: list[NamedMatrix]
    paths_descriptives: NamedMatrix
    loadings_descriptives: NamedMatrix
    weights_descriptives: NamedMatrix
    htmt_descriptives: NamedMatrix
    total_paths_descriptives: NamedMatrix
    boots: int
    fails: int
    seed: int | None
    kind: Literal["boot"] = "boot"


def total_effects(path_coef: NamedMatrix) -> NamedMatrix:
    """Total effects ``B + B^2 + ...`` until the power is all zeros (library.R:198-206).

    Acyclic models terminate exactly: the structural zeros make some ``B^k`` the
    zero matrix, at which point ``sum(B^k) == 0`` (mirrors seminr's ``sum() != 0``
    loop condition).
    """
    b = path_coef.values
    out = b.copy()
    power = b.copy()
    while power.sum() != 0:
        power = power @ b
        out = out + power
    return NamedMatrix(path_coef.rows, path_coef.cols, out)


def _resample_rows(data: Dataset, indices: npt.NDArray[np.intp]) -> Dataset:
    return Dataset(columns=data.columns, values=np.ascontiguousarray(data.values[indices]))


def run_replication(
    rawdata: Dataset,
    measurement_model: MeasurementModel,
    structural_model: SmMatrix,
    options: ResolvedEstimationOptions,
    indices: npt.NDArray[np.intp],
) -> BootReplication | None:
    """Resample rows, re-estimate, keep paths/loadings/weights/total-paths.

    The estimation inputs are passed explicitly (not via a :class:`PlsModel`) so
    the parallel workers, which rebuild the measurement model *by name* from the
    serialized spec, share this exact code path with the sequential bootstrap.
    Returns ``None`` when estimation fails (e.g. a zero-variance resampled column
    raises during standardization).
    """
    try:
        resampled = _resample_rows(rawdata, indices)
        fit = estimate_pls(
            resampled,
            measurement_model,
            structural_model,
            inner_weights=options.inner_weights,
            missing=options.missing,
            missing_value=options.missing_value,
            max_it=options.max_it,
            stop_criterion=options.stop_criterion,
        )
    except (ValueError, np.linalg.LinAlgError):
        return None
    # lazy import: evaluate.validity re-imports this module (via evaluate.effects)
    from seminr.evaluate.validity import htmt

    return BootReplication(
        paths=fit.path_coef,
        loadings=fit.outer_loadings,
        weights=fit.outer_weights,
        htmt=htmt(fit),
        total_paths=total_effects(fit.path_coef),
    )


def _model_options(model: PlsModel) -> ResolvedEstimationOptions:
    """The fully-resolved estimation options a bootstrap replication needs."""
    return ResolvedEstimationOptions(
        inner_weights=model.inner_weights,
        missing=model.missing,
        missing_value=model.settings.missing_value,
        max_it=model.settings.max_it,
        stop_criterion=model.settings.stop_criterion,
    )


def boot_replication(model: PlsModel, indices: npt.NDArray[np.intp]) -> BootReplication | None:
    """Resample rows, re-estimate, keep paths/loadings/weights/total-paths (sequential path)."""
    return run_replication(
        model.rawdata,
        model.measurement_model,
        model.structural_model,
        _model_options(model),
        indices,
    )


def _build_descriptives(
    estimate: NamedMatrix, replications: Sequence[NamedMatrix], filter_zero: bool
) -> NamedMatrix:
    """``cbind(est, boot means, boot SDs)`` with R's optional zero row/col filtering."""
    rows = estimate.rows
    cols = estimate.cols
    means = np.zeros((len(rows), len(cols)), dtype=np.float64)
    sds = np.zeros((len(rows), len(cols)), dtype=np.float64)
    for i in range(len(rows)):
        for j in range(len(cols)):
            values = [rep.values[i, j] for rep in replications]
            means[i, j] = stats.mean(values)
            sds[i, j] = stats.sd(values)

    blocks = [estimate.values, means, sds]

    def cell_nonzero(i: int, j: int) -> bool:
        return any(block[i, j] != 0 for block in blocks)

    kept_rows = list(range(len(rows)))
    kept_cols = list(range(len(cols)))
    if filter_zero:
        kept_rows = [i for i in kept_rows if any(cell_nonzero(i, j) for j in kept_cols)]
        kept_cols = [j for j in kept_cols if any(cell_nonzero(i, j) for i in kept_rows)]

    out_rows = tuple(rows[i] for i in kept_rows)
    out_cols: list[str] = []
    out_values = [[] for _ in kept_rows]  # type: list[list[float]]
    for block, parameter in ((estimate.values, "PLS Est."), (means, "Boot Mean"), (sds, "Boot SD")):
        for j in kept_cols:
            out_cols.append(f"{cols[j]} {parameter}")
            for r, i in enumerate(kept_rows):
                out_values[r].append(float(block[i, j]))
    return NamedMatrix(
        out_rows,
        tuple(out_cols),
        np.array(out_values, dtype=np.float64).reshape(len(kept_rows), len(out_cols)),
    )


def _resolve_indices(
    model: PlsModel,
    nboot: int,
    seed: int | None,
    resampler: Resampler | None,
    indices: IndexMatrix | None,
) -> tuple[list[npt.NDArray[np.intp]], int | None]:
    """Generate the per-replication 0-based index arrays and the recorded seed."""
    n = model.rawdata.values.shape[0]
    if indices is not None:
        index_arrays = [np.asarray(row, dtype=np.intp) for row in indices]
        return index_arrays, None
    if resampler is not None:
        return [resampler(n, i) for i in range(nboot)], None
    used_seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else seed
    draw = default_resampler(used_seed)
    return [draw(n, i) for i in range(nboot)], used_seed


def bootstrap_model(
    model: PlsModel,
    nboot: int = 500,
    *,
    seed: int | None = None,
    resampler: Resampler | None = None,
    indices: IndexMatrix | None = None,
    cores: int | None = None,
) -> BootModel:
    """Bootstrap a fitted PLS model, as seminr's ``bootstrap_model()``.

    Resampling is injectable: pass ``indices`` (an ``nboot x n`` 0-based matrix)
    for exact R parity, a custom ``resampler``, or rely on the default seeded
    PCG64 resampler (``seed``). ``cores`` opts into parallel replication over a
    spawn-based process pool: ``None`` (default) or ``1`` runs sequentially,
    ``cores >= 2`` fans the replications out; the result is identical either way
    (same indices, same per-replication order, same descriptives).
    """
    from seminr.evaluate.validity import htmt

    index_arrays, used_seed = _resolve_indices(model, nboot, seed, resampler, indices)
    if cores is None or cores <= 1:
        replications = [boot_replication(model, idx) for idx in index_arrays]
    else:
        from seminr.bootstrap.parallel import run_parallel_replications

        replications = run_parallel_replications(model, index_arrays, cores)
    kept = [rep for rep in replications if rep is not None]

    boot_paths = [rep.paths for rep in kept]
    boot_loadings = [rep.loadings for rep in kept]
    boot_weights = [rep.weights for rep in kept]
    boot_htmt = [rep.htmt for rep in kept]
    boot_total_paths = [rep.total_paths for rep in kept]
    return BootModel(
        model=model,
        boot_paths=boot_paths,
        boot_loadings=boot_loadings,
        boot_weights=boot_weights,
        boot_htmt=boot_htmt,
        boot_total_paths=boot_total_paths,
        paths_descriptives=_build_descriptives(model.path_coef, boot_paths, filter_zero=True),
        loadings_descriptives=_build_descriptives(
            model.outer_loadings, boot_loadings, filter_zero=False
        ),
        weights_descriptives=_build_descriptives(
            model.outer_weights, boot_weights, filter_zero=False
        ),
        htmt_descriptives=_build_descriptives(htmt(model), boot_htmt, filter_zero=False),
        total_paths_descriptives=_build_descriptives(
            total_effects(model.path_coef), boot_total_paths, filter_zero=True
        ),
        boots=len(kept),
        fails=len(replications) - len(kept),
        seed=used_seed,
    )


def boot_t_values(descriptives: NamedMatrix) -> NamedMatrix:
    """t-values ``PLS Est. / Boot SD`` per source row and outcome column.

    Columns of a descriptives table are grouped ``"<X> PLS Est."`` /
    ``"<X> Boot Mean"`` / ``"<X> Boot SD"``; outcomes are read off the estimate
    columns.
    """
    suffix = " PLS Est."
    outcomes = [c[: -len(suffix)] for c in descriptives.cols if c.endswith(suffix)]
    t = NamedMatrix.zeros(descriptives.rows, tuple(outcomes))
    for row in descriptives.rows:
        for outcome in outcomes:
            est = descriptives.get(row, f"{outcome} PLS Est.")
            boot_sd = descriptives.get(row, f"{outcome} Boot SD")
            t = t.set(row, outcome, est / boot_sd)
    return t


@dataclass(frozen=True)
class PercentileCIs:
    """Lower/upper percentile confidence-interval bounds."""

    lower: NamedMatrix
    upper: NamedMatrix


def boot_percentile_cis(replications: Sequence[NamedMatrix], alpha: float = 0.05) -> PercentileCIs:
    """Percentile confidence intervals (R type-7 quantiles) over the boot arrays."""
    if not replications:
        raise ValueError("No bootstrap replications to summarize")
    first = replications[0]
    lower = np.zeros_like(first.values)
    upper = np.zeros_like(first.values)
    for i in range(first.values.shape[0]):
        for j in range(first.values.shape[1]):
            values = [rep.values[i, j] for rep in replications]
            lower[i, j] = stats.quantile(values, alpha / 2)
            upper[i, j] = stats.quantile(values, 1 - alpha / 2)
    return PercentileCIs(
        lower=NamedMatrix(first.rows, first.cols, lower),
        upper=NamedMatrix(first.rows, first.cols, upper),
    )


def boot_p_values(replications: Sequence[NamedMatrix], reference: float = 0.0) -> NamedMatrix:
    """Two-sided bootstrap p-values ``2 * min(mean(b <= ref), mean(b > ref))``.

    The default ``reference`` of 0 is the effects convention; HTMT uses 1 (added
    with the summary tables in Slice 10).
    """
    if not replications:
        raise ValueError("No bootstrap replications to summarize")
    first = replications[0]
    p = np.zeros_like(first.values)
    n = len(replications)
    for i in range(first.values.shape[0]):
        for j in range(first.values.shape[1]):
            below = sum(1 for rep in replications if rep.values[i, j] <= reference)
            p_low = below / n
            p[i, j] = 2 * min(p_low, 1 - p_low)
    return NamedMatrix(first.rows, first.cols, p)
