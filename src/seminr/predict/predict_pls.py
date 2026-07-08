"""PLSpredict: k-fold / LOOCV cross-validated predictions for a PLS model.

Ports seminr-ts ``src/predict/predictPls.ts`` + ``src/predict/chunk.ts`` (seminr's
``predict_pls``, feature_plspredict.R:481-545, with the per-fold
``in_and_out_sample_predictions`` :600-673 and the LM benchmark :813-867). The
only RNG is the one initial row shuffle; inject a 0-based ``ordering`` (fixtures
export a 1-based ``shuffleOrder``) for exact R parity. Folds are contiguous
``cut(seq(1,n), breaks=k)`` blocks over the shuffled order; ``no_folds=None`` is
LOOCV. The per-fold work stays in this module; Slice 19 extracts it for the
parallel variant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from seminr.estimate.data import Dataset, select_columns
from seminr.estimate.estimate_pls import PlsModel, estimate_pls
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import solve
from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix, is_interaction
from seminr.predict.predict import predict_on_data
from seminr.predict.techniques import PredictTechnique, predict_DA


def cut_folds(n: int, k: int) -> list[int]:
    """Fold id (1-based) per position, replicating R's ``cut(seq_len(n), breaks=k)``."""
    fuzz = (n - 1) / 1000
    breaks = [1 + j * (n - 1) / k for j in range(k + 1)]
    breaks[0] = 1 - fuzz
    breaks[k] = n + fuzz
    folds: list[int] = []
    for i in range(n):
        fold = 1
        while i + 1 > breaks[fold]:
            fold += 1
        folds.append(fold)
    return folds


# --- Prediction result records ---------------------------------------------


@dataclass(frozen=True)
class PlsPredictionComposites:
    composite_out_of_sample: NamedMatrix
    composite_in_sample: NamedMatrix
    #: Reference construct scores of the full model.
    actuals_star: NamedMatrix


@dataclass(frozen=True)
class PlsPredictionItems:
    pls_out_of_sample: NamedMatrix
    pls_in_sample: NamedMatrix
    lm_out_of_sample: NamedMatrix
    lm_in_sample: NamedMatrix
    item_actuals: NamedMatrix
    pls_out_of_sample_residuals: NamedMatrix
    pls_in_sample_residuals: NamedMatrix
    lm_out_of_sample_residuals: NamedMatrix
    lm_in_sample_residuals: NamedMatrix


@dataclass(frozen=True)
class PlsPrediction:
    kind: Literal["predict_pls"]
    composites: PlsPredictionComposites
    items: PlsPredictionItems
    model: PlsModel


# --- Per-fold work ----------------------------------------------------------


@dataclass(frozen=True)
class PredictFoldSpec:
    """0-based row assignment of one fold (rows index the full estimation data)."""

    train_rows: list[int]
    test_rows: list[int]


@dataclass(frozen=True)
class PredictFoldContext:
    """Everything a fold needs besides its row assignment."""

    data: Dataset
    measurement_model: object
    structural_model: SmMatrix
    technique: PredictTechnique
    #: Non-interaction measured variables of the full model.
    no_int_vars: list[str]
    #: Endogenous constructs of the full model, in structural order.
    endogenous: list[str]
    #: Estimation settings forwarded to each fold's re-estimation.
    inner_weights: object
    missing: object
    missing_value: float | None
    max_it: int
    stop_criterion: int


@dataclass(frozen=True)
class PredictFoldResult:
    test_scores: npt.NDArray[np.float64]
    test_items: npt.NDArray[np.float64]
    train_scores: npt.NDArray[np.float64]
    train_items: npt.NDArray[np.float64]
    #: LM benchmark predictions (cols = endogenous items, concatenated per dv).
    lm_test: npt.NDArray[np.float64]
    lm_train: npt.NDArray[np.float64]


def _select_rows(data: Dataset, rows: Sequence[int]) -> Dataset:
    return Dataset(data.columns, np.ascontiguousarray(data.values[list(rows)]))


def _lm_predictions(
    mm_matrix: MmMatrix,
    sm_matrix: SmMatrix,
    data_mm: Dataset,
    dv: str,
    train_rows: Sequence[int],
    test_rows: Sequence[int],
    technique: PredictTechnique,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[str]]:
    """LM benchmark for one endogenous construct (feature_plspredict.R:813-867).

    ``lm(item ~ antecedent items)`` per dependent item; the design matrix (shared
    by every dependent item) is factored once and each item solves its own X'y
    -- bit-identical to per-item ``lm()`` calls.
    """
    dep_items = mm_matrix.construct_items(dv)
    indep_constructs = (
        sm_matrix.construct_antecedents(dv)
        if technique is predict_DA
        else sm_matrix.only_exogenous()
    )
    indep_items = [item for c in indep_constructs for item in mm_matrix.construct_items(c)]
    indep_idx = [data_mm.columns.index(item) for item in indep_items]

    def design(rows: Sequence[int]) -> npt.NDArray[np.float64]:
        block = (
            data_mm.values[np.ix_(list(rows), indep_idx)] if indep_idx else np.empty((len(rows), 0))
        )
        return np.column_stack([np.ones(len(rows)), block])

    x_train = design(train_rows)
    x_test = design(test_rows)
    dep_idx = [data_mm.columns.index(item) for item in dep_items]
    y_train = data_mm.values[np.ix_(list(train_rows), dep_idx)]  # n_train x n_dep

    xtx = x_train.T @ x_train
    betas = solve(xtx, x_train.T @ y_train)  # (1 + n_indep) x n_dep
    in_sample = x_train @ betas
    out_sample = x_test @ betas
    return in_sample, out_sample, dep_items


def run_predict_fold(context: PredictFoldContext, fold: PredictFoldSpec) -> PredictFoldResult:
    """Re-estimate on the fold's train rows and predict both partitions + LM benchmark."""
    training_data = _select_rows(context.data, fold.train_rows)
    testing_data = _select_rows(context.data, fold.test_rows)
    train_model = estimate_pls(
        training_data,
        context.measurement_model,  # type: ignore[arg-type]
        context.structural_model,
        inner_weights=context.inner_weights,  # type: ignore[arg-type]
        missing=context.missing,  # type: ignore[arg-type]
        missing_value=context.missing_value,
        max_it=context.max_it,
        stop_criterion=context.stop_criterion,
    )

    test_pred = predict_on_data(train_model, testing_data, context.technique, context.no_int_vars)
    train_pred = predict_on_data(train_model, training_data, context.technique, context.no_int_vars)

    lm_test_blocks: list[npt.NDArray[np.float64]] = []
    lm_train_blocks: list[npt.NDArray[np.float64]] = []
    for dv in context.endogenous:
        in_sample, out_sample, _ = _lm_predictions(
            train_model.mm_matrix,
            context.structural_model,
            context.data,
            dv,
            fold.train_rows,
            fold.test_rows,
            context.technique,
        )
        lm_train_blocks.append(in_sample)
        lm_test_blocks.append(out_sample)

    lm_test = (
        np.column_stack(lm_test_blocks) if lm_test_blocks else np.empty((len(fold.test_rows), 0))
    )
    lm_train = (
        np.column_stack(lm_train_blocks) if lm_train_blocks else np.empty((len(fold.train_rows), 0))
    )
    return PredictFoldResult(
        test_scores=test_pred.scores,
        test_items=test_pred.items,
        train_scores=train_pred.scores,
        train_items=train_pred.items,
        lm_test=lm_test,
        lm_train=lm_train,
    )


# --- Plan + assembly --------------------------------------------------------


@dataclass(frozen=True)
class PredictPlan:
    technique: PredictTechnique
    no_folds: int
    fold_specs: list[PredictFoldSpec]
    no_int_vars: list[str]
    endogenous: list[str]


def _default_shuffle(n: int, seed: int | None) -> list[int]:
    rng = np.random.Generator(np.random.PCG64(seed))
    return [int(x) for x in rng.permutation(n)]


def resolve_predict_plan(
    model: PlsModel,
    *,
    technique: PredictTechnique = predict_DA,
    no_folds: int | None = None,
    ordering: Sequence[int] | None = None,
    seed: int | None = None,
) -> PredictPlan:
    """Validate options and assign every data row to a fold."""
    if model.hoc:
        raise ValueError(
            "There is no published solution for applying PLSpredict to higher-order models"
        )
    n = model.data.n_obs
    folds_count = n if no_folds is None else no_folds  # LOOCV by default, as seminr
    if folds_count < 2 or folds_count > n:
        raise ValueError(f"no_folds must be between 2 and {n} (got {folds_count})")
    order = list(ordering) if ordering is not None else _default_shuffle(n, seed)
    if len(order) != n:
        raise ValueError("ordering must be a permutation of all data rows")

    folds = cut_folds(n, folds_count)
    fold_specs = [PredictFoldSpec(train_rows=[], test_rows=[]) for _ in range(folds_count)]
    for pos, f in enumerate(folds):
        for k in range(folds_count):
            target = fold_specs[k].test_rows if f == k + 1 else fold_specs[k].train_rows
            target.append(order[pos])

    return PredictPlan(
        technique=technique,
        no_folds=folds_count,
        fold_specs=fold_specs,
        no_int_vars=[v for v in model.mm_variables if not is_interaction(v)],
        endogenous=model.sm_matrix.all_endogenous(),
    )


def _fold_context(model: PlsModel, plan: PredictPlan) -> PredictFoldContext:
    return PredictFoldContext(
        data=model.data,
        measurement_model=model.measurement_model,
        structural_model=model.sm_matrix,
        technique=plan.technique,
        no_int_vars=plan.no_int_vars,
        endogenous=plan.endogenous,
        inner_weights=model.inner_weights,
        missing=model.missing,
        missing_value=model.settings.missing_value,
        max_it=model.settings.max_it,
        stop_criterion=model.settings.stop_criterion,
    )


def assemble_prediction(
    model: PlsModel, plan: PredictPlan, results: Sequence[PredictFoldResult]
) -> PlsPrediction:
    """Scatter per-fold results back to original row order and build the result object."""
    no_folds = plan.no_folds
    no_int_vars = plan.no_int_vars
    endogenous = plan.endogenous
    n = model.data.n_obs
    endogenous_items = [item for c in endogenous for item in model.mm_matrix.construct_items(c)]

    oos_construct = np.zeros((n, len(model.constructs)))
    is_construct_sum = np.zeros((n, len(model.constructs)))
    oos_item = np.zeros((n, len(no_int_vars)))
    is_item_sum = np.zeros((n, len(no_int_vars)))
    lm_oos = np.zeros((n, len(endogenous_items)))
    lm_is_sum = np.zeros((n, len(endogenous_items)))

    for result, spec in zip(results, plan.fold_specs, strict=True):
        for r, orig in enumerate(spec.test_rows):
            oos_construct[orig] = result.test_scores[r]
            oos_item[orig] = result.test_items[r]
            lm_oos[orig] = result.lm_test[r]
        for r, orig in enumerate(spec.train_rows):
            is_construct_sum[orig] += result.train_scores[r]
            is_item_sum[orig] += result.train_items[r]
            lm_is_sum[orig] += result.lm_train[r]

    row_names = tuple(str(i + 1) for i in range(n))

    def mean_is(m: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return m / (no_folds - 1)

    def pick(
        m: npt.NDArray[np.float64], from_cols: Sequence[str], cols: Sequence[str]
    ) -> npt.NDArray[np.float64]:
        idx = [from_cols.index(c) for c in cols]
        return np.ascontiguousarray(m[:, idx])

    constructs = tuple(model.constructs)
    items_cols = tuple(endogenous_items)
    composite_out_of_sample = NamedMatrix(row_names, constructs, oos_construct)
    composite_in_sample = NamedMatrix(row_names, constructs, mean_is(is_construct_sum))
    pls_out_of_sample = NamedMatrix(
        row_names, items_cols, pick(oos_item, no_int_vars, endogenous_items)
    )
    pls_in_sample = NamedMatrix(
        row_names, items_cols, pick(mean_is(is_item_sum), no_int_vars, endogenous_items)
    )
    lm_out_of_sample = NamedMatrix(row_names, tuple(endogenous_items), lm_oos)
    lm_in_sample = NamedMatrix(row_names, tuple(endogenous_items), mean_is(lm_is_sum))

    actual_endogenous = NamedMatrix(
        row_names,
        tuple(endogenous_items),
        np.ascontiguousarray(select_columns(model.data, endogenous_items).values),
    )
    item_actuals = NamedMatrix(
        row_names,
        tuple(model.mm_variables),
        np.ascontiguousarray(select_columns(model.data, model.mm_variables).values),
    )

    def residual(pred: NamedMatrix) -> NamedMatrix:
        return NamedMatrix(
            row_names, tuple(endogenous_items), actual_endogenous.values - pred.values
        )

    return PlsPrediction(
        kind="predict_pls",
        composites=PlsPredictionComposites(
            composite_out_of_sample=composite_out_of_sample,
            composite_in_sample=composite_in_sample,
            actuals_star=model.construct_scores,
        ),
        items=PlsPredictionItems(
            pls_out_of_sample=pls_out_of_sample,
            pls_in_sample=pls_in_sample,
            lm_out_of_sample=lm_out_of_sample,
            lm_in_sample=lm_in_sample,
            item_actuals=item_actuals,
            pls_out_of_sample_residuals=residual(pls_out_of_sample),
            pls_in_sample_residuals=residual(pls_in_sample),
            lm_out_of_sample_residuals=residual(lm_out_of_sample),
            lm_in_sample_residuals=residual(lm_in_sample),
        ),
        model=model,
    )


def predict_pls(
    model: PlsModel,
    *,
    technique: PredictTechnique = predict_DA,
    no_folds: int | None = None,
    ordering: Sequence[int] | None = None,
    seed: int | None = None,
    cores: int | None = None,
) -> PlsPrediction:
    """Cross-validated PLS predictions, as seminr's ``predict_pls()``.

    ``cores`` opts into parallel folds over a spawn-based process pool: ``None``
    (default) or ``1`` runs sequentially, ``cores >= 2`` chunks the folds
    contiguously across workers. The result is identical either way (same
    ordering/folds, same per-fold scatter back to original rows).
    """
    plan = resolve_predict_plan(
        model, technique=technique, no_folds=no_folds, ordering=ordering, seed=seed
    )
    if cores is None or cores <= 1:
        context = _fold_context(model, plan)
        results: list[PredictFoldResult] = [
            run_predict_fold(context, spec) for spec in plan.fold_specs
        ]
    else:
        from seminr.predict.parallel import run_parallel_folds

        results = run_parallel_folds(model, plan, cores)
    return assemble_prediction(model, plan, results)
