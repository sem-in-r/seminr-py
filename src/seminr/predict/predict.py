"""Single-shot PLS prediction core + direct out-of-sample ``predict``.

Ports seminr-ts ``src/predict/predict.ts`` (seminr's ``predict.seminr_model``,
feature_plspredict.R:375-401, with the prediction chain and interaction predict
paths of :60-286). :func:`predict_on_data` is shared by the cross-validated
:func:`seminr.predict.predict_pls.predict_pls` (per fold) and the public direct
:func:`predict`.

Interaction augmentation mirrors the R data-shadowing exactly (plan pitfall 10):
for product-indicator / orthogonal, seminr rebuilds the products from the
non-interaction test columns only (recreated products win); for two-stage it
cbinds onto the full test data, so an original ``_intxn`` column shadows the
recreated one (name lookup takes the first match).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from seminr.estimate.data import Dataset, get_column, select_columns
from seminr.estimate.estimate_pls import PlsModel, estimate_pls
from seminr.estimate.rerun import rerun
from seminr.math import stats
from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import is_interaction
from seminr.predict.techniques import PredictTechnique, predict_DA
from seminr.specify.constructs import interaction_specs, non_interaction_specs


def standardize_by(
    data: Dataset,
    columns: Sequence[str],
    means: dict[str, float],
    sds: dict[str, float],
) -> npt.NDArray[np.float64]:
    """Standardize named columns of ``data`` using stored means/sds (first-match lookup)."""
    idx = []
    for c in columns:
        try:
            idx.append(data.columns.index(c))
        except ValueError:
            raise ValueError(f"Prediction data is missing column {c}") from None
    out = np.empty((data.n_obs, len(columns)), dtype=np.float64)
    for p, c in enumerate(columns):
        out[:, p] = (data.values[:, idx[p]] - means[c]) / sds[c]
    return out


def _parse_interaction(name: str) -> tuple[str, str]:
    star = name.index("*")
    return name[:star], name[star + 1 :]


def _create_pi_items(model: PlsModel, test_data: Dataset, interaction: str) -> Dataset:
    """Recreate product-indicator items using TRAIN item means/sds (iv-major naming)."""
    iv, moderator = _parse_interaction(interaction)
    iv_items = model.mm_matrix.construct_items(iv)
    mod_items = model.mm_matrix.construct_items(moderator)

    def train_stats(items: Sequence[str]) -> tuple[dict[str, float], dict[str, float]]:
        means, sds = {}, {}
        for item in items:
            col = get_column(model.rawdata, item)
            means[item] = stats.mean(col)
            sds[item] = stats.sd(col)
        return means, sds

    iv_means, iv_sds = train_stats(iv_items)
    mod_means, mod_sds = train_stats(mod_items)
    scaled_iv = standardize_by(test_data, iv_items, iv_means, iv_sds)
    scaled_mod = standardize_by(test_data, mod_items, mod_means, mod_sds)

    columns = [f"{a}*{b}" for a in iv_items for b in mod_items]
    products = [
        scaled_iv[:, i] * scaled_mod[:, j]
        for i in range(len(iv_items))
        for j in range(len(mod_items))
    ]
    values = np.column_stack(products) if products else np.empty((test_data.n_obs, 0))
    return Dataset(tuple(columns), np.ascontiguousarray(values))


def _create_ortho_items(model: PlsModel, test_data: Dataset, interaction: str) -> Dataset:
    """Orthogonalize recreated products with the coefficients stored at estimation time."""
    params = model.interaction_params.get(interaction) if model.interaction_params else None
    if params is None or params.ortho_coefs is None:
        raise ValueError(f"Model does not carry orthogonalization coefficients for {interaction}")
    products = _create_pi_items(model, test_data, interaction)
    iv, moderator = _parse_interaction(interaction)
    predictors = [*model.mm_matrix.construct_items(iv), *model.mm_matrix.construct_items(moderator)]
    predictor_idx = [test_data.columns.index(p) for p in predictors]
    design = np.column_stack([np.ones(test_data.n_obs), test_data.values[:, predictor_idx]])

    residuals = products.values.copy()
    for j, column in enumerate(products.columns):
        coefs = params.ortho_coefs[column]
        beta = np.array([coefs["(Intercept)"], *(coefs[p] for p in predictors)], dtype=np.float64)
        residuals[:, j] -= design @ beta
    return Dataset(products.columns, np.ascontiguousarray(residuals))


def _create_two_stage_items(
    model: PlsModel,
    test_data: Dataset,
    interactions: Sequence[str],
    no_int_vars: Sequence[str],
) -> Dataset:
    """Score the test data with a re-estimated main-effects model; products are the items."""
    first_stage_mm = non_interaction_specs(model.measurement_model)
    first_stage_sm = model.structural_model.remove_paths_from(interactions)
    # seminr re-estimates the first stage with default settings
    first_stage = estimate_pls(model.rawdata, first_stage_mm, first_stage_sm)
    scaled = standardize_by(test_data, no_int_vars, first_stage.mean_data, first_stage.sd_data)
    weights = first_stage.outer_weights.select_rows(tuple(no_int_vars)).values
    scores = scaled @ weights  # m x n_first_stage_constructs

    columns: list[str] = []
    blocks: list[npt.NDArray[np.float64]] = []
    for interaction in interactions:
        iv, moderator = _parse_interaction(interaction)
        iv_idx = first_stage.constructs.index(iv)
        mod_idx = first_stage.constructs.index(moderator)
        columns.append(f"{interaction}_intxn")
        blocks.append(scores[:, iv_idx] * scores[:, mod_idx])
    values = np.column_stack(blocks) if blocks else np.empty((test_data.n_obs, 0))
    return Dataset(tuple(columns), np.ascontiguousarray(values))


def _append_columns(data: Dataset, extra: Dataset) -> Dataset:
    return Dataset(
        (*data.columns, *extra.columns),
        np.ascontiguousarray(np.column_stack([data.values, extra.values])),
    )


@dataclass(frozen=True)
class ModelPredictions:
    """Predicted construct scores (all constructs) and unstandardized non-interaction items."""

    scores: npt.NDArray[np.float64]
    items: npt.NDArray[np.float64]


def _predict_from_augmented(
    model: PlsModel,
    augmented: Dataset,
    technique: PredictTechnique,
    no_int_vars: Sequence[str],
) -> ModelPredictions:
    """The W x B x L^T prediction chain over augmented test data (feature_plspredict.R:75-112)."""
    variables = model.mm_variables
    scaled = standardize_by(augmented, variables, model.mean_data, model.sd_data)
    score_values = scaled @ model.outer_weights.select_rows(tuple(variables)).values

    row_names = tuple(str(r + 1) for r in range(score_values.shape[0]))
    predicted = technique(
        model.sm_matrix,
        model.path_coef,
        NamedMatrix(row_names, tuple(model.constructs), score_values),
    )

    loadings_sub = model.outer_loadings.select_rows(tuple(no_int_vars)).values  # items x constructs
    sd = np.array([model.sd_data[item] for item in no_int_vars], dtype=np.float64)
    mean = np.array([model.mean_data[item] for item in no_int_vars], dtype=np.float64)
    measurements = predicted.values @ loadings_sub.T * sd + mean
    return ModelPredictions(scores=predicted.values, items=measurements)


InteractionMethodName = Literal["product_indicator", "orthogonal", "two_stage"]


def _interaction_method(model: PlsModel) -> InteractionMethodName:
    """The single interaction method used by the model; mixed methods raise."""
    methods = []
    for spec in interaction_specs(model.measurement_model):
        name = getattr(spec, "method_name", None) or "unknown"
        if name not in methods:
            methods.append(name)
    if len(methods) > 1:
        raise ValueError(
            f"Mixed interaction methods ({', '.join(methods)}) are not supported for prediction."
        )
    method = methods[0]
    if method == "unknown":
        raise ValueError("Unknown interaction method for prediction")
    return method  # type: ignore[return-value]


def predict_on_data(
    model: PlsModel,
    test_data: Dataset,
    technique: PredictTechnique,
    no_int_vars: Sequence[str],
) -> ModelPredictions:
    """Predict a fitted model on held-out rows, recreating interaction columns as needed."""
    interactions = [c for c in model.constructs if is_interaction(c)]
    augmented = test_data
    if interactions:
        method = _interaction_method(model)
        if method == "two_stage":
            augmented = _append_columns(
                test_data, _create_two_stage_items(model, test_data, interactions, no_int_vars)
            )
        else:
            # seminr rebuilds these from the non-interaction test columns only, so
            # recreated products replace any product columns carried in test_data
            build = _create_ortho_items if method == "orthogonal" else _create_pi_items
            extra: Dataset | None = None
            for interaction in interactions:
                cols = build(model, test_data, interaction)
                extra = _append_columns(extra, cols) if extra is not None else cols
            assert extra is not None
            augmented = _append_columns(select_columns(test_data, no_int_vars), extra)
    return _predict_from_augmented(model, augmented, technique, no_int_vars)


def _compute_actual_star(
    model: PlsModel,
    test_data: Dataset,
    test_row_indices: Sequence[int],
    no_int_vars: Sequence[str],
) -> NamedMatrix:
    """Reference scores: patch test rows into the model data and re-estimate (R:34-59)."""
    test_idx = [test_data.columns.index(v) for v in no_int_vars]
    patched = select_columns(model.data, no_int_vars)
    values = patched.values.copy()
    for r, row in enumerate(test_row_indices):
        values[row] = test_data.values[r, test_idx]
    return rerun(model, data=Dataset(patched.columns, values)).construct_scores


@dataclass(frozen=True)
class PredictedModel:
    """Direct-prediction result, mirroring seminr's ``predicted_seminr_model``.

    Omits the ``testData`` echo (the caller already owns it).
    """

    kind: Literal["predicted_model"]
    #: Predicted non-interaction items, unstandardized.
    predicted_items: NamedMatrix
    #: ``test_data`` minus :attr:`predicted_items`.
    item_residuals: NamedMatrix
    #: Predicted standardized construct scores (all constructs).
    predicted_composite_scores: NamedMatrix
    #: :attr:`actual_star` minus :attr:`predicted_composite_scores`.
    composite_residuals: NamedMatrix
    #: Reference construct scores from the re-estimated full model.
    actual_star: NamedMatrix


def predict(
    model: PlsModel,
    test_data: Dataset,
    *,
    technique: PredictTechnique = predict_DA,
    test_row_indices: Sequence[int] | None = None,
) -> PredictedModel:
    """Direct out-of-sample prediction (no cross-validation), as seminr's ``predict()``."""
    if model.hoc:
        raise ValueError(
            "There is no published solution for applying PLSpredict to higher-order models"
        )
    m = test_data.n_obs
    n = model.data.n_obs
    indices = list(range(m)) if test_row_indices is None else list(test_row_indices)
    if (
        len(indices) != m
        or len(set(indices)) != m
        or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= n for i in indices)
    ):
        raise ValueError(
            f"testRowIndices must be {m} distinct 0-based rows of the model data (n = {n})"
        )

    no_int_vars = [v for v in model.mm_variables if not is_interaction(v)]
    row_names = tuple(str(i + 1) for i in indices)

    full_scores = _compute_actual_star(model, test_data, indices, no_int_vars)
    actual_star = NamedMatrix(
        row_names,
        full_scores.cols,
        np.ascontiguousarray(full_scores.values[indices, :]),
    )

    prediction = predict_on_data(model, test_data, technique, no_int_vars)
    predicted_items = NamedMatrix(row_names, tuple(no_int_vars), prediction.items)
    predicted_composite_scores = NamedMatrix(row_names, tuple(model.constructs), prediction.scores)

    test_idx = [test_data.columns.index(v) for v in no_int_vars]
    item_residuals = NamedMatrix(
        row_names, tuple(no_int_vars), test_data.values[:, test_idx] - prediction.items
    )
    composite_residuals = NamedMatrix(
        row_names, tuple(model.constructs), actual_star.values - prediction.scores
    )

    return PredictedModel(
        kind="predicted_model",
        predicted_items=predicted_items,
        item_residuals=item_residuals,
        predicted_composite_scores=predicted_composite_scores,
        composite_residuals=composite_residuals,
        actual_star=actual_star,
    )
