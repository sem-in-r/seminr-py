"""PLSpredict evaluation metrics (feature_plspredict.R:548-574; report_summary.R:142-181).

Per-item RMSE/MAE tables for PLS and LM predictions (in and out of sample),
construct-level MSE/MAE + overfit ratio versus the reference scores, and the
``summary.predict_pls_model`` object. Ports seminr-ts ``src/predict/metrics.ts``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seminr.math.named_matrix import NamedMatrix
from seminr.predict.predict_pls import PlsPrediction


def _residual_metrics(residuals: NamedMatrix) -> NamedMatrix:
    """``RMSE | MAE`` rows per column of a residual matrix."""
    rmse = np.sqrt(np.mean(residuals.values**2, axis=0))
    mae = np.mean(np.abs(residuals.values), axis=0)
    return NamedMatrix(("RMSE", "MAE"), residuals.cols, np.vstack([rmse, mae]))


@dataclass(frozen=True)
class PlsPredictItemMetrics:
    pls_in_sample: NamedMatrix
    pls_out_of_sample: NamedMatrix
    lm_in_sample: NamedMatrix
    lm_out_of_sample: NamedMatrix


def item_metrics(prediction: PlsPrediction) -> PlsPredictItemMetrics:
    """RMSE/MAE for PLS and LM predictions, in and out of sample."""
    items = prediction.items
    return PlsPredictItemMetrics(
        pls_in_sample=_residual_metrics(items.pls_in_sample_residuals),
        pls_out_of_sample=_residual_metrics(items.pls_out_of_sample_residuals),
        lm_in_sample=_residual_metrics(items.lm_in_sample_residuals),
        lm_out_of_sample=_residual_metrics(items.lm_out_of_sample_residuals),
    )


def construct_metrics(prediction: PlsPrediction) -> NamedMatrix:
    """Construct-level MSE/MAE vs the reference scores, plus the overfit ratio."""
    endogenous = prediction.model.sm_matrix.all_endogenous()
    composites = prediction.composites
    rows = ("IS_MSE", "IS_MAE", "OOS_MSE", "OOS_MAE", "overfit")
    values = np.zeros((len(rows), len(endogenous)))
    for j, construct in enumerate(endogenous):
        actual = composites.actuals_star.column(construct)
        is_diff = actual - composites.composite_in_sample.column(construct)
        oos_diff = actual - composites.composite_out_of_sample.column(construct)
        is_mse = float(np.mean(is_diff**2))
        oos_mse = float(np.mean(oos_diff**2))
        values[:, j] = [
            is_mse,
            float(np.mean(np.abs(is_diff))),
            oos_mse,
            float(np.mean(np.abs(oos_diff))),
            (oos_mse - is_mse) / is_mse,
        ]
    return NamedMatrix(rows, tuple(endogenous), values)


@dataclass(frozen=True)
class PlsPredictSummary:
    pls_in_sample: NamedMatrix
    pls_out_of_sample: NamedMatrix
    lm_in_sample: NamedMatrix
    lm_out_of_sample: NamedMatrix
    construct_error: NamedMatrix
    #: Out-of-sample PLS residuals per indicator (for error distributions).
    prediction_error: NamedMatrix


def summarize_pls_predict(prediction: PlsPrediction) -> PlsPredictSummary:
    """Summarize a PLSpredict result, as seminr's ``summary.predict_pls_model``."""
    items = item_metrics(prediction)
    return PlsPredictSummary(
        pls_in_sample=items.pls_in_sample,
        pls_out_of_sample=items.pls_out_of_sample,
        lm_in_sample=items.lm_in_sample,
        lm_out_of_sample=items.lm_out_of_sample,
        construct_error=construct_metrics(prediction),
        prediction_error=prediction.items.pls_out_of_sample_residuals,
    )
