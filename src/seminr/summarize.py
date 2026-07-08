"""Polymorphic ``summarize()`` dispatch across estimated-model kinds.

Mirrors seminr's S3 ``summary()`` methods. Dispatches PLS models
(``kind == "pls"``), bootstrapped models (``kind == "boot"``), PLSpredict results
(``kind == "predict_pls"``), and the covariance-based CFA/CBSEM models
(``kind == "cfa"``/``"cbsem"``). seminr-ts keeps the dispatcher in
``cbsem/summarize.ts``; this port hosts it at top level (Slice 10 decision) and
extends it with the CBSEM kinds here rather than adding a separate module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from seminr.bootstrap.summarize import PlsBootSummary, summarize_pls_boot
from seminr.cbsem.summary import (
    CbsemSummary,
    CfaSummary,
    summarize_cbsem,
    summarize_cfa,
)
from seminr.evaluate.summarize_pls import PlsSummary, summarize_pls
from seminr.predict.metrics import PlsPredictSummary, summarize_pls_predict

if TYPE_CHECKING:
    from seminr.bootstrap.bootstrap import BootModel
    from seminr.cbsem.estimate_cbsem import CbsemModel
    from seminr.cbsem.estimate_cfa import CfaModel
    from seminr.estimate.estimate_pls import PlsModel
    from seminr.predict.predict_pls import PlsPrediction


def summarize(
    model: PlsModel | BootModel | PlsPrediction | CfaModel | CbsemModel,
) -> PlsSummary | PlsBootSummary | PlsPredictSummary | CfaSummary | CbsemSummary:
    """Summarize a fitted model, dispatching on its ``kind`` discriminant."""
    if model.kind == "pls":
        return summarize_pls(model)
    if model.kind == "boot":
        return summarize_pls_boot(model)
    if model.kind == "predict_pls":
        return summarize_pls_predict(model)
    if model.kind == "cfa":
        return summarize_cfa(model)
    if model.kind == "cbsem":
        return summarize_cbsem(model)
    raise TypeError(f"Cannot summarize model of kind {model.kind!r}")
