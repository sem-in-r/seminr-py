"""Parallel PLSpredict must equal the sequential prediction EXACTLY (Slice 19).

Folds are chunked contiguously across workers and scattered back to original row
order; the result is identical to ``predict_pls`` for the same ordering/folds.
Ports the intent of seminr-ts ``predict/parallel.ts`` + ``predict/chunk.ts``.
"""

import numpy as np

from evaluate.models import m2_model, m4pi_model
from seminr.predict.predict_pls import PlsPrediction, predict_pls
from seminr.predict.techniques import predict_DA, predict_EA


def _assert_prediction_equal(a: PlsPrediction, b: PlsPrediction) -> None:
    for group in ("composites", "items"):
        ga = getattr(a, group)
        gb = getattr(b, group)
        for field in ga.__dataclass_fields__:
            ma = getattr(ga, field)
            mb = getattr(gb, field)
            assert ma.rows == mb.rows and ma.cols == mb.cols, f"{group}.{field}"
            assert np.array_equal(ma.values, mb.values, equal_nan=True), f"{group}.{field}"


def test_parallel_folds_equal_sequential_da() -> None:
    model = m2_model()
    ordering = list(range(model.data.n_obs))
    sequential = predict_pls(model, technique=predict_DA, no_folds=5, ordering=ordering)
    parallel = predict_pls(model, technique=predict_DA, no_folds=5, ordering=ordering, cores=2)
    _assert_prediction_equal(sequential, parallel)


def test_parallel_folds_equal_sequential_ea() -> None:
    model = m2_model()
    ordering = list(range(model.data.n_obs))
    sequential = predict_pls(model, technique=predict_EA, no_folds=4, ordering=ordering)
    parallel = predict_pls(model, technique=predict_EA, no_folds=4, ordering=ordering, cores=3)
    _assert_prediction_equal(sequential, parallel)


def test_parallel_folds_equal_sequential_interaction() -> None:
    model = m4pi_model()
    ordering = list(range(model.data.n_obs))
    sequential = predict_pls(model, technique=predict_DA, no_folds=5, ordering=ordering)
    parallel = predict_pls(model, technique=predict_DA, no_folds=5, ordering=ordering, cores=2)
    _assert_prediction_equal(sequential, parallel)
