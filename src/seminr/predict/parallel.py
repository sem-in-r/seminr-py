"""Parallel PLSpredict folds over a spawn-based process pool (Slice 19).

Folds are chunked contiguously across workers and scattered back to original row
order by :func:`assemble_prediction`; the result is identical to the sequential
``predict_pls`` for the same ordering/folds. Ports seminr-ts ``predict/parallel.ts``
+ ``predict/chunk.ts``, adapted to ``concurrent.futures.ProcessPoolExecutor``.

The worker request carries plain picklable data: the estimation spec serialized
*by name*, the full estimation data, the structural model, the technique name,
the non-interaction variable list, the endogenous constructs, and this chunk's
fold specs. The worker rebuilds the fold context and runs :func:`run_predict_fold`
-- the same code path the sequential predict uses.
"""

from __future__ import annotations

from dataclasses import dataclass

from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import PlsModel
from seminr.model.sm_matrix import SmMatrix
from seminr.predict.predict_pls import (
    PredictFoldContext,
    PredictFoldResult,
    PredictFoldSpec,
    PredictPlan,
    run_predict_fold,
)
from seminr.predict.techniques import (
    PredictTechniqueName,
    predict_technique_from_name,
    predict_technique_name,
)
from seminr.workers.pool import chunk_contiguously, run_chunks
from seminr.workers.spec import (
    SerializedEstimationSpec,
    estimation_inputs,
    serialize_estimation_spec,
)


@dataclass(frozen=True)
class PredictChunkRequest:
    """One worker's unit of work: plain picklable data (no closures)."""

    spec: SerializedEstimationSpec
    data: Dataset
    structural_model: SmMatrix
    technique: PredictTechniqueName
    no_int_vars: list[str]
    endogenous: list[str]
    folds: list[PredictFoldSpec]


def run_predict_chunk(request: PredictChunkRequest) -> list[PredictFoldResult]:
    """Run every fold of one chunk (executed in a worker process)."""
    inputs = estimation_inputs(request.spec)
    context = PredictFoldContext(
        data=request.data,
        measurement_model=inputs.measurement_model,
        structural_model=request.structural_model,
        technique=predict_technique_from_name(request.technique),
        no_int_vars=request.no_int_vars,
        endogenous=request.endogenous,
        inner_weights=inputs.options.inner_weights,
        missing=inputs.options.missing,
        missing_value=inputs.options.missing_value,
        max_it=inputs.options.max_it,
        stop_criterion=inputs.options.stop_criterion,
    )
    return [run_predict_fold(context, fold) for fold in request.folds]


def run_parallel_folds(model: PlsModel, plan: PredictPlan, cores: int) -> list[PredictFoldResult]:
    """Fan folds out across ``cores`` workers, preserving fold order.

    Serialization happens once on the main thread, so a custom interaction
    method / missing strategy / prediction technique raises here rather than
    inside a worker.
    """
    spec = serialize_estimation_spec(model)
    technique = predict_technique_name(plan.technique)
    chunks = chunk_contiguously(plan.fold_specs, cores)
    requests = [
        PredictChunkRequest(
            spec=spec,
            data=model.data,
            structural_model=model.sm_matrix,
            technique=technique,
            no_int_vars=plan.no_int_vars,
            endogenous=plan.endogenous,
            folds=chunk,
        )
        for chunk in chunks
    ]
    responses = run_chunks(run_predict_chunk, requests, min(cores, len(requests)))
    return [fold for response in responses for fold in response]
