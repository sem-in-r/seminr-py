"""Parallel bootstrap replication over a spawn-based process pool (Slice 19).

Replication indices are generated up-front on the main thread (so the seed /
resampler / injected-index parity target is unchanged) and chunked contiguously
across workers; the concatenation of chunk results is bit-identical to the
sequential ``[boot_replication(model, idx) for idx in indices]``. Ports seminr-ts
``bootstrap/parallel.ts`` + ``bootstrap/chunk.ts``, adapted from Web Workers to
``concurrent.futures.ProcessPoolExecutor``.

The worker request is plain picklable data: the estimation spec serialized *by
name* (:func:`serialize_estimation_spec`), the raw data, the structural model,
and this chunk's 0-based index arrays. The worker rebuilds the measurement model
(custom interaction methods / missing strategies raise on the main thread before
any process is spawned) and runs :func:`run_replication` -- the same code path
the sequential bootstrap uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from seminr.bootstrap.bootstrap import BootReplication, run_replication
from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import PlsModel
from seminr.model.sm_matrix import SmMatrix
from seminr.workers.pool import chunk_contiguously, run_chunks
from seminr.workers.spec import (
    SerializedEstimationSpec,
    estimation_inputs,
    serialize_estimation_spec,
)


@dataclass(frozen=True)
class BootstrapChunkRequest:
    """One worker's unit of work: plain picklable data (no closures)."""

    spec: SerializedEstimationSpec
    rawdata: Dataset
    structural_model: SmMatrix
    #: 0-based resample row indices, one array per replication in this chunk.
    indices: list[npt.NDArray[np.intp]]


def run_bootstrap_chunk(request: BootstrapChunkRequest) -> list[BootReplication | None]:
    """Run every replication of one chunk (executed in a worker process)."""
    inputs = estimation_inputs(request.spec)
    return [
        run_replication(
            request.rawdata,
            inputs.measurement_model,
            request.structural_model,
            inputs.options,
            np.asarray(idx, dtype=np.intp),
        )
        for idx in request.indices
    ]


def run_parallel_replications(
    model: PlsModel,
    index_arrays: list[npt.NDArray[np.intp]],
    cores: int,
) -> list[BootReplication | None]:
    """Fan replications out across ``cores`` workers, preserving order.

    Serialization happens once on the main thread, so a custom interaction
    method / missing strategy raises here (a clear error) rather than inside a
    worker.
    """
    spec = serialize_estimation_spec(model)
    chunks = chunk_contiguously(index_arrays, cores)
    requests = [
        BootstrapChunkRequest(
            spec=spec,
            rawdata=model.rawdata,
            structural_model=model.structural_model,
            indices=chunk,
        )
        for chunk in chunks
    ]
    responses = run_chunks(run_bootstrap_chunk, requests, min(cores, len(requests)))
    return [rep for response in responses for rep in response]
