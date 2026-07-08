"""Spawn-safe process-pool plumbing for the parallel variants.

Contiguous chunking (so the flattened results preserve replication/fold order)
and an order-preserving ``ProcessPoolExecutor`` driver that pins the ``spawn``
start method for macOS/Windows determinism (no fork-inherited state). Mirrors
seminr-ts ``workers/pool.ts``, adapted from Web Workers to multiprocessing.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

_Request = TypeVar("_Request")
_Response = TypeVar("_Response")


def default_worker_count() -> int:
    """A sensible default worker count: CPU count minus one, at least one."""
    cpus = os.cpu_count() or 1
    return max(1, cpus - 1)


def chunk_contiguously(items: Sequence[_Request], parts: int) -> list[list[_Request]]:
    """Split into ``parts`` contiguous chunks whose sizes differ by at most one.

    Empty chunks are dropped (so ``parts > len(items)`` yields ``len(items)``
    singletons). Contiguity + drop-empty guarantees the concatenation of chunk
    results equals the sequential order.
    """
    length = len(items)
    chunks: list[list[_Request]] = []
    for p in range(parts):
        start = (p * length) // parts
        end = ((p + 1) * length) // parts
        if end > start:
            chunks.append(list(items[start:end]))
    return chunks


def run_chunks(
    task: Callable[[_Request], _Response],
    requests: Sequence[_Request],
    cores: int,
) -> list[_Response]:
    """Run ``task`` over ``requests`` on a spawn-based pool, preserving order.

    ``task`` must be an importable module-level function and every request/response
    picklable. ``ProcessPoolExecutor.map`` yields results in request order.
    """
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=cores, mp_context=ctx) as executor:
        return list(executor.map(task, requests))
