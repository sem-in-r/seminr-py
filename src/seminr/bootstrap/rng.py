"""Seedable resampling for the bootstrap (Resampler protocol + default PCG64).

The default resampler draws ``n`` row indices with replacement per replication
from a single ``numpy.random.Generator(PCG64(seed))``. It is deterministic
within Python for a given seed but is **NOT** identical to R's Mersenne-Twister:
exact R parity requires injecting an index matrix (see
:func:`seminr.bootstrap.bootstrap.bootstrap_model`).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt


class Resampler(Protocol):
    """Produces the 0-based row indices for one bootstrap replication."""

    def __call__(self, n: int, replication: int) -> npt.NDArray[np.intp]: ...


def default_resampler(seed: int) -> Resampler:
    """Default resampler: ``n`` draws with replacement from a seeded PCG64 stream.

    A single generator is advanced across replications, so the whole plan is
    reproducible for a given seed regardless of ``nboot`` (indices are generated
    in replication order). Documented as not R-identical (see module docstring).
    """
    generator = np.random.Generator(np.random.PCG64(seed))

    def resample(n: int, replication: int) -> npt.NDArray[np.intp]:
        return generator.integers(0, n, size=n, dtype=np.intp)

    return resample
