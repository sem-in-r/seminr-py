"""Default PCG64 resampler: determinism and in-range draws (Slice 6).

The default resampler is deterministic within Python for a given seed
(documented as NOT R-identical -- exact R parity needs an injected index
matrix). Ported in spirit from ``../seminr-ts/tests/bootstrap/bootstrap.test.ts``
(mulberry32 block), adapted to numpy's PCG64 Generator.
"""

import numpy as np

from seminr.bootstrap.rng import default_resampler


def test_default_resampler_is_deterministic_for_a_seed():
    a = default_resampler(42)
    b = default_resampler(42)
    draws_a = [a(10, i).tolist() for i in range(3)]
    draws_b = [b(10, i).tolist() for i in range(3)]
    assert draws_a == draws_b


def test_default_resampler_yields_in_range_indices():
    r = default_resampler(1)
    for i in range(20):
        idx = r(15, i)
        assert idx.shape == (15,)
        assert np.all(idx >= 0)
        assert np.all(idx < 15)


def test_different_seeds_differ():
    a = default_resampler(1)(50, 0)
    b = default_resampler(2)(50, 0)
    assert not np.array_equal(a, b)
