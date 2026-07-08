"""Shared ECSI-on-mobi model specifications for the benchmark + equivalence harnesses.

Mirrors ``../seminr-ts/benchmark/run.ts`` / ``equivalence.ts`` model structures so the
Python numbers land beside the TypeScript ones. Both harnesses import from here so
the composite / PLSc / mode-B / interaction / HOC specs are defined exactly once.
"""

from __future__ import annotations

import numpy as np

from seminr import (
    composite,
    constructs,
    higher_composite,
    interaction_term,
    mode_B,
    multi_items,
    orthogonal,
    paths,
    reflective,
    relationships,
    single_item,
)
from seminr.datasets import load_mobi
from seminr.estimate.data import Dataset


def mobi_data() -> Dataset:
    """The bundled 250x24 mobi dataset."""
    return load_mobi()


def mobi_sm():
    """The canonical ECSI structural model."""
    return relationships(
        paths("Image", ["Expectation", "Satisfaction", "Loyalty"]),
        paths("Expectation", ["Quality", "Value", "Satisfaction"]),
        paths("Quality", ["Value", "Satisfaction"]),
        paths("Value", ["Satisfaction"]),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
        paths("Complaints", "Loyalty"),
    )


def mobi_mm():
    """ECSI composite measurement model (mode A default)."""
    return constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )


def mobi_mm_plsc():
    """ECSI reflective measurement model (triggers PLSc)."""
    return constructs(
        reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
        reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        reflective("Value", multi_items("PERV", [1, 2])),
        reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        reflective("Complaints", single_item("CUSCO")),
        reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )


def mobi_mm_mode_b():
    """ECSI composite model with mode-B constructs (regression weights)."""
    return constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5]), mode_B),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7]), mode_B),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )


def interaction_mm(method=orthogonal):
    """ECSI composite model with an Image*Expectation interaction term."""
    return constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
        interaction_term("Image", "Expectation", method),
    )


def interaction_sm():
    """Structural model matching :func:`interaction_mm` (adds the interaction path)."""
    return relationships(
        paths("Image", ["Expectation", "Satisfaction", "Loyalty"]),
        paths("Expectation", ["Quality", "Value", "Satisfaction"]),
        paths("Quality", ["Value", "Satisfaction"]),
        paths("Value", ["Satisfaction"]),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
        paths("Complaints", "Loyalty"),
        paths("Image*Expectation", "Satisfaction"),
    )


def hoc_mm():
    """ECSI model with a higher-order composite Satisfaction over Image + Value."""
    return constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        higher_composite("Satisfaction", ["Image", "Value"]),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )


def hoc_sm():
    """Structural model matching :func:`hoc_mm`."""
    return relationships(
        paths(["Expectation", "Quality"], "Satisfaction"),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
    )


def cuex1_below_8(data: Dataset) -> np.ndarray:
    """MGA split condition: rows whose CUEX1 indicator is below 8 (group 1)."""
    col = data.values[:, data.columns.index("CUEX1")]
    return col < 8


def make_large_n(n: int, *, seed: int = 123) -> Dataset:
    """Synthetic large-N dataset: resample mobi rows with light Gaussian jitter.

    Seeded and reproducible. Values differ from seminr-ts' generator (different RNG);
    only the shape (n x 24, same columns) matches -- this scenario measures raw
    estimation throughput at scale, not cross-runtime numeric parity.
    """
    mobi = load_mobi()
    rng = np.random.default_rng(seed)
    src = mobi.values
    idx = rng.integers(0, src.shape[0], size=n)
    values = src[idx] + 0.1 * rng.standard_normal((n, src.shape[1]))
    return Dataset(columns=mobi.columns, values=np.ascontiguousarray(values))
