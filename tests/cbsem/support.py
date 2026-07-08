"""Shared helpers for CBSEM parity tests.

Ports ``../seminr-ts/tests/cbsem/helpers.ts``: fixture-parTable tuple extraction
and the estimated free-parameter vector ordered by lavaan free index. The
``expect_testthat_equal`` comparator itself lives in ``tests/helpers/fixtures.py``.
"""

from __future__ import annotations

from typing import Any


def fixture_par_table(fixture: dict[str, Any], key: str = "ml") -> dict[str, Any]:
    """The ``parTable`` record of a fixture's ``ml``/``mlr`` block."""
    return fixture[key]["parTable"]


def fixture_tuples(fixture: dict[str, Any], key: str = "ml") -> list[tuple[str, str, str, int]]:
    """``(lhs, op, rhs, free)`` tuples in parameter-table row order."""
    pt = fixture_par_table(fixture, key)
    return [(pt["lhs"][i], pt["op"][i], pt["rhs"][i], pt["free"][i]) for i in range(len(pt["lhs"]))]


def fixture_free_estimates(fixture: dict[str, Any], key: str = "ml") -> list[float]:
    """The estimated free-parameter vector theta-hat, ordered by lavaan free index."""
    pt = fixture_par_table(fixture, key)
    pairs: list[tuple[int, float]] = []
    for i in range(len(pt["free"])):
        free = pt["free"][i]
        if free > 0:
            pairs.append((free, float(pt["est"][i])))
    pairs.sort(key=lambda p: p[0])
    return [est for _, est in pairs]
