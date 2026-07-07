"""Lavaan-syntax import, as seminr's experimental ``csem2seminr``/``lavaan2seminr``.

seminr (import_lavaan_syntax.R:28-92) delegates parsing to ``lavaan::lavaanify``;
this is a minimal parser for the three operators it needs: ``<~`` statements
become mode-B composites (the cSEM convention), ``=~`` statements reflective
constructs, and ``~`` statements structural paths, bundled via ``specify_model``.
Like seminr, parameter constraints/labels and item associations are not
supported, and ``~~`` (covariance) statements are silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from seminr.specify.constructs import (
    MeasurementModel,
    composite,
    mode_B,
    reflective,
)
from seminr.specify.relationships import SMRow
from seminr.specify.specify_model import SpecifiedModel, specify_model

#: Ordered so composite operators match before the bare ``~`` they contain.
_OPERATORS = ("=~", "<~", "~~", "~")

_UNSUPPORTED = re.compile(r"[\s*]")


@dataclass(frozen=True)
class _Statement:
    lhs: str
    op: str
    rhs: list[str]


def _to_statements(lav_syntax: str) -> list[_Statement]:
    lines = [re.sub(r"#.*$", "", line).strip() for line in re.split(r"[\n;]", lav_syntax)]

    # Merge continuations: a statement continues past a trailing operator/plus,
    # or onto a line that starts with "+".
    merged: list[str] = []
    for line in lines:
        if line == "":
            continue
        if merged and (re.search(r"[+~]$", merged[-1]) or line.startswith("+")):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)

    statements: list[_Statement] = []
    for statement in merged:
        op = next((c for c in _OPERATORS if c in statement), None)
        if op is None:
            raise ValueError(f"No lavaan operator (=~, <~, ~) in statement: {statement}")
        at = statement.index(op)
        lhs = statement[:at].strip()
        rhs = [term.strip() for term in statement[at + len(op) :].split("+") if term.strip() != ""]
        for name in [lhs, *rhs]:
            if name == "" or _UNSUPPORTED.search(name):
                raise ValueError(
                    f'Unsupported lavaan syntax near "{name}": '
                    "parameter constraints/labels are not supported"
                )
        statements.append(_Statement(lhs=lhs, op=op, rhs=rhs))
    return statements


def _group_by_construct(statements: list[_Statement]) -> dict[str, list[str]]:
    """Collect rhs terms per unique lhs, preserving first-appearance order."""
    groups: dict[str, list[str]] = {}
    for s in statements:
        groups.setdefault(s.lhs, []).extend(s.rhs)
    return groups


def csem2seminr(lav_syntax: str) -> SpecifiedModel:
    """Convert cSEM-style lavaan syntax into a seminr model, as ``csem2seminr()``."""
    statements = _to_statements(lav_syntax)

    composites = _group_by_construct([s for s in statements if s.op == "<~"])
    reflectives = _group_by_construct([s for s in statements if s.op == "=~"])

    measurement_model: MeasurementModel = [
        *(composite(name, items, mode_B) for name, items in composites.items()),
        *(reflective(name, items) for name, items in reflectives.items()),
    ]

    structural_model: list[SMRow] = [
        SMRow(source=source, target=s.lhs) for s in statements if s.op == "~" for source in s.rhs
    ]

    return specify_model(measurement_model, structural_model)


#: Alias of :func:`csem2seminr`, as seminr's ``lavaan2seminr``.
#: WARNING (as in seminr): does not parse all lavaan syntax.
lavaan2seminr = csem2seminr
