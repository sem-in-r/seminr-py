"""Failing tests for the structural-model DSL (Slice 3.1b).

Ported from ``../seminr-ts/tests/specify/relationships.test.ts``. R's
``paths(from = ..., to = ...)`` becomes ``paths(from_=..., to=...)`` because
``from`` is a Python keyword; positional use is unchanged.
"""

from seminr.specify.relationships import SMRow, paths, relationships


def test_paths_single_pair() -> None:
    assert paths("Image", "Satisfaction") == [SMRow("Image", "Satisfaction")]


def test_paths_expands_with_from_varying_fastest() -> None:
    # R expand.grid order: the `from` vector varies fastest.
    assert paths(["A", "B"], ["X", "Y"]) == [
        SMRow("A", "X"),
        SMRow("B", "X"),
        SMRow("A", "Y"),
        SMRow("B", "Y"),
    ]


def test_paths_accepts_from_keyword() -> None:
    assert paths(from_=["A", "B"], to="X") == paths(["A", "B"], "X")
    assert paths(from_="A", to=["X", "Y"]) == paths("A", ["X", "Y"])


def test_relationships_concatenates_path_groups() -> None:
    sm = relationships(
        paths(["Image", "Expectation"], "Satisfaction"),
        paths("Satisfaction", "Loyalty"),
    )
    assert sm == [
        SMRow("Image", "Satisfaction"),
        SMRow("Expectation", "Satisfaction"),
        SMRow("Satisfaction", "Loyalty"),
    ]
