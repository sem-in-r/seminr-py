"""Failing tests for SmMatrix (Slice 3.1b).

Ported from ``../seminr-ts/tests/model/smMatrix.test.ts``, adapted to a frozen
Python value class.
"""

from seminr.model.sm_matrix import SmMatrix, is_interaction
from seminr.specify.relationships import SMRow, paths, relationships

# Image -> Expectation -> Satisfaction; Image -> Satisfaction -> Loyalty
rows = relationships(
    paths("Image", ["Expectation", "Satisfaction"]),
    paths("Expectation", "Satisfaction"),
    paths("Satisfaction", "Loyalty"),
)
sm = SmMatrix.from_rows(rows)


def test_all_endogenous() -> None:
    assert sm.all_endogenous() == ["Expectation", "Satisfaction", "Loyalty"]


def test_all_exogenous() -> None:
    assert sm.all_exogenous() == ["Image", "Expectation", "Satisfaction"]


def test_only_exogenous_and_only_endogenous() -> None:
    assert sm.only_exogenous() == ["Image"]
    assert sm.only_endogenous() == ["Loyalty"]


def test_construct_antecedents_in_path_order() -> None:
    assert sm.construct_antecedents("Satisfaction") == ["Image", "Expectation"]


def test_construct_targets() -> None:
    assert sm.construct_targets("Image") == ["Expectation", "Satisfaction"]


def test_construct_names_sources_then_targets_unique() -> None:
    assert sm.construct_names() == ["Image", "Expectation", "Satisfaction", "Loyalty"]


def test_has_path() -> None:
    assert sm.has_path("Image", "Satisfaction") is True
    assert sm.has_path("Satisfaction", "Image") is False


def test_is_empty() -> None:
    assert sm.is_empty() is False
    assert SmMatrix.from_rows([]).is_empty() is True


def test_is_interaction_predicate() -> None:
    assert is_interaction("Image*Expectation") is True
    assert is_interaction("Image") is False


def test_all_interactions_and_has_interactions() -> None:
    sm_int = SmMatrix.from_rows(
        relationships(paths(["Image", "Expectation", "Image*Expectation"], "Satisfaction"))
    )
    assert sm_int.all_interactions() == ["Image*Expectation"]
    assert sm.all_interactions() == []
    assert sm_int.has_interactions() is True
    assert sm.has_interactions() is False


def test_remove_paths_to_is_functional() -> None:
    pruned = sm.remove_paths_to(["Loyalty"])
    assert pruned.to_rows() == [r for r in rows if r.target != "Loyalty"]
    assert sm.construct_targets("Satisfaction") == ["Loyalty"]


def test_remove_paths_from_is_functional() -> None:
    pruned = sm.remove_paths_from(["Image"])
    assert pruned.to_rows() == [r for r in rows if r.source != "Image"]


def test_remove_path_single() -> None:
    pruned = sm.remove_path("Image", "Satisfaction")
    assert pruned.has_path("Image", "Satisfaction") is False
    assert pruned.has_path("Image", "Expectation") is True


def test_keep_paths_from() -> None:
    kept = sm.keep_paths_from(["Image", "Expectation"])
    assert kept.to_rows() == [r for r in rows if r.source != "Satisfaction"]
    assert sm.to_rows() == list(rows)


def test_append_paths() -> None:
    extended = sm.append_paths(paths("Loyalty", "Complaints"))
    assert extended.to_rows() == [*rows, SMRow("Loyalty", "Complaints")]
    assert sm.to_rows() == list(rows)


def test_map_names_renames() -> None:
    sm_int = SmMatrix.from_rows(
        relationships(paths(["Image", "Image*Expectation"], "Satisfaction"))
    )
    renamed = sm_int.map_names(lambda name: name.replace("*", "_x_"))
    assert renamed.all_exogenous() == ["Image", "Image_x_Expectation"]
    assert sm_int.all_exogenous() == ["Image", "Image*Expectation"]


def test_from_normalizes_rows_or_instance() -> None:
    assert SmMatrix.from_(rows).to_rows() == list(rows)
    assert SmMatrix.from_(sm) is sm
