"""Tests for associations()/item_errors() (specify_associations.R)."""

from __future__ import annotations

from seminr.specify.associations import (
    association_items,
    association_pairs,
    associations,
    has_associations,
    item_errors,
)


class TestItemErrors:
    def test_expands_cartesian_product_items_a_fastest_each_pair_sorted(self) -> None:
        # R: expand.grid(c("PERQ1","PERQ2"), "CUEX3") then row-sort
        assert item_errors(["PERQ1", "PERQ2"], "CUEX3") == [
            ("CUEX3", "PERQ1"),
            ("CUEX3", "PERQ2"),
        ]

    def test_accepts_single_strings_on_both_sides(self) -> None:
        assert item_errors("IMAG1", "CUEX2") == [("CUEX2", "IMAG1")]

    def test_dedupes_pairs_that_sort_to_the_same_row(self) -> None:
        # R: item_errors(c("a1","a2"), c("a1","a2")) -> (a1,a1),(a1,a2),(a2,a2)
        assert item_errors(["a1", "a2"], ["a1", "a2"]) == [
            ("a1", "a1"),
            ("a1", "a2"),
            ("a2", "a2"),
        ]


class TestAssociations:
    def test_concatenates_item_errors_blocks_in_order(self) -> None:
        assert associations(
            item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2")
        ) == [
            ("CUEX3", "PERQ1"),
            ("CUEX3", "PERQ2"),
            ("CUEX2", "IMAG1"),
        ]

    def test_returns_empty_list_for_no_arguments(self) -> None:
        assert associations() == []


class TestAssociationAccessors:
    am = associations(item_errors(["PERQ1", "PERQ2"], "CUEX3"), item_errors("IMAG1", "CUEX2"))

    def test_has_associations_false_for_empty_and_none(self) -> None:
        assert has_associations(self.am) is True
        assert has_associations([]) is False
        assert has_associations(None) is False

    def test_association_pairs_normalizes_none_to_empty(self) -> None:
        assert association_pairs(self.am) == self.am
        assert association_pairs(None) == []

    def test_association_items_in_pair_appearance_order_deduped(self) -> None:
        assert association_items(self.am) == ["CUEX3", "PERQ1", "PERQ2", "CUEX2", "IMAG1"]
        assert association_items(None) == []
