"""Inter-item error-covariance specification for CBSEM/CFA (specify_associations.R).

Mirrors seminr's ``associations()`` and ``item_errors()``: item pairs whose
error terms covary, each pair sorted alphabetically (as R's row sort) and
deduplicated, concatenated across blocks (R ``rbind``).
"""

from __future__ import annotations

from collections.abc import Sequence

#: A pair of items whose error terms covary (sorted alphabetically).
ItemPair = tuple[str, str]
ItemAssociations = list[ItemPair]


def _as_list(items: str | Sequence[str]) -> list[str]:
    return [items] if isinstance(items, str) else list(items)


def item_errors(
    items_a: str | Sequence[str],
    items_b: str | Sequence[str],
) -> ItemAssociations:
    """All pairs between two item sets, each pair sorted, duplicates removed.

    R ``expand.grid``: ``items_a`` varies fastest.
    """
    a = _as_list(items_a)
    b = _as_list(items_b)
    out: ItemAssociations = []
    seen: set[tuple[str, str]] = set()
    for item_b in b:
        for item_a in a:
            lo, hi = sorted([item_a, item_b])
            pair = (lo, hi)
            if pair not in seen:
                seen.add(pair)
                out.append(pair)
    return out


def associations(*blocks: ItemAssociations) -> ItemAssociations:
    """Concatenate ``item_errors`` blocks in order (R ``rbind``)."""
    out: ItemAssociations = []
    for block in blocks:
        out.extend(block)
    return out


def has_associations(item_associations: ItemAssociations | None) -> bool:
    """Whether any item-error association is specified."""
    return bool(item_associations)


def association_pairs(item_associations: ItemAssociations | None) -> ItemAssociations:
    """The association pairs, normalizing ``None`` to an empty list."""
    return item_associations if item_associations else []


def association_items(item_associations: ItemAssociations | None) -> list[str]:
    """Unique items involved in associations, in pair appearance order."""
    items: list[str] = []
    seen: set[str] = set()
    for a, b in association_pairs(item_associations):
        for item in (a, b):
            if item not in seen:
                seen.add(item)
                items.append(item)
    return items
