"""lavaan model-syntax generation from mmMatrix/smMatrix/associations.

Mirrors seminr's ``lavaan_syntax.R`` rules string-for-string (byte-exactness
matters: the model string keeps its ``"\\n\\n"`` separator even when
associations are absent).
"""

from __future__ import annotations

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.associations import (
    ItemAssociations,
    association_pairs,
    has_associations,
)


def lavaanify_name(name: str) -> str:
    """Make a construct/item name lavaan-safe: ``*`` -> ``_x_``."""
    return name.replace("*", "_x_")


def unlavaanify_name(name: str) -> str:
    """Reverse of :func:`lavaanify_name` for reporting."""
    return name.replace("_x_", "*")


def _lavaan_construct(construct: str, mm_matrix: MmMatrix) -> str:
    lav_name = lavaanify_name(construct)
    if not mm_matrix.is_reflective(construct):
        raise ValueError(f"{lav_name} must be a reflective construct for a CBSEM model")
    items = [lavaanify_name(i) for i in mm_matrix.construct_items(construct)]
    lines = [f"{lav_name} =~ {' + '.join(items)}"]
    if mm_matrix.is_single_item(construct):
        # constrain error for single-item constructs
        lines.append(f"{items[0]} ~~ 0*{items[0]}")
    return "\n".join(lines)


def lavaan_mm_syntax(mm_matrix: MmMatrix) -> str:
    """``# Latent Variable Definitions`` block."""
    blocks = [_lavaan_construct(c, mm_matrix) for c in mm_matrix.all_constructs()]
    return "# Latent Variable Definitions\n" + "\n".join(blocks)


def _lavaan_regression(outcome: str, sm: SmMatrix) -> str:
    antecedents = [lavaanify_name(a) for a in sm.construct_antecedents(outcome)]
    return f"{lavaanify_name(outcome)} ~ {' + '.join(antecedents)}"


def lavaan_sm_syntax(sm: SmMatrix) -> str:
    """``# Regressions`` block."""
    lines = [_lavaan_regression(o, sm) for o in sm.all_endogenous()]
    return "# Regressions\n" + "\n".join(lines)


def lavaan_item_associations(item_associations: ItemAssociations | None) -> str | None:
    """``# Residual Covariances`` block, or ``None`` when there are no associations."""
    if not has_associations(item_associations):
        return None
    lines = [f"{a} ~~ {b}" for a, b in association_pairs(item_associations)]
    return "# Residual Covariances\n" + "\n".join(lines)


def lavaan_model_syntax(
    mm_matrix: MmMatrix,
    *,
    structural_model: SmMatrix | None = None,
    item_associations: ItemAssociations | None = None,
) -> str:
    """Full lavaan model: blocks joined by blank lines.

    Mirrors seminr's ``paste(measurement, [structural,] associations,
    sep="\\n\\n")`` exactly -- a NULL associations block still contributes its
    separator (trailing ``"\\n\\n"``), as R ``paste()`` recycles the zero-length
    argument to ``""``.
    """
    blocks = [lavaan_mm_syntax(mm_matrix)]
    if structural_model is not None and not structural_model.is_empty():
        blocks.append(lavaan_sm_syntax(structural_model))
    blocks.append(lavaan_item_associations(item_associations) or "")
    return "\n\n".join(blocks)
