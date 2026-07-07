"""Model-specification checks (evaluate_model.R:63-101, evaluate_warnings.R).

``assess_model_specification`` mirrors seminr's pre-estimation validation and
raises on the first problem found. Missing-data reporting (a data-level warning)
lands with the estimation slice.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from seminr.model.mm_matrix import MmMatrix
from seminr.model.sm_matrix import SmMatrix, is_interaction
from seminr.specify.constructs import MeasurementModel, construct_specs


def assess_model_specification(
    measurement_model: MeasurementModel,
    structural_model: SmMatrix,
    data_columns: Sequence[str],
) -> None:
    """Validate a model specification before estimation.

    Raises :class:`ValueError` on the first problem found: a structural
    construct absent from the measurement model, a construct/indicator name
    collision, an indicator missing from the data columns, or an interaction
    whose IV and moderator are not both specified as direct effects.
    """
    specs = construct_specs(measurement_model)
    mm_construct_names = {s.name for s in specs}
    sm_constructs = [c for c in structural_model.construct_names() if not is_interaction(c)]

    if not all(c in mm_construct_names for c in sm_constructs):
        raise ValueError(
            "Some construct names in the structural model were not found in the measurement "
            "model. Please confirm that all construct names are correctly spelled and "
            "specified. Model cannot be estimated."
        )

    mm_items = {item for s in specs for item in s.items}
    if any(c in mm_items for c in sm_constructs):
        raise ValueError(
            "Some construct names are the same as indicator/item names. Construct names must "
            "not collide with indicator names. Model cannot be estimated."
        )

    # Only measured (lower-order, non-HOC) items must exist as data columns.
    column_set = set(data_columns)
    hoc_names = {s.name for s in specs if s.method == "two_stage"}
    measured_items = [
        item for s in specs if s.method != "two_stage" for item in s.items if item not in hoc_names
    ]
    if not all(item in column_set for item in measured_items):
        raise ValueError(
            "There is a mismatch in the names of your indicators and data. Please confirm the "
            "indicator names and data column names match. Model cannot be estimated."
        )

    for interaction in structural_model.all_interactions():
        star = interaction.index("*")
        iv = interaction[:star]
        moderator = interaction[star + 1 :]
        for outcome in structural_model.construct_targets(interaction):
            antecedents = structural_model.construct_antecedents(outcome)
            if iv not in antecedents or moderator not in antecedents:
                raise ValueError(
                    "It appears that you have not specified both IV and MV as direct effects in "
                    "the structural model. Model cannot be estimated."
                )


def validate_single_item_mode_b(mm_matrix: MmMatrix) -> None:
    """Error on single-item mode B constructs, as ``warning_single_item_formative()``."""
    for construct in mm_matrix.all_constructs():
        if mm_matrix.is_single_item(construct) and mm_matrix.construct_mode(construct) == "B":
            raise ValueError("You cannot define a single item construct as mode B")


def missing_data_report(
    values: npt.ArrayLike,
    column_names: Sequence[str],
    mm_matrix: MmMatrix,
) -> str:
    """Report incomplete rows over the measured (lower-order) items (evaluate_warnings.R).

    seminr reports on the estimation data *after* the missing-data strategy has
    run: it lists the 1-based rows still holding a NaN in any measured item
    column, or confirms all observations are valid. HOC dimension columns and
    interaction items are excluded.
    """
    item_set = {
        item
        for c in mm_matrix.all_constructs()
        if mm_matrix.construct_mode(c) not in ("HOCA", "HOCB")
        for item in mm_matrix.construct_items(c)
        if "*" not in item
    }
    arr = np.asarray(values, dtype=np.float64)
    col_idx = [i for i, name in enumerate(column_names) if name in item_set]

    # 1-based indices of rows still holding a NaN in any measured item column,
    # in ascending order. Vectorized (one isnan pass) rather than per-row, which
    # matters because every estimate_pls -- and thus every bootstrap replication
    # -- calls this; the row list, and so the string, is identical either way.
    if col_idx:
        row_has_nan = np.isnan(arr[:, col_idx]).any(axis=1)
        incomplete = [int(r) + 1 for r in np.flatnonzero(row_has_nan)]
    else:
        incomplete = []
    n = arr.shape[0]
    if not incomplete:
        return f"All {n} observations are valid."
    return (
        f"Data rows {', '.join(str(r) for r in incomplete)} contain missing values "
        "and will be omitted.\n"
        f"Total number of complete cases: {n - len(incomplete)}"
    )
