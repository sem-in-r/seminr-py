"""Higher-order construct unit tests (Slice 8.1a).

Ported from ``../seminr-ts/tests/estimate/higherOrder.test.ts``. Covers
``expand_hoc_to_locs`` (rewiring HOC antecedent/outcome paths to its dimensions,
including the no-antecedent case) and ``prepare_higher_order_model`` (appending
first-stage dimension scores to the estimation data).
"""

from helpers.fixtures import load_mobi
from seminr.estimate.higher_order import expand_hoc_to_locs, prepare_higher_order_model
from seminr.estimate.schemes import path_weighting
from seminr.model.sm_matrix import SmMatrix
from seminr.specify.constructs import (
    composite,
    constructs,
    higher_composite,
    multi_items,
    single_item,
)
from seminr.specify.relationships import SMRow, paths, relationships

_mobi = load_mobi()
_hoc = higher_composite("S", ["A", "B"])


def test_expand_rewires_antecedent_and_outcome_paths():
    sm = SmMatrix.from_rows(relationships(paths("E", "S"), paths("S", "C")))
    expanded = expand_hoc_to_locs(_hoc, sm)
    assert expanded.dimensions == ["A", "B"]
    assert expanded.sm.to_rows() == [
        SMRow("E", "A"),
        SMRow("E", "B"),
        SMRow("A", "C"),
        SMRow("B", "C"),
    ]


def test_expand_leaves_antecedent_side_intact_without_paths_into_hoc():
    sm = SmMatrix.from_rows(relationships(paths("S", "C")))
    expanded = expand_hoc_to_locs(_hoc, sm)
    assert expanded.sm.to_rows() == [SMRow("A", "C"), SMRow("B", "C")]


def _m5_mm():
    return constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        higher_composite("Satisfaction", ["Image", "Value"]),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )


def _m5_sm():
    return SmMatrix.from_rows(
        relationships(
            paths(["Expectation", "Quality"], "Satisfaction"),
            paths("Satisfaction", ["Complaints", "Loyalty"]),
        )
    )


def test_prepare_appends_dimension_score_columns():
    from seminr.estimate.data import select_columns
    from seminr.model.mm_matrix import measurement_model_items

    mm = _m5_mm()
    data = select_columns(_mobi, measurement_model_items(mm))
    result = prepare_higher_order_model(data, mm, _m5_sm(), path_weighting, 300, 7)
    assert "Image" in result.data.columns
    assert "Value" in result.data.columns
    assert result.data.values.shape[1] == len(result.data.columns)
    assert "Image" in result.first_stage_model.constructs
    # the first-stage structural model no longer contains the HOC itself
    assert "Satisfaction" not in result.first_stage_model.constructs
