"""Direct out-of-sample predict(model, test_data) parity with seminr (M12)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest

from evaluate.models import (
    m2_model,
    m4ortho_model,
    m4pi_model,
    m4ts_model,
    m5_model,
)
from helpers.fixtures import PLS_TOL, expect_matrix_close, load_fixture, load_mobi, to_matrix
from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import PlsModel
from seminr.predict.predict import predict
from seminr.predict.techniques import PredictTechnique, predict_DA, predict_EA

_MOBI = load_mobi()
_TEST_DATA = Dataset(columns=_MOBI.columns, values=_MOBI.values[:20])


@dataclass(frozen=True)
class DirectCase:
    key: str
    model: Callable[[], PlsModel]
    technique: PredictTechnique


CASES = [
    DirectCase("m2Da", m2_model, predict_DA),
    DirectCase("m2Ea", m2_model, predict_EA),
    DirectCase("m4piDa", m4pi_model, predict_DA),
    DirectCase("m4orthoDa", m4ortho_model, predict_DA),
    DirectCase("m4tsDa", m4ts_model, predict_DA),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.key)
def test_direct_predict_parity(case: DirectCase) -> None:
    expected = load_fixture("M12_direct_predict")[case.key]
    pred = predict(case.model(), _TEST_DATA, technique=case.technique)
    expect_matrix_close(
        pred.predicted_items, to_matrix(expected["predictedItems"]), PLS_TOL, "predictedItems"
    )
    expect_matrix_close(
        pred.item_residuals, to_matrix(expected["itemResiduals"]), PLS_TOL, "itemResiduals"
    )
    expect_matrix_close(
        pred.predicted_composite_scores,
        to_matrix(expected["predictedCompositeScores"]),
        PLS_TOL,
        "predictedCompositeScores",
    )
    expect_matrix_close(
        pred.composite_residuals,
        to_matrix(expected["compositeResiduals"]),
        PLS_TOL,
        "compositeResiduals",
    )
    expect_matrix_close(pred.actual_star, to_matrix(expected["actualStar"]), PLS_TOL, "actualStar")


def test_direct_predict_refuses_higher_order() -> None:
    with pytest.raises(ValueError, match="higher-order"):
        predict(m5_model(), _TEST_DATA)


def test_direct_predict_rejects_mixed_interaction_methods() -> None:
    from seminr import (
        composite,
        constructs,
        estimate_pls,
        interaction_term,
        multi_items,
        orthogonal,
        paths,
        product_indicator,
        relationships,
    )

    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        interaction_term("Image", "Expectation", product_indicator),
        interaction_term("Image", "Value", orthogonal),
    )
    sm = relationships(
        paths(
            ["Image", "Expectation", "Value", "Image*Expectation", "Image*Value"],
            "Satisfaction",
        )
    )
    model = estimate_pls(_MOBI, mm, sm)
    with pytest.raises(ValueError, match="Mixed interaction methods"):
        predict(model, _TEST_DATA)


def test_direct_predict_rejects_bad_test_row_indices() -> None:
    model = m2_model()
    two_rows = Dataset(columns=_MOBI.columns, values=_MOBI.values[:2])
    with pytest.raises(ValueError, match=r"testRowIndices|test_row_indices"):
        predict(model, two_rows, test_row_indices=[0, 99999])
    with pytest.raises(ValueError, match=r"testRowIndices|test_row_indices"):
        predict(model, two_rows, test_row_indices=[1, 1])
    with pytest.raises(ValueError, match=r"testRowIndices|test_row_indices"):
        predict(model, two_rows, test_row_indices=[0])
