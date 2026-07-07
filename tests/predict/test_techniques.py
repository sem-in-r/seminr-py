"""Unit tests for PLSpredict fold binning and prediction techniques."""

from __future__ import annotations

import numpy as np
import pytest

from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import SmMatrix
from seminr.predict.predict_pls import cut_folds
from seminr.predict.techniques import (
    construct_order,
    predict_DA,
    predict_EA,
    predict_technique_from_name,
    predict_technique_name,
)
from seminr.specify.relationships import paths, relationships


def test_cut_folds_contiguous_blocks() -> None:
    # R's cut(seq(1,10), breaks=2): first five rows fold 1, last five fold 2.
    assert cut_folds(10, 2) == [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]


def test_cut_folds_loocv() -> None:
    assert cut_folds(4, 4) == [1, 2, 3, 4]


def test_construct_order_topological() -> None:
    sm = SmMatrix.from_(relationships(paths("A", "B"), paths("B", "C")))
    assert construct_order(sm) == ["B", "C"]


def test_predict_da_keeps_exogenous_and_projects_endogenous() -> None:
    sm = SmMatrix.from_(relationships(paths("A", "B")))
    path_coef = NamedMatrix(("A", "B"), ("A", "B"), np.array([[0.0, 0.5], [0.0, 0.0]]))
    scores = NamedMatrix(("1", "2"), ("A", "B"), np.array([[2.0, 9.0], [4.0, 9.0]]))
    out = predict_DA(sm, path_coef, scores)
    assert out.column("A").tolist() == [2.0, 4.0]  # exogenous kept
    assert out.column("B").tolist() == [1.0, 2.0]  # 0.5 * A


def test_predict_ea_propagates_from_exogenous() -> None:
    sm = SmMatrix.from_(relationships(paths("A", "B")))
    path_coef = NamedMatrix(("A", "B"), ("A", "B"), np.array([[0.0, 0.5], [0.0, 0.0]]))
    scores = NamedMatrix(("1", "2"), ("A", "B"), np.array([[2.0, 9.0], [4.0, 9.0]]))
    out = predict_EA(sm, path_coef, scores)
    assert out.column("A").tolist() == [2.0, 4.0]
    assert out.column("B").tolist() == [1.0, 2.0]


def test_technique_name_round_trip() -> None:
    assert predict_technique_name(predict_DA) == "predict_DA"
    assert predict_technique_name(predict_EA) == "predict_EA"
    assert predict_technique_from_name("predict_DA") is predict_DA
    assert predict_technique_from_name("predict_EA") is predict_EA


def test_technique_name_rejects_custom() -> None:
    def custom(sm, path_coef, scores):  # pragma: no cover - only the raise matters
        return scores

    with pytest.raises(ValueError, match=r"[Cc]ustom"):
        predict_technique_name(custom)
