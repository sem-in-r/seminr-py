"""PLSpredict prediction schemes (feature_plspredict.R:885-918).

Direct Antecedents (``predict_DA``, the default) predicts each construct from
its direct antecedent scores; Earliest Antecedents (``predict_EA``) propagates
scores from the purely exogenous constructs through the structural model in
dependency order. Ports seminr-ts ``src/predict/techniques.ts``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import SmMatrix

#: A prediction scheme maps measured construct scores to predicted scores.
#: ``path_coef`` rows/cols and ``scores`` cols share the model's construct order.
PredictTechnique = Callable[[SmMatrix, NamedMatrix, NamedMatrix], NamedMatrix]


def construct_order(sm: SmMatrix) -> list[str]:
    """Dependency order for EA prediction, as seminr's ``construct_order()``.

    Any valid topological order yields identical EA predictions. Purely
    endogenous constructs are appended last (they are never antecedents).
    """
    only_exo = sm.only_exogenous()
    only_endo = set(sm.only_endogenous())
    pending = [c for c in sm.construct_names() if c not in only_endo and c not in only_exo]
    satisfied = set(only_exo)
    order: list[str] = []
    while pending:
        progressed = False
        for c in list(pending):
            if all(a in satisfied for a in sm.construct_antecedents(c)):
                order.append(c)
                satisfied.add(c)
                pending.remove(c)
                progressed = True
        if not progressed:
            raise ValueError("Structural model contains a cycle")
    return [*order, *sm.only_endogenous()]


def predict_DA(sm: SmMatrix, path_coef: NamedMatrix, scores: NamedMatrix) -> NamedMatrix:  # noqa: N802
    """Direct Antecedents: ``scores @ path_coef``; purely exogenous constructs keep scores."""
    out = scores.values @ path_coef.values
    for construct in sm.only_exogenous():
        j = scores.cols.index(construct)
        out[:, j] = scores.values[:, j]
    return NamedMatrix(scores.rows, scores.cols, out)


def predict_EA(sm: SmMatrix, path_coef: NamedMatrix, scores: NamedMatrix) -> NamedMatrix:  # noqa: N802
    """Earliest Antecedents: propagate from purely exogenous scores through the model."""
    out = scores.values.copy()
    order = construct_order(sm)
    for construct in order:
        out[:, scores.cols.index(construct)] = 0.0
    for construct in order:
        j = scores.cols.index(construct)
        out[:, j] = out @ path_coef.values[:, j]
    return NamedMatrix(scores.rows, scores.cols, out)


#: Serializable names for the builtin techniques (worker boundary, Slice 19).
PredictTechniqueName = Literal["predict_DA", "predict_EA"]


def predict_technique_name(fn: PredictTechnique) -> PredictTechniqueName:
    """Serialize a builtin technique by name; custom techniques raise."""
    if fn is predict_DA:
        return "predict_DA"
    if fn is predict_EA:
        return "predict_EA"
    raise ValueError(
        "Custom prediction techniques cannot cross the worker boundary; "
        "use the sequential predict_pls"
    )


def predict_technique_from_name(name: PredictTechniqueName) -> PredictTechnique:
    """Look up a builtin technique by its serialized name."""
    return predict_EA if name == "predict_EA" else predict_DA
