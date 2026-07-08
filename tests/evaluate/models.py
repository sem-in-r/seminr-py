"""The five estimated models matching the ``M7_evaluation_*`` fixtures.

Ports ``../seminr-ts/tests/evaluate/models.ts``: m1 composite, m2 full ECSI,
m3 reflective/PLSc, m4pi product-indicator interaction, m5 HOC two-stage.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from helpers.fixtures import load_mobi
from seminr import (
    composite,
    constructs,
    estimate_pls,
    higher_composite,
    interaction_term,
    multi_items,
    orthogonal,
    paths,
    product_indicator,
    reflective,
    regression_weights,
    relationships,
    single_item,
    two_stage,
)
from seminr.estimate.estimate_pls import PlsModel
from seminr.specify.interactions import InteractionMethod

_M1_SM = relationships(paths(["Image", "Expectation", "Value"], "Satisfaction"))


def m1_model() -> PlsModel:
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2]), regression_weights),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    return estimate_pls(mobi, mm, _M1_SM)


def m2_model() -> PlsModel:
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    sm = relationships(
        paths("Image", ["Expectation", "Satisfaction", "Loyalty"]),
        paths("Expectation", ["Quality", "Value", "Satisfaction"]),
        paths("Quality", ["Value", "Satisfaction"]),
        paths("Value", ["Satisfaction"]),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
        paths("Complaints", ["Loyalty"]),
    )
    return estimate_pls(mobi, mm, sm)


def m3_model() -> PlsModel:
    mobi = load_mobi()
    mm = constructs(
        reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
        reflective("Value", multi_items("PERV", [1, 2])),
        reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
    )
    return estimate_pls(mobi, mm, _M1_SM)


def _m4_model(method: InteractionMethod) -> PlsModel:
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        interaction_term("Image", "Expectation", method),
    )
    sm = relationships(
        paths(["Image", "Expectation", "Value", "Image*Expectation"], "Satisfaction"),
    )
    return estimate_pls(mobi, mm, sm)


def m4pi_model() -> PlsModel:
    return _m4_model(product_indicator)


def m4ortho_model() -> PlsModel:
    return _m4_model(orthogonal)


def m4ts_model() -> PlsModel:
    return _m4_model(two_stage)


def m5_model() -> PlsModel:
    mobi = load_mobi()
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        higher_composite("Satisfaction", ["Image", "Value"]),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )
    sm = relationships(
        paths(["Expectation", "Quality"], "Satisfaction"),
        paths("Satisfaction", ["Complaints", "Loyalty"]),
    )
    return estimate_pls(mobi, mm, sm)


@dataclass(frozen=True)
class EvalModelCase:
    fixture: str
    model: Callable[[], PlsModel]


#: One entry per M7 evaluation fixture.
EVAL_MODEL_CASES: list[EvalModelCase] = [
    EvalModelCase("M7_evaluation_m1", m1_model),
    EvalModelCase("M7_evaluation_m2", m2_model),
    EvalModelCase("M7_evaluation_m3", m3_model),
    EvalModelCase("M7_evaluation_m4pi", m4pi_model),
    EvalModelCase("M7_evaluation_m5", m5_model),
]
