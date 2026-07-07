"""Modeling a higher-order construct via the two-stage approach.

Mirrors seminr's ``seminr-pls-higher_order`` demo: Satisfaction as a
second-order composite of the Image and Value first-order constructs. The
first-stage model (HOC expanded to its dimensions) and the second-stage paths
are both reported.

Run: python demos/pls-higher-order.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    composite,
    constructs,
    estimate_pls,
    higher_composite,
    multi_items,
    paths,
    relationships,
    single_item,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        # Satisfaction is a higher-order composite over two first-order constructs
        higher_composite("Satisfaction", ["Image", "Value"]),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )

    sm = relationships(
        paths(from_=["Expectation", "Quality"], to="Satisfaction"),
        paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
    )

    model = estimate_pls(mobi, mm, sm)
    print(heading("Two-stage higher-order construct model (Satisfaction)"))
    print(f"Stage two converged in {model.iterations} iterations (higher-order: {model.hoc}).")

    assert model.first_stage_model is not None
    print(heading("First-stage path coefficients (HOC expanded to dimensions)"))
    print(format_matrix(model.first_stage_model.path_coef))

    print(heading("Path coefficients (stage two)"))
    print(format_matrix(model.path_coef))

    print(heading("R-squared"))
    print(format_matrix(model.r_squared))


if __name__ == "__main__":
    main()
