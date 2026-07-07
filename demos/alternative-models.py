"""Comparing alternative structural models over one measurement model.

Mirrors seminr's ``seminr-alternative-models`` demo: a single measurement model
is reused while several competing structural models are estimated and their path
coefficients and R-squared compared.

Run: python demos/alternative-models.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    composite,
    constructs,
    estimate_pls,
    multi_items,
    paths,
    relationships,
    single_item,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    # one measurement model ...
    mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )

    # ... several competing structural models
    alternatives = [
        (
            "Alternative 1: direct effects on Loyalty only",
            relationships(paths(from_=["Image", "Satisfaction"], to="Loyalty")),
        ),
        (
            "Alternative 2: mediation through Satisfaction and Complaints",
            relationships(
                paths(from_=["Image", "Expectation"], to="Satisfaction"),
                paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
                paths(from_="Complaints", to="Loyalty"),
            ),
        ),
    ]

    for label, sm in alternatives:
        model = estimate_pls(mobi, mm, sm)
        print(heading(label))
        print(format_matrix(model.path_coef))
        print(heading("R-squared"))
        print(format_matrix(model.r_squared))


if __name__ == "__main__":
    main()
