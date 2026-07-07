"""Modeling an interaction (moderation) between two constructs.

Mirrors seminr's ``seminr-pls-interaction`` demo. The same Image x Expectation
interaction is estimated with all three generation methods -- product_indicator,
orthogonal, two_stage -- side by side for comparison.

Run: python demos/pls-interaction.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    composite,
    constructs,
    estimate_pls,
    interaction_term,
    multi_items,
    orthogonal,
    paths,
    product_indicator,
    regression_weights,
    relationships,
    two_stage,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    methods = [
        ("product_indicator", product_indicator),
        ("orthogonal", orthogonal),
        ("two_stage", two_stage),
    ]

    for name, method in methods:
        mm = constructs(
            composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
            composite("Expectation", multi_items("CUEX", [1, 2, 3])),
            composite("Value", multi_items("PERV", [1, 2]), regression_weights),
            composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
            interaction_term(iv="Image", moderator="Expectation", method=method),
        )
        sm = relationships(
            paths(
                from_=["Image", "Expectation", "Value", "Image*Expectation"],
                to="Satisfaction",
            ),
        )

        model = estimate_pls(mobi, mm, sm)
        print(heading(f"Interaction via {name}"))
        print(format_matrix(model.path_coef))
        moderation = model.path_coef.get("Image*Expectation", "Satisfaction")
        print(f"Image*Expectation  ->  Satisfaction: {moderation:.4f}")


if __name__ == "__main__":
    main()
