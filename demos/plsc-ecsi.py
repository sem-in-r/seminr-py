"""Consistent PLS (PLSc) estimation of the ECSI model with reflective constructs.

Mirrors seminr's ``seminr-plsc-ecsi`` demo. PLSc is applied automatically
whenever reflective (common-factor) constructs are present, and its rho_A
reliabilities are reported per construct.

Run: python demos/plsc-ecsi.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    constructs,
    estimate_pls,
    multi_items,
    paths,
    reflective,
    relationships,
    rho_A,
    single_item,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    # reflective (common-factor) measurement triggers the PLSc correction
    mobi_mm = constructs(
        reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
        reflective("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        reflective("Value", multi_items("PERV", [1, 2])),
        reflective("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        reflective("Complaints", single_item("CUSCO")),
        reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )

    mobi_sm = relationships(
        paths(from_="Image", to=["Expectation", "Satisfaction", "Loyalty"]),
        paths(from_="Expectation", to=["Quality", "Value", "Satisfaction"]),
        paths(from_="Quality", to=["Value", "Satisfaction"]),
        paths(from_="Value", to=["Satisfaction"]),
        paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
        paths(from_="Complaints", to=["Loyalty"]),
    )

    model = estimate_pls(mobi, mobi_mm, mobi_sm)
    print(heading("Consistent PLS (PLSc) estimation of the ECSI model"))
    print(f"Converged in {model.iterations} iterations.")

    print(heading("rho_A reliability per construct"))
    print(format_matrix(rho_A(model)))

    print(heading("Path coefficients (PLSc-corrected)"))
    print(format_matrix(model.path_coef))

    print(heading("R-squared (PLSc-corrected)"))
    print(format_matrix(model.r_squared))


if __name__ == "__main__":
    main()
