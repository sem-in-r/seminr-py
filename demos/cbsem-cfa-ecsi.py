"""Covariance-based estimation: CFA + CBSEM on the ECSI mobi data.

Mirrors seminr's ``seminr-cbsem-cfa-ecsi`` demo:
- a CFA to confirm the measurement model (with freed item-error covariances),
- a full CBSEM with a product-indicator interaction.

Both are fit with the default ``estimator="MLR"``, so the reported standard
errors are Huber-White robust and the fit table carries the Yuan-Bentler-Mplus
scaled/robust measures.

Run: python demos/cbsem-cfa-ecsi.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    associations,
    constructs,
    estimate_cbsem,
    estimate_cfa,
    interaction_term,
    item_errors,
    multi_items,
    paths,
    product_indicator,
    reflective,
    relationships,
    single_item,
    summarize,
)
from seminr.datasets import load_mobi

FIT_KEYS = ["chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr"]


def main() -> None:
    mobi = load_mobi()

    # Measurement model: reflective constructs only (CBSEM requirement)
    mobi_mm = constructs(
        reflective("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        reflective("Expectation", multi_items("CUEX", [1, 2, 3])),
        reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
        reflective("Value", multi_items("PERV", [1, 2])),
        reflective("Complaints", single_item("CUSCO")),
    )

    # Freed inter-item error covariances
    mobi_am = associations(
        item_errors(["PERQ1", "PERQ2"], "CUEX3"),
        item_errors("IMAG1", "CUEX2"),
    )

    # -- CONFIRMATORY FACTOR ANALYSIS --------------------------------------------
    print(heading("Confirmatory Factor Analysis (CFA)"))
    mobi_cfa = estimate_cfa(mobi, mobi_mm, mobi_am)
    cfa_summary = summarize(mobi_cfa)

    print(heading("Factor loadings"))
    print(format_matrix(mobi_cfa.factor_loadings))
    print(heading("Reliability (rhoC / AVE)"))
    print(format_matrix(cfa_summary.reliability))
    print(heading("Fit"))
    for key in FIT_KEYS:
        print(f"{key:<8} {cfa_summary.fit[key]:.4f}")

    # -- STRUCTURAL EQUATION MODEL with a product-indicator interaction ----------
    final_mm = constructs(
        *mobi_mm,
        interaction_term(iv="Image", moderator="Expectation", method=product_indicator),
    )
    mobi_sm = relationships(
        paths(from_=["Image", "Expectation"], to=["Value", "Loyalty"]),
        paths(from_=["Complaints", "Image*Expectation"], to="Loyalty"),
    )

    print(heading("CBSEM with Image x Expectation interaction"))
    mobi_cbsem = estimate_cbsem(mobi, final_mm, mobi_sm, mobi_am)
    cbsem_summary = summarize(mobi_cbsem)

    print(heading("Path coefficients (R^2 row + standardized betas)"))
    print(format_matrix(cbsem_summary.paths_coefficients))

    print(heading("Structural paths with Robust (MLR) standard errors"))
    for row in cbsem_summary.paths:
        if row.op != "~":
            continue
        label = f"{row.lhs} ~ {row.rhs}"
        print(
            f"{label:<34}est.std {row.est_std:7.3f}  se {row.se:6.3f}  "
            f"z {row.z:7.2f}  p {row.pvalue:.4f}"
        )

    print(heading("Reliability (rhoC / AVE)"))
    print(format_matrix(cbsem_summary.reliability))

    print(heading("Construct correlations"))
    print(format_matrix(cbsem_summary.construct_correlations))

    print(heading("Fit"))
    for key in [*FIT_KEYS, "aic", "bic"]:
        print(f"{key:<8} {cbsem_summary.fit[key]:.4f}")

    # The interaction path is addressable by its original name in path_coef.
    moderation = mobi_cbsem.path_coef.get("Image*Expectation", "Loyalty")
    print(heading("Interaction effect (path_coef row Image*Expectation)"))
    print(f"Image*Expectation  ->  Loyalty: {moderation:.4f}")


if __name__ == "__main__":
    main()
