"""PLS estimation of the full ECSI model on the mobi dataset.

Mirrors seminr's ``seminr-pls-ecsi`` demo, plus a process-parallel bootstrap and
the bootstrap t-values table.

Run: python demos/pls-ecsi.py
"""

from __future__ import annotations

from lib.print import format_matrix, heading

from seminr import (
    bootstrap_model,
    composite,
    constructs,
    estimate_pls,
    multi_items,
    paths,
    relationships,
    single_item,
    summarize,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    # measurement model: how each ECSI construct is measured
    mobi_mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
    )

    # structural model: the ECSI path structure
    mobi_sm = relationships(
        paths(from_="Image", to=["Expectation", "Satisfaction", "Loyalty"]),
        paths(from_="Expectation", to=["Quality", "Value", "Satisfaction"]),
        paths(from_="Quality", to=["Value", "Satisfaction"]),
        paths(from_="Value", to=["Satisfaction"]),
        paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
        paths(from_="Complaints", to=["Loyalty"]),
    )

    model = estimate_pls(mobi, mobi_mm, mobi_sm)
    print(f"Estimated the ECSI model in {model.iterations} iterations.")

    print(heading("Path coefficients"))
    print(format_matrix(model.path_coef))

    print(heading("R-squared"))
    print(format_matrix(model.r_squared))

    print(heading("Outer loadings"))
    print(format_matrix(model.outer_loadings))

    # bootstrap across worker processes (identical results to the sequential run)
    boot = bootstrap_model(model, nboot=200, seed=123, cores=2)
    boot_summary = summarize(boot)

    print(heading(f"Bootstrapped paths ({boot.boots} replications, parallel)"))
    print(format_matrix(boot_summary.bootstrapped_paths))


if __name__ == "__main__":
    main()
