"""PLS multi-group analysis (PLS-MGA) on the mobi dataset.

Mirrors seminr's ``seminr-pls-mga`` demo: the full ECSI model is estimated, then
the sample is split into two groups by a boolean criterion (here ``CUEX1 < 8``)
and Henseler's nonparametric path-difference test is run per structural path.

Run: python demos/pls-mga.py
"""

from __future__ import annotations

from lib.print import format_pls_mga, heading

from seminr import (
    composite,
    constructs,
    estimate_pls,
    estimate_pls_mga,
    multi_items,
    paths,
    relationships,
    single_item,
)
from seminr.datasets import load_mobi


def main() -> None:
    mobi = load_mobi()

    mobi_mm = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Quality", multi_items("PERQ", [1, 2, 3, 4, 5, 6, 7])),
        composite("Value", multi_items("PERV", [1, 2])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        composite("Complaints", single_item("CUSCO")),
        composite("Loyalty", multi_items("CUSL", [1, 2, 3])),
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

    # split the sample on any boolean criterion (TRUE rows = group 1)
    cuex1 = mobi.values[:, mobi.columns.index("CUEX1")]
    condition = cuex1 < 8
    print(
        f"Group sizes: CUEX1 < 8 -> {int(condition.sum())} rows, "
        f"CUEX1 >= 8 -> {int((~condition).sum())} rows."
    )

    mga = estimate_pls_mga(model, condition, nboot=200, seed=123)
    print(heading("PLS-MGA (groups: CUEX1 < 8 vs rest)"))
    print(format_pls_mga(mga))


if __name__ == "__main__":
    main()
