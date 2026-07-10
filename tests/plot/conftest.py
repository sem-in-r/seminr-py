"""Shared helpers for DOT-plot parity tests: fixture loading and model builders.

The ``tests/fixtures/plots/*.dot`` files are R-generated golden fixtures (see
``scripts/generate-plot-fixtures.R`` and ``tests/fixtures/PROVENANCE.md``);
exact string parity is the contract (plan Q5).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers.fixtures import load_fixture, load_mobi, to_index_matrix
from seminr import (
    composite,
    constructs,
    correlation_weights,
    estimate_pls,
    higher_composite,
    interaction_term,
    mode_B,
    multi_items,
    paths,
    product_indicator,
    reflective,
    regression_weights,
    relationships,
    single_item,
    unit_weights,
)

PLOTS_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "plots"


def load_plot_fixture(name: str) -> str:
    """Fixture DOT text without the trailing newline writeLines() appended."""
    text = (PLOTS_DIR / f"{name}.dot").read_text(encoding="utf-8")
    return text.removesuffix("\n")


def assert_dot_equal(dot: str, fixture_name: str) -> None:
    expected = load_plot_fixture(fixture_name)
    assert dot.splitlines() == expected.splitlines()
    assert dot == expected


@pytest.fixture(scope="session")
def mobi():
    return load_mobi()


ECSI_SM = relationships(
    paths(from_="Image", to=["Expectation", "Satisfaction", "Loyalty"]),
    paths(from_="Expectation", to=["Quality", "Value", "Satisfaction"]),
    paths(from_="Quality", to=["Value", "Satisfaction"]),
    paths(from_="Value", to=["Satisfaction"]),
    paths(from_="Satisfaction", to=["Complaints", "Loyalty"]),
    paths(from_="Complaints", to="Loyalty"),
)


@pytest.fixture(scope="session")
def basic_reflective_model(mobi):
    mm = constructs(
        reflective("Image", multi_items("IMAG", range(1, 6))),
        reflective("Expectation", multi_items("CUEX", range(1, 4))),
        reflective("Quality", multi_items("PERQ", range(1, 8))),
        reflective("Value", multi_items("PERV", range(1, 3))),
        reflective("Satisfaction", multi_items("CUSA", range(1, 4))),
        reflective("Complaints", single_item("CUSCO")),
        reflective("Loyalty", multi_items("CUSL", range(1, 4))),
    )
    return estimate_pls(data=mobi, measurement_model=mm, structural_model=ECSI_SM)


def mixed_mm():
    return constructs(
        reflective("Image", multi_items("IMAG", range(1, 6))),
        composite("Expectation", multi_items("CUEX", range(1, 4)), weights=unit_weights),
        composite("Quality", multi_items("PERQ", range(1, 8)), weights=correlation_weights),
        composite("Value", multi_items("PERV", range(1, 3)), weights=regression_weights),
        reflective("Satisfaction", multi_items("CUSA", range(1, 4))),
        reflective("Complaints", single_item("CUSCO")),
        reflective("Loyalty", multi_items("CUSL", range(1, 4))),
    )


@pytest.fixture(scope="session")
def mixed_composite_model(mobi):
    return estimate_pls(data=mobi, measurement_model=mixed_mm(), structural_model=ECSI_SM)


@pytest.fixture(scope="session")
def interaction_model(mobi):
    mm = constructs(
        reflective("Image", multi_items("IMAG", range(1, 6))),
        reflective("Expectation", multi_items("CUEX", range(1, 4))),
        reflective("Quality", multi_items("PERQ", range(1, 8))),
        reflective("Loyalty", multi_items("CUSL", range(1, 4))),
        interaction_term(iv="Quality", moderator="Expectation", method=product_indicator),
    )
    sm = relationships(
        paths(
            from_=["Image", "Quality", "Expectation", "Quality*Expectation"],
            to="Loyalty",
        )
    )
    return estimate_pls(data=mobi, measurement_model=mm, structural_model=sm)


@pytest.fixture(scope="session")
def m6_boot(mobi):
    """The M6 bootstrap (M1, nboot=200, seed=123 in R), rebuilt from R's resample indices."""
    from seminr import bootstrap_model, mode_B

    mm = constructs(
        composite("Image", multi_items("IMAG", range(1, 6))),
        composite("Expectation", multi_items("CUEX", range(1, 4))),
        composite("Value", multi_items("PERV", range(1, 3)), weights=mode_B),
        composite("Satisfaction", multi_items("CUSA", range(1, 4))),
    )
    sm = relationships(paths(from_=["Image", "Expectation", "Value"], to="Satisfaction"))
    model = estimate_pls(data=mobi, measurement_model=mm, structural_model=sm)
    indices = to_index_matrix(load_fixture("boot_indices")["indices"])
    return bootstrap_model(model, nboot=200, indices=indices)


@pytest.fixture(scope="session")
def hoc_model(mobi):
    mm = constructs(
        composite("Image", multi_items("IMAG", range(1, 6))),
        composite("Expectation", multi_items("CUEX", range(1, 4))),
        composite("Quality", multi_items("PERQ", range(1, 6))),
        composite("Loyalty", multi_items("CUSL", range(1, 4))),
        composite("Value", multi_items("PERV", range(1, 3))),
        higher_composite(
            "Nick", dimensions=["Quality", "Loyalty"], method="two_stage", weights=mode_B
        ),
        composite("Satisfaction", multi_items("CUSA", range(1, 4))),
    )
    sm = relationships(
        paths(to="Satisfaction", from_=["Image", "Expectation", "Value", "Nick"])
    )
    return estimate_pls(data=mobi, measurement_model=mm, structural_model=sm)
