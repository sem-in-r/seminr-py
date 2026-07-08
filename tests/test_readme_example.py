"""The README usage example, verified as a test so the documentation cannot rot.

Mirrors ``../seminr-ts/tests/readme-example.test.ts``. Keep this in sync with the
"Usage" section of ``README.md``: the code below is the same specify -> estimate
-> bootstrap flow, with ``load_your_data()`` standing in for the bundled mobi
loader.
"""

from helpers.fixtures import load_mobi
from seminr import (
    bootstrap_model,
    composite,
    constructs,
    estimate_pls,
    interaction_term,
    multi_items,
    paths,
    relationships,
)


def test_readme_usage_example():
    mobi = load_mobi()  # README: load your data as a DataFrame or (columns, array)

    measurement_model = constructs(
        composite("Image", multi_items("IMAG", [1, 2, 3, 4, 5])),
        composite("Expectation", multi_items("CUEX", [1, 2, 3])),
        composite("Satisfaction", multi_items("CUSA", [1, 2, 3])),
        interaction_term("Image", "Expectation"),
    )

    structural_model = relationships(
        paths(["Image", "Expectation", "Image*Expectation"], "Satisfaction"),
    )

    model = estimate_pls(mobi, measurement_model, structural_model)
    image_path = model.path_coef.get("Image", "Satisfaction")
    r2 = model.r_squared.get("Rsq", "Satisfaction")
    assert image_path > 0.4
    assert r2 > 0.3
    # the interaction construct is estimated and carried on the model
    assert model.interaction_params is not None
    assert "Image*Expectation" in model.interaction_params

    boot = bootstrap_model(model, nboot=200, seed=123)
    boot_sd = boot.paths_descriptives.get("Image", "Satisfaction Boot SD")
    assert boot.boots == 200
    assert boot_sd > 0
    assert image_path / boot_sd > 2  # a significant moderated main effect
