"""Tests for ``specify_model``/``extract_models`` and the estimator ``model=`` bundle.

Port of seminr-ts ``tests/specify/specifyModel.test.ts`` (seminr
``specify_models.R``): bundle measurement/structural/association components and
resolve them against explicit overrides, and confirm every estimator accepts the
bundle form equivalently to the component form.
"""

from estimate.tiny import tiny_data, tiny_mm, tiny_sm
from helpers.fixtures import load_mobi
from seminr.cbsem.estimate_cbsem import estimate_cbsem
from seminr.cbsem.estimate_cfa import estimate_cfa
from seminr.estimate.estimate_pls import estimate_pls
from seminr.specify.associations import associations, item_errors
from seminr.specify.constructs import constructs, multi_items, reflective
from seminr.specify.relationships import paths, relationships
from seminr.specify.specify_model import (
    extract_models,
    is_specified_model,
    specify_model,
)

small_mm = constructs(
    reflective("Image", multi_items("IMAG", [1, 2, 3])),
    reflective("Loyalty", multi_items("CUSL", [1, 2, 3])),
)
small_sm = relationships(paths("Image", "Loyalty"))
small_am = associations(item_errors("IMAG1", "CUSL1"))


def test_specify_model_bundles_components() -> None:
    model = specify_model(small_mm, small_sm, small_am)
    assert model.kind == "specified"
    assert model.measurement_model is small_mm
    assert model.structural_model is small_sm
    assert model.item_associations is small_am
    assert is_specified_model(model)


def test_specify_model_named_form_optional_components() -> None:
    model = specify_model(measurement_model=small_mm)
    assert model.kind == "specified"
    assert model.structural_model is None
    assert model.item_associations is None
    assert not is_specified_model(object())


def test_extract_models_overrides_bundle() -> None:
    other_sm = relationships(paths("Loyalty", "Image"))
    bundle = specify_model(small_mm, small_sm, small_am)
    extracted = extract_models(bundle, structural_model=other_sm)
    assert extracted.measurement_model is small_mm
    assert extracted.structural_model is other_sm
    assert extracted.item_associations is small_am


def test_estimate_pls_accepts_specified_model() -> None:
    bundled = estimate_pls(tiny_data, model=specify_model(tiny_mm, tiny_sm.to_rows()))
    components = estimate_pls(tiny_data, tiny_mm, tiny_sm)
    assert bundled.kind == "pls"
    assert (bundled.path_coef.values == components.path_coef.values).all()


def test_estimate_cfa_accepts_specified_model() -> None:
    mobi = load_mobi()
    bundled = estimate_cfa(mobi, model=specify_model(small_mm, None, small_am), estimator="ML")
    components = estimate_cfa(mobi, small_mm, small_am, estimator="ML")
    assert (bundled.factor_loadings.values == components.factor_loadings.values).all()


def test_estimate_cbsem_accepts_specified_model() -> None:
    mobi = load_mobi()
    bundled = estimate_cbsem(
        mobi, model=specify_model(small_mm, small_sm, small_am), estimator="ML"
    )
    components = estimate_cbsem(mobi, small_mm, small_sm, small_am, estimator="ML")
    assert (bundled.path_coef.values == components.path_coef.values).all()


def test_estimate_cbsem_named_args_override_bundle() -> None:
    mobi = load_mobi()
    other_sm = relationships(paths("Loyalty", "Image"))
    overridden = estimate_cbsem(
        mobi,
        structural_model=other_sm,
        model=specify_model(small_mm, small_sm),
        estimator="ML",
    )
    assert overridden.sm_matrix.has_path("Loyalty", "Image")
    assert not overridden.sm_matrix.has_path("Image", "Loyalty")
