"""The Phase-2 public surface is importable from the top-level ``seminr`` package."""

from __future__ import annotations

import seminr


def test_all_exports_resolve() -> None:
    missing = [name for name in seminr.__all__ if not hasattr(seminr, name)]
    assert missing == [], f"names in __all__ without an attribute: {missing}"


def test_phase2_names_are_exported() -> None:
    for name in (
        "predict_pls",
        "predict",
        "predict_DA",
        "predict_EA",
        "estimate_pls_mga",
        "rerun",
        "rho_A",
        "rhoC_AVE",
        "reliability_table",
        "htmt",
        "f_squared",
        "report_paths",
        "report_missing",
        "compute_itcriteria_weights",
    ):
        assert name in seminr.__all__, name
        assert hasattr(seminr, name), name


def test_slice18_names_are_exported_and_run() -> None:
    for name in (
        "csem2seminr",
        "lavaan2seminr",
        "specify_model",
        "is_specified_model",
        "all_factors",
        "all_composites",
        "all_non_interactions",
        "construct_names",
        "construct_items",
        "construct_type",
        "construct_mode",
        "mode_plsc",
    ):
        assert name in seminr.__all__, name
        assert hasattr(seminr, name), name

    from helpers.fixtures import load_mobi

    imported = seminr.csem2seminr(
        "Image <~ IMAG1 + IMAG2\nSatisfaction <~ CUSA1 + CUSA2\nSatisfaction ~ Image"
    )
    assert seminr.is_specified_model(imported)
    model = seminr.estimate_pls(load_mobi(), model=imported)
    assert seminr.all_composites(model) == ["Image", "Satisfaction"]
    assert seminr.construct_type(model, "Image") == "B"


def test_public_metrics_run_through_the_top_level_namespace() -> None:
    from helpers.fixtures import load_mobi

    mm = seminr.constructs(
        seminr.composite("Image", seminr.multi_items("IMAG", [1, 2, 3, 4, 5])),
        seminr.composite("Satisfaction", seminr.multi_items("CUSA", [1, 2, 3])),
    )
    sm = seminr.relationships(seminr.paths("Image", "Satisfaction"))
    model = seminr.estimate_pls(load_mobi(), mm, sm)

    rho = seminr.rho_A(model)
    assert rho.rows == ("Image", "Satisfaction")
    rca = seminr.rhoC_AVE(model)
    assert rca.cols == ("rhoC", "AVE")
    # rerun reproduces the estimate exactly
    again = seminr.rerun(model)
    assert again.path_coef.get("Image", "Satisfaction") == model.path_coef.get(
        "Image", "Satisfaction"
    )
