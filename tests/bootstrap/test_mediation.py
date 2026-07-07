"""Mediation parity (M11): specific effects, total indirect CIs, boot_paths_df."""

from __future__ import annotations

import pytest

from evaluate.models import m2_model
from helpers.fixtures import (
    PLS_TOL,
    expect_matrix_close,
    load_fixture,
    to_index_matrix,
    to_matrix,
)
from seminr.bootstrap.bootstrap import bootstrap_model
from seminr.bootstrap.mediation import specific_effect_significance, total_indirect_ci
from seminr.bootstrap.summarize import boot_paths_df


def _boot():
    indices = to_index_matrix(load_fixture("boot_indices_m2")["indices"])
    return bootstrap_model(m2_model(), nboot=100, indices=indices)


def _fields(effect) -> list[float]:
    return [
        effect.original_est,
        effect.bootstrap_mean,
        effect.bootstrap_sd,
        effect.t_stat,
        effect.ci_lower,
        effect.ci_upper,
        effect.bootstrap_p,
    ]


def test_specific_effect_direct_and_serial() -> None:
    fx = load_fixture("M11_mediation")
    boot = _boot()

    direct = specific_effect_significance(boot, from_="Image", to="Loyalty")
    assert direct.path == "Image -> Loyalty"
    expected = fx["specificEffects"]["direct"]["values"]
    for got, ref in zip(_fields(direct), expected, strict=True):
        assert abs(got - ref) < PLS_TOL

    for key in ("one", "two", "three", "four"):
        case = fx["specificEffects"][key]
        res = specific_effect_significance(
            boot, from_=case["from"], to=case["to"], through=case["through"]
        )
        assert res.path == " -> ".join([case["from"], *case["through"], case["to"]])
        for got, ref in zip(_fields(res), case["values"], strict=True):
            assert abs(got - ref) < PLS_TOL, f"{key}: {got} != {ref}"


def test_total_indirect_ci() -> None:
    fx = load_fixture("M11_mediation")
    boot = _boot()
    for case in fx["totalIndirectCis"].values():
        ci = total_indirect_ci(boot, from_=case["from"], to=case["to"])
        assert abs(ci.lower - case["values"][0]) < PLS_TOL
        assert abs(ci.upper - case["values"][1]) < PLS_TOL


def test_specific_effect_rejects_more_than_four_mediators() -> None:
    boot = _boot()
    with pytest.raises(ValueError, match="4 mediating"):
        specific_effect_significance(
            boot,
            from_="Image",
            to="Loyalty",
            through=["Expectation", "Quality", "Value", "Satisfaction", "Complaints"],
        )


def test_boot_paths_df_parity() -> None:
    fx = load_fixture("M11_mediation")
    boot = _boot()
    bp = boot_paths_df(boot)
    assert list(bp.cols) == fx["bootPathsDf"]["cols"]
    expect_matrix_close(bp, to_matrix(fx["bootPathsDf"]), PLS_TOL, "bootPathsDf")
