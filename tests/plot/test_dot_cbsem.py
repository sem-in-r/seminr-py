"""Structural tests for CBSEM/CFA DOT diagrams (plot plan 5.2a).

Net-new design (plan Q4/D4): R seminr delegates these to semPlot, so there is
no R DOT to match — assertions are structural/unit-level on our own engine's
output (std loadings on mm edges, std paths + R² on the sm part, and dashed
non-constraining covariance edges).
"""

import pytest

from helpers.fixtures import load_mobi
from plot.conftest import assert_dot_equal  # noqa: F401  (shared conftest import path)
from seminr import (
    associations,
    constructs,
    estimate_cbsem,
    estimate_cfa,
    item_errors,
    multi_items,
    paths,
    reflective,
    relationships,
)
from seminr.plotting import SeminrPlot, dot_graph, plot
from seminr.plotting._rformat import r_num

mobi = load_mobi()


@pytest.fixture(scope="module")
def cfa_model():
    mm = constructs(
        reflective("Image", multi_items("IMAG", range(1, 6))),
        reflective("Expectation", multi_items("CUEX", range(1, 4))),
        reflective("Value", multi_items("PERV", range(1, 3))),
    )
    return estimate_cfa(mobi, mm, estimator="ML")


@pytest.fixture(scope="module")
def cbsem_model():
    mm = constructs(
        reflective("Image", multi_items("IMAG", range(1, 6))),
        reflective("Expectation", multi_items("CUEX", range(1, 4))),
        reflective("Satisfaction", multi_items("CUSA", range(1, 4))),
    )
    sm = relationships(paths(from_=["Image", "Expectation"], to="Satisfaction"))
    am = associations(item_errors("IMAG1", "CUEX2"))
    return estimate_cbsem(mobi, mm, sm, am, estimator="ML")


def _rounded(value: float) -> str:
    return r_num(round(value, 3))


class TestCfaDot:
    def test_is_digraph_with_construct_nodes(self, cfa_model) -> None:
        dot = dot_graph(cfa_model)
        assert dot.startswith("digraph G {")
        for construct in ("Image", "Expectation", "Value"):
            assert f'"{construct}" [label=<<B>{construct} </B>>, shape = ellipse]' in dot

    def test_mm_edges_carry_std_loadings(self, cfa_model) -> None:
        dot = dot_graph(cfa_model)
        loading = _rounded(cfa_model.factor_loadings.get("IMAG1", "Image"))
        assert f'"IMAG1" -> {{"Image"}}[weight = 1000, label = < λ = {loading} >' in dot

    def test_no_structural_edges(self, cfa_model) -> None:
        dot = dot_graph(cfa_model)
        assert "[weight = 1," not in dot  # sm edges use weight = 1

    def test_factor_covariance_edges(self, cfa_model) -> None:
        dot = dot_graph(cfa_model)
        latents = cfa_model.estimation.par_table.latents
        psi = cfa_model.estimation.std.psi
        for i in range(len(latents) - 1):
            for j in range(i + 1, len(latents)):
                value = _rounded(float(psi[i, j]))
                edge = (
                    f'"{latents[i]}" -> {{"{latents[j]}"}}'
                    f"[label = < {value} >"
                )
                assert edge in dot
        assert "constraint = false" in dot
        assert "style = dashed" in dot

    def test_covariance_edges_are_bidirectional(self, cfa_model) -> None:
        dot = dot_graph(cfa_model)
        cov_section = dot.split("// The covariances")[1]
        assert "arrowhead = normal" in cov_section
        assert "arrowtail = normal" in cov_section

    def test_plot_returns_seminr_plot(self, cfa_model) -> None:
        res = plot(cfa_model)
        assert isinstance(res, SeminrPlot)
        assert res.dot == dot_graph(cfa_model)


class TestCbsemDot:
    def test_sm_edges_carry_std_paths(self, cbsem_model) -> None:
        dot = dot_graph(cbsem_model)
        beta = _rounded(cbsem_model.path_coef.get("Image", "Satisfaction"))
        assert f'"Image" -> {{"Satisfaction"}}[weight = 1, label = < β = {beta}' in dot

    def test_endogenous_node_shows_r_squared(self, cbsem_model) -> None:
        dot = dot_graph(cbsem_model)
        r2 = _rounded(cbsem_model.estimation.std.r2["Satisfaction"])
        assert (
            f'"Satisfaction" [label=<<B>Satisfaction </B>'
            f"<BR /><FONT POINT-SIZE='10'>R² = {r2}</FONT>>, shape = ellipse]"
        ) in dot

    def test_exogenous_factor_covariance_only(self, cbsem_model) -> None:
        dot = dot_graph(cbsem_model)
        cov_section = dot.split("// The covariances")[1]
        assert '"Image" -> {"Expectation"}' in cov_section
        assert "Satisfaction" not in cov_section

    def test_item_error_covariance_edge(self, cbsem_model) -> None:
        dot = dot_graph(cbsem_model)
        cov_section = dot.split("// The covariances")[1]
        observed = cbsem_model.estimation.par_table.observed
        theta = cbsem_model.estimation.std.theta
        value = _rounded(float(theta[observed.index("IMAG1"), observed.index("CUEX2")]))
        assert f'"IMAG1" -> {{"CUEX2"}}[label = < {value} >' in cov_section

    def test_measurement_edges_flip_for_sink(self, cbsem_model) -> None:
        # Satisfaction is a pure sink: its measurement edges flip outward
        dot = dot_graph(cbsem_model)
        assert '"Satisfaction" -> {"CUSA1"}' in dot


class TestCbsemDotIsValid:
    def test_dot_parses_with_graphviz(self, cbsem_model, cfa_model) -> None:
        pygraphviz = pytest.importorskip("pygraphviz")
        for model in (cbsem_model, cfa_model):
            pygraphviz.AGraph(string=dot_graph(model))
