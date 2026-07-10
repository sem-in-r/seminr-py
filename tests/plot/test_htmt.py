"""DOT parity tests for the HTMT discriminant-validity plot (plot plan 4.1a)."""

import pytest

from plot.conftest import assert_dot_equal
from seminr.plotting import dot_graph_htmt


class TestHtmtSnapshots:
    def test_default(self, m6_boot) -> None:
        assert_dot_equal(dot_graph_htmt(m6_boot), "htmt_default")

    def test_all_edges(self, m6_boot) -> None:
        assert_dot_equal(
            dot_graph_htmt(m6_boot, omit_threshold_edges=False), "htmt_all_edges"
        )

    def test_use_ci_with_threshold(self, m6_boot) -> None:
        assert_dot_equal(
            dot_graph_htmt(m6_boot, htmt_threshold=0.9, use_ci=True), "htmt_ci"
        )

    def test_rejects_unbootstrapped_models(self, basic_reflective_model) -> None:
        with pytest.raises(TypeError, match="bootstrapped"):
            dot_graph_htmt(basic_reflective_model)
