"""DOT parity tests for specification-only plots (plot plan 2.1a).

R fabricates a unit-valued artificial ``pls_model`` for these (the
"artificial model trick") and reuses the estimated-model rendering path.
"""

from plot.conftest import ECSI_SM, assert_dot_equal, mixed_mm
from seminr import specify_model
from seminr.plotting import dot_graph


class TestSpecOnlySnapshots:
    def test_measurement_model(self) -> None:
        assert_dot_equal(dot_graph(mixed_mm()), "spec_measurement")

    def test_structural_model(self) -> None:
        assert_dot_equal(dot_graph(ECSI_SM), "spec_structural")

    def test_specified_model(self) -> None:
        assert_dot_equal(dot_graph(specify_model(mixed_mm(), ECSI_SM)), "spec_specified")
