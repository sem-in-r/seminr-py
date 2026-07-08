"""Failing tests for estimate_pls orchestration + missing-data handling (Slice 4.1d/4.2).

Ported from ``../seminr-ts/tests/estimate/estimatePls.test.ts`` and the
missing-data-report checks in ``missing.test.ts``.
"""

import numpy as np
import pytest

from estimate.tiny import tiny_data, tiny_mm, tiny_sm
from seminr.estimate.data import Dataset
from seminr.estimate.estimate_pls import estimate_pls, mean_replacement, na_omit
from seminr.model.mm_matrix import MmMatrix, MMRow
from seminr.model.validate import missing_data_report
from seminr.specify.constructs import composite, constructs, regression_weights, single_item


class TestMeanReplacement:
    def test_replaces_missing_with_column_mean(self):
        result = mean_replacement(
            Dataset(columns=("a", "b"), values=np.array([[1.0, 10.0], [np.nan, 20.0], [3.0, 30.0]]))
        )
        assert result.data.values[1, 0] == 2.0
        assert result.data.values[1, 1] == 20.0

    def test_warns_above_five_percent_missing(self):
        values = np.array([[i + 1.0, i + 1.0] for i in range(10)])
        values[0, 0] = np.nan
        result = mean_replacement(Dataset(columns=("a", "b"), values=values))
        assert len(result.warnings) == 1
        assert "10.0% of data missing for indicator a" in result.warnings[0]

    def test_no_warning_at_or_below_five_percent(self):
        values = np.array([[i + 1.0] for i in range(20)])
        values[0, 0] = np.nan
        result = mean_replacement(Dataset(columns=("a",), values=values))
        assert result.warnings == []


class TestEstimatePlsOrchestration:
    def test_estimates_tiny_model_end_to_end(self):
        model = estimate_pls(tiny_data, tiny_mm, tiny_sm)
        assert model.iterations == 8
        assert model.kind == "pls"
        assert model.settings.max_it == 300
        assert model.settings.stop_criterion == 7
        # composite tiny model reproduces the bare simplePls path coefficients
        assert model.path_coef.get("M", "Y") == pytest.approx(0.6885087884685204, abs=1e-10)

    def test_missing_value_markers_are_mean_replaced(self):
        values = tiny_data.values.copy()
        values[0, 0] = -99.0
        model = estimate_pls(
            Dataset(columns=tiny_data.columns, values=values),
            tiny_mm,
            tiny_sm,
            missing_value=-99.0,
        )
        # x1 column mean of the remaining values (2..6) = 4 replaces the marker
        assert model.data.values[0, 0] == pytest.approx(4.0, abs=1e-12)

    def test_rejects_single_item_mode_b(self):
        mm = constructs(
            composite("X", ["x1", "x2"]),
            composite("M", single_item("m1"), regression_weights),
            composite("Y", ["y1", "y2"]),
        )
        with pytest.raises(ValueError, match=r"(?i)single item.*mode B"):
            estimate_pls(tiny_data, mm, tiny_sm)

    def test_non_convergence_surfaces_as_iterations_equal_maxit(self):
        model = estimate_pls(tiny_data, tiny_mm, tiny_sm, max_it=2)
        assert model.iterations == 2

    def test_keyword_form_matches_positional(self):
        positional = estimate_pls(tiny_data, tiny_mm, tiny_sm)
        named = estimate_pls(data=tiny_data, measurement_model=tiny_mm, structural_model=tiny_sm)
        assert named.iterations == positional.iterations
        assert named.path_coef.get("X", "Y") == pytest.approx(positional.path_coef.get("X", "Y"))


class TestMissingDataReport:
    def test_all_valid_message(self):
        mm_matrix = MmMatrix.from_rows([MMRow("X", "a", "A"), MMRow("X", "b", "A")])
        report = missing_data_report(np.array([[1.0, 2.0], [3.0, 4.0]]), ("a", "b"), mm_matrix)
        assert report == "All 2 observations are valid."

    def test_lists_incomplete_rows_with_seminr_text(self):
        mm_matrix = MmMatrix.from_rows([MMRow("X", "a", "A"), MMRow("X", "b", "A")])
        report = missing_data_report(
            np.array([[1.0, 2.0], [np.nan, 2.0], [1.0, np.nan], [1.0, 2.0]]),
            ("a", "b"),
            mm_matrix,
        )
        assert report == (
            "Data rows 2, 3 contain missing values and will be omitted.\n"
            "Total number of complete cases: 2"
        )


class TestNaOmit:
    def test_strategy_drops_only_incomplete_rows(self):
        values = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
        result = na_omit(Dataset(columns=("a", "b"), values=values))
        assert result.data.values.tolist() == [[1.0, 2.0], [4.0, 5.0]]
        assert result.warnings == []

    def test_estimate_pls_omits_rows_but_rawdata_keeps_all(self):
        values = tiny_data.values.copy()
        values[0, 0] = np.nan
        data = Dataset(columns=tiny_data.columns, values=values)
        model = estimate_pls(data, tiny_mm, tiny_sm, missing=na_omit)
        # the incomplete first row is dropped from the estimation data...
        assert model.data.values.shape[0] == 5
        # ...but rawdata retains every original row
        assert model.rawdata.values.shape[0] == 6
