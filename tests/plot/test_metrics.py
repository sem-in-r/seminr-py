"""Tests for R-compatible text metrics and number formatting (plot plan 1.2a).

Calibration targets come from R's committed DOT snapshots and from direct R
probes: ``strwidth(s, units="in")`` on the pdf device equals the plain 12pt
Helvetica AFM width sum (units/6000 inches); ``strheight`` is the constant
ascent of 'M' (718/6000 in) for any single-line string.
"""

from seminr.plotting._metrics import (
    get_construct_element_size,
    get_manifest_element_size,
    get_mm_element_offset,
    get_sm_element_offset,
    strheight_inches,
    strwidth_inches,
)
from seminr.plotting._rformat import r_num
from seminr.plotting.theme import seminr_theme_create

ECSI_CONSTRUCTS = [
    "Image",
    "Expectation",
    "Quality",
    "Value",
    "Satisfaction",
    "Complaints",
    "Loyalty",
]


class TestStrMetrics:
    def test_strwidth_matches_r_probe_values(self) -> None:
        # R: strwidth("Expectation", units="in") on pdf device
        assert strwidth_inches("Expectation") == 5225 / 6000
        assert strwidth_inches("CUSCO") == 3611 / 6000
        assert strwidth_inches("Quality*Expectation") == 8726 / 6000
        assert strwidth_inches("PERQ1*CUEX1") == 7113 / 6000

    def test_strheight_is_constant_ascent_of_m(self) -> None:
        assert strheight_inches("Image") == 718 / 6000
        assert strheight_inches("IMAG1") == 718 / 6000
        assert strheight_inches("gpqy") == 718 / 6000  # descenders don't matter

    def test_empty_string_has_zero_width(self) -> None:
        assert strwidth_inches("") == 0.0


class TestShapeOffsets:
    def test_mm_offsets(self) -> None:
        assert get_mm_element_offset("box") == (0.0, 0.05)
        assert get_mm_element_offset("rectangle") == (0.0, 0.05)
        assert get_mm_element_offset("ellipse") == (0.4, 0.4)
        assert get_mm_element_offset("hexagon") == (0.4, 0.3)

    def test_sm_offsets(self) -> None:
        assert get_sm_element_offset("box") == (0.2, 0.1)
        assert get_sm_element_offset("rectangle") == (0.2, 0.1)
        assert get_sm_element_offset("ellipse") == (0.4, 0.4)
        assert get_sm_element_offset("hexagon") == (0.4, 0.3)


class TestElementSizes:
    def test_construct_element_size_matches_snapshot(self) -> None:
        # snapshot: sm node width 1.27083333333333, height 1.03933333333333 (= 2x)
        thm = seminr_theme_create()
        width, height = get_construct_element_size(ECSI_CONSTRUCTS, thm)
        assert r_num(width) == "1.27083333333333"
        assert r_num(height * 2) == "1.03933333333333"

    def test_manifest_element_size_matches_snapshot(self) -> None:
        # snapshot: mm node width 0.601833333333333, height 0.169666666666667
        thm = seminr_theme_create()
        items = [
            *[f"IMAG{i}" for i in range(1, 6)],
            *[f"CUEX{i}" for i in range(1, 4)],
            *[f"PERQ{i}" for i in range(1, 8)],
            "PERV1",
            "PERV2",
            *[f"CUSA{i}" for i in range(1, 4)],
            "CUSCO",
            *[f"CUSL{i}" for i in range(1, 4)],
        ]
        width, height = get_manifest_element_size(items, thm)
        assert r_num(width) == "0.601833333333333"
        assert r_num(height) == "0.169666666666667"


class TestRNumberFormat:
    def test_matches_r_paste0_formatting(self) -> None:
        assert r_num(1.0393333333333332) == "1.03933333333333"
        assert r_num(0.1696666666666667) == "0.169666666666667"
        assert r_num(0.5 + 0.091 * 5) == "0.955"
        assert r_num(3.5) == "3.5"
        assert r_num(1.0) == "1"
        assert r_num(1) == "1"
        assert r_num(-0.091) == "-0.091"
        assert r_num(0.51) == "0.51"
        assert r_num(1000) == "1000"
