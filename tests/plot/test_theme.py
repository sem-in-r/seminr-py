"""Tests for the plotting theme system (plot plan 1.1a).

Ported from seminr's ``theme.R`` / ``theme_defaults.R`` / ``theme_current.R``.
R's dotted option names (``plot.title.fontsize``) become underscored Python
keyword arguments (``plot_title_fontsize``).
"""

import pytest

from seminr.plotting.theme import (
    SeminrTheme,
    edge_template_default,
    edge_template_minimal,
    node_endo_template_default,
    node_exo_template_default,
    seminr_theme_academic,
    seminr_theme_create,
    seminr_theme_dark,
    seminr_theme_default,
    seminr_theme_get,
    seminr_theme_set,
    seminr_theme_smart,
)


class TestThemeDefaults:
    def test_default_theme_matches_r_defaults(self) -> None:
        thm = seminr_theme_create()
        assert isinstance(thm, SeminrTheme)
        # plot.*
        assert thm.plot_title == ""
        assert thm.plot_title_fontsize == 24
        assert thm.plot_title_fontcolor == "black"
        assert thm.plot_fontname == "helvetica"
        assert thm.plot_splines is True
        assert thm.plot_rounding == 3
        assert thm.plot_adj is False
        assert thm.plot_specialcharacters is True
        assert thm.plot_randomizedweights is False
        assert thm.plot_bgcolor == "transparent"
        # mm.*
        assert thm.mm_node_color == "dimgrey"
        assert thm.mm_node_fill == "white"
        assert thm.mm_node_label_fontsize == 8
        assert thm.mm_node_label_fontcolor == "black"
        assert thm.mm_node_height == 1
        assert thm.mm_node_width == 1
        assert thm.mm_edge_positive_color == "dimgrey"
        assert thm.mm_edge_negative_color == "dimgrey"
        assert thm.mm_edge_positive_style == "solid"
        assert thm.mm_edge_negative_style == "dashed"
        assert thm.mm_edge_label_fontsize == 7
        assert thm.mm_edge_label_fontcolor == "black"
        assert thm.mm_edge_label_show is True
        assert thm.mm_edge_minlen == 1
        assert thm.mm_edge_width_multiplier == 3
        assert thm.mm_edge_width_offset == 0.5
        assert thm.mm_edge_use_outer_weights is True
        assert thm.mm_edge_boot_show_t_value is False
        assert thm.mm_edge_boot_show_p_value is False
        assert thm.mm_edge_boot_show_p_stars is True
        assert thm.mm_edge_boot_show_ci is False
        assert thm.mm_edge_boot_template == edge_template_minimal()
        # sm.*
        assert thm.sm_node_color == "black"
        assert thm.sm_node_fill == "white"
        assert thm.sm_node_label_fontsize == 12
        assert thm.sm_node_label_fontcolor == "black"
        assert thm.sm_node_height == 1
        assert thm.sm_node_width == 1
        assert thm.sm_node_endo_template == node_endo_template_default()
        assert thm.sm_node_exo_template == node_exo_template_default()
        assert thm.sm_edge_positive_color == "black"
        assert thm.sm_edge_negative_color == "black"
        assert thm.sm_edge_positive_style == "solid"
        assert thm.sm_edge_negative_style == "dashed"
        assert thm.sm_edge_label_fontsize == 9
        assert thm.sm_edge_label_fontcolor == "black"
        assert thm.sm_edge_label_show is True
        assert thm.sm_edge_label_all_betas is True
        assert thm.sm_edge_boot_show_t_value is False
        assert thm.sm_edge_boot_show_p_value is False
        assert thm.sm_edge_boot_show_p_stars is True
        assert thm.sm_edge_boot_show_ci is True
        assert thm.sm_edge_boot_template == edge_template_default()
        assert thm.sm_edge_minlen is None  # R: NA_integer_
        assert thm.sm_edge_width_offset == 0.5
        assert thm.sm_edge_width_multiplier == 5
        # construct.* / manifest.*
        assert thm.construct_reflective_shape == "ellipse"
        assert thm.construct_reflective_arrow == "backward"
        assert thm.construct_reflective_use_weights is False
        assert thm.construct_compositeA_shape == "hexagon"
        assert thm.construct_compositeA_arrow == "backward"
        assert thm.construct_compositeA_use_weights is False
        assert thm.construct_compositeB_shape == "hexagon"
        assert thm.construct_compositeB_arrow == "forward"
        assert thm.construct_compositeB_use_weights is True
        assert thm.manifest_reflective_shape == "box"
        assert thm.manifest_compositeA_shape == "box"
        assert thm.manifest_compositeB_shape == "box"

    def test_templates_match_r(self) -> None:
        assert node_endo_template_default() == (
            "<B>{name} </B><BR /><FONT POINT-SIZE='10'>{rstring}</FONT>"
        )
        assert node_exo_template_default() == "<B>{name} </B>"
        assert edge_template_default() == (
            "{variable} = {value}{stars}"
            "<BR /><FONT POINT-SIZE='7'>{civalue} {tvalue} {pvalue} </FONT>"
        )
        assert edge_template_minimal() == "{variable} = {value}{stars}"


class TestThemeValidation:
    def test_bad_arrow_direction_raises(self) -> None:
        with pytest.raises(ValueError, match="forward, backward, none"):
            seminr_theme_create(construct_reflective_arrow="sideways")

    def test_illegal_color_raises(self) -> None:
        with pytest.raises(ValueError, match="Illegal color-value"):
            seminr_theme_create(sm_node_fill="not-a-color")

    def test_hex_color_is_illegal_like_r(self) -> None:
        # R validates against grDevices::colors() names only, not hex codes
        with pytest.raises(ValueError, match="Illegal color-value"):
            seminr_theme_create(mm_node_color="#ff0000")

    def test_non_numeric_fontsize_raises(self) -> None:
        with pytest.raises(ValueError):
            seminr_theme_create(plot_title_fontsize="big")  # type: ignore[arg-type]

    def test_non_logical_splines_raises(self) -> None:
        with pytest.raises(ValueError):
            seminr_theme_create(plot_splines="yes")  # type: ignore[arg-type]

    def test_fontname_with_space_gets_quoted(self) -> None:
        thm = seminr_theme_create(plot_fontname="Comic Sans")
        assert thm.plot_fontname == "'Comic Sans'"

    def test_unused_parameter_warns(self) -> None:
        with pytest.warns(UserWarning, match="unused or ignored"):
            seminr_theme_create(plot_typo_option=1)

    def test_sm_edge_width_offset_argument_is_ignored_like_r(self) -> None:
        # theme.R:249 hardcodes 0.5 regardless of the argument
        thm = seminr_theme_create(sm_edge_width_offset=2.0)
        assert thm.sm_edge_width_offset == 0.5


class TestThemeVariants:
    def test_default_variant_equals_create(self) -> None:
        assert seminr_theme_default() == seminr_theme_create()

    def test_academic_is_all_ellipse_and_box(self) -> None:
        thm = seminr_theme_academic()
        assert thm.construct_reflective_shape == "ellipse"
        assert thm.construct_compositeA_shape == "ellipse"
        assert thm.construct_compositeB_shape == "ellipse"
        assert thm.manifest_reflective_shape == "box"
        assert thm.manifest_compositeA_shape == "box"
        assert thm.manifest_compositeB_shape == "box"
        assert thm.construct_compositeB_arrow == "forward"

    def test_smart_fills(self) -> None:
        thm = seminr_theme_smart()
        assert thm.sm_node_fill == "lightcyan"
        assert thm.mm_node_fill == "lightgoldenrodyellow"

    def test_dark_colors(self) -> None:
        thm = seminr_theme_dark()
        assert thm.plot_bgcolor == "black"
        assert thm.plot_title_fontcolor == "white"
        assert thm.sm_node_color == "white"
        assert thm.sm_node_fill == "darkslategray"
        assert thm.sm_node_label_fontcolor == "white"
        assert thm.sm_edge_label_fontcolor == "white"
        assert thm.sm_edge_negative_color == "firebrick"
        assert thm.sm_edge_positive_color == "white"
        assert thm.mm_node_color == "lightgray"
        assert thm.mm_node_fill == "darkgoldenrod4"
        assert thm.mm_node_label_fontcolor == "white"
        assert thm.mm_edge_label_fontcolor == "lightgray"
        assert thm.mm_edge_positive_color == "lightgray"
        assert thm.mm_edge_negative_color == "firebrick"


class TestActiveTheme:
    def test_get_returns_default_initially(self) -> None:
        original = seminr_theme_get()
        try:
            seminr_theme_set(seminr_theme_create())
            assert seminr_theme_get() == seminr_theme_create()
        finally:
            seminr_theme_set(original)

    def test_set_returns_previous_theme(self) -> None:
        original = seminr_theme_get()
        try:
            dark = seminr_theme_dark()
            old = seminr_theme_set(dark)
            assert old == original
            assert seminr_theme_get() is dark
        finally:
            seminr_theme_set(original)
