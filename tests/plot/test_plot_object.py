"""Tests for SeminrPlot, plot(), save_plot(), and the renderer shim (plot plan 3.1a)."""

import pytest

import seminr.plotting._render as render
from seminr.plotting import (
    SeminrPlot,
    dot_graph,
    dot_graph_htmt,
    last_seminr_plot,
    plot,
    plot_htmt,
    save_plot,
    set_last_seminr_plot,
)


class TestSeminrPlot:
    def test_plot_wraps_dot_graph(self, basic_reflective_model) -> None:
        res = plot(basic_reflective_model)
        assert isinstance(res, SeminrPlot)
        assert res.dot == dot_graph(basic_reflective_model)

    def test_plot_forwards_title_theme_alpha(self, m6_boot) -> None:
        res = plot(m6_boot, title="Boot", alpha=0.01)
        assert res.dot == dot_graph(m6_boot, title="Boot", alpha=0.01)

    def test_plot_htmt_wraps_dot_graph_htmt(self, m6_boot) -> None:
        res = plot_htmt(m6_boot, htmt_threshold=0.9)
        assert isinstance(res, SeminrPlot)
        assert res.dot == dot_graph_htmt(m6_boot, htmt_threshold=0.9)

    def test_str_is_dot_source(self, basic_reflective_model) -> None:
        res = plot(basic_reflective_model)
        assert str(res) == res.dot


class TestLastPlotCache:
    def test_plot_sets_last_plot(self, basic_reflective_model) -> None:
        set_last_seminr_plot(None)
        res = plot(basic_reflective_model)
        assert last_seminr_plot() is res

    def test_plot_htmt_sets_last_plot(self, m6_boot) -> None:
        set_last_seminr_plot(None)
        res = plot_htmt(m6_boot)
        assert last_seminr_plot() is res


class TestSave:
    def test_save_dot_writes_source(self, basic_reflective_model, tmp_path) -> None:
        res = plot(basic_reflective_model)
        out = tmp_path / "model.dot"
        res.save(str(out))
        assert out.read_text(encoding="utf-8") == res.dot + "\n"

    def test_save_gv_writes_source(self, basic_reflective_model, tmp_path) -> None:
        res = plot(basic_reflective_model)
        out = tmp_path / "model.gv"
        res.save(str(out))
        assert out.read_text(encoding="utf-8") == res.dot + "\n"

    def test_save_plot_uses_last_plot(self, basic_reflective_model, tmp_path) -> None:
        res = plot(basic_reflective_model)
        out = tmp_path / "last.dot"
        save_plot(str(out))
        assert out.read_text(encoding="utf-8") == res.dot + "\n"

    def test_save_plot_without_plot_raises(self) -> None:
        set_last_seminr_plot(None)
        with pytest.raises(ValueError, match="No compatible plot"):
            save_plot("x.svg")

    def test_unsupported_extension_raises(self, basic_reflective_model, tmp_path) -> None:
        res = plot(basic_reflective_model)
        with pytest.raises(ValueError, match="file type"):
            res.save(str(tmp_path / "model.bmp"))


class TestRendererShim:
    def test_prefers_pygraphviz(self, monkeypatch) -> None:
        class FakeAGraph:
            def __init__(self, string: str) -> None:
                self.string = string

            def draw(self, format: str, prog: str) -> bytes:
                return f"fake-{format}-via-pygraphviz".encode()

        fake_module = type("FakePgv", (), {"AGraph": FakeAGraph})
        monkeypatch.setattr(render, "_import_pygraphviz", lambda: fake_module)
        assert render.render_bytes("digraph G {}", "svg") == b"fake-svg-via-pygraphviz"

    def test_falls_back_to_system_dot(self, monkeypatch) -> None:
        monkeypatch.setattr(render, "_import_pygraphviz", lambda: None)
        monkeypatch.setattr(render.shutil, "which", lambda name: "/usr/bin/dot")
        calls = {}

        def fake_run(cmd, **kwargs):
            calls["cmd"] = cmd

            class Result:
                returncode = 0
                stdout = b"fake-svg-via-dot"
                stderr = b""

            return Result()

        monkeypatch.setattr(render.subprocess, "run", fake_run)
        assert render.render_bytes("digraph G {}", "svg") == b"fake-svg-via-dot"
        assert calls["cmd"][0] == "/usr/bin/dot"
        assert "-Tsvg" in calls["cmd"]

    def test_raises_with_install_hint_when_no_renderer(self, monkeypatch) -> None:
        monkeypatch.setattr(render, "_import_pygraphviz", lambda: None)
        monkeypatch.setattr(render.shutil, "which", lambda name: None)
        with pytest.raises(RuntimeError, match="seminr\\[plot\\]"):
            render.render_bytes("digraph G {}", "svg")


HAS_RENDERER = render.renderer_available()


@pytest.mark.skipif(not HAS_RENDERER, reason="no Graphviz renderer available")
class TestRenderSmoke:
    def test_repr_svg(self, basic_reflective_model) -> None:
        res = plot(basic_reflective_model)
        svg = res._repr_svg_()
        assert "<svg" in svg

    def test_save_svg_and_png(self, basic_reflective_model, tmp_path) -> None:
        res = plot(basic_reflective_model)
        svg_path = tmp_path / "model.svg"
        png_path = tmp_path / "model.png"
        res.save(str(svg_path))
        res.save(str(png_path))
        assert b"<svg" in svg_path.read_bytes()
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
