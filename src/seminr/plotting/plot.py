"""``plot()``, the SeminrPlot value object, ``save_plot()``, and the last-plot cache.

R's ``plot.seminr_model`` hands the DOT string to DiagrammeR/viz.js; the Python
port wraps it in :class:`SeminrPlot`, which renders inline in Jupyter
(``_repr_svg_``), saves to svg/png/pdf/dot/gv, and always exposes the raw
``.dot`` source. ``save_plot()``/``last_seminr_plot()`` mirror seminr's
last-plot workflow (plot_lastplot.R).
"""

from __future__ import annotations

import tempfile
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from seminr.plotting import _render
from seminr.plotting.dot_graph import dot_graph
from seminr.plotting.htmt import dot_graph_htmt
from seminr.plotting.theme import SeminrTheme

#: Graphviz output formats save() dispatches on (plus dot/gv source dumps).
_RENDER_FORMATS = ("svg", "png", "pdf", "ps", "webp")


@dataclass
class SeminrPlot:
    """A rendered-on-demand seminr plot: a DOT string plus rendering helpers."""

    dot: str

    def __str__(self) -> str:
        return self.dot

    def _repr_svg_(self) -> str:
        """Inline SVG for Jupyter display."""
        return _render.render_svg(self.dot)

    def save(self, filename: str, width: float | None = None, height: float | None = None) -> None:
        """Save to file; the format follows the extension (svg/png/pdf/ps/webp/dot/gv).

        ``width``/``height`` are pixels (as R's ``save_plot``); when given they
        map onto Graphviz's ``size`` attribute at 96 dpi.
        """
        path = Path(filename)
        extension = path.suffix.lstrip(".").lower()
        if extension in ("dot", "gv"):
            path.write_text(self.dot + "\n", encoding="utf-8")
            return
        if extension not in _RENDER_FORMATS:
            raise ValueError(
                f"Unsupported file type: '{extension}'. "
                "Please use svg, png, pdf, ps, webp, dot, or gv."
            )
        graph_args: tuple[str, ...] = ()
        if width is not None or height is not None:
            w_in = (width if width is not None else height or 0) / 96
            h_in = (height if height is not None else width or 0) / 96
            graph_args = (f"-Gsize={w_in},{h_in}!",)
        path.write_bytes(_render.render_bytes(self.dot, extension, graph_args))

    def show(self) -> None:
        """Render to a temporary SVG and open it in the default viewer."""
        svg = self._repr_svg_()
        with tempfile.NamedTemporaryFile(
            "w", suffix=".svg", delete=False, encoding="utf-8"
        ) as fh:
            fh.write(svg)
            temp_name = fh.name
        webbrowser.open(f"file://{temp_name}")


# Last-plot cache (plot_lastplot.R)
_last_plot: SeminrPlot | None = None


def set_last_seminr_plot(value: SeminrPlot | None) -> None:
    """Store the most recent plot for ``save_plot()`` (plot_lastplot.R:18)."""
    global _last_plot
    _last_plot = value


def last_seminr_plot() -> SeminrPlot | None:
    """Retrieve the most recent plot (plot_lastplot.R:26)."""
    return _last_plot


def plot(
    model: Any,
    title: str = "",
    theme: SeminrTheme | None = None,
    alpha: float = 0.05,
    **kwargs: Any,
) -> SeminrPlot:
    """Plot a seminr model, as R's ``plot.seminr_model`` (plot_dot.R:30)."""
    res = SeminrPlot(dot_graph(model, title=title, theme=theme, alpha=alpha, **kwargs))
    set_last_seminr_plot(res)
    return res


def plot_htmt(
    model: Any,
    title: str = "HTMT Plot",
    theme: SeminrTheme | None = None,
    htmt_threshold: float = 1,
    omit_threshold_edges: bool = True,
    use_ci: bool = False,
) -> SeminrPlot:
    """Plot the HTMT construct network of a bootstrapped model (plot_htmt.R:64)."""
    res = SeminrPlot(
        dot_graph_htmt(
            model,
            title=title,
            theme=theme,
            htmt_threshold=htmt_threshold,
            omit_threshold_edges=omit_threshold_edges,
            use_ci=use_ci,
        )
    )
    set_last_seminr_plot(res)
    return res


def save_plot(
    filename: str = "RPlot.pdf",
    plot: SeminrPlot | None = None,
    width: float | None = None,
    height: float | None = None,
) -> None:
    """Save a seminr plot to file; defaults to the last plot created (plot_dot.R:141)."""
    if plot is None:
        plot = last_seminr_plot()
    if plot is None:
        raise ValueError("No compatible plot was created.")
    plot.save(filename, width=width, height=height)
