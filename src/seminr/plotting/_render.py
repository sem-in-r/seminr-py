"""Renderer shim: turn DOT source into SVG/PNG/PDF bytes.

Resolution order (plan D1): the ``pygraphviz`` package if importable (its
wheels bundle Graphviz, so ``pip install "seminr[plot]"`` is batteries-included),
then a system ``dot`` executable on PATH, and otherwise a clear error — the
``.dot`` source itself is always available without any renderer.
"""

from __future__ import annotations

import shutil
import subprocess
from types import ModuleType

_INSTALL_HINT = (
    "No Graphviz renderer found. Install the plotting extra with "
    'pip install "seminr[plot]" (bundles Graphviz via pygraphviz), or install '
    "Graphviz so the `dot` executable is on your PATH. The DOT source is "
    "available without a renderer via the plot's .dot attribute."
)


def _import_pygraphviz() -> ModuleType | None:
    try:
        import pygraphviz
    except ImportError:
        return None
    return pygraphviz  # type: ignore[no-any-return]


def renderer_available() -> bool:
    """Whether any Graphviz renderer can be found."""
    return _import_pygraphviz() is not None or shutil.which("dot") is not None


def render_bytes(dot: str, format: str, graph_args: tuple[str, ...] = ()) -> bytes:
    """Render DOT source to the given Graphviz output format.

    ``graph_args`` are extra ``-G<name>=<value>`` style CLI arguments (also
    applied through pygraphviz where possible).
    """
    pygraphviz = _import_pygraphviz()
    if pygraphviz is not None:
        graph = pygraphviz.AGraph(string=dot)
        for arg in graph_args:
            if arg.startswith("-G") and "=" in arg:
                name, value = arg[2:].split("=", 1)
                graph.graph_attr[name] = value
        return bytes(graph.draw(format=format, prog="dot"))

    executable = shutil.which("dot")
    if executable is not None:
        result = subprocess.run(
            [executable, f"-T{format}", *graph_args],
            input=dot.encode("utf-8"),
            capture_output=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"dot failed with exit code {result.returncode}: "
                f"{result.stderr.decode('utf-8', 'replace')}"
            )
        return result.stdout

    raise RuntimeError(_INSTALL_HINT)


def render_svg(dot: str) -> str:
    """Render DOT source to an SVG string."""
    return render_bytes(dot, "svg").decode("utf-8")
