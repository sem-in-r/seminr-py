"""Shared rendering helpers for the seminr demos.

Pure string building -- no estimation logic -- so the demos stay focused on the
modeling workflow. Formatters live here (in the demos), never in ``src``: the
package returns data objects, and per seminr's ``na.print`` default NaN cells
render as ``"."``.
"""
