"""R-style number-to-string formatting for DOT output.

R's ``paste0``/``glue`` coerce doubles with up to 15 significant digits and
trailing zeros trimmed — exactly C's ``%.15g``. All numbers interpolated into
DOT strings must go through :func:`r_num` for string parity with seminr.
"""

from __future__ import annotations

import math


def r_num(value: float | int) -> str:
    """Format a number the way R's ``paste0`` renders a double (%.15g)."""
    if isinstance(value, bool):
        raise TypeError("r_num expects a number, not a bool")
    if isinstance(value, int):
        return str(value)
    return f"{value:.15g}"


def pvalr(pval: float, sig_limit: float = 0.001, digits: int = 3, html: bool = False) -> str:
    """Format a p-value with an equal/less-than sign, as seminr's ``pvalr`` (plot_utils.R:28).

    Full digits below .10, two digits above, ``< sig_limit`` when under the
    reporting floor.
    """

    def roundr(x: float, digits: int) -> str:
        res = f"{x:.{digits}f}"
        zzz = "0." + "0" * digits
        if res == f"-{zzz}":
            res = zzz
        return f"= {res}"

    if pval < sig_limit:
        limit = f"{sig_limit:g}"
        return f"&lt; {limit}" if html else f"< {limit}"
    if pval > 0.1:
        return roundr(pval, digits=2)
    return roundr(pval, digits=digits)


def psignr(
    pval: float, sig_limit: tuple[float, ...] = (0.05, 0.01, 0.001), html: bool = False
) -> str:
    """Significance stars for a p-value, as seminr's ``psignr`` (plot_utils.R:61)."""
    if math.isnan(pval):
        return ""
    return "*" * sum(1 for limit in sig_limit if pval < limit)
