"""Numeric constants shared across estimation (seminr defaults).

Every magic number the estimation code relies on lives here so tolerances and
loop bounds are in one place (plan "Implementation notes").
"""

from __future__ import annotations

#: Maximum simplePLS iterations (estimate_simplePLS.R default).
DEFAULT_MAX_IT = 300

#: Convergence exponent: converged when ``sum|Δweights| < 10**-stop_criterion``.
DEFAULT_STOP_CRITERION = 7

#: Warn when more than this share of a column is missing (clean_data.R).
MISSING_WARNING_SHARE = 0.05

#: Tolerance used by the R-parity tests.
PARITY_TOLERANCE = 1e-5
