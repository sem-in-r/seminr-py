"""R-conventions math kernel over NumPy/SciPy.

The single place in the package that pins R's numeric conventions (n-1
denominators, type-7 quantiles, name-addressable matrices) -- nothing outside
``seminr.math`` calls ``np.std``/``np.cov``/``np.corrcoef`` directly.
"""

from __future__ import annotations

from seminr.math import solve, stats
from seminr.math.named_matrix import NamedMatrix
from seminr.math.stats import Standardized

__all__ = ["NamedMatrix", "Standardized", "solve", "stats"]
