"""Covariance-based SEM (CBSEM/CFA): a from-scratch lavaan-parity ML estimator.

Ports ``../seminr-ts/src/cbsem/`` module-by-module: lavaan model-syntax generation,
the std.lv parameter table, LISREL Sigma assembly, the ML discrepancy function
with analytic gradient, the standardized solution, expected-information standard
errors, the ~21 fit measures, ten Berge factor scores, CBSEM interactions/HOC,
and the ``estimate_cfa``/``estimate_cbsem`` orchestration plus summaries. The MLR
robust inference layer (``robust.py``: sandwich SEs + Yuan-Bentler-Mplus
scaled/robust fit) is seminr's default estimator; ``estimator="ML"`` opts out.
"""

from __future__ import annotations
