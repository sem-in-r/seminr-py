"""MLR robust layer, replicating lavaan 0.6-21 under ``estimator="MLR"`` for
continuous complete data, single group, no meanstructure:
``se="robust.huber.white"`` (sandwich), ``test="yuan.bentler.mplus"``.

Provenance (digested in ``../seminr-ts/.claude/plans/PLAN.cbsem-robust.md`` F1):

- observed information = numeric Hessian of the analytic gradient of the unit
  objective ``0.5*F`` (lav_model_hessian.R:3-129: 4-point central difference,
  absolute ``h = 1e-6``, symmetrized).
- meat ``B0 = Delta' (SC'SC/N) Delta`` with structured casewise scores
  (lav_model_information.R:410-476, lav_mvnorm.R:567-616,875-920).
- sandwich ``VCOV = E.inv B0 E.inv / N`` (lav_model_vcov.R:218-293,589).
- Yuan-Bentler-Mplus trace: ``trace.h1 = tr(A1(S) Gamma)``,
  ``trace.h0 = tr(B0 E.inv)``; scaling factor ``c = (trace.h1 - trace.h0)/df``
  (lav_test_yuan_bentler.R:374-430, lav_mvnorm_h1.R:375-454).
- ``Gamma = Zc'Zc/N`` over ``Z_i = vech(yc_i yc_i')`` (lav_samplestats_gamma.R:420-520).
- the independence (baseline) model gets identical treatment; its observed
  information is diagonal ``0.5/s_jj^2``, so ``E.inv_b = diag(2 s_jj^2)``.

Ports ``../seminr-ts/src/cbsem/robust.ts`` line-by-line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from seminr.cbsem.ml_fit import MlFitResult, ml_gradient
from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.sigma import Matrix, implied_sigma
from seminr.cbsem.standard_errors import delta_matrix
from seminr.estimate.data import Dataset
from seminr.math.solve import inverse


@dataclass(frozen=True)
class RobustLayer:
    """Everything the MLR summary needs beyond the ML fit."""

    #: Sandwich parameter covariance matrix (npar x npar, already ``/ N``).
    vcov: Matrix
    #: Robust standard errors in free-parameter order.
    se: np.ndarray
    #: ``tr(A1(S) Gamma)`` -- saturated-model trace (model-independent).
    trace_h1: float
    #: ``tr(B0 E.inv)`` for the fitted model.
    trace_h0: float
    #: trace of ``U Gamma = trace_h1 - trace_h0``.
    trace_u_gamma: float
    #: Yuan-Bentler-Mplus scaling factor ``c = trace_u_gamma / df`` (NaN if <= 0).
    scaling_factor: float
    #: Scaling factor of the baseline (independence) model.
    baseline_scaling_factor: float
    #: ``scaling.factor.h1 = trace_h1 / (p*(p+1)/2)``.
    scaling_factor_h1: float
    #: ``scaling.factor.h0 = trace_h0 / npar``.
    scaling_factor_h0: float


def _vech_pairs(p: int) -> list[tuple[int, int]]:
    """Column-major lower-triangle ``(i >= j)`` index pairs, lavaan's vech order."""
    return [(i, j) for j in range(p) for i in range(j, p)]


def observed_information(pt: CbsemParTable, s: Matrix, theta: np.ndarray) -> Matrix:
    """Observed information: numeric Hessian of the analytic gradient of ``0.5*F``.

    Replicates lavaan's scheme exactly: a 4-point central difference with absolute
    step ``h = 1e-6``, then symmetrized.
    """
    x0 = np.asarray(theta, dtype=np.float64)
    npar = len(x0)
    h = 1e-6
    hessian = np.zeros((npar, npar), dtype=np.float64)

    def grad_at(j: int, offset: float) -> np.ndarray:
        x = x0.copy()
        x[j] += offset
        return ml_gradient(pt, s, x)

    for j in range(npar):
        gl2 = grad_at(j, -2 * h)
        gl = grad_at(j, -h)
        gr = grad_at(j, h)
        gr2 = grad_at(j, 2 * h)
        hessian[:, j] = (gl2 - 8 * gl + 8 * gr - gr2) / (12 * h)
    return (hessian + hessian.T) / 2.0


def casewise_scores(data: Dataset, sigma_inv: Matrix, means: np.ndarray) -> Matrix:
    """Casewise scores w.r.t. ``vech(Sigma)`` at the structured model-implied Sigma.

    ``W = Yc Sigma^-1``; ``SC[.,(i,j)] = W[.,i] W[.,j] - Sigma^-1[i,j]``, with the
    diagonal-position columns halved (lav_mvnorm_scores_vech_sigma).
    """
    y = np.asarray(data.values, dtype=np.float64)
    n, p = y.shape
    yc = y - means
    w = yc @ sigma_inv  # n x p
    pairs = _vech_pairs(p)
    sc = np.empty((n, len(pairs)), dtype=np.float64)
    for a, (i, j) in enumerate(pairs):
        col = w[:, i] * w[:, j] - sigma_inv[i, j]
        if i == j:
            col = col / 2.0
        sc[:, a] = col
    return sc


def gamma_matrix(data: Dataset) -> Matrix:
    """ADF fourth-moment matrix ``Gamma = Zc'Zc/N`` with ``Z_i = vech(yc_i yc_i')``.

    ``Zc`` is column-centered; the denominator is N (``gamma.n.minus.one = FALSE``).
    """
    y = np.asarray(data.values, dtype=np.float64)
    n, p = y.shape
    yc = y - y.mean(axis=0)
    pairs = _vech_pairs(p)
    z = np.empty((n, len(pairs)), dtype=np.float64)
    for a, (i, j) in enumerate(pairs):
        z[:, a] = yc[:, i] * yc[:, j]
    zc = z - z.mean(axis=0)
    return np.asarray((zc.T @ zc) / n, dtype=np.float64)


def a1_matrix(a_inv: Matrix) -> Matrix:
    """Expected h1 information in vech space: ``0.5 D'(Ainv (x) Ainv) D``.

    ``D`` is the duplication matrix; ``a_inv`` a symmetric inverse covariance.
    """
    p = a_inv.shape[0]
    pairs = _vech_pairs(p)
    out = np.zeros((len(pairs), len(pairs)), dtype=np.float64)
    for a, (i, j) in enumerate(pairs):
        dup_a = [(i, j)] if i == j else [(i, j), (j, i)]
        for b in range(a, len(pairs)):
            k, ell = pairs[b]
            dup_b = [(k, ell)] if k == ell else [(k, ell), (ell, k)]
            total = 0.0
            for r, sidx in dup_a:
                for t, u in dup_b:
                    total += a_inv[r, t] * a_inv[sidx, u]
            v = 0.5 * total
            out[a, b] = v
            out[b, a] = v
    return out


def _trace_product(a: Matrix, b: Matrix) -> float:
    """``tr(A B) = sum_ij A[i,j] B[j,i]``."""
    return float(np.sum(a * b.T))


def robust_layer(pt: CbsemParTable, fit: MlFitResult, s: Matrix, data: Dataset) -> RobustLayer:
    """Full MLR robust layer: sandwich VCOV/SEs + Yuan-Bentler-Mplus scaling factors."""
    y = np.asarray(data.values, dtype=np.float64)
    n = y.shape[0]
    p = s.shape[0]
    pstar = p * (p + 1) // 2
    npar = len(fit.theta)
    df = pstar - npar
    means = y.mean(axis=0)

    # Bread: inverse observed information.
    e_inv = inverse(observed_information(pt, s, fit.theta))

    # Meat: B0 = Delta' (SC'SC/N) Delta, computed as (SC Delta)'(SC Delta)/N.
    sigma_inv = inverse(implied_sigma(fit.matrices))
    sc = casewise_scores(data, sigma_inv, means)
    delta = delta_matrix(pt, fit.matrices)
    sc_theta = sc @ delta  # n x npar
    b0 = (sc_theta.T @ sc_theta) / n

    n_var_cov = e_inv @ b0 @ e_inv
    vcov = n_var_cov / n
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    # Yuan-Bentler-Mplus traces (h1 side is model-independent).
    gamma = gamma_matrix(data)
    a1 = a1_matrix(inverse(s))
    trace_h1 = _trace_product(a1, gamma)
    trace_h0 = _trace_product(b0, e_inv)
    trace_u_gamma = trace_h1 - trace_h0
    scaling_factor = trace_u_gamma / df if trace_u_gamma > 0 else math.nan

    # Baseline (independence) model: theta_b = diag(S); scores are the vech
    # diagonal columns at Sigma_b = diag(S); observed info = diag(0.5/s_jj^2).
    sc_b = np.empty((n, p), dtype=np.float64)
    for j in range(p):
        sjj = s[j, j]
        wj = (y[:, j] - means[j]) / sjj
        sc_b[:, j] = 0.5 * (wj * wj - 1.0 / sjj)
    trace_h0_b = 0.0
    for j in range(p):
        b0jj = float(np.sum(sc_b[:, j] * sc_b[:, j])) / n
        trace_h0_b += b0jj * 2.0 * s[j, j] * s[j, j]
    df_b = pstar - p
    trace_u_gamma_b = trace_h1 - trace_h0_b
    baseline_scaling_factor = trace_u_gamma_b / df_b if trace_u_gamma_b > 0 else math.nan

    return RobustLayer(
        vcov=vcov,
        se=se,
        trace_h1=trace_h1,
        trace_h0=trace_h0,
        trace_u_gamma=trace_u_gamma,
        scaling_factor=scaling_factor,
        baseline_scaling_factor=baseline_scaling_factor,
        scaling_factor_h1=trace_h1 / pstar,
        scaling_factor_h0=trace_h0 / npar,
    )
