"""ML discrepancy function, analytic gradient, and fitting for covariance SEM.

Minimizes ``0.5*F`` with ``F = log|Sigma| + tr(S Sigma^-1) - log|S| - p``
(lavaan's objective under ``estimator="ML"``, ``likelihood="normal"``). The
optimizer is SciPy's BFGS driven by the analytic gradient (Q8 decision recorded
in the plan's Slice 14 findings).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.sigma import (
    Matrix,
    ModelMatrices,
    build_model_matrices,
    ib_inverse,
    implied_sigma,
    latent_covariance,
)


def _chol_logdet_inv(a: Matrix) -> tuple[float, Matrix]:
    """Return ``(log|A|, A^-1)`` via Cholesky; raises ``np.linalg.LinAlgError`` if non-PD."""
    c, lower = cho_factor(a, lower=True, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
    inv = cho_solve((c, lower), np.eye(a.shape[0]), check_finite=False)
    return logdet, np.asarray(inv, dtype=np.float64)


def _sigma_inverse(sigma: Matrix) -> Matrix:
    """Inverse of Sigma via Cholesky, tolerant of the non-PD points the line search probes.

    The objective returns ``+inf`` at non-PD Sigma so those steps are rejected,
    but SciPy still evaluates the gradient there; a pseudo-inverse keeps it finite.
    """
    try:
        c, lower = cho_factor(sigma, lower=True, check_finite=False)
        return np.asarray(cho_solve((c, lower), np.eye(sigma.shape[0]), check_finite=False))
    except np.linalg.LinAlgError:
        return np.asarray(np.linalg.pinv(sigma), dtype=np.float64)


def ml_objective(pt: CbsemParTable, s: Matrix, theta: npt.ArrayLike) -> float:
    """``0.5*F_ML`` at the given free-parameter vector; ``+inf`` when Sigma is not PD."""
    sigma = implied_sigma(build_model_matrices(pt, theta))
    try:
        log_det_sigma, sigma_inv = _chol_logdet_inv(sigma)
    except np.linalg.LinAlgError:
        return math.inf
    log_det_s = 2.0 * float(np.sum(np.log(np.diag(cho_factor(s, lower=True)[0]))))
    p = s.shape[0]
    trace = float(np.sum(s * sigma_inv.T))
    return float(0.5 * (log_det_sigma + trace - log_det_s - p))


def ml_gradient(pt: CbsemParTable, s: Matrix, theta: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Analytic gradient of :func:`ml_objective` w.r.t. the free parameters."""
    m = build_model_matrices(pt, theta)
    sigma = implied_sigma(m)
    sigma_inv = _sigma_inverse(sigma)

    # g = d(0.5F)/dSigma = 0.5 * Sigma^-1 (Sigma - S) Sigma^-1  (symmetric)
    g = 0.5 * (sigma_inv @ (sigma - s) @ sigma_inv)

    e = ib_inverse(m)
    veta = latent_covariance(m)  # E Psi E^T
    lambda_e = m.lambda_ @ e  # p x k
    t = lambda_e.T @ g @ lambda_e  # k x k: E' L' G L E
    grad_beta_full = 2.0 * (t @ m.psi @ e.T) if m.beta is not None else None
    g_lambda_veta = g @ m.lambda_ @ veta  # p x k

    out = np.zeros(len(pt.free_params), dtype=np.float64)
    for idx, fp in enumerate(pt.free_params):
        if fp.matrix == "lambda":
            out[idx] = 2.0 * g_lambda_veta[fp.row, fp.col]
        elif fp.matrix == "beta":
            assert grad_beta_full is not None
            out[idx] = grad_beta_full[fp.row, fp.col]
        elif fp.matrix == "psi":
            out[idx] = t[fp.row, fp.col] if fp.row == fp.col else 2.0 * t[fp.row, fp.col]
        elif fp.matrix == "theta":
            out[idx] = g[fp.row, fp.col] if fp.row == fp.col else 2.0 * g[fp.row, fp.col]
    return out


def starting_values(pt: CbsemParTable, s: Matrix) -> npt.NDArray[np.float64]:
    """Deterministic starting values (lavaan's simple default).

    Loadings 1, regressions/covariances 0, residual item variances 0.5*diag(S).
    fabin3 is not needed to converge to the same optimum.
    """
    out = np.zeros(len(pt.free_params), dtype=np.float64)
    for i, fp in enumerate(pt.free_params):
        if fp.matrix == "lambda" or (fp.matrix == "beta" and fp.op == "=~"):
            out[i] = 1.0
        elif fp.matrix == "theta" and fp.row == fp.col:
            out[i] = 0.5 * s[fp.row, fp.row]
    return out


@dataclass(frozen=True)
class MlFitResult:
    """The fitted, sign-normalized ML solution."""

    #: Free parameters in lavaan free-index order (sign-normalized).
    theta: npt.NDArray[np.float64]
    matrices: ModelMatrices
    #: ``0.5*F`` at the optimum (lavaan fmin).
    objective: float
    iterations: int
    converged: bool


def _sign_normalize(pt: CbsemParTable, m: ModelMatrices) -> None:
    """Flip factors so each latent's first measurement loading is positive."""
    k = len(pt.latents)
    for j in range(k):
        latent = pt.latents[j]
        first = next((fp for fp in pt.free_params if fp.op == "=~" and fp.lhs == latent), None)
        if first is None:
            continue
        if first.matrix == "lambda":
            value = m.lambda_[first.row, j]
        else:
            assert m.beta is not None
            value = m.beta[first.row, j]
        if value >= 0:
            continue
        m.lambda_[:, j] *= -1.0
        m.psi[:, j] *= -1.0
        m.psi[j, :] *= -1.0
        if m.beta is not None:
            m.beta[:, j] *= -1.0
            m.beta[j, :] *= -1.0


def _extract_theta(pt: CbsemParTable, m: ModelMatrices) -> npt.NDArray[np.float64]:
    """Read the free-parameter vector back out of (possibly sign-flipped) matrices."""
    out = np.zeros(len(pt.free_params), dtype=np.float64)
    for i, fp in enumerate(pt.free_params):
        if fp.matrix == "lambda":
            out[i] = m.lambda_[fp.row, fp.col]
        elif fp.matrix == "beta":
            assert m.beta is not None
            out[i] = m.beta[fp.row, fp.col]
        elif fp.matrix == "psi":
            out[i] = m.psi[fp.row, fp.col]
        elif fp.matrix == "theta":
            out[i] = m.theta[fp.row, fp.col]
    return out


#: Gradient infinity-norm below which a stalled optimizer run still counts as
#: converged (mirrors seminr-ts' ``stallGradTol``). At ``gtol=1e-9`` SciPy's BFGS
#: reaches the fixture optimum (grad ~1e-8) but reports precision-loss rather
#: than success; the true interior optimum is well within this bound.
STALL_GRAD_TOL = 1e-6


def fit_ml(
    pt: CbsemParTable,
    s: Matrix,
    *,
    max_iter: int = 10000,
    grad_tol: float = 1e-9,
    start: npt.ArrayLike | None = None,
) -> MlFitResult:
    """Fit the model by ML from a cold start; returns sign-normalized estimates.

    Uses SciPy BFGS with the analytic gradient. ``gtol`` is pushed to the
    double-precision floor (Q8): SciPy's Wolfe line search reaches the same
    optimum lavaan's BFGS-polished fixtures were generated at. SciPy reports
    ``success=False`` (precision loss) once objective decrease dies on the flat
    ridge, so -- as in seminr-ts -- a run with gradient infinity-norm below
    :data:`STALL_GRAD_TOL` still counts as converged.
    """
    x0 = np.asarray(start, dtype=np.float64) if start is not None else starting_values(pt, s)
    result = minimize(
        lambda t: ml_objective(pt, s, t),
        x0,
        jac=lambda t: ml_gradient(pt, s, t),
        method="BFGS",
        options={"gtol": grad_tol, "maxiter": max_iter},
    )
    grad_inf = float(np.max(np.abs(result.jac)))
    converged = bool(result.success) or grad_inf < STALL_GRAD_TOL
    matrices = build_model_matrices(pt, result.x)
    _sign_normalize(pt, matrices)
    return MlFitResult(
        theta=_extract_theta(pt, matrices),
        matrices=matrices,
        objective=float(result.fun),
        iterations=int(result.nit),
        converged=converged,
    )
