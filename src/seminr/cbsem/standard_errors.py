"""Standard errors (lavaan ``se="standard"``: expected information), z/p/CI
columns, and the parameterEstimates / standardizedSolution tables.

The expected information is ``I_kl = 0.5 tr(Sigma^-1 dSigma_k Sigma^-1 dSigma_l)``
(the closed trace form of ``Delta^T A1 Delta`` with the duplication matrix, which
it avoids materializing); ``VCOV = I^-1 / N``. Standardized-solution SEs use the
delta method: ``J VCOV J^T`` with ``J`` the numeric Jacobian of the std.all
transform. Ports ``../seminr-ts/src/cbsem/standardErrors.ts``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from seminr.cbsem.ml_fit import MlFitResult
from seminr.cbsem.partable import CbsemParTable, ParamMatrixName, ParamOp
from seminr.cbsem.sigma import (
    Matrix,
    ModelMatrices,
    build_model_matrices,
    ib_inverse,
    implied_sigma,
    latent_covariance,
)
from seminr.cbsem.standardize import StandardizedSolution, standardized_solution
from seminr.math.solve import inverse

Z975 = 1.959963984540054
"""``qnorm(0.975)`` — the 95% two-sided normal critical value."""


def _vech(m: Matrix) -> npt.NDArray[np.float64]:
    """Column-major lower triangle (incl. diagonal) of a symmetric matrix."""
    p = m.shape[0]
    return np.concatenate([m[j:, j] for j in range(p)])


def _matrix_of(
    matrices: ModelMatrices | StandardizedSolution, name: ParamMatrixName
) -> Matrix | None:
    if name == "lambda":
        return matrices.lambda_
    if name == "theta":
        return matrices.theta
    if name == "psi":
        return matrices.psi
    return matrices.beta


def sigma_derivatives(pt: CbsemParTable, m: ModelMatrices) -> list[Matrix]:
    """``dSigma/dtheta_k`` as full ``p x p`` matrices, one per free parameter."""
    p = len(pt.observed)
    e = ib_inverse(m)
    veta = latent_covariance(m)  # E Psi E'
    lambda_e = m.lambda_ @ e  # p x k
    lambda_veta = m.lambda_ @ veta  # p x k = Lambda E Psi E'
    epsi_et_lambda_t = lambda_veta.T  # k x p = E Psi E' Lambda'

    derivs: list[Matrix] = []
    for fp in pt.free_params:
        d = np.zeros((p, p), dtype=np.float64)
        if fp.matrix == "lambda":
            i = fp.row
            col = lambda_veta[:, fp.col]  # length p
            d[i, :] += col
            d[:, i] += col
        elif fp.matrix == "theta":
            d[fp.row, fp.col] = 1.0
            d[fp.col, fp.row] = 1.0
        elif fp.matrix == "psi":
            le1 = lambda_e[:, fp.row]
            le2 = lambda_e[:, fp.col]
            v = np.outer(le1, le2) + np.outer(le2, le1)
            if fp.row == fp.col:
                v = v / 2.0
            d += v
        else:  # beta
            le = lambda_e[:, fp.row]
            right = epsi_et_lambda_t[fp.col, :]
            v = np.outer(le, right)
            d += v + v.T
        derivs.append(d)
    return derivs


def delta_matrix(pt: CbsemParTable, m: ModelMatrices) -> Matrix:
    """Jacobian of ``vech(Sigma)`` w.r.t. the free parameters (pstar x npar)."""
    derivs = sigma_derivatives(pt, m)
    cols = [_vech(d) for d in derivs]
    if not cols:
        return np.zeros((0, 0), dtype=np.float64)
    return np.column_stack(cols)


@dataclass(frozen=True)
class StandardErrorsResult:
    """Parameter covariance matrix and SEs in free-parameter order."""

    vcov: Matrix
    se: npt.NDArray[np.float64]


def ml_standard_errors(pt: CbsemParTable, m: ModelMatrices, n: int) -> StandardErrorsResult:
    """Expected-information SEs: ``I_kl = 0.5 tr(Sigma^-1 dSigma_k Sigma^-1 dSigma_l)``."""
    sigma_inv = inverse(implied_sigma(m))
    derivs = sigma_derivatives(pt, m)
    npar = len(derivs)
    gs = [sigma_inv @ d @ sigma_inv for d in derivs]
    info = np.zeros((npar, npar), dtype=np.float64)
    for a in range(npar):
        for b in range(a, npar):
            s = 0.5 * float(np.sum(gs[a] * derivs[b]))
            info[a, b] = s
            info[b, a] = s
    vcov = inverse(info) / n
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return StandardErrorsResult(vcov=vcov, se=se)


@dataclass(frozen=True)
class SolutionRow:
    """One lavaan solution-table row: estimate, SE, z, p, and 95% CI."""

    lhs: str
    op: ParamOp
    rhs: str
    est: float
    se: float
    z: float | None
    pvalue: float | None
    ci_lower: float
    ci_upper: float


@dataclass(frozen=True)
class StandardizedRow(SolutionRow):
    """A :class:`SolutionRow` whose estimate is the std.all value."""

    est_std: float


def _two_sided_p(z: float) -> float:
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def _row_value(pt: CbsemParTable, i: int, matrices: ModelMatrices | StandardizedSolution) -> float:
    """Value of parameter-table row ``i`` inside (possibly standardized) matrices."""
    row = pt.rows[i]
    if row.free > 0:
        fp = pt.free_params[row.free - 1]
        m = _matrix_of(matrices, fp.matrix)
        return float(m[fp.row, fp.col]) if m is not None else float("nan")
    # Fixed rows: single-item theta (0) or psi diagonal (1 unstandardized).
    if row.op == "~~" and row.lhs in pt.latents:
        latent_idx = pt.latents.index(row.lhs)
        return float(matrices.psi[latent_idx, latent_idx])
    obs_idx = pt.observed.index(row.lhs)
    return float(matrices.theta[obs_idx, obs_idx])


def parameter_estimates_table(
    pt: CbsemParTable,
    fit: MlFitResult,
    n: int,
    se_override: npt.NDArray[np.float64] | None = None,
) -> list[SolutionRow]:
    """Unstandardized estimates with SEs, z, p, and 95% CIs (parameterEstimates).

    Pass ``se_override`` (e.g. robust sandwich SEs) to swap the
    expected-information SEs out.
    """
    se = se_override if se_override is not None else ml_standard_errors(pt, fit.matrices, n).se
    rows: list[SolutionRow] = []
    for i, row in enumerate(pt.rows):
        est = _row_value(pt, i, fit.matrices)
        row_se = float(se[row.free - 1]) if row.free > 0 else 0.0
        has_se = row_se > 0
        rows.append(
            SolutionRow(
                lhs=row.lhs,
                op=row.op,
                rhs=row.rhs,
                est=est,
                se=row_se,
                z=est / row_se if has_se else None,
                pvalue=_two_sided_p(est / row_se) if has_se else None,
                ci_lower=est - Z975 * row_se,
                ci_upper=est + Z975 * row_se,
            )
        )
    return rows


def standardized_solution_table(
    pt: CbsemParTable,
    fit: MlFitResult,
    n: int,
    vcov_override: Matrix | None = None,
) -> list[StandardizedRow]:
    """Completely standardized solution with delta-method SEs (standardizedSolution).

    ``J VCOV J^T`` where ``J`` is the numeric Jacobian of the std.all transform
    (central differences, ``h = 1e-6``). Pass ``vcov_override`` for robust SEs.
    """
    vcov = (
        vcov_override if vcov_override is not None else ml_standard_errors(pt, fit.matrices, n).vcov
    )
    n_rows = len(pt.rows)

    def std_vector(theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        std = standardized_solution(pt, build_model_matrices(pt, theta))
        return np.array([_row_value(pt, i, std) for i in range(n_rows)], dtype=np.float64)

    base = std_vector(fit.theta)
    npar = len(fit.theta)
    h = 1e-6
    jac = np.zeros((n_rows, npar), dtype=np.float64)
    for k in range(npar):
        up = fit.theta.copy()
        dn = fit.theta.copy()
        up[k] += h
        dn[k] -= h
        jac[:, k] = (std_vector(up) - std_vector(dn)) / (2.0 * h)
    jv = jac @ vcov
    se_std = np.sqrt(np.maximum(np.sum(jv * jac, axis=1), 0.0))

    rows: list[StandardizedRow] = []
    for i, row in enumerate(pt.rows):
        est = float(base[i])
        row_se = float(se_std[i])
        has_se = row_se > 0
        rows.append(
            StandardizedRow(
                lhs=row.lhs,
                op=row.op,
                rhs=row.rhs,
                est=est,
                est_std=est,
                se=row_se,
                z=est / row_se if has_se else None,
                pvalue=_two_sided_p(est / row_se) if has_se else None,
                ci_lower=est - Z975 * row_se,
                ci_upper=est + Z975 * row_se,
            )
        )
    return rows
