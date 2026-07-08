"""Sample and model-implied covariance matrices for covariance-based SEM.

LISREL all-y: ``Sigma = Lambda (I-B)^-1 Psi (I-B)^-T Lambda^T + Theta``. The
sample covariance uses lavaan's biased **N** denominator
(``sample.cov.rescale=TRUE``, ``likelihood="normal"``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from seminr.cbsem.partable import CbsemParTable
from seminr.estimate.data import Dataset
from seminr.math.solve import inverse

Matrix = npt.NDArray[np.float64]


def sample_covariance(data: Dataset) -> Matrix:
    """Biased (N-denominator) sample covariance over all columns of ``data``."""
    x = np.asarray(data.values, dtype=np.float64)
    n = x.shape[0]
    centered = x - x.mean(axis=0)
    s = (centered.T @ centered) / n
    return np.asarray((s + s.T) / 2, dtype=np.float64)  # exact symmetry


@dataclass
class ModelMatrices:
    """The LISREL model matrices materialized from a free-parameter vector.

    Not frozen: :func:`~seminr.cbsem.ml_fit.fit_ml` sign-normalizes the fitted
    matrices in place (mirrors seminr-ts' ``signNormalize``).
    """

    #: observed x latents (``lambda_`` avoids the Python keyword).
    lambda_: Matrix
    #: observed x observed (symmetric).
    theta: Matrix
    #: latents x latents (symmetric; diag fixed 1 under std.lv).
    psi: Matrix
    #: latents x latents, [target, source]; ``None`` for pure CFA.
    beta: Matrix | None = None


def build_model_matrices(pt: CbsemParTable, theta: npt.ArrayLike) -> ModelMatrices:
    """Materialize the LISREL matrices from the free-parameter vector."""
    values = np.asarray(theta, dtype=np.float64)
    p = len(pt.observed)
    k = len(pt.latents)
    lambda_ = np.zeros((p, k), dtype=np.float64)
    theta_m = np.zeros((p, p), dtype=np.float64)
    psi = np.zeros((k, k), dtype=np.float64)
    has_beta = any(fp.matrix == "beta" for fp in pt.free_params)
    beta = np.zeros((k, k), dtype=np.float64) if has_beta else None
    for i in range(k):
        psi[i, i] = 1.0  # std.lv: latent (residual) variances fixed

    for idx, fp in enumerate(pt.free_params):
        value = values[idx]
        if fp.matrix == "lambda":
            lambda_[fp.row, fp.col] = value
        elif fp.matrix == "beta":
            assert beta is not None
            beta[fp.row, fp.col] = value
        elif fp.matrix == "theta":
            theta_m[fp.row, fp.col] = value
            theta_m[fp.col, fp.row] = value
        elif fp.matrix == "psi":
            psi[fp.row, fp.col] = value
            psi[fp.col, fp.row] = value
    return ModelMatrices(lambda_=lambda_, theta=theta_m, psi=psi, beta=beta)


def ib_inverse(m: ModelMatrices) -> Matrix:
    """``(I - B)^-1``, or identity when there is no structural part."""
    k = m.psi.shape[0]
    if m.beta is None:
        return np.eye(k, dtype=np.float64)
    return inverse(np.eye(k, dtype=np.float64) - m.beta)


def latent_covariance(m: ModelMatrices) -> Matrix:
    """Latent covariance matrix ``VETA = (I-B)^-1 Psi (I-B)^-T``."""
    if m.beta is None:
        return m.psi
    e = ib_inverse(m)
    return np.asarray(e @ m.psi @ e.T, dtype=np.float64)


def implied_sigma(m: ModelMatrices) -> Matrix:
    """Model-implied covariance ``Sigma(theta)``."""
    veta = latent_covariance(m)
    sigma = m.lambda_ @ veta @ m.lambda_.T + m.theta
    return np.asarray((sigma + sigma.T) / 2, dtype=np.float64)  # exact symmetry
