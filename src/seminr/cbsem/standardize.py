"""Completely standardized solution (lavaan std.all), cor.lv, R2, and path_coef."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from seminr.cbsem.lavaan_syntax import unlavaanify_name
from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.sigma import Matrix, ModelMatrices, implied_sigma, latent_covariance
from seminr.math.named_matrix import NamedMatrix
from seminr.model.sm_matrix import SmMatrix


@dataclass(frozen=True)
class StandardizedSolution:
    """The lavaan std.all solution plus the derived latent quantities."""

    #: std.all loadings (observed x latents).
    lambda_: Matrix
    #: std.all residual covariances (observed x observed).
    theta: Matrix
    #: std.all latent (residual) covariances.
    psi: Matrix
    #: Latent correlation matrix (lavaan cor.lv), = cov2cor(VETA).
    cor_lv: Matrix
    #: Model-implied observed SDs (sqrt diag Sigma).
    observed_sd: Matrix
    #: Latent SDs (sqrt diag VETA).
    latent_sd: Matrix
    #: R-squared per endogenous latent (lavInspect r2).
    r2: dict[str, float] = field(default_factory=dict)
    #: std.all regressions [target, source]; ``None`` for CFA.
    beta: Matrix | None = None


def _cov2cor_offdiag(m: Matrix) -> Matrix:
    """Residual covariances rendered as correlations off the diagonal; diag untouched.

    The diagonal is handled by the caller (total-variance scaled); this only
    fills off-diagonals with ``m_ij / sqrt(m_ii * m_jj)`` (0 when a diag is 0).
    """
    d = np.diag(m)
    denom = np.sqrt(np.outer(d, d))
    with np.errstate(divide="ignore", invalid="ignore"):
        cor = np.where(denom != 0, m / denom, 0.0)
    return np.asarray(cor, dtype=np.float64)


def standardized_solution(pt: CbsemParTable, m: ModelMatrices) -> StandardizedSolution:
    """Standardize the fitted LISREL matrices (lavaan lav_standardize std.all)."""
    sigma = implied_sigma(m)
    veta = latent_covariance(m)
    observed_sd = np.sqrt(np.diag(sigma))
    latent_sd = np.sqrt(np.diag(veta))

    lambda_ = m.lambda_ * (latent_sd[np.newaxis, :] / observed_sd[:, np.newaxis])

    # lavaan std.all: variances scale by total (implied) variances, but
    # covariances between residuals become residual CORRELATIONS (cov2cor on
    # theta/psi), not total-variance-scaled covariances.
    theta = _cov2cor_offdiag(m.theta)
    np.fill_diagonal(theta, np.diag(m.theta) / (observed_sd * observed_sd))
    psi = _cov2cor_offdiag(m.psi)
    np.fill_diagonal(psi, np.diag(m.psi) / (latent_sd * latent_sd))

    beta = (
        m.beta * (latent_sd[np.newaxis, :] / latent_sd[:, np.newaxis])
        if m.beta is not None
        else None
    )
    cor_lv = veta / np.outer(latent_sd, latent_sd)

    # R^2 = 1 - residual variance / total variance, for latents with a residual
    # (endogenous: regression targets and higher-order dimensions).
    endogenous: set[str] = set()
    for fp in pt.free_params:
        if fp.matrix == "beta":
            endogenous.add(fp.rhs if fp.op == "=~" else fp.lhs)
    r2: dict[str, float] = {}
    for i, latent in enumerate(pt.latents):
        if latent in endogenous:
            r2[latent] = 1.0 - m.psi[i, i] / veta[i, i]

    return StandardizedSolution(
        lambda_=np.asarray(lambda_, dtype=np.float64),
        theta=theta,
        psi=psi,
        cor_lv=np.asarray(cor_lv, dtype=np.float64),
        observed_sd=np.asarray(observed_sd, dtype=np.float64),
        latent_sd=np.asarray(latent_sd, dtype=np.float64),
        r2=r2,
        beta=np.asarray(beta, dtype=np.float64) if beta is not None else None,
    )


def path_coef_matrix(pt: CbsemParTable, std: StandardizedSolution, sm: SmMatrix) -> NamedMatrix:
    """seminr's ``path_coef``: standardized regressions, antecedents x outcomes.

    Non-existent paths are left as ``NaN`` (seminr's xtabs leaves them NA), and
    interaction names are un-lavaanified in the row labels.
    """
    antecedents = sm.all_exogenous()
    outcomes = sm.all_endogenous()
    assert std.beta is not None
    values = np.full((len(antecedents), len(outcomes)), np.nan, dtype=np.float64)
    for r, source in enumerate(antecedents):
        s_idx = pt.latents.index(source)
        for c, target in enumerate(outcomes):
            if sm.has_path(source, target):
                t_idx = pt.latents.index(target)
                values[r, c] = std.beta[t_idx, s_idx]
    return NamedMatrix(
        tuple(unlavaanify_name(a) for a in antecedents),
        tuple(outcomes),
        values,
    )
