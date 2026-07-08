"""Ten Berge et al. (1999) correlation-preserving factor scores.

Mirrors seminr's ``calc_ten_berge_scores`` (``compute_ten_berge.R``) with inputs
from the fitted model: std.lv loadings (``Lambda * latent SD``), latent
correlations (``cor.lv``), and the raw item data standardized with
**N-denominator** SDs (lavaan sampstat cov diag). Ports
``../seminr-ts/src/cbsem/tenBerge.ts``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.sigma import Matrix, ModelMatrices
from seminr.cbsem.standardize import StandardizedSolution
from seminr.estimate.data import Dataset
from seminr.math.named_matrix import NamedMatrix
from seminr.math.solve import inverse


@dataclass(frozen=True)
class TenBergeResult:
    """Ten Berge factor scores and the score weights ``W``."""

    #: n x latents factor scores (rows are 1-based observation labels).
    scores: NamedMatrix
    #: observed x latents score weights.
    weights: NamedMatrix


def _sym_matrix_power(m: Matrix, power: float) -> Matrix:
    """``m^power`` via symmetric eigendecomposition (R's ``%^%``).

    For a negative power a rank-deficient matrix (e.g. ``L' R^-1 L`` when a
    higher-order factor has no direct indicators, so its column of ``L`` is the
    zero column) has a null eigenvalue whose ``lambda^power`` is unbounded. In
    exact arithmetic that direction lies in ``null(L)`` and is annihilated by the
    surrounding ``L`` product; seminr's raw ``eigen()`` gets away with a tiny
    positive eigenvalue there, whereas LAPACK can return a tiny negative one
    (``(-eps)^-0.5`` is NaN). Treat near-zero eigenvalues as the pseudo-inverse
    (powered value 0) for negative powers -- the mathematical limit seminr
    approximates -- and clamp negatives to zero for fractional positive powers.
    """
    vals, vecs = eigh(m)
    if power < 0:
        thresh = (float(vals[-1]) if vals.size else 0.0) * 1e-12
        powered = np.zeros_like(vals)
        mask = vals > thresh
        powered[mask] = vals[mask] ** power
    else:
        powered = np.clip(vals, 0.0, None) ** power
    return np.asarray((vecs * powered) @ vecs.T, dtype=np.float64)


def ten_berge_scores(
    pt: CbsemParTable,
    m: ModelMatrices,
    std: StandardizedSolution,
    data: Dataset,
) -> TenBergeResult:
    """Compute ten Berge scores/weights for the fitted model on ``data``."""
    x_raw = data.values
    n = x_raw.shape[0]

    # Standardize items with mean and N-denominator SD (lavaan sampstat cov diag).
    means = x_raw.mean(axis=0)
    sds = np.sqrt(((x_raw - means) ** 2).mean(axis=0))
    x = (x_raw - means) / sds

    # x is z-scored with N-denominator SDs, so the item correlation is X'X / n.
    r = (x.T @ x) / n

    # std.lv loadings: lambda * latent SD (latents standardized, observed not).
    lambda_std_lv = m.lambda_ * std.latent_sd[np.newaxis, :]
    phi = std.cor_lv

    r_sqrt_inv = _sym_matrix_power(r, -0.5)
    phi_sqrt = _sym_matrix_power(phi, 0.5)
    ell = lambda_std_lv @ phi_sqrt
    r_inv = inverse(r)
    inner = _sym_matrix_power(ell.T @ r_inv @ ell, -0.5)
    c = r_sqrt_inv @ ell @ inner
    w = r_sqrt_inv @ c @ phi_sqrt

    scores = x @ w
    row_names = tuple(str(i + 1) for i in range(n))
    return TenBergeResult(
        scores=NamedMatrix(row_names, tuple(pt.latents), np.ascontiguousarray(scores)),
        weights=NamedMatrix(tuple(pt.observed), tuple(pt.latents), np.ascontiguousarray(w)),
    )
