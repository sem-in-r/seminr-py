"""Fit measures matching lavaan's ``fitMeasures()`` under estimator ML, single
group, complete data, no meanstructure.

Ports ``../seminr-ts/src/cbsem/fitMeasures.ts`` for the standard (ML) block. The
noncentral chi-square inversions for the RMSEA confidence interval and close-fit
p-values go through :data:`scipy.stats.ncx2` rather than seminr-ts' hand-rolled
series. The Yuan-Bentler-Mplus ``.scaled``/``.robust`` columns arrive with the
MLR robust layer (Slice 17); the incremental-fit and RMSEA helpers already carry
the ``c_hat`` parameters that block needs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

from seminr.cbsem.ml_fit import MlFitResult
from seminr.cbsem.partable import CbsemParTable
from seminr.cbsem.sigma import Matrix, implied_sigma

if TYPE_CHECKING:
    from seminr.cbsem.robust import RobustLayer


def _logdet(a: Matrix) -> float:
    c, _ = cho_factor(a, lower=True, check_finite=False)
    return 2.0 * float(np.sum(np.log(np.diag(c))))


def _inverse_pd(a: Matrix) -> Matrix:
    c = cho_factor(a, lower=True, check_finite=False)
    return np.asarray(cho_solve(c, np.eye(a.shape[0]), check_finite=False), dtype=np.float64)


# --- incremental fit family (c_hat/c_hat_n give the Brosseau-Liard & Savalei
# --- robust variants when both differ from 1) -------------------------------


def _cfi(
    x2: float, df: float, x2n: float, dfn: float, c_hat: float = 1, c_hat_n: float = 1
) -> float:
    t1 = max(x2 - c_hat * df, 0.0)
    t2 = max(x2 - c_hat * df, x2n - c_hat_n * dfn, 0.0)
    return 1.0 if t2 == 0 else 1.0 - t1 / t2


def _rni(
    x2: float, df: float, x2n: float, dfn: float, c_hat: float = 1, c_hat_n: float = 1
) -> float:
    t1 = x2 - c_hat * df
    t2 = x2n - c_hat_n * dfn
    return math.nan if t2 == 0 else 1.0 - t1 / t2


def _tli(
    x2: float, df: float, x2n: float, dfn: float, c_hat: float = 1, c_hat_n: float = 1
) -> float:
    t1 = (x2 - c_hat * df) * dfn
    t2 = (x2n - c_hat_n * dfn) * df
    if df > 0 and abs(t2) > 0:
        return 1.0 - t1 / t2
    return 1.0


def _rfi(x2: float, df: float, x2n: float, dfn: float) -> float:
    if df > dfn:
        return math.nan
    if df > 0 and dfn > 0:
        t1 = x2n / dfn - x2 / df
        t2 = x2n / dfn
        return 1.0 if (t1 < 0 or t2 < 0) else t1 / t2
    return 1.0


def _nfi(x2: float, df: float, x2n: float, dfn: float) -> float:
    if df > dfn or x2n == 0:
        return math.nan
    return (x2n - x2) / x2n if df > 0 else 1.0


def _pnfi(x2: float, df: float, x2n: float, dfn: float) -> float:
    if dfn > 0 and x2n > 0:
        return (df / dfn) * ((x2n - x2) / x2n)
    return math.nan


def _ifi(x2: float, df: float, x2n: float) -> float:
    t1 = x2n - x2
    t2 = x2n - df
    if t2 < 0:
        return 1.0
    if t2 == 0:
        return math.nan
    return t1 / t2


# --- RMSEA family (general form with c_hat) ---------------------------------


def _rmsea(x2: float, df: float, n: float, c_hat: float = 1) -> float:
    if not (df > 0):
        return 0.0
    return math.sqrt(max((x2 / n) / df - c_hat / n, 0.0))


def _rmsea_ci(x2: float, df: float, n: float, c_hat: float = 1) -> tuple[float, float]:
    """90% RMSEA confidence bounds via noncentral chi-square inversion."""
    lower = 0.0
    if df >= 1 and ncx2.cdf(x2, df, 0.0) - 0.95 >= 0:
        root = brentq(lambda lam: ncx2.cdf(x2, df, lam) - 0.95, 0.0, x2, xtol=1e-10)
        lower = math.sqrt((c_hat * root) / (n * df))
    upper = 0.0
    n_rmsea = max(n, x2 * 4)
    if df >= 1 and ncx2.cdf(x2, df, n_rmsea) - 0.05 <= 0 and ncx2.cdf(x2, df, 0.0) - 0.05 >= 0:
        root = brentq(lambda lam: ncx2.cdf(x2, df, lam) - 0.05, 0.0, n_rmsea, xtol=1e-10)
        upper = math.sqrt((c_hat * root) / (n * df))
    return lower, upper


def _rmsea_closefit(x2: float, df: float, n: float, c_hat: float = 1, h0: float = 0.05) -> float:
    if not (df > 0):
        return math.nan
    return float(1.0 - ncx2.cdf(x2, df, (n * df * h0 * h0) / c_hat))


def _rmsea_notclosefit(x2: float, df: float, n: float, c_hat: float = 1, h0: float = 0.08) -> float:
    if not (df > 0):
        return math.nan
    return float(ncx2.cdf(x2, df, (n * df * h0 * h0) / c_hat))


def fit_measures(
    pt: CbsemParTable,
    s: Matrix,
    fit: MlFitResult,
    n: int,
    robust: RobustLayer | None = None,
) -> dict[str, float]:
    """The standard (ML) fit-measure vector: ~21 measures matching lavaan.

    When ``robust`` (the MLR sandwich/Yuan-Bentler-Mplus layer) is supplied, the
    ``.scaled`` and Brosseau-Liard/Savalei ``.robust`` columns are appended.
    """
    p = s.shape[0]
    pstar = (p * (p + 1)) // 2
    npar = len(pt.free_params)
    df = pstar - npar
    fmin = fit.objective
    chisq = 2.0 * n * fmin
    pvalue = float(1.0 - chi2.cdf(chisq, df)) if df > 0 else 1.0

    # Baseline (independence) model: Sigma = diag(S) — closed form.
    log_det_s = _logdet(s)
    sum_log_diag = float(np.sum(np.log(np.diag(s))))
    baseline_f = sum_log_diag - log_det_s
    baseline_chisq = n * baseline_f
    baseline_df = pstar - p
    baseline_pvalue = float(1.0 - chi2.cdf(baseline_chisq, baseline_df)) if baseline_df > 0 else 1.0

    # Log-likelihoods (likelihood="normal": N-denominator S is the MLE).
    sigma = implied_sigma(fit.matrices)
    sigma_inv = _inverse_pd(sigma)
    trace = float(np.sum(s * sigma_inv))
    logl = (-n / 2.0) * (p * math.log(2 * math.pi) + _logdet(sigma) + trace)
    unrestricted_logl = (-n / 2.0) * (p * math.log(2 * math.pi) + log_det_s + p)
    aic = -2.0 * logl + 2.0 * npar
    bic = -2.0 * logl + npar * math.log(n)
    bic2 = -2.0 * logl + npar * math.log((n + 2) / 24.0)

    rmsea_ci_lower, rmsea_ci_upper = _rmsea_ci(chisq, df, n)

    # SRMR (Bentler): residuals scaled by observed SDs, diagonal included.
    sd = np.sqrt(np.diag(s))
    ssq = 0.0
    for i in range(p):
        for j in range(i + 1):
            resid = (s[i, j] - sigma[i, j]) / (sd[i] * sd[j])
            ssq += resid * resid
    srmr = math.sqrt(ssq / pstar)

    out: dict[str, float] = {
        "npar": float(npar),
        "fmin": fmin,
        "chisq": chisq,
        "df": float(df),
        "pvalue": pvalue,
        "baseline.chisq": baseline_chisq,
        "baseline.df": float(baseline_df),
        "baseline.pvalue": baseline_pvalue,
        "cfi": _cfi(chisq, df, baseline_chisq, baseline_df),
        "tli": _tli(chisq, df, baseline_chisq, baseline_df),
        "nnfi": _tli(chisq, df, baseline_chisq, baseline_df),
        "rfi": _rfi(chisq, df, baseline_chisq, baseline_df),
        "nfi": _nfi(chisq, df, baseline_chisq, baseline_df),
        "pnfi": _pnfi(chisq, df, baseline_chisq, baseline_df),
        "ifi": _ifi(chisq, df, baseline_chisq),
        "rni": _rni(chisq, df, baseline_chisq, baseline_df),
        "logl": logl,
        "unrestricted.logl": unrestricted_logl,
        "aic": aic,
        "bic": bic,
        "bic2": bic2,
        "ntotal": float(n),
        "rmsea": _rmsea(chisq, df, n),
        "rmsea.ci.lower": rmsea_ci_lower,
        "rmsea.ci.upper": rmsea_ci_upper,
        "rmsea.ci.level": 0.9,
        "rmsea.pvalue": _rmsea_closefit(chisq, df, n),
        "rmsea.close.h0": 0.05,
        "rmsea.notclose.pvalue": _rmsea_notclosefit(chisq, df, n),
        "rmsea.notclose.h0": 0.08,
        "srmr": srmr,
    }

    if robust is None:
        return out

    # --- Yuan-Bentler-Mplus scaled + robust columns -------------------------
    c = robust.scaling_factor
    c_b = robust.baseline_scaling_factor
    chisq_scaled = chisq / c
    baseline_chisq_scaled = baseline_chisq / c_b

    out["chisq.scaled"] = chisq_scaled
    out["df.scaled"] = float(df)
    out["pvalue.scaled"] = float(1.0 - chi2.cdf(chisq_scaled, df)) if df > 0 else 1.0
    out["chisq.scaling.factor"] = c
    out["baseline.chisq.scaled"] = baseline_chisq_scaled
    out["baseline.df.scaled"] = float(baseline_df)
    out["baseline.pvalue.scaled"] = (
        float(1.0 - chi2.cdf(baseline_chisq_scaled, baseline_df)) if baseline_df > 0 else 1.0
    )
    out["baseline.chisq.scaling.factor"] = c_b

    out["cfi.scaled"] = _cfi(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["tli.scaled"] = _tli(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["cfi.robust"] = _cfi(chisq, df, baseline_chisq, baseline_df, c, c_b)
    out["tli.robust"] = _tli(chisq, df, baseline_chisq, baseline_df, c, c_b)
    out["nnfi.scaled"] = out["tli.scaled"]
    out["nnfi.robust"] = out["tli.robust"]
    out["rfi.scaled"] = _rfi(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["nfi.scaled"] = _nfi(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["pnfi.scaled"] = _pnfi(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["ifi.scaled"] = _ifi(chisq_scaled, df, baseline_chisq_scaled)
    out["rni.scaled"] = _rni(chisq_scaled, df, baseline_chisq_scaled, baseline_df)
    out["rni.robust"] = _rni(chisq, df, baseline_chisq, baseline_df, c, c_b)

    out["scaling.factor.h1"] = robust.scaling_factor_h1
    out["scaling.factor.h0"] = robust.scaling_factor_h0

    # Scaled RMSEA: raw statistic against df2 = trace(U Gamma)
    # (lav_fit_rmsea.R:332-341: XX2 = X2, df2 = sum(trace.UGamma)).
    df2 = robust.trace_u_gamma
    out["rmsea.scaled"] = _rmsea(chisq, df2, n)
    ci_lower_scaled, ci_upper_scaled = _rmsea_ci(chisq, df2, n)
    out["rmsea.ci.lower.scaled"] = ci_lower_scaled
    out["rmsea.ci.upper.scaled"] = ci_upper_scaled
    out["rmsea.pvalue.scaled"] = _rmsea_closefit(chisq, df2, n)
    out["rmsea.notclose.pvalue.scaled"] = _rmsea_notclosefit(chisq, df2, n)

    # Robust RMSEA: raw statistic with c.hat; CI/pvalues from the scaled
    # statistic (lav_fit_rmsea.R:425-495).
    out["rmsea.robust"] = _rmsea(chisq, df, n, c)
    ci_lower_robust, ci_upper_robust = _rmsea_ci(chisq_scaled, df, n, c)
    out["rmsea.ci.lower.robust"] = ci_lower_robust
    out["rmsea.ci.upper.robust"] = ci_upper_robust
    out["rmsea.pvalue.robust"] = _rmsea_closefit(chisq_scaled, df, n, c)
    out["rmsea.notclose.pvalue.robust"] = _rmsea_notclosefit(chisq_scaled, df, n, c)

    return out
