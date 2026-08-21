"""Performance metrics, including the deflated Sharpe ratio.

The deflated Sharpe is the one that matters for scoring. It asks: given that
you tried `n_trials` configurations, how surprising is the best Sharpe you
found? A Sharpe of 1.4 after 500 trials is less impressive than a Sharpe of
0.9 after 3, and the arithmetic says so. This is why RESEARCH_LOG.md asks you
to declare your trial count — under-declaring it is caught by git history.

Reference: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
"""
from __future__ import annotations

import numpy as np
from scipy import stats

TRADING_DAYS = 252
EULER = 0.5772156649015329


def sharpe(returns: np.ndarray, annualise: bool = True) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2 or r.std(ddof=1) == 0:
        return 0.0
    s = r.mean() / r.std(ddof=1)
    return float(s * np.sqrt(TRADING_DAYS)) if annualise else float(s)


def max_drawdown(equity: np.ndarray) -> float:
    """Peak-to-trough, as a positive fraction."""
    e = np.asarray(equity, dtype=np.float64)
    if e.size == 0:
        return 0.0
    peak = np.maximum.accumulate(e)
    peak = np.where(peak > 0, peak, np.nan)
    dd = (peak - e) / peak
    return float(np.nanmax(dd)) if np.isfinite(dd).any() else 1.0


def annual_return(equity: np.ndarray, n_days: int) -> float:
    if n_days <= 0 or equity.size == 0 or equity[0] <= 0:
        return 0.0
    if equity[-1] <= 0:
        return -1.0                     # wiped out
    return float((equity[-1] / equity[0]) ** (TRADING_DAYS / n_days) - 1.0)


def annual_turnover(turnover_daily: np.ndarray) -> float:
    """Sum of |Δw| per day, annualised. 1.0 = the book turns over once a year."""
    t = np.asarray(turnover_daily, dtype=np.float64)
    t = t[np.isfinite(t)]
    if t.size == 0:
        return 0.0
    return float(t.mean() * TRADING_DAYS)


def hit_rate(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r) & (r != 0)]
    return float((r > 0).mean()) if r.size else 0.0


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """E[max Sharpe] under the null that no strategy has any edge."""
    n = max(int(n_trials), 1)
    if n == 1:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(np.sqrt(max(sr_variance, 0.0)) * ((1 - EULER) * z1 + EULER * z2))


def deflated_sharpe(returns: np.ndarray, n_trials: int = 1) -> float:
    """Probability the true Sharpe is positive, after correcting for selection.

    Returns a probability in [0, 1]. Above ~0.95 is a result worth believing.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = r.size
    if T < 30 or r.std(ddof=1) == 0:
        return 0.0

    sr = r.mean() / r.std(ddof=1)              # per-period, not annualised
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))

    # Variance of the Sharpe estimator under non-normal returns.
    sr_var = (1 - g3 * sr + (g4 - 1) / 4 * sr**2) / max(T - 1, 1)
    sr0 = expected_max_sharpe(n_trials, sr_var)

    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    z = (sr - sr0) * np.sqrt(max(T - 1, 1)) / denom
    return float(stats.norm.cdf(z))


def summarise(
    daily_returns: np.ndarray,
    equity: np.ndarray,
    turnover_daily: np.ndarray,
    n_trials: int = 1,
    gross_returns: np.ndarray | None = None,
) -> dict:
    n_days = int(np.isfinite(daily_returns).sum())
    gross = sharpe(gross_returns) if gross_returns is not None else float("nan")
    return {
        "net_sharpe": round(sharpe(daily_returns), 3),
        "gross_sharpe": round(gross, 3),
        "deflated_sharpe": round(deflated_sharpe(daily_returns, n_trials), 4),
        "ann_return": round(annual_return(equity, n_days), 4),
        "ann_vol": round(float(np.nanstd(daily_returns, ddof=1) * np.sqrt(TRADING_DAYS)), 4),
        "max_drawdown": round(max_drawdown(equity), 4),
        "ann_turnover": round(annual_turnover(turnover_daily), 2),
        "hit_rate": round(hit_rate(daily_returns), 4),
        "n_days": n_days,
    }
