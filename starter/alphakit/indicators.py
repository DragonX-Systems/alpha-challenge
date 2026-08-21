"""Panel indicators.

Ported from the internal `analysis/technical_analysis.py`, but vectorised
across tickers: every function takes a (dates x tickers) DataFrame and returns
the same shape. Provided so you don't spend day one re-deriving RSI.

Nothing here is alpha. It is table stakes. If your edge is "RSI < 30", the
null tests in §06 will find it before we do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    close: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> dict[str, pd.DataFrame]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return {"macd": line, "signal": sig, "histogram": line - sig}


def bollinger(
    close: pd.DataFrame, period: int = 20, std_dev: float = 2.0
) -> dict[str, pd.DataFrame]:
    mid = close.rolling(period).mean()
    sd = close.rolling(period).std()
    return {"upper": mid + std_dev * sd, "middle": mid, "lower": mid - std_dev * sd}


def realised_vol(returns: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    return returns.rolling(window).std() * np.sqrt(252)


def zscore(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Time-series z-score, per ticker."""
    mu = df.rolling(window).mean()
    sd = df.rolling(window).std()
    return (df - mu) / sd.replace(0, np.nan)


def cross_sectional_rank(row: pd.Series) -> pd.Series:
    """Rank a single day's signal into [-0.5, +0.5]. Robust to outliers."""
    valid = row.dropna()
    if valid.empty:
        return pd.Series(0.0, index=row.index)
    r = valid.rank(pct=True) - 0.5
    return r.reindex(row.index).fillna(0.0)


def demean_by_group(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Subtract the group mean — the cheapest form of sector neutralisation."""
    g = groups.reindex(values.index)
    return values - values.groupby(g).transform("mean")
