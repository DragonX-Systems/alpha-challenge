"""Adversarial null datasets.

Each null destroys one thing a real edge depends on while leaving everything
else — calendar, volume, spreads, borrow, universe membership, price levels,
sector map — exactly as it was. Your strategy should earn nothing on the
gated ones.

If it doesn't, you are not trading a return predictor. You are trading a
calendar artifact, a cost-model quirk, or a bug in your own code, and you'd
rather find that out here than in the scorecard.

Two design notes, because they change how you should read the numbers:

1. A single null run carries real sampling noise — for a 10-year panel the
   standard error on an annualised Sharpe is around 0.3, which is the size of
   the gate itself. So we run every null over `N_SEEDS` draws and gate on the
   mean. Do the same when you test locally; one seed tells you almost nothing.

2. `cross_name` is a DIAGNOSTIC, not a gate. Permuting return columns cannot
   affect a strategy that only reads the return matrix — such a strategy is
   invariant to it by construction, and would "fail" a gate it has no way to
   pass. The number is only meaningful if your signal uses ticker-attached
   characteristics: sector, liquidity, borrow, fundamentals. If it does, and
   the edge survives this, your characteristics are not what's driving it.
"""
from __future__ import annotations

import numpy as np

from .bundle import Bundle

N_SEEDS = 5


def _rebuild_prices(b: Bundle, new_returns: np.ndarray) -> Bundle:
    """Rebuild every price field from a modified vwap return matrix.

    Preserves each name's starting price level and its intraday
    open/high/low/close relationships, so spreads and ADV stay coherent with
    the price series.
    """
    out = Bundle(
        dates=b.dates.copy(),
        tickers=list(b.tickers),
        prices={k: v.copy() for k, v in b.prices.items()},
        adv20=b.adv20.copy(),
        spread_bps=b.spread_bps.copy(),
        borrow_bps=b.borrow_bps.copy(),
        in_universe=b.in_universe.copy(),
        sector=b.sector.copy(),
        rf_daily=b.rf_daily.copy(),
        meta=dict(b.meta),
    )

    old_vwap = b.prices["vwap"]
    factor = np.cumprod(1.0 + np.nan_to_num(new_returns, nan=0.0), axis=0)
    factor = factor / factor[0]
    new_vwap = old_vwap[0] * factor

    ratio = np.where(np.isfinite(old_vwap) & (old_vwap > 0), new_vwap / old_vwap, 1.0)
    for f in ("open", "high", "low", "close", "vwap"):
        if f in out.prices:
            out.prices[f] = b.prices[f] * ratio
    return out


def time_bootstrap_null(b: Bundle, seed: int = 0) -> Bundle:
    """Resample each name's returns i.i.d. over time, with replacement.

    Kills every time-series relationship — momentum, reversal, volatility
    timing, seasonality — while preserving each name's return distribution.

    We bootstrap rather than permute deliberately: a permutation holds each
    name's total return fixed, which induces a small negative autocorrelation
    (a high past draw depletes the remaining pool) that a reversal strategy
    will happily monetise. That artifact is in the null, not in the strategy.
    """
    rng = np.random.default_rng(seed)
    r = np.nan_to_num(b.vwap_returns(), nan=0.0)
    idx = rng.integers(0, b.T, size=(b.T, b.N))
    out = _rebuild_prices(b, np.take_along_axis(r, idx, axis=0))
    out.meta["null"] = "time_bootstrap"
    return out


def daily_reshuffle_null(b: Bundle, seed: int = 0) -> Bundle:
    """Permute returns across names within each day, independently per day.

    The strongest null of the three, and the most realistic: the market's own
    daily move, its dispersion and its volatility clustering all survive
    untouched. Only the link between a given name's history and its own future
    is severed. Nothing that predicts a name's return can survive this.
    """
    rng = np.random.default_rng(seed)
    r = np.nan_to_num(b.vwap_returns(), nan=0.0)
    out_r = np.empty_like(r)
    for t in range(b.T):
        out_r[t] = r[t, rng.permutation(b.N)]
    out = _rebuild_prices(b, out_r)
    out.meta["null"] = "daily_reshuffle"
    return out


def cross_name_null(b: Bundle, seed: int = 0) -> Bundle:
    """Permute whole return series across names, leaving metadata in place.

    Sector, liquidity, spread and borrow stay attached to the original ticker;
    the returns no longer belong to it. DIAGNOSTIC ONLY — see the module
    docstring. A price-only strategy is invariant to this by construction.
    """
    rng = np.random.default_rng(seed)
    r = np.nan_to_num(b.vwap_returns(), nan=0.0)
    out = _rebuild_prices(b, r[:, rng.permutation(b.N)])
    out.meta["null"] = "cross_name"
    return out


#: Gated: your strategy must score ~0 on these.
GATED_NULLS = {
    "time_bootstrap": time_bootstrap_null,
    "daily_reshuffle": daily_reshuffle_null,
}

#: Reported but not gated. Read the docstring before interpreting it.
DIAGNOSTIC_NULLS = {
    "cross_name": cross_name_null,
}

ALL_NULLS = {**GATED_NULLS, **DIAGNOSTIC_NULLS}
