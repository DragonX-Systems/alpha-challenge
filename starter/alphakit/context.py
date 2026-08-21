"""Context — the only window a strategy has onto the data.

Every accessor slices at `self.t`, the index of *today's close*. There is no
method on this object that returns a value stamped later than `ctx.now`, and
the underlying arrays are not reachable through the public API. Asking for
data past today raises LookaheadError rather than silently returning NaN,
because a silent NaN is how lookahead bugs survive to production.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bundle import Bundle


class LookaheadError(RuntimeError):
    """Raised when a strategy asks for data stamped after ctx.now."""


class Context:
    def __init__(self, bundle: Bundle, nav: float, warmup: int = 0):
        self._b = bundle
        self._t = -1
        self._nav = nav
        self._weights = np.zeros(bundle.N, dtype=np.float64)
        self.warmup = warmup
        self._vwap_ret = bundle.vwap_returns()

    # ---- clock ---------------------------------------------------------
    @property
    def t(self) -> int:
        """Integer index of today's close."""
        return self._t

    @property
    def now(self) -> pd.Timestamp:
        return pd.Timestamp(self._b.dates[self._t])

    @property
    def start_date(self) -> pd.Timestamp:
        """First date the strategy will be asked to trade."""
        return pd.Timestamp(self._b.dates[self.warmup])

    def _advance(self, t: int) -> None:
        self._t = t

    # ---- identity ------------------------------------------------------
    @property
    def tickers(self) -> list[str]:
        """All tickers in the panel, in column order. Stable for the whole run."""
        return list(self._b.tickers)

    @property
    def nav(self) -> float:
        return self._nav

    @property
    def positions(self) -> dict[str, float]:
        """Weights currently held, as {ticker: weight}."""
        return {
            tk: float(w)
            for tk, w in zip(self._b.tickers, self._weights)
            if abs(w) > 1e-12
        }

    def sector_of(self, ticker: str) -> str:
        return str(self._b.sector[self._b.tickers.index(ticker)])

    @property
    def sectors(self) -> pd.Series:
        return pd.Series(self._b.sector, index=self._b.tickers, name="sector")

    # ---- point-in-time accessors --------------------------------------
    def universe(self) -> list[str]:
        """Tickers that are index members today, liquid enough, and priced."""
        mask = self._b.in_universe[self._t].copy()
        mask &= np.isfinite(self._b.prices["close"][self._t])
        mask &= self._b.adv20[self._t] >= 0.0
        return [tk for tk, m in zip(self._b.tickers, mask) if m]

    def bars(self, field: str, lookback: int = 1) -> pd.DataFrame:
        """`lookback` rows of `field`, ending at and including today's close.

        Returns a DataFrame indexed by date, columns = ctx.tickers.
        """
        self._check_field(field)
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        lo = max(0, self._t - lookback + 1)
        hi = self._t + 1
        return pd.DataFrame(
            self._b.prices[field][lo:hi].copy(),
            index=pd.DatetimeIndex(self._b.dates[lo:hi]),
            columns=self._b.tickers,
        )

    def series(self, field: str, ticker: str, lookback: int = 1) -> pd.Series:
        return self.bars(field, lookback)[ticker]

    def returns(self, lookback: int = 1) -> pd.DataFrame:
        """vwap-to-vwap returns, ending at today. Same convention as the engine."""
        lo = max(1, self._t - lookback + 1)
        hi = self._t + 1
        return pd.DataFrame(
            self._vwap_ret[lo:hi].copy(),
            index=pd.DatetimeIndex(self._b.dates[lo:hi]),
            columns=self._b.tickers,
        )

    def adv(self) -> pd.Series:
        """Today's 20-day average dollar volume, per ticker."""
        return pd.Series(self._b.adv20[self._t].copy(), index=self._b.tickers)

    def spread_bps(self) -> pd.Series:
        return pd.Series(self._b.spread_bps[self._t].copy(), index=self._b.tickers)

    def borrow_bps(self) -> pd.Series:
        """Annualised borrow cost in bps. Shorting an expensive name is a real cost."""
        return pd.Series(self._b.borrow_bps[self._t].copy(), index=self._b.tickers)

    def history(self, field: str) -> pd.DataFrame:
        """All rows strictly BEFORE ctx.start_date. For use in setup() only."""
        if self._t >= 0:
            raise LookaheadError(
                "history() is only available in setup(); use bars() during on_day()"
            )
        self._check_field(field)
        hi = self.warmup
        return pd.DataFrame(
            self._b.prices[field][:hi].copy(),
            index=pd.DatetimeIndex(self._b.dates[:hi]),
            columns=self._b.tickers,
        )

    # ---- guards --------------------------------------------------------
    def _check_field(self, field: str) -> None:
        if field not in self._b.prices:
            raise KeyError(
                f"unknown field {field!r}; available: {sorted(self._b.prices)}"
            )

    def at(self, date) -> None:
        """Explicit lookahead tripwire. Nothing legitimate calls this."""
        if pd.Timestamp(date) > self.now:
            raise LookaheadError(
                f"requested {pd.Timestamp(date).date()} while ctx.now is {self.now.date()}"
            )
