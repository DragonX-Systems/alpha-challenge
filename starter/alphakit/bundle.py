"""Data bundle: the panel every strategy sees, and nothing else.

A Bundle is a set of aligned (T, N) float arrays over `dates` x `tickers`.
Everything is stored as plain numpy so the engine loop stays fast and, more
importantly, so slicing semantics are obvious: row `t` is the close of day `t`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_FIELDS = ("open", "high", "low", "close", "vwap", "volume", "trades")


@dataclass
class Bundle:
    dates: np.ndarray                 # (T,) datetime64[ns]
    tickers: list[str]                # (N,)
    prices: dict[str, np.ndarray]     # field -> (T, N) float64
    adv20: np.ndarray                 # (T, N) 20d dollar volume
    spread_bps: np.ndarray            # (T, N) quoted spread, bps
    borrow_bps: np.ndarray            # (T, N) annualised borrow, bps
    in_universe: np.ndarray           # (T, N) bool, point-in-time membership
    sector: np.ndarray                # (N,) str
    rf_daily: np.ndarray              # (T,) daily risk-free rate
    meta: dict = field(default_factory=dict)

    # ---- shape helpers -------------------------------------------------
    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.tickers)

    def index_of(self, date) -> int:
        """First row index at or after `date`."""
        return int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(date))))

    def vwap_returns(self) -> np.ndarray:
        """(T, N) vwap-to-vwap simple returns. Row t is vwap[t]/vwap[t-1] - 1.

        This is the only return series the engine ever pays or charges on:
        fills happen at vwap, so P&L must be measured vwap-to-vwap.
        """
        v = self.prices["vwap"]
        # A non-positive VWAP is a no-trade day, not a price. Feeds emit 0 for
        # these; dividing by one produces inf, which then poisons every
        # downstream sum. Treat them as missing.
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        out = np.full_like(v, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[1:] = v[1:] / v[:-1] - 1.0
        return np.where(np.isfinite(out), out, np.nan)

    def sector_matrix(self) -> tuple[list[str], np.ndarray]:
        """(sector names, (N, S) one-hot) for fast sector-exposure checks."""
        names = sorted(set(self.sector.tolist()))
        m = np.zeros((self.N, len(names)), dtype=np.float64)
        for j, s in enumerate(names):
            m[:, j] = (self.sector == s).astype(np.float64)
        return names, m

    # ---- slicing -------------------------------------------------------
    def slice_dates(self, start=None, end=None) -> "Bundle":
        lo = 0 if start is None else self.index_of(start)
        hi = self.T if end is None else self.index_of(end)
        sl = slice(lo, hi)
        return Bundle(
            dates=self.dates[sl],
            tickers=list(self.tickers),
            prices={k: v[sl].copy() for k, v in self.prices.items()},
            adv20=self.adv20[sl].copy(),
            spread_bps=self.spread_bps[sl].copy(),
            borrow_bps=self.borrow_bps[sl].copy(),
            in_universe=self.in_universe[sl].copy(),
            sector=self.sector.copy(),
            rf_daily=self.rf_daily[sl].copy(),
            meta=dict(self.meta),
        )

    # ---- io ------------------------------------------------------------
    #: Panels are stored float32 and loaded back as float64. Daily prices carry
    #: nothing like 7 significant digits of real information, so this halves the
    #: file with no loss that matters — and the engine still computes in float64,
    #: so runs stay bit-for-bit reproducible.
    STORE_DTYPE = np.float32

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        f32 = lambda a: np.asarray(a, dtype=self.STORE_DTYPE)  # noqa: E731
        np.savez_compressed(
            path / "panel.npz",
            dates=self.dates.astype("datetime64[ns]").astype(np.int64),
            adv20=f32(self.adv20),
            spread_bps=f32(self.spread_bps),
            borrow_bps=f32(self.borrow_bps),
            in_universe=self.in_universe,
            rf_daily=np.asarray(self.rf_daily, dtype=np.float64),
            **{f"px_{k}": f32(v) for k, v in self.prices.items()},
        )
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "tickers": self.tickers,
                    "sector": self.sector.tolist(),
                    "meta": self.meta,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "Bundle":
        path = Path(path)
        z = np.load(path / "panel.npz", allow_pickle=False)
        m = json.loads((path / "meta.json").read_text())
        f64 = lambda k: np.asarray(z[k], dtype=np.float64)  # noqa: E731
        return cls(
            dates=z["dates"].astype("datetime64[ns]"),
            tickers=list(m["tickers"]),
            prices={k: f64(f"px_{k}") for k in PRICE_FIELDS if f"px_{k}" in z},
            adv20=f64("adv20"),
            spread_bps=f64("spread_bps"),
            borrow_bps=f64("borrow_bps"),
            in_universe=z["in_universe"].astype(bool),
            sector=np.array(m["sector"], dtype=object),
            rf_daily=z["rf_daily"],
            meta=m.get("meta", {}),
        )
