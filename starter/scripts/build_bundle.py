"""Build a data bundle.

Two modes:

    python scripts/build_bundle.py --synthetic --out data/demo
        Deterministic, offline, ~250 names x 10 years. Ships with a small
        planted cross-sectional effect so the harness has something to find.
        Use it to check your plumbing. DO NOT do research on it — anything you
        "discover" here you put there yourself.

    python scripts/build_bundle.py --yfinance --out data/local --years 12
        A real (survivorship-biased, spread-estimated) panel from public data,
        for exploratory work before the real bundle arrives. Needs network.

The graded bundle is the one we ship you: point-in-time, survivorship-free,
with real quoted spreads and borrow rates. Neither of these is a substitute.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphakit.bundle import Bundle  # noqa: E402

SECTORS = [
    "Communication", "Discretionary", "Staples", "Energy", "Financials",
    "Health Care", "Industrials", "Materials", "Real Estate", "Technology",
    "Utilities",
]


def build_synthetic(n_names: int = 250, n_years: int = 10, seed: int = 7) -> Bundle:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-02", periods=int(n_years * 252))
    T, N = len(dates), n_names

    tickers = [f"SYN{i:03d}" for i in range(N)]
    sector = np.array([SECTORS[i % len(SECTORS)] for i in range(N)], dtype=object)
    sec_ix = np.array([SECTORS.index(s) for s in sector])

    # factor structure: one market, eleven sectors, idiosyncratic noise
    beta = rng.normal(1.0, 0.25, N)
    idio_vol = rng.uniform(0.012, 0.035, N)
    mkt = rng.normal(0.0003, 0.010, T)
    sec_ret = rng.normal(0.0, 0.006, (T, len(SECTORS)))

    r = np.zeros((T, N))
    for t in range(T):
        idio = rng.normal(0.0, idio_vol)
        r[t] = beta * mkt[t] + sec_ret[t, sec_ix] + idio

    # Planted effect: mild 5-day cross-sectional reversal in the idio component,
    # decaying over the sample. Small enough that costs matter.
    phi = np.linspace(0.025, 0.010, T)
    for t in range(6, T):
        past = r[t - 5:t].sum(axis=0)
        r[t] -= phi[t] * (past - past.mean())

    vwap = 20.0 * np.exp(rng.normal(0, 0.5, N))[None, :] * np.cumprod(1 + r, axis=0)
    noise = lambda s: np.exp(rng.normal(0, s, (T, N)))  # noqa: E731
    close = vwap * noise(0.002)
    open_ = vwap * noise(0.003)
    high = np.maximum.reduce([open_, close, vwap]) * noise(0.001)
    low = np.minimum.reduce([open_, close, vwap]) / noise(0.001)

    cap_scale = np.exp(rng.normal(0, 1.1, N))
    shares = 5e7 * cap_scale
    volume = shares * rng.uniform(0.002, 0.02, (T, N))
    dollar_vol = volume * vwap
    adv20 = pd.DataFrame(dollar_vol).rolling(20, min_periods=5).mean().to_numpy()
    adv20 = np.nan_to_num(adv20, nan=0.0)

    spread_bps = np.clip(1.5 + 900.0 / np.sqrt(np.maximum(adv20, 1e5) / 1e3), 1.0, 120.0)

    borrow = np.full(N, 30.0)
    htb = rng.random(N) < 0.10
    borrow[htb] = rng.uniform(300, 2500, htb.sum())
    borrow_bps = np.tile(borrow, (T, 1))

    # a little churn, so the panel isn't survivorship-clean by construction
    in_universe = np.ones((T, N), dtype=bool)
    for j in rng.choice(N, size=N // 12, replace=False):
        cut = rng.integers(int(T * 0.3), T)
        in_universe[cut:, j] = False
        vwap[cut:, j] = np.nan
        close[cut:, j] = np.nan

    return Bundle(
        dates=dates.values.astype("datetime64[ns]"),
        tickers=tickers,
        prices={"open": open_, "high": high, "low": low, "close": close,
                "vwap": vwap, "volume": volume},
        adv20=adv20,
        spread_bps=spread_bps,
        borrow_bps=borrow_bps,
        in_universe=in_universe,
        sector=sector,
        rf_daily=np.full(T, 0.02 / 252),
        meta={"source": "synthetic", "seed": seed,
              "warning": "planted effect — smoke test only, not research data"},
    )


def build_yfinance(tickers: list[str], years: int = 12) -> Bundle:
    import yfinance as yf

    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years)
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=True, group_by="ticker", threads=True)

    frames = {}
    for tk in tickers:
        try:
            df = raw[tk].dropna(how="all")
        except KeyError:
            continue
        if len(df) > 500:
            frames[tk] = df
    if not frames:
        raise RuntimeError("no usable tickers downloaded")

    keep = sorted(frames)
    index = sorted(set().union(*[frames[t].index for t in keep]))
    index = pd.DatetimeIndex(index)

    def panel(col):
        return pd.DataFrame(
            {t: frames[t][col].reindex(index) for t in keep}, index=index
        ).to_numpy(dtype=np.float64)

    open_, high, low, close, volume = (panel(c) for c in
                                       ("Open", "High", "Low", "Close", "Volume"))
    vwap = (high + low + 2 * close) / 4.0  # standard proxy; the real bundle has true VWAP

    dollar_vol = volume * close
    adv20 = np.nan_to_num(
        pd.DataFrame(dollar_vol).rolling(20, min_periods=5).mean().to_numpy(), nan=0.0
    )
    # Corwin-Schultz-flavoured spread proxy from the high/low range
    rng_pct = np.where(low > 0, (high - low) / np.maximum(low, 1e-9), np.nan)
    spread_bps = np.clip(np.nan_to_num(rng_pct * 1e4 * 0.08, nan=8.0), 1.0, 150.0)

    return Bundle(
        dates=index.values.astype("datetime64[ns]"),
        tickers=keep,
        prices={"open": open_, "high": high, "low": low, "close": close,
                "vwap": vwap, "volume": volume},
        adv20=adv20,
        spread_bps=spread_bps,
        borrow_bps=np.full_like(close, 40.0),
        in_universe=np.isfinite(close) & (adv20 > 0),
        sector=np.array(["Unknown"] * len(keep), dtype=object),
        rf_daily=np.full(len(index), 0.02 / 252),
        meta={"source": "yfinance", "warning":
              "survivorship-biased, spreads and borrow are proxies"},
    )


def default_tickers() -> list[str]:
    for p in ("data/constituents.csv", "../data/constituents.csv",
              "../../data/constituents.csv"):
        f = Path(p)
        if f.exists():
            syms = pd.read_csv(f)["Symbol"].dropna().astype(str)
            return [s.strip().replace(".", "-") for s in syms]
    return ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "XOM",
            "JNJ", "PG", "V", "UNH", "HD", "MA", "KO", "PEP", "CVX", "MRK",
            "ABBV", "WMT", "CSCO", "CRM", "INTC", "T", "VZ", "PFE", "NKE"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--yfinance", action="store_true")
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--names", type=int, default=250)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if a.yfinance:
        b = build_yfinance(default_tickers(), years=a.years)
    else:
        b = build_synthetic(n_names=a.names, n_years=a.years, seed=a.seed)

    b.save(a.out)
    print(f"wrote {a.out}: {b.T} days x {b.N} names "
          f"({str(b.dates[0])[:10]} → {str(b.dates[-1])[:10]}), source={b.meta.get('source')}")


if __name__ == "__main__":
    main()
