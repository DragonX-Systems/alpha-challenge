"""Build the graded bundle from live data sources.

    python scripts/build_real_bundle.py --out data/bundle-v1

This is the script that produces the bundle candidates are scored on. It is in
the repo, not hidden, because a candidate who reads it understands exactly what
their data is and — more importantly — what it is not.

Sources, and what each one is actually good for:

  Alpaca (SIP feed)   Daily OHLCV + true VWAP + trade count, split/dividend
                      adjusted. Critically, it serves bars for DELISTED
                      tickers, and the asset endpoint enumerates ~19k inactive
                      US equities. That is what makes this panel
                      survivorship-free, and it is the reason we use Alpaca
                      rather than any free price feed.
                      Coverage begins 2016-01-05. That is a hard floor, not a
                      choice.

  FMP                 GICS-style sector per ticker, and quarterly financials
                      carrying `filingDate` / `acceptedDate` — a genuine
                      point-in-time stamp, which is what makes the
                      fundamentals usable without lookahead.

  FRED                3-month T-bill (DGS3MO) as the risk-free rate. No key.

Two fields are ESTIMATED rather than observed, and are labelled as such in the
bundle metadata. Read `docs/DATA.md` before you build anything that leans on
them:

  spread_bps          Corwin-Schultz (2012) estimator from daily high/low.
                      A good proxy for the cross-section of liquidity; not a
                      substitute for real quoted spreads.
  borrow_bps          MODELLED from price, size and liquidity. We have no
                      borrow feed. A strategy whose edge lives in the short
                      leg's financing is being scored against a model, and we
                      will treat it accordingly.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphakit.bundle import Bundle  # noqa: E402

ALPACA_DATA = "https://data.alpaca.markets/v2/stocks/bars"
ALPACA_ASSETS_HOSTS = ("https://paper-api.alpaca.markets", "https://api.alpaca.markets")
FMP = "https://financialmodelingprep.com/stable"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"

DATA_START = "2016-01-05"          # Alpaca SIP floor

#: Alpaca refuses recent SIP data on most plans ("subscription does not permit
#: querying recent SIP data"), so the panel always ends a day short of today.
END_LAG_DAYS = 1
EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"}
PAGE_LIMIT = 10000


# ----------------------------------------------------------------- http

_WARNED: set[str] = set()


def _get(url: str, headers: dict | None = None, retries: int = 6):
    """GET with retries. Quiet on per-symbol 402/404; loud on anything else.

    An earlier version swallowed every 4xx and returned None, which turned a
    plan-permission error into an empty panel with no explanation. Failures
    that mean "your credentials cannot do this" must be visible.
    """
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:                      # rate limited
                time.sleep(2 ** attempt)
                continue
            if e.code in (402, 404):               # not on this plan / no data
                return None
            if e.code == 403:                      # permission — say so, once
                msg = e.read()[:160].decode("utf8", "ignore")
                if msg not in _WARNED:
                    _WARNED.add(msg)
                    print(f"\n  ! 403 from {url.split('?')[0]}: {msg}", file=sys.stderr)
                return None
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            # DNS/connection blips: back off hard rather than dying. A five
            # hour download must not be lost to thirty seconds of bad network.
            if attempt == retries - 1:
                print(f"\n  ! network error, giving up on this call: {e}",
                      file=sys.stderr)
                return None
            time.sleep(min(60, 5 * 2 ** attempt))
    return None


def _creds() -> tuple[dict, str]:
    for env_file in (".env", "../.env", "../../.env"):
        p = Path(env_file)
        if p.exists():
            for line in p.read_text().splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            break
    key, sec = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    if not key or not sec:
        raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY not set")
    return ({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec},
            os.environ.get("FMP_API_KEY", ""))


# ------------------------------------------------------------- universe

def fetch_symbols(hdr: dict) -> pd.DataFrame:
    """Active AND inactive US equities. The inactive ones are the whole point."""
    rows = []
    for status in ("active", "inactive"):
        assets = None
        for host in ALPACA_ASSETS_HOSTS:      # paper and live keys differ
            assets = _get(f"{host}/v2/assets?status={status}&asset_class=us_equity", hdr)
            if assets:
                break
        for a in assets or []:
            if a.get("exchange") in EXCHANGES and a.get("symbol", "").isalpha():
                rows.append({
                    "symbol": a["symbol"],
                    "exchange": a["exchange"],
                    "status": status,
                    "delisted": status == "inactive",
                })
    df = pd.DataFrame(rows).drop_duplicates("symbol").reset_index(drop=True)
    print(f"  universe pool: {len(df)} symbols "
          f"({int(df.delisted.sum())} delisted, {int((~df.delisted).sum())} live)")
    return df


# ----------------------------------------------------------------- bars

def fetch_bars(symbols: list[str], hdr: dict, start: str, end: str,
               batch: int = 100, cache_dir: str = "data/.bars-cache") -> dict[str, pd.DataFrame]:
    """Daily bars for a list of symbols, following pagination.

    Each batch is cached to disk as it lands. This download is the expensive
    part of the build — several hours — and losing all of it to one transient
    failure at the end is not acceptable, so a rerun resumes where it stopped.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, list] = {}
    n_batches = (len(symbols) + batch - 1) // batch
    t0 = time.time()
    resumed = 0

    for b in range(n_batches):
        chunk = symbols[b * batch:(b + 1) * batch]
        cache_file = cache / f"batch_{b:04d}.json"
        if cache_file.exists():
            try:
                for sym, bars in json.loads(cache_file.read_text()).items():
                    out.setdefault(sym, []).extend(bars)
                resumed += 1
                continue
            except Exception:
                cache_file.unlink(missing_ok=True)

        got: dict[str, list] = {}
        token = None
        while True:
            url = (f"{ALPACA_DATA}?symbols={','.join(chunk)}&timeframe=1Day"
                   f"&start={start}&end={end}&feed=sip&adjustment=all"
                   f"&limit={PAGE_LIMIT}")
            if token:
                url += f"&page_token={token}"
            d = _get(url, hdr)
            if not d:
                break
            for sym, bars in (d.get("bars") or {}).items():
                got.setdefault(sym, []).extend(bars)
            token = d.get("next_page_token")
            if not token:
                break

        cache_file.write_text(json.dumps(got))
        for sym, bars in got.items():
            out.setdefault(sym, []).extend(bars)

        done = b + 1
        rate = done / max(time.time() - t0, 1e-9)
        eta = (n_batches - done) / max(rate, 1e-9)
        print(f"  bars {done}/{n_batches} batches · {len(out)} symbols · "
              f"eta {eta/60:.1f} min", end="\r", flush=True)

    print(f"\n  {resumed}/{n_batches} batches came from cache")
    frames = {}
    for sym, bars in out.items():
        if len(bars) < 250:               # need a year to be useful
            continue
        df = pd.DataFrame(bars)
        df["date"] = pd.to_datetime(df["t"]).dt.tz_localize(None).dt.normalize()
        frames[sym] = (df.drop_duplicates("date").set_index("date")
                         .sort_index()[["o", "h", "l", "c", "vw", "v", "n"]])
    print(f"  usable symbols (>=250 bars): {len(frames)}")
    return frames


# ------------------------------------------------------- derived fields

def corwin_schultz(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Corwin & Schultz (2012) high-low spread estimator, in bps.

    Uses the fact that the daily high-low range reflects both volatility and
    the bid-ask bounce, but the two scale differently with the observation
    window — so two consecutive one-day ranges and one two-day range identify
    the spread. Negative estimates (which the estimator produces in quiet
    markets) are floored at zero and smoothed monthly, per the paper.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(high / low) ** 2
        beta = hl[:-1] + hl[1:]                       # two consecutive days
        h2 = np.maximum(high[:-1], high[1:])
        l2 = np.minimum(low[:-1], low[1:])
        gamma = np.log(h2 / l2) ** 2                  # the two-day range

        k = 3 - 2 * np.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        alpha = np.maximum(alpha, 0.0)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

    out = np.full_like(high, np.nan)
    out[1:] = s * 1e4
    smoothed = (pd.DataFrame(out).rolling(21, min_periods=5).mean().to_numpy())
    return np.clip(np.nan_to_num(smoothed, nan=15.0), 1.0, 300.0)


def model_borrow(price: np.ndarray, adv: np.ndarray) -> np.ndarray:
    """MODELLED borrow cost in annualised bps. Not observed. See docs/DATA.md.

    Shape is taken from what borrow markets actually look like: general
    collateral for large liquid names, escalating sharply for small, thin,
    low-priced ones, which is where hard-to-borrow inventory really sits.
    """
    thin = np.clip(np.log10(np.maximum(adv, 1e5)) , 5.0, 9.5)
    cheap = np.clip(np.log10(np.maximum(price, 0.5)), -0.3, 2.5)
    score = (9.5 - thin) / 4.5 * 0.7 + (2.5 - cheap) / 2.8 * 0.3
    return np.clip(25.0 + 3000.0 * score ** 3, 25.0, 3000.0)


def pit_universe(adv20: np.ndarray, close: np.ndarray, top_n: int,
                 min_price: float = 3.0) -> np.ndarray:
    """Point-in-time membership: the top `top_n` names by trailing ADV.

    We define the universe from the data rather than from an index membership
    file, deliberately. It is reproducible, it is knowable on the day, and it
    has no vendor's restatement history buried in it. A name enters when its
    liquidity earns it a place and leaves when it doesn't — including by being
    delisted, which is exactly the event a survivorship-biased panel hides.
    """
    T, N = adv20.shape
    mask = np.zeros((T, N), dtype=bool)
    priced = np.isfinite(close) & (close >= min_price)
    for t in range(T):
        row = np.where(priced[t], adv20[t], -1.0)
        live = int((row > 0).sum())
        if live == 0:
            continue
        k = min(top_n, live)
        idx = np.argpartition(-row, k - 1)[:k]
        mask[t, idx[row[idx] > 0]] = True
    return mask


# ------------------------------------------------------------- metadata

def fetch_sectors(symbols: list[str], fmp_key: str,
                  cache_file: str = "data/.sectors.json",
                  workers: int = 6) -> dict[str, str]:
    """Sector per ticker, cached and parallel.

    Never fatal: a name we cannot resolve becomes "Unknown" and the build goes
    on. Sectors are metadata — losing a five hour download because a metadata
    lookup hit a DNS error is exactly the failure this guards against.
    """
    if not fmp_key:
        return {}

    cache = Path(cache_file)
    out: dict[str, str] = {}
    if cache.exists():
        try:
            out = json.loads(cache.read_text())
            print(f"  {len(out)} sectors from cache")
        except Exception:
            out = {}

    todo = [s for s in symbols if s not in out]
    if not todo:
        return out

    t0 = time.time()
    done = 0

    def one(sym: str) -> tuple[str, str]:
        try:
            d = _get(f"{FMP}/profile?symbol={sym}&apikey={fmp_key}")
            if d and isinstance(d, list) and d:
                return sym, (d[0].get("sector") or "Unknown")
        except Exception:
            pass
        return sym, "Unknown"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sym, sec in pool.map(one, todo):
            out[sym] = sec
            done += 1
            if done % 100 == 0:
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  sectors {done}/{len(todo)} · eta "
                      f"{(len(todo)-done)/max(rate,1e-9)/60:.1f} min",
                      end="\r", flush=True)
                cache.write_text(json.dumps(out))

    cache.write_text(json.dumps(out))
    known = sum(1 for v in out.values() if v != "Unknown")
    print(f"  sectors resolved: {known}/{len(symbols)} known          ")
    return out


def fetch_riskfree(index: pd.DatetimeIndex) -> np.ndarray:
    """3-month T-bill from FRED, forward-filled to a daily decimal rate."""
    try:
        url = (f"{FRED}?id=DGS3MO&cosd={index[0].date()}&coed={index[-1].date()}")
        with urllib.request.urlopen(url, timeout=60) as r:
            df = pd.read_csv(io.BytesIO(r.read()))
        df.columns = ["date", "rate"]
        df["date"] = pd.to_datetime(df["date"])
        s = (pd.to_numeric(df["rate"], errors="coerce")
             .set_axis(df["date"]).reindex(index).ffill().bfill() / 100.0 / 252.0)
        return s.to_numpy()
    except Exception as e:
        print(f"  FRED unavailable ({e}); falling back to a flat 2%")
        return np.full(len(index), 0.02 / 252)


# ----------------------------------------------------------------- main

def build(out_dir: str, end: str, top_n: int, limit_symbols: int | None,
          skip_sectors: bool) -> Bundle:
    hdr, fmp_key = _creds()

    print("[1/6] enumerating the survivorship-free symbol pool")
    pool = fetch_symbols(hdr)
    symbols = sorted(pool.symbol.tolist())
    if limit_symbols:
        symbols = symbols[:limit_symbols]
        print(f"  limited to {len(symbols)} symbols (smoke test)")

    print("[2/6] downloading daily bars")
    frames = fetch_bars(symbols, hdr, DATA_START, end)
    if not frames:
        raise SystemExit("no bars returned — check the Alpaca plan covers SIP")

    print("[3/6] aligning the panel")
    keep = sorted(frames)
    index = pd.DatetimeIndex(sorted(set().union(*[frames[s].index for s in keep])))

    def panel(col: str) -> np.ndarray:
        return pd.DataFrame({s: frames[s][col].reindex(index) for s in keep},
                            index=index).to_numpy(dtype=np.float64)

    open_, high, low, close, vwap, volume, trades = (
        panel(c) for c in ("o", "h", "l", "c", "vw", "v", "n"))
    print(f"  panel: {len(index)} days x {len(keep)} names "
          f"({index[0].date()} → {index[-1].date()})")

    print("[4/6] deriving liquidity, spreads, borrow, universe")
    dollar_vol = volume * vwap
    adv20 = np.nan_to_num(
        pd.DataFrame(dollar_vol).rolling(20, min_periods=5).mean().to_numpy(), nan=0.0)
    spread_bps = corwin_schultz(high, low)
    borrow_bps = model_borrow(close, adv20)
    in_universe = pit_universe(adv20, close, top_n)
    print(f"  universe: {in_universe.sum(axis=1).mean():.0f} names/day on average")

    print("[5/6] risk-free curve, provisional save")
    rf_daily = fetch_riskfree(index)

    def assemble(sector_map: dict[str, str]) -> Bundle:
        return Bundle(
            dates=index.values.astype("datetime64[ns]"),
            tickers=keep,
            prices={"open": open_, "high": high, "low": low, "close": close,
                    "vwap": vwap, "volume": volume, "trades": trades},
            adv20=adv20,
            spread_bps=spread_bps,
            borrow_bps=borrow_bps,
            in_universe=in_universe,
            sector=np.array([sector_map.get(s, "Unknown") for s in keep], dtype=object),
            rf_daily=rf_daily,
            meta={
                "source": "alpaca-sip + fmp + fred",
                "built": pd.Timestamp.utcnow().isoformat(),
                "coverage": f"{index[0].date()} → {index[-1].date()}",
                "survivorship_free": True,
                "delisted_names_included": int(pool.delisted.sum()),
                "prices": "observed (split/dividend adjusted, true VWAP)",
                "spread_bps": "ESTIMATED — Corwin-Schultz from daily high/low",
                "borrow_bps": "MODELLED — no borrow feed; see docs/DATA.md",
                "sector": "current sector, not point-in-time",
                "universe": f"point-in-time top {top_n} by 20d ADV, price >= $3",
            },
        )

    # Write once with no sectors, so hours of downloading survive whatever
    # happens next. The enriched version overwrites this a few minutes later.
    assemble({}).save(out_dir)
    print(f"  provisional bundle written to {out_dir}")

    print("[6/6] sectors")
    # Only names that reach the universe at some point need a sector — that is
    # a few thousand lookups instead of tens of thousands, and the ones we skip
    # are never tradeable anyway.
    ever = [tk for tk, seen in zip(keep, in_universe.any(axis=0)) if seen]
    print(f"  {len(ever)} of {len(keep)} names enter the universe at some point")
    sectors = {} if skip_sectors else fetch_sectors(ever, fmp_key)

    print("      writing final bundle")
    b = assemble(sectors)
    b.save(out_dir)
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bundle-v1")
    ap.add_argument(
        "--end",
        default=(pd.Timestamp.today() - pd.Timedelta(days=END_LAG_DAYS)).strftime("%Y-%m-%d"),
        help="last date in the panel; defaults to yesterday (see END_LAG_DAYS)")
    ap.add_argument("--top-n", type=int, default=1500,
                    help="names in the point-in-time universe each day")
    ap.add_argument("--limit-symbols", type=int, default=None,
                    help="cap the symbol pool — for smoke tests only")
    ap.add_argument("--skip-sectors", action="store_true",
                    help="skip the per-symbol FMP sector lookup (slow)")
    a = ap.parse_args()

    t0 = time.time()
    b = build(a.out, a.end, a.top_n, a.limit_symbols, a.skip_sectors)
    print(f"\nwrote {a.out}: {b.T} days x {b.N} names in {(time.time()-t0)/60:.1f} min")
    for k, v in b.meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
