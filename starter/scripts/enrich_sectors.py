"""Attach sectors to an already-built bundle.

    python scripts/enrich_sectors.py --bundle data/bundle-v1

Deliberately a separate step from the build. Sectors are metadata: a few
thousand one-per-symbol HTTP calls against a rate-limited API, which is
exactly the kind of thing that fails halfway through. It has no business
sitting between five hours of price downloading and the only write to disk —
which is precisely how one earlier build lost everything.

So: the builder writes the bundle with `Unknown` sectors, and this script
fills them in afterwards, resumably, from a cache. Run it as many times as it
takes. Interrupt it whenever. The bundle on disk is always valid.

Source is Finnhub (`FINNHUB_API_KEY`), which returns an industry label for
essentially every US listing including delisted ones, and allows 60 calls a
minute on the free tier. FMP is not used here: its free plan caps at a few
hundred calls a day, which does not reach four thousand names this decade.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphakit.bundle import Bundle  # noqa: E402

FINNHUB = "https://finnhub.io/api/v1/stock/profile2"

#: Finnhub allows 60/min on the free tier. Stay under it rather than eating
#: 429s and backing off, which is slower in the end.
CALLS_PER_MIN = 55


class Throttle:
    """Minimum interval between calls, shared across threads."""

    def __init__(self, per_minute: int):
        self.interval = 60.0 / max(per_minute, 1)
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            sleep_for = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        if sleep_for:
            time.sleep(sleep_for)


def load_env() -> str:
    for f in (".env", "../.env", "../../.env"):
        p = Path(f)
        if p.exists():
            for line in p.read_text().splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            break
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        raise SystemExit("FINNHUB_API_KEY not set")
    return key


def fetch_one(sym: str, key: str, throttle: Throttle) -> str:
    for attempt in range(4):
        throttle.wait()
        try:
            url = f"{FINNHUB}?symbol={sym}&token={key}"
            with urllib.request.urlopen(url, timeout=25) as r:
                d = json.loads(r.read())
            return (d.get("finnhubIndustry") or "").strip() or "Unknown"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            return "Unknown"           # 403/404: no profile for this ticker
        except Exception:
            time.sleep(3 * (attempt + 1))
    return "Unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/bundle-v1")
    ap.add_argument("--cache", default="data/.sectors.json")
    ap.add_argument("--min-days", type=int, default=60,
                    help="only resolve names in the universe at least this many days")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    key = load_env()
    b = Bundle.load(a.bundle)

    days_in = b.in_universe.sum(axis=0)
    targets = [tk for tk, d in zip(b.tickers, days_in) if d >= a.min_days]
    print(f"  {len(targets)} of {b.N} names are in the universe >= {a.min_days} days")

    cache_path = Path(a.cache)
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
            print(f"  {len(cache)} sectors already cached")
        except Exception:
            cache = {}

    todo = [s for s in targets if s not in cache]
    if todo:
        print(f"  fetching {len(todo)} · eta {len(todo)/CALLS_PER_MIN:.0f} min")
        throttle = Throttle(CALLS_PER_MIN)
        t0, done = time.time(), 0
        lock = threading.Lock()

        def work(sym: str) -> None:
            nonlocal done
            sec = fetch_one(sym, key, throttle)
            with lock:
                cache[sym] = sec
                done += 1
                if done % 50 == 0:
                    rate = done / max(time.time() - t0, 1e-9)
                    print(f"  {done}/{len(todo)} · eta "
                          f"{(len(todo)-done)/max(rate,1e-9)/60:.1f} min",
                          end="\r", flush=True)
                    cache_path.write_text(json.dumps(cache, indent=0))

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(work, todo))
        cache_path.write_text(json.dumps(cache, indent=0))
        print()

    b.sector = np.array([cache.get(t, "Unknown") for t in b.tickers], dtype=object)
    b.meta = dict(b.meta)
    b.meta["sector"] = "current industry from Finnhub, not point-in-time"
    b.save(a.bundle)

    known = sum(1 for t in targets if cache.get(t, "Unknown") != "Unknown")
    groups = {}
    for t in targets:
        groups[cache.get(t, "Unknown")] = groups.get(cache.get(t, "Unknown"), 0) + 1
    top = sorted(groups.items(), key=lambda kv: -kv[1])[:8]
    print(f"  resolved {known}/{len(targets)} · {len(groups)} distinct groups")
    print("  largest:", ", ".join(f"{k}={v}" for k, v in top))
    print(f"  re-saved {a.bundle}")


if __name__ == "__main__":
    main()
