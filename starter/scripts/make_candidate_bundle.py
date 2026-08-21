"""Cut the candidate-facing copy of the bundle.

    python scripts/make_candidate_bundle.py --full data/bundle-v1 \
        --out data/bundle-v1-candidate --keymap private/keymap.json

Three things happen here, and each one closes a hole:

1. TRUNCATION. The copy stops at the end of the validation window. Ship the
   full directory once and the challenge is over: every candidate can fit the
   period they are graded on, and you will not be able to tell which
   submissions were affected.

2. ANONYMISATION. Tickers become opaque ids and sector names become opaque
   labels. Without this, the holdout is 2024-onward US equity data — which is
   public. A candidate who knows the tickers can download the holdout from any
   free source and fit it directly, and nothing in the harness would catch it.
   Anonymising the panel is what makes "you never see the data we score you
   on" true rather than aspirational.

3. LEVEL SCRAMBLING. Each name's price level is multiplied by a random
   factor, with volume divided by the same factor so dollar volume, ADV and
   every return are exactly preserved. Absolute price and share count carry
   identifying information; nothing in this challenge needs them.

The same keymap is applied to the scoring bundle, so a submission written
against the candidate ids runs unmodified against the holdout.

A determined candidate could still try to de-anonymise by correlating return
series against public data. That is a lot of work for a hiring exercise, it
leaves fingerprints in the git history we ask for, and it is an explicit
disqualifier. This raises the cost of cheating well above the cost of doing
the work honestly, which is all any take-home can do.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphakit.bundle import Bundle  # noqa: E402

#: Last date a candidate may see. Everything after this is holdout.
VALIDATION_END = "2023-12-31"


def build_keymap(tickers: list[str], sectors: np.ndarray, seed: int) -> dict:
    """Stable ticker -> opaque id and sector -> opaque label mapping."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tickers))
    ticker_map = {tickers[j]: f"SEC{i:05d}" for i, j in enumerate(order)}

    real_sectors = sorted(set(sectors.tolist()))
    sec_order = rng.permutation(len(real_sectors))
    sector_map = {real_sectors[j]: f"GRP{i:02d}" for i, j in enumerate(sec_order)}

    scale = {tickers[j]: float(np.exp(rng.normal(0, 1.2))) for j in range(len(tickers))}
    return {"tickers": ticker_map, "sectors": sector_map, "price_scale": scale,
            "seed": seed}


def apply_keymap(b: Bundle, keymap: dict) -> Bundle:
    """Rename, relabel and rescale. Returns and dollar volume are untouched."""
    tmap, smap, scale = keymap["tickers"], keymap["sectors"], keymap["price_scale"]
    missing = [t for t in b.tickers if t not in tmap]
    if missing:
        raise SystemExit(f"keymap is missing {len(missing)} tickers, e.g. {missing[:5]}")

    k = np.array([scale[t] for t in b.tickers], dtype=np.float64)[None, :]
    prices = {}
    for field, arr in b.prices.items():
        if field in ("open", "high", "low", "close", "vwap"):
            prices[field] = arr * k              # levels move
        elif field == "volume":
            prices[field] = arr / k              # dollar volume is preserved
        else:
            prices[field] = arr.copy()

    return Bundle(
        dates=b.dates.copy(),
        tickers=[tmap[t] for t in b.tickers],
        prices=prices,
        adv20=b.adv20.copy(),
        spread_bps=b.spread_bps.copy(),
        borrow_bps=b.borrow_bps.copy(),
        in_universe=b.in_universe.copy(),
        sector=np.array([smap[s] for s in b.sector], dtype=object),
        rf_daily=b.rf_daily.copy(),
        meta=dict(b.meta),
    )


def digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _check(b: Bundle, orig: Bundle, label: str) -> None:
    """Returns and ADV must survive the transform exactly."""
    r0 = np.nan_to_num(orig.vwap_returns(), nan=0.0)
    r1 = np.nan_to_num(b.vwap_returns(), nan=0.0)
    if not np.allclose(r0, r1, atol=1e-10, equal_nan=True):
        raise SystemExit(f"{label}: returns changed under the keymap")
    dv0 = orig.prices["volume"] * orig.prices["vwap"]
    dv1 = b.prices["volume"] * b.prices["vwap"]
    if not np.allclose(np.nan_to_num(dv0), np.nan_to_num(dv1), rtol=1e-9):
        raise SystemExit(f"{label}: dollar volume changed under the keymap")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="data/bundle-v1")
    ap.add_argument("--out", default="data/bundle-v1-candidate")
    ap.add_argument("--scoring-out", default="data/bundle-v1-scoring",
                    help="the full period, same ids — this is what you grade on")
    ap.add_argument("--keymap", default="private/keymap.json")
    ap.add_argument("--cutoff", default=VALIDATION_END)
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--no-anonymise", action="store_true",
                    help="skip anonymisation — for internal inspection only")
    a = ap.parse_args()

    full = Bundle.load(a.full)
    cutoff = pd.Timestamp(a.cutoff)

    if a.no_anonymise:
        scoring = full
        print("  ! NOT anonymised — do not ship this")
    else:
        kp = Path(a.keymap)
        if kp.exists():
            keymap = json.loads(kp.read_text())
            print(f"  reusing keymap {kp} (seed {keymap.get('seed')})")
        else:
            keymap = build_keymap(full.tickers, full.sector, a.seed)
            kp.parent.mkdir(parents=True, exist_ok=True)
            kp.write_text(json.dumps(keymap, indent=2))
            print(f"  wrote keymap {kp} — KEEP THIS PRIVATE")
        scoring = apply_keymap(full, keymap)
        _check(scoring, full, "scoring")

    candidate = scoring.slice_dates(None, cutoff + pd.Timedelta(days=1))
    last = pd.Timestamp(candidate.dates[-1])
    if last > cutoff:
        raise SystemExit(f"REFUSING TO WRITE: last date {last.date()} is past the cutoff")

    candidate.meta = dict(scoring.meta)
    candidate.meta.update({
        "variant": "candidate",
        "cutoff": str(cutoff.date()),
        "anonymised": not a.no_anonymise,
        "note": "research + validation only; the holdout is not in this file",
    })
    scoring.meta = dict(scoring.meta)
    scoring.meta.update({"variant": "scoring", "anonymised": not a.no_anonymise})

    candidate.save(a.out)
    scoring.save(a.scoring_out)

    out = Path(a.out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"\n  full       {full.T:>6} days  → {str(full.dates[-1])[:10]}")
    print(f"  candidate  {candidate.T:>6} days  → {last.date()}   {a.out}")
    print(f"  scoring    {scoring.T:>6} days  → {str(scoring.dates[-1])[:10]}   {a.scoring_out}")
    print(f"  withheld   {scoring.T - candidate.T:>6} days of holdout")
    print(f"  anonymised {'yes' if not a.no_anonymise else 'NO'}"
          f"   e.g. {full.tickers[0]} → {candidate.tickers[0] if not a.no_anonymise else '-'}")
    print(f"  size       {size:.0f} MB")
    print(f"  sha256     {digest(out)}")
    print("\n  Ship the candidate directory. Never the full one, never the keymap.")


if __name__ == "__main__":
    main()
