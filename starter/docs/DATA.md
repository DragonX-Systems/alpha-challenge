# The bundle: what is real, what is estimated, what is modelled

Read this before you build anything. The single fastest way to fail this
challenge is to find an edge that lives inside one of the estimated fields.

The bundle is built by [`scripts/build_real_bundle.py`](../scripts/build_real_bundle.py),
which is in the repo on purpose. Everything below is verifiable by reading it.

---

## Coverage

| | |
|---|---|
| Period | **2016-01-05 → build date** (~2,650 trading days) |
| Names | ~6,000 US equities in the pool, ~1,500 in the universe on any given day |
| Frequency | Daily |
| Survivorship | **Free of it.** Delisted tickers are included, with their real price history up to the delisting. |

**Why 2016 and not 1998.** The price feed (Alpaca's SIP data) begins
2016-01-05. That is a hard floor. We would rather give you ten years of
genuinely survivorship-free data with real VWAP than twenty-five years of a
panel that quietly dropped every company that died — the second one flatters
every long-biased strategy ever written, and you would have no way to know.

The cost of this is real and you should factor it into your work: **you have
one major stress episode (March 2020), one rate shock (2022), and no 2008.**
Do not claim your strategy survives crises. You cannot know that from this
sample, and saying so anyway is the exact calibration failure we are scoring.

---

## Field by field

### Observed — measured, not inferred

| Field | Source | Notes |
|---|---|---|
| `open` `high` `low` `close` | Alpaca SIP | Split and dividend adjusted |
| `vwap` | Alpaca SIP | **True session VWAP**, not a typical-price proxy. This is what the engine fills you at. |
| `volume` | Alpaca SIP | Shares |
| `trades` | Alpaca SIP | Trade count. Useful — trade count and volume diverge in interesting ways. |
| `rf_daily` | FRED `DGS3MO` | 3-month T-bill, daily decimal |

### Derived — computed from observed data, deterministic

| Field | How |
|---|---|
| `adv20` | 20-day mean of `volume × vwap` |
| `in_universe` | Point-in-time: top 1,500 by `adv20`, price ≥ $3, that day |

**On the universe definition.** We rank by trailing liquidity rather than using
an index membership file. It is reproducible, it is knowable on the day with no
restatement history buried in it, and a name leaves the universe when it stops
being liquid — including by being delisted, which is precisely the event a
survivorship-biased panel hides from you. It is not the S&P 500 and does not
pretend to be.

### Estimated — a proxy for something we cannot observe

**`spread_bps` — Corwin-Schultz (2012), from daily high/low.**

The estimator exploits the fact that a daily high-low range contains both
volatility and bid-ask bounce, and that the two scale differently with the
observation window; two consecutive one-day ranges and one two-day range
therefore identify the spread. Negative estimates are floored at zero and the
series is smoothed over 21 days, per the paper.

It is good at the cross-section — it will reliably tell you that a thin
small-cap costs more to trade than a mega-cap. It is much weaker on the time
series, particularly in stressed markets, where it conflates a volatility
spike with a liquidity event.

**`borrow_bps` — MODELLED. Not observed at all.**

We have no borrow feed. This field is a function of price, size and liquidity,
shaped to look like real borrow markets: general collateral for large liquid
names, escalating sharply for small, thin, low-priced ones.

It is in the bundle because leaving it out would be worse — a challenge with
free shorting rewards strategies that could never be financed. But **an edge
that lives in the short leg's financing is being scored against a model**, and
we will read your memo accordingly. If your strategy's P&L is sensitive to
this field, say so yourself. We will find it otherwise, and finding it
ourselves is worth fewer points to you than telling us.

### Metadata

| Field | Source | Caveat |
|---|---|---|
| `sector` | Finnhub industry | **Current** industry, not point-in-time. Reclassifications are not reflected, and names with no profile are `Unknown`. Minor for most work; it matters if your signal turns on sector changes. |

---

## Anonymisation

Tickers in your bundle are opaque ids (`SEC00031`), sectors are opaque labels
(`GRP04`), and each name's price level has been multiplied by a random factor.

Returns, dollar volume, ADV, spreads, borrow and every cross-sectional
relationship are **exactly preserved** — the build script verifies this and
refuses to write a bundle where they aren't. Nothing about the challenge needs
a name, and two things need it gone:

- **The holdout is public data.** It is US equities from 2024 onward. If you
  knew the tickers, you could download the period you are graded on and fit it
  directly, and no check in the harness would catch you. Anonymisation is what
  makes "you never see the data we score you on" true rather than aspirational.
- **Licensing.** The underlying feed is not ours to redistribute in raw form.

Two consequences for your research. You cannot join external data to this
panel — which the rules already forbid, and now the data enforces. And you
cannot lean on knowing that `SEC00031` is a mega-cap bank; you have to infer
what a name is from its own liquidity, volatility and co-movement, which is
the more honest exercise anyway.

Trying to de-anonymise the panel by correlating it against public data is an
explicit disqualifier. It is also a lot of work, and it leaves fingerprints in
the git history we ask you to submit.

---

## What is not in the bundle

We promised these in an earlier draft and could not source them honestly, so
they are gone rather than faked:

- **Analyst estimates and revisions.** No access on any plan we hold.
- **A full corporate-events table** — index adds/drops, M&A, 8-K item codes.
- **Real quoted spreads.** See above.
- **Real borrow rates and utilisation.** See above.
- **Anything before 2016.**

If your strategy idea needs one of these, it is not buildable here. Pick a
different idea rather than proxying your way to it — a proxy for the thing your
entire thesis rests on is how a memo ends up unfalsifiable.

---

## Building it yourself

```bash
python scripts/build_real_bundle.py --out data/bundle-v1
```

Needs `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` with SIP data access. The bar
download is the long pole — **1 to 5 hours** depending on how Alpaca is
feeling — and every batch is cached, so a rerun resumes rather than starting
over. It produces a few hundred MB.

Sectors are a separate step, on purpose:

```bash
python scripts/enrich_sectors.py --bundle data/bundle-v1     # needs FINNHUB_API_KEY
```

The builder writes the bundle with `Unknown` sectors and this fills them in
afterwards, resumably, from a cache. Metadata lookups against a rate-limited
API have no business sitting between hours of downloading and the only write
to disk.

Candidates do not need to run this — you get the built bundle. It is here so
you can check that what we told you about the data is true.
