# Alpha Challenge — starter kit

The harness your submission runs inside. It is the same code we score you
with, so anything that passes here passes there.

Read [the assignment](../README.md) first — it has the task, the gates, and the scoring
weights. This file is just how to run things.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/build_bundle.py --synthetic --out data/demo
python -m pytest -q                       # 23 tests, all should pass
python -m alphakit.cli run --bundle data/demo
```

That last command backtests the shipped baseline and prints a scorecard. If it
runs, your environment is correct.

---

## Commands

| Command | What it does |
|---|---|
| `python -m alphakit.cli run` | Backtest + scorecard |
| `python -m alphakit.cli nulls` | The three adversarial null datasets |
| `python -m alphakit.cli capacity` | Re-run at $10M / $100M / $500M |
| `python -m alphakit.cli selfcheck` | **Everything we run on our side.** Takes a few minutes. |

All of them take `--bundle`, `--submission`, `--nav`, `--start`, `--end`.
`selfcheck` exits non-zero if anything fails, so it drops straight into CI.

Run `selfcheck` before you submit. A failure there is a conversation; the same
failure on our side is a disqualifier.

---

## What you edit

Only `submission/`:

```
submission/
  strategy.py        implement Submission(Strategy) — this is the graded artifact
  artifacts/         fitted models/params, loaded in setup(), <= 200 MB
  forecast.yaml      your predeclared out-of-sample results (20% of your score)
  MEMO.md            why the edge exists (25% of your score)
  RESEARCH_LOG.md    what you tried and what killed it (10%)
  research/          your notebooks and scripts, however messy
```

You may read `alphakit/` freely — please do, the timing conventions matter.
You may not change it. If you believe something in it is wrong, say so in your
memo with the evidence; a candidate who finds a genuine bug in our harness has
our attention.

---

## The interface

```python
from alphakit import Context, Strategy

class Submission(Strategy):
    name = "my_strategy"
    warmup = 260                      # rows of history before the first trade

    def setup(self, ctx: Context) -> None:
        """Once, before trading. ctx.history(...) is available here and
        covers only rows strictly before ctx.start_date."""

    def on_day(self, ctx: Context) -> dict[str, float]:
        """Once per day, after the close. Return {ticker: target_weight}."""
```

`Context` — every accessor is sliced at today's close, and there is no method
that returns anything stamped later:

| | |
|---|---|
| `ctx.now`, `ctx.t` | today's date, today's row index |
| `ctx.universe()` | tickers that are index members, priced, and liquid today |
| `ctx.bars(field, lookback)` | `open/high/low/close/vwap/volume`, DataFrame ending today |
| `ctx.returns(lookback)` | vwap-to-vwap returns — the same series the engine pays you on |
| `ctx.adv()`, `ctx.spread_bps()`, `ctx.borrow_bps()` | today's liquidity and financing |
| `ctx.sectors`, `ctx.sector_of(tk)` | GICS sector map |
| `ctx.positions`, `ctx.nav` | what you currently hold |
| `ctx.history(field)` | setup() only; strictly pre-start rows |

`alphakit.indicators` has RSI, MACD, Bollinger, realised vol, z-score,
cross-sectional rank, and group demeaning, all vectorised across the panel.
None of it is alpha — it is there so you don't spend day one on plumbing.

---

## Timing — the part people get wrong

```
day t      you see the close, and return target weights
day t+1    the engine trades to them at that day's VWAP, and pays
           commission + half-spread + sqrt-impact
day t+2    P&L accrues on VWAP(t+1) → VWAP(t+2), less one day of borrow
```

You never earn the move you predicted from. Returns are reported **excess of
the risk-free rate**, so an empty book earns exactly zero — sitting in cash
manufactures no Sharpe.

Constraints are enforced by the engine, not by you: gross ≤ 2.0, |net| ≤ 0.10,
|wᵢ| ≤ 3%, |sector net| ≤ 10%, and names under $5M ADV are dropped. Your
`on_day` may return anything; the engine projects it onto the feasible set and
records how far it had to move you. A large projection distance means you are
being scored on a portfolio you did not design.

---

## The null tests

Your identical code is re-run on datasets built to have no edge in them:

- **`time_bootstrap`** — each name's returns resampled i.i.d. over time. Kills
  momentum, reversal, vol timing, seasonality. *Gated.*
- **`daily_reshuffle`** — returns permuted across names within each day. The
  market's own daily move, dispersion and vol clustering all survive; only the
  link between a name's history and its own future is cut. *Gated.*
- **`cross_name`** — whole return series permuted against ticker metadata.
  **Diagnostic, not gated**: a price-only strategy is invariant to this by
  construction. It is informative only if your signal uses ticker-attached
  characteristics — sector, liquidity, borrow, fundamentals.

Two things worth knowing. First, a single null draw carries about 0.3 of noise
on an annualised Sharpe over ten years, which is the size of the gate itself —
so we average over 5 seeds, and you should too. Second, we bootstrap rather
than permute in `time_bootstrap` on purpose: a permutation holds each name's
total return fixed, which induces a small negative autocorrelation that a
reversal strategy will happily monetise. That artifact would be in the null,
not in your strategy.

---

## The audit

`selfcheck` runs all three:

- **Lookahead — future perturbation.** We build a panel that is bit-identical
  to the real one up to some row and scrambled after it, and check that your
  weights on every signal date at or before that row are unchanged. Repeated
  at six cut points, because a strategy peeking `h` days ahead only diverges
  within `h` days of the boundary. A strategy that cannot see the future
  cannot notice that the future changed.
- **Determinism.** Two runs, bit-identical returns. Seed everything.
- **Static scan.** AST scan of `submission/strategy.py` for network imports,
  raw file reads, and reaching into `Context` internals.

---

## The baseline

`submission/strategy.py` ships with a 5-day cross-sectional reversal: rank by
past 5-day return, demean by sector, long the losers, short the winners. On
the demo bundle it produces a positive gross Sharpe and still fails the gates,
because it turns the book over roughly 140 times a year and the cost model
eats the lot.

That is the intended lesson, and it is the most common way a real submission
dies. **Build the cost model into your research loop on day one.**

---

## The data

Two bundles exist, and they are not interchangeable.

**The graded bundle** is what you are scored on and what we ship you. It is
built by [`scripts/build_real_bundle.py`](scripts/build_real_bundle.py) from
Alpaca's SIP feed, and it is **survivorship-free**: delisted tickers are in it,
with their real price history up to the delisting. Coverage is 2016-01-05
onward — that is where the feed begins — with true session VWAP, ~6,000 names
in the pool and ~1,500 in the point-in-time universe each day.

Two of its fields are not measurements. `spread_bps` is a Corwin-Schultz
estimate from daily high/low; `borrow_bps` is **modelled**, because we have no
borrow feed. **Read [`docs/DATA.md`](docs/DATA.md) before you build anything
that leans on either.** An edge that lives inside an estimated field is the
fastest way to fail this challenge.

**The demo bundle** (`--synthetic`) is deterministic, offline, 250 names x 10
years, and contains a *planted* effect so the harness has something to find.
Use it to check your plumbing. **Do not do research on it** — anything you
discover in it, you put there yourself.

```bash
python scripts/build_bundle.py --synthetic --out data/demo        # plumbing
python scripts/build_real_bundle.py --out data/bundle-v1          # the real thing
```

The real build needs `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` with SIP access and
takes 30–60 minutes. You do not need to run it — you get the built bundle. It
is in the repo so you can check that what we told you about the data is true.

---

## Environment

Python 3.11+. Available at evaluation time: `numpy`, `pandas`, `polars`,
`scipy`, `scikit-learn`, `statsmodels`, `numba`, `pyarrow`, `lightgbm`.
Anything else must be pinned in `requirements.txt` and vendored. **No network
access.** 4 vCPU / 8 GB / 25 minutes wall clock.
