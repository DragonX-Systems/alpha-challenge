# The Alpha Challenge

**Quant / Algo-Trading Engineer — Take-Home**

> Part of: **[Quantitative Trading Intern](JOB_DESCRIPTION.md)** — on-site, Greater Delhi Area, 4 months
> ([PDF](DragonX-Quantitative-Trading-Intern.pdf))

Time budget: **15–25 hours over 7 calendar days.** Submissions close at the deadline in your offer email; late commits are ignored (we check the git timestamps).

---

## 0. Read this first

We are not testing whether you can write a backtest. Anyone — you, us, an LLM — can write a backtest in an afternoon. We are testing whether you can find a **real, repeatable edge**, prove it is real, and be **honest and calibrated** about how strong it is.

Three things make this hard, and all three are deliberate:

1. **You never see the data we score you on.** You research on a fixed historical window. We run your code, unmodified, on a held-out window *and* on a forward window that did not exist when you submitted.
2. **You must predict your own out-of-sample performance before you see it.** Overstating it costs you more points than a mediocre-but-honest result.
3. **We run adversarial null tests on your strategy.** A strategy that makes money on shuffled returns is not a strategy; it's a bug or a fit to microstructure artifacts, and it is scored as such.

An LLM will happily produce something that passes step 1 of this and fails steps 2 and 3. Use whatever tools you like — we assume you will use AI assistance, and we don't care. But you will be asked to defend every line and every decision in a live review, and the scoring is designed so that a confident wrong answer ranks below an honest weak one.

---

## 1. The task

Build a **systematic, market-neutral equity strategy** on a US equity universe that generates risk-adjusted returns **net of realistic costs**, and produce evidence that the edge is economically real rather than statistically lucky.

You may use any signal family: cross-sectional, time-series, event-driven, microstructure, fundamental, alternative data you construct from the provided raw files, or something we haven't thought of. You may **not** use data outside the provided bundle (see §3).

### Hard gates (fail any → not ranked)

| Gate | Threshold |
|---|---|
| Net Sharpe on holdout window | ≥ 0.8 |
| Net Sharpe on forward window | > 0 |
| Max drawdown, holdout | ≤ 15% |
| Annualised turnover | ≤ 4000% (40x) |
| Gated null Sharpe (see §6) | \|Sharpe\| ≤ 0.35, mean of 5 seeds, both nulls |
| Deterministic re-run | Bit-identical P&L across two runs |
| Runtime | ≤ 25 min wall clock, 4 vCPU / 8 GB, **no network** |

These gates are set so that roughly the top third of submissions clear them. If you clear them all, you are competitive. If you clear them with a *simple* strategy and a *good explanation*, you are near the top.

---

## 2. Portfolio and execution constraints

Your strategy outputs **target portfolio weights** each day. The harness enforces:

- **Gross exposure** ≤ 2.0 (sum of |w|)
- **Net exposure** ∈ [−0.10, +0.10] — you cannot be paid for market beta
- **Per-name weight** |wᵢ| ≤ 3%
- **Sector net exposure** |sum of weights within a GICS sector| ≤ 10%
- **No leverage on cash**: base NAV $100M, fixed
- Positions in names with ADV < $5M are rejected by the harness

**Fills.** Weights emitted after the close of day *t* are executed at day *t+1*'s VWAP; P&L then accrues VWAP(t+1) → VWAP(t+2). You never trade on the print you predicted from, and there is no intraday trading. Returns are reported **excess of the risk-free rate**, so an empty book earns exactly zero — sitting in cash manufactures no Sharpe.

**Cost model (applied by the harness, not by you):**

```
cost_bps = 1.0                                   # commission
         + 0.5 * quoted_spread_bps[i, t]         # half-spread
         + 12.0 * sqrt(participation)            # square-root impact
participation = trade_notional / (ADV_20d)
```

Shorts pay borrow from the provided `borrow_rates.parquet` (real hard-to-borrow names are expensive — this kills a lot of naive short-side alpha). Cash earns the provided daily risk-free rate; short proceeds earn 0.

**Capacity.** We re-run your strategy at $10M, $100M, and $500M NAV. A strategy whose Sharpe collapses to zero by $100M is scored as a small-capacity strategy, which is fine, but you must **say so** in your memo. Claiming capacity you don't have is a calibration penalty.

---

## 3. Data

You get one bundle, `alphachallenge-data-v1/` (~14 GB), delivered as a signed download link. Contents:

```
prices/            daily OHLCV + VWAP, split/dividend adjusted AND raw, 1998-01-01 → RESEARCH_END
                   survivorship-bias-free: delisted names included with delist reason + final price
universe/          daily point-in-time membership, ADV, market cap, GICS sector, listing venue
spreads/           daily time-weighted quoted spread (bps)
borrow/            daily borrow rates + utilisation
fundamentals/      quarterly financials, PIT-stamped by filing datetime (not period end)
estimates/         analyst estimates + revisions, PIT-stamped
events/            earnings dates/times, splits, index adds/drops, M&A, 8-K item codes
macro/             risk-free curve, VIX, sector ETF prices, FF5 + momentum factor returns
```

**Every table is point-in-time stamped.** Fundamentals carry `filing_datetime`; if you use a value before its filing datetime, that is lookahead and the harness will catch it (§6).

### Windows

| Window | Dates | You see it? |
|---|---|---|
| Research | 1998-01-01 → 2019-12-31 | Yes — fit, explore, do whatever you want |
| Validation | 2020-01-01 → 2021-12-31 | Yes — but see the note below |
| **Holdout** | 2022-01-01 → *submission date* | **No** |
| **Forward** | submission date → +30 calendar days | **No — does not exist yet** |

The validation window is visible on purpose. If you tune on it until it shines, your holdout number will fall off a cliff and your calibration score will be destroyed. Using it as a genuine out-of-sample check exactly once, and saying so, is the correct move. Tell us in your log how many times you looked.

---

## 4. Interface

The starter kit (`alpha-challenge-starter/`) ships with the harness, a runnable baseline, a synthetic bundle generator, and 23 tests. `pip install -e .` then `python -m alphakit.cli selfcheck` runs every check we run on our side. Implement one class:

```python
# submission/strategy.py
from alphakit import Strategy, Context

class Submission(Strategy):
    name = "cross_sectional_reversal_v3"

    def setup(self, ctx: Context) -> None:
        """Called once. Load/fit anything you need from ctx.history(...),
        which is restricted to data strictly before ctx.start_date."""

    def on_day(self, ctx: Context) -> dict[str, float]:
        """Called once per trading day, after the close.

        ctx exposes ONLY data with timestamp <= ctx.now. Any attempt to index
        past ctx.now raises LookaheadError.

        Return: {ticker: target_weight}. Missing tickers => weight 0.
        """
```

`Context` gives you `ctx.now`, `ctx.universe()`, `ctx.bars(field, lookback)`, `ctx.fundamentals(...)`, `ctx.events(...)`, `ctx.positions`, `ctx.nav`. Full API in `alphakit/README.md`.

**Environment.** Python 3.12, offline container. Allowed: `numpy`, `pandas`, `polars`, `scipy`, `scikit-learn`, `statsmodels`, `numba`, `pyarrow`, `lightgbm`. Anything else must be pinned in `requirements.txt` and vendored — if it doesn't install offline, you fail the runtime gate. **No network calls at any point.** Model weights you fit during research may be committed as files under `submission/artifacts/` (≤ 200 MB) and loaded in `setup()`.

---

## 5. Deliverables

```
submission/
  strategy.py           the graded artifact
  artifacts/            fitted params/models, if any
  requirements.txt
  forecast.yaml         §5.1 — REQUIRED
  MEMO.md               §5.2 — max 2000 words
  RESEARCH_LOG.md       §5.3
  research/             your actual notebooks/scripts, however messy
  .git/                 full history — do not squash
```

### 5.1 `forecast.yaml` — predeclare your results

Before you submit, and without ever seeing the holdout, predict what your own strategy will do:

```yaml
holdout:
  net_sharpe:      {point: 1.15, lo80: 0.55, hi80: 1.70}
  max_drawdown:    {point: 0.09, lo80: 0.05, hi80: 0.16}
  ann_turnover:    {point: 12.0, lo80: 9.0,  hi80: 16.0}
  hit_rate:        {point: 0.53, lo80: 0.51, hi80: 0.55}
  sharpe_at_500m:  {point: 0.40, lo80: 0.00, hi80: 0.90}
forward_30d:
  return_sign_prob: 0.58     # P(forward return > 0)
degradation_note: |
  One paragraph: why you expect holdout to differ from research, and by how much.
```

Scored with interval loss: **narrow-and-right beats wide-and-safe, and wide-and-safe beats narrow-and-wrong by a wide margin.** This is the single most informative section of the whole assignment.

### 5.2 `MEMO.md` — the insight

Not a report of what you built. An argument for **why the edge exists and who is on the other side of the trade.** Required sections:

1. **The mechanism.** What structural fact about markets — a constraint, a mandate, a fee, a behavioural bias, a settlement rule, an index-rebalance mechanic — creates this mispricing? Name the counterparty and why they are willing to lose.
2. **The evidence it's that mechanism and not something else.** At least one test that would come out *differently* if your explanation were wrong. ("The signal works" is not evidence for *why*.)
3. **Your best attempt to kill it.** Subsample by regime, by market cap decile, by year. Where does it break? Every real edge breaks somewhere. If yours doesn't, you haven't looked hard enough and we will find it.
4. **Decay.** Is the edge weaker post-2015 than pre-2008? Show the plot. If it's flat, explain why arbitrage capital hasn't competed it away.
5. **What would make you turn it off.** A concrete, monitorable kill criterion.

### 5.3 `RESEARCH_LOG.md`

Chronological. Include:
- **At least three hypotheses you killed**, with the number that killed them. Killed hypotheses are scored positively.
- Every time you looked at the validation window, and why.
- Where you used AI assistance, and — specifically — **one case where it gave you a plausible answer that was wrong, how you caught it, and what the correct answer was.** We read this section closely. "I didn't use AI" is a fine answer if true; "AI wrote it and it worked" scores zero here.

---

## 6. How we evaluate

We run your `strategy.py` unmodified in a sealed container. You do not get to re-run it.

**Adversarial null tests.** We re-run your identical code against three synthetic datasets built from the real one:

- **`time_bootstrap`** *(gated)* — each name's returns resampled i.i.d. over time. Kills momentum, reversal, vol timing, seasonality. We bootstrap rather than permute deliberately: a permutation holds each name's total return fixed, which induces a small negative autocorrelation that a reversal strategy will happily monetise — an artifact in the null, not in your code.
- **`daily_reshuffle`** *(gated)* — returns permuted across names within each day. The market's own daily move, its dispersion and its volatility clustering all survive; only the link between a name's history and its own future is cut. Nothing that predicts a name's return survives this.
- **`cross_name`** *(diagnostic, not gated)* — whole return series permuted against ticker metadata. A price-only strategy is invariant to this by construction and could not pass a gate on it; the number is informative only if your signal uses ticker-attached characteristics.

A strategy with a real edge produces ≈ 0 Sharpe on the gated nulls. One that survives them is fitting calendar artifacts, cost-model quirks, or the harness itself — and we have seen submissions that quietly did exactly that.

A single null draw carries roughly 0.3 of noise on a ten-year annualised Sharpe, which is the size of the gate, so every null is averaged over 5 seeds. Do the same locally; one seed tells you almost nothing.

**Lookahead audit — future perturbation.** We build a panel that is bit-identical to the real one up to some row and scrambled after it, and confirm your weights on every signal date at or before that row are unchanged. Repeated at six cut points, because a strategy peeking `h` days ahead only diverges within `h` days of the boundary. Plus an AST scan for network imports, raw file reads, and reaching into `Context` internals — and a human reading the diff.

**Regime slices.** 2008-09, Mar 2020, Jan 2021 (meme squeeze), 2022 rate shock, 2024-2026.

### Scoring

| Component | Weight |
|---|---|
| Holdout risk-adjusted return (deflated Sharpe, penalised by trials declared in log) | 25% |
| Forward-window performance | 10% |
| **Calibration** (interval loss vs `forecast.yaml`) | **20%** |
| **MEMO.md** — quality of the insight and of the falsification attempt | **25%** |
| Code quality: readability, determinism, tests, sane structure | 10% |
| Research log: rigour, honesty, killed hypotheses | 10% |

Note what that adds up to: **55% of the score is not your P&L.** A candidate with Sharpe 1.4, a hand-wavy memo, and a forecast of "Sharpe 2.5" loses to a candidate with Sharpe 0.9 who predicted 0.9, explained precisely why the edge exists, and showed us where it breaks.

### Instant disqualifiers

- Any hardcoded date, ticker list, or branch that behaves differently in the holdout period
- Reading files outside the bundle, or any network access
- Non-deterministic P&L
- A `forecast.yaml` written after inspecting anything holdout-adjacent (we can tell from git history)
- Fabricated numbers in the memo that don't reproduce from your own `research/`

---

## 7. What happens next

Every ranked submission gets a scorecard: your holdout curve, your null-test results, your calibration loss, and where you sat against the field. You get that whether or not we move forward.

Top candidates are invited to a **45-minute review session**. We walk your code and your memo together, and we push hard on the weakest claim in it — the subsample where the edge breaks, the assumption the cost model is carrying, the number in the forecast you were least sure of.

We are not testing recall, and there is nothing to revise for. We are testing whether the understanding in your memo is actually yours.

---

## 8. Guidance, honestly given

- **Simple wins here.** The scoring is built so that a well-understood two-factor strategy beats a 400-feature gradient-boosted model nobody can explain. If you can't say who's on the other side of the trade, don't submit it.
- **Cost model first.** Most submissions that fail, fail because gross alpha was real and net alpha was not. Build the cost model into your research loop on day one, not day six.
- **Budget your time roughly 40 / 30 / 30** across finding a signal, trying to destroy it, and writing the memo. Candidates who spend 90% on modelling reliably rank in the bottom half.
- **Partial is fine.** A submission that clears the gates modestly, with an excellent memo and a tight forecast, ranks well. A submission that fails a gate but ships an outstanding memo still gets read.

Questions to `<hiring-email>`. We answer clarifications about the harness and the data. We do not answer questions about what strategy to build.
