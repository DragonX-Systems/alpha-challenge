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

You may use any signal family: cross-sectional, time-series, microstructure, liquidity-based, alternative data you construct from the provided raw fields, or something we haven't thought of. You may **not** use data outside the provided bundle (see §3).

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

Shorts pay borrow from the bundle's `borrow_bps` field — note that this field is **modelled, not observed** (see §3), which constrains how much weight you should put on short-side financing edges. Cash earns the daily risk-free rate; short proceeds earn 0.

**Capacity.** We re-run your strategy at $10M, $100M, and $500M NAV. A strategy whose Sharpe collapses to zero by $100M is scored as a small-capacity strategy, which is fine, but you must **say so** in your memo. Claiming capacity you don't have is a calibration penalty.

---

## 3. Data

You get one bundle, `alphachallenge-data-v1/` (~400 MB), delivered as a signed download link. It is built by [`scripts/build_real_bundle.py`](https://github.com/DragonX-Systems/alpha-challenge/blob/main/starter/scripts/build_real_bundle.py), which ships in the starter kit so you can verify everything below rather than take our word for it.

**Coverage: 2016-01-05 → build date**, roughly 2,650 trading days, ~6,000 US equities in the pool and ~1,500 in the universe on any given day.

**It is survivorship-free.** Delisted tickers are present with their real price history up to the delisting. This is the single most important property of the panel, and it is why coverage starts in 2016 — that is where the price feed begins. We would rather give you ten years of genuinely survivorship-free data with true VWAP than twenty-five years of a panel that quietly dropped every company that died.

The cost of that choice is real and you should build around it: **you have one major stress episode (March 2020), one rate shock (2022), and no 2008.** Do not claim your strategy survives crises — you cannot know that from this sample, and asserting it anyway is exactly the calibration failure we are scoring.

### What's in it

| Field | Status | Notes |
|---|---|---|
| `open` `high` `low` `close` | **observed** | Split and dividend adjusted |
| `vwap` | **observed** | True session VWAP — this is what the engine fills you at |
| `volume`, `trades` | **observed** | Shares, and trade count |
| `rf_daily` | **observed** | 3-month T-bill from FRED |
| `adv20` | derived | 20-day mean of volume × vwap |
| `in_universe` | derived | Point-in-time: top 1,500 by ADV, price ≥ $3, that day |
| `spread_bps` | **estimated** | Corwin-Schultz (2012) from daily high/low |
| `borrow_bps` | **modelled** | We have no borrow feed. This is a function of price, size and liquidity. |
| `sector` | metadata | **Current** sector, not point-in-time |

Two fields are not measurements and you must treat them as such. `spread_bps` is reliable in the cross-section — thin small-caps really do cost more than mega-caps — and much weaker in the time series, especially in stress, where it conflates a volatility spike with a liquidity event. `borrow_bps` is a model: it exists because a challenge with free shorting rewards strategies that could never be financed, but **an edge living in the short leg's financing is being scored against a model.** If your P&L is sensitive to either field, say so in your memo yourself. We will find it otherwise, and finding it ourselves is worth fewer points to you than telling us.

**The panel is anonymised.** Tickers are opaque ids, sectors are opaque labels, and price levels are rescaled — returns, dollar volume, ADV, spreads and every cross-sectional relationship are preserved exactly. The holdout is public data, so if you knew the tickers you could simply download the period you are graded on and fit it. You cannot join external data to this panel, and attempting to de-anonymise it is a disqualifier.

Full detail in [`docs/DATA.md`](https://github.com/DragonX-Systems/alpha-challenge/blob/main/starter/docs/DATA.md).

### What is deliberately not in it

Analyst estimates and revisions, a full corporate-events table, real quoted spreads, real borrow rates, and anything before 2016. We could not source these honestly, so they are absent rather than faked. If your idea needs one of them it is not buildable here — pick a different idea rather than proxying your way to it, because a proxy for the thing your whole thesis rests on is how a memo ends up unfalsifiable.

### Windows

| Window | Dates | You see it? |
|---|---|---|
| Research | 2016-01-05 → 2022-12-31 | Yes — fit, explore, do whatever you want |
| Validation | 2023-01-01 → 2023-12-31 | Yes — but see the note below |
| **Holdout** | 2024-01-01 → *submission date* | **No** |
| **Forward** | submission date → +30 calendar days | **No — does not exist yet** |

The validation window is visible on purpose. If you tune on it until it shines, your holdout number will fall off a cliff and your calibration score will be destroyed. Using it as a genuine out-of-sample check exactly once, and saying so, is the correct move. Tell us in your log how many times you looked.

**On how much the holdout can actually tell us.** The holdout is roughly 660 trading days, so the standard error on an annualised Sharpe measured over it is about **0.6**. That is large — larger than the gate. It means a strategy that truly has no edge clears a 0.8 Sharpe gate perhaps one time in ten, and it means the difference between a candidate at 1.2 and a candidate at 0.9 is noise, not skill. We know this. It is why the gates are a coarse screen rather than the ranking, why the score leans on the deflated Sharpe rather than the raw one, and why 55% of the total is your calibration and your memo. Build your `forecast.yaml` intervals with that standard error in mind — a candidate who predicts "0.9, 80% interval 0.1 to 1.7" understands this sample. One who predicts "1.4, interval 1.3 to 1.5" does not.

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
4. **Decay.** Is the edge weaker in 2022–2024 than in 2016–2019? Show the plot — and be honest that eight years is a short window to measure decay in, so say what the plot can and cannot establish. If it's flat, explain why arbitrage capital hasn't competed it away.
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
