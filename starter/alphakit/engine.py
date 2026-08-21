"""The backtest loop.

Timing, which is the whole game:

    day t      strategy sees the close, returns target weights
    day t+1    the engine trades to those weights at that day's VWAP,
               and pays commission + spread + impact
    day t+2    P&L accrues on VWAP(t+1) -> VWAP(t+2), less one day of borrow

You never earn the move you predicted from. If your signal only works when
filled at the close you computed it on, it does not work.

Returns are reported **excess of the risk-free rate**, which is the right
convention for a market-neutral book: an empty portfolio earns exactly zero,
not the cash rate, and no Sharpe is manufactured by sitting on the sidelines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bundle import Bundle
from .constraints import Constraints
from .context import Context
from .costs import CostModel
from .metrics import summarise
from .strategy import Strategy


@dataclass
class Result:
    name: str
    dates: np.ndarray            # date the P&L is earned
    signal_dates: np.ndarray     # date the weights were computed
    returns: np.ndarray          # net daily returns, excess of the risk-free rate
    gross_returns: np.ndarray    # before costs and financing — the null statistic
    equity: np.ndarray
    turnover: np.ndarray         # sum |Δw| per day
    costs_usd: np.ndarray
    metrics: dict
    weights: np.ndarray | None = None
    diagnostics: list = field(default_factory=list)
    nav0: float = 1e8

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ret": self.returns,
                "equity": self.equity,
                "gross_ret": self.gross_returns,
                "turnover": self.turnover,
                "costs_usd": self.costs_usd,
            },
            index=pd.DatetimeIndex(self.dates),
        )


def run(
    strategy: Strategy,
    bundle: Bundle,
    nav: float = 1e8,
    constraints: Constraints | None = None,
    costs: CostModel | None = None,
    start=None,
    end=None,
    n_trials: int = 1,
    record_weights: bool = False,
) -> Result:
    constraints = constraints or Constraints()
    costs = costs or CostModel()

    b = bundle.slice_dates(None, end) if end is not None else bundle
    vwap_ret = b.vwap_returns()
    vwap = b.prices["vwap"]
    close = b.prices["close"]
    _, sector_onehot = b.sector_matrix()

    first = max(int(strategy.warmup), 1)
    if start is not None:
        first = max(first, b.index_of(start))
    last = b.T - 3  # need t+1 to trade and t+2 to earn
    if first > last:
        raise ValueError(
            f"not enough data: warmup={strategy.warmup}, panel has {b.T} rows"
        )

    ctx = Context(b, nav=nav, warmup=first)
    strategy.setup(ctx)

    w_held = np.zeros(b.N, dtype=np.float64)
    ticker_ix = {tk: i for i, tk in enumerate(b.tickers)}

    n = last - first + 1
    out_dates = np.empty(n, dtype="datetime64[ns]")
    out_sig = np.empty(n, dtype="datetime64[ns]")
    out_ret = np.zeros(n)
    out_gross = np.zeros(n)
    out_turn = np.zeros(n)
    out_cost = np.zeros(n)
    out_w = np.zeros((n, b.N)) if record_weights else None
    diags: list[dict] = []

    equity = nav
    ruined_on = None
    for k, t in enumerate(range(first, last + 1)):
        if ruined_on is not None:      # bust: flat and zero from here on
            out_dates[k] = b.dates[t + 2]
            out_sig[k] = b.dates[t]
            continue
        ctx._advance(t)
        ctx._nav = equity
        ctx._weights = w_held

        raw = strategy.on_day(ctx) or {}
        target = np.zeros(b.N, dtype=np.float64)
        for tk, wt in raw.items():
            j = ticker_ix.get(tk)
            if j is not None and np.isfinite(wt):
                target[j] = float(wt)

        e = t + 1  # execution day
        tradeable = (
            b.in_universe[t]
            & np.isfinite(close[t]) & (close[t] > 0)
            & np.isfinite(vwap[e]) & (vwap[e] > 0)
            & np.isfinite(vwap[e + 1]) & (vwap[e + 1] > 0)
            & (b.adv20[t] >= constraints.min_adv_usd)
        )
        w_new, diag = constraints.project(target, tradeable, sector_onehot)

        trade = w_new - w_held
        cost_usd, _ = costs.trade_cost(trade, equity, b.spread_bps[e], b.adv20[e])
        equity -= cost_usd

        # posinf/neginf matter: the default nan_to_num maps inf to 1.8e308,
        # which turns one bad bar into an astronomical P&L rather than an error.
        r = np.nan_to_num(vwap_ret[e + 1], nan=0.0, posinf=0.0, neginf=0.0)
        gross_ret = float(w_new @ r)
        gross_pnl = equity * gross_ret
        fin = costs.financing(w_new, equity, b.borrow_bps[e], float(b.rf_daily[e + 1]))

        new_equity = equity + gross_pnl - fin
        base = equity + cost_usd
        day_ret = (new_equity - base) / base - float(b.rf_daily[e + 1])

        out_dates[k] = b.dates[e + 1]
        out_sig[k] = b.dates[t]
        out_ret[k] = day_ret
        out_gross[k] = gross_ret
        out_turn[k] = float(np.abs(trade).sum())
        out_cost[k] = cost_usd
        if out_w is not None:
            out_w[k] = w_new
        diag["date"] = pd.Timestamp(b.dates[t])
        diags.append(diag)

        if new_equity <= 0:
            ruined_on = b.dates[e + 1]
            out_ret[k] = -1.0
            equity, w_held = 0.0, np.zeros(b.N)
            continue

        equity = new_equity
        w_held = w_new

    equity_curve = nav * np.cumprod(1.0 + np.clip(out_ret, -1.0, None))
    if ruined_on is not None:
        print(f"  ! strategy went bust on {str(ruined_on)[:10]}; "
              f"flat from there", flush=True)
    return Result(
        name=strategy.name,
        dates=out_dates,
        signal_dates=out_sig,
        returns=out_ret,
        gross_returns=out_gross,
        equity=equity_curve,
        turnover=out_turn,
        costs_usd=out_cost,
        metrics=summarise(out_ret, equity_curve, out_turn, n_trials=n_trials,
                          gross_returns=out_gross),
        weights=out_w,
        diagnostics=diags,
        nav0=nav,
    )
