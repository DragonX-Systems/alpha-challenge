"""Harness tests. These must pass before you start; if you change the
harness, they must still pass afterwards, and you must say why you changed it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from alphakit import Constraints, Context, CostModel, LookaheadError, Strategy, run  # noqa: E402
from alphakit.audit import determinism_check, lookahead_check, static_scan  # noqa: E402
from alphakit.metrics import deflated_sharpe, max_drawdown, sharpe  # noqa: E402
from alphakit.nulls import cross_name_null, daily_reshuffle_null, time_bootstrap_null  # noqa: E402
from build_bundle import build_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    return build_synthetic(n_names=60, n_years=3, seed=1)


class Flat(Strategy):
    name = "flat"
    warmup = 30

    def on_day(self, ctx):
        return {}


class EqualLongShort(Strategy):
    name = "eq_ls"
    warmup = 30

    def on_day(self, ctx):
        u = ctx.universe()
        if len(u) < 10:
            return {}
        half = len(u) // 2
        w = 0.5 / half
        return {**{t: w for t in u[:half]}, **{t: -w for t in u[half:2 * half]}}


class Cheater(Strategy):
    """Deliberately looks one day ahead. The audit must catch this."""
    name = "cheater"
    warmup = 30

    def setup(self, ctx):
        self._future = ctx._b.vwap_returns()  # noqa: SLF001

    def on_day(self, ctx):
        t = ctx.t
        if t + 2 >= self._future.shape[0]:
            return {}
        r = np.nan_to_num(self._future[t + 2])
        u = ctx.universe()
        ix = {tk: i for i, tk in enumerate(ctx.tickers)}
        best = sorted(u, key=lambda tk: -r[ix[tk]])[:10]
        worst = sorted(u, key=lambda tk: r[ix[tk]])[:10]
        return {**{t_: 0.05 for t_ in best}, **{t_: -0.05 for t_ in worst}}


# ---------------------------------------------------------------- context

def test_context_never_returns_future_rows(bundle):
    ctx = Context(bundle, nav=1e8, warmup=30)
    ctx._advance(100)
    bars = ctx.bars("close", lookback=20)
    assert bars.index.max() == ctx.now
    assert len(bars) == 20


def test_history_blocked_after_start(bundle):
    ctx = Context(bundle, nav=1e8, warmup=30)
    ctx._advance(50)
    with pytest.raises(LookaheadError):
        ctx.history("close")


def test_at_tripwire(bundle):
    ctx = Context(bundle, nav=1e8, warmup=30)
    ctx._advance(50)
    with pytest.raises(LookaheadError):
        ctx.at(ctx.now + np.timedelta64(5, "D"))


# ------------------------------------------------------------ constraints

def test_projection_respects_every_cap(bundle):
    c = Constraints()
    _, onehot = bundle.sector_matrix()
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 0.5, bundle.N)
    tradeable = np.ones(bundle.N, dtype=bool)

    w, diag = c.project(raw, tradeable, onehot)

    assert np.abs(w).max() <= c.name_max + 1e-9
    assert abs(w.sum()) <= c.net_max + 1e-6
    assert np.abs(w).sum() <= c.gross_max + 1e-9
    sec_net = np.abs(onehot.T @ w)
    assert sec_net.max() <= c.sector_net_max + 1e-6
    assert diag["n_positions"] > 0


def test_untradeable_names_get_zero(bundle):
    c = Constraints()
    _, onehot = bundle.sector_matrix()
    tradeable = np.zeros(bundle.N, dtype=bool)
    tradeable[:5] = True
    w, _ = c.project(np.full(bundle.N, 0.02), tradeable, onehot)
    assert np.all(w[5:] == 0)


# ------------------------------------------------------------------ costs

def test_impact_is_superlinear_in_size():
    cm = CostModel()
    spread = np.array([5.0])
    adv = np.array([1e7])
    small, _ = cm.trade_cost(np.array([0.001]), 1e8, spread, adv)
    big, _ = cm.trade_cost(np.array([0.01]), 1e8, spread, adv)
    # 10x the notional should cost more than 10x, because of sqrt impact
    assert big > 10 * small


def test_shorts_pay_borrow():
    cm = CostModel()
    w = np.array([-0.10])
    cheap = cm.financing(w, 1e8, np.array([30.0]), 0.0)
    dear = cm.financing(w, 1e8, np.array([2000.0]), 0.0)
    assert dear > cheap > 0


# ----------------------------------------------------------------- engine

def test_flat_strategy_earns_nothing(bundle):
    res = run(Flat(), bundle, nav=1e8)
    assert np.allclose(res.returns, 0.0)
    assert res.costs_usd.sum() == 0.0


def test_engine_charges_costs(bundle):
    res = run(EqualLongShort(), bundle, nav=1e8)
    assert res.costs_usd.sum() > 0
    assert res.metrics["ann_turnover"] >= 0
    assert len(res.dates) == len(res.returns) == len(res.equity)


def test_equity_curve_matches_returns(bundle):
    res = run(EqualLongShort(), bundle, nav=1e8)
    rebuilt = res.nav0 * np.cumprod(1 + res.returns)
    assert np.allclose(res.equity, rebuilt)


def test_pnl_uses_next_day_vwap(bundle):
    """The engine must not pay you the return you predicted from."""
    res = run(EqualLongShort(), bundle, nav=1e8, record_weights=True)
    first_signal_date = bundle.dates[EqualLongShort.warmup]
    # first P&L lands two rows after the first signal date
    assert res.dates[0] > first_signal_date


# ------------------------------------------------------------------ audit

def test_determinism(bundle):
    ok, drift = determinism_check(EqualLongShort, bundle, nav=1e8)
    assert ok, f"non-deterministic, drift={drift}"


def test_lookahead_check_passes_honest_strategy(bundle):
    ok, n, diff = lookahead_check(EqualLongShort, bundle, nav=1e8)
    assert n > 0
    assert ok, f"false positive, diff={diff}"


def test_lookahead_check_catches_cheater(bundle):
    ok, n, diff = lookahead_check(Cheater, bundle, nav=1e8)
    assert n > 0
    assert not ok, "truncation test failed to catch a strategy reading the future"


def test_cheater_makes_absurd_money(bundle):
    """Sanity check on the check: peeking should be obviously profitable."""
    res = run(Cheater(), bundle, nav=1e8)
    assert res.metrics["net_sharpe"] > 3.0


def test_static_scan_flags_internals(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text(
        "import requests\n"
        "def f(ctx):\n"
        "    return ctx._b.prices\n"
    )
    findings = static_scan(f)
    assert any("requests" in x for x in findings)
    assert any("_b" in x for x in findings)


def test_static_scan_clean_on_baseline():
    assert static_scan(ROOT / "submission" / "strategy.py") == []


# ------------------------------------------------------------------ nulls

@pytest.mark.parametrize("fn", [time_bootstrap_null, daily_reshuffle_null, cross_name_null])
def test_nulls_preserve_shape_and_liquidity(bundle, fn):
    n = fn(bundle, seed=3)
    assert n.T == bundle.T and n.N == bundle.N
    assert np.array_equal(n.adv20, bundle.adv20)
    assert np.array_equal(n.spread_bps, bundle.spread_bps)
    assert np.array_equal(n.in_universe, bundle.in_universe)


def test_nulls_actually_change_returns(bundle):
    r0 = np.nan_to_num(bundle.vwap_returns())
    for fn in (time_bootstrap_null, daily_reshuffle_null, cross_name_null):
        r1 = np.nan_to_num(fn(bundle, seed=3).vwap_returns())
        assert not np.allclose(r0, r1)


# ------------------------------------------------------- real-data hazards

def test_zero_vwap_becomes_missing_not_infinite(bundle):
    """Live feeds emit vwap=0 on no-trade days. That must not become an inf.

    Regression: the first real bundle had ~93k zero-vwap bars. They produced
    inf returns, np.nan_to_num mapped inf to 1.8e308, and the engine reported
    -inf costs and nan metrics.
    """
    b = build_synthetic(n_names=20, n_years=2, seed=5)
    b.prices["vwap"][100:105, 3] = 0.0
    r = b.vwap_returns()
    assert not np.isinf(r).any()
    assert np.isnan(r[100:106, 3]).all()


def test_engine_survives_a_corrupt_bar(bundle):
    """One bad bar must not produce an astronomical P&L."""
    b = build_synthetic(n_names=30, n_years=2, seed=6)
    b.prices["vwap"][200, 5] = 0.0
    res = run(EqualLongShort(), b, nav=1e8)
    assert np.isfinite(res.returns).all()
    assert np.isfinite(res.equity).all()
    assert np.abs(res.returns).max() < 1.0
    assert np.isfinite(res.costs_usd).all()


def test_ruin_is_reported_not_propagated():
    """A strategy that loses everything goes flat, it does not go to -inf."""
    b = build_synthetic(n_names=30, n_years=2, seed=7)

    class Suicidal(Strategy):
        name = "suicidal"
        warmup = 30

        def on_day(self, ctx):
            u = ctx.universe()
            return {t: 0.03 for t in u[:20]}

    b.prices["vwap"][300:, :] *= 0.001      # everything collapses 99.9%
    res = run(Suicidal(), b, nav=1e8)
    assert np.isfinite(res.returns).all()
    assert np.isfinite(res.metrics["max_drawdown"])
    assert res.metrics["ann_return"] >= -1.0


# ---------------------------------------------------------------- metrics

def test_sharpe_and_drawdown():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0008, 0.01, 2000)
    assert 0.5 < sharpe(r) < 3.0
    eq = np.cumprod(1 + r)
    assert 0.0 <= max_drawdown(eq) < 1.0


def test_deflation_penalises_trial_count():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0006, 0.01, 1500)
    assert deflated_sharpe(r, n_trials=1) > deflated_sharpe(r, n_trials=1000)
