"""Command line: `python -m alphakit.cli <command>`.

    run        backtest the submission and print a scorecard
    nulls      run the three adversarial null datasets
    capacity   re-run at $10M / $100M / $500M
    selfcheck  everything we check on our side: gates, nulls, lookahead,
               determinism, static scan
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import yaml

from .audit import determinism_check, lookahead_check, static_scan
from .bundle import Bundle
from .engine import run
from .metrics import sharpe
from .nulls import DIAGNOSTIC_NULLS, GATED_NULLS, N_SEEDS
from .report import Gates, render
from .strategy import Strategy


def load_submission(path: str | Path) -> type[Strategy]:
    path = Path(path)
    spec = importlib.util.spec_from_file_location("candidate_submission", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Submission"):
        raise SystemExit(f"{path} must define a class named `Submission`")
    return mod.Submission


def _trials(path: str | Path) -> int:
    """Declared trial count, used to deflate the Sharpe."""
    f = Path(path)
    if not f.exists():
        return 1
    data = yaml.safe_load(f.read_text()) or {}
    return int(data.get("n_trials", 1))


def _nulls(cls, bundle, nav, seed=0, n_seeds=N_SEEDS, which=None) -> dict[str, float]:
    """Mean GROSS Sharpe across `n_seeds` draws of each null.

    Gross, not net, and deliberately so. On a dataset with no edge in it a
    strategy earns nothing and still pays its costs, so a high-turnover book
    posts a large NEGATIVE net Sharpe on every null — that is cost drag, not
    evidence of anything. The question a null answers is whether the *signal*
    predicts returns that aren't there, and only gross P&L asks it.

    One draw carries roughly 0.3 of noise on a 10-year panel, which is the
    size of the gate, so we average.
    """
    which = which or GATED_NULLS
    out = {}
    for name, fn in which.items():
        vals = [
            sharpe(run(cls(), fn(bundle, seed=seed + i), nav=nav).gross_returns)
            for i in range(n_seeds)
        ]
        out[name] = float(np.mean(vals))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="alphakit")
    ap.add_argument("command",
                    choices=["run", "nulls", "capacity", "selfcheck"])
    ap.add_argument("--bundle", default="data/demo")
    ap.add_argument("--submission", default="submission/strategy.py")
    ap.add_argument("--forecast", default="submission/forecast.yaml")
    ap.add_argument("--nav", type=float, default=1e8)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=N_SEEDS,
                    help="null draws to average over")
    a = ap.parse_args(argv)

    bundle = Bundle.load(a.bundle)
    cls = load_submission(a.submission)
    n_trials = _trials(a.forecast)
    kw = dict(nav=a.nav, start=a.start, end=a.end, n_trials=n_trials)

    if a.command == "run":
        t0 = time.time()
        res = run(cls(), bundle, **kw)
        print(render(res, n_trials=n_trials))
        print(f"  wall clock: {time.time() - t0:.1f}s")
        return 0

    if a.command == "nulls":
        print(f"  mean annualised sharpe over {a.seeds} seeds\n")
        for name, s in _nulls(cls, bundle, a.nav, a.seed, a.seeds).items():
            flag = "ok" if abs(s) <= 0.35 else "SUSPICIOUS"
            print(f"  {name:<18}{s:>8.3f}   {flag}")
        for name, s in _nulls(cls, bundle, a.nav, a.seed, a.seeds,
                              DIAGNOSTIC_NULLS).items():
            print(f"  {name:<18}{s:>8.3f}   diagnostic, not gated")
        return 0

    if a.command == "capacity":
        print(f"  {'NAV':<10}{'sharpe':>9}{'ann ret':>10}{'turnover':>11}")
        for nav in (1e7, 1e8, 5e8):
            m = run(cls(), bundle, nav=nav, start=a.start, end=a.end).metrics
            print(f"  ${nav/1e6:>7,.0f}M{m['net_sharpe']:>9.3f}"
                  f"{m['ann_return']:>10.2%}{m['ann_turnover']:>10.1f}x")
        return 0

    # selfcheck
    t0 = time.time()
    print("\n[1/5] backtest")
    res = run(cls(), bundle, **kw)

    print(f"[2/5] null tests ({a.seeds} seeds each)")
    nulls = _nulls(cls, bundle, a.nav, a.seed, a.seeds)
    diags = _nulls(cls, bundle, a.nav, a.seed, a.seeds, DIAGNOSTIC_NULLS)

    print("[3/5] lookahead truncation test")
    ok_la, n_cmp, diff = lookahead_check(cls, bundle, nav=a.nav)

    print("[4/5] determinism")
    ok_det, drift = determinism_check(cls, bundle, nav=a.nav)

    print("[5/5] static scan")
    findings = static_scan(a.submission)

    print()
    print(render(res, gated_nulls=nulls, diagnostic_nulls=diags,
                 gates=Gates(), n_trials=n_trials, n_seeds=a.seeds))
    print()
    print("  AUDIT")
    print(f"    [{'PASS' if ok_la else 'FAIL'}]  lookahead        "
          f"{n_cmp} dates compared, max weight diff {diff:.2e}")
    print(f"    [{'PASS' if ok_det else 'FAIL'}]  determinism      "
          f"max drift {drift:.2e}")
    if findings:
        print("    [FAIL]  static scan")
        for f in findings:
            print(f"              {f}")
    else:
        print("    [PASS]  static scan      no banned imports, reads, or internals")
    print(f"\n  wall clock: {time.time() - t0:.1f}s "
          f"(limit is 25 min on the graded bundle)")

    passed = (ok_la and ok_det and not findings
              and all(r[3] for r in Gates().check(res, nulls)))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
