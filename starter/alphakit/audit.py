"""Pre-submission audit: lookahead, determinism, and forbidden access.

Run this yourself before you submit — `alphakit selfcheck` — because we run
exactly these checks on our side, and a failure there is a disqualifier
rather than a conversation.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable

import numpy as np

from .bundle import Bundle
from .engine import run
from .strategy import Strategy

BANNED_MODULES = {
    "socket", "requests", "urllib", "urllib3", "http", "ftplib",
    "subprocess", "multiprocessing", "ctypes", "importlib", "pickle",
    "yfinance", "pandas_datareader",
}
BANNED_CALLS = {"open", "eval", "exec", "compile", "__import__", "getattr"}
BANNED_ATTRS = {"_b", "_bundle", "_vwap_ret", "__dict__", "__class__"}


def static_scan(path: str | Path) -> list[str]:
    """AST scan for network access, raw file reads, and Context internals."""
    path = Path(path)
    findings: list[str] = []
    tree = ast.parse(path.read_text(), filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in BANNED_MODULES:
                    findings.append(f"line {node.lineno}: imports {a.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BANNED_MODULES:
                findings.append(f"line {node.lineno}: imports from {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALLS:
                findings.append(f"line {node.lineno}: calls {fn.id}()")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                findings.append(f"line {node.lineno}: touches {node.attr}")

    return findings


def determinism_check(
    factory: Callable[[], Strategy], bundle: Bundle, **kw
) -> tuple[bool, float]:
    """Two identical runs must produce bit-identical returns."""
    a = run(factory(), bundle, **kw)
    b = run(factory(), bundle, **kw)
    same = np.array_equal(a.returns, b.returns)
    drift = float(np.max(np.abs(a.returns - b.returns))) if not same else 0.0
    return same, drift


def _perturb_future(bundle: Bundle, cut: int, seed: int) -> Bundle:
    """Identical to `bundle` up to row `cut`; scrambled strictly after it."""
    from .nulls import _rebuild_prices

    rng = np.random.default_rng(seed)
    r = np.nan_to_num(bundle.vwap_returns(), nan=0.0)
    r2 = r.copy()
    tail = r[cut + 1:]
    r2[cut + 1:] = -rng.permutation(tail, axis=0)
    return _rebuild_prices(bundle, r2)


def lookahead_check(
    factory: Callable[[], Strategy],
    bundle: Bundle,
    cuts: int = 6,
    seed: int = 0,
    **kw,
) -> tuple[bool, int, float]:
    """Future-perturbation test.

    Build a panel that is bit-identical to the real one up to some row, then
    scrambled after it, and run the strategy on both. On every signal date at
    or before the cut, the weights must match: a strategy that cannot see the
    future cannot notice that the future changed.

    Repeated at several cut points, because a strategy peeking `h` days ahead
    only diverges within `h` days of the boundary — one cut can miss it.

    Returns (passed, n_weight_rows_compared, max_weight_difference).
    """
    base = run(factory(), bundle, record_weights=True, **kw)
    lo, hi = int(bundle.T * 0.35), int(bundle.T * 0.90)
    cut_points = np.linspace(lo, hi, max(cuts, 1)).astype(int)

    worst = 0.0
    compared = 0
    for i, cut in enumerate(cut_points):
        alt = run(factory(), _perturb_future(bundle, int(cut), seed + i),
                  record_weights=True, **kw)
        # only signal dates at or before the cut are legitimately comparable
        cut_date = bundle.dates[cut]
        mask = base.signal_dates <= cut_date
        if not mask.any():
            continue
        compared += int(mask.sum())
        worst = max(worst, float(np.max(np.abs(base.weights[mask] - alt.weights[mask]))))

    return worst < 1e-10, compared, worst
