"""BASELINE — replace this.

What this is: short-horizon cross-sectional reversal. Rank every liquid name
by its 5-day return, demean within sector, go long the losers and short the
winners, scaled to roughly constant risk.

Why we ship it: so you have a working end-to-end example, and so you have a
number to beat. It is a well-known effect that was largely arbitraged away by
the mid-2000s, it trades far too much for what it earns, and it has no
economic story attached beyond "someone needed liquidity." On a realistic
cost model it is close to a coin flip.

It is a starting line, not a starting point. A submission that is this plus
parameter tuning ranks in the bottom half — the memo has nothing to say.
"""
from __future__ import annotations

import numpy as np

from alphakit import Context, Strategy
from alphakit.indicators import cross_sectional_rank, demean_by_group


class Submission(Strategy):
    name = "baseline_xs_reversal_5d"
    warmup = 60

    LOOKBACK = 5
    TARGET_GROSS = 1.6
    MAX_NAMES = 200

    def setup(self, ctx: Context) -> None:
        # Nothing fitted. If you fit anything, load it here from
        # submission/artifacts/ rather than refitting every run.
        self.sectors = ctx.sectors

    def on_day(self, ctx: Context) -> dict[str, float]:
        universe = ctx.universe()
        if len(universe) < 40:
            return {}

        # 5-day return, computed from vwap so it matches how we get filled
        rets = ctx.returns(lookback=self.LOOKBACK)[universe]
        signal = -rets.sum(axis=0)  # reversal: past losers get positive score

        # Damp the noisiest names rather than dropping them outright
        vol = ctx.returns(lookback=20)[universe].std(axis=0)
        signal = signal / vol.replace(0, np.nan)
        signal = signal.dropna()
        if len(signal) < 40:
            return {}

        # Sector-neutral, then rank so a single blow-up can't dominate
        signal = demean_by_group(signal, self.sectors)
        scores = cross_sectional_rank(signal)

        # Trade the tails only — the middle of the book is mostly costs
        keep = scores.abs().nlargest(min(self.MAX_NAMES, len(scores))).index
        scores = scores[keep]

        gross = scores.abs().sum()
        if gross <= 0:
            return {}
        weights = scores * (self.TARGET_GROSS / gross)

        # The engine enforces gross/net/name/sector caps anyway, but a strategy
        # that relies on being clipped is not a strategy.
        return {tk: float(w) for tk, w in weights.items() if abs(w) > 1e-5}
