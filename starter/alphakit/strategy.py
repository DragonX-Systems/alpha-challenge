"""The base class candidates subclass. Two methods, one of them optional."""
from __future__ import annotations

from .context import Context


class Strategy:
    #: Shows up in the scorecard. Make it descriptive.
    name: str = "unnamed"

    #: Rows of history the engine gives you before it starts asking for weights.
    #: Raise it if your signal needs a long lookback; the engine will not call
    #: on_day() until this many rows exist.
    warmup: int = 260

    def setup(self, ctx: Context) -> None:
        """Called once, before the first trading day.

        Load fitted parameters from submission/artifacts/, or fit from
        ctx.history(...), which is restricted to rows strictly before
        ctx.start_date. Optional — the default does nothing.
        """

    def on_day(self, ctx: Context) -> dict[str, float]:
        """Called once per trading day, after the close.

        Return target weights as {ticker: weight}. Tickers you omit get 0.
        Weights are fractions of NAV: 0.02 is a 2% long, -0.02 a 2% short.

        These weights are executed at the NEXT day's VWAP. You are not
        trading the close you just looked at.
        """
        raise NotImplementedError
