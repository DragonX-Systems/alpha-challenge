"""Transaction and financing costs.

Most submissions that fail this challenge have real gross alpha and no net
alpha. The impact term is the one that bites: it is superlinear in size, so a
strategy that works at $10M can be worthless at $500M without a single line
of it changing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass(frozen=True)
class CostModel:
    commission_bps: float = 1.0
    spread_share: float = 0.5     # you pay half the quoted spread
    impact_coef: float = 12.0     # bps at 100% of ADV
    short_proceeds_rate: float = 0.0

    def trade_cost(
        self,
        trade_w: np.ndarray,
        nav: float,
        spread_bps: np.ndarray,
        adv_usd: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Dollar cost of moving from one weight vector to another.

        cost_bps_i = commission + 0.5 * spread_i + 12 * sqrt(participation_i)
        participation_i = |trade notional_i| / ADV20_i
        """
        notional = np.abs(trade_w) * max(nav, 0.0)
        adv = np.where(np.isfinite(adv_usd) & (adv_usd > 0), adv_usd, np.inf)
        participation = np.clip(notional / adv, 0.0, 1.0)
        spread = np.where(np.isfinite(spread_bps), spread_bps, 0.0)

        bps = (
            self.commission_bps
            + self.spread_share * spread
            + self.impact_coef * np.sqrt(participation)
        )
        per_name = notional * bps / 1e4
        return float(np.nansum(per_name)), per_name

    def financing(
        self,
        weights: np.ndarray,
        nav: float,
        borrow_bps: np.ndarray,
        rf_daily: float,
    ) -> float:
        """One day of borrow on shorts, plus interest on the long/short balance.

        Short proceeds earn nothing (short_proceeds_rate = 0), which is the
        realistic treatment for a fund of this size.
        """
        shorts = np.clip(-weights, 0.0, None)
        borrow = np.where(np.isfinite(borrow_bps), borrow_bps, 0.0)
        borrow_cost = float(np.nansum(shorts * nav * borrow / 1e4) / TRADING_DAYS)

        # Unencumbered cash = NAV minus long book, earning the risk-free rate.
        longs = float(np.clip(weights, 0.0, None).sum())
        cash_interest = nav * (1.0 - longs) * rf_daily
        cash_interest += nav * float(shorts.sum()) * self.short_proceeds_rate * rf_daily

        return borrow_cost - cash_interest
