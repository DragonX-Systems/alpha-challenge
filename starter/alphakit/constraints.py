"""Portfolio constraints, enforced by the engine — not by you.

Your on_day() may return anything. The engine projects it onto the feasible
set before trading it, and records how much it had to move you. A large
projection distance means you are being scored on a portfolio you did not
design, which is worth knowing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Constraints:
    gross_max: float = 2.00      # sum |w|
    net_max: float = 0.10        # |sum w|
    name_max: float = 0.03       # |w_i|
    sector_net_max: float = 0.10 # |sum w over a GICS sector|
    min_adv_usd: float = 5e6     # names thinner than this are untradeable

    def project(
        self,
        w: np.ndarray,
        tradeable: np.ndarray,
        sector_onehot: np.ndarray,
        iters: int = 32,
    ) -> tuple[np.ndarray, dict]:
        """Project raw weights onto the feasible set.

        Alternating projection: cheap, deterministic, and converges fast enough
        on these constraints. Returns (weights, diagnostics).
        """
        w = np.where(np.isfinite(w), w, 0.0).astype(np.float64)
        raw = w.copy()
        w[~tradeable] = 0.0

        n_active = max(int(tradeable.sum()), 1)
        sec_counts = sector_onehot[tradeable].sum(axis=0)

        for _ in range(iters):
            before = w.copy()

            # per-name cap
            np.clip(w, -self.name_max, self.name_max, out=w)

            # sector net caps
            sec_net = sector_onehot.T @ w
            over = np.abs(sec_net) > self.sector_net_max
            if over.any():
                excess = sec_net - np.clip(sec_net, -self.sector_net_max, self.sector_net_max)
                per_name = np.where(sec_counts > 0, excess / np.maximum(sec_counts, 1), 0.0)
                w -= (sector_onehot @ per_name) * tradeable

            # net exposure cap
            net = w.sum()
            if abs(net) > self.net_max:
                excess = net - np.clip(net, -self.net_max, self.net_max)
                w -= (excess / n_active) * tradeable

            if np.max(np.abs(w - before)) < 1e-12:
                break

        # gross cap last: pure scaling, preserves every other constraint
        gross = np.abs(w).sum()
        scaled = False
        if gross > self.gross_max and gross > 0:
            w *= self.gross_max / gross
            scaled = True

        w[~tradeable] = 0.0
        diag = {
            "gross": float(np.abs(w).sum()),
            "net": float(w.sum()),
            "n_positions": int((np.abs(w) > 1e-9).sum()),
            "projection_distance": float(np.abs(w - raw).sum()),
            "gross_scaled": scaled,
        }
        return w, diag
