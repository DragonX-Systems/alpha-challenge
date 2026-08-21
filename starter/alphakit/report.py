"""Gates and scorecard rendering — the same checks we run on our side."""
from __future__ import annotations

from dataclasses import dataclass

from .engine import Result

BAR = "─" * 64


@dataclass(frozen=True)
class Gates:
    min_sharpe: float = 0.80
    max_drawdown: float = 0.15
    max_ann_turnover: float = 40.0    # 4000%
    max_null_sharpe: float = 0.35

    def check(self, result: Result, gated_nulls: dict[str, float] | None = None) -> list[tuple]:
        m = result.metrics
        rows = [
            ("net sharpe", m["net_sharpe"], f">= {self.min_sharpe}",
             m["net_sharpe"] >= self.min_sharpe),
            ("max drawdown", m["max_drawdown"], f"<= {self.max_drawdown}",
             m["max_drawdown"] <= self.max_drawdown),
            ("ann turnover", m["ann_turnover"], f"<= {self.max_ann_turnover}",
             m["ann_turnover"] <= self.max_ann_turnover),
        ]
        for name, s in (gated_nulls or {}).items():
            rows.append(
                (f"null: {name}", round(s, 3), f"|s| <= {self.max_null_sharpe}",
                 abs(s) <= self.max_null_sharpe)
            )
        return rows


def render(
    result: Result,
    gated_nulls: dict[str, float] | None = None,
    diagnostic_nulls: dict[str, float] | None = None,
    gates: Gates | None = None,
    n_trials: int = 1,
    n_seeds: int = 1,
) -> str:
    gates = gates or Gates()
    m = result.metrics
    L = [
        BAR,
        f"  {result.name}",
        f"  {str(result.dates[0])[:10]} → {str(result.dates[-1])[:10]}"
        f"   ({m['n_days']} days, NAV ${result.nav0/1e6:,.0f}M, {n_trials} trials declared)",
        BAR,
        "",
        "  PERFORMANCE",
        f"    gross sharpe        {m['gross_sharpe']:>10.3f}   before costs",
        f"    net sharpe          {m['net_sharpe']:>10.3f}",
        f"    deflated sharpe     {m['deflated_sharpe']:>10.3f}   P(true SR > 0)",
        f"    ann return          {m['ann_return']:>10.2%}",
        f"    ann vol             {m['ann_vol']:>10.2%}",
        f"    max drawdown        {m['max_drawdown']:>10.2%}",
        f"    hit rate            {m['hit_rate']:>10.2%}",
        f"    ann turnover        {m['ann_turnover']:>10.1f}x",
        f"    total costs         ${result.costs_usd.sum()/1e6:>9,.1f}M",
        "",
    ]

    if gated_nulls:
        L += [f"  NULL TESTS   (mean GROSS sharpe over {n_seeds} seeds;"
              f" a real edge scores ~0)"]
        for name, s in gated_nulls.items():
            flag = "ok" if abs(s) <= gates.max_null_sharpe else "SUSPICIOUS"
            L.append(f"    {name:<18}{s:>10.3f}   {flag}")
        for name, s in (diagnostic_nulls or {}).items():
            L.append(f"    {name:<18}{s:>10.3f}   diagnostic, not gated")
        L.append("")

    rows = gates.check(result, gated_nulls)
    L += ["  GATES"]
    for name, value, req, ok in rows:
        L.append(f"    [{'PASS' if ok else 'FAIL'}]  {name:<18}{value:>9}   {req}")
    L += ["", BAR]
    L.append(
        "  RANKED" if all(r[3] for r in rows)
        else "  NOT RANKED — one or more gates failed"
    )
    L.append(BAR)
    return "\n".join(L)
