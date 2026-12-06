"""Forward swap rates from a par OIS curve.

Bootstrap: the fixed leg pays annually (act/360, accrual ALPHA = 365.25/360) against compounded SOFR,
so an n-year par swap satisfies  S_n * ALPHA * sum_{k=1..n} D_k = 1 - D_n.  The bootstrap needs every
annual pillar from 1y to the longest tenor. Pillars that are not quoted (11y, 13y, ...) are linearly
interpolated in par rate; they only enter the annuities.

A forward swap starting in a years and ending in b years has the par rate
    F(a, b) = (D_a - D_b) / (ALPHA * sum_{k=a+1..b} D_k),   D_0 = 1.

Forwards whose start and end are both quoted tenors ("node forwards", e.g. 4y1y between the 4Y and 5Y
quotes) are pinned by market prices. A forward between two quotes (e.g. 22y1y with quotes only at 20Y and
25Y) is shaped by the interpolation, so its rich/cheap reading is not a market signal; node_pairs()
returns only the market-pinned ones.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ALPHA = 365.25 / 360
_FWD_RE = re.compile(r"^(\d+)[Yy](\d+)[Yy]$")


def fwd_label(start: int, length: int) -> str:
    return f"{start}y{length}y"


def parse_fwd(label: str) -> tuple[int, int]:
    """'10y2y' -> (10, 2): start and length in years."""
    m = _FWD_RE.match(str(label).strip())
    if not m or int(m.group(2)) <= 0:
        raise ValueError(f"forward {label!r} must look like 4y1y or 10y2y")
    return int(m.group(1)), int(m.group(2))


def node_pairs(node_years) -> list[tuple[int, int]]:
    """(start, end) between consecutive quoted whole-year tenors from 1y: 1Y,2Y,5Y -> (1,2), (2,5)."""
    whole = sorted({int(y) for y in node_years if y >= 1 and float(y).is_integer()})
    return list(zip(whole[:-1], whole[1:], strict=False))


def discount_factors(par: np.ndarray, node_years, horizon: int, alpha: float = ALPHA) -> np.ndarray:
    """(days, horizon) discount factors D_1..D_horizon from par rates in percent (days, nodes)."""
    par = np.atleast_2d(np.asarray(par, dtype=float))
    xs = np.asarray(node_years, dtype=float)
    grid = np.arange(1, horizon + 1)
    s = np.vstack([np.interp(grid, xs, row) for row in par]) / 100.0
    D = np.empty_like(s)
    annuity = np.zeros(len(s))
    for k in range(horizon):
        D[:, k] = (1 - s[:, k] * alpha * annuity) / (1 + s[:, k] * alpha)
        annuity += D[:, k]
    return D


def forward_rate(D: np.ndarray, start: int, end: int, alpha: float = ALPHA) -> np.ndarray:
    """Par forward rate in percent for each row of D (days, horizon)."""
    D = np.atleast_2d(D)
    d_start = np.ones(len(D)) if start == 0 else D[:, start - 1]
    return (d_start - D[:, end - 1]) / (alpha * D[:, start:end].sum(axis=1)) * 100.0


def forward_panel(par_panel: pd.DataFrame, node_years, pairs: list[tuple[int, int]],
                  alpha: float = ALPHA) -> pd.DataFrame:
    """date x forward panel (percent) from a date x tenor par panel, one column per (start, end) pair."""
    if not pairs:
        return pd.DataFrame(index=par_panel.index)
    horizon = max(b for _, b in pairs)
    if horizon > max(node_years):
        raise ValueError(f"forward ending at {horizon}y is beyond the longest quoted tenor ({max(node_years)}y)")
    D = discount_factors(par_panel.to_numpy(), node_years, horizon, alpha)
    out = pd.DataFrame({fwd_label(a, b - a): forward_rate(D, a, b, alpha) for a, b in pairs}, index=par_panel.index)
    out.index.name = par_panel.index.name
    return out
