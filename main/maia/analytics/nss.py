"""Nelson-Siegel-Svensson (NSS) fair-value curve, fitted day by day.

The NSS zero curve (continuously compounded, percent) at maturity T (years):

    z(T) = b0 + b1 * L1(T) + b2 * C1(T) + b3 * C2(T)
    L(T, tau) = (1 - exp(-T/tau)) / (T/tau)        C(T, tau) = L(T, tau) - exp(-T/tau)
    L1, C1 use tau1; C2 uses tau2

b0 is the long-run level, b1 the short-end slope, b2 and b3 two humps with decays tau1 < tau2.

Fitting. For fixed (tau1, tau2) the curve is linear in b0..b3, so each candidate pair is a least-squares
solve, done for every day at once. Each day takes the pair with the smallest squared error, plus a
small penalty for moving the decays from the previous day's (`stickiness`). That keeps the curve's
shape from jumping between nearly equal fits, which would otherwise show up as fake residual jumps.
The fit uses only that day's curve, so there is no look-ahead. Pairs with tau2 < min_ratio x tau1 are
excluded: when the two humps have similar decays they are nearly collinear, and the b2/b3 estimates
explode in opposite directions.

Par and forward fair values come from the NSS discount factors D(T) = exp(-z(T) T / 100) with the same
annual act/360 fixed-leg convention as maia.analytics.forwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from maia.analytics.forwards import ALPHA, discount_factors, forward_rate

PARAMS = ["b0", "b1", "b2", "b3", "tau1", "tau2"]


@dataclass(frozen=True)
class NSSSettings:
    tau_min: float = 0.25        # years, grid lower bound (both decays)
    tau_max: float = 30.0        # years, grid upper bound
    tau_points: int = 30         # geometric grid points
    min_ratio: float = 1.5       # tau2 >= min_ratio x tau1
    stickiness: float = 0.002    # penalty per (log change in tau)^2, in squared-error units (percent^2) per node


def basis(maturities, tau1: float, tau2: float) -> np.ndarray:
    """(N, 4) NSS basis: [1, L1, C1, C2] at each maturity."""
    T = np.asarray(maturities, dtype=float)
    x1, x2 = T / tau1, T / tau2
    l1 = (1 - np.exp(-x1)) / x1
    l2 = (1 - np.exp(-x2)) / x2
    return np.column_stack([np.ones_like(T), l1, l1 - np.exp(-x1), l2 - np.exp(-x2)])


def zero_rates(maturities, params) -> np.ndarray:
    """NSS zero rates (percent, continuous) at `maturities` for one parameter set (b0..b3, tau1, tau2)."""
    b = np.asarray(params[:4], dtype=float)
    return basis(maturities, params[4], params[5]) @ b


def tau_grid(s: NSSSettings) -> list[tuple[float, float]]:
    g = np.geomspace(s.tau_min, s.tau_max, s.tau_points)
    return [(t1, t2) for t1 in g for t2 in g if t2 >= s.min_ratio * t1]


def fit(zeros: pd.DataFrame, maturities, settings: NSSSettings = NSSSettings()) -> pd.DataFrame:
    """Fit NSS to each row of `zeros` (date x maturity, percent). Returns date x [b0..b3, tau1, tau2, rmse_bp]."""
    Z = zeros.to_numpy(dtype=float)               # (T, N)
    pairs = tau_grid(settings)
    n_days, n = Z.shape
    sse = np.empty((n_days, len(pairs)))
    betas = np.empty((n_days, len(pairs), 4))
    for g, (t1, t2) in enumerate(pairs):
        B = basis(maturities, t1, t2)
        coef, *_ = np.linalg.lstsq(B, Z.T, rcond=None)   # (4, T)
        betas[:, g, :] = coef.T
        sse[:, g] = ((Z - (B @ coef).T) ** 2).sum(axis=1)
    logt = np.log(np.array(pairs))                # (G, 2)
    choice = np.empty(n_days, dtype=int)
    prev = None
    for d in range(n_days):
        cost = sse[d].copy()
        if prev is not None and settings.stickiness > 0:
            cost += settings.stickiness * n * ((logt - logt[prev]) ** 2).sum(axis=1)
        prev = choice[d] = int(np.argmin(cost))
    out = np.column_stack([betas[np.arange(n_days), choice], np.array(pairs)[choice],
                           np.sqrt(sse[np.arange(n_days), choice] / n) * 100])
    return pd.DataFrame(out, index=zeros.index, columns=[*PARAMS, "rmse_bp"])


def discount_from_params(params: pd.DataFrame, horizon: int) -> np.ndarray:
    """(days, horizon) NSS discount factors at the annual pillars 1..horizon."""
    T = np.arange(1, horizon + 1, dtype=float)
    D = np.empty((len(params), horizon))
    for i, row in enumerate(params[PARAMS].to_numpy()):
        D[i] = np.exp(-zero_rates(T, row) * T / 100.0)
    return D


def par_from_discount(D: np.ndarray, maturities, alpha: float = ALPHA) -> np.ndarray:
    """(days, N) par swap rates (percent) at whole-year `maturities` from annual discount factors."""
    out = np.empty((len(D), len(maturities)))
    for j, m in enumerate(maturities):
        n = int(round(m))
        out[:, j] = forward_rate(D, 0, n, alpha)
    return out


def bootstrap_zeros(par_panel: pd.DataFrame, node_years) -> tuple[pd.DataFrame, list[float]]:
    """Continuously compounded zero rates (percent) at the quoted whole-year tenors, bootstrapped from
    the par panel (see maia.analytics.forwards.discount_factors). Sub-year tenors are skipped."""
    nodes = [float(y) for y in node_years if y >= 1 and float(y).is_integer()]
    horizon = int(max(nodes))
    D = discount_factors(par_panel.to_numpy(), node_years, horizon)
    cols = [int(y) - 1 for y in nodes]
    T = np.array(nodes)
    z = -np.log(D[:, cols]) / T * 100.0
    return pd.DataFrame(z, index=par_panel.index, columns=nodes), nodes


@dataclass
class NSSFair:
    params: pd.DataFrame       # date x [b0..b3, tau1, tau2, rmse_bp]
    discount: np.ndarray       # (days, horizon) annual-pillar discount factors from the fitted curves


def fit_curve(par_panel: pd.DataFrame, node_years, settings: NSSSettings = NSSSettings()) -> NSSFair:
    """Bootstrap zeros from the par panel, fit NSS each day, return the parameters and discount factors."""
    zeros, nodes = bootstrap_zeros(par_panel, node_years)
    params = fit(zeros, nodes, settings)
    return NSSFair(params=params, discount=discount_from_params(params, int(max(nodes))))
