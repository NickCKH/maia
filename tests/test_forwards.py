import numpy as np
import pandas as pd
import pytest

from maia.analytics.forwards import (
    ALPHA,
    discount_factors,
    forward_panel,
    forward_rate,
    node_pairs,
    parse_fwd,
)
from maia.ratesrv.config import RatesRVConfigError, load_config

NODES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]


def par_curve(n=3, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = np.array(NODES, dtype=float)
    base = 3.6 + 0.9 * (1 - np.exp(-years / 5)) - 0.3 * np.exp(-years / 1.5)
    rows = base + rng.normal(0, 0.05, (n, 1))
    return pd.DataFrame(rows, index=pd.date_range("2026-01-05", periods=n, freq="B").as_unit("ns"),
                        columns=[f"{y}Y" for y in NODES])


def test_labels_and_node_pairs():
    assert parse_fwd("4y1y") == (4, 1) and parse_fwd("10Y2Y") == (10, 2)
    for bad in ("4y", "1y0y", "4m1y", "x"):
        with pytest.raises(ValueError):
            parse_fwd(bad)
    assert node_pairs(NODES) == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
                                 (10, 12), (12, 15), (15, 20), (20, 25), (25, 30)]
    assert node_pairs([0.5, 1, 2, 5]) == [(1, 2), (2, 5)]  # sub-1y quotes do not start a forward


def test_bootstrap_reprices_every_par_swap():
    par = par_curve()
    D = discount_factors(par.to_numpy(), NODES, 30)
    assert (np.diff(D, axis=1) < 0).all()  # positive rates -> falling discount factors
    for col, n in zip(par.columns, NODES, strict=True):
        np.testing.assert_allclose(forward_rate(D, 0, n), par[col].to_numpy(), atol=1e-10)


def test_flat_curve_has_flat_forwards():
    flat = pd.DataFrame([[4.0] * len(NODES)], columns=[f"{y}Y" for y in NODES])
    fwd = forward_panel(flat, NODES, node_pairs(NODES))
    np.testing.assert_allclose(fwd.to_numpy(), 4.0, atol=1e-10)


def test_forward_panel_columns_and_consistency():
    par = par_curve()
    fwd = forward_panel(par, NODES, node_pairs(NODES))
    assert list(fwd.columns)[:3] == ["1y1y", "2y1y", "3y1y"] and list(fwd.columns)[-1] == "25y5y"
    assert fwd.index.equals(par.index)
    # 2Y par = annuity-weighted mix of 1Y spot and 1y1y: S2*(D1+D2) = S1*D1 + F(1,2)*D2
    D = discount_factors(par.to_numpy(), NODES, 2)
    lhs = par["2Y"] * (D[:, 0] + D[:, 1])
    rhs = par["1Y"] * D[:, 0] + fwd["1y1y"] * D[:, 1]
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)
    # a kink in one par tenor shows up larger, with opposite signs, in the forwards either side of it
    kinked = par.copy()
    kinked["5Y"] += 0.02
    d = (forward_panel(kinked, NODES, node_pairs(NODES)) - fwd).iloc[0] * 100
    assert d["4y1y"] > 2 * 2 and d["5y1y"] < -2 * 2 * 0.9
    with pytest.raises(ValueError):
        forward_panel(par, NODES, [(25, 35)])
    assert ALPHA == pytest.approx(365.25 / 360)


# --------------------------------------------------------------------------------------------- config
def _yaml(fwd_block: str, tenors: str = "{1Y: A, 2Y: B, 3Y: C, 5Y: D, 7Y: E, 10Y: F, 20Y: G, 30Y: H}") -> str:
    return f"""
{fwd_block}
curves:
  USD_SOFR:
    type: RATES
    tenors: {tenors}
"""


def test_config_forwards(config_dir, universe):
    p = config_dir / "ratesrv.yaml"
    p.write_text(_yaml(""))
    cfg = load_config(universe, config_dir)
    assert not cfg.forwards.enabled and cfg.views == ["par"]

    p.write_text(_yaml("forwards: {enabled: true}"))
    cfg = load_config(universe, config_dir)
    assert cfg.views == ["par", "fwd"]
    assert cfg.forward_pairs("USD_SOFR") == [(1, 2), (2, 3), (3, 5), (5, 7), (7, 10), (10, 20), (20, 30)]

    p.write_text(_yaml("forwards: {enabled: true, grid: [5y5y, 1y1y, 2y1y, 10y10y]}"))
    assert load_config(universe, config_dir).forward_pairs("USD_SOFR") == [(1, 2), (2, 3), (5, 10), (10, 20)]


def test_config_forward_errors(config_dir, universe):
    p = config_dir / "ratesrv.yaml"
    p.write_text(_yaml("forwards: {enabled: true, grid: [1y1y, 1y1y, 0y5y, 25y10y, bad], colour: red}"))
    with pytest.raises(RatesRVConfigError) as exc:
        load_config(universe, config_dir)
    msg = str(exc.value)
    for part in ("unknown setting(s) ['colour']", "must look like", "must start in 1y", "duplicate forwards",
                 "beyond the longest tenor"):
        assert part in msg
    p.write_text(_yaml("forwards: {enabled: true}", "{2Y: A, 3Y: B, 5Y: C, 10Y: D, 30Y: E}"))
    with pytest.raises(RatesRVConfigError, match="quote at 1Y or shorter"):
        load_config(universe, config_dir)
