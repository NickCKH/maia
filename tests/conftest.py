import numpy as np
import pandas as pd
import pytest

from maia.universe import load_universe

TYPES = """
types:
  FX:    {label: FX,    change_mode: pct,  unit: "%", decimals: 4}
  RATES: {label: Rates, change_mode: diff, unit: bp,  decimals: 3, diff_scale: 100}
"""

ASSETS = """
assets:
  - {stem: USDKRW, name: USDKRW, ticker: "USDKRW Curncy", type: FX}
  - {stem: USD_2Y, name: "USD 2Y", ticker: "USOSFR2 Curncy", type: RATES}
  - {stem: USD_10Y, name: "USD 10Y", ticker: "USOSFR10 Curncy", type: RATES}
"""

SYNTHETICS = """
synthetics:
  - {stem: USD_2s10s, name: "USD 2s10s", type: RATES, legs: [[USD_10Y, 1], [USD_2Y, -1]]}
"""


BASKETS = """
baskets:
  - {name: Rates, types: [RATES]}
  - {name: FX OR, types: [FX]}
"""


@pytest.fixture
def config_dir(tmp_path):
    d = tmp_path / "config"
    d.mkdir()
    (d / "asset_types.yaml").write_text(TYPES)
    (d / "assets.yaml").write_text(ASSETS)
    (d / "synthetics.yaml").write_text(SYNTHETICS)
    (d / "baskets.yaml").write_text(BASKETS)
    return d


@pytest.fixture
def universe(config_dir):
    return load_universe(config_dir)


def wave(n=400, seed=0, base=100.0, start="2024-01-01", freq="B", tz=None) -> pd.Series:
    """Deterministic trending sine wave + noise: produces several MACD crossovers."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    values = base + 5 * np.sin(t / 15) + 0.01 * t + rng.normal(0, 0.2, n)
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz).as_unit("ns")
    return pd.Series(values, index=idx)
