import pytest

from maia.settings import CONFIG_DIR
from maia.universe import UniverseError, load_universe


def test_loads_assets_types_and_synthetics(universe):
    assert universe.stems == ["USDKRW", "USD_2Y", "USD_10Y", "USD_2s10s"]
    assert universe.type_of("USD_2s10s").unit == "bp"
    assert universe.assets["USDKRW"].ticker_intraday == "USDKRW Curncy"


def test_type_moves():
    from maia.universe import AssetType

    pct = AssetType("FX", "FX", "pct", "%")
    diff = AssetType("RATES", "Rates", "diff", "bp", diff_scale=100)
    assert pct.move(100, 102) == pytest.approx(2.0)
    assert diff.move(4.00, 4.05) == pytest.approx(5.0)


def test_unknown_type_is_an_error(config_dir):
    (config_dir / "assets.yaml").write_text(
        "assets:\n  - {stem: X, name: X, ticker: 'X Index', type: NOPE}\n")
    (config_dir / "synthetics.yaml").write_text("synthetics: []\n")
    with pytest.raises(UniverseError, match="unknown type 'NOPE'"):
        load_universe(config_dir)


def test_duplicate_and_bad_stems(config_dir):
    (config_dir / "assets.yaml").write_text(
        "assets:\n"
        "  - {stem: A, name: A, ticker: 'A', type: FX}\n"
        "  - {stem: A, name: A2, ticker: 'B', type: FX}\n"
        "  - {stem: 'S&P', name: S&P, ticker: 'C', type: FX}\n")
    (config_dir / "synthetics.yaml").write_text("synthetics: []\n")
    with pytest.raises(UniverseError) as e:
        load_universe(config_dir)
    assert "duplicate stem" in str(e.value) and "letters, digits" in str(e.value)


def test_synthetic_leg_must_exist(config_dir):
    (config_dir / "synthetics.yaml").write_text(
        "synthetics:\n  - {stem: S, name: S, type: RATES, legs: [[MISSING, 1]]}\n")
    with pytest.raises(UniverseError, match="leg 'MISSING'"):
        load_universe(config_dir)


def test_repo_config_is_valid():
    u = load_universe(CONFIG_DIR)
    assert len(u.assets) > 0
