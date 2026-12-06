"""Analytics window: basket config, payload and the /analytics page (fake data, no Bloomberg)."""

from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from maia.universe import UniverseError, load_universe

from conftest import wave


def test_baskets_from_types(universe):
    names = [b.name for b in universe.baskets]
    assert names == ["Rates", "FX OR"]
    assert universe.basket_members(universe.baskets[0]) == ["USD_2Y", "USD_10Y", "USD_2s10s"]


def test_basket_validation(config_dir):
    (config_dir / "baskets.yaml").write_text("baskets:\n  - {name: X, types: [NOPE], members: [GHOST]}\n")
    with pytest.raises(UniverseError) as e:
        load_universe(config_dir)
    assert "unknown type 'NOPE'" in str(e.value) and "'GHOST'" in str(e.value)


def test_repo_baskets():
    from maia.settings import CONFIG_DIR

    u = load_universe(CONFIG_DIR)
    assert [b.name for b in u.baskets] == ["Rates", "Curve", "FX OR", "FX Points", "Equities", "Commods"]
    curve = u.basket_members(next(b for b in u.baskets if b.name == "Curve"))
    assert curve and all(u.spec(s).type == "CURVE" for s in curve)
    assert all(u.spec(s).type == "RATES" for s in u.basket_members(u.baskets[0]))


@pytest.fixture
def env(universe, tmp_path, monkeypatch):
    from maia import settings
    from maia.dashboard import analytics_data, data_access
    from maia.data import store

    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_access, "universe", lambda: universe)
    analytics_data._cache.clear()
    for i, stem in enumerate(universe.assets):
        store.write_series(wave(seed=i, base=4 + i), stem, "daily")
        store.write_series(wave(n=600, seed=i, start="2025-01-01", freq="30min", tz="UTC"), stem, "30min")
    return universe


def test_payload(env):
    from maia.dashboard import analytics_data, data_access

    window = data_access.default_window("daily")
    p = analytics_data.build_payload("USDKRW", "daily", *window)
    assert p["windows"] == ["1M", "3M", "6M"] and p["selected"]["name"] == "USDKRW"
    rates = next(b for b in p["baskets"] if b["name"] == "Rates")
    assert [r["stem"] for r in rates["rows"]] == ["USD_2Y", "USD_10Y", "USD_2s10s"]
    fx = next(b for b in p["baskets"] if b["name"] == "FX OR")
    assert fx["rows"] == []  # the selected asset is excluded from its own basket
    row = rates["rows"][0]
    for m in ("beta", "corr", "dtw"):
        assert all(row[f"{m}_{w}"] is not None for w in p["windows"])
    dtws = [r["dtw_1M"] for r in rates["rows"]]
    assert min(dtws) == 0.0 and max(dtws) == 1.0  # min-max normalised across compared assets

    # intraday: 3D / 1W / 1M; a 2-week slicer window leaves the 1M lookback blank
    end = data_access.data_bounds("30min")[1]
    p30 = analytics_data.build_payload("USDKRW", "30min", end - pd.Timedelta(days=9), end)
    assert p30["windows"] == ["3D", "1W", "1M"] and p30["skipped_windows"] == ["1M"]
    r30 = next(b for b in p30["baskets"] if b["name"] == "Rates")["rows"][0]
    assert r30["corr_3D"] is not None and r30["corr_1M"] is None


def test_analytics_page_and_button_url(env, monkeypatch):
    from maia.dashboard import timeslider
    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import analytics, screener

    monkeypatch.setattr(screener, "universe", lambda: env)
    rows = screener.update_table("1d", None, None, "All", "All", None)[0]
    krw = next(r for r in rows if r["stem"] == "USDKRW")
    url = screener.analytics_url([krw], "1d", None)
    q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
    assert urlparse(url).path == "/analytics" and q["asset"] == "USDKRW" and q["tf"] == "1d"

    page = analytics.layout(**q)
    text = str(page)
    assert "Analytics — " in text and "an-selected" in text and "an-grid-0" in text
    grid = _find(page, "an-grid-0")
    groups = [c["headerName"] for c in grid.columnDefs if "children" in c]
    assert groups == ["Beta", "Corr", "DTW"]
    assert [c["headerName"] for c in grid.columnDefs[-1]["children"]] == ["1M", "3M", "6M"]
    assert timeslider.window_from_value([int(q["start"]), int(q["end"])], "daily")

    assert "No asset selected" in str(analytics.layout())
    card = str(screener.charts.momentum_card(krw))
    assert "scr-analytics-btn" in card


def _find(component, cid):
    if getattr(component, "id", None) == cid:
        return component
    children = getattr(component, "children", None)
    for child in children if isinstance(children, list) else [children]:
        if child is not None and hasattr(child, "children") or getattr(child, "id", None):
            found = _find(child, cid)
            if found is not None:
                return found
    return None


def test_diverging_scale():
    from maia.dashboard import theme

    conds = theme.diverging_conditions(-1.0, 1.0)
    assert len(conds) == 4 and conds[0]["style"]["color"] == "#B71C1C" and conds[-1]["style"]["color"] == "#1B5E20"
    rev = theme.diverging_conditions(1.0, 0.0)  # DTW: 0 is the green end
    assert "(-1.0)" in rev[0]["condition"]
