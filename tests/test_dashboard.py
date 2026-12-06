"""Dashboard smoke tests: app builds, callbacks run against a generated signals table."""

import pandas as pd
import pytest

from maia.dashboard import theme

from conftest import wave


def test_grade_bands_are_exclusive():
    conds = theme.grade_style_conditions()
    assert len(conds) == len(theme.GRADE_BANDS)
    assert theme.grade_style(90)["color"] == theme.GRADE_BANDS[0][1]
    assert theme.grade_style(5)["color"] == theme.GRADE_BANDS[-1][1]


@pytest.fixture
def app_env(universe, tmp_path, monkeypatch):
    from maia import settings
    from maia.dashboard import data_access
    from maia.data import store
    from maia.signals.build import build_signals

    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    data_access.universe.cache_clear()
    monkeypatch.setattr(data_access, "universe", lambda: universe)
    for i, stem in enumerate(universe.assets):
        store.write_series(wave(seed=i, base=4 + i), stem, "daily")
        store.write_series(wave(n=200, seed=i, start="2025-01-02", freq="30min", tz="UTC"), stem, "30min")
    for freq in settings.FREQUENCIES:
        build_signals(universe, freq)
    return universe


def test_app_and_callbacks(app_env, monkeypatch):
    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import screener

    monkeypatch.setattr(screener, "universe", lambda: app_env)
    layout = screener.layout()
    assert layout is not None
    rows, status, window_text = screener.update_table("1d", None, None, "All", "All", None)
    assert len(rows) == len(app_env.stems) and "→" in window_text
    rows_fx, _, _ = screener.update_table("30m", None, ["FX"], "All", "All", None)
    assert [r["stem"] for r in rows_fx] == ["USDKRW"]
    card, fig = screener.update_detail([rows[0]], "1d", None)
    assert len(fig.data) >= 4
    card, fig = screener.update_detail([rows[0]], "30m", None)
    assert len(fig.data) >= 4
    defs = screener.column_defs()
    assert any(d["field"] == "grade" and d["sort"] == "desc" for d in defs)
    fields = [d["field"] for d in defs]
    assert pd.Series(fields).is_unique
    order = list(screener.COLUMN_ORDER)
    order[order.index("chg_1m") + 1:order.index("chg_1m") + 1] = list(screener.SEASONALITY_FIELDS)
    assert fields == ["name", "ticker", "type_label", *order]  # seasonality between 1M and 6m Z
    assert rows[0]["ticker"]  # pulled assets show their Bloomberg ticker
    synth = screener.update_table("1d", None, ["RATES"], "All", "All", None)[0]
    assert {r["stem"]: r["ticker"] for r in synth}["USD_2s10s"] == "+1×USD_10Y -1×USD_2Y"


def test_time_slicer_slices_table_and_chart(app_env, monkeypatch):
    from maia.dashboard import data_access, timeslider
    from maia.dashboard.app import create_app
    from maia.data import store

    create_app()
    from maia.dashboard.pages import screener

    monkeypatch.setattr(screener, "universe", lambda: app_env)

    # initial slider = chart default lookback (1y) ending at the latest bar
    mn, mx, step, marks, value, tooltip, pushable = screener.init_range("1d", None, None, None, None)
    first, last = data_access.data_bounds("daily")
    assert (mn, mx) == (timeslider.to_minutes(first), timeslider.to_minutes(last))
    assert value == [timeslider.to_minutes(last - pd.DateOffset(years=1)), mx]
    assert step == 1440 and marks and tooltip["transform"] == "maiaDay"

    # a window ending mid-history: every column is computed on data up to the window end only
    end = first + pd.Timedelta(days=200)
    window_value = [mn, timeslider.to_minutes(end)]
    rows, _, text = screener.update_table("1d", window_value, None, "All", "All", None)
    krw = {r["stem"]: r for r in rows}["USDKRW"]
    full = store.read_series("USDKRW", "daily")
    assert krw["last"] == pytest.approx(full[full.index <= end].iloc[-1])
    assert krw["last"] != pytest.approx(full.iloc[-1])
    assert krw["last_time"].startswith(str(full.index.max().date()))  # feed health stays unsliced

    _, fig = screener.update_detail([krw], "1d", window_value)
    xs = pd.to_datetime(fig.data[0].x)
    assert xs.min() == first and xs.max() <= end


def test_screener_seasonality_columns(app_env, monkeypatch):
    from maia.dashboard import seasonality_data
    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import screener

    monkeypatch.setattr(screener, "universe", lambda: app_env)
    # Headers follow the date: Dec 1-14 -> 12.1 / 12.2; Dec 15-31 -> 12.2 / 1.1 (wraps into January)
    heads = lambda day: [d["headerName"] for d in screener.seasonality_defs(pd.Timestamp(day))]  # noqa: E731
    assert heads("2026-12-04") == ["12.1", "12.2"]
    assert heads("2026-12-14") == ["12.1", "12.2"]
    assert heads("2026-12-15") == ["12.2", "1.1"]
    assert heads("2026-02-28") == ["2.2", "3.1"]

    # Values come from the half-month seasonality table for those periods
    periods = screener.seasonality_periods()
    table = pd.DataFrame([{"stem": "USDKRW", "season": "half", "period": periods["seas_cur"], "grade": 64.0},
                          {"stem": "USDKRW", "season": "half", "period": periods["seas_next"], "grade": -31.0},
                          {"stem": "USDKRW", "season": "month", "period": 12, "grade": 99.0}])
    monkeypatch.setattr(seasonality_data, "summary", lambda: table)
    rows, _, _ = screener.update_table("1d", None, None, "All", "All", None)
    krw = {r["stem"]: r for r in rows}["USDKRW"]
    assert (krw["seas_cur"], krw["seas_next"]) == (64.0, -31.0)
    assert {r["stem"]: r for r in rows}["USD_2Y"]["seas_cur"] is None  # not graded -> blank

    monkeypatch.setattr(seasonality_data, "summary", lambda: None)  # no seasonality tables yet
    rows, _, _ = screener.update_table("1d", None, None, "All", "All", None)
    assert all(r["seas_cur"] is None for r in rows)


def test_header_section_buttons():
    from maia.dashboard.app import _header, create_app

    app = create_app()
    nav = _header().children[1]
    assert [c.children for c in nav.children] == ["PSMMT", "Seasonality ↗", "RatesRV ↗"]
    assert nav.children[0].href == "/"
    # Seasonality and RatesRV are buttons that open their own named windows
    assert [c.id for c in nav.children[1:]] == ["nav-seasonality", "nav-ratesrv"]
    scripts = str(app._inline_scripts)  # clientside callbacks are inlined JS
    for bid, path, window in (("nav-seasonality", "/seasonality", "maia-seasonality"),
                              ("nav-ratesrv", "/ratesrv", "maia-ratesrv")):
        assert any(f"{bid}-opened" in k for k in app.callback_map)
        assert f'window.open("{path}", "{window}"' in scripts


def test_slider_helpers():
    from maia.dashboard import timeslider

    day = pd.Timestamp("2025-03-04")
    assert timeslider.from_minutes(timeslider.to_minutes(day), "daily") == day
    bar = pd.Timestamp("2025-03-04 06:30", tz="UTC")
    assert timeslider.from_minutes(timeslider.to_minutes(bar), "30min") == bar
    assert timeslider.follow_latest([10, 100], old_max=100, new_max=130) == [10, 130]  # end knob follows
    assert timeslider.follow_latest([10, 90], old_max=100, new_max=130) == [10, 90]    # custom window kept
    marks = timeslider._marks(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-01-01"), "daily")
    assert 3 <= len(marks) <= 10
