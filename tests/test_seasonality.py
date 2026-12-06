import numpy as np
import pandas as pd
import pytest

from maia.analytics.seasonality import (
    SeasonParams,
    _grade_month,
    analyse,
    history_factor,
    month_close_positions,
)
from maia.seasonality.build import build_seasonality, refresh_store
from maia.seasonality.config import SeasonalityConfigError, load_config, season_universe
from maia.universe import AssetType, load_universe

FX = AssetType(key="FX", label="FX", change_mode="pct", unit="%")
RATES = AssetType(key="RATES", label="Rates", change_mode="diff", unit="bp", diff_scale=100)
ASOF = "2026-01-15"  # last completed March = 2025


def returns(start="2013-06-01", end="2025-12-31", month=3, drift=3.0, noise=0.3, seed=0):
    """Daily log returns (decimal) on business days, with `drift` % spread over `month` every year."""
    idx = pd.bdate_range(start, end).as_unit("ns")
    r = np.random.default_rng(seed).normal(0, noise / 100, len(idx))
    if month:
        m = np.asarray(idx.month == month)
        for y in np.unique(idx.year):
            sel = m & np.asarray(idx.year == y)
            r[sel] += drift / 100 / max(sel.sum(), 1)
    return pd.Series(r, index=idx)


def to_price(r, base=100.0):
    return base * np.exp(r.cumsum())


def seasonal(**kw):
    return to_price(returns(**kw))


# --- windows -------------------------------------------------------------------------------------

def test_season_is_previous_month_close_to_month_close():
    idx = pd.bdate_range("2023-12-01", "2024-04-30").as_unit("ns")
    price = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    res = analyse(price, FX, asof="2024-05-15", params=SeasonParams(shifts=()))
    feb = res.detail.query("year == 2024 and month == 2")["move"].iloc[0]
    expected = (price["2024-02-29"] / price["2024-01-31"] - 1) * 100
    assert feb == pytest.approx(expected)


def test_incomplete_month_is_excluded():
    idx = pd.bdate_range("2023-12-01", "2024-03-29").as_unit("ns")
    pos = month_close_positions(idx, pd.Timestamp("2024-03-29"))  # March not over yet
    assert str(pos.index.max()) == "2024-02"
    pos = month_close_positions(idx, pd.Timestamp("2024-04-01"))
    assert str(pos.index.max()) == "2024-03"


def test_month_with_stale_last_close_is_missing():
    idx = pd.bdate_range("2023-12-01", "2024-04-30")
    idx = idx[(idx <= "2024-01-15") | (idx >= "2024-02-20")].as_unit("ns")
    pos = month_close_positions(idx, pd.Timestamp("2024-05-15"))
    assert np.isnan(pos[pd.Period("2024-01", "M")])
    price = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    d = analyse(price, FX, asof="2024-05-15", params=SeasonParams(shifts=())).detail.set_index("month")
    assert np.isnan(d.loc[1, "move"]) and np.isnan(d.loc[2, "move"])  # Jan end and Feb start missing
    assert np.isfinite(d.loc[3, "move"])


# --- grade ---------------------------------------------------------------------------------------

def test_strong_upward_season_scores_high_and_robust():
    s = analyse(seasonal(), FX, asof=ASOF).summary
    assert s["grade"].idxmax() == 3
    assert s.loc[3, "grade"] > 70
    assert s.loc[3, "direction"] == "Up"
    assert s.loc[3, "robustness"] == 1.0
    others = s.drop(index=3)["grade"].abs()
    assert others.median() < 30


def test_downward_season_is_negative():
    s = analyse(seasonal(drift=-3.0, seed=3), RATES, asof=ASOF).summary
    assert s.loc[3, "grade"] < -70
    assert s.loc[3, "direction"] == "Down"


def test_history_factor_no_penalty_from_seven_years():
    p = SeasonParams()
    assert [history_factor(n, p) for n in (10, 7, 6, 5, 4, 1)] == [1.0, 1.0, 0.9, 0.8, 0.6, 0.0]
    full = analyse(seasonal(noise=0.05), FX, asof=ASOF).summary.loc[3]
    seven = analyse(seasonal(start="2018-06-01", noise=0.05), FX, asof=ASOF).summary.loc[3]
    four = analyse(seasonal(start="2021-06-01", noise=0.05), FX, asof=ASOF).summary.loc[3]
    assert (full["n_years"], seven["n_years"], four["n_years"]) == (10, 7, 4)
    assert full["consistency"] == pytest.approx(30) and seven["consistency"] == pytest.approx(30)
    assert four["consistency"] == pytest.approx(30 * 0.6)


def test_too_little_history_is_not_graded():
    s = analyse(seasonal(start="2024-06-01"), FX, asof=ASOF).summary.loc[3]
    assert s["n_years"] == 1 and np.isnan(s["grade"])


def _month_frame(moves, ratio=2.0):
    years = np.arange(2016, 2016 + len(moves))
    return pd.DataFrame({"year": years, "move": moves, "ratio": np.sign(moves) * ratio,
                         "left_ratio": np.nan, "weight": np.where(years > years[-1] - 5, 2.0, 1.0)})


@pytest.mark.parametrize("last3, expected", [
    ([1, 1, 1], 20), ([1, -1, 1], 10), ([1, np.nan, 1], 10), ([1, np.nan, -1], 0), ([-1, -1, -1], -20),
])
def test_recency_points(last3, expected):
    g = _month_frame(np.array([1.0] * 7 + last3, dtype=float))
    assert _grade_month(g, 2025, SeasonParams(), has_bench=False)["recency"] == pytest.approx(expected)


def test_consistency_is_weighted_net_hit_rate():
    g = _month_frame(np.array([-1.0] * 5 + [1.0] * 5))  # old 5 down (w=1), recent 5 up (w=2)
    out = _grade_month(g, 2025, SeasonParams(), has_bench=False)
    assert out["consistency"] == pytest.approx(30 * (10 - 5) / 15)


def test_magnitude_ramp_counts_a_huge_year_once():
    p = SeasonParams()
    g = _month_frame(np.ones(10), ratio=0.4)  # every year up, but a normal-sized move
    g.loc[9, "ratio"] = 8.0                   # one huge year
    out = _grade_month(g, 2025, p, has_bench=False)
    assert out["magnitude"] == pytest.approx(20 * 2 / 15)  # only the huge year scores (weight 2 of 15)


def test_benchmark_strips_out_a_benchmark_driven_season():
    bench_r = returns(seed=1)
    bench = to_price(bench_r)
    follower = to_price(bench_r + np.random.default_rng(9).normal(0, 0.001, len(bench_r)))
    own = seasonal(seed=2)  # seasonal on its own, benchmark irrelevant
    flat_bench = seasonal(month=None, seed=5)

    f = analyse(follower, FX, bench, FX, asof=ASOF).summary.loc[3]
    o = analyse(own, FX, flat_bench, FX, asof=ASOF).summary.loc[3]
    assert f["magnitude"] > 15 and abs(f["benchmark"]) < 10      # its March is the benchmark's (noise only)
    assert f["beta"] == pytest.approx(1.0, abs=0.15)
    assert o["benchmark"] > 20                                    # its March is its own
    assert o["grade"] > f["grade"]


def test_without_benchmark_the_rest_is_rescaled_to_100():
    s = analyse(seasonal(noise=0.05), FX, asof=ASOF).summary.loc[3]
    assert np.isnan(s["benchmark"])
    assert s["grade"] == pytest.approx((s["consistency"] + s["recency"] + s["magnitude"]) * 100 / 70)
    assert s["grade"] == pytest.approx(100)


def test_empty_series():
    s = analyse(pd.Series(dtype=float, index=pd.DatetimeIndex([])), FX, asof=ASOF).summary
    assert len(s) == 12 and s["grade"].isna().all()


# --- config / store / build ----------------------------------------------------------------------

SEAS_YAML = """
store_years: 11
grading: {history_years: 10, weights: {consistency: 30, recency: 20, magnitude: 20, benchmark: 30}}
benchmark_assets:
  - {stem: DXY, name: DXY, ticker: "DXY Curncy", type: FX}
benchmarks:
  by_type: {FX: DXY, RATES: USD_2Y}
  overrides: {USD_2s10s: USD_10Y}
"""


def test_config_benchmarks(universe, config_dir):
    (config_dir / "seasonality.yaml").write_text(SEAS_YAML)
    cfg = load_config(universe, config_dir)
    assert cfg.benchmark_for("USDKRW", universe) == "DXY"
    assert cfg.benchmark_for("USD_10Y", universe) == "USD_2Y"
    assert cfg.benchmark_for("USD_2Y", universe) is None          # its own benchmark
    assert cfg.benchmark_for("USD_2s10s", universe) == "USD_10Y"  # override
    assert "DXY" in season_universe(universe, cfg).assets and "DXY" not in universe.assets


def test_config_rejects_unknown_benchmark(universe, config_dir):
    (config_dir / "seasonality.yaml").write_text(SEAS_YAML.replace("RATES: USD_2Y", "RATES: NOPE"))
    with pytest.raises(SeasonalityConfigError, match="NOPE"):
        load_config(universe, config_dir)


def test_repo_config_is_valid():
    universe = load_universe()
    cfg = load_config(universe)
    assert cfg.benchmark_for("USDKRW", universe) == "DXY"
    assert cfg.benchmark_for("KRW_2s10s", universe) == "USD_2s10s"
    assert cfg.benchmark_for("BRENT", universe) == "SP"
    assert cfg.benchmark_for("SP", universe) is None


class FakeSource:
    def __init__(self):
        self.calls = []
        self.full = {"USDKRW Curncy": seasonal(start="2013-01-01", seed=1, drift=2.0),
                     "USOSFR2 Curncy": seasonal(start="2013-01-01", seed=2, month=None) / 25,
                     "USOSFR10 Curncy": seasonal(start="2013-01-01", seed=3, drift=-2.0) / 25,
                     "DXY Curncy": seasonal(start="2013-01-01", seed=4, month=None)}

    def fetch_daily(self, tickers, field, start, end):
        self.calls.append((tuple(tickers), start, end))
        return {t: s[(s.index >= start) & (s.index <= end)] for t, s in self.full.items() if t in tickers}


def test_refresh_and_build_use_the_separate_store(universe, config_dir, tmp_path):
    (config_dir / "seasonality.yaml").write_text(SEAS_YAML)
    cfg = load_config(universe, config_dir)
    src = FakeSource()
    seas = tmp_path / "seas"
    summary = refresh_store(universe, cfg, data_dir=seas, now=pd.Timestamp("2026-01-15"),
                            source_getter=lambda name: src)
    assert set(summary.index) == {"USDKRW", "USD_2Y", "USD_10Y", "DXY"}
    assert src.calls[0][1] == pd.Timestamp("2015-01-15")  # store_years back
    assert sorted(p.name for p in (seas / "daily").iterdir()) == [
        "DXY.parquet", "USDKRW.parquet", "USD_10Y.parquet", "USD_2Y.parquet"]
    assert not (seas / "30min").exists()

    table, detail = build_seasonality(universe, cfg, data_dir=seas, asof=ASOF)
    assert (seas / "seasonality.parquet").exists() and (seas / "seasonality_years.parquet").exists()
    assert set(table["stem"]) == {"USDKRW", "USD_2Y", "USD_10Y", "USD_2s10s"}  # DXY is not graded
    assert (table.groupby(["stem", "season"]).size().unstack() == pd.Series({"half": 24, "month": 12})).all().all()
    krw = table.query("stem == 'USDKRW' and season == 'month'").set_index("month")
    assert krw.loc[3, "bench"] == "DXY" and krw.loc[3, "grade"] > 50
    assert table.query("stem == 'USD_2Y'")["benchmark"].isna().all()  # own benchmark: no component
    assert (table.query("stem == 'USD_10Y'")["bench"] == "USD_2Y").all()
    assert set(detail["stem"]) == set(table["stem"])


def test_season_paths_start_at_previous_month_close():
    from maia.analytics.seasonality import season_paths

    price = seasonal(start="2020-01-01", end="2026-12-03")
    paths = season_paths(price, FX, 3, asof="2026-12-03")
    assert [p.year for p in paths] == list(range(2020, 2026 + 1))
    p = paths[-1]
    assert p.dates[0] == price[:"2026-02-28"].index[-1] and p.path[0] == 0
    assert p.path[-1] == pytest.approx((price[:"2026-03-31"].iloc[-1] / price[:"2026-02-28"].iloc[-1] - 1) * 100)
    dec = season_paths(price, FX, 12, years=[2024, 2025], asof="2026-12-03")
    assert [(p.year, p.partial) for p in dec] == [(2024, False), (2025, False), (2026, True)]


def test_seasonality_page(universe, config_dir, tmp_path, monkeypatch):
    from maia import settings
    from maia.dashboard import data_access
    from maia.dashboard import seasonality_data as sd

    (config_dir / "seasonality.yaml").write_text(SEAS_YAML)
    seas = tmp_path / "seas"
    monkeypatch.setattr(settings, "SEAS_DATA_DIR", seas)
    monkeypatch.setattr(settings, "CONFIG_DIR", config_dir)
    data_access.universe.cache_clear()
    monkeypatch.setattr(data_access, "universe", lambda: universe)
    cfg = load_config(universe, config_dir)
    src = FakeSource()
    refresh_store(universe, cfg, now=pd.Timestamp("2026-01-15"), source_getter=lambda name: src)
    build_seasonality(universe, cfg, asof=ASOF)

    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import seasonality as page

    assert page.layout() is not None
    assert page._next_month(pd.Timestamp("2026-12-03")) == 1
    rows, status = page.update_table(3, "month", None, "All", 0)
    assert len(rows) == len(universe.stems) and {r["month"] for r in rows} == {3}
    grades = [abs(r["grade"]) for r in rows if r["grade"] is not None]
    assert grades == sorted(grades, reverse=True)  # strongest first
    assert all(r["grade"] < 0 for r in page.update_table(0, "month", None, "Down", 0)[0])
    assert {r["stem"] for r in page.update_table(3, "month", ["FX"], "All", 0)[0]} == {"USDKRW"}
    def show(row, period=None):
        """Select a row, optionally switch the card's season picker, return the detail outputs."""
        options, value, disabled, sel = page.select_row([row])
        return options, value, disabled, page.update_detail(period or value, sel)

    krw = next(r for r in rows if r["stem"] == "USDKRW")
    options, value, disabled, (card, paths, heat, bars) = show(krw)
    assert [o["value"] for o in options] == list(range(1, 13)) and value == 3 and not disabled
    assert len(paths.data) >= 5 and len(heat.data) == 1 and len(bars.data) == 2  # move + ex-benchmark
    assert len(heat.data[0].x) == 12 and "March" in paths.layout.title.text
    *_, (card7, paths7, heat7, _) = show(krw, period=7)  # picker -> July, same asset
    assert "July" in paths7.layout.title.text and heat7.layout.shapes[0].x0 == 5.5
    *_, (_, _, _, bars_own) = show(next(r for r in rows if r["stem"] == "USD_2Y"))
    assert len(bars_own.data) == 1  # own benchmark: no ex-benchmark bars
    assert page.select_row(None) == ([], None, True, None)

    # Half-month toggle: the dropdown lists the 24 half months and the pick carries over
    options, value = page.season_changed("half", 3)
    assert len(options) == 25 and options[5]["label"].startswith("3.1") and value == 5
    assert page.season_changed("month", 6) == (page.MONTH_OPTIONS, 3)  # 3.2 -> March
    assert page.season_changed("half", 0)[1] == 0
    half, status = page.update_table(5, "half", None, "All", 0)  # 3.1
    assert len(half) == len(universe.stems)
    assert {r["label"] for r in half} == {"3.1"} and {r["season"] for r in half} == {"half"}
    assert len(page.update_table(0, "half", None, "All", 0)[0]) == 24 * len(universe.stems)
    krw_h = next(r for r in half if r["stem"] == "USDKRW")
    options_h, value_h, _, (_, paths_h, heat_h, bars_h) = show(krw_h)
    assert len(options_h) == 24 and options_h[0]["label"].startswith("1.1") and value_h == 5
    assert len(heat_h.data[0].x) == 24 and len(paths_h.data) >= 5 and len(bars_h.data) == 2
    *_, (_, paths_h2, _, _) = show(krw_h, period=24)  # picker -> 12.2
    assert "12.2" in paths_h2.layout.title.text
    assert sd.summary() is not None


def test_half_month_labels_and_boundaries():
    from maia.analytics.seasonality import period_label, period_month, season_end, season_start

    assert [period_label("half", p) for p in (1, 2, 3, 24)] == ["1.1", "1.2", "2.1", "12.2"]
    assert [period_label("month", p) for p in (1, 12)] == ["Jan", "Dec"]
    assert period_month("half", 4) == 2
    assert season_start("half", 2026, 3) == pd.Timestamp("2026-01-31")  # 2.1 starts at the Jan month-end
    assert season_end("half", 2026, 3) == pd.Timestamp("2026-02-14")
    assert season_start("half", 2026, 4) == pd.Timestamp("2026-02-14")
    assert season_end("half", 2026, 4) == pd.Timestamp("2026-02-28")
    assert season_start("half", 2026, 1) == pd.Timestamp("2025-12-31")


def test_half_month_windows_use_last_close_before_the_14th():
    idx = pd.bdate_range("2025-12-01", "2026-04-30").as_unit("ns")
    price = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    d = analyse(price, FX, asof="2026-05-15", params=SeasonParams(shifts=()), season="half").detail
    d = d.set_index(["year", "period"])
    # 2.1 = Jan 30 (last bday of Jan) -> Fri Feb 13 (the 14th is a Saturday); 2.2 = Feb 13 -> Feb 27
    assert d.loc[(2026, 3), "move"] == pytest.approx((price["2026-02-13"] / price["2026-01-30"] - 1) * 100)
    assert d.loc[(2026, 4), "move"] == pytest.approx((price["2026-02-27"] / price["2026-02-13"] - 1) * 100)
    full = analyse(price, FX, asof="2026-05-15", params=SeasonParams(shifts=())).detail.set_index(["year", "period"])
    halves = (1 + d.loc[(2026, 3), "move"] / 100) * (1 + d.loc[(2026, 4), "move"] / 100)
    assert (halves - 1) * 100 == pytest.approx(full.loc[(2026, 2), "move"])  # the two halves make the month


def test_half_month_pattern_is_found_in_the_right_half():
    r = returns(month=None, seed=4)
    first_half_march = (r.index.month == 3) & (r.index.day <= 13)
    r[first_half_march] += 0.025 / 9  # ~+2.5% in the first half of March only
    s = analyse(to_price(r), FX, asof=ASOF, season="half").summary
    assert len(s) == 24 and s.loc[5, "label"] == "3.1"
    assert s["grade"].idxmax() == 5 and s.loc[5, "grade"] > 70
    assert abs(s.loc[6, "grade"]) < 40  # 3.2 has no pattern


def test_season_paths_half_month():
    from maia.analytics.seasonality import season_paths

    price = seasonal(start="2020-01-01", end="2026-12-03")
    p = season_paths(price, FX, 4, asof="2026-12-03", season="half")[-1]  # 2.2 of 2026
    assert p.dates[0] == pd.Timestamp("2026-02-13") and p.dates[-1] == pd.Timestamp("2026-02-27")
    dec = season_paths(price, FX, 23, asof="2026-12-03", season="half")  # 12.1 in progress
    assert dec[-1].year == 2026 and dec[-1].partial
