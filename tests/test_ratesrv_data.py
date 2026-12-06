import numpy as np
import pandas as pd
import pytest

from maia.data import store
from maia.ratesrv.config import PanelParams, RatesRVConfigError, load_config, parse_tenor, rv_universe
from maia.ratesrv.data import (
    build_curves,
    clean_panel,
    clean_spikes,
    events_path,
    load_raw,
    panel_path,
    qc_events,
    qc_path,
    read_panel,
    realtime_filter,
    refresh_store,
    replace_prints,
)

# Deliberately out of maturity order: the panel must sort it.
RV_YAML = """
store_years: 5
panel: {max_fill_days: 3, min_print_share: 0.5, jump_bp: 25, spike_bp: 8}
curves:
  USD_SOFR:
    name: USD SOFR OIS
    type: RATES
    tenors:
      10Y: USOSFR10 Curncy
      2Y: USOSFR2 Curncy
      6M: USOSFRF Curncy
      5Y: USOSFR5 Curncy
      30Y: USOSFR30 Curncy
"""
LABELS = ["6M", "2Y", "5Y", "10Y", "30Y"]
TICKERS = {"6M": "USOSFRF Curncy", "2Y": "USOSFR2 Curncy", "5Y": "USOSFR5 Curncy",
           "10Y": "USOSFR10 Curncy", "30Y": "USOSFR30 Curncy"}


def curve_history(n=600, start="2023-01-02", seed=0) -> pd.DataFrame:
    """Level + slope random walks on a SOFR-like base curve, in percent."""
    rng = np.random.default_rng(seed)
    years = np.array([0.5, 2, 5, 10, 30])
    base = np.array([4.30, 3.90, 3.70, 3.80, 3.95])
    slope = np.log(years) / np.log(30)
    lvl = np.cumsum(rng.normal(0, 0.05, n))
    slp = np.cumsum(rng.normal(0, 0.02, n))
    rates = base + lvl[:, None] + np.outer(slp, slope) + rng.normal(0, 0.005, (n, 5))
    idx = pd.date_range(start, periods=n, freq="B").as_unit("ns")
    return pd.DataFrame(rates, index=idx, columns=LABELS)


@pytest.fixture
def rv_cfg(config_dir, universe):
    (config_dir / "ratesrv.yaml").write_text(RV_YAML)
    return load_config(universe, config_dir)


class FakeSource:
    def __init__(self, hist: pd.DataFrame):
        self.calls = []
        self.full = {TICKERS[c]: hist[c] for c in hist.columns}

    def fetch_daily(self, tickers, field, start, end):
        self.calls.append((tuple(tickers), start, end))
        return {t: s[(s.index >= start) & (s.index <= end)] for t, s in self.full.items() if t in tickers}


# --------------------------------------------------------------------------------------------- config
def test_parse_tenor():
    assert parse_tenor("6M") == 0.5
    assert parse_tenor("10y") == 10.0
    for bad in ("10", "1W", "0Y", "Y5"):
        with pytest.raises(ValueError):
            parse_tenor(bad)


def test_config_sorts_tenors_and_names_stems(rv_cfg):
    c = rv_cfg.curves["USD_SOFR"]
    assert c.labels == LABELS
    assert c.years == [0.5, 2.0, 5.0, 10.0, 30.0]
    assert c.stems[0] == "USD_SOFR_6M"
    assert rv_cfg.store_years == 5 and rv_cfg.panel.max_fill_days == 3


def test_config_errors_are_collected(config_dir, universe):
    (config_dir / "ratesrv.yaml").write_text("""
panel: {max_fill_days: -1, colour: red}
curves:
  BAD:
    type: NOPE
    tenors: {12M: A Curncy, 1Y: B Curncy, 10: C Curncy, 2Y: ""}
""")
    with pytest.raises(RatesRVConfigError) as exc:
        load_config(universe, config_dir)
    msg = str(exc.value)
    for part in ("unknown setting 'colour'", "max_fill_days", "unknown type 'NOPE'", "same maturity",
                 "must look like", "has no ticker", "at least 4 tenors"):
        assert part in msg


def test_missing_config_means_no_curves(config_dir, universe):
    assert load_config(universe, config_dir).curves == {}


def test_rv_universe_holds_only_curve_tenors(rv_cfg, universe):
    ru = rv_universe(universe, rv_cfg)
    assert list(ru.assets) == ["USD_SOFR_6M", "USD_SOFR_2Y", "USD_SOFR_5Y", "USD_SOFR_10Y", "USD_SOFR_30Y"]
    assert ru.assets["USD_SOFR_10Y"].ticker == "USOSFR10 Curncy"


# --------------------------------------------------------------------------------------------- store
def test_refresh_store_pulls_curve_tenors_into_own_store(rv_cfg, universe, tmp_path):
    src = FakeSource(curve_history())
    rv = tmp_path / "ratesrv"
    now = pd.Timestamp("2025-03-14")
    summary = refresh_store(universe, rv_cfg, data_dir=rv, now=now, source_getter=lambda _: src)
    assert (summary["status"] == "updated").all()
    assert src.calls[0][1] == now - pd.DateOffset(years=5)
    assert sorted(p.name for p in (rv / "daily").iterdir()) == sorted(f"USD_SOFR_{t}.parquet" for t in LABELS)
    # second run only asks for what is new
    refresh_store(universe, rv_cfg, data_dir=rv, now=now, source_getter=lambda _: src)
    assert src.calls[-1][1] == store.read_series("USD_SOFR_2Y", "daily", rv).index.max()


# --------------------------------------------------------------------------------------------- panel
def test_clean_panel_rules():
    raw = curve_history(n=60)
    raw.loc[raw.index[:10], "30Y"] = np.nan          # 30Y starts late -> sets the panel start
    raw.loc[raw.index[20:22], "5Y"] = np.nan         # 2-day gap -> filled
    raw.loc[raw.index[30:35], "10Y"] = np.nan        # 5-day gap -> not filled, days dropped
    raw.loc[raw.index[40], ["6M", "2Y", "5Y", "10Y"]] = np.nan  # only 30Y printed -> not a trading day
    panel, qc, info = clean_panel(raw, PanelParams(max_fill_days=3))

    assert info["start"] == raw.index[10] and info["binding_tenor"] == "30Y"
    assert raw.index[40] not in panel.index and info["non_trading_days_dropped"] == 1
    assert panel.loc[raw.index[21], "5Y"] == raw.loc[raw.index[19], "5Y"]  # carried forward
    assert not panel.index.isin(raw.index[30:35]).any()                    # long gap: dropped in full
    assert info["incomplete_days_dropped"] == 5
    assert qc.loc["5Y", "filled_days"] == 2 and qc.loc["10Y", "dropped_days"] == 5
    assert qc["binding_start"].sum() == 1 and qc.loc["30Y", "binding_start"]
    assert panel.notna().all().all() and len(panel) == 60 - 10 - 5 - 1


def test_clean_panel_without_data():
    raw = pd.DataFrame({c: pd.Series(dtype=float) for c in LABELS})
    panel, _, info = clean_panel(raw, PanelParams())
    assert panel.empty and info["rows"] == 0 and info["missing_tenors"] == LABELS


def test_qc_events_flags_bad_print_and_jump():
    panel = curve_history(n=50, seed=3)
    bad = panel.index[20]
    panel.loc[bad, "5Y"] += 0.15                     # one-day 15bp bad print in the 5Y only
    panel.loc[panel.index[30]:, :] += 0.40           # 40bp parallel jump on day 30
    ev = qc_events(panel, PanelParams(jump_bp=25, spike_bp=8))
    spikes = ev[ev["kind"] == "spike"]
    assert list(zip(spikes["date"], spikes["tenor"], strict=True)) == [(bad, "5Y")]
    jumps = ev[ev["kind"] == "jump"]
    assert set(jumps.loc[jumps["date"] == panel.index[30], "tenor"]) == set(LABELS)  # a jump, not a spike


def test_build_curves_end_to_end(rv_cfg, universe, tmp_path):
    rv = tmp_path / "ratesrv"
    hist = curve_history()
    bad_day = hist.index[100]
    hist.loc[bad_day, "5Y"] += 0.15  # one-day 15bp bad print
    refresh_store(universe, rv_cfg, data_dir=rv, now=pd.Timestamp("2025-03-14"),
                  source_getter=lambda _: FakeSource(hist))
    res = build_curves(rv_cfg, data_dir=rv)["USD_SOFR"]
    for p in (panel_path("USD_SOFR", rv), panel_path("USD_SOFR", rv, "raw"), qc_path("USD_SOFR", rv),
              events_path("USD_SOFR", rv)):
        assert p.exists()
    raw, display = read_panel("USD_SOFR", rv, "raw"), read_panel("USD_SOFR", rv)
    assert list(display.columns) == LABELS
    pd.testing.assert_frame_equal(raw, res.panel, check_freq=False)
    pd.testing.assert_frame_equal(load_raw(rv_cfg.curves["USD_SOFR"], rv).dropna(), raw, check_freq=False)
    # the display panel differs from the raw one only in the bad print, which is pulled back in line
    diff = (display - raw).abs() > 1e-12
    assert diff.to_numpy().sum() == 1 and diff.at[bad_day, "5Y"]
    assert abs(display.at[bad_day, "5Y"] - (raw.at[bad_day, "5Y"] - 0.15)) < 0.02
    assert read_panel("NOPE", rv).empty


def test_clean_spikes_moves_the_print_with_its_neighbours():
    panel = curve_history(n=60, seed=2)
    day = panel.index[20]
    prev = panel.index[19]
    panel.loc[day, "5Y"] += 0.15
    events = qc_events(panel, PanelParams())
    clean, n = clean_spikes(panel, events)
    assert n == 1
    nb_move = ((panel.at[day, "2Y"] - panel.at[prev, "2Y"]) + (panel.at[day, "10Y"] - panel.at[prev, "10Y"])) / 2
    assert clean.at[day, "5Y"] == pytest.approx(panel.at[prev, "5Y"] + nb_move)
    unchanged = clean.drop(index=day)
    pd.testing.assert_frame_equal(unchanged, panel.drop(index=day))
    # neighbours that are themselves bad are skipped: 5Y and 10Y bad -> both use 2Y and 30Y
    clean2, n2 = replace_prints(panel, [(day, "5Y"), (day, "10Y")])
    m2 = panel.at[day, "2Y"] - panel.at[prev, "2Y"]
    m30 = panel.at[day, "30Y"] - panel.at[prev, "30Y"]
    assert n2 == 2 and clean2.at[day, "10Y"] == pytest.approx(panel.at[prev, "10Y"] + (m2 + m30) / 2)
    assert clean_spikes(panel, events.iloc[0:0])[1] == 0


def test_realtime_filter():
    params = PanelParams(spike_bp=8)
    panel = curve_history(n=60, seed=4)
    filt, mask = realtime_filter(panel, params)
    assert not mask.to_numpy().any()  # ordinary noise is never touched
    pd.testing.assert_frame_equal(filt, panel)

    bad, jump = panel.index[20], panel.index[40]
    panel.loc[bad, "5Y"] += 0.15                     # bad print: reverts the next day
    panel.loc[jump:, "10Y"] += 0.15                  # genuine move: stays
    filt, mask = realtime_filter(panel, params)
    assert mask.at[bad, "5Y"] and abs(filt.at[bad, "5Y"] - (panel.at[bad, "5Y"] - 0.15)) < 0.02
    assert not mask.loc[panel.index[21]].any()       # the next day is clean again
    assert mask.at[jump, "10Y"]                      # day 1 of the real move: held back ...
    after = panel.index[41]
    assert not mask.at[after, "10Y"] and filt.at[after, "10Y"] == panel.at[after, "10Y"]  # ... then accepted
    # no look-ahead: changing the future does not change the filtered past
    future = panel.copy()
    future.loc[panel.index[45]:] += 0.5
    f2, m2 = realtime_filter(future, params)
    pd.testing.assert_frame_equal(f2.loc[:panel.index[44]], filt.loc[:panel.index[44]])


def test_cli_build(config_dir, tmp_path, monkeypatch, capsys):
    from maia import cli, settings

    (config_dir / "ratesrv.yaml").write_text(RV_YAML)
    monkeypatch.setattr(settings, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(settings, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(cli, "setup_logging", lambda name: None)  # no global handlers on a temp dir
    assert cli.main(["ratesrv", "build", "--data-dir", str(tmp_path / "rv")]) == 0
    assert "USD_SOFR" in capsys.readouterr().out
    assert cli.main(["ratesrv", "build", "--curves", "EUR_ESTR", "--data-dir", str(tmp_path / "rv")]) == 2
