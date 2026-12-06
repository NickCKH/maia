import pandas as pd
import plotly.graph_objects as go
import pytest

from maia.ratesrv.config import load_config

from test_curve_pca import sim_panel

RV_YAML = """
store_years: 5
pca: {window: 120, n_factors: 3, z_window: 60, z_min_obs: 20}
forwards: {enabled: true, grid: nodes}
curves:
  USD_SOFR:
    name: USD SOFR OIS
    type: RATES
    tenors: {1Y: A, 2Y: B, 3Y: C, 5Y: D, 7Y: E, 10Y: F, 20Y: G, 30Y: H}
"""
FWDS = ["1y1y", "2y1y", "3y2y", "5y2y", "7y3y", "10y10y", "20y10y"]


def _env(universe, config_dir, data_dir, monkeypatch):
    from maia import settings
    from maia.dashboard import data_access
    from maia.dashboard import ratesrv_data as rd

    (config_dir / "ratesrv.yaml").write_text(RV_YAML)
    cfg = load_config(universe, config_dir)
    monkeypatch.setattr(settings, "RATESRV_DATA_DIR", data_dir)
    monkeypatch.setattr(data_access, "universe", lambda: universe)
    monkeypatch.setattr(rd, "config", lambda: cfg)
    return cfg


@pytest.fixture
def rv_env(universe, config_dir, tmp_path, monkeypatch):
    from maia.analytics.forwards import forward_panel
    from maia.data import store
    from maia.ratesrv.data import panel_path
    from maia.ratesrv.pca import build_pca

    cfg = _env(universe, config_dir, tmp_path / "ratesrv", monkeypatch)
    panel = sim_panel()
    panel.loc[panel.index[-1], "5Y"] += 0.06  # 5Y cheapens 6bp on the last day
    store.write_frame_atomic(panel, panel_path("USD_SOFR"))
    fwd = forward_panel(panel, cfg.curves["USD_SOFR"].years, cfg.forward_pairs("USD_SOFR"))
    store.write_frame_atomic(fwd, panel_path("USD_SOFR", view="fwd"))
    built = build_pca(cfg)
    assert set(built) == {("USD_SOFR", "par"), ("USD_SOFR", "fwd")}
    return panel


def test_snapshot_and_compare(rv_env):
    from maia.dashboard import ratesrv_data as rd

    snap = rd.snapshot("USD_SOFR", None)
    assert snap.attrs["date"] == rv_env.index[-1]
    assert list(snap["tenor"]) == list(rv_env.columns)
    top = snap.loc[snap["z"].abs().idxmax()]
    assert top["tenor"] == "5Y" and top["resid"] > 3 and top["z"] > 2
    assert {"PC1", "PC2", "PC3", "resid_chg_1w", "resid_lo", "resid_hi"} <= set(snap.columns)
    # a date between PCA days resolves to the previous one; a date before the first PCA day gives nothing
    mid = rd.pca_dates("USD_SOFR")[50]
    assert rd.snapshot("USD_SOFR", mid + pd.Timedelta(hours=12)).attrs["date"] == mid
    assert rd.snapshot("USD_SOFR", "2000-01-01").empty
    then, label = rd.compare_curve("USD_SOFR", snap.attrs["date"], "1M")
    assert then is not None and label.startswith("1M ago")
    assert rd.compare_curve("USD_SOFR", snap.attrs["date"], "")[0] is None


def test_forward_view_snapshot(rv_env):
    """The 5Y par kink is magnified in the forward ending at 5Y (3y2y cheap). The forward starting at 5Y
    moves the other way, but on a 7-point grid the PCA absorbs much of that into curvature."""
    from maia.dashboard import ratesrv_data as rd

    assert [o["value"] for o in rd.view_options()] == ["par", "fwd"]
    snap = rd.snapshot("USD_SOFR", None, "fwd").set_index("tenor")
    assert list(snap.index) == FWDS
    assert snap["years"].tolist() == [1, 2, 3, 5, 7, 10, 20]  # x = forward start
    assert snap.loc["3y2y", "resid"] > 3 and snap.loc["5y2y", "resid"] < 0
    assert abs(snap.loc["3y2y", "resid"]) > abs(rd.snapshot("USD_SOFR", None).set_index("tenor").loc["5Y", "resid"])
    then, _ = rd.compare_curve("USD_SOFR", snap.attrs["date"], "1M", "fwd")
    assert list(then.index) == FWDS


def test_page_callbacks(rv_env):
    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import ratesrv as page

    assert page.layout() is not None
    lo, hi, date = page.date_bounds("USD_SOFR", "par", None, None, None)
    assert date == hi == rv_env.index[-1].date().isoformat() and lo < hi

    curve, resid, rows, status, loads, scores = page.update_main("USD_SOFR", "par", date, "1M")
    assert len(rows) == 8 and all(isinstance(f, go.Figure) for f in (curve, resid, loads, scores))
    assert len(curve.data) == 3  # 1M-ago curve, fair, actual
    assert len(page.update_main("USD_SOFR", "par", date, "")[0].data) == 2

    assert page.pick_tenor(None, rows) == "5Y"
    assert page.pick_tenor([{"tenor": "2Y"}], rows) == "2Y"
    hist = page.update_history(None, rows, "USD_SOFR", "par", date)
    assert "5Y" in hist.layout.title.text
    assert page.update_history([{"tenor": "10Y"}], rows, "USD_SOFR", "par", date).layout.title.text.startswith("10Y")

    # Forwards view: same callbacks, forward points; a par selection that is not a forward falls back
    curve, _, frows, _, _, _ = page.update_main("USD_SOFR", "fwd", date, "1M")
    assert [r["tenor"] for r in frows] == FWDS
    assert "forwards" in curve.layout.title.text and curve.layout.yaxis.title.text == "Forward rate (%)"
    assert page.pick_tenor([{"tenor": "10Y"}], frows) == page.pick_tenor(None, frows)  # falls back to max |z|
    assert page.update_history([{"tenor": "7y3y"}], frows, "USD_SOFR", "fwd", date).layout.title.text.startswith("7y3y")


def test_page_without_data(universe, config_dir, tmp_path, monkeypatch):
    _env(universe, config_dir, tmp_path / "empty", monkeypatch)
    from maia.dashboard.app import create_app

    create_app()
    from maia.dashboard.pages import ratesrv as page

    assert page.date_bounds("USD_SOFR", "fwd", None, None, None) == (None, None, None)
    _, _, rows, status, _, _ = page.update_main("USD_SOFR", "fwd", None, "1M")
    assert rows == [] and "maia ratesrv refresh" in str(status)
    assert page.update_history(None, [], "USD_SOFR", "fwd", None).layout.annotations[0].text == "Select a tenor"
