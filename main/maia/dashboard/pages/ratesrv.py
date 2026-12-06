"""RatesRV page (/ratesrv): rich/cheap by point against a fair-value curve, with PCA-weighted flies.

Reads the tables written by `maia ratesrv refresh | build`. Controls: curve, view (Par swaps, or
Forwards bootstrapped from them, e.g. 4y1y), as-of date (default: the latest date) and an optional
older curve to compare. Every chart and the table follow the view. Shows:
* the actual curve vs its fair value (Nelson-Siegel-Svensson by default, set in config/ratesrv.yaml) and
  the residual per point (bp, + = cheap) with its z-score
* a table of every point: rate, fair value, residual, z, 1-week change, 1y residual range, PCA loadings
* the selected point's residual history with ±1σ/±2σ bands and z-score (default: the largest |z|)
* a fly builder: wing / belly / wing, weighted to have no exposure to the rolling PCA's raw PC1 and PC2
  (per unit of belly DV01), with the fly's fair-value dislocation, z-score, PC3 exposure and history
* the PCA (level / slope / curvature) loadings on the as-of date and the factor scores through time
"""

from __future__ import annotations

import logging

import dash
import dash_ag_grid as dag
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, dcc, html

from maia.analytics.flies import MAX_LEVERAGE
from maia.dashboard import data_access, grid, theme
from maia.dashboard import ratesrv_charts as rc
from maia.dashboard import ratesrv_data as rd
from maia.dashboard.charts import empty_figure

logger = logging.getLogger(__name__)

COMPARE_OPTIONS = [{"label": "None", "value": ""}] + [{"label": k, "value": k} for k in rd.COMPARE]
DEFAULT_DV01 = 10_000

Z_STYLE = {"styleConditions": [
    {"condition": "params.value != null && params.value >= 2", "style": {"color": rc.CHEAP, "fontWeight": 700}},
    {"condition": "params.value != null && params.value >= 1 && params.value < 2",
     "style": {"color": rc.CHEAP, "fontWeight": 500}},
    {"condition": "params.value != null && params.value <= -2", "style": {"color": rc.RICH, "fontWeight": 700}},
    {"condition": "params.value != null && params.value <= -1 && params.value > -2",
     "style": {"color": rc.RICH, "fontWeight": 500}},
    {"condition": "params.value != null && params.value > -1 && params.value < 1", "style": {"color": theme.MUTED}},
]}
_NUM = {"type": "rightAligned"}


def column_defs(n_factors: int = 3, model: str = "NSS") -> list[dict]:
    cols = [
        {"field": "tenor", "headerName": "Point", "pinned": "left", "minWidth": 80, "cellStyle": {"fontWeight": 500},
         "comparator": {"function": "(a, b, nA, nB) => nA.data.years - nB.data.years"}},
        {"field": "rate", "headerName": "Rate %", "minWidth": 85, **_NUM, "valueFormatter": grid.fmt(3)},
        {"field": "fair", "headerName": "Fair %", "minWidth": 85, **_NUM, "valueFormatter": grid.fmt(3),
         "headerTooltip": f"{model} fair-value curve"},
        {"field": "resid", "headerName": "Resid bp", "minWidth": 95, **_NUM, "valueFormatter": grid.fmt(1, signed=True),
         "headerTooltip": "Actual − fair, bp. Positive = cheap (rate above fair), negative = rich"},
        {"field": "z", "headerName": "z", "minWidth": 75, **_NUM, "valueFormatter": grid.fmt(2, signed=True),
         "cellStyle": Z_STYLE,
         "headerTooltip": "Residual vs its own history over the z window"},
        {"field": "resid_chg_1w", "headerName": "1W Δ bp", "minWidth": 90, **_NUM,
         "valueFormatter": grid.fmt(1, signed=True), "headerTooltip": "Change in the residual over the last week"},
        {"field": "z_1w", "headerName": "z 1W ago", "minWidth": 90, **_NUM, "valueFormatter": grid.fmt(2, signed=True),
         "cellStyle": Z_STYLE},
        {"field": "resid_lo", "headerName": "1Y low", "minWidth": 80, **_NUM,
         "valueFormatter": grid.fmt(1, signed=True), "headerTooltip": "Lowest residual over the z window"},
        {"field": "resid_hi", "headerName": "1Y high", "minWidth": 80, **_NUM,
         "valueFormatter": grid.fmt(1, signed=True), "headerTooltip": "Highest residual over the z window"},
    ]
    for k in range(1, n_factors + 1):
        cols.append({"field": f"PC{k}", "headerName": f"PC{k}", "minWidth": 75, **_NUM,
                     "valueFormatter": grid.fmt(3, signed=True), "cellStyle": {"color": theme.MUTED},
                     "headerTooltip": f"PCA {('level', 'slope', 'curvature')[k - 1] if k <= 3 else ''} loading "
                                      "on the as-of date"})
    return cols


def _control(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="maia-label"), component], className="maia-control")


def _graph(id_: str, msg: str = "") -> html.Div:
    return html.Div(dcc.Graph(id=id_, figure=empty_figure(msg), config={"displaylogo": False}),
                    className="maia-panel")


def _fly_controls() -> html.Div:
    dd = {"clearable": False, "searchable": False, "style": {"width": 92}}
    return html.Div([
        html.Div("PCA-weighted fly", className="maia-card-title"),
        html.Div("Belly +1, wings sized for zero PC1 and PC2 (rolling PCA, raw eigenvectors)",
                 className="maia-card-sub"),
        html.Div([
            _control("Left wing", dcc.Dropdown(id="rv-fly-left", options=[], **dd)),
            _control("Belly", dcc.Dropdown(id="rv-fly-belly", options=[], **dd)),
            _control("Right wing", dcc.Dropdown(id="rv-fly-right", options=[], **dd)),
        ], className="maia-rv-fly-picks"),
        _control("Belly DV01 ($ per bp)", dcc.Input(id="rv-fly-dv01", type="number", value=DEFAULT_DV01, min=0,
                                                    step=1000, debounce=True, className="maia-rv-dv01")),
        html.Div(id="rv-fly-card", className="maia-rv-fly-card"),
    ], className="maia-panel")


def layout() -> html.Div:
    keys = rd.curve_keys()
    cfg = rd.config()
    return html.Div([
        html.Div([
            _control("Curve", dcc.Dropdown(id="rv-curve", value=keys[0] if keys else None, clearable=False,
                                           options=[{"label": cfg.curves[k].name, "value": k} for k in keys],
                                           style={"width": 200})),
            _control("View", dcc.RadioItems(id="rv-view", options=rd.view_options(), value="par", inline=True,
                                            className="maia-toggle")),
            _control("As of", dcc.DatePickerSingle(id="rv-asof", display_format="DD MMM YYYY",
                                                   first_day_of_week=1, className="maia-rv-date")),
            _control("Compare curve", dcc.RadioItems(id="rv-compare", options=COMPARE_OPTIONS, value="1M",
                                                     inline=True, className="maia-toggle")),
            html.Div(id="rv-status", className="maia-status"),
        ], className="maia-controls maia-panel"),
        html.Div([_graph("rv-curve-fig", "No curve data yet: run `maia ratesrv refresh`"), _graph("rv-resid-fig")],
                 className="maia-rv-row"),
        dag.AgGrid(
            id="rv-grid", columnDefs=column_defs(cfg.pca.n_factors, rd.model_label()), rowData=[],
            getRowId="params.data.tenor", defaultColDef={"sortable": True, "resizable": True},
            dashGridOptions={"rowSelection": "single", "tooltipShowDelay": 300, "rowHeight": 28, "headerHeight": 32,
                             "domLayout": "autoHeight"},
            className="ag-theme-alpine maia-rv-grid", columnSize="responsiveSizeToFit",
            style={"width": "100%", "marginTop": 10},
        ),
        html.Div([_fly_controls(), _graph("rv-fly-fig", "Pick a fly")], className="maia-rv-fly"),
        html.Div([_graph("rv-history-fig", "Select a point"), _graph("rv-loadings-fig")], className="maia-rv-row"),
        html.Div(_graph("rv-scores-fig"), className="maia-rv-full"),
        dcc.Interval(id="rv-interval", interval=60_000),
    ], className="maia-page")


dash.register_page(__name__, path="/ratesrv", name="RatesRV", title="maia · RatesRV", layout=layout)


@callback(
    Output("rv-asof", "min_date_allowed"),
    Output("rv-asof", "max_date_allowed"),
    Output("rv-asof", "date"),
    Input("rv-curve", "value"),
    Input("rv-view", "value"),
    Input("rv-interval", "n_intervals"),
    State("rv-asof", "date"),
    State("rv-asof", "max_date_allowed"),
)
def date_bounds(curve, view, _n, current, old_max):
    """Picker bounds follow the curve's fair-value dates. The date jumps to the latest day on load and
    on a curve change. Switching view, or new data arriving, keeps a date the user picked."""
    dates = rd.dates(curve, view or "par") if curve else pd.DatetimeIndex([])
    if not len(dates):
        return None, None, None
    lo, hi = dates[0].date().isoformat(), dates[-1].date().isoformat()
    try:
        trigger = dash.ctx.triggered_id
    except Exception:  # noqa: BLE001 - called outside a Dash request (tests)
        trigger = None
    keep = (trigger in ("rv-interval", "rv-view") and current and current != old_max
            and lo <= current[:10] <= hi)
    return lo, hi, current if keep else hi


def _status(curve: str, view: str, day: pd.Timestamp, exp_row: pd.Series | None) -> list:
    latest = rd.dates(curve, view)[-1]
    first = [html.Span(f"{rd.model_label()} fair value "), html.B(f"{day:%d %b %Y}"),
             f" · data to {latest:%d %b %Y}" if day != latest else ""]
    params = rd.model(curve, "nss")
    if rd.config().fair_value.model == "nss" and params is not None and day in params.index:
        p = params.loc[day]
        first.append(f" · fit {p['rmse_bp']:.1f}bp, τ {p['tau1']:.1f}y / {p['tau2']:.1f}y")
    n = rd.config().pca.n_factors
    shares = " · ".join(f"{pc} {exp_row[pc]:.1%}" for pc in list(exp_row.index)[:n]) if exp_row is not None else ""
    return [html.Div(first), html.Div(f"PCA {rd.config().pca.window}d window · {shares}" if shares else "")]


@callback(
    Output("rv-curve-fig", "figure"),
    Output("rv-resid-fig", "figure"),
    Output("rv-grid", "rowData"),
    Output("rv-status", "children"),
    Output("rv-loadings-fig", "figure"),
    Output("rv-scores-fig", "figure"),
    Input("rv-curve", "value"),
    Input("rv-view", "value"),
    Input("rv-asof", "date"),
    Input("rv-compare", "value"),
)
def update_main(curve, view, asof, compare):
    view = view or "par"
    if not curve:
        msg = empty_figure("No curves in config/ratesrv.yaml")
        return msg, msg, [], "", msg, msg
    snap = rd.snapshot(curve, asof, view)
    if snap.empty:
        msg = empty_figure("No fair-value results yet: run `maia ratesrv refresh` (or `build`)")
        status = html.Span("No RatesRV data yet: run `maia ratesrv refresh`", className="stale")
        return msg, empty_figure(""), [], status, empty_figure(""), empty_figure("")
    day = snap.attrs["date"]
    spec = rd.config().curves[curve]
    then, then_label = rd.compare_curve(curve, day, compare, view)
    explained = rd.pca(curve, "explained", view)
    exp_row = explained.loc[day] if explained is not None and day in explained.index else None
    scores = rd.pca(curve, "scores", view)
    model = rd.model_label()
    loadings = rc.loadings_figure(snap, exp_row) if exp_row is not None else \
        empty_figure("No PCA on this date (the rolling window starts later)")
    return (rc.curve_figure(snap, spec.name, then, then_label, view, model), rc.residual_figure(snap, model),
            data_access.records(snap), _status(curve, view, day, exp_row), loadings,
            rc.scores_figure(scores, day))


def pick_tenor(selected: list | None, rows: list | None) -> str | None:
    """The selected row's point if it is in the current rows, else the point with the largest |z|."""
    names = {r["tenor"] for r in rows or []}
    if selected and selected[0].get("tenor") in names:
        return selected[0]["tenor"]
    scored = [r for r in rows or [] if r.get("z") is not None]
    return max(scored, key=lambda r: abs(r["z"]))["tenor"] if scored else None


@callback(
    Output("rv-history-fig", "figure"),
    Input("rv-grid", "selectedRows"),
    Input("rv-grid", "rowData"),
    State("rv-curve", "value"),
    State("rv-view", "value"),
    State("rv-asof", "date"),
)
def update_history(selected, rows, curve, view, asof):
    view = view or "par"
    tenor = pick_tenor(selected, rows)
    resid, z = (rd.model(curve, "resid", view), rd.model(curve, "z", view)) if curve else (None, None)
    if not tenor or resid is None or z is None or tenor not in resid:
        return empty_figure("Select a point")
    p = rd.config().pca
    day = rd.on_or_before(resid.index, asof)
    return rc.history_figure(resid[tenor], z[tenor], tenor, p.z_window, p.z_min_obs, day)


# ------------------------------------------------------------------------------------------- fly builder
@callback(
    Output("rv-fly-left", "options"), Output("rv-fly-left", "value"),
    Output("rv-fly-belly", "options"), Output("rv-fly-belly", "value"),
    Output("rv-fly-right", "options"), Output("rv-fly-right", "value"),
    Input("rv-grid", "rowData"),
    State("rv-fly-left", "value"), State("rv-fly-belly", "value"), State("rv-fly-right", "value"),
)
def fly_points(rows, left, belly, right):
    """The fly pickers list the view's points. A pick that still exists is kept; otherwise the default is
    the neighbours of the point with the largest |z|."""
    names = [r["tenor"] for r in rows or []]
    opts = [{"label": n, "value": n} for n in names]
    if {left, belly, right} <= set(names) and len({left, belly, right}) == 3:
        return opts, left, opts, belly, opts, right
    d = rd.default_fly(rows or [])
    if d is None:
        return opts, None, opts, None, opts, None
    return opts, d[0], opts, d[1], opts, d[2]


def _legs(names: tuple[str, str, str], weights: tuple[float, float, float], value: float, dv01: float) -> list:
    """Trade ticket: the side and DV01 of each leg to fade the dislocation (receive the cheap belly if
    value > 0, pay it if value < 0)."""
    fade = 1 if value > 0 else -1
    rows = []
    for name, w in zip(names, weights, strict=True):
        side = "Receive" if w * fade > 0 else "Pay"
        rows.append(html.Div([html.Span(f"{side} {name}"), html.Span(f"${abs(w) * dv01:,.0f}/bp")],
                             className="maia-card-row"))
    return rows


def fly_card(s: pd.DataFrame, day: pd.Timestamp | None, names: tuple[str, str, str], dv01: float) -> list:
    if s.empty or day is None or day not in s.index or not np.isfinite(s.at[day, "value"]):
        return [html.Div("No PCA hedge ratios for these points on this date", className="maia-card-sub")]
    r = s.loc[day]
    v, z = float(r["value"]), r["z"]
    zs = "–" if not np.isfinite(z) else f"{z:+.2f}"
    rich_cheap = "belly cheap vs wings" if v > 0 else "belly rich vs wings"
    out = [
        html.Div(f"{v:+.2f} bp", className="maia-card-total", style=rc_style(z)),
        html.Div(f"Fly dislocation on {day:%d %b %Y} · z {zs} · {rich_cheap}", className="maia-card-sub"),
        html.Div("To fade it:", className="maia-card-sub", style={"marginBottom": 2}),
        *_legs(names, (r["w_left"], 1.0, r["w_right"]), v, dv01 or 0),
        html.Div([html.Span("Weights (left : belly : right)"),
                  html.Span(f"{r['w_left']:+.2f} : +1 : {r['w_right']:+.2f}")], className="maia-card-row"),
        html.Div([html.Span("PC3 exposure per unit belly"), html.Span(f"{r['pc3']:+.3f}")], className="maia-card-row"),
    ]
    if r["leverage"] > MAX_LEVERAGE:
        out.append(html.Div(f"Wings barely hedge each other (leverage {r['leverage']:.0f}x): pick wider wings",
                            className="maia-card-sub", style={"color": "#E65100", "marginTop": 6}))
    return out


def rc_style(z) -> dict:
    if z is None or not np.isfinite(z) or abs(z) < 1:
        return {"color": theme.FONT_COLOR}
    return {"color": rc.CHEAP if z > 0 else rc.RICH}


@callback(
    Output("rv-fly-card", "children"),
    Output("rv-fly-fig", "figure"),
    Input("rv-fly-left", "value"), Input("rv-fly-belly", "value"), Input("rv-fly-right", "value"),
    Input("rv-fly-dv01", "value"), Input("rv-asof", "date"),
    State("rv-curve", "value"), State("rv-view", "value"),
)
def update_fly(left, belly, right, dv01, asof, curve, view):
    view = view or "par"
    if not curve or not left or not belly or not right:
        return [], empty_figure("Pick a fly")
    if len({left, belly, right}) < 3:
        return [html.Div("Pick three different points", className="maia-card-sub")], empty_figure("Pick a fly")
    s = rd.fly(curve, view, left, belly, right)
    day = rd.on_or_before(s.index, asof) if not s.empty else None
    label = f"{left} / {belly} / {right}"
    return (fly_card(s, day, (left, belly, right), float(dv01 or 0)),
            rc.fly_figure(s, label, rd.config().pca.z_window, day))
