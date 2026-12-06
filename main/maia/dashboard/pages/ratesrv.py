"""RatesRV page (/ratesrv): PCA rich/cheap by point for each configured swap curve.

Reads the tables written by `maia ratesrv refresh | build`. Controls: curve, view (Par swaps, or
Forwards bootstrapped from them, e.g. 4y1y), as-of date (default: the latest PCA date) and an optional
older curve to compare. Every chart and the table follow the view. Shows:
* the actual curve vs its 3-PC fair value, and the residual per tenor (bp, + = cheap) with its z-score
* a table of every tenor: rate, fair value, residual, z, 1-week change, 1y residual range, loadings
* the selected tenor's point-in-time residual history with ±1σ/±2σ bands and z-score (default: the
  tenor with the largest |z|)
* the PCA loadings on the as-of date and the factor scores through time
"""

from __future__ import annotations

import logging

import dash
import dash_ag_grid as dag
import pandas as pd
from dash import Input, Output, State, callback, dcc, html

from maia.dashboard import data_access, grid, theme
from maia.dashboard import ratesrv_charts as rc
from maia.dashboard import ratesrv_data as rd
from maia.dashboard.charts import empty_figure

logger = logging.getLogger(__name__)

COMPARE_OPTIONS = [{"label": "None", "value": ""}] + [{"label": k, "value": k} for k in rd.COMPARE]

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


def column_defs(n_factors: int = 3) -> list[dict]:
    cols = [
        {"field": "tenor", "headerName": "Point", "pinned": "left", "minWidth": 80, "cellStyle": {"fontWeight": 500},
         "comparator": {"function": "(a, b, nA, nB) => nA.data.years - nB.data.years"}},
        {"field": "rate", "headerName": "Rate %", "minWidth": 85, **_NUM, "valueFormatter": grid.fmt(3)},
        {"field": "fair", "headerName": "Fair %", "minWidth": 85, **_NUM, "valueFormatter": grid.fmt(3),
         "headerTooltip": "Curve rebuilt from the first 3 PCs of the rolling window"},
        {"field": "resid", "headerName": "Resid bp", "minWidth": 95, **_NUM, "valueFormatter": grid.fmt(1, signed=True),
         "headerTooltip": "Actual − fair, bp. Positive = cheap (rate above fair), negative = rich"},
        {"field": "z", "headerName": "z", "minWidth": 75, **_NUM, "valueFormatter": grid.fmt(2, signed=True),
         "cellStyle": Z_STYLE,
         "headerTooltip": "Residual vs its own point-in-time history over the z window"},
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
                     "headerTooltip": f"PC{k} loading on the as-of date"})
    return cols


def _control(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="maia-label"), component], className="maia-control")


def _graph(id_: str, msg: str = "") -> html.Div:
    return html.Div(dcc.Graph(id=id_, figure=empty_figure(msg), config={"displaylogo": False}),
                    className="maia-panel")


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
            id="rv-grid", columnDefs=column_defs(cfg.pca.n_factors), rowData=[], getRowId="params.data.tenor",
            defaultColDef={"sortable": True, "resizable": True},
            dashGridOptions={"rowSelection": "single", "tooltipShowDelay": 300, "rowHeight": 28, "headerHeight": 32,
                             "domLayout": "autoHeight"},
            className="ag-theme-alpine maia-rv-grid", columnSize="responsiveSizeToFit",
            style={"width": "100%", "marginTop": 10},
        ),
        html.Div([_graph("rv-history-fig", "Select a tenor"), _graph("rv-loadings-fig")], className="maia-rv-row"),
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
    """Picker bounds follow the curve's PCA dates. The date jumps to the latest day on load and on a
    curve change. Switching view, or new data arriving, keeps a date the user picked."""
    dates = rd.pca_dates(curve, view or "par") if curve else pd.DatetimeIndex([])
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
        msg = empty_figure("No PCA results yet: run `maia ratesrv refresh` (or `build`)")
        status = html.Span("No RatesRV data yet: run `maia ratesrv refresh`", className="stale")
        return msg, empty_figure(""), [], status, empty_figure(""), empty_figure("")
    day = snap.attrs["date"]
    spec = rd.config().curves[curve]
    then, then_label = rd.compare_curve(curve, day, compare, view)
    explained = rd.pca(curve, "explained", view)
    exp_row = explained.loc[day] if explained is not None and day in explained.index else None
    scores = rd.pca(curve, "scores", view)
    n = rd.config().pca.n_factors
    shares = " · ".join(f"{pc} {exp_row[pc]:.1%}" for pc in list(exp_row.index)[:n]) if exp_row is not None else ""
    latest = rd.pca_dates(curve, view)[-1]
    status = [html.Div(["PCA ", html.B(f"{day:%d %b %Y}"), f" · data to {latest:%d %b %Y}" if day != latest else ""]),
              html.Div(f"{rd.config().pca.window}d window · {shares}")]
    return (rc.curve_figure(snap, spec.name, then, then_label, view), rc.residual_figure(snap),
            data_access.records(snap), status, rc.loadings_figure(snap, exp_row), rc.scores_figure(scores, day))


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
    resid, z = (rd.pca(curve, "resid", view), rd.pca(curve, "z", view)) if curve else (None, None)
    if not tenor or resid is None or z is None or tenor not in resid:
        return empty_figure("Select a tenor")
    p = rd.config().pca
    day = rd.on_or_before(resid.index, asof)
    logger.debug("RatesRV history: %s %s", curve, tenor)
    return rc.history_figure(resid[tenor], z[tenor], tenor, p.z_window, p.z_min_obs, day)
