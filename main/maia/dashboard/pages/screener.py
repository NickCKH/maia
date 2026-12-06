"""Screener page: filters, one row per asset (sorted by momentum grade), detail card + chart.

All filters compose and are applied in `update_table`; the free-text search is AG Grid's quick
filter (client side). Selection is keyed on the asset stem (getRowId), so it survives re-sorts and
the periodic reload.
"""

from __future__ import annotations

import logging
from urllib.parse import urlencode

import dash
import dash_ag_grid as dag
import pandas as pd
from dash import Input, Output, State, callback, clientside_callback, ctx, dcc, html

from maia import settings
from maia.analytics.seasonality import current_half, next_period, period_label
from maia.dashboard import charts, grid, refresh_job, seasonality_charts, seasonality_data, theme, timeslider
from maia.dashboard import data_access as data
from maia.signals.build import as_bound, slice_series
from maia.signals.registry import columns

logger = logging.getLogger(__name__)


def universe():
    return data.universe()



TIMEFRAMES = {"1d": "daily", "30m": "30min"}

# Display order of signal columns (after Asset / Ticker / Type). Visible registry columns not
# listed here are appended at the end, so a new signal still shows up without editing this.
COLUMN_ORDER = ["last", "grade", "trend", "cross", "gradient", "periods_since_cross", "flag", "curr_move", "prec_move",
                "chg_1d", "chg_1w", "chg_1m", "z_6m", "z_1y"]

_MOVE_FMT = grid.MOVE_FMT["function"]  # shared with the analytics tables

# Text columns (Cross, Flag): green for bull, red for bear, bold when strong, grey for None
TEXT_STYLES = [
    {"condition": "params.value === 'Strong Bull'", "style": {"color": "#1B5E20", "fontWeight": 700}},
    {"condition": "['Weak Bull', 'Bull', 'Bull ⚠'].includes(params.value)", "style": {"color": theme.UP}},
    {"condition": "params.value === 'Strong Bear'", "style": {"color": "#B71C1C", "fontWeight": 700}},
    {"condition": "['Weak Bear', 'Bear', 'Bear ⚠'].includes(params.value)", "style": {"color": theme.DOWN}},
    {"condition": "params.value === 'None'", "style": {"color": theme.MUTED}},
]
_SIGNED_COLOURS = grid.SIGNED_COLOURS["styleConditions"]


def column_defs() -> list[dict]:
    """Column definitions. Built per page load, so the seasonality headers follow today's date."""
    defs: list[dict] = [
        {"field": "name", "headerName": "Asset", "pinned": "left", "width": 130,
         "cellStyle": {"fontWeight": 500}},
        {"field": "ticker", "headerName": "Ticker", "width": 140, "cellStyle": {"color": theme.MUTED}},
        {"field": "type_label", "headerName": "Type", "width": 95},
    ]
    signal_cols = [c for c in columns() if not c.hidden]
    rank = {f: i for i, f in enumerate(COLUMN_ORDER)}
    signal_cols.sort(key=lambda c: rank.get(c.field, len(rank)))  # unlisted columns go last
    for c in signal_cols:
        d: dict = {"field": c.field, "headerName": c.header, "headerTooltip": c.tooltip,
                   "type": "rightAligned", "width": 100, "filter": "agNumberColumnFilter"}
        if c.kind == "price":
            d["valueFormatter"] = {"function": f"params.value == null ? '' : "
                                               f"d3.format(',.{c.decimals}f')(params.value)"}
        elif c.kind == "move":
            d["valueFormatter"] = {"function": _MOVE_FMT}
            d["cellStyle"] = {"styleConditions": _SIGNED_COLOURS}
        elif c.kind == "z":
            d["valueFormatter"] = {"function": "params.value == null ? '' : d3.format('+.2f')(params.value)"}
            d["cellStyle"] = {"styleConditions": [
                {"condition": "Math.abs(params.value) >= 2", "style": {"fontWeight": 700}}]}
        elif c.kind == "angle":
            d["valueFormatter"] = {"function": f"params.value == null ? '' : "
                                               f"d3.format('+.{c.decimals}f')(params.value) + '°'"}
            d["cellStyle"] = {"styleConditions": _SIGNED_COLOURS}
        elif c.kind == "num":
            d["valueFormatter"] = {"function": f"params.value == null ? '' : "
                                               f"d3.format('.{c.decimals}f')(params.value)"}
        elif c.kind == "int":
            d["valueFormatter"] = {"function": "params.value == null ? '' : d3.format('d')(params.value)"}
            d["width"] = 95
        elif c.kind == "grade":
            d["valueFormatter"] = {"function": "params.value == null ? '' : d3.format('.0f')(params.value)"}
            d["cellStyle"] = {"styleConditions": theme.grade_style_conditions()}
            d["sort"] = "desc"
            d["width"] = 85
        elif c.kind == "text":
            d.pop("type")
            d["filter"] = "agTextColumnFilter"
            d["width"] = 80
            d["cellStyle"] = {"styleConditions": TEXT_STYLES}
            if c.field == "flag":
                d["width"] = 105
                d["tooltipField"] = "flag_detail"  # hover: crosses and swing arrows behind the label
            elif c.field == "trend":
                d["tooltipField"] = "trend_note"   # hover: the latest cross and whether it is confirmed
        defs.append(d)
    # Seasonality grades for the current and next half month, right after 1M
    after = next((i + 1 for i, d in enumerate(defs) if d["field"] == SEASONALITY_AFTER), len(defs))
    defs[after:after] = seasonality_defs()
    for d in defs:
        d["minWidth"] = max(_header_min_width(d["headerName"]), _CONTENT_MIN_WIDTH.get(d["field"], 0))
    return defs


# Two seasonality columns (from `maia seasonality build`), placed after SEASONALITY_AFTER. Their
# headers follow today's date: the half month we're in (e.g. 12.1 on Dec 1-14) and the next one (12.2).
SEASONALITY_AFTER = "chg_1m"
SEASONALITY_FIELDS = ("seas_cur", "seas_next")


def seasonality_periods(today: pd.Timestamp | None = None) -> dict[str, int]:
    """{field: half-month period} for the current and next half month."""
    cur = current_half(today)
    return {"seas_cur": cur, "seas_next": next_period("half", cur)}


def seasonality_defs(today: pd.Timestamp | None = None) -> list[dict]:
    defs = []
    for field, period in seasonality_periods(today).items():
        label = period_label("half", period)
        which = "this" if field == "seas_cur" else "next"
        defs.append({
            "field": field, "headerName": label, "type": "rightAligned", "width": 80,
            "filter": "agNumberColumnFilter", "valueFormatter": grid.fmt(0, signed=True),
            "cellStyle": {"styleConditions": theme.signed_grade_conditions()},
            "headerTooltip": f"Seasonality grade for {seasonality_charts.period_title('half', period)} ({which} "
                             "half month), -100 strong down to +100 strong up. From the Seasonality window",
        })
    return defs


# Minimum column widths so headers and values are never squeezed. Header: ~7.5px per character
# (12px Poppins, medium) + ~52px for cell padding (10px each side, see style.css), the filter icon
# and the sort arrow.
# If the minimums exceed the screen width the grid scrolls horizontally instead of truncating.
_CONTENT_MIN_WIDTH = {"name": 115, "ticker": 145, "type_label": 85, "grade": 100, "trend": 90, "flag": 105,
                      "curr_move": 100,
                      "prec_move": 100, "chg_1d": 85, "chg_1w": 85, "chg_1m": 90}


def _header_min_width(header: str) -> int:
    return int(len(header) * 7.5 + 52)


def _control(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="maia-label"), component], className="maia-control")


def _radio(id_: str, options: list[str], value: str) -> dcc.RadioItems:
    return dcc.RadioItems(id=id_, options=options, value=value, inline=True, className="maia-radio")


def layout() -> html.Div:
    u = universe()
    used_types = list(dict.fromkeys(u.spec(s).type for s in u.stems))
    type_options = [{"label": u.types[t].label, "value": t} for t in used_types]
    return html.Div([
        html.Div([
            _control("Timeframe", _radio("scr-timeframe", list(TIMEFRAMES), "1d")),
            _control("Asset type", dcc.Dropdown(id="scr-types", options=type_options, multi=True,
                                                placeholder="All", style={"minWidth": 220})),
            _control("Search", dcc.Input(id="scr-search", type="text", placeholder="Asset, ticker, type…",
                                         debounce=False)),
            _control("Last cross", _radio("scr-cross", ["All", "Bull", "Bear"], "All")),
            _control("Data", _radio("scr-status", ["All", "Fresh", "Stale"], "All")),
            html.Div([
                html.Button("↻ Refresh", id="scr-refresh-btn", n_clicks=0, className="maia-btn",
                            title="Pull the latest daily and 30min data for every asset (Bloomberg)"),
                html.Div(id="scr-refresh-status", className="maia-refresh-status"),
            ], className="maia-control maia-refresh"),
            html.Div(id="scr-status-text", className="maia-status"),
        ], className="maia-controls maia-panel"),
        dag.AgGrid(
            id="scr-grid",
            columnDefs=column_defs(),
            rowData=[],
            getRowId="params.data.stem",
            defaultColDef={"sortable": True, "resizable": True, "filter": True},
            dashGridOptions={"rowSelection": "single", "animateRows": True, "tooltipShowDelay": 300,
                             "rowHeight": 28, "headerHeight": 32},
            getRowStyle={"styleConditions": [
                {"condition": "params.data.stale", "style": {"color": theme.MUTED, "fontStyle": "italic"}}]},
            className="ag-theme-alpine",
            columnSize="responsiveSizeToFit",  # columns share the full width: no dead space
            style={"height": 430, "width": "100%"},
        ),
        html.Div([
            html.Div([html.Label("Time window", className="maia-label"),
                      html.Span(id="scr-range-text", className="maia-range-text")], className="maia-slicer-head"),
            html.Div(dcc.RangeSlider(id="scr-range", min=0, max=1, value=[0, 1], allowCross=False,
                                     allow_direct_input=False, updatemode="mouseup"),
                     className="maia-slicer-track"),
        ], className="maia-panel maia-slicer"),
        html.Div([
            html.Div(charts.momentum_card(None), id="scr-card", className="maia-panel"),
            html.Div(dcc.Loading(dcc.Graph(id="scr-chart", figure=charts.empty_figure(),
                                           config={"displaylogo": False}), type="dot"),
                     className="maia-panel"),
        ], className="maia-detail"),
        dcc.Interval(id="scr-interval", interval=60_000),
        dcc.Interval(id="scr-refresh-poll", interval=1_500, disabled=True),  # on only while refreshing
        dcc.Store(id="scr-data-version"),  # bumped when a refresh finishes -> page reloads data
        dcc.Store(id="scr-analytics-url"),  # /analytics?... for the selected asset, timeframe and window
        dcc.Store(id="scr-analytics-opened"),  # dummy output of the window-opening clientside callback
    ], className="maia-page")


dash.register_page(__name__, path="/", name="Screener", title="maia", layout=layout)


def _ticker(u, stem: str) -> str:
    """Bloomberg ticker for a pulled asset; the leg formula for a synthetic one."""
    if stem in u.assets:
        return u.assets[stem].ticker
    if stem in u.synthetics:
        return " ".join(f"{w:+g}×{leg}" for leg, w in u.synthetics[stem].legs)
    return ""


def _trigger() -> str | None:
    """Id of the component that fired the current callback (None outside a callback, e.g. tests)."""
    try:
        return ctx.triggered_id
    except dash.exceptions.MissingCallbackContextException:
        return None


def _fmt_time(ts: pd.Timestamp, freq: str) -> str:
    if pd.isna(ts):
        return "-"
    if freq == "daily":
        return ts.strftime("%Y-%m-%d")
    return ts.tz_convert(settings.DISPLAY_TZ).strftime(f"%Y-%m-%d %H:%M {settings.DISPLAY_TZ_LABEL}")


def _window(freq: str, value, trigger) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The slicer's window, or the default one when the timeframe just changed (the slider still
    holds the other timeframe's values) or the values fall outside this timeframe's data."""
    default = data.default_window(freq)
    window = timeslider.window_from_value(value, freq)
    bounds = data.data_bounds(freq)
    if trigger == "scr-timeframe" or window is None or bounds is None:
        return default
    first, last = (timeslider.to_minutes(t) for t in bounds)
    lo, hi = sorted(value)
    if hi < first or lo > last:
        return default
    return window


@callback(
    Output("scr-range", "min"),
    Output("scr-range", "max"),
    Output("scr-range", "step"),
    Output("scr-range", "marks"),
    Output("scr-range", "value"),
    Output("scr-range", "tooltip"),
    Output("scr-range", "pushable"),
    Input("scr-timeframe", "value"),
    Input("scr-interval", "n_intervals"),
    Input("scr-data-version", "data"),
    State("scr-range", "value"),
    State("scr-range", "max"),
)
def init_range(timeframe, _n, _version, value, current_max):
    """Timeframe change: reset the slicer to this timeframe's data and default window.
    Periodic reload / finished Refresh: extend the slider to newly arrived bars; an end knob sitting
    at the latest bar follows the data, any other window is left alone."""
    freq = TIMEFRAMES[timeframe]
    bounds = data.data_bounds(freq)
    if bounds is None:
        return (dash.no_update,) * 7
    props = timeslider.slider_props(*bounds, data.default_window(freq), freq)
    # pushable = minimum number of STEPS (bars) between the knobs (Dash 4 passes it to Radix as
    # minStepsBetweenThumbs), so the window always holds enough bars for MACD
    pushable = settings.MACD_SLOW + settings.MACD_SIGNAL
    if _trigger() in ("scr-interval", "scr-data-version"):
        if current_max is None or props["max"] == current_max:
            return (dash.no_update,) * 7
        new_value = timeslider.follow_latest(value or props["value"], current_max, props["max"])
        return (props["min"], props["max"], dash.no_update, props["marks"], new_value,
                dash.no_update, dash.no_update)
    logger.debug("Slicer reset for %s: %s", freq, timeslider.describe(data.default_window(freq), freq))
    return (props["min"], props["max"], props["step"], props["marks"], props["value"], props["tooltip"],
            pushable)


@callback(
    Output("scr-grid", "rowData"),
    Output("scr-status-text", "children"),
    Output("scr-range-text", "children"),
    Input("scr-timeframe", "value"),
    Input("scr-range", "value"),
    Input("scr-types", "value"),
    Input("scr-cross", "value"),
    Input("scr-status", "value"),
    Input("scr-interval", "n_intervals"),
    Input("scr-data-version", "data"),
)
def update_table(timeframe, range_value, types, cross, status, _n, _version=None):
    trigger = _trigger()
    freq = TIMEFRAMES[timeframe]
    window = _window(freq, range_value, trigger)
    log = logger.debug if trigger in (None, "scr-interval", "scr-data-version") else logger.info
    log("Table update (%s): timeframe=%s window=%s types=%s cross=%s status=%s", trigger, timeframe,
        timeslider.describe(window, freq) if window else None, types, cross, status)
    if window is None:
        return [], html.Span(f"No {freq} data yet: run `maia refresh`", className="stale"), ""
    df = data.signals(freq, *window)
    window_text = timeslider.describe(window, freq)

    as_of = _fmt_time(df["last_time"].max(), freq)
    stale_names = df.loc[df["stale"], "name"].tolist()
    if stale_names:
        badge = html.Span(f"⚠ {len(stale_names)} stale", className="stale",
                          title="Stale: " + ", ".join(stale_names))
    else:
        badge = html.Span("● all fresh", className="fresh")

    u = universe()
    view = df.assign(ticker=df["stem"].map(lambda s: _ticker(u, s)))
    for field, period in seasonality_periods().items():
        view[field] = view["stem"].map(seasonality_data.grades("half", period))
    if types:
        view = view[view["type"].isin(types)]
    if cross in ("Bull", "Bear"):
        view = view[view["cross"] == cross]
    if status == "Fresh":
        view = view[~view["stale"]]
    elif status == "Stale":
        view = view[view["stale"]]

    status_children = [html.Div(["Data as of ", html.B(as_of)]),
                       html.Div([f"{len(view)} / {len(df)} assets · ", badge])]
    return data.records(view), status_children, window_text


def _sgt(ts) -> str:
    return pd.Timestamp(ts).tz_convert(settings.DISPLAY_TZ).strftime(f"%H:%M {settings.DISPLAY_TZ_LABEL}")


def refresh_status_view(state: dict):
    """Status line under the Refresh button for a RefreshJob state."""
    if state["running"]:
        secs = int((pd.Timestamp.now(tz="UTC") - state["started"]).total_seconds())
        return html.Span(f"Refreshing… {secs}s", className="busy")
    if state["error"]:
        return html.Span("Refresh failed", className="stale", title=state["error"])
    summary = state["summary"]
    if not summary:
        return ""
    if any(s["unavailable"] for s in summary.values()):
        return html.Span("Bloomberg unavailable", className="stale",
                         title="No connection to a Bloomberg terminal; existing data was kept")
    failed = sorted({stem for s in summary.values() for stem in s["failed"]})
    if failed:
        return html.Span(f"Updated {_sgt(state['finished'])} · {len(failed)} failed", className="stale",
                         title="Failed: " + ", ".join(failed))
    return html.Span(f"Updated {_sgt(state['finished'])}", className="fresh")


@callback(
    Output("scr-refresh-status", "children"),
    Output("scr-refresh-btn", "disabled"),
    Output("scr-refresh-btn", "children"),
    Output("scr-refresh-poll", "disabled"),
    Output("scr-data-version", "data"),
    Input("scr-refresh-btn", "n_clicks"),
    Input("scr-refresh-poll", "n_intervals"),
    State("scr-data-version", "data"),
)
def refresh_data(n_clicks, _poll, seen_version):
    """Refresh button: start a full Bloomberg pull in the background, then poll until it finishes.
    On page load it also picks up a refresh already running (e.g. started from another tab)."""
    if _trigger() == "scr-refresh-btn" and n_clicks:
        started = refresh_job.JOB.start()
        logger.info("Refresh button: %s", "full refresh started" if started else "refresh already running")
    state = refresh_job.JOB.status()
    if state["running"]:
        return refresh_status_view(state), True, "Refreshing…", False, dash.no_update
    # Idle: stop polling; publish a new data version if a run finished since this page last looked
    version = state["version"] if state["version"] != (seen_version or 0) else dash.no_update
    return refresh_status_view(state), False, "↻ Refresh", True, version


@callback(Output("scr-grid", "dashGridOptions"), Input("scr-search", "value"))
def quick_filter(text):
    patch = dash.Patch()
    patch["quickFilterText"] = text or ""
    return patch


@callback(
    Output("scr-card", "children"),
    Output("scr-chart", "figure"),
    Input("scr-grid", "selectedRows"),
    Input("scr-timeframe", "value"),
    Input("scr-range", "value"),
    Input("scr-data-version", "data"),
)
def update_detail(selected, timeframe, range_value, _version=None):
    if not selected:
        return charts.momentum_card(None), charts.empty_figure()
    stem = selected[0]["stem"]
    freq = TIMEFRAMES[timeframe]
    trigger = _trigger()
    if trigger == "scr-grid":
        logger.info("Asset selected: %s (%s)", stem, freq)
    u = universe()
    window = _window(freq, range_value, trigger)
    if stem not in u.stems or window is None:
        return charts.momentum_card(None), charts.empty_figure(f"No {freq} data for {stem}")
    # Same window and same computation as the table row, so card, chart and row always agree.
    df = data.signals(freq, *window)
    row = df[df["stem"] == stem]
    row_data = data.records(row)[0] if len(row) else selected[0]
    start, end = (as_bound(t, freq) for t in window)
    price = slice_series(data.prices(freq).get(stem, pd.Series(dtype=float)), start, end)
    fig = charts.build_chart(price, u.name(stem), freq, decimals=u.type_of(stem).decimals)
    return charts.momentum_card(row_data), fig


def analytics_href(stem: str, timeframe: str, window) -> str:
    """URL of the Analytics window for an asset, timeframe and time-slicer window."""
    start, end = (timeslider.to_minutes(t) for t in window)
    return "/analytics?" + urlencode({"asset": stem, "tf": timeframe, "start": start, "end": end})


@callback(
    Output("scr-analytics-url", "data"),
    Input("scr-grid", "selectedRows"),
    Input("scr-timeframe", "value"),
    Input("scr-range", "value"),
)
def analytics_url(selected, timeframe, range_value):
    """Keep the Analytics button's target in step with the selection, timeframe and slicer."""
    if not selected:
        return None
    freq = TIMEFRAMES[timeframe]
    window = _window(freq, range_value, _trigger())
    return analytics_href(selected[0]["stem"], timeframe, window) if window else None


# Analytics button (rendered inside the momentum card): open / reuse a separate browser window.
# Runs in the browser because only the browser can open windows. The window name keeps one
# analytics window: a new click re-points it at the current asset instead of stacking pop-ups.
clientside_callback(
    """
    function(n_clicks, url) {
        if (!n_clicks || !url) { return window.dash_clientside.no_update; }
        const w = window.open(url, "maia-analytics", "width=1500,height=950,resizable=yes,scrollbars=yes");
        if (w) { w.focus(); }
        return url;
    }
    """,
    Output("scr-analytics-opened", "data"),
    Input("scr-analytics-btn", "n_clicks"),
    State("scr-analytics-url", "data"),
    prevent_initial_call=True,
)
