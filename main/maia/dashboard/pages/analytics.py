"""Analytics pop-out window: the selected asset against every basket (config/baskets.yaml).

Opened from the screener's "Analytics" button in a separate browser window at
/analytics?asset=<stem>&tf=<1d|30m>&start=<min>&end=<min>; start/end are the time slicer's knobs
(epoch minutes), so the comparison uses exactly the window the dashboard shows. The page is a
snapshot of that state: click the button again to refresh it (it reuses the same window).

Layout: a one-row summary of the selected asset, then one table per basket. Each row:
Asset, MMT (momentum grade), Px, 1D/1W/1M change, then Beta | Corr | DTW over three lookbacks
(1M/3M/6M on daily, 3D/1W/1M on 30min). See maia.analytics.relationships for the recipes.
"""

from __future__ import annotations

import logging

import dash
import dash_ag_grid as dag
from dash import html

from maia import settings
from maia.dashboard import analytics_data, grid, theme, timeslider
from maia.dashboard import data_access as data

logger = logging.getLogger(__name__)

TIMEFRAMES = {"1d": "daily", "30m": "30min"}

_METRIC_HEADERS = {
    "beta": ("Beta", "OLS slope of this asset's returns on the selected asset's returns (forward-filled "
                     "prices). Units: this asset's move per 1 unit of the selected asset (% or bp)."),
    "corr": ("Corr", "Pearson correlation of returns on shared timestamps"),
    "dtw": ("DTW", "Dynamic time warping distance of z-scored price levels, min-max normalised across all "
                   "compared assets per lookback: 0 = closest shape, 1 = furthest"),
}
_METRIC_STYLE = {
    "beta": theme.diverging_conditions(-settings.BETA_SATURATION, settings.BETA_SATURATION),
    "corr": theme.diverging_conditions(-1.0, 1.0),
    "dtw": theme.diverging_conditions(1.0, 0.0),  # reversed: 0 = green (closest)
}


def _summary_columns() -> list[dict]:
    return [
        {"field": "name", "headerName": "Asset", "pinned": "left", "minWidth": 125,
         "cellStyle": {"fontWeight": 500}},
        {"field": "grade", "headerName": "MMT", "type": "rightAligned", "minWidth": 75,
         "valueFormatter": grid.fmt(0), "cellStyle": grid.GRADE_STYLE,
         "headerTooltip": "Momentum grade 0-100"},
        {"field": "last", "headerName": "Px", "type": "rightAligned", "minWidth": 90, "valueFormatter": grid.fmt(2)},
        *[{"field": f, "headerName": h, "type": "rightAligned", "minWidth": 90,
           "valueFormatter": grid.MOVE_FMT, "cellStyle": grid.SIGNED_COLOURS}
          for f, h in (("chg_1d", "1D"), ("chg_1w", "1W"), ("chg_1m", "1M"))],
    ]


def _basket_columns(windows: list[str]) -> list[dict]:
    groups = []
    for metric in ("beta", "corr", "dtw"):
        header, tip = _METRIC_HEADERS[metric]
        groups.append({
            "headerName": header, "headerTooltip": tip, "marryChildren": True,
            "children": [{"field": f"{metric}_{w}", "headerName": w, "headerTooltip": f"{header}, {w} lookback",
                          "type": "rightAligned", "minWidth": 72, "valueFormatter": grid.fmt(2),
                          "cellStyle": {"styleConditions": _METRIC_STYLE[metric]}} for w in windows],
        })
    return [*_summary_columns(), *groups]


def _table(grid_id: str, rows: list[dict], columns: list[dict]) -> dag.AgGrid:
    return dag.AgGrid(
        id=grid_id, rowData=rows, columnDefs=columns,
        defaultColDef={"sortable": True, "resizable": True},
        dashGridOptions={"domLayout": "autoHeight", "rowHeight": 26, "headerHeight": 28,
                         "groupHeaderHeight": 24, "tooltipShowDelay": 300, "suppressCellFocus": True},
        columnSize="responsiveSizeToFit", className="ag-theme-alpine maia-analytics-grid",
        style={"width": "100%"},
    )


def _message(text: str) -> html.Div:
    return html.Div(html.Div(text, className="maia-card-sub"), className="maia-page")


def layout(asset: str | None = None, tf: str | None = None, start: str | None = None,
           end: str | None = None, **_query) -> html.Div:
    u = data.universe()
    if not asset or asset not in u.stems:
        return _message("No asset selected: open this window from the Analytics button on the dashboard.")
    tf = tf if tf in TIMEFRAMES else "1d"
    freq = TIMEFRAMES[tf]
    window = None
    try:
        if start is not None and end is not None:
            window = timeslider.window_from_value([int(float(start)), int(float(end))], freq)
    except ValueError:
        window = None
    window = window or data.default_window(freq)
    if window is None:
        return _message(f"No {freq} data yet: run `maia refresh`.")

    logger.info("Analytics window: %s (%s) %s", asset, freq, timeslider.describe(window, freq))
    payload = analytics_data.build_payload(asset, freq, *window)
    windows = payload["windows"]
    columns = _basket_columns(windows)

    sel = payload["selected"]
    header = html.Div([
        html.Div([html.Span("Analytics — ", className="maia-muted"), sel["name"]], className="maia-an-title"),
        html.Div(f"{u.type_of(asset).label} · {tf} · window {timeslider.describe(window, freq)} · "
                 f"lookbacks {', '.join(windows)}", className="maia-card-sub"),
    ])
    notes = []
    if payload["skipped_windows"]:
        notes.append(html.Div(
            f"{', '.join(payload['skipped_windows'])} left blank: the time window is shorter than the lookback.",
            className="maia-card-sub"))

    sections = []
    for i, b in enumerate(payload["baskets"]):
        title = html.Div([b["name"], html.Span(f" {len(b['rows'])}", className="maia-muted")],
                         className="maia-an-basket")
        body = (_table(f"an-grid-{i}", b["rows"], columns) if b["rows"]
                else html.Div("No other assets in this basket", className="maia-card-sub"))
        sections.append(html.Div([title, body], className="maia-panel maia-an-section"))

    return html.Div([
        html.Div([header, _table("an-selected", [sel], _summary_columns()), *notes],
                 className="maia-panel maia-an-section"),
        *sections,
    ], className="maia-page")


dash.register_page(__name__, path="/analytics", name="Analytics", title="maia · Analytics", layout=layout)
