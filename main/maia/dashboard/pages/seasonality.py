"""Seasonality page (/seasonality): every asset x calendar month graded -100..+100.

Reads the tables written by `maia seasonality refresh | build`. Filters: month (default next month),
asset type, direction, minimum |grade|, free-text search, and the Full month / Half month toggle
(half months are labelled m.1 / m.2; the Month dropdown then lists the 24 half months). Rows are listed
strongest first (by |grade|). Selecting a row shows its card, each year's path through the season, the
year x season heatmap and the season's move vs the move left after the benchmark, year by year.
"""

from __future__ import annotations

import calendar
import logging

import dash
import dash_ag_grid as dag
import pandas as pd
from dash import Input, Output, State, callback, dcc, html

from maia.analytics.seasonality import period_half, period_label, period_month, period_of, season_paths
from maia.dashboard import data_access, grid, theme
from maia.dashboard import seasonality_charts as sc
from maia.dashboard import seasonality_data as sd
from maia.dashboard.charts import empty_figure

logger = logging.getLogger(__name__)

MONTH_OPTIONS = [{"label": "All months", "value": 0}] + [
    {"label": calendar.month_name[m], "value": m} for m in range(1, 13)]
HALF_OPTIONS = [{"label": "All half months", "value": 0}] + [
    {"label": f"{period_label('half', p)}  ({calendar.month_abbr[period_month('half', p)]}, "
              f"{'1st' if period_half('half', p) == 1 else '2nd'} half)", "value": p} for p in range(1, 25)]
MIN_GRADE_OPTIONS = [0, 20, 40, 60]
SEASON_OPTIONS = [{"label": "Full month", "value": "month"}, {"label": "Half month", "value": "half"}]

_PTS = {"valueFormatter": grid.fmt(1, signed=True), "cellStyle": grid.SIGNED_COLOURS, "type": "rightAligned"}


def column_defs() -> list[dict]:
    return [
        {"field": "name", "headerName": "Asset", "pinned": "left", "minWidth": 120, "cellStyle": {"fontWeight": 500}},
        {"field": "type_label", "headerName": "Type", "minWidth": 85},
        {"field": "label", "headerName": "Season", "minWidth": 85,
         "comparator": {"function": "(a, b, nA, nB) => nA.data.period - nB.data.period"},
         "headerTooltip": "Month (Jan..Dec), or half month m.1 = last close of the previous month -> 14th close, "
                          "m.2 = 14th close -> last close of the month"},
        {"field": "grade", "headerName": "Grade", "type": "rightAligned", "minWidth": 90,
         "valueFormatter": grid.fmt(0, signed=True), "cellStyle": {"styleConditions": theme.signed_grade_conditions()},
         "headerTooltip": "Seasonality grade, -100 (strong downward) to +100 (strong upward)"},
        {"field": "consistency", "headerName": "Consist.", "minWidth": 90, **_PTS,
         "headerTooltip": "±30: weighted net hit rate (last 5 years count double) x history factor"},
        {"field": "recency", "headerName": "Recency", "minWidth": 90, **_PTS,
         "headerTooltip": "±20: last 3 years, 3/3 the same way = ±20, 2/3 = ±10"},
        {"field": "magnitude", "headerName": "Magn.", "minWidth": 85, **_PTS,
         "headerTooltip": "±20: each year's move / that year's average monthly move, scored 0 at 0.5x, full at 1.5x"},
        {"field": "benchmark", "headerName": "Bench", "minWidth": 85, **_PTS,
         "headerTooltip": "±30: magnitude scoring on the move left after the benchmark (move - beta x benchmark)"},
        {"field": "hits", "headerName": "Up / Down", "minWidth": 95, "type": "rightAligned",
         "headerTooltip": "Years up / years down in the history window"},
        {"field": "avg_move", "headerName": "Avg Move", "minWidth": 100, "type": "rightAligned",
         "valueFormatter": grid.MOVE_FMT, "cellStyle": grid.SIGNED_COLOURS,
         "headerTooltip": "Weighted average move in the month (last 5 years count double)"},
        {"field": "last_move", "headerName": "Last Year", "minWidth": 100, "type": "rightAligned",
         "valueFormatter": grid.MOVE_FMT, "cellStyle": grid.SIGNED_COLOURS,
         "headerTooltip": "The month's move in its most recent completed year"},
        {"field": "median_ratio", "headerName": "× Avg Mth", "minWidth": 95, "type": "rightAligned",
         "valueFormatter": grid.fmt(2, signed=True),
         "headerTooltip": "Median of (month's move / that year's average monthly move)"},
        {"field": "bench_name", "headerName": "vs", "minWidth": 95, "cellStyle": {"color": theme.MUTED}},
        {"field": "beta", "headerName": "β", "minWidth": 70, "type": "rightAligned", "valueFormatter": grid.fmt(2),
         "headerTooltip": "Latest beta to the benchmark (1y of 5-day returns, shrunk when R² is low)"},
        {"field": "robustness", "headerName": "Robust", "minWidth": 90, "type": "rightAligned",
         "valueFormatter": {"function": "params.value == null ? '' : d3.format('.0%')(params.value)"},
         "headerTooltip": "Share of windows shifted ±1/±2 trading days that keep the grade's sign at >= half its size"},
        {"field": "n_years", "headerName": "Yrs", "minWidth": 65, "type": "rightAligned",
         "headerTooltip": "Years with data (7+ = no history penalty)"},
    ]


def _control(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="maia-label"), component], className="maia-control")


def _next_month(today: pd.Timestamp | None = None) -> int:
    today = today or pd.Timestamp.today()
    return today.month % 12 + 1


def layout() -> html.Div:
    u = data_access.universe()
    used_types = list(dict.fromkeys(u.spec(s).type for s in u.stems))
    return html.Div([
        html.Div([
            _control("Month", dcc.Dropdown(id="seas-month", options=MONTH_OPTIONS, value=_next_month(),
                                           clearable=False, style={"width": 190})),
            _control("Asset type", dcc.Dropdown(id="seas-types", multi=True, placeholder="All",
                                                options=[{"label": u.types[t].label, "value": t} for t in used_types],
                                                style={"minWidth": 170})),
            _control("Direction", dcc.RadioItems(id="seas-direction", options=["All", "Up", "Down"], value="All",
                                                 inline=True, className="maia-radio")),
            _control("Min |grade|", dcc.RadioItems(id="seas-min", options=MIN_GRADE_OPTIONS, value=0, inline=True,
                                                   className="maia-radio")),
            html.Div(_control("Search", dcc.Input(id="seas-search", type="text", placeholder="Asset, type, bench…")),
                     className="maia-seas-search"),
            # Toggle with the status squeezed in beside it (two small lines, no taller than the buttons)
            _control("Seasonality", html.Div([
                dcc.RadioItems(id="seas-season", options=SEASON_OPTIONS, value="month", inline=True,
                               className="maia-toggle"),
                html.Div(id="seas-status", className="maia-seas-status"),
            ], className="maia-toggle-row")),
        ], className="maia-controls maia-panel maia-seas-controls"),
        dag.AgGrid(
            id="seas-grid", columnDefs=column_defs(), rowData=[],
            getRowId="params.data.stem + '-' + params.data.season + '-' + params.data.period",
            defaultColDef={"sortable": True, "resizable": True, "filter": True},
            dashGridOptions={"rowSelection": "single", "animateRows": True, "tooltipShowDelay": 300,
                             "rowHeight": 28, "headerHeight": 32},
            className="ag-theme-alpine", columnSize="responsiveSizeToFit",
            style={"height": 400, "width": "100%"},
        ),
        html.Div([
            html.Div([
                # Season picker for the selected asset (12 months or 24 half months, matching the row)
                dcc.Dropdown(id="seas-card-period", options=[], value=None, clearable=False, searchable=False,
                             placeholder="Season", disabled=True, className="maia-card-period"),
                html.Div(sc.seasonality_card(None), id="seas-card"),
            ], className="maia-panel"),
            html.Div(dcc.Graph(id="seas-paths", figure=empty_figure("Select a row to see its seasonal paths"),
                               config={"displaylogo": False}), className="maia-panel"),
        ], className="maia-detail"),
        html.Div([
            html.Div(dcc.Graph(id="seas-heatmap", figure=empty_figure(""), config={"displaylogo": False}),
                     className="maia-panel"),
            html.Div(dcc.Graph(id="seas-bars", figure=empty_figure(""), config={"displaylogo": False}),
                     className="maia-panel"),
        ], className="maia-seas-lower"),
        dcc.Interval(id="seas-interval", interval=60_000),
        dcc.Store(id="seas-selected"),  # {"stem", "season"} of the selected row
    ], className="maia-page")


dash.register_page(__name__, path="/seasonality", name="Seasonality", title="maia · Seasonality", layout=layout)


@callback(
    Output("seas-month", "options"),
    Output("seas-month", "value"),
    Input("seas-season", "value"),
    State("seas-month", "value"),
    prevent_initial_call=True,
)
def season_changed(season, value):
    """The Month dropdown lists 12 months or the 24 half months. The pick carries over: March ->
    3.1 when switching to half months, 3.1 or 3.2 -> March when switching back. 0 = all."""
    value = int(value or 0)
    if season == "half":
        return HALF_OPTIONS, period_of("half", value, 1) if 1 <= value <= 12 else 0
    return MONTH_OPTIONS, period_month("half", value) if 1 <= value <= 24 else 0


def table_rows(df: pd.DataFrame, pick: int, types, direction: str, min_grade: float,
               season: str = "month") -> pd.DataFrame:
    """`pick` is a month (1-12) for full months, a half month (1-24, i.e. 1.1..12.2) for half months;
    0 = all."""
    view = df[df["season"] == season]
    if pick:
        view = view[view["month" if season == "month" else "period"] == pick]
    if types:
        view = view[view["type"].isin(types)]
    if direction == "Up":
        view = view[view["grade"] > 0]
    elif direction == "Down":
        view = view[view["grade"] < 0]
    if min_grade:
        view = view[view["grade"].abs() >= min_grade]
    view = view.assign(hits=[f"{u}↑ {d}↓" for u, d in zip(view["up_years"], view["down_years"], strict=True)])
    order = view["grade"].abs().sort_values(ascending=False, na_position="last").index
    return view.loc[order]


@callback(
    Output("seas-grid", "rowData"),
    Output("seas-status", "children"),
    Input("seas-month", "value"),
    Input("seas-season", "value"),
    Input("seas-types", "value"),
    Input("seas-direction", "value"),
    Input("seas-min", "value"),
    Input("seas-interval", "n_intervals"),
)
def update_table(month, season, types, direction, min_grade, _n=None):
    df = sd.summary()
    if df is None or df.empty:
        return [], html.Span("No seasonality data yet: run `maia seasonality refresh`", className="stale")
    if "season" not in df:  # tables built before half months existed
        return [], html.Span("Seasonality tables are out of date: run `maia seasonality build`", className="stale")
    season = season or "month"
    view = table_rows(df, month, types, direction, min_grade or 0, season)
    asof = pd.Timestamp(df["asof"].max()).strftime("%Y-%m-%d") if "asof" in df else "-"
    data_to = pd.Timestamp(df["last_date"].max()).strftime("%Y-%m-%d") if "last_date" in df else "-"
    same = df[df["season"] == season]
    if month:
        same = same[same["month" if season == "month" else "period"] == month]
    status = [html.Div(["Graded ", html.B(asof), f" · data to {data_to}"]),
              html.Div(f"{len(view)} / {len(same)} rows")]
    return data_access.records(view), status


@callback(Output("seas-grid", "dashGridOptions"), Input("seas-search", "value"))
def quick_filter(text):
    patch = dash.Patch()
    patch["quickFilterText"] = text or ""
    return patch


def period_options(season: str) -> list[dict]:
    """The card's season picker: the 12 months or the 24 half months (no 'All')."""
    return (HALF_OPTIONS if season == "half" else MONTH_OPTIONS)[1:]


@callback(
    Output("seas-card-period", "options"),
    Output("seas-card-period", "value"),
    Output("seas-card-period", "disabled"),
    Output("seas-selected", "data"),
    Input("seas-grid", "selectedRows"),
)
def select_row(selected):
    """A row was picked: point the card's season picker at its season type and period."""
    if not selected:
        return [], None, True, None
    row = selected[0]
    season = row.get("season", "month")
    logger.info("Seasonality selected: %s %s %s", row["stem"], season, row.get("label"))
    return period_options(season), int(row.get("period") or row["month"]), False, \
        {"stem": row["stem"], "season": season}


def _summary_row(stem: str, season: str, period: int) -> dict | None:
    df = sd.summary()
    if df is None or "season" not in df:
        return None
    hit = df[(df["stem"] == stem) & (df["season"] == season) & (df["period"] == period)]
    return data_access.records(hit)[0] if len(hit) else None


@callback(
    Output("seas-card", "children"),
    Output("seas-paths", "figure"),
    Output("seas-heatmap", "figure"),
    Output("seas-bars", "figure"),
    Input("seas-card-period", "value"),
    Input("seas-selected", "data"),
)
def update_detail(period, selected):
    """Card + charts for the selected asset and the season chosen in the card's picker."""
    blank = empty_figure("Select a row")
    row = _summary_row(selected["stem"], selected["season"], int(period)) if selected and period else None
    if not row:
        return sc.seasonality_card(None), empty_figure("Select a row to see its seasonal paths"), blank, blank
    stem, unit, name = row["stem"], row.get("unit", ""), row.get("name", row["stem"])
    season, period = row["season"], int(row["period"])
    detail = sd.detail()
    mine = None
    if detail is not None:
        mine = detail[(detail["stem"] == stem) & (detail["season"] == season)]
    this = mine[mine["period"] == period] if mine is not None else None
    years = sorted(this["year"].unique().tolist()) if this is not None else None
    last_year = int(row.get("last_year") or pd.Timestamp.today().year)
    recent_from = last_year - sd.config().params.recency_years + 1
    paths = season_paths(sd.price(stem), data_access.universe().type_of(stem), period, years=years,
                         asof=row.get("asof"), season=season)
    return (sc.seasonality_card(row),
            sc.paths_figure(paths, name, period, unit, recent_from, season),
            sc.heatmap_figure(mine, name, period, unit, season),
            sc.bars_figure(this, name, period, unit, row.get("bench_name") or "", season))
