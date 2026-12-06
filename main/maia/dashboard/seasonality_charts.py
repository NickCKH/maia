"""Figures and the detail card for the Seasonality page. Every figure works for both season types:
full months (12 a year) and half months (24 a year, labelled m.1 / m.2).

* paths_figure:   each year's path through the selected season (day 0 = the starting close).
                  Older years grey, the last 3 in the accent colour, the 10-year average bold orange,
                  the season in progress dashed blue.
* heatmap_figure: year x season grid of moves, coloured by the move / that year's average season move
                  (red - grey - green), the selected season outlined.
* bars_figure:    the selected season per year: the move and the leftover after the benchmark
                  (move - beta x benchmark move), on one axis in the asset's unit.
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html

from maia.analytics.seasonality import (
    MID_DAY,
    SeasonPath,
    period_half,
    period_label,
    period_month,
    periods_per_year,
)
from maia.dashboard import theme
from maia.dashboard.charts import _layout, empty_figure

OLDER = "#CFD8DC"
RECENT = theme.ACCENT
AVERAGE = theme.SIGNAL_LINE
CURRENT = "#1E88E5"
LEFTOVER = theme.SIGNAL_LINE
HEAT_SCALE = [[0.0, "#B71C1C"], [0.25, "#E57373"], [0.5, "#F1F3F4"], [0.75, "#81C784"], [1.0, "#1B5E20"]]
HEAT_CLIP = 2.0  # |ratio| at which the heatmap colour saturates


def period_title(season: str, period: int) -> str:
    """'January' for a month, '1.1 · January 1st half' for a half month."""
    month = calendar.month_name[period_month(season, period)]
    if season == "month":
        return month
    half = period_half(season, period)
    return f"{period_label(season, period)} · {month} {'1st' if half == 1 else '2nd'} half"


def start_text(season: str, period: int) -> str:
    """Where day 0 of a season's path is."""
    month = period_month(season, period)
    if season == "half" and period_half(season, period) == 2:
        return f"the {calendar.month_abbr[month]} {MID_DAY}th close"
    return f"the last close of {calendar.month_abbr[month - 1 or 12]}"


def season_word(season: str) -> str:
    return "month" if season == "month" else "half month"


def _unit_suffix(unit: str) -> str:
    return "%" if unit == "%" else f" {unit}"


def _move_fmt(v: float, unit: str, d: int = 2) -> str:
    return "-" if v is None or v != v else f"{v:+.{d}f}{_unit_suffix(unit)}"


def _legend(fig: go.Figure) -> None:
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                                                   font=dict(size=10), bgcolor="rgba(0,0,0,0)"))


def average_path(paths: list[SeasonPath]) -> np.ndarray:
    """Mean of the completed years' paths by trading day, up to the median season length."""
    done = [p.path for p in paths if not p.partial]
    if not done:
        return np.array([])
    n = int(np.median([len(p) for p in done]))
    grid = np.full((len(done), n), np.nan)
    for i, p in enumerate(done):
        k = min(n, len(p))
        grid[i, :k] = p[:k]
    with np.errstate(all="ignore"):
        return np.nanmean(grid, axis=0)


def paths_figure(paths: list[SeasonPath], title: str, period: int, unit: str, recent_from: int,
                 season: str = "month") -> go.Figure:
    if not paths:
        return empty_figure(f"No price history for this {season_word(season)}")
    fig = go.Figure()
    hover = f"%{{y:+.2f}}{_unit_suffix(unit)}"
    shown_older = False
    for p in sorted(paths, key=lambda p: p.year):
        x = np.arange(len(p.path))
        if p.partial:
            style, name, group, legend = dict(color=CURRENT, width=2.4, dash="dash"), f"{p.year} (in progress)", \
                "current", True
        elif p.year >= recent_from:
            style, name, group, legend = dict(color=RECENT, width=1.8), str(p.year), str(p.year), True
        else:
            style, name, group, legend = dict(color=OLDER, width=1.1), "Older years", "older", not shown_older
            shown_older = True
        fig.add_trace(go.Scatter(x=x, y=p.path, mode="lines", line=style, name=name, legendgroup=group,
                                 showlegend=legend, hovertemplate=f"{hover}<extra>{p.year}</extra>"))
        if not p.partial and p.year >= recent_from:  # direct label on the recent years
            fig.add_annotation(x=x[-1], y=p.path[-1], text=str(p.year), showarrow=False, xanchor="left",
                               xshift=4, font=dict(size=10, color=theme.FONT_COLOR))
    avg = average_path(paths)
    if len(avg):
        fig.add_trace(go.Scatter(x=np.arange(len(avg)), y=avg, mode="lines", name="Average",
                                 line=dict(color=AVERAGE, width=3), hovertemplate=f"{hover}<extra>Average</extra>"))
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(title=dict(text=f"Trading days from {start_text(season, period)}",
                                font=dict(size=10, color=theme.MUTED)), dtick=5 if season == "month" else 2)
    fig.update_yaxes(title=dict(text=f"Move ({unit})", font=dict(size=10, color=theme.MUTED)))
    fig.update_layout(title=dict(text=f"{title} · {period_title(season, period)} by year", x=0.99,
                                 xanchor="right", y=0.99, font=dict(size=12, color=theme.MUTED)))
    _legend(fig)
    return _layout(fig, height=400)


def heatmap_figure(detail: pd.DataFrame, title: str, period: int, unit: str, season: str = "month") -> go.Figure:
    if detail is None or detail.empty:
        return empty_figure("No yearly data")
    cols = list(range(1, periods_per_year(season) + 1))
    moves = detail.pivot_table(index="year", columns="period", values="move", aggfunc="first")
    moves = moves.reindex(columns=cols).sort_index(ascending=False)
    ratios = detail.pivot_table(index="year", columns="period", values="ratio", aggfunc="first")
    ratios = ratios.reindex(index=moves.index, columns=cols)
    labels = [period_label(season, k) for k in cols]
    years = [str(y) for y in moves.index]
    text = moves.map(lambda v: "" if pd.isna(v) else f"{v:+.1f}")
    fig = go.Figure(go.Heatmap(
        z=ratios.clip(-HEAT_CLIP, HEAT_CLIP).to_numpy(), x=labels, y=years, zmin=-HEAT_CLIP, zmax=HEAT_CLIP,
        zmid=0, colorscale=HEAT_SCALE, text=text.to_numpy(), texttemplate="%{text}",
        textfont=dict(size=9 if season == "month" else 7, color=theme.FONT_COLOR), customdata=moves.to_numpy(),
        xgap=2, ygap=2,
        colorbar=dict(title=dict(text=f"× avg<br>{season_word(season)}", font=dict(size=9)), thickness=10,
                      len=0.9, tickfont=dict(size=9)),
        hovertemplate=f"%{{x}} %{{y}}: %{{customdata:+.2f}}{_unit_suffix(unit)} "
                      f"(%{{z:.1f}}× avg {season_word(season)})<extra></extra>"))
    i = period - 1
    fig.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=-0.5, y1=len(years) - 0.5, xref="x", yref="y",
                  line=dict(color=theme.FONT_COLOR, width=2))
    kind = "monthly" if season == "month" else "half-monthly"
    fig.update_layout(title=dict(text=f"{title} · {kind} moves ({unit})", x=0.99, xanchor="right", y=0.99,
                                 font=dict(size=12, color=theme.MUTED)))
    fig = _layout(fig, height=360)
    fig.update_xaxes(showspikes=False, side="top", type="category", gridcolor="rgba(0,0,0,0)",
                     tickfont=dict(size=10 if season == "month" else 8))
    fig.update_yaxes(showspikes=False, type="category", gridcolor="rgba(0,0,0,0)")
    fig.update_layout(hovermode="closest", margin=dict(l=50, r=10, t=50, b=10))
    return fig


def bars_figure(rows: pd.DataFrame | None, title: str, period: int, unit: str, bench_name: str,
                season: str = "month") -> go.Figure:
    rows = rows.dropna(subset=["move"]).sort_values("year") if rows is not None else None
    if rows is None or rows.empty:
        return empty_figure("No yearly data")
    years = rows["year"].astype(str)
    sfx = _unit_suffix(unit)
    fig = go.Figure(go.Bar(x=years, y=rows["move"], name="Move", marker_color=RECENT,
                           hovertemplate=f"%{{y:+.2f}}{sfx}<extra>Move</extra>"))
    if bench_name and rows["leftover"].notna().any():
        custom = np.c_[rows["beta"].to_numpy(), rows["bench_move"].to_numpy()]
        fig.add_trace(go.Bar(
            x=years, y=rows["leftover"], name=f"Ex-{bench_name} (move − β × {bench_name})", marker_color=LEFTOVER,
            customdata=custom,
            hovertemplate=f"%{{y:+.2f}}{sfx} · β %{{customdata[0]:.2f}} · {bench_name} "
                          "%{customdata[1]:+.2f}<extra>Ex-benchmark</extra>"))
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    fig.update_yaxes(title=dict(text=f"Move ({unit})", font=dict(size=10, color=theme.MUTED)))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08,
                      title=dict(text=f"{title} · {period_title(season, period)} each year", x=0.99,
                                 xanchor="right", y=0.99, font=dict(size=12, color=theme.MUTED)))
    _legend(fig)
    return _layout(fig, height=360)


def seasonality_card(row: dict | None) -> list:
    if not row:
        return [html.Div("No row selected", className="maia-card-sub")]

    def num(v, d=1, signed=True):
        return "-" if v is None or v != v else f"{v:{'+' if signed else ''}.{d}f}"

    unit = row.get("unit", "")
    season = row.get("season", "month")
    grade = row.get("grade")
    bench = row.get("bench_name") or ""
    parts = [("Consistency", row.get("consistency"), 30), ("Recency", row.get("recency"), 20),
             ("Magnitude", row.get("magnitude"), 20), ("Benchmark", row.get("benchmark"), 30)]
    robust = row.get("robustness")
    lo, hi = row.get("grade_shift_min"), row.get("grade_shift_max")
    rows = [
        *[html.Div([html.Span(label), html.Span(f"{num(v)} / ±{mx}" if v is not None else "n/a (own benchmark)",
                                                style=theme.signed_grade_style(None if v is None else v / mx * 100))],
                   className="maia-card-row") for label, v, mx in parts],
        html.Div([html.Span("Years up / down"),
                  html.Span(f"{row.get('up_years', 0)} / {row.get('down_years', 0)} of {row.get('n_years', 0)}")],
                 className="maia-card-row"),
        html.Div([html.Span("Avg move (weighted)"), html.Span(_move_fmt(row.get("avg_move"), unit))],
                 className="maia-card-row"),
        html.Div([html.Span(f"Last ({row.get('last_year', '')})"), html.Span(_move_fmt(row.get("last_move"), unit))],
                 className="maia-card-row"),
        html.Div([html.Span(f"Median × avg {season_word(season)}"), html.Span(num(row.get("median_ratio"), 2))],
                 className="maia-card-row"),
        html.Div([html.Span(f"β to {bench}" if bench else "β"), html.Span(num(row.get("beta"), 2, signed=False))],
                 className="maia-card-row"),
        html.Div([html.Span("Robustness (±1, ±2 days)"),
                  html.Span("-" if robust is None else f"{robust:.0%}",
                            title=f"Shifted grades {num(lo, 0)} to {num(hi, 0)}")],
                 className="maia-card-row"),
    ]
    period = int(row.get("period") or row.get("month") or 1)
    sub = f"{row.get('type_label', '')} · {period_title(season, period)}" + (f" · vs {bench}" if bench else "")
    return [
        html.Div(row.get("name", ""), className="maia-card-title"),
        html.Div(sub, className="maia-card-sub"),
        html.Div(num(grade, 0), className="maia-card-total", style=theme.signed_grade_style(grade)),
        html.Div("Seasonality grade, −100 to +100", className="maia-card-sub"),
        *rows,
    ]
