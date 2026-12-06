"""Figures and cards for the detail panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html
from plotly.subplots import make_subplots

from maia import settings
from maia.analytics.macd import compute_macd, detect_crossovers
from maia.dashboard import theme

_RANGE_BUTTONS = {
    "daily": [dict(count=1, label="1M", step="month", stepmode="backward"),
              dict(count=3, label="3M", step="month", stepmode="backward"),
              dict(count=6, label="6M", step="month", stepmode="backward"),
              dict(count=1, label="1Y", step="year", stepmode="backward"),
              dict(step="all", label="All")],
    "30min": [dict(count=1, label="1D", step="day", stepmode="backward"),
              dict(count=7, label="1W", step="day", stepmode="backward"),
              dict(count=1, label="1M", step="month", stepmode="backward"),
              dict(step="all", label="All")],
}


def _layout(fig: go.Figure, height: int = 470) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=50, r=20, t=30, b=20), paper_bgcolor=theme.PAPER_BG,
        plot_bgcolor=theme.PAPER_BG, font=dict(family=theme.FONT_FAMILY, size=11, color=theme.FONT_COLOR),
        hovermode="x unified", showlegend=False,
    )
    fig.update_xaxes(gridcolor=theme.GRID, showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor=theme.MUTED)
    fig.update_yaxes(gridcolor=theme.GRID, zerolinecolor=theme.GRID)
    return fig


def empty_figure(message: str = "Select a row to see its chart") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=13, color=theme.MUTED),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig)


def to_display_time(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC intraday stamps -> naive SGT for display; daily dates unchanged."""
    if index.tz is not None:
        return index.tz_convert(settings.DISPLAY_TZ).tz_localize(None)
    return index


def build_chart(price: pd.Series, title: str, freq: str, decimals: int = 2) -> go.Figure:
    """Stacked price (top) + MACD (bottom) with a shared x-axis, for exactly the series given (the
    time slicer's window): MACD and crossovers are computed on it, the same data the screener row
    uses. The last two crossovers are marked."""
    price = price.dropna()
    if len(price) < settings.MACD_SLOW + settings.MACD_SIGNAL:
        return empty_figure(f"Not enough {freq} data for {title} in the selected window")
    m = compute_macd(price)
    crosses = detect_crossovers(m["hist"]).iloc[-2:]
    p, mv = price, m
    x = to_display_time(p.index)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=x, y=p, name=title, line=dict(color=theme.ACCENT, width=1.6),
                             hovertemplate=f"%{{y:.{decimals}f}}<extra>{title}</extra>"), row=1, col=1)
    colors = np.where(mv["hist"] >= 0, theme.UP, theme.DOWN)
    fig.add_trace(go.Bar(x=x, y=mv["hist"], name="Hist", marker_color=colors, opacity=0.45,
                         hovertemplate="%{y:.4f}<extra>Hist</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=mv["macd"], name="MACD", line=dict(color=theme.ACCENT, width=1.3),
                             hovertemplate="%{y:.4f}<extra>MACD</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=mv["signal"], name="Signal", line=dict(color=theme.SIGNAL_LINE, width=1.1),
                             hovertemplate="%{y:.4f}<extra>Signal</extra>"), row=2, col=1)

    for ts, direction in crosses.items():
        bull = direction > 0
        xc = to_display_time(pd.DatetimeIndex([ts]))[0]
        fig.add_trace(go.Scatter(
            x=[xc], y=[price.loc[ts]], mode="markers",
            marker=dict(symbol="triangle-up" if bull else "triangle-down", size=12,
                        color=theme.UP if bull else theme.DOWN, line=dict(color="white", width=1)),
            hovertemplate=f"{'Bullish' if bull else 'Bearish'} cross<extra></extra>"), row=1, col=1)
        fig.add_vline(x=xc, line=dict(color=theme.UP if bull else theme.DOWN, width=1, dash="dot"),
                      row="all", col=1)

    fig.update_xaxes(rangeselector=dict(buttons=_RANGE_BUTTONS[freq], bgcolor=theme.PAGE_BG,
                                        activecolor="#CFD8DC", font=dict(size=10), x=0, y=1.07),
                     row=1, col=1)
    tz_note = f" ({settings.DISPLAY_TZ_LABEL})" if freq != "daily" else ""
    fig.update_layout(title=dict(text=f"{title} · {freq}{tz_note}", x=0.99, xanchor="right", y=0.99,
                                 font=dict(size=12, color=theme.MUTED)))
    return _layout(fig)


def momentum_card(row: dict | None) -> list:
    if not row:
        return [html.Div("No asset selected", className="maia-card-sub")]

    def fmt(v, d=1):
        return "-" if v is None or v != v else f"{v:.{d}f}"

    def pct(v):
        return "-" if v is None or v != v else f"{v:.0%}"

    total = row.get("grade")
    parts = [("Retracement", row.get("score_retrace"), 60),
             ("Periods since cross", row.get("score_periods"), 20),
             ("Gradient", row.get("score_gradient"), 20)]
    cross = row.get("cross") or "-"
    return [
        html.Div([
            html.Div(row.get("name", ""), className="maia-card-title"),
            html.Button("Analytics ↗", id="scr-analytics-btn", n_clicks=0, className="maia-btn maia-btn-sm",
                        title="Open this asset's beta / correlation / DTW vs the baskets in a separate window"),
        ], className="maia-card-head"),
        html.Div([f"{row.get('type_label', '')} · trend ",
                  html.Span(row.get("trend") or "-", title=row.get("trend_note") or ""),
                  f" · last cross {cross}"], className="maia-card-sub"),
        html.Div(fmt(total, 0), className="maia-card-total", style=theme.grade_style(total)),
        html.Div("Momentum grade / 100", className="maia-card-sub"),
        *[html.Div([html.Span(label),
                    html.Span(f"{fmt(v)} / {mx}", style=theme.grade_style(None if v is None else v / mx * 100))],
                   className="maia-card-row") for label, v, mx in parts],
        html.Div([html.Span("MACD angle at cross"),
                  html.Span("-" if row.get("gradient") is None else f"{row['gradient']:+.1f}°")],
                 className="maia-card-row"),
        html.Div([html.Span("Beyond prior leg", title="Has the current move gone past the extreme of the previous "
                                                     "leg in the same direction (higher high / lower low)?"),
                  html.Span({True: "Yes", False: "No"}.get(row.get("new_extreme"), "-"))],
                 className="maia-card-row"),
        (html.Div([html.Span("Given back", title="Share of the current move given back from its best level"),
                   html.Span(pct(row.get("give_back")))], className="maia-card-row")
         if row.get("new_extreme") else
         html.Div([html.Span("Progress", title="Share of the prior (opposite) move retraced so far; "
                                               "100% = at the previous same-direction extreme"),
                   html.Span(pct(row.get("progress")))], className="maia-card-row")),
        html.Div([html.Span("Bars in prec move"), html.Span(fmt(row.get("periods_prec"), 0))],
                 className="maia-card-row"),
    ]
