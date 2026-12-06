"""Figures for the RatesRV page.

* curve_figure:     actual curve vs its 3-PC fair value (and optionally the curve some time ago)
* residual_figure:  residual per tenor in bp, coloured cheap (orange) / rich (blue) by |z|
* history_figure:   one tenor's point-in-time residual with ±1σ/±2σ bands (top) and its z-score (bottom)
* loadings_figure:  the PC loadings across tenors on the as-of date
* scores_figure:    PC1..PC3 scores through time, one small panel each

Colours: PCs take categorical slots in fixed order (blue, orange, aqua), validated in the dataviz
reference palette. Cheap / rich use the warm / cool pair, never red / green, which would read as P&L.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from maia.dashboard import theme
from maia.dashboard.charts import _layout, empty_figure

PC_COLOURS = ["#257de0", "#f47230", "#00b894"]  # PC1 blue, PC2 orange, PC3 aqua (fixed order)
CHEAP, CHEAP_SOFT = "#f47230", "#f9b590"
RICH, RICH_SOFT = "#257de0", "#9dc8f7"
NEUTRAL = "#CFD8DC"
FAIR = "#f47230"
ACTUAL = theme.ACCENT
THEN = theme.MUTED
BAND_1, BAND_2 = "rgba(37,125,224,0.16)", "rgba(37,125,224,0.07)"


def _title(fig: go.Figure, text: str) -> None:
    fig.update_layout(title=dict(text=text, x=0.99, xanchor="right", y=0.99, font=dict(size=12, color=theme.MUTED)))


def _legend(fig: go.Figure) -> go.Figure:
    """Horizontal legend above the plot, left (titles sit right). Apply after charts._layout, which
    turns legends off."""
    fig.update_layout(showlegend=True, margin=dict(t=50),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=10),
                                  bgcolor="rgba(0,0,0,0)"))
    return fig


def _tenor_axis(fig: go.Figure, snap: pd.DataFrame, **kw) -> None:
    """Maturity on a log axis (the short end needs the room), ticked at the curve's own tenors."""
    fig.update_xaxes(type="log", tickvals=snap["years"].tolist(), ticktext=snap["tenor"].tolist(),
                     tickfont=dict(size=10), **kw)


def bar_colour(resid: float, z: float) -> str:
    if z is None or z != z or abs(z) < 1:
        return NEUTRAL
    strong = abs(z) >= 2
    if resid > 0:
        return CHEAP if strong else CHEAP_SOFT
    return RICH if strong else RICH_SOFT


def curve_figure(snap: pd.DataFrame, curve_name: str, then: pd.Series | None = None,
                 then_label: str = "", view: str = "par", model: str = "NSS") -> go.Figure:
    if snap.empty:
        return empty_figure("No curve data")
    day = snap.attrs.get("date")
    x = snap["years"]
    fig = go.Figure()
    if then is not None:
        fig.add_trace(go.Scatter(x=x, y=then.reindex(snap["tenor"]).to_numpy(), mode="lines", name=then_label,
                                 line=dict(color=THEN, width=1.5, dash="dot"),
                                 hovertemplate="%{y:.3f}%<extra>" + then_label + "</extra>"))
    fig.add_trace(go.Scatter(x=x, y=snap["fair"], mode="lines", name=f"{model} fair value",
                             line=dict(color=FAIR, width=2, dash="dash"),
                             hovertemplate="%{y:.3f}%<extra>Fair</extra>"))
    fig.add_trace(go.Scatter(x=x, y=snap["rate"], mode="lines+markers", name="Actual",
                             line=dict(color=ACTUAL, width=2), marker=dict(size=8, line=dict(color="#fff", width=2)),
                             customdata=np.c_[snap["resid"].to_numpy()],
                             hovertemplate="%{y:.3f}% · resid %{customdata[0]:+.1f} bp<extra>Actual</extra>"))
    _tenor_axis(fig, snap)
    if view == "fwd":
        fig.update_xaxes(title=dict(text="Forward start (log scale)", font=dict(size=10, color=theme.MUTED)))
    ytitle = "Forward rate (%)" if view == "fwd" else "Par rate (%)"
    fig.update_yaxes(title=dict(text=ytitle, font=dict(size=10, color=theme.MUTED)), tickformat=".2f")
    name = f"{curve_name} forwards" if view == "fwd" else curve_name
    _title(fig, f"{name} · {day:%d %b %Y}" if day is not None else name)
    return _legend(_layout(fig, height=360))


def residual_figure(snap: pd.DataFrame, model: str = "NSS") -> go.Figure:
    if snap.empty:
        return empty_figure("No residuals")
    colours = [bar_colour(r, z) for r, z in zip(snap["resid"], snap["z"], strict=True)]
    z_txt = ["" if z is None or z != z else f"{z:+.1f}σ" for z in snap["z"]]
    fig = go.Figure(go.Bar(
        x=snap["tenor"], y=snap["resid"], marker=dict(color=colours, line=dict(color="#fff", width=1)),
        text=z_txt, textposition="outside", textfont=dict(size=9, color=theme.FONT_COLOR), cliponaxis=False,
        customdata=np.c_[snap["z"].to_numpy(), snap["rate"].to_numpy(), snap["fair"].to_numpy()],
        hovertemplate="%{x}: %{y:+.1f} bp · z %{customdata[0]:+.2f}<br>"
                      "actual %{customdata[1]:.3f}% vs fair %{customdata[2]:.3f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    fig.update_xaxes(type="category", tickfont=dict(size=10))
    fig.update_yaxes(title=dict(text="Residual (bp)   ↑ cheap · ↓ rich", font=dict(size=10, color=theme.MUTED)))
    _title(fig, f"Actual − {model} fair value · label = z-score · colour at |z| ≥ 1, strong at ≥ 2")
    fig = _layout(fig, height=360)
    fig.update_layout(hovermode="closest", bargap=0.25)
    return fig


def history_figure(resid: pd.Series, z: pd.Series, tenor: str, z_window: int, z_min_obs: int,
                   asof: pd.Timestamp | None = None) -> go.Figure:
    resid = resid.dropna()
    if resid.empty:
        return empty_figure("No residual history")
    roll = resid.rolling(z_window, min_periods=z_min_obs)
    mu, sd = roll.mean(), roll.std()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    x = resid.index
    for k, fill in ((2, BAND_2), (1, BAND_1)):
        fig.add_trace(go.Scatter(x=x, y=mu + k * sd, mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=mu - k * sd, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=fill, name=f"±{k}σ", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=mu, mode="lines", name="Rolling mean", line=dict(color=theme.MUTED, width=1),
                             hovertemplate="%{y:+.1f} bp<extra>Mean</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=resid, mode="lines", name="Residual", line=dict(color=ACTUAL, width=1.6),
                             hovertemplate="%{y:+.1f} bp<extra>Residual</extra>"), row=1, col=1)
    zz = z.reindex(x)
    fig.add_trace(go.Scatter(x=x, y=zz, mode="lines", name="z-score", line=dict(color=FAIR, width=1.4),
                             hovertemplate="%{y:+.2f}<extra>z</extra>"), row=2, col=1)
    for level, dash in ((0, "solid"), (1, "dot"), (-1, "dot"), (2, "dash"), (-2, "dash")):
        fig.add_hline(y=level, line=dict(color=theme.MUTED, width=1, dash=dash), row=2, col=1)
    if asof is not None:
        fig.add_vline(x=asof, line=dict(color=theme.FONT_COLOR, width=1, dash="dot"))
    fig.update_yaxes(title=dict(text="Residual (bp)", font=dict(size=10, color=theme.MUTED)), row=1, col=1)
    fig.update_yaxes(title=dict(text="z", font=dict(size=10, color=theme.MUTED)), row=2, col=1)
    _title(fig, f"{tenor} residual, point-in-time · bands = rolling {z_window}d mean ± σ")
    return _legend(_layout(fig, height=420))


def fly_figure(s: pd.DataFrame, label: str, z_window: int, asof: pd.Timestamp | None = None) -> go.Figure:
    """The PCA fly's fair-value dislocation over time (bp per unit belly DV01) with ±1σ/±2σ bands, and
    its z-score below."""
    hidden = int(s["hidden"].sum()) if "hidden" in s else 0
    v = s["value"].where(~s["hidden"]).dropna() if hidden else (s["value"].dropna() if not s.empty
                                                                else pd.Series(dtype=float))
    if v.empty:
        return empty_figure("No fly history (need PCA hedge ratios for these points)")
    roll = v.rolling(z_window, min_periods=max(20, z_window // 4))
    mu, sd = roll.mean(), roll.std()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.06)
    for k, fill in ((2, BAND_2), (1, BAND_1)):
        fig.add_trace(go.Scatter(x=v.index, y=mu + k * sd, mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=v.index, y=mu - k * sd, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=fill, name=f"±{k}σ", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v, mode="lines", name="Fly dislocation", line=dict(color=ACTUAL, width=1.6),
                             hovertemplate="%{y:+.2f} bp<extra>Fly</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=s.index, y=s["z"], mode="lines", name="z-score", line=dict(color=FAIR, width=1.4),
                             hovertemplate="%{y:+.2f}<extra>z</extra>"), row=2, col=1)
    for level, dash in ((0, "solid"), (1, "dot"), (-1, "dot"), (2, "dash"), (-2, "dash")):
        fig.add_hline(y=level, line=dict(color=theme.MUTED, width=1, dash=dash), row=2, col=1)
    if asof is not None:
        fig.add_vline(x=asof, line=dict(color=theme.FONT_COLOR, width=1, dash="dot"))
    fig.update_yaxes(title=dict(text="bp per unit belly DV01", font=dict(size=10, color=theme.MUTED)), row=1, col=1)
    fig.update_yaxes(title=dict(text="z", font=dict(size=10, color=theme.MUTED)), row=2, col=1)
    note = f" · {hidden} day{'s' if hidden != 1 else ''} hidden (wings couldn't hedge, leverage > 10x)" \
        if hidden else ""
    _title(fig, f"{label} · fair-value dislocation with each day's PCA weights{note}")
    return _legend(_layout(fig, height=420))


def loadings_figure(snap: pd.DataFrame, explained: pd.Series | None = None) -> go.Figure:
    pcs = [c for c in snap.columns if c.startswith("PC")] if not snap.empty else []
    if not pcs:
        return empty_figure("No loadings")
    fig = go.Figure()
    for i, pc in enumerate(pcs):
        share = f" · {explained[pc]:.1%}" if explained is not None and pc in explained else ""
        name = {"PC1": "PC1 level", "PC2": "PC2 slope", "PC3": "PC3 curvature"}.get(pc, pc) + share
        fig.add_trace(go.Scatter(x=snap["years"], y=snap[pc], mode="lines+markers", name=name,
                                 line=dict(color=PC_COLOURS[i % len(PC_COLOURS)], width=2),
                                 marker=dict(size=8, line=dict(color="#fff", width=2)),
                                 hovertemplate="%{y:+.3f}<extra>" + pc + "</extra>"))
    fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1))
    _tenor_axis(fig, snap)
    fig.update_yaxes(title=dict(text="Loading", font=dict(size=10, color=theme.MUTED)))
    _title(fig, "PCA loadings on the as-of date · legend = share of variance")
    return _legend(_layout(fig, height=420))


def scores_figure(scores: pd.DataFrame, asof: pd.Timestamp | None = None) -> go.Figure:
    if scores is None or scores.empty:
        return empty_figure("No factor scores")
    pcs = list(scores.columns)
    labels = {"PC1": "PC1 level", "PC2": "PC2 slope", "PC3": "PC3 curvature"}
    fig = make_subplots(rows=1, cols=len(pcs), horizontal_spacing=0.05,
                        subplot_titles=[labels.get(p, p) for p in pcs])
    for i, pc in enumerate(pcs):
        fig.add_trace(go.Scatter(x=scores.index, y=scores[pc], mode="lines", name=pc,
                                 line=dict(color=PC_COLOURS[i % len(PC_COLOURS)], width=1.5),
                                 hovertemplate="%{y:+.1f} bp<extra>" + pc + "</extra>"), row=1, col=i + 1)
        fig.add_hline(y=0, line=dict(color=theme.MUTED, width=1), row=1, col=i + 1)
        if asof is not None:
            fig.add_vline(x=asof, line=dict(color=theme.FONT_COLOR, width=1, dash="dot"), row=1, col=i + 1)
    fig.update_annotations(font=dict(size=11, color=theme.FONT_COLOR))
    fig.update_yaxes(title=dict(text="Score (bp vs window mean)", font=dict(size=10, color=theme.MUTED)),
                     row=1, col=1)
    fig = _layout(fig, height=300)
    fig.update_layout(margin=dict(l=50, r=20, t=40, b=20))
    return fig
