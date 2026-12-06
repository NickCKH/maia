"""Standalone HTML report for the forward-fly backtest (PCA- vs NSS-weighted), styled like the PSMMT report."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from maia.backtest.flies import SCHEMES, FlyResult, event_count, summary
from maia.backtest.report import CSS, _cls, _fig_html, _layout, _table, _tile, _unit, num, pct, usd
from maia.dashboard import theme

SCHEME_COLOURS = {"pca": "#257de0", "nss": "#f47230"}


def _cum_figure(res: FlyResult) -> go.Figure:
    fig = go.Figure()
    cums = {s: res.daily[s].cumsum() for s in SCHEMES if s in res.daily}
    div, suffix, fmt = _unit(np.concatenate([c.to_numpy() for c in cums.values()]) if cums else [])
    for s, c in cums.items():
        fig.add_trace(go.Scatter(x=c.index, y=c.to_numpy() / div, mode="lines", name=SCHEMES[s],
                                 line=dict(color=SCHEME_COLOURS[s], width=2),
                                 hovertemplate=f"$%{{y:{fmt}}}{suffix}<extra>{s.upper()}</extra>"))
    fig.add_hline(y=0, line=dict(color="#B0BEC5", width=1))
    _layout(fig, 360, "Cumulative gross P&L")
    fig.update_yaxes(tickformat=fmt, tickprefix="$", ticksuffix=suffix)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"))
    return fig


SUMMARY_COLS = [("scheme", "Weighting", None), ("trades", "Trades", None), ("events", "Distinct signal days", None),
                ("total_pnl", "Gross P&L", usd), ("net@0.1bp", "Net @0.1bp", usd), ("net@0.2bp", "Net @0.2bp", usd),
                ("lag1_pnl", "Gross if entered next close", usd), ("hit_rate", "Hit rate", pct),
                ("avg_trade", "Avg trade", usd), ("sharpe", "Sharpe", num), ("max_dd", "Max drawdown", usd),
                ("avg_days", "Avg days held", lambda v: num(v, 1)), ("avg_half_life", "Avg half-life (d)",
                                                                      lambda v: num(v, 1)),
                ("avg_par_legs", "Par DV01 per belly DV01", lambda v: num(v, 1))]

TRADE_COLS = [("fly", "Fly", None), ("side", "Side", None), ("signal_date", "Signal", lambda v: f"{v:%d %b %Y}"),
              ("entry_date", "Entry", lambda v: f"{v:%d %b %Y}"), ("days", "Days", None),
              ("score", "Score", lambda v: num(v, 1)), ("half_life", "Half-life (d)", lambda v: num(v, 1)),
              ("w_left", "w left", lambda v: num(v, 2)), ("w_right", "w right", lambda v: num(v, 2)),
              ("entry_value_bp", "Fly resid (bp)", lambda v: num(v, 1)), ("mean_bp", "Mean (bp)", lambda v: num(v, 1)),
              ("exit_value_bp", "Exit resid (bp)", lambda v: num(v, 1)), ("pnl", "P&L", usd),
              ("net@0.2bp", "Net @0.2bp", usd), ("exit_reason", "Exit", None)]


def build_report(res: FlyResult, lagged: FlyResult | None = None, grid: pd.DataFrame | None = None,
                 title: str = "SOFR forward flies: NSS-residual signal, PCA- vs NSS-weighted") -> str:
    p = res.params
    rows = []
    for s in SCHEMES:
        sm = summary(res, s)
        sm["events"] = event_count(res.trades[res.trades["scheme"] == s]) if len(res.trades) else 0
        sm["lag1_pnl"] = summary(lagged, s)["total_pnl"] if lagged is not None else np.nan
        rows.append(sm)
    ov = pd.DataFrame(rows)
    hl = "no half-life filter" if p.max_half_life is None else f"half-life ≤ {p.max_half_life:g} days"
    parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<link rel="stylesheet" href="{theme.FONT_URL}"><style>{CSS}</style></head><body>
<header><h1>{html.escape(title)}</h1>
<div class="sub">{res.start:%d %b %Y} – {res.end:%d %b %Y} · 12 adjacent forward flies ·
|score| ≥ {p.z_entry:g} · {hl} · ${p.dv01:,.0f} belly DV01 · generated {pd.Timestamp.now():%d %b %Y %H:%M}</div>
</header><main>"""]

    rules = [
        "Data: raw SOFR par swaps through the real-time bad-print filter (no hindsight); forwards on the node grid "
        "(1y1y … 25y5y) bootstrapped from them.",
        "Fair value: a Nelson-Siegel-Svensson curve fitted each day to that day's curve; residual = actual forward − "
        "NSS fair forward (bp); each point's z-score vs its own trailing year.",
        f"Signal: score = z(belly) − z(left wing) − z(right wing) on adjacent forwards; enter when |score| ≥ "
        f"{p.z_entry:g}. Score > 0 (belly cheap, wings rich): receive the belly and pay the wings; < 0: the reverse.",
        "PCA-weighted: belly +1, wings sized for zero exposure to the day's raw PC1 and PC2 (rolling 261-day PCA of "
        "the forwards). NSS-weighted: wings sized for zero exposure to the NSS level and slope factors (b0, b1) of "
        "the day's fitted curve. Weights fixed at entry; flies whose wings can't hedge (sum |w| > "
        f"{p.max_leverage:g}) are skipped.",
        f"Half-life: the fly's residual with the entry weights over the trailing {p.hl_window} days, AR(1) fit, "
        f"half-life = ln2 / −ln ρ; enter only if mean-reverting and {hl}.",
        f"Exit at the first close where the fly's residual is back at its trailing mean, or after 2 × half-life "
        f"(at most {p.max_hold} days). Entry at the signal day's close{'' if p.lag == 0 else f' + {p.lag}'}.",
        "P&L from the actual forward-rate moves with the entry weights. No carry or roll. Costs: each fly "
        "replicated with par swaps (Σ |par DV01| per unit belly DV01, from the bootstrap) × the par bid/offer, "
        "round trip.",
    ]
    parts.append('<div class="panel"><h3>Rules and assumptions</h3><ul class="rules">'
                 + "".join(f"<li>{html.escape(r)}</li>" for r in rules) + "</ul></div>")

    # Read-this-first: facts the numbers depend on
    n_ev = max(ov["events"]) if len(ov) else 0
    warn = [f"{int(ov['trades'].max())} trades over {(res.end - res.start).days / 365.25:.0f} years come from "
            f"{n_ev} distinct signal days: adjacent flies share points, so one dislocated forward triggers "
            "several flies at once. The independent sample is small."]
    if lagged is not None:
        warn.append("Entering one close after the signal: " + ", ".join(
            f"{r['scheme'].split(' ')[0]} {usd(r['total_pnl'])} → {usd(r['lag1_pnl'])}" for _, r in ov.iterrows())
            + " gross. Much of the edge arrives on the first day.")
    med_hl = res.trades["half_life"].median() if len(res.trades) else np.nan
    warn.append(f"Median half-life at entry {num(med_hl, 1)} days: the half-life cap rarely binds; stretched "
                "residuals revert within days.")
    parts.append('<div class="panel"><h3>Read this first</h3><ul class="rules">'
                 + "".join(f"<li>{html.escape(w)}</li>" for w in warn) + "</ul></div>")

    parts.append('<div class="tiles">' + "".join(
        _tile(f"{r['scheme'].split(' ')[0]} gross P&L", usd(r["total_pnl"]),
              f"{int(r['trades'])} trades · hit {pct(r['hit_rate'])}", _cls(r["total_pnl"]))
        + _tile(f"{r['scheme'].split(' ')[0]} net @0.2bp", usd(r["net@0.2bp"]), "par-swap bid/offer, round trip",
                _cls(r["net@0.2bp"]))
        for _, r in ov.iterrows()) + "</div>")
    parts.append('<div class="panel"><div class="scroll">' + _table(ov, SUMMARY_COLS) + "</div></div>")
    parts.append('<div class="panel">' + _fig_html(_cum_figure(res), True) + "</div>")

    if grid is not None and len(grid):
        net = [c for c in grid.columns if c.startswith("net@")][0]
        g = grid.pivot_table(index=["z_entry", "max_half_life", "lag"], columns="scheme",
                             values=["trades", "total_pnl", net, "hit_rate"]).reset_index()
        g.columns = [" ".join(str(x) for x in c if x).strip() for c in g.columns]
        cols = [("z_entry", "|score| ≥", lambda v: num(v, 0)), ("max_half_life", "Half-life cap", None),
                ("lag", "Entry lag", None)]
        for s in SCHEMES:
            cols += [(f"trades {s}", f"{s.upper()} trades", lambda v: f"{int(v)}"),
                     (f"total_pnl {s}", f"{s.upper()} gross", usd), (f"{net} {s}", f"{s.upper()} {net}", usd),
                     (f"hit_rate {s}", f"{s.upper()} hit", pct)]
        parts.append('<div class="panel"><h3>Sensitivity: threshold × half-life cap × entry lag</h3>'
                     '<div class="scroll">' + _table(g, cols) + "</div></div>")

    tr = res.trades
    for s in SCHEMES:
        t = tr[tr["scheme"] == s] if len(tr) else tr
        if t.empty:
            continue
        by_fly = t.groupby("fly", sort=False).agg(trades=("pnl", "size"), pnl=("pnl", "sum"),
                                                  hit=("pnl", lambda x: (x > 0).mean()),
                                                  net=("net@0.2bp", "sum"), days=("days", "mean")).reset_index()
        parts.append(f"<h2>{html.escape(SCHEMES[s])}</h2>")
        parts.append('<div class="panel"><h3>By fly</h3>' + _table(by_fly, [
            ("fly", "Fly", None), ("trades", "Trades", None), ("pnl", "Gross P&L", usd), ("net", "Net @0.2bp", usd),
            ("hit", "Hit rate", pct), ("days", "Avg days", lambda v: num(v, 1))]) + "</div>")
        parts.append(f'<div class="panel"><details><summary>Trade log ({len(t)} trades)</summary><div class="scroll">'
                     + _table(t.sort_values("signal_date"), TRADE_COLS) + "</div></details></div>")
    parts.append("</main></body></html>")
    return "".join(parts)


def _plain_usd(v) -> str:
    return usd(v).replace("−", "-")


def build_text(res: FlyResult, lagged: FlyResult | None = None, grid: pd.DataFrame | None = None) -> str:
    """Plain-text version of the report (ASCII, fixed-width tables): rules, results, sensitivity, by fly,
    trade log. Holds no market rate levels, only residuals (bp), weights and P&L."""
    p = res.params
    hl = "none" if p.max_half_life is None else f"{p.max_half_life:g} days"
    out = [
        "SOFR forward flies: NSS-residual signal, PCA- vs NSS-weighted",
        "=" * 64,
        f"Window          {res.start:%Y-%m-%d} to {res.end:%Y-%m-%d}",
        "Flies           12 adjacent forwards on the node grid (1y1y ... 25y5y)",
        f"Entry           |z(belly) - z(left) - z(right)| >= {p.z_entry:g} on NSS residual z-scores",
        f"Half-life cap   {hl} (AR(1) on the fly residual, trailing {p.hl_window} days)",
        f"Exit            back at the trailing mean, or 2 x half-life (max {p.max_hold} days)",
        f"Entry close     signal day + {p.lag}",
        f"Size            ${p.dv01:,.0f} per bp on the belly; weights fixed at entry",
        "Weights         PCA: zero raw PC1/PC2 (rolling 261d PCA of forwards); "
        "NSS: zero NSS level/slope (b0, b1)",
        "Costs           par-swap replication (sum |par DV01| per belly DV01) x bid/offer, round trip",
        "Data            raw SOFR par swaps, real-time bad-print filter (no hindsight); no carry or roll",
        "",
        "RESULTS",
        "-" * 64,
    ]
    rows = []
    for s in SCHEMES:
        sm = summary(res, s)
        t = res.trades[res.trades["scheme"] == s] if len(res.trades) else res.trades
        rows.append({
            "scheme": s.upper(), "trades": sm["trades"], "days": event_count(t),
            "gross": _plain_usd(sm["total_pnl"]), "net@0.1bp": _plain_usd(sm["net@0.1bp"]),
            "net@0.2bp": _plain_usd(sm["net@0.2bp"]),
            "gross lag+1": _plain_usd(summary(lagged, s)["total_pnl"]) if lagged is not None else "-",
            "hit": f"{sm['hit_rate']:.0%}" if np.isfinite(sm["hit_rate"]) else "-",
            "avg trade": _plain_usd(sm["avg_trade"]), "sharpe": f"{sm['sharpe']:.2f}",
            "max dd": _plain_usd(sm["max_dd"]), "avg days": f"{sm['avg_days']:.1f}",
            "avg HL": f"{sm['avg_half_life']:.1f}", "par legs": f"{sm['avg_par_legs']:.1f}"})
    out.append(pd.DataFrame(rows).to_string(index=False))
    out.append("(days = distinct signal days; par legs = par-swap DV01 per unit belly DV01)")
    if grid is not None and len(grid):
        net = [c for c in grid.columns if c.startswith("net@")][0]
        g = grid.copy()
        g["gross"] = g["total_pnl"].map(_plain_usd)
        g[net] = g[net].map(_plain_usd)
        g["hit"] = g["hit_rate"].map(lambda v: f"{v:.0%}" if np.isfinite(v) else "-")
        g["scheme"] = g["scheme"].str.upper()
        out += ["", "SENSITIVITY (threshold x half-life cap x entry lag)", "-" * 64,
                g[["z_entry", "max_half_life", "lag", "scheme", "trades", "gross", net, "hit"]]
                .to_string(index=False)]
    tr = res.trades
    for s in SCHEMES:
        t = tr[tr["scheme"] == s] if len(tr) else tr
        if t.empty:
            continue
        by = t.groupby("fly", sort=False).agg(trades=("pnl", "size"), gross=("pnl", "sum"),
                                              net=("net@0.2bp", "sum"), hit=("pnl", lambda x: (x > 0).mean()))
        by["gross"], by["net"] = by["gross"].map(_plain_usd), by["net"].map(_plain_usd)
        by["hit"] = by["hit"].map(lambda v: f"{v:.0%}")
        by = by.rename(columns={"net": "net@0.2bp"})
        log = t.sort_values("signal_date").assign(
            signal=t["signal_date"].dt.strftime("%Y-%m-%d"), entry=t["entry_date"].dt.strftime("%Y-%m-%d"),
            pnl_=t["pnl"].map(_plain_usd), net_=t["net@0.2bp"].map(_plain_usd))
        log = log[["fly", "side", "signal", "entry", "days", "score", "half_life", "w_left", "w_right",
                   "entry_value_bp", "mean_bp", "exit_value_bp", "pnl_", "net_", "exit_reason"]].rename(
            columns={"pnl_": "pnl", "net_": "net@0.2bp", "half_life": "HL", "entry_value_bp": "resid_bp",
                     "exit_value_bp": "exit_bp"})
        out += ["", f"{SCHEMES[s].upper()}", "-" * 64, "By fly:", by.to_string(), "", "Trade log:",
                log.to_string(index=False, float_format=lambda v: f"{v:.2f}")]
    return "\n".join(out) + "\n"


def write_report(res: FlyResult, path: Path, lagged: FlyResult | None = None, grid: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(res, lagged, grid), encoding="utf-8")
    path.with_suffix(".txt").write_text(build_text(res, lagged, grid), encoding="utf-8")
    return path
