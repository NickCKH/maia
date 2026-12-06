"""Standalone HTML report for the PSMMT momentum backtest (one file, opens offline in any browser).

Layout: header with the rules and assumptions; an overview table and the cumulative P&L of each
section; then one section each for Rates, FX and Equity & commodity with headline figures, cumulative
P&L, P&L by asset, a per-asset table and the full trade log (collapsed).
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from maia.backtest.psmmt import SECTION_ORDER, BacktestParams, BacktestResult, asset_table, section_summary
from maia.dashboard import theme

SECTION_COLOURS = {"Rates": "#257de0", "FX": "#f47230", "Equity & commodity": "#00b894"}  # fixed order


# ------------------------------------------------------------------------------------------ formatting
def usd(v: float, signed: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    sign = ("+" if v > 0 else "−" if v < 0 else "") if signed else ("−" if v < 0 else "")
    a = abs(v)
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.2f}mm"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.0f}k"
    return f"{sign}${a:,.0f}"


def pct(v: float) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:.0%}"


def num(v: float, d: int = 2) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:,.{d}f}"


def _cls(v: float) -> str:
    return "pos" if np.isfinite(v) and v > 0 else "neg" if np.isfinite(v) and v < 0 else ""


def _layout(fig: go.Figure, height: int, title: str) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=50, b=40), paper_bgcolor="#fff", plot_bgcolor="#fff",
                      font=dict(family=theme.FONT_FAMILY, size=11, color=theme.FONT_COLOR),
                      title=dict(text=title, x=0.01, xanchor="left", font=dict(size=13)), hovermode="x unified")
    fig.update_xaxes(gridcolor=theme.GRID, zerolinecolor=theme.GRID)
    fig.update_yaxes(gridcolor=theme.GRID, zerolinecolor="#B0BEC5")
    return fig


def _unit(values) -> tuple[float, str, str]:
    """(divisor, suffix, tick format) so an axis reads in $k or $mm."""
    vals = np.asarray(values, dtype=float)
    span = float(np.nanmax(np.abs(vals))) if vals.size and np.isfinite(vals).any() else 0.0
    return (1e6, "mm", ",.1f") if span >= 1e6 else (1e3, "k", ",.0f")


def _fig_html(fig: go.Figure, first: bool) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=first, config={"displaylogo": False, "responsive": True})


# ---------------------------------------------------------------------------------------------- charts
def cumulative_figure(res: BacktestResult, sections: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    series = {}
    for s in sections:
        d = res.daily(s)
        if not d.empty:
            series[s] = d.loc[res.start:].sum(axis=1).cumsum()
    div, suffix, fmt = _unit(np.concatenate([c.to_numpy() for c in series.values()]) if series else [])
    for s, cum in series.items():
        fig.add_trace(go.Scatter(x=cum.index, y=cum.to_numpy() / div, mode="lines", name=s,
                                 line=dict(color=SECTION_COLOURS.get(s, theme.ACCENT), width=2),
                                 hovertemplate=f"$%{{y:{fmt}}}{suffix}<extra>{html.escape(s)}</extra>"))
    fig.add_hline(y=0, line=dict(color="#B0BEC5", width=1))
    _layout(fig, 360, title)
    fig.update_yaxes(tickformat=fmt, tickprefix="$", ticksuffix=suffix)
    fig.update_layout(showlegend=len(series) > 1,
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"))
    return fig


def asset_bar_figure(tab: pd.DataFrame, title: str) -> go.Figure:
    t = tab.sort_values("pnl")
    vals = t["pnl"].to_numpy(dtype=float)
    div, suffix, fmt = _unit(vals)
    fig = go.Figure(go.Bar(
        x=vals / div, y=t["name"], orientation="h",
        marker=dict(color=[theme.UP if v > 0 else theme.DOWN for v in vals], line=dict(color="#fff", width=1)),
        customdata=np.c_[t["trades"].to_numpy(), t["hit_rate"].to_numpy()],
        hovertemplate=f"%{{y}}: $%{{x:{fmt}}}{suffix} · %{{customdata[0]}} trades · hit %{{customdata[1]:.0%}}"
                      "<extra></extra>"))
    _layout(fig, max(260, 22 * len(t) + 80), title)
    fig.update_xaxes(tickformat=fmt, tickprefix="$", ticksuffix=suffix)
    fig.update_layout(hovermode="closest", bargap=0.25)
    return fig


# ---------------------------------------------------------------------------------------------- tables
def _table(df: pd.DataFrame, cols: list[tuple[str, str, callable]], cls: str = "") -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for _, h, _ in cols)
    body = []
    for _, r in df.iterrows():
        cells = []
        for key, _, f in cols:
            v = r[key]
            c = _cls(v) if key in ("pnl", "avg_trade", "sharpe", "total_pnl", "long_pnl", "short_pnl", "lag1_pnl") \
                and isinstance(v, (int, float, np.floating)) else ""
            cells.append(f'<td class="{c}">{html.escape(f(v)) if f else html.escape(str(v))}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def _tile(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return (f'<div class="tile"><div class="tile-label">{html.escape(label)}</div>'
            f'<div class="tile-value {cls}">{html.escape(value)}</div>'
            f'<div class="tile-sub">{html.escape(sub)}</div></div>')


ASSET_COLS = [("name", "Asset", None), ("type", "Type", None), ("pnl", "P&L", usd), ("trades", "Trades", None),
              ("hit_rate", "Hit rate", pct), ("sharpe", "Sharpe", num), ("max_dd", "Max drawdown", usd),
              ("avg_trade", "Avg trade", usd), ("avg_win", "Avg win", usd), ("avg_loss", "Avg loss", usd),
              ("profit_factor", "Profit factor", num), ("avg_days", "Avg days held", lambda v: num(v, 1)),
              ("time_in_market", "Time in market", pct), ("long_pnl", "Long P&L", usd),
              ("short_pnl", "Short P&L", usd)]

TRADE_COLS = [("name", "Asset", None), ("side", "Side", None), ("entry_date", "Entry", lambda v: f"{v:%d %b %Y}"),
              ("exit_date", "Exit", lambda v: f"{v:%d %b %Y}"), ("days", "Days", None),
              ("entry_grade", "Entry grade", lambda v: num(v, 0)), ("entry_px", "Entry", lambda v: num(v, 4)),
              ("exit_px", "Exit", lambda v: num(v, 4)), ("pnl", "P&L", usd),
              ("exit_reason", "Exit reason", lambda v: "open (marked)" if v == "open" else str(v))]

OVERVIEW_COLS = [("section", "Section", None), ("total_pnl", "Total P&L", usd), ("trades", "Trades", None),
                 ("hit_rate", "Hit rate", pct), ("avg_sharpe", "Avg Sharpe (per asset)", num),
                 ("portfolio_sharpe", "Section Sharpe", num), ("max_dd", "Max drawdown", usd),
                 ("profit_factor", "Profit factor", num), ("avg_trade", "Avg trade", usd),
                 ("avg_days", "Avg days held", lambda v: num(v, 1)), ("lag1_pnl", "P&L if traded next close", usd)]


# ---------------------------------------------------------------------------------------------- report
def short_rule(p: BacktestParams) -> str:
    entry = f"grade crosses {p.threshold:g}" if p.entry == "cross" else f"grade ≥ {p.threshold:g}"
    return entry + (f", cut on −{p.drop:g} from peak" if p.drop is not None else "")


def rule_text(p: BacktestParams) -> str:
    side = "long when the trend is Bull, short when Bear"
    if p.entry == "cross":
        entry = (f"Open a trade at a close where the grade crosses {p.threshold:g} (previous close below "
                 f"{p.threshold:g}), {side}. A new trade always needs a fresh cross.")
    else:
        entry = f"Hold a position while the grade is ≥ {p.threshold:g}, {side}."
    cuts = [f"the grade closes below {p.threshold:g}"]
    if p.drop is not None:
        cuts.append(f"the grade closes {p.drop:g}+ points below its highest close since entry")
    cuts.append("the trend flips" + (" (close and reverse if the grade is still high)" if p.entry == "level" else ""))
    return f"{entry} Cut the trade at the first close where " + ", or ".join(cuts) + "."


CSS = """
body{margin:0;background:#F2F3F5;color:#263238;font-family:Poppins,'Segoe UI',sans-serif;font-size:13px}
header{background:#37474F;color:#fff;padding:18px 28px}
header h1{margin:0 0 4px;font-size:22px;font-weight:600}
header .sub{color:#CFD8DC;font-size:12px}
main{padding:16px 28px 40px;max-width:1500px}
.panel{background:#fff;border:1px solid #E0E4E8;border-radius:6px;padding:14px 16px;margin-top:14px}
h2{font-size:17px;margin:26px 0 0;font-weight:600}
h3{font-size:13px;margin:0 0 8px;font-weight:600;color:#546E7A;text-transform:uppercase;letter-spacing:.5px}
.rules{columns:2;column-gap:32px;margin:0;padding-left:18px;line-height:1.55}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-top:14px}
.tile{background:#fff;border:1px solid #E0E4E8;border-radius:6px;padding:10px 12px}
.tile-label{font-size:10px;text-transform:uppercase;letter-spacing:.6px;color:#90A4AE}
.tile-value{font-size:22px;font-weight:600;margin-top:2px}
.tile-sub{font-size:11px;color:#90A4AE;min-height:14px}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:14px}
table{border-collapse:collapse;width:100%;font-size:12px}
th{text-align:right;font-weight:600;color:#546E7A;border-bottom:2px solid #E0E4E8;padding:6px 8px;white-space:nowrap}
td{text-align:right;padding:5px 8px;border-bottom:1px solid #EEF0F2;white-space:nowrap}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
tbody tr:hover{background:#F7F9FA}
.pos{color:#2E7D32}.neg{color:#C62828}
details summary{cursor:pointer;font-weight:600;color:#37474F;margin:4px 0}
.scroll{max-height:520px;overflow:auto}
.note{color:#78909C;font-size:12px;line-height:1.5}
"""


def build_report(res: BacktestResult, lagged: BacktestResult | None = None,
                 title: str = "PSMMT momentum backtest") -> str:
    p = res.params
    overview = []
    for s in SECTION_ORDER:
        row = section_summary(res, s)
        if row["assets"] == 0:
            continue
        row["lag1_pnl"] = section_summary(lagged, s)["total_pnl"] if lagged is not None else np.nan
        overview.append(row)
    ov = pd.DataFrame(overview)
    sections = list(ov["section"]) if len(ov) else []
    total = float(ov["total_pnl"].sum()) if len(ov) else 0.0

    parts = [f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<link rel="stylesheet" href="{theme.FONT_URL}"><style>{CSS}</style></head><body>
<header><h1>{html.escape(title)}</h1>
<div class="sub">{res.start:%d %b %Y} – {res.end:%d %b %Y} · {len(res.assets)} assets · {html.escape(short_rule(p))} ·
generated {pd.Timestamp.now():%d %b %Y %H:%M}</div></header><main>"""]

    rules = [
        f"Signal: each day's PSMMT momentum grade and trend, computed as the screener would have shown them "
        f"that day (daily closes, trailing {p.lookback_years}y window, nothing from later days).",
        rule_text(p),
        f"Executed at the close of the signal day{'' if p.lag == 0 else f' + {p.lag}'} (the overview also shows "
        "the P&L if executed a close later).",
        f"Rates and curves: ${p.rates_dv01:,.0f} DV01 per bp of the series (long = positioned for the series to "
        "rise; for a rate, paying fixed).",
        f"FX (spot and outright forwards): ${p.fx_notional / 1e6:,.0f}mm USD against the local currency, P&L "
        "converted to USD. HKD forward points: pips on the same notional, converted at USDHKD spot.",
        f"Equity indices and Brent: ${p.other_notional / 1e6:,.0f}mm notional, P&L = % move × notional "
        "(currency-hedged).",
        "No transaction costs, carry, roll or funding. Open trades are marked at the last close.",
        "Sharpe: annualised (√252) on daily P&L over the whole window, flat days count as zero. "
        "'Avg Sharpe' averages the assets that traded; 'Section Sharpe' is for the section's combined P&L.",
    ]
    parts.append('<div class="panel"><h3>Rules and assumptions</h3><ul class="rules">'
                 + "".join(f"<li>{html.escape(r)}</li>" for r in rules) + "</ul></div>")

    parts.append('<div class="tiles">' + _tile("Total P&L", usd(total), "all sections", _cls(total))
                 + "".join(_tile(f"{r['section']} P&L", usd(r["total_pnl"]),
                                 f"{int(r['trades'])} trades · hit {pct(r['hit_rate'])}", _cls(r["total_pnl"]))
                           for _, r in ov.iterrows()) + "</div>")
    figs = [cumulative_figure(res, sections, "Cumulative P&L by section")]
    parts.append('<div class="panel">' + _table(ov, OVERVIEW_COLS) + "</div>")
    parts.append('<div class="panel">' + _fig_html(figs[0], True) + "</div>")

    trades = res.trades
    for s in sections:
        row = ov.set_index("section").loc[s]
        tab = asset_table(res, s)
        tr = trades[trades["section"] == s].sort_values("entry_date", ascending=False)
        parts.append(f"<h2>{html.escape(s)}</h2>")
        parts.append('<div class="tiles">'
                     + _tile("Total P&L", usd(row["total_pnl"]), f"{int(row['assets_traded'])} of "
                             f"{int(row['assets'])} assets traded", _cls(row["total_pnl"]))
                     + _tile("Trades", f"{int(row['trades']):,}", f"avg {num(row['avg_days'], 1)} days held")
                     + _tile("Hit rate", pct(row["hit_rate"]), f"avg win {usd(row['avg_win'])} · loss "
                             f"{usd(row['avg_loss'])}")
                     + _tile("Avg Sharpe", num(row["avg_sharpe"]), "per asset, assets that traded",
                             _cls(row["avg_sharpe"]))
                     + _tile("Section Sharpe", num(row["portfolio_sharpe"]), "combined daily P&L",
                             _cls(row["portfolio_sharpe"]))
                     + _tile("Max drawdown", usd(row["max_dd"]), "combined P&L, peak to trough", "neg")
                     + _tile("Profit factor", num(row["profit_factor"]), "gross wins / gross losses")
                     + _tile("Long / short", f"{usd(row['long_pnl'])} / {usd(row['short_pnl'])}", "P&L by side")
                     + _tile("Exits", f"{int(row['exit_below'])} / {int(row['exit_drop'])} / {int(row['exit_flip'])}",
                             f"below {p.threshold:g} / fell {p.drop:g} from peak / trend flip"
                             if p.drop is not None else f"below {p.threshold:g} / – / trend flip")
                     + _tile("Time in market", pct(row["avg_time_in_market"]), "avg share of days with a position")
                     + _tile("If traded next close", usd(row["lag1_pnl"]), "one-day execution delay",
                             _cls(row["lag1_pnl"]))
                     + "</div>")
        parts.append('<div class="grid2"><div class="panel">'
                     + _fig_html(cumulative_figure(res, [s], f"{s}: cumulative P&L"), False)
                     + '</div><div class="panel">' + _fig_html(asset_bar_figure(tab, f"{s}: P&L by asset"), False)
                     + "</div></div>")
        parts.append('<div class="panel"><h3>By asset</h3><div class="scroll">' + _table(tab, ASSET_COLS)
                     + "</div></div>")
        parts.append(f'<div class="panel"><details><summary>Trade log ({len(tr)} trades, newest first)</summary>'
                     f'<div class="scroll">{_table(tr, TRADE_COLS)}</div></details></div>')

    notes = [f"{k}: {v}" for k, v in {**res.notes, **res.skipped}.items()]
    if notes:
        parts.append('<div class="panel"><h3>Notes</h3><div class="note">'
                     + "<br>".join(html.escape(n) for n in notes) + "</div></div>")
    parts.append("</main></body></html>")
    return "".join(parts)


def write_report(res: BacktestResult, path: Path, lagged: BacktestResult | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(res, lagged), encoding="utf-8")
    return path
