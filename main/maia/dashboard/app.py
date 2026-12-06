"""Dash app factory. Pages register themselves with dash.register_page when imported, so
adding a page = add a module under dashboard/pages and import it in create_app.

Header: the maia title, then the section buttons:
* PSMMT        -> "/" the screener (same window)
* Seasonality  -> "/seasonality" in its own browser window (reused on later clicks)
* RatesRV      -> "/ratesrv" PCA rich/cheap on swap curves, in its own browser window (reused on later clicks)
"/analytics" is the pop-out analytics window, opened from the screener's Analytics button.
"""

from __future__ import annotations

import dash
from dash import Dash, Input, Output, dcc, html

from maia.dashboard import theme

SEASONALITY_WINDOW = "maia-seasonality"  # browser window names: one window per section, reused
RATESRV_WINDOW = "maia-ratesrv"

# Pop-out sections: (button id, label, tooltip, page path, browser window name)
POPOUTS = [
    ("nav-seasonality", "Seasonality ↗", "Open the seasonality scanner in a separate window", "/seasonality",
     SEASONALITY_WINDOW),
    ("nav-ratesrv", "RatesRV ↗", "Open rates relative value (PCA rich/cheap by tenor) in a separate window",
     "/ratesrv", RATESRV_WINDOW),
]


def _header() -> html.Div:
    return html.Div([
        html.Div("maia", className="maia-title"),
        html.Nav([
            dcc.Link("PSMMT", href="/", className="maia-nav-btn", title="Screener (momentum)"),
            *[html.Button(label, id=bid, n_clicks=0, className="maia-nav-btn", title=tip)
              for bid, label, tip, _, _ in POPOUTS],
        ], className="maia-nav"),
        # dummy outputs of the window-opening callbacks
        *[dcc.Store(id=f"{bid}-opened") for bid, *_ in POPOUTS],
    ], className="maia-header")


def create_app() -> Dash:
    app = Dash(__name__, use_pages=True, pages_folder="", title="maia",
               external_stylesheets=[theme.FONT_URL], suppress_callback_exceptions=True)
    from maia.dashboard.pages import analytics, ratesrv, screener, seasonality  # noqa: F401 - registers the pages

    app.layout = html.Div([_header(), dash.page_container], id="page-root")
    # Runs in the browser, because only the browser can open windows. A second click focuses (and
    # reloads) the same named window instead of opening another.
    for bid, _, _, path, window in POPOUTS:
        app.clientside_callback(
            f"""
            function(n_clicks) {{
                if (!n_clicks) {{ return window.dash_clientside.no_update; }}
                const w = window.open("{path}", "{window}",
                                      "width=1600,height=1000,resizable=yes,scrollbars=yes");
                if (w) {{ w.focus(); }}
                return n_clicks;
            }}
            """,
            Output(f"{bid}-opened", "data"),
            Input(bid, "n_clicks"),
            prevent_initial_call=True,
        )
    return app
