# maia

An asset screener for a cross-asset universe (FX, rates, curves, equity indices, commodities) built on
Plotly Dash. A scheduled refresh job pulls market data into a local parquet store. The dashboard reads only
that store, so it runs without a Bloomberg terminal. It computes the screener for the window chosen
on its time slicer (cached per window). `maia signals` also writes full-history signal tables for
headless use.

```
Bloomberg / other sources ──► maia refresh ──► data/{daily,30min}/<stem>.parquet
                                     │
                                     └──► maia signals ──► data/signals/signals_<freq>.parquet
                                                                   │
                                                 maia serve (Dash) ◄┘
```

## Cloning this repo

No market data is included. Bloomberg's terms don't allow redistributing it, and `data/` is never
committed. To run maia with live data you need a Bloomberg terminal with `blpapi` and `xbbg`. Without
one, you can still read the code and run the test suite, which uses only synthetic data:

```
git clone https://github.com/NickCKH/maia.git
cd maia
python -m venv .venv
.venv\Scripts\pip install -e .[dev]        # Linux/macOS: .venv/bin/pip install -e ".[dev]"
.venv\Scripts\pytest -q
```

This gives you the full dashboard (`maia serve`, then open http://127.0.0.1:6777). With no data, each
page says which command fills it.

To pull live data on a machine with a Bloomberg terminal, install the Bloomberg extras and run the
refresh commands:

```
.venv\Scripts\pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi
.venv\Scripts\pip install -e .[bloomberg]
maia refresh                 # screener (PSMMT): daily + 30min
maia seasonality refresh     # seasonality store
maia ratesrv refresh         # Rates RV curves
```

Released under the MIT licence (see `LICENSE`).

## Repo layout

```
maia/
├── LICENSE                     MIT
├── pyproject.toml              Package metadata, dependencies, `maia` CLI entry point
├── run_maia.bat                Double-click launcher (runs `maia serve` from .venv)
├── run_backtest.bat            Double-click launcher: PSMMT backtest → HTML report in data/backtests/
├── .github/workflows/ci.yml    Lint (ruff) + tests (pytest) on every push. No Bloomberg needed
├── config/                     The universe as data, not code
│   ├── asset_types.yaml        Per-type conventions: change mode (pct / diff), units, scale
│   ├── assets.yaml             One entry per asset: stem, display name, ticker, type, source overrides
│   ├── baskets.yaml            Peer baskets for the Analytics window (by asset type + extra members)
│   ├── ratesrv.yaml            Rates RV curves (tenor → ticker) and panel-cleaning settings
│   ├── seasonality.yaml        Seasonality grading settings, benchmark per asset type, extra benchmark assets
│   └── synthetics.yaml         Assets computed from other assets' legs (spreads, flies)
├── main/maia/
│   ├── __main__.py             `python -m maia` → cli
│   ├── cli.py                  maia refresh | signals | seasonality | ratesrv | serve
│   ├── settings.py             Paths (env-overridable), windows, timezones, MACD params
│   ├── universe.py             Load + validate the YAML into AssetSpec / AssetType objects
│   ├── logging_setup.py        Console INFO + rotating file DEBUG, client-IP tag
│   ├── data/
│   │   ├── sources/            One adapter per data source behind a common interface
│   │   │   ├── base.py         Source protocol: fetch_daily / fetch_bars
│   │   │   └── bloomberg.py    xbbg adapter (imported lazily, so other code doesn't need it)
│   │   ├── store.py            Parquet read/write (atomic), wide price frames, synthetics, freshness
│   │   └── refresh.py          Incremental pull: only fetch what is missing, merge, save
│   ├── backtest/               Signal backtests, separate from the screener (the dashboard never imports it)
│   │   ├── psmmt.py            Momentum-grade strategy: point-in-time grades, trades, daily P&L, metrics
│   │   ├── report.py           Standalone HTML results report
│   │   ├── flies.py            SOFR forward flies: NSS-residual signal, PCA/NSS weights, half-life filter
│   │   └── fly_report.py       HTML report for the fly backtest
│   ├── analytics/              Pure pandas/numpy functions, no Dash imports, unit-tested
│   │   ├── stats.py            z-scores, period changes
│   │   ├── macd.py             compute_macd, detect_crossovers
│   │   ├── momentum.py         Move segmentation + 0-100 momentum grade
│   │   ├── curve_pca.py        Rolling yield-curve PCA: fit, level/slope/curvature factors, 3-PC rebuild, z
│   │   ├── forwards.py         Bootstrap discount factors from par OIS, forward swap rates (e.g. 4y1y)
│   │   ├── nss.py              Nelson-Siegel-Svensson fair-value curve, fitted day by day
│   │   ├── flies.py            PCA-weighted (PC1/PC2-neutral) butterflies: weights, daily fly series
│   │   ├── relationships.py    Correlation / beta / DTW between two assets
│   │   ├── seasonality.py      Calendar-month seasonality grade, -100..+100
│   │   └── spread.py           compute_combo for synthetic instruments
│   ├── ratesrv/
│   │   ├── config.py           Load + validate config/ratesrv.yaml: curves, tenors, panel settings
│   │   ├── data.py             Curve-tenor store refresh → clean date × tenor panels + QC report
│   │   ├── pca.py              Rolling PCA over each panel → scores, loadings, raw eigenvectors (hedges)
│   │   └── fair.py             Fair-value curve per panel (NSS or PCA) → fair value, residuals, z
│   ├── seasonality/
│   │   ├── config.py           Load + validate config/seasonality.yaml, benchmark lookup
│   │   └── build.py            Seasonality store refresh + universe × 12 months → seasonality tables
│   ├── signals/
│   │   ├── registry.py         Each signal declares its columns + compute function
│   │   └── build.py            universe × signals → one signals parquet per frequency
│   └── dashboard/
│       ├── app.py              Dash instance, page container, server entry
│       ├── theme.py            Palette, fonts, grade heat scale
│       ├── charts.py           Price + MACD chart, momentum card
│       ├── data_access.py      In-memory prices (reloaded when files change), windowed signals cache
│       ├── timeslider.py       Time slicer helpers: epoch-minute values, marks, default window
│       ├── assets/slider.js    Slicer knob tooltip formatters (dates, SGT times)
│       ├── assets/style.css    Page styles (Poppins, CSS variables)
│       ├── grid.py             Shared AG Grid formatters / cell styles
│       ├── refresh_job.py      Background Bloomberg refresh behind the Refresh button
│       ├── analytics_data.py   Analytics window payload (cached per asset / timeframe / window)
│       ├── ratesrv_data.py     RatesRV read side: panels + PCA tables (re-read on change), per-tenor snapshot
│       ├── ratesrv_charts.py   RatesRV figures: curve vs fair, residual bars, residual history, loadings, scores
│       └── pages/
│           ├── screener.py     Screener page: filters, AG Grid table, time slicer, detail chart
│           ├── ratesrv.py      /ratesrv: PCA rich/cheap by tenor
│           └── analytics.py    /analytics pop-out: selected asset vs every basket
└── tests/                      Synthetic fixtures. Runs anywhere
```

Not in git (see `.gitignore`): `data/`, `logs/`, `.venv/`. Their locations can be moved with
`MAIA_DATA_DIR` / `MAIA_LOG_DIR`.

## Workflow

| Step | Command | What it does |
|---|---|---|
| Install | `%LOCALAPPDATA%\Programs\Python\Python314\python.exe -m venv .venv --system-site-packages` then `.venv\Scripts\pip install -e .[dev]` | `--system-site-packages` reuses the system xbbg/blpapi install |
| Pull data | `maia refresh` | Pulls daily + 30min for every asset in `config/assets.yaml`, then rebuilds signals |
| Rebuild signals only | `maia signals` | Recomputes `signals_<freq>.parquet` from the stored prices |
| Seasonality | `maia seasonality refresh` or `run_seasonality.bat` | Pulls 11y of daily data into the separate seasonality store, then grades every month |
| Re-grade seasonality only | `maia seasonality build [--asof YYYY-MM-DD]` | Recomputes the seasonality tables from the seasonality store |
| Run dashboard | `maia serve` or `run_maia.bat` | Serves on http://127.0.0.1:6777 and opens a browser |
| Test | `pytest` | |

Schedule `maia refresh` with Windows Task Scheduler (e.g. every 30 min in market hours) to keep data live.

## Adding an asset

Add an entry to `config/assets.yaml` and run `maia refresh`. If the asset needs new conventions (units,
whether it can cross zero), add a type to `config/asset_types.yaml`. An unknown type is a startup error,
not a silent default.

## Adding a signal

Write the pure calculation in `analytics/`, then register a `Signal` in `signals/registry.py` with its
columns. The screener table picks the columns up automatically.

## Time slicer

The two-knob slider between the table and the chart sets the data window for the whole page. Every
table column, the momentum card and the chart are computed only from data inside the window, so
MACD, crossovers and z-scores are as of the window end and blind to anything before the start.
Daily-based columns (1D/1W/1M, z-scores) use the daily series cut to the same dates. A z-score is
blank if the window is shorter than its lookback. "Data as of" and stale flags always describe the
full data. The initial window is 1Y (1d) / 1M (30m) ending at the latest bar. An end knob at the
latest bar follows new data as it arrives.

## Analytics window

The **Analytics ↗** button next to the asset name in the momentum card opens a separate browser
window (reused on later clicks) at `/analytics?asset=…&tf=…&start=…&end=…`. It compares the asset
against every member of every basket in `config/baskets.yaml` (Rates, FX OR, FX Points, Equities,
Commods). The asset itself is left out of its own basket. It uses the timeframe and time-slicer
window shown on the dashboard when the button was clicked. Click the button again to refresh it.

| Timeframe | Lookbacks (ending at the slicer's end) |
|---|---|
| 1d | 1M, 3M, 6M |
| 30m | 3D, 1W, 1M |

* **Beta**: forward-filled prices, returns, cov / var, with the basket member as y and the selected
  asset as x. Units are the member's move per 1 unit of the selected asset.
* **Corr**: Pearson correlation of returns on shared timestamps.
* **DTW**: z-scored price levels, length-normalised dynamic time warping, min-max normalised per
  lookback across all compared assets (0 = closest shape, 1 = furthest). Lookbacks longer than 400
  bars are thinned evenly first.

Returns are log % for price-type assets and bp / point differences for rates, curves and points,
which can cross zero. A lookback longer than the slicer window is left blank. Colours: Corr -1..+1
and Beta ±2 run red to green; DTW runs green (0) to red (1).

## Seasonality

The seasonality scanner has its own daily-only store, `data/seasonality/daily/<stem>.parquet` (11 years,
movable with `MAIA_SEAS_DATA_DIR`). It is separate from the screener's 5y daily / 30min store. It grades
every asset in the universe. Benchmarks that are not in the universe (DXY) are listed in
`config/seasonality.yaml` and pulled into the seasonality store only.

A season is a calendar month: the last close of the previous month to the last close of the month.
Each month gets a grade from **-100 (strong downward) to +100 (strong upward)**. 0 means no pattern.

| Component | Points | Measure |
|---|---|---|
| Consistency | ±30 | Weighted net hit rate over the last 10 years (last 5 count 2×) |
| Recency | ±20 | Last 3 years: 3/3 the same way → ±20, 2/3 → ±10 |
| Magnitude | ±20 | Each year: season move ÷ that year's average monthly move, scored 0 at ≤0.5×, full at ≥1.5× |
| Benchmark | ±30 | Magnitude's method on move − β × benchmark move. β uses 5-day returns over the prior 252 days |

Consistency, magnitude and benchmark are multiplied by a history factor: 7+ years → 1.0, 6 → 0.9,
5 → 0.8, 4 → 0.6, 3 → 0.4, 2 → 0.2. Assets that are their own benchmark are graded on the other three
components, rescaled to ±100. **Robustness** is the share of windows shifted by ±1 or ±2 trading days
that keep the grade's sign with at least half its size. Outputs:

* `data/seasonality/seasonality.parquet`: stem × month, with grade, components and stats
* `data/seasonality/seasonality_years.parquet`: the yearly moves, betas and ratios behind each grade

## Rates RV

Rich/cheap analysis of swap curves (USD SOFR OIS first): points measured against a smooth
Nelson-Siegel-Svensson fair-value curve, hedged with PCA-weighted flies. It has its own daily store,
`data/ratesrv/daily/<CURVE>_<TENOR>.parquet`, which you can move with `MAIA_RATESRV_DATA_DIR`. Curves
and tickers are set in `config/ratesrv.yaml`.

```
maia ratesrv refresh   # pull every curve tenor from Bloomberg (10y requested), then build
maia ratesrv build     # rebuild the clean panels, rolling PCA and fair-value curve from stored data only
run_ratesrv.bat        # double-click version of `refresh`
```

The results are on the dashboard's **RatesRV** page (`/ratesrv`). The **RatesRV ↗** button in the
header opens it in its own browser window, as Seasonality does, and later clicks reuse that window.
For the chosen curve, view and as-of date it shows the items below. The **View** toggle switches the
whole page between **Par swaps** and **Forwards** (bootstrapped from the par swaps, see below).

* the actual curve against its fair value (NSS by default), with an older curve (1W / 1M / 3M / 1Y ago)
  for comparison
* residuals per tenor in bp, where positive means cheap (rate above fair). Bars are coloured when
  |z| ≥ 1 and drawn strong when |z| ≥ 2. Cheap is orange and rich is blue, never red or green.
* a table per tenor: rate, fair value, residual, z, 1-week change, 1-year residual range, loadings
* the selected tenor's residual history with ±1σ and ±2σ bands, plus its z-score. With no row
  selected, it shows the tenor with the largest |z|.
* a **fly builder**. You pick a left wing, a belly and a right wing (par tenors or forwards) and a
  belly DV01. The wings are sized so the fly has no exposure to the rolling PCA's raw PC1 and PC2. The
  builder shows:
  * a trade ticket: the side and DV01 of each leg needed to fade the dislocation
  * the fly's fair-value dislocation (bp per unit of belly DV01) and its z-score
  * its PC3 exposure
  * its history, using each day's weights

  On days when the wings load almost the same way on PC1 and PC2, the weights explode (leverage
  above 10×). Those days are left out of the history and the z-score, and the ticket warns if the
  as-of date is one of them.
* the PCA loadings on the as-of date, with each factor's share of variance, and the factor scores
  over time

**Fair value (`fair_value:` in `config/ratesrv.yaml`, `analytics/nss.py`, `ratesrv/fair.py`).**

* Each day, the par swaps are bootstrapped to zero rates at the quoted tenors and a
  Nelson-Siegel-Svensson curve is fitted to them. The fit uses that day only, with no window.
* Fair par rates and fair forwards both come from the fitted curve, so the par and forward views
  agree.
* For speed and stability, the two NSS decays are picked from a grid, with a small cost for moving
  them from the previous day's values. Without that cost, the fitted shape jumps on about 1 SOFR day
  in 5.
* NSS is stiffer than a rolling 3-factor PCA, so dislocations stand out more. In forwards on
  4 Dec 2026 they ran from −12 to +9 bp, against about ±2.5 bp with the PCA. Part of an NSS residual
  is shape the 6 parameters can't follow, which tends to persist. Judge a dislocation by its z-score
  against its own history rather than by raw bp.
* `model: pca` switches back to the PCA's 3-factor rebuild. Either way, the rolling PCA keeps running
  for the factor charts and the fly hedge ratios. Results are written to
  `data/ratesrv/fair/<CURVE>{,_fwd}_{fair,resid,z}.parquet` and `<CURVE>_nss.parquet`, which holds the
  daily NSS parameters and fit error.

`build` writes these files per curve to `data/ratesrv/curves/`:

* `<CURVE>_raw.parquet`: the date × tenor panel in percent as it was known on each day. Complete rows
  only, columns sorted by maturity, bad prints left in. **Backtests read this one**, through
  `realtime_filter()`.
* `<CURVE>.parquet`: the same panel with confirmed bad prints replaced. **The PCA, the forwards and
  the dashboard read this one.**
* `<CURVE>_qc.parquet`: per tenor, the first and last date, observations, filled days, dropped days,
  and which tenor sets the panel start.
* `<CURVE>_events.parquet`: daily moves bigger than `jump_bp`, plus confirmed bad prints.

Panel rules (they look backward only):

* A day is dropped unless at least half the tenors printed.
* Gaps of up to 3 days carry the last close forward. Longer gaps are not filled, and those days are
  dropped.
* The panel starts on the first day every tenor has data.

**Bad prints.** A bad print is a tenor that moves more than `spike_bp` against its neighbours and
reverses at least half of that the next day. Detection flags the worst offender first, then re-checks
the rest against their nearest unflagged neighbours, so one bad print doesn't drag its neighbours in
with it. Forwards magnify bad prints about 5×: a −10 bp bad 15Y print on 20 Jun 2022 became −53 bp in
the 12y3y forward. Two treatments:

* **Display (`<CURVE>.parquet`):** each confirmed bad print becomes the previous close plus the move of
  its nearest clean neighbours that day. A bad print can only be confirmed when it reverses the next
  day, so this history uses one day of hindsight. That's fine for the dashboard, but not for a
  backtest.
* **Backtest (`realtime_filter()` on `<CURVE>_raw.parquet`):** on each day, using data up to that day
  only, a print that is out of line with its neighbours is moved with them instead. It is held back for
  at most one day; if the level is still there the next day, it's accepted as a real move.

Then the rolling PCA (`analytics/curve_pca.py`, settings under `pca:`) runs. For each day:

1. Fit the PCA to rate levels over the last 261 days, including that day.
2. Rebuild the curve from 3 PCs. The residual is actual minus rebuilt.
3. Compute a z-score for each tenor against the residuals stored on the previous 261 days. These
   residuals are never recomputed with a later PCA, so the backtest sees only what was known on each
   day.

PC1, PC2 and PC3 are the level, slope and curvature factors. They come from the PCA's 3-factor
subspace, rotated so its axes line up with fixed reference shapes on log maturity: flat, rising and a
hump. Level up means rates up, slope up means steeper, and curvature up means the belly is up.

Raw eigenvectors are not used directly. When two factors carry similar variance, each eigenvector is
a mix of both, and the labels swap from day to day. In SOFR forwards in 2022 this moved the slope
score by 487 bp in a day. The rotation does not change the subspace, so fair values and residuals are
exactly the PCA's.

Each factor's variance share is its own variance, and the three still add up to the PCA's 3-factor
total. When a factor's reference shape barely shows in the subspace, its sign follows the previous
day. This can happen to the curvature factor in forwards.

Results are in `data/ratesrv/pca/<CURVE>_{fair,resid,z,scores,explained,loadings}.parquet`, and in
`<CURVE>_fwd_*.parquet` for forwards.

### Forwards

When `forwards: enabled` is set in `config/ratesrv.yaml`, `build` also bootstraps forward swap rates
from the clean par panel (`analytics/forwards.py`). The bootstrap assumes an annual act/360 fixed leg
against compounded SOFR, and linearly interpolates par rates at annual pillars that have no quote. It
writes `data/ratesrv/curves/<CURVE>_fwd.parquet` and runs the same rolling PCA on it.

* `grid: nodes` (the default) builds one forward between each pair of quoted tenors: 1y1y … 9y1y,
  10y2y, 12y3y, 15y5y, 20y5y and 25y5y. Every point is pinned by market quotes.
* A forward between two quotes is shaped by the interpolation, not the market. For example, 22y1y
  sits between the 20Y and 25Y quotes. Its rich/cheap reading is therefore meaningless. To get a
  full 1y grid, add the missing tenors to `curves` first.
* Forwards magnify kinks in par rates, and they would magnify bad prints too. They are therefore built
  from the display panel, where confirmed bad prints have already been replaced (see above).

## PSMMT backtest

`maia backtest psmmt` (or `run_backtest.bat`) backtests the screener's momentum grade on every
asset's daily closes. It writes a standalone HTML report and the trades and daily P&L to
`data/backtests/psmmt_<last date>_<rule>*`, then opens the report. Options: `--years 2`,
`--threshold 80`, `--entry cross|level`, `--drop 10` (0 = off), `--lag 0`, `--out <folder>`,
`--no-open`. The code is in `maia/backtest/`, which the screener and
dashboard never import.

* **Signal.** Each day's grade and trend are computed as the PSMMT table showed them that day, on
  the trailing 1 year of daily closes (the slicer's default window). No later data is used.
* **Rule (default).** A trade opens at a close where the grade **crosses** the threshold, meaning the
  previous close was below it. It is long when the trend is Bull and short when it is Bear. The trade
  is cut at the first close where:
  * the grade is below the threshold, or
  * the grade is `--drop` points below its highest close since entry, or
  * the trend has flipped.

  A new trade needs a fresh cross. Trades execute at the signal day's close, or `--lag` closes later.
  The trade log records why each trade was cut.
* **Original rule.** `--entry level --drop 0` holds a position whenever the grade is ≥ the threshold,
  and closes and reverses on a trend flip.
* **Sizing.** Rates and curves are $10k DV01 per bp. FX (spot and outright forwards) is $100mm USD,
  with P&L converted to USD. HKD forward points are pips on $100mm, converted at USDHKD. Equity
  indices and Brent are $100mm notional, with currency hedged. There are no costs, carry or roll.
* **Report.** Sections for Rates, FX and Equity & commodity show:
  * total P&L, trades, hit rate, average Sharpe per asset and Sharpe of the section's combined P&L
  * max drawdown, profit factor, average win and loss, average days held, time in market
  * long and short P&L, and the P&L if each trade executed one close later
  * cumulative P&L, P&L by asset, a per-asset table and the full trade log

## Forward-fly backtest

`maia backtest flies` backtests SOFR forward flies on NSS residuals and writes
`data/backtests/flies_<last date>_z<..>_hl<..>.html` with the trades. Options: `--years 5`, `--z 5`,
`--half-life 15` (0 = no filter), `--lag 0`, `--no-grid`, `--out`, `--no-open`. Each run also writes a
plain-text `.txt` copy of the results next to the HTML report. The code is in `backtest/flies.py` and
`backtest/fly_report.py`. The 5-year run from Dec 2021 to Dec 2026, with comments, is in
[`docs/backtests/flies_2021-12_to_2026-12_z5_hl15.txt`](docs/backtests/flies_2021-12_to_2026-12_z5_hl15.txt).

* **Data.** The raw par swaps go through the real-time bad-print filter, so there's no hindsight.
  Forwards are built on the node grid. A daily NSS fit gives the residuals, and each point's z-score
  is taken against its own history. A rolling PCA gives the raw PC1 and PC2.
* **Flies and weights.** The flies are every three adjacent forwards. Weights are fixed at entry, in
  one of two schemes:
  * **PCA**: neutral to the day's raw PC1 and PC2
  * **NSS**: neutral to the NSS level and slope factors (b0, b1)
* **Signal.** The score is z(belly) − z(left) − z(right), and a trade opens when |score| ≥ `--z`.
  Before entering, the fly's residual (with today's weights) is fitted with an AR(1) over the past
  261 days, and its half-life must be ≤ `--half-life`.
* **Exit.** The trade closes when the fly's residual is back at its mean, or after 2 × the half-life
  (at most 30 days).
* **P&L and report.** P&L is gross, from the forward-rate moves. Net P&L charges the par-swap
  replication × bid/offer. The report shows both schemes side by side, a threshold × half-life cap ×
  entry-lag grid, and the results by fly and by trade.

## Conventions

* Rates are stored in percent. Changes for `RATES` are shown in bp (`diff_scale: 100`).
* FX outrights and forwards are stored as price levels. Changes are in %.
* Daily parquets have a naive `date` index. Intraday parquets have a UTC `time` index. The dashboard
  shows times in SGT.
* Momentum grade (0-100) = retracement (0-60) + periods since cross (0-20) + MACD gradient (0-20).
  See `analytics/momentum.py` for the exact schema.

## Roadmap

1. Timeseries Monitor page (multi-select, rebase to 100)
2. Analytics page: correlation / beta / DTW against baskets (`config/baskets.yaml`)
3. Cointegration analytics
4. Rates RV: PC-neutral flies / spreads with ADF + half-life gates → backtest → shown on the RatesRV page
5. Live tick overlay
6. More data sources behind `data/sources/`
