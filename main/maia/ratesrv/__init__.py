"""Rates RV: PCA-based rich/cheap analysis of swap curves.

Its own daily store of curve tenors, config (config/ratesrv.yaml) and outputs under data/ratesrv/.
* config.py  load + validate config/ratesrv.yaml (curves, tenors, panel settings)
* data.py    store refresh, clean date x tenor curve panels, data-quality report
"""
