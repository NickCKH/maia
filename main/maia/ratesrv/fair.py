"""Fair-value curve for each built curve: Nelson-Siegel-Svensson (default) or the rolling PCA.

NSS (fair_value.model = nss): each day the display par panel is bootstrapped to zero rates at the quoted
whole-year tenors and an NSS curve is fitted to them (maia.analytics.nss), using that day only. Fair par
rates and fair forwards both come from the fitted curve's discount factors, so the two views agree.
PCA (fair_value.model = pca): the rolling PCA's 3-factor rebuild (maia.ratesrv.pca), copied here.

Output, per curve and view, in data/ratesrv/fair/ (<NAME> = <CURVE> for par, <CURVE>_fwd for forwards):
  <NAME>_fair.parquet    date x point, fair value (percent)
  <NAME>_resid.parquet   date x point, actual - fair (bp, + = cheap)
  <NAME>_z.parquet       date x point, residual z-score vs its own history (pca.z_window, z_min_obs)
  <CURVE>_nss.parquet    date x [b0..b3, tau1, tau2, rmse_bp] (NSS only)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from maia.analytics import nss
from maia.analytics.flies import zscore
from maia.analytics.forwards import forward_rate
from maia.data import store
from maia.ratesrv.config import RatesRVConfig
from maia.ratesrv.data import read_panel, rv_dir
from maia.ratesrv.pca import pca_path

logger = logging.getLogger(__name__)

KINDS = ("fair", "resid", "z")
BP = 100.0


def fair_path(curve: str, kind: str, data_dir: Path | str | None = None, view: str = "par") -> Path:
    name = curve if view == "par" or kind == "nss" else f"{curve}_{view}"
    return rv_dir(data_dir) / "fair" / f"{name}_{kind}.parquet"


def _frames(actual: pd.DataFrame, fair: pd.DataFrame, cfg: RatesRVConfig) -> dict[str, pd.DataFrame]:
    resid = (actual - fair) * BP
    z = resid.apply(lambda s: zscore(s, cfg.pca.z_window, cfg.pca.z_min_obs))
    return {"fair": fair, "resid": resid, "z": z}


def nss_fair(cfg: RatesRVConfig, curve: str, data_dir: Path | str | None = None) -> dict:
    """{view: {fair, resid, z}} plus "params", from one NSS fit per day of the display par panel."""
    spec = cfg.curves[curve]
    par = read_panel(curve, data_dir)
    if par.empty:
        return {}
    fit = nss.fit_curve(par, spec.years, cfg.fair_value.nss)
    out = {"params": fit.params}
    whole = [c for c, y in zip(spec.labels, spec.years, strict=True) if y >= 1 and float(y).is_integer()]
    years = [int(y) for y in spec.years if y >= 1 and float(y).is_integer()]
    fair_par = pd.DataFrame(nss.par_from_discount(fit.discount, years), index=par.index, columns=whole)
    out["par"] = _frames(par[whole], fair_par, cfg)
    if "fwd" in cfg.views:
        fwd = read_panel(curve, data_dir, "fwd")
        if not fwd.empty:
            pairs = cfg.forward_pairs(curve)
            D = pd.DataFrame(fit.discount, index=par.index).reindex(fwd.index).to_numpy()
            fair_fwd = pd.DataFrame({c: forward_rate(D, a, b) for c, (a, b) in zip(fwd.columns, pairs, strict=True)},
                                    index=fwd.index)
            out["fwd"] = _frames(fwd, fair_fwd, cfg)
    return out


def build_fair(cfg: RatesRVConfig, curves: list[str] | None = None, data_dir: Path | str | None = None,
               write: bool = True) -> dict[str, dict]:
    """Fair value, residuals and z-scores for every curve x view (the model in cfg.fair_value)."""
    results: dict[str, dict] = {}
    for key in curves or cfg.curves:
        if cfg.fair_value.model == "nss":
            res = nss_fair(cfg, key, data_dir)
        else:
            res = {}
            for view in cfg.views:
                if pca_path(key, "fair", data_dir, view).exists():
                    res[view] = {k: pd.read_parquet(pca_path(key, k, data_dir, view)) for k in KINDS}
        results[key] = res
        if not write or not res:
            continue
        for view in cfg.views:
            for kind in KINDS:
                if view in res:
                    store.write_frame_atomic(res[view][kind], fair_path(key, kind, data_dir, view))
        if "params" in res:
            store.write_frame_atomic(res["params"], fair_path(key, "nss", data_dir))
            p = res["params"]
            logger.info("%s: NSS fair value %s -> %s; fit RMSE median %.2fbp (max %.2fbp); tau1 %.2f-%.2fy, "
                        "tau2 %.2f-%.2fy", key, p.index[0].date(), p.index[-1].date(), p["rmse_bp"].median(),
                        p["rmse_bp"].max(), p["tau1"].min(), p["tau1"].max(), p["tau2"].min(), p["tau2"].max())
        for view in cfg.views:
            if view in res:
                r = res[view]["resid"].loc[res[view]["resid"].index[-1]]
                logger.info("%s %s: latest residual (bp) range %+.1f to %+.1f", key, view,
                            np.nanmin(r.to_numpy()), np.nanmax(r.to_numpy()))
    return results
