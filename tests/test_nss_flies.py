import numpy as np
import pandas as pd
import pytest

from maia.analytics import nss
from maia.analytics.flies import fly_series, fly_weights, zscore
from maia.analytics.forwards import discount_factors, forward_rate

NODES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]
TRUE = (3.8, -0.6, 1.2, 0.9, 1.4, 9.0)  # b0..b3, tau1, tau2


def nss_par_panel(n=5, params=TRUE, kink=None) -> pd.DataFrame:
    """Par rates priced off an exact NSS curve (optionally with one tenor bumped)."""
    T = np.arange(1, 31, dtype=float)
    D = np.exp(-nss.zero_rates(T, params) * T / 100)
    par = nss.par_from_discount(np.tile(D, (n, 1)), NODES)
    df = pd.DataFrame(par, index=pd.date_range("2026-01-05", periods=n, freq="B").as_unit("ns"),
                      columns=[f"{y}Y" for y in NODES])
    if kink:
        df[kink[0]] += kink[1]
    return df


# ------------------------------------------------------------------------------------------------- NSS
def test_basis_limits_and_zero_rates():
    B = nss.basis([1e-6, 1000.0], 1.0, 5.0)
    assert B[0] == pytest.approx([1, 1, 0, 0], abs=1e-4)      # very short end: b0 + b1
    assert B[1] == pytest.approx([1, 0, 0, 0], abs=1e-2)      # very long end: b0
    assert nss.zero_rates([1000.0], TRUE)[0] == pytest.approx(TRUE[0], abs=0.02)


def test_fit_recovers_an_exact_nss_curve():
    par = nss_par_panel()
    fit = nss.fit_curve(par, NODES, nss.NSSSettings(tau_points=40, stickiness=0))
    fair = nss.par_from_discount(fit.discount, NODES)
    assert np.abs((par.to_numpy() - fair) * 100).max() < 0.3          # within 0.3bp at every tenor
    assert fit.params["rmse_bp"].max() < 0.3
    assert (fit.params["tau2"] >= 1.5 * fit.params["tau1"] - 1e-9).all()


def test_bootstrap_zeros_reprice_par():
    par = nss_par_panel(n=2)
    zeros, nodes = nss.bootstrap_zeros(par, NODES)
    assert nodes == [float(y) for y in NODES]
    T = np.array(NODES, dtype=float)
    D = discount_factors(par.to_numpy(), NODES, 30)
    np.testing.assert_allclose(np.exp(-zeros.to_numpy() * T / 100), D[:, [int(y) - 1 for y in NODES]], atol=1e-12)


def test_kink_shows_in_the_residual_and_the_forwards():
    par = nss_par_panel(kink=("5Y", 0.03))  # 5Y 3bp cheap
    fit = nss.fit_curve(par, NODES, nss.NSSSettings(stickiness=0))
    resid = (par.to_numpy() - nss.par_from_discount(fit.discount, NODES)) * 100
    j = NODES.index(5)
    assert resid[0, j] > 1.5 and resid[0, j] == resid[0].max()        # a stiff curve leaves most of the kink
    fwd_fair = forward_rate(fit.discount, 4, 5)
    fwd_act = forward_rate(discount_factors(par.to_numpy(), NODES, 30), 4, 5)
    assert (fwd_act - fwd_fair)[0] * 100 > resid[0, j]                 # magnified in the 4y1y forward


def test_stickiness_keeps_decays_steady():
    rng = np.random.default_rng(0)
    par = nss_par_panel(n=40) + rng.normal(0, 0.004, (40, len(NODES)))
    free = nss.fit_curve(par, NODES, nss.NSSSettings(stickiness=0)).params
    sticky = nss.fit_curve(par, NODES, nss.NSSSettings(stickiness=0.01)).params
    moves = lambda p: (np.abs(np.diff(np.log(p[["tau1", "tau2"]].to_numpy()), axis=0)) > 1e-9).sum()  # noqa: E731
    assert moves(sticky) <= moves(free)


# ----------------------------------------------------------------------------------------------- flies
def test_fly_weights_are_pc1_pc2_neutral():
    rng = np.random.default_rng(1)
    L, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    w = fly_weights(L[:, :2], 2, 4, 6)
    assert w[4] == 1.0 and np.count_nonzero(w) == 3
    np.testing.assert_allclose(w @ L[:, :2], 0, atol=1e-12)
    flat = np.column_stack([np.ones(8), np.ones(8)])                   # wings identical in PC1/PC2: singular
    assert np.isnan(fly_weights(flat, 1, 3, 5)).all()


def test_fly_series_point_in_time():
    cols = ["2Y", "5Y", "10Y", "30Y"]
    dates = pd.date_range("2026-01-05", periods=3, freq="B").as_unit("ns")
    resid = pd.DataFrame([[0.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]], index=dates,
                         columns=cols)
    rng = np.random.default_rng(2)
    rows = []
    for d in dates:
        L, _ = np.linalg.qr(rng.normal(size=(4, 3)))
        for t, tenor in enumerate(cols):
            for k in range(3):
                rows.append({"date": d, "tenor": tenor, "pc": f"PC{k + 1}", "loading": L[t, k]})
    eig = pd.DataFrame(rows)
    s = fly_series(resid, eig, "2Y", "5Y", "10Y")
    assert list(s.columns) == ["w_left", "w_right", "value", "pc3", "leverage"]
    assert s["value"].iat[0] == pytest.approx(2.0)                     # only the belly is dislocated
    assert s["value"].iat[2] == pytest.approx(1 + s["w_left"].iat[2] + s["w_right"].iat[2])
    z = zscore(pd.Series(np.arange(30.0)), 10, 5)
    assert z.iloc[:4].isna().all() and z.iloc[-1] == pytest.approx((29 - 24.5) / np.std(np.arange(20, 30), ddof=1))
