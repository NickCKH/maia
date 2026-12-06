import numpy as np
import pandas as pd
import pytest

from maia.analytics.curve_pca import align_factors, fit_pca, loadings_on, rebuild, reference_shapes, rolling_pca

TENORS = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
YEARS = np.array([1, 2, 3, 5, 7, 10, 20, 30], dtype=float)


def sim_panel(n=400, seed=7) -> pd.DataFrame:
    """Level / slope / curvature factors on a SOFR-like base, plus small tenor-specific noise (percent)."""
    rng = np.random.default_rng(seed)
    base = np.array([3.70, 3.55, 3.50, 3.52, 3.60, 3.72, 3.95, 3.98])
    slp = np.log(YEARS) - np.log(YEARS).mean()
    slp /= np.abs(slp).max()
    crv = -(np.log(YEARS) - np.log(5.0)) ** 2
    crv -= crv.mean()
    crv /= np.abs(crv).max()
    lvl_f = np.zeros(n)
    for t in range(1, n):
        lvl_f[t] = 0.99 * lvl_f[t - 1] + rng.normal(0, 0.045)
    slp_f = np.cumsum(rng.normal(0, 0.02, n))
    crv_f = np.cumsum(rng.normal(0, 0.008, n))
    rates = base + np.outer(lvl_f, np.ones(8)) + np.outer(slp_f, slp) + np.outer(crv_f, crv) \
        + rng.normal(0, 0.006, (n, 8))
    return pd.DataFrame(rates, index=pd.date_range("2022-01-03", periods=n, freq="B").as_unit("ns"), columns=TENORS)


def test_fit_factors_are_labelled_and_signed():
    window = sim_panel().to_numpy()[-261:]
    fit = fit_pca(window, maturities=YEARS)
    L = fit.loadings
    assert np.allclose(L.T @ L, np.eye(8), atol=1e-10)
    assert fit.explained[:3].sum() > 0.95
    assert L[:, 0].sum() > 0                                  # level: up = rates up
    assert L[-2:, 1].mean() > L[:2, 1].mean()                 # slope: up = steeper
    assert L[3, 2] > (L[:2, 2].mean() + L[-2:, 2].mean()) / 2  # curvature: up = belly up
    # same 3-factor subspace and same total variance as the plain eigen-decomposition
    X = window - window.mean(axis=0)
    evals, evecs = np.linalg.eigh(X.T @ X / (len(X) - 1))
    top = evecs[:, np.argsort(evals)[::-1][:3]]
    assert np.allclose(L[:, :3] @ L[:, :3].T, top @ top.T, atol=1e-10)
    assert fit.eigenvalues[:3].sum() == pytest.approx(np.sort(evals)[::-1][:3].sum())
    assert fit.eigenvalues.sum() == pytest.approx(evals.sum())


def test_reference_shapes():
    T = reference_shapes(YEARS)
    assert np.allclose(T.T @ T, np.eye(3), atol=1e-12)
    assert np.allclose(T[:, 0], T[0, 0])                       # flat level
    assert (np.diff(T[:, 1]) > 0).all()                         # rising slope
    assert T[3, 2] > T[0, 2] and T[3, 2] > T[-1, 2]             # hump: belly above both wings


def test_align_depends_only_on_the_subspace():
    """Raw eigenvectors can come back in any order, with any signs, or mixed (two factors with similar
    variance). The aligned factors are the same in every case, so labels cannot swap or flip."""
    rng = np.random.default_rng(0)
    top, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    ref = align_factors(top, YEARS)
    swapped = top[:, [2, 0, 1]] * np.array([-1, 1, -1])
    mixed = top @ np.linalg.qr(rng.normal(size=(3, 3)))[0]     # any rotation within the subspace
    for basis in (swapped, mixed):
        assert np.allclose(align_factors(basis, YEARS), ref, atol=1e-10)
    T = reference_shapes(YEARS)
    assert (np.sum(ref * T, axis=0) > 0).all()                 # each factor leans towards its shape
    assert np.allclose(ref.T @ ref, np.eye(3), atol=1e-10)


def test_align_weak_shape_takes_yesterdays_sign():
    """A subspace with (almost) no hump in it: the third factor is 'what is left', and its sign comes
    from yesterday's factor, not from a near-zero inner product with the hump shape."""
    T = reference_shapes(YEARS)
    rng = np.random.default_rng(3)
    other = rng.normal(size=8)
    other -= T @ (T.T @ other)                                 # orthogonal to level, slope and hump
    other /= np.linalg.norm(other)
    top = np.column_stack([T[:, 0], T[:, 1], other + 0.01 * T[:, 2]])
    top, _ = np.linalg.qr(top)
    a = align_factors(top, YEARS)
    for sign in (1, -1):
        prev = a.copy()
        prev[:, 2] *= sign
        assert np.allclose(align_factors(top, YEARS, prev)[:, 2], sign * a[:, 2])


def test_rebuild_matches_worked_example_logic():
    panel = sim_panel()
    window = panel.to_numpy()[-261:]
    fit = fit_pca(window)
    r = window[-1]
    scores, fair, resid = rebuild(r, fit, 3)
    assert np.allclose(fair, fit.mean + fit.loadings[:, :3] @ scores)
    assert np.allclose(scores, fit.loadings[:, :3].T @ (r - fit.mean))
    _, fair_all, resid_all = rebuild(r, fit, 8)              # all PCs -> exact rebuild
    assert np.allclose(resid_all, 0) and np.allclose(fair_all, r)
    # a pure kink in one tenor shows up in the residual scaled by 1 - sum of its squared loadings
    kink = np.zeros(8)
    kink[3] = 0.03
    _, _, resid_k = rebuild(r + kink, fit, 3)
    keep = 1 - (fit.loadings[3, :3] ** 2).sum()
    assert resid_k[3] - resid[3] == pytest.approx(0.03 * keep)


def test_rolling_pca_has_no_look_ahead():
    panel = sim_panel()
    full = rolling_pca(panel, window=120, z_window=60, z_min_obs=20)
    cut = panel.index[300]
    shocked = panel.copy()
    shocked.loc[shocked.index > cut] += np.random.default_rng(1).normal(0, 0.5, (len(panel) - 301, 8))
    alt = rolling_pca(shocked, window=120, z_window=60, z_min_obs=20)
    for name in ("fair", "resid", "z", "scores", "explained"):
        a, b = getattr(full, name).loc[:cut], getattr(alt, name).loc[:cut]
        pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(full.resid.loc[cut:].iloc[1:], alt.resid.loc[cut:].iloc[1:])


def test_rolling_outputs_shapes_units_and_z():
    panel = sim_panel()
    res = rolling_pca(panel, window=120, z_window=60, z_min_obs=20)
    assert res.resid.index[0] == panel.index[119] and len(res.resid) == len(panel) - 119
    assert list(res.scores.columns) == ["PC1", "PC2", "PC3"] and list(res.explained.columns)[0] == "PC1"
    # residual (bp) = actual - fair (percent) x 100
    day = res.resid.index[-1]
    assert np.allclose(res.resid.loc[day], (panel.loc[day] - res.fair.loc[day]) * 100)
    # z uses the stored residual history only
    hist = res.resid["5Y"].iloc[-60:]
    assert res.z["5Y"].iloc[-1] == pytest.approx((hist.iloc[-1] - hist.mean()) / hist.std())
    assert res.z["5Y"].iloc[:19].isna().all() and res.z["5Y"].iloc[19:].notna().all()
    # factors move smoothly: no sign flips or label swaps from one day to the next
    lo = res.loadings
    for pc in ("PC1", "PC2", "PC3"):
        wide = lo[lo["pc"] == pc].pivot(index="date", columns="tenor", values="loading")[TENORS].to_numpy()
        assert (np.sum(wide[1:] * wide[:-1], axis=1) > 0.9).all()
    on_day = loadings_on(lo, day)
    assert list(on_day.index) == TENORS and list(on_day.columns) == ["PC1", "PC2", "PC3"]
    assert loadings_on(lo, "1990-01-01").empty


def test_rolling_rejects_bad_input():
    panel = sim_panel(n=50)
    with pytest.raises(ValueError):
        rolling_pca(panel.mask(panel > 100, np.nan).iloc[:, :3].assign(x=np.nan))
    with pytest.raises(ValueError):
        rolling_pca(panel.iloc[:, :3], n_factors=3)
    assert rolling_pca(panel, window=120).resid.empty  # shorter than one window
