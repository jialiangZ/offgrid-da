"""Verification suite for traditional DA v1 (PROTOCOL §13 acceptance gates).

Small-system analytic checks, adjoint/finite-difference identities, permutation
invariance, empty-observation behavior, heldout isolation, and numpy/torch
backend agreement. Real-grid single-cycle acceptance and anchor reproduction
live in scripts/traditional_da/acceptance.py (data-dependent).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402
from offgrid_da.traditional.spherical import SphericalCorrelation  # noqa: E402
from offgrid_da.traditional.background_error import (  # noqa: E402
    BackgroundErrorModel, shrink_corr, corr_sqrt_psd)
from offgrid_da.traditional.var3d import ThreeDVar  # noqa: E402
from offgrid_da.traditional.letkf import (  # noqa: E402
    LETKF, LETKFNeighborhood, ensemble_space_update, gaspari_cohn)
from offgrid_da.traditional.analysis_driver import (  # noqa: E402
    analyze_cycle_var3d, analyze_cycle_letkf, build_r_diag)
from offgrid_da.data.alignment import sample_background_at_obs  # noqa: E402

rng = np.random.default_rng(123)
CACHE = "/tmp/opencode/legendre_cache"


def make_obs(p=200, seed=1):
    r = np.random.default_rng(seed)
    return {
        "variables": r.choice([0, 1, 2, 4], size=p),
        "values": r.normal(280, 10, p),
        "lat": r.uniform(-85, 85, p),
        "lon": r.uniform(-180, 540, p),
        "elevation": r.uniform(0, 3000, p),
    }


def make_bmodel(seed=2, lengths=(600, 1000, 1000, 1000, 1000, 500, 800)):
    r = np.random.default_rng(seed)
    std = np.abs(r.standard_normal(82)) + 0.5
    A = r.standard_normal((82, 82))
    cov = A @ A.T / 82 + np.eye(82)
    d = np.sqrt(np.diag(cov))
    corr = shrink_corr(cov / np.outer(d, d), 0.2)
    cs, _, _ = corr_sqrt_psd(corr)
    return BackgroundErrorModel(std, cs, lengths, cache_dir=CACHE)


# --------------------------------------------------------------------------- #
# observation operator
# --------------------------------------------------------------------------- #
def test_obs_operator_matches_alignment_and_seam():
    obs = make_obs(300)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    state = rng.standard_normal((82, 121, 240))
    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5
    got = H.forward(state)
    from offgrid_da.data.metar_multivar import SPECS
    for i in range(len(obs["variables"])):
        ch = SPECS[int(obs["variables"][i])]["background_channel"]
        want = sample_background_at_obs(state[ch], latg, long, obs["lat"][i], obs["lon"][i])
        assert abs(got[i] - want) < 1e-10
    # longitude convention invariance
    H2 = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"] - 720)
    assert np.allclose(H.forward(state), H2.forward(state))


def test_obs_operator_adjoint():
    obs = make_obs(400)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    x = rng.standard_normal((82, 121, 240))
    d = rng.standard_normal(len(obs["variables"]))
    lhs = float(np.dot(H.forward(x), d))
    rhs = float(np.dot(x.ravel(), H.adjoint(d).ravel()))
    assert abs(lhs - rhs) < 1e-9 * max(1.0, abs(lhs))
    # adjoint touches only the observed surface channels
    ht = H.adjoint(np.ones(len(obs["variables"])))
    assert np.all(ht[4:] == 0)


def test_obs_operator_poles():
    H = SurfaceObsOperator([0, 0], [90.0, -90.0], [0.0, 180.0])
    state = np.arange(82 * 121 * 240, dtype=np.float64).reshape(82, 121, 240)
    v = H.forward(state)
    assert v[0] == state[2, 0, 0]  # north pole row 0 (clamped)
    assert v[1] == state[2, 120, 120]  # south pole row 120, lon 180


# --------------------------------------------------------------------------- #
# spherical correlation / B
# --------------------------------------------------------------------------- #
def test_spherical_symmetry_psd_unit_diagonal():
    op = SphericalCorrelation(700.0, cache_dir=CACHE)
    f = rng.standard_normal((2, 121, 240))
    g = rng.standard_normal((2, 121, 240))
    a = float((op.apply(f) * g).sum())
    b = float((f * op.apply_adjoint(g)).sum())
    assert abs(a - b) < 1e-9 * abs(a)
    q = float((f * op.apply(op.apply_adjoint(f))).sum())
    assert q >= 0
    imp = np.zeros((1, 121, 240))
    imp[0, 40, 77] = 1.0
    diag = op.apply(op.apply_adjoint(imp))[0, 40, 77]
    assert abs(diag - 1.0) < 1e-8
    d, k = op.correlation_kernel(45.0, 3000, 61)
    assert k[0] == pytest.approx(1.0)
    assert np.all(np.diff(k[:30]) <= 1e-8)  # monotone decay at short range
    assert k[-1] < 0.2


def test_gaspari_cohn():
    d = np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0])
    rho = gaspari_cohn(d, 2000.0)
    assert rho[0] == pytest.approx(1.0)
    assert rho[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(rho) <= 0)
    assert np.all((rho >= 0) & (rho <= 1))


def test_bmodel_adjoint_and_psd():
    B = make_bmodel()
    v = rng.standard_normal((82, 121, 240))
    w = rng.standard_normal((82, 121, 240))
    a = float((B.apply_sqrt(v) * w).sum())
    b = float((v * B.apply_sqrt_adjoint(w)).sum())
    assert abs(a - b) < 1e-8 * abs(a)
    # quadratic form of B = L L^T is nonnegative
    Lv = B.apply_sqrt(v)
    assert float((Lv * Lv).sum()) >= 0


# --------------------------------------------------------------------------- #
# 3D-Var: small analytic system, finite differences, empty obs
# --------------------------------------------------------------------------- #
class DenseB:
    def __init__(self, L):
        self.L = L

    def apply_sqrt(self, v):
        return self.L @ v

    def apply_sqrt_adjoint(self, y):
        return self.L.T @ y


class DenseH:
    def __init__(self, H):
        self.Hm = H
        self.p = H.shape[0]

    def __len__(self):
        return self.p

    def forward(self, x):
        return self.Hm @ x

    def adjoint(self, d):
        return self.Hm.T @ d


def test_var3d_small_system_matches_analytic_oi():
    n, p = 12, 5
    r = np.random.default_rng(7)
    A = r.standard_normal((n, n))
    Bmat = A @ A.T + np.eye(n)
    L = np.linalg.cholesky(Bmat)
    Hm = r.standard_normal((p, n))
    R = np.diag(r.uniform(0.5, 2.0, p))
    xb = r.standard_normal(n)
    y = r.standard_normal(p)
    solver = ThreeDVar(DenseB(L), DenseH(Hm), 1.0 / np.diag(R), xb, y, tol=1e-10, max_iter=500)
    xa, _, diag = solver.minimize()
    # analytic OI / Kalman solution (same H, B, R -> identical, not independent)
    K = Bmat @ Hm.T @ np.linalg.inv(Hm @ Bmat @ Hm.T + R)
    xa_ref = xb + K @ (y - Hm @ xb)
    assert np.allclose(xa, xa_ref, atol=1e-7)
    assert diag["termination"] == "gradient_tolerance"
    # J at solution equals the analytic minimum
    inc = xa_ref - xb
    J_ref = 0.5 * inc @ np.linalg.solve(Bmat, inc) + 0.5 * (y - Hm @ xa_ref) @ np.linalg.solve(R, y - Hm @ xa_ref)
    assert diag["J_final"] == pytest.approx(J_ref, rel=1e-8)


def test_var3d_gradient_finite_difference_full_grid():
    B = make_bmodel()
    obs = make_obs(60, seed=3)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    r_inv = np.full(len(obs["variables"]), 1 / 4.0)
    xb = rng.standard_normal((82, 121, 240)) * 0.1
    solver = ThreeDVar(B, H, r_inv, xb, obs["values"])
    v = rng.standard_normal((82, 121, 240)) * 0.05
    g, J = solver._grad(v)
    directions = [rng.standard_normal((82, 121, 240)) for _ in range(3)]
    # J is exactly quadratic -> central FD has no truncation error; use a large
    # step to avoid cancellation against the big constant 1/2 y^T R^-1 y.
    eps = 1e-2
    for d in directions:
        d = d / np.linalg.norm(d)
        _, Jp = solver._grad(v + eps * d)
        _, Jm = solver._grad(v - eps * d)
        fd = (Jp - Jm) / (2 * eps)
        an = float((g * d).sum())
        assert fd == pytest.approx(an, rel=1e-5, abs=1e-7)


def test_var3d_empty_obs_returns_background():
    B = make_bmodel()
    obs = make_obs(0)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    xb = rng.standard_normal((82, 121, 240))
    solver = ThreeDVar(B, H, np.zeros(0), xb, np.zeros(0))
    xa, _, diag = solver.minimize()
    assert np.array_equal(xa, xb)
    assert diag["termination"] == "no_observations"


# --------------------------------------------------------------------------- #
# LETKF: analytic Kalman equivalence, naive-loop cross-check, permutation
# --------------------------------------------------------------------------- #
def test_letkf_small_system_matches_analytic_kalman():
    n, p, k = 10, 4, 9
    r = np.random.default_rng(11)
    X = r.standard_normal((k, n))          # centered anomalies
    X = X - X.mean(0)
    Hm = r.standard_normal((p, n))
    sigma = r.uniform(0.5, 2.0, p)
    y = r.standard_normal(p)
    xb = r.standard_normal(n)
    Y = (X @ Hm.T)                          # [k, p] obs anomalies
    Yl = (Y / sigma).T[None]                # [1, p, k]
    dl = ((y - Hm @ xb) / sigma)[None]      # [1, p]
    wmean, Wp = ensemble_space_update(Yl, dl, k)
    xa = xb + X.T @ wmean[0]
    Xa = X.T @ Wp[0]
    # analytic Kalman with sample covariance
    P = X.T @ X / (k - 1)
    R = np.diag(sigma ** 2)
    K = P @ Hm.T @ np.linalg.inv(Hm @ P @ Hm.T + R)
    xa_ref = xb + K @ (y - Hm @ xb)
    Pa_ref = P - K @ Hm @ P
    assert np.allclose(xa, xa_ref, atol=1e-9)
    assert np.allclose(Xa @ Xa.T / (k - 1), Pa_ref, atol=1e-9)


def naive_letkf_reference(xb, X, H, y, r_diag, nb):
    """Independent per-grid-point p x p formulation (Hunt et al. 2007)."""
    k = X.shape[0]
    hb = H.forward(xb)
    Y = np.stack([H.forward(xb + X[m]) for m in range(k)], axis=-1) - hb[:, None]
    sigma = np.sqrt(r_diag)
    out = xb.copy()
    for j in range(121 * 240):
        idx = nb.indices[j]
        if len(idx) == 0:
            continue
        rho = nb.weights[j]
        Yloc = Y[idx] * rho[:, None] / sigma[idx, None]   # [p, k]
        dloc = (y[idx] - hb[idx]) * rho / sigma[idx]
        A = (k - 1) * np.eye(len(idx)) + Yloc @ Yloc.T    # p x p
        Ainv_d = np.linalg.solve(A, dloc)
        w = Yloc.T @ Ainv_d                              # [k]
        lat, lon = j // 240, j % 240
        out[:, lat, lon] += X[:, :, lat, lon].T @ w
    return out


def test_letkf_grid_matches_naive_loop():
    obs = make_obs(80, seed=5)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    r = np.random.default_rng(6)
    xb = r.standard_normal((82, 121, 240))
    X = r.standard_normal((6, 82, 121, 240)) * 0.3
    X -= X.mean(0)
    r_diag = r.uniform(1, 4, len(obs["variables"]))
    nb = LETKFNeighborhood(obs["lat"], obs["lon"], 1500.0)
    filt = LETKF(H, obs["values"], r_diag, nb, chunk=512)
    xa = filt.analyze(xb, X)
    xa_ref = naive_letkf_reference(xb, X, H, obs["values"], r_diag, nb)
    assert np.allclose(xa, xa_ref, atol=1e-8)


def test_letkf_permutation_invariance():
    obs = make_obs(120, seed=8)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    r = np.random.default_rng(9)
    xb = r.standard_normal((82, 121, 240))
    X = r.standard_normal((8, 82, 121, 240)) * 0.3
    X -= X.mean(0)
    r_diag = r.uniform(1, 4, len(obs["variables"]))
    nb = LETKFNeighborhood(obs["lat"], obs["lon"], 1200.0)
    filt = LETKF(H, obs["values"], r_diag, nb)
    xa1, Xa1, _ = filt.analyze(xb, X, return_ensemble=True)
    perm = np.random.default_rng(0).permutation(8)
    xa2, Xa2, _ = filt.analyze(xb, X[perm], return_ensemble=True)
    assert np.allclose(xa1, xa2, atol=1e-10)
    assert np.allclose(Xa1[perm], Xa2, atol=1e-9)
    # spread statistics invariant
    assert np.allclose(Xa1.var(0), Xa2.var(0), atol=1e-9)


def test_letkf_empty_obs_returns_background():
    obs = make_obs(0)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    nb = LETKFNeighborhood(obs["lat"], obs["lon"], 1000.0)
    xb = rng.standard_normal((82, 121, 240))
    X = rng.standard_normal((4, 82, 121, 240))
    filt = LETKF(H, np.zeros(0), np.zeros(0), nb)
    assert np.array_equal(filt.analyze(xb, X), xb)


# --------------------------------------------------------------------------- #
# drivers: heldout isolation, no-reference, R construction
# --------------------------------------------------------------------------- #
def test_drivers_ignore_heldout_and_reference():
    from offgrid_da.traditional.cycledata import context_fourvar
    import torch
    B = make_bmodel()
    r = np.random.default_rng(10)
    p = 50
    sample = {
        "obs_variables": torch.tensor(r.choice([0, 1, 2, 4], p)),
        "obs_values": torch.tensor(r.normal(280, 10, p)),
        "obs_locations": torch.tensor(np.stack([r.uniform(-80, 80, p), r.uniform(0, 360, p), r.uniform(0, 2000, p)], 1)),
        "obs_time_offsets": torch.zeros(p),
        "obs_quality": torch.zeros(p, dtype=torch.long),
        "obs_error": torch.full((p,), 2.69),
        "context_station_ids": [f"S{i}" for i in range(p)],
        "heldout_obs_values": torch.tensor(r.normal(280, 10, 7)),
        "heldout_obs_variables": torch.zeros(7, dtype=torch.long),
        "heldout_obs_locations": torch.zeros(7, 3),
        "heldout_station_ids": [f"H{i}" for i in range(7)],
    }
    obs1 = context_fourvar(sample)
    sample2 = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in sample.items()}
    sample2["heldout_obs_values"] = sample2["heldout_obs_values"] + 1000.0
    obs2 = context_fourvar(sample2)
    for key in obs1:
        if isinstance(obs1[key], np.ndarray):
            assert np.array_equal(obs1[key], obs2[key])
    xb = r.standard_normal((82, 121, 240))
    rcal = {str(v): {"sigma_effective": 2.0} for v in (0, 1, 2, 4)}
    r_diag = build_r_diag(obs1, rcal, gamma=1.0)
    xa1, _ = analyze_cycle_var3d(xb, obs1, B, r_diag, max_iter=40)
    xa2, _ = analyze_cycle_var3d(xb, obs2, B, r_diag, max_iter=40)
    assert np.array_equal(xa1, xa2)
    X = r.standard_normal((5, 82, 121, 240)) * 0.2
    X -= X.mean(0)
    xl1 = analyze_cycle_letkf(xb, X, obs1, r_diag, 1200.0)
    xl2 = analyze_cycle_letkf(xb, X, obs2, r_diag, 1200.0)
    assert np.array_equal(xl1, xl2)


def test_build_r_diag_units_and_elevation():
    obs = make_obs(100, seed=13)
    obs["elevation"] = np.where(obs["variables"] == 4, 2000.0, 100.0)
    rcal = {"0": {"sigma_effective": 2.5}, "1": {"sigma_effective": 3.0},
            "2": {"sigma_effective": 3.0}, "4": {"sigma_effective": 180.0}}
    r = build_r_diag(obs, rcal, gamma=2.0, mslp_hi_factor=4.0)
    m0 = obs["variables"] == 0
    m4 = obs["variables"] == 4
    assert np.allclose(r[m0], (2 * 2.5) ** 2)
    assert np.allclose(r[m4], (2 * 180.0) ** 2 * 4)


# --------------------------------------------------------------------------- #
# thinning and zonal amplitude
# --------------------------------------------------------------------------- #
def test_thinning_block_invariance_and_time_choice():
    from offgrid_da.traditional.thinning import thin_observations
    r = np.random.default_rng(21)
    n = 400
    obs = {
        "variables": r.choice([0, 1, 2, 4], n),
        "lat": r.uniform(-80, 80, n),
        "lon": r.uniform(0, 360, n),
        "time_offsets": -r.uniform(0, 59, n),
        "values": r.normal(280, 5, n),
        "elevation": r.uniform(0, 1000, n),
    }
    full = thin_observations(obs, 1)
    assert len(full["values"]) == n
    t3 = thin_observations(obs, 3)
    assert len(t3["values"]) < n
    # thinning is deterministic and respects the block grid
    assert np.array_equal(thin_observations(obs, 3)["values"], t3["values"])
    i = np.clip(np.floor((90.0 - obs["lat"]) / 1.5).astype(int), 0, 120) // 3
    j = np.floor(np.mod(obs["lon"], 360) / 1.5).astype(int) // 3
    key = obs["variables"] * (121 * 240) + i * 240 + j
    assert len(np.unique(key)) == len(t3["values"])
    # chosen report per cell is the one closest to the analysis time
    for k in np.unique(key)[:20]:
        m = np.flatnonzero(key == k)
        chosen = m[np.argmin(np.abs(obs["time_offsets"][m]))]
        assert obs["values"][chosen] in t3["values"]


def test_zonal_std_model():
    r = np.random.default_rng(22)
    std_field = r.uniform(0.2, 0.8, (82, 121))
    A = r.standard_normal((82, 82))
    corr = shrink_corr(A @ A.T / 82 + np.eye(82), 0.3)
    cs, _, _ = corr_sqrt_psd(corr / np.outer(np.sqrt(np.diag(corr)), np.sqrt(np.diag(corr))))
    B = BackgroundErrorModel(std_field, cs, [400.0] * 7, cache_dir=CACHE)
    v = r.standard_normal((82, 121, 240))
    w = r.standard_normal((82, 121, 240))
    a = float((B.apply_sqrt(v) * w).sum())
    b = float((v * B.apply_sqrt_adjoint(w)).sum())
    assert abs(a - b) < 1e-8 * abs(a)
    # diagonal scales with latitude-dependent std (compare two latitudes)
    diag = []
    for lat_i in (60, 100):
        imp = np.zeros((82, 121, 240))
        imp[2, lat_i, 100] = 1.0
        Lt = B.apply_sqrt_adjoint(imp)
        diag.append(float((Lt ** 2).sum()))
    ratio = np.array(diag) / std_field[2, [60, 100]] ** 2
    assert np.allclose(ratio, 1.0, rtol=1e-8)


# --------------------------------------------------------------------------- #
# torch backend agreement
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA")
def test_torch_letkf_matches_numpy():
    import torch
    from offgrid_da.traditional.torchletkf import TorchLETKF
    obs = make_obs(120, seed=31)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    r = np.random.default_rng(32)
    xb = r.standard_normal((82, 121, 240))
    X = r.standard_normal((6, 82, 121, 240)) * 0.2
    X -= X.mean(0)
    r_diag = r.uniform(1, 4, len(obs["variables"]))
    y = r.normal(0, 2, len(obs["variables"]))
    nb = LETKFNeighborhood(obs["lat"], obs["lon"], 1200.0)
    filt = LETKF(H, y, r_diag, nb, chunk=256)
    xa_np, Xa_np, _ = filt.analyze(xb, X, return_ensemble=True)
    hb = H.forward(xb)
    Yobs = np.stack([H.forward(xb + X[m]) for m in range(6)], axis=-1) - hb[:, None]
    dev = torch.device("cuda:0")
    tf = TorchLETKF(nb, y, r_diag, dev, chunk=256)
    xa_t, Xa_t, _ = tf.analyze(xb, X, Yobs, hb)
    assert np.allclose(xa_np, xa_t, rtol=0, atol=1e-9)
    assert np.allclose(Xa_np, Xa_t, rtol=0, atol=1e-9)
    import torch
    from offgrid_da.traditional.torchbackend import (
        TorchBackgroundError, TorchObsOperator, TorchThreeDVar)
    dev = torch.device("cuda:0")
    B = make_bmodel()
    tb = TorchBackgroundError(B, dev)
    v = rng.standard_normal((82, 121, 240))
    a = B.apply_sqrt(v)
    b = tb.apply_sqrt(torch.as_tensor(v, device=dev)).cpu().numpy()
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
    obs = make_obs(80, seed=17)
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    th = TorchObsOperator(H, dev)
    xb = rng.standard_normal((82, 121, 240)) * 0.2
    r_diag = np.full(len(obs["variables"]), 4.0)
    s_np = ThreeDVar(B, H, 1 / r_diag, xb, obs["values"], tol=1e-6, max_iter=120)
    xa_np, _, d_np = s_np.minimize()
    s_t = TorchThreeDVar(tb, th, 1 / r_diag, xb, obs["values"], tol=1e-6, max_iter=120)
    xa_t, _, d_t = s_t.minimize()
    xa_t = xa_t.cpu().numpy()
    assert np.allclose(xa_np, xa_t, rtol=1e-6, atol=1e-7)
