"""Local Ensemble Transform Kalman Filter (LETKF) on the full 82-channel state.

True LETKF: flow-dependent perturbations come from ensemble members propagated
by the forecast model (see ensemble.py / forecast.py); the analysis is computed
per grid point with only nearby observations, using the ensemble-space form of
the ETKF update (Hunt et al. 2007; equivalent to the p x p form, verified against
analytic Kalman updates and pyPDAF in tests):

    Y~ = rho * (H X_m - H x_b) / sigma        (localization-weighted obs anomalies)
    d~ = rho * (y - H x_b) / sigma
    A  = (k-1) I + Y~^T Y~                     (k x k)
    b  = Y~^T d~
    A  = U diag(lam) U^T
    w_mean = U diag(1/lam) U^T b               (mean update weights)
    W'     = sqrt(k-1) U diag(1/sqrt(lam)) U^T (perturbation transform)
    x_a    = x_b + X w_mean ;  X_a = X W'

Localization: Gaspari-Cohn R-localization. rho(d) with cutoff distance r_loc
(rho=0 for d >= r_loc; the GC half-width c = r_loc/2). Observation error is
inflated by 1/rho^2, i.e. rows of Y~ and d~ are scaled by rho. Each grid point
is analyzed with its own observation neighborhood, so analysis increments are
spatially local by construction.

Grid points are processed in vectorized batches (padded neighborhoods, batched
eigh), never forming any state-space covariance matrix.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

R_EARTH_KM = 6371.0
NLAT, NLON = 121, 240


def unit_xyz(lat, lon):
    la = np.deg2rad(np.asarray(lat, dtype=np.float64))
    lo = np.deg2rad(np.mod(np.asarray(lon, dtype=np.float64), 360.0))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def gaspari_cohn(d_km, cutoff_km):
    """GC correlation with rho=0 at d >= cutoff_km (half-width c = cutoff/2)."""
    r = np.asarray(d_km, dtype=np.float64) / (cutoff_km / 2.0)
    rho = np.zeros_like(r)
    a = r <= 1.0
    b = (r > 1.0) & (r < 2.0)
    ra, rb = r[a], r[b]
    rho[a] = 1 - (5 / 3) * ra ** 2 + (5 / 8) * ra ** 3 + 0.5 * ra ** 4 - 0.25 * ra ** 5
    rho[b] = (4 - 5 * rb + (5 / 3) * rb ** 2 + (5 / 8) * rb ** 3 - 0.5 * rb ** 4
              + (1 / 12) * rb ** 5 - (2 / 3) / rb)
    return np.clip(rho, 0.0, 1.0)


def ensemble_space_update(Yl, dl, k):
    """Core ETKF/LETKF ensemble-space update (batched).

    Yl [G,P,k] localization-weighted obs-space anomalies / sigma,
    dl [G,P]   localization-weighted innovations / sigma.
    Returns (wmean [G,k], Wprime [G,k,k]) with
        A = (k-1)I + Yl^T Yl = U lam U^T
        wmean = U lam^-1 U^T (Yl^T dl)
        Wprime = sqrt(k-1) U lam^-1/2 U^T
    """
    G = Yl.shape[0]
    eye = np.eye(k)
    A = (k - 1.0) * eye[None] + np.einsum("gqm,gqn->gmn", Yl, Yl, optimize=True)
    b = np.einsum("gqm,gq->gm", Yl, dl, optimize=True)
    lam, U = np.linalg.eigh(A)
    lam = np.clip(lam, 1e-12, None)
    Utb = np.einsum("gml,gm->gl", U, b, optimize=True)
    wmean = np.einsum("gml,gl->gm", U, Utb / lam, optimize=True)
    Wp = np.sqrt(k - 1.0) * np.einsum("gml,gl,gnl->gmn", U, 1.0 / np.sqrt(lam), U, optimize=True)
    return wmean, Wp


class LETKFNeighborhood:
    """Per-grid-point observation indices and GC weights for one cutoff radius.

    cutoff_km=None (or <=0) selects the global no-localization mode: every grid
    point uses every observation with weight 1. That mode is the ensemble-space
    ETKF, which is analytically equivalent to PDAF's ETKF/ESTKF with diagonal R
    and is used for the independent pyPDAF cross-check.
    """

    def __init__(self, obs_lat, obs_lon, cutoff_km):
        self.cutoff_km = None if cutoff_km is None or cutoff_km <= 0 else float(cutoff_km)
        latg = np.linspace(90.0, -90.0, NLAT)
        long = np.arange(NLON) * 1.5
        glat, glon = np.meshgrid(latg, long, indexing="ij")
        self.grid_xyz = unit_xyz(glat.ravel(), glon.ravel())
        obs_xyz = unit_xyz(obs_lat, obs_lon)
        self.p = len(obs_lat)
        if self.p == 0:
            self.indices = [np.zeros(0, dtype=np.int64) for _ in range(NLAT * NLON)]
            self.weights = [np.zeros(0) for _ in range(NLAT * NLON)]
            return
        if self.cutoff_km is None:
            all_idx = np.arange(self.p, dtype=np.int64)
            self.indices = [all_idx for _ in range(NLAT * NLON)]
            self.weights = [np.ones(self.p) for _ in range(NLAT * NLON)]
            return
        tree = cKDTree(obs_xyz)
        chord = 2.0 * np.sin(min(self.cutoff_km / R_EARTH_KM, np.pi) / 2.0)
        lists = tree.query_ball_point(self.grid_xyz, chord)
        self.indices, self.weights = [], []
        for j, idx in enumerate(lists):
            idx = np.asarray(idx, dtype=np.int64)
            if len(idx) == 0:
                self.indices.append(idx)
                self.weights.append(np.zeros(0))
                continue
            dot = np.clip(obs_xyz[idx] @ self.grid_xyz[j], -1.0, 1.0)
            d = 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip((1 - dot) / 2, 0, 1)))
            rho = gaspari_cohn(d, self.cutoff_km)
            keep = rho > 0
            self.indices.append(idx[keep])
            self.weights.append(rho[keep])


class LETKF:
    def __init__(self, obs_operator, obs_values, r_diag, neighborhood, chunk=256):
        self.H = obs_operator
        self.y = np.asarray(obs_values, dtype=np.float64)
        self.r_diag = np.asarray(r_diag, dtype=np.float64)
        self.nb = neighborhood
        self.chunk = int(chunk)
        if self.r_diag.shape != (len(self.H),) or not (self.r_diag > 0).all():
            raise ValueError("R must be positive diagonal matching observations")

    def analyze(self, background, perturbations, return_ensemble=False):
        """background [82,H,W]; perturbations [k,82,H,W] (centered, inflated).

        Returns analysis [82,H,W] (+ analysis perturbations [k,82,H,W] and
        diagnostics if return_ensemble).
        """
        t0 = time.perf_counter()
        xb = np.asarray(background, dtype=np.float64)
        X = np.asarray(perturbations, dtype=np.float64)
        k = X.shape[0]
        if k < 2:
            raise ValueError("LETKF needs at least 2 members")
        diag = {"wall_seconds": 0.0, "k": k, "local_obs_max": 0,
                "termination": "ok"}
        if len(self.H) == 0 or self.nb.p == 0:
            diag.update(termination="no_observations", wall_seconds=time.perf_counter() - t0)
            if return_ensemble:
                return xb.copy(), X.copy(), diag
            return xb.copy()

        hb = self.H.forward(xb)
        # obs-space anomalies [p, k]; ensemble mean in obs space == hb (centered X)
        Y = np.stack([self.H.forward(xb + X[m]) for m in range(k)], axis=-1) - hb[:, None]
        innov = self.y - hb
        sigma = np.sqrt(self.r_diag)
        Ys = Y / sigma[:, None]
        ds = innov / sigma

        analysis = xb.copy()
        # points with no local observations keep the prior perturbations
        Xa = X.copy() if return_ensemble else None
        flat_inc = np.zeros(82 * NLAT * NLON)
        counts = np.array([len(ix) for ix in self.nb.indices])
        diag["local_obs_max"] = int(counts.max())
        order = np.argsort(-counts, kind="stable")  # dense neighborhoods first, less padding
        for start in range(0, len(order), self.chunk):
            js = order[start:start + self.chunk]
            G = len(js)
            P = max(int(counts[j]) for j in js)
            if P == 0:
                continue
            idx = np.zeros((G, P), dtype=np.int64)
            rho = np.zeros((G, P))
            for a, j in enumerate(js):
                n = len(self.nb.indices[j])
                idx[a, :n] = self.nb.indices[j]
                rho[a, :n] = self.nb.weights[j]
            Yl = Ys[idx] * rho[..., None]          # [G, P, k]
            dl = ds[idx] * rho                     # [G, P]
            wmean, Wp = ensemble_space_update(Yl, dl, k)
            lat_idx = js // NLON
            lon_idx = js % NLON
            Xloc = X[:, :, lat_idx, lon_idx].transpose(2, 1, 0)  # [G, 82, k]
            inc = np.einsum("gcm,gm->gc", Xloc, wmean, optimize=True)
            # scatter increments channel-major
            flat_inc.reshape(82, NLAT * NLON)[:, js] = inc.T
            if return_ensemble:
                Xaloc = np.einsum("gcm,gml->gcl", Xloc, Wp, optimize=True)
                Xa[:, :, lat_idx, lon_idx] = Xaloc.transpose(2, 1, 0)
        analysis = xb + flat_inc.reshape(82, NLAT, NLON)
        diag["wall_seconds"] = time.perf_counter() - t0
        if return_ensemble:
            return analysis, Xa, diag
        return analysis
