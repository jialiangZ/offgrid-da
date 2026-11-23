"""Static background-error covariance B for the full 82-channel state.

B = D sqrt(R82) blockdiag_g(L_h,g)  [same]^T  D = L L^T, PSD by construction.

- D: per-channel std of TRAINING-period centered background errors (physical units).
- R82: 82x82 cross-channel correlation matrix of training-period centered errors,
  area-weighted pooled over grid points and cycles, shrunk toward identity:
  R <- (1-alpha) R + alpha I. sqrt via eigendecomposition (numerical negative
  eigenvalues clipped to 0). Carries ALL vertical, cross-variable and
  surface-upper-air coupling.
- L_h,g: normalized spherical-harmonic horizontal correlation sqrt per variable
  group (surface 4 channels; each upper-air variable's 13 levels).

Disclosed assumptions: static climatology; horizontal x (vertical/cross-channel)
separability; homogeneous isotropic horizontal correlation per group; no bias
correction applied (training mean error is stored as a diagnostic only).

No dense 2.38M x 2.38M matrix is ever formed: only 82x82 matrices and spectral
operators. apply_sqrt / apply_sqrt_adjoint give L and L^T actions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.full_state_data import CHANNELS
from .spherical import SphericalCorrelation

# variable groups: surface (4 ch) + 6 upper-air variables (13 levels each)
GROUPS = [("surface", list(range(4)))] + [
    (name, list(range(4 + 13 * k, 4 + 13 * (k + 1))))
    for k, name in enumerate(["geopotential", "u_wind", "v_wind", "temperature",
                              "specific_humidity", "vertical_velocity"])]
GROUP_OF_CHANNEL = np.zeros(82, dtype=np.int64)
for _g, (_name, _ix) in enumerate(GROUPS):
    GROUP_OF_CHANNEL[_ix] = _g


class BackgroundErrorModel:
    def __init__(self, std, corr_sqrt, group_lengths_km, bias=None, alpha=None,
                 nmax=80, cache_dir=None):
        std = np.asarray(std, dtype=np.float64)
        self.corr_sqrt = np.asarray(corr_sqrt, dtype=np.float64)
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)
        self.alpha = alpha
        self.group_lengths_km = [float(x) for x in group_lengths_km]
        if std.shape == (82,):
            self.std = std
            self.std_field = std[:, None, None]
        elif std.shape == (82, 121):
            # zonal amplitude (training-period latitude-dependent error std)
            self.std = std.mean(axis=1)
            self.std_field = std[:, :, None]
        else:
            raise ValueError("std must be [82] or [82,121]")
        if self.corr_sqrt.shape != (82, 82):
            raise ValueError("bad B parameter shapes")
        if len(self.group_lengths_km) != len(GROUPS):
            raise ValueError("one length scale per variable group required")
        self.operators = [SphericalCorrelation(l, nmax=nmax, cache_dir=cache_dir)
                          for l in self.group_lengths_km]
        self.diagnostics = {}

    # ---- L actions ---------------------------------------------------------
    def _horizontal(self, fields, adjoint=False):
        out = np.empty_like(fields)
        for g, (_, ix) in enumerate(GROUPS):
            op = self.operators[g]
            out[ix] = op.apply_adjoint(fields[ix]) if adjoint else op.apply(fields[ix])
        return out

    def apply_sqrt(self, v):
        """v [82,121,240] -> L v (physical units)."""
        v = np.asarray(v, dtype=np.float64)
        w = self._horizontal(v)
        u = (self.corr_sqrt @ w.reshape(82, -1)).reshape(82, 121, 240)
        return self.std_field * u

    def apply_sqrt_adjoint(self, y):
        """y [82,121,240] -> L^T y."""
        y = np.asarray(y, dtype=np.float64)
        u = self.std_field * y
        w = (self.corr_sqrt.T @ u.reshape(82, -1)).reshape(82, 121, 240)
        return self._horizontal(w, adjoint=True)

    # ---- serialization -----------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, std=self.std, std_field=self.std_field, corr_sqrt=self.corr_sqrt, bias=self.bias,
            group_lengths_km=np.array(self.group_lengths_km),
            alpha=np.array(-1.0 if self.alpha is None else self.alpha),
            channel_names=np.array(CHANNELS))

    @classmethod
    def load(cls, path, nmax=80, cache_dir=None):
        with np.load(path, allow_pickle=False) as z:
            if list(z["channel_names"]) != CHANNELS:
                raise ValueError("B channel order mismatch")
            alpha = float(z["alpha"])
            return cls(z["std"], z["corr_sqrt"], z["group_lengths_km"],
                       bias=z["bias"], alpha=None if alpha < 0 else alpha,
                       nmax=nmax, cache_dir=cache_dir)

    @classmethod
    def from_statistics(cls, path, lengths_km, alpha, nmax=80, cache_dir=None,
                        zonal_std=True, std_scale=1.0):
        """Build B from saved raw statistics (std, corr, bias) + tuned hyperparameters.

        zonal_std: use the training-period latitude-dependent error std (default)
        instead of the single pooled scalar per channel. This preserves the
        observed polar amplification of background error. std_scale multiplies the
        amplitude (validation-tuned).
        """
        with np.load(path, allow_pickle=False) as z:
            if list(z["channel_names"]) != CHANNELS:
                raise ValueError("B channel order mismatch")
            std, corr, bias = z["std"], z["corr"], z["bias"]
            std_lat = z["std_lat"] if "std_lat" in z.files else None
        cs, clipped, min_eig = corr_sqrt_psd(shrink_corr(corr, alpha))
        if zonal_std and std_lat is not None:
            std_used = std_lat * float(std_scale)
        else:
            std_used = std * float(std_scale)
        model = cls(std_used, cs, lengths_km, bias=bias, alpha=alpha,
                    nmax=nmax, cache_dir=cache_dir)
        model.diagnostics = {"alpha": float(alpha), "clipped_eigenvalues": clipped,
                             "min_eigenvalue_after_shrink": min_eig,
                             "zonal_std": bool(zonal_std and std_lat is not None),
                             "std_scale": float(std_scale)}
        return model

    def with_lengths(self, group_lengths_km, cache_dir=None, nmax=80):
        return BackgroundErrorModel(self.std, self.corr_sqrt, group_lengths_km,
                                    bias=self.bias, alpha=self.alpha,
                                    nmax=nmax, cache_dir=cache_dir)

    def with_corr(self, corr_sqrt, alpha=None, cache_dir=None, nmax=80):
        return BackgroundErrorModel(self.std, corr_sqrt, self.group_lengths_km,
                                    bias=self.bias, alpha=alpha,
                                    nmax=nmax, cache_dir=cache_dir)


def fit_statistics(error_samples, latitude_weights):
    """Fit D, R82, bias from training-period error samples (single pass).

    error_samples: iterable of [82,121,240] arrays e = x_b - x_ref (physical).
    latitude_weights: [121] area weights (cos lat).
    Returns dict with mean (bias), std, corr (82x82), n_cycles.
    Uses pooled cross-moments: cov = E[e e^T] - E[e]E[e]^T (area-weighted).
    """
    w = np.asarray(latitude_weights, dtype=np.float64)
    wf = np.broadcast_to(w[:, None], (121, 240)).reshape(-1)
    wsum_per_cycle = float(w.sum() * 240)
    n = 0
    s1 = np.zeros(82)
    s1_lat = np.zeros((82, 121))
    s2_lat = np.zeros((82, 121))
    sxy = np.zeros((82, 82))
    for e in error_samples:
        e = np.asarray(e, dtype=np.float64)
        flat = e.reshape(82, -1)
        s1 += flat @ wf
        s1_lat += (e * w[None, :, None]).sum(axis=2)
        s2_lat += (e * e * w[None, :, None]).sum(axis=2)
        sxy += (flat * wf) @ flat.T
        n += 1
    if n == 0:
        raise ValueError("no error samples")
    wsum = wsum_per_cycle * n
    mean = s1 / wsum
    cov = sxy / wsum - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    var = np.diag(cov)
    if not (var > 0).all():
        raise ValueError("nonpositive error variance")
    d = np.sqrt(var)
    corr = cov / np.outer(d, d)
    # zonal (latitude-dependent) error std, area-weighted within each latitude
    wlat = w * 240.0 * n
    mean_lat = s1_lat / wlat[None, :]
    var_lat = s2_lat / wlat[None, :] - mean_lat ** 2
    var_lat = np.maximum(var_lat, 0.0)
    std_lat = np.sqrt(var_lat)
    return {"bias": mean, "std": d, "std_lat": std_lat, "corr": corr, "n_cycles": n}


def shrink_corr(corr, alpha):
    """(1-alpha) R + alpha I; PSD-preserving shrinkage toward identity."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha in [0,1]")
    return (1 - alpha) * corr + alpha * np.eye(82)


def corr_sqrt_psd(corr):
    """Symmetric PSD square root via eigendecomposition (clip numerical negatives)."""
    corr = (corr + corr.T) / 2
    w, V = np.linalg.eigh(corr)
    clipped = int((w < -1e-10).sum())
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.T, clipped, float(w.min())
