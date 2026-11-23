"""Isotropic horizontal correlation on the sphere via a spherical-harmonic spectrum.

The operator is built as L_h = S diag(sqrt(s)) A with synthesis S exactly the
Euclidean transpose of analysis A, so L_h is symmetric positive semi-definite by
construction for any nonnegative spectrum s(n). The spectrum is Gaussian in
total wavenumber, s(n) = exp(-n(n+1) l^2 / (2 R_E^2)), truncated at n = N.

Conventions and disclosed approximations:
- fully normalized associated Legendre functions (no Condon-Shortley phase);
- the discrete longitude sum is exact (nlon > 2N); the latitude "quadrature" is
  the plain grid sum (no area weights inside the operator), which keeps the
  kernel a pure function of great-circle distance via the addition theorem but
  makes the transform only approximately unitary; the residual aliasing at
  N=80 on 121 latitudes is small and documented;
- the raw operator diagonal is not exactly 1; we normalize rows so that
  L_norm L_norm^T has unit diagonal (a correlation operator). The effective
  e-folding length is measured numerically (diagnostics), not assumed.

L_norm = diag(d^-1/2) L_h with d_i = (L_h L_h^T)_ii (latitude-only by zonal
symmetry). Adjoint: L_norm^T = L_h diag(d^-1/2).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import sph_harm_y

R_EARTH_KM = 6371.0
NLAT, NLON = 121, 240


def _legendre_cache_path(cache_dir, nmax):
    key = hashlib.sha256(f"normalized_legendre_v1_{nmax}_{NLAT}".encode()).hexdigest()[:16]
    return Path(cache_dir) / f"legendre_{key}.npz"


def normalized_legendre(nmax: int, cache_dir=None) -> np.ndarray:
    """P[m, i, n] fully normalized P_n^m(sin lat_i), n=m..nmax (else 0).

    lat_i = 90 - 1.5 i degrees. Shape (nmax+1, NLAT, nmax+1).
    """
    if cache_dir is not None:
        path = _legendre_cache_path(cache_dir, nmax)
        if path.exists():
            with np.load(path) as z:
                return z["P"]
    lat = np.deg2rad(np.linspace(90.0, -90.0, NLAT))
    theta = np.pi / 2 - lat  # colatitude
    P = np.zeros((nmax + 1, NLAT, nmax + 1), dtype=np.float64)
    for n in range(nmax + 1):
        m = np.arange(n + 1)[:, None]
        # sph_harm_y is fully normalized and includes the Condon-Shortley
        # phase (-1)^m; at azimuth 0 it is real. Remove the CS phase.
        Y = sph_harm_y(n, m, theta[None, :], 0.0).real
        P[: n + 1, :, n] = Y * ((-1.0) ** m)
    if cache_dir is not None:
        path = _legendre_cache_path(cache_dir, nmax)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, P=P)
    return P


class SphericalCorrelation:
    """Square-root horizontal correlation operator for one length scale.

    apply(fields)    : fields [C,121,240] -> L_norm fields   (L_norm = sqrt of correlation)
    apply_adjoint(y) : y [C,121,240] -> L_norm^T y
    """

    def __init__(self, length_km: float, nmax: int = 80, cache_dir=None):
        if length_km <= 0:
            raise ValueError("length_km must be positive")
        self.length_km = float(length_km)
        self.nmax = int(nmax)
        self.P = normalized_legendre(self.nmax, cache_dir)  # [m, i, n]
        n = np.arange(self.nmax + 1)
        self.spectrum = np.exp(-n * (n + 1) * self.length_km ** 2 / (2 * R_EARTH_KM ** 2))
        self.sqrt_spectrum = np.sqrt(self.spectrum)
        self._m0 = np.arange(1, self.nmax + 1)
        # diagonal of L_h L_h^T (latitude-only); computed once via ring impulses
        self._diag = self._compute_diagonal()
        self._invsqrt_diag = 1.0 / np.sqrt(self._diag)

    # ---- core transforms -------------------------------------------------
    def _analysis(self, fields):
        """fields [C,121,240] -> coef [C, nmax+1, nmax+1] (n, m)."""
        F = np.fft.rfft(fields, axis=-1)[..., : self.nmax + 1] / NLON  # [C, i, m]
        # coef[c, n, m] = sum_i P[m, i, n] F[c, i, m]  (batched BLAS over m)
        coef = np.matmul(self.P.transpose(0, 2, 1), F.transpose(2, 1, 0))  # [m, n, c]
        return coef.transpose(2, 1, 0)

    def _synthesis(self, coef):
        """coef [C, n, m] -> fields [C,121,240] (Euclidean transpose of _analysis)."""
        # G[c, i, m] = sum_n P[m, i, n] coef[c, n, m]
        G = np.matmul(self.P, coef.transpose(2, 1, 0))  # [m, i, c]
        G = G.transpose(2, 1, 0)  # [c, i, m]
        spec = np.zeros(G.shape[:-1] + (NLON // 2 + 1,), dtype=np.complex128)
        spec[..., 0] = G[..., 0] * NLON
        spec[..., 1:self.nmax + 1] = G[..., 1:] * (NLON / 2)
        return np.fft.irfft(spec, n=NLON, axis=-1)

    def _raw_apply(self, fields):
        coef = self._analysis(fields)
        coef = coef * self.sqrt_spectrum[None, :, None]
        return self._synthesis(coef)

    def _compute_diagonal(self):
        # zonal symmetry: diagonal depends on latitude only. Apply L_h^2 to a
        # longitude delta at each latitude and read the same point.
        impulses = np.zeros((NLAT, NLAT, NLON), dtype=np.float64)
        impulses[np.arange(NLAT), np.arange(NLAT), 0] = 1.0
        twice = self._raw_apply(self._raw_apply(impulses))
        d = twice[np.arange(NLAT), np.arange(NLAT), 0]
        if not (np.isfinite(d).all() and (d > 0).all()):
            raise ValueError("nonpositive correlation diagonal")
        return d

    # ---- public API -------------------------------------------------------
    def apply(self, fields):
        fields = np.asarray(fields, dtype=np.float64)
        out = self._raw_apply(fields)
        return out * self._invsqrt_diag[None, :, None]

    def apply_adjoint(self, y):
        y = np.asarray(y, dtype=np.float64)
        return self._raw_apply(y * self._invsqrt_diag[None, :, None])

    def correlation_kernel(self, lat0=45.0, max_km=4000.0, npts=81):
        """Diagnostic: correlation of a point at (lat0, 0) with points eastward."""
        delta = np.zeros((1, NLAT, NLON))
        i0 = int(round((90.0 - lat0) / 1.5))
        delta[0, i0, 0] = 1.0
        field = self.apply(self.apply_adjoint(delta))[0]  # L L^T delta = correlation row
        d = np.linspace(0.0, max_km, npts)
        lons = np.rad2deg(d / R_EARTH_KM)
        j = np.mod(np.round(lons / 1.5).astype(int), NLON)
        return d, field[i0, j] / field[i0, 0]
