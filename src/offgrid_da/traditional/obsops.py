"""Observation operator for the four directly assimilated surface variables.

H maps the 82-channel physical state to METAR observation values using the same
periodic bilinear interpolation as offgrid_da.data.alignment (canonical grid:
latitude descending 90..-90, longitude 0..358.5 with wrap). H is linear; its
adjoint scatters observation-space values back onto the grid.

Variable mapping follows offgrid_da.data.metar_multivar.SPECS (never hand-written):
METAR var 0=T2M->ch2, 1=U10->ch0, 2=V10->ch1, 4=MSLP->ch3. Dewpoint (var 3) is
NOT assimilated by the traditional methods.
"""
from __future__ import annotations

import numpy as np

from ..data.metar_multivar import SPECS

ASSIMILATED_VARIABLES = (0, 1, 2, 4)
NLAT, NLON = 121, 240
DLAT, DLON = 1.5, 1.5


class SurfaceObsOperator:
    """Bilinear H for surface-channel observations at fixed station locations.

    Parameters
    ----------
    variables : int array [p]   METAR variable ids (subset of 0,1,2,4)
    lat, lon  : float array [p] station coordinates (lon in any convention)
    """

    def __init__(self, variables, lat, lon):
        variables = np.asarray(variables, dtype=np.int64)
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.mod(np.asarray(lon, dtype=np.float64), 360.0)
        if not np.isin(variables, ASSIMILATED_VARIABLES).all():
            raise ValueError("Traditional v1 assimilates only T2M/U10/V10/MSLP (vars 0,1,2,4)")
        if lat.shape != lon.shape or lat.shape != variables.shape:
            raise ValueError("observation arrays must be aligned")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("nonfinite observation location")
        self.variables = variables
        self.lat, self.lon = lat, lon
        self.p = len(variables)
        self.channels = np.array([SPECS[int(v)]["background_channel"] for v in variables], dtype=np.int64)

        lat_f = np.clip((90.0 - lat) / DLAT, 0.0, NLAT - 1)
        i0 = np.minimum(np.floor(lat_f).astype(np.int64), NLAT - 2)
        i1 = i0 + 1
        lw = lat_f - i0
        lon_f = lon / DLON
        j0 = np.mod(np.floor(lon_f).astype(np.int64), NLON)
        j1 = np.mod(j0 + 1, NLON)
        jw = lon_f - np.floor(lon_f)
        self.i0, self.i1, self.j0, self.j1 = i0, i1, j0, j1
        self.w00 = (1 - lw) * (1 - jw)
        self.w01 = (1 - lw) * jw
        self.w10 = lw * (1 - jw)
        self.w11 = lw * jw
        # flat indices into the 82*121*240 state vector
        base = self.channels * (NLAT * NLON)
        self.idx00 = base + i0 * NLON + j0
        self.idx01 = base + i0 * NLON + j1
        self.idx10 = base + i1 * NLON + j0
        self.idx11 = base + i1 * NLON + j1

    def __len__(self):
        return self.p

    def forward(self, state):
        """state [82,121,240] (or [...,82,121,240]) -> H(state) [...,p]."""
        state = np.asarray(state, dtype=np.float64)
        flat = state.reshape(state.shape[:-3] + (-1,))
        out = (self.w00 * flat[..., self.idx00] + self.w01 * flat[..., self.idx01]
               + self.w10 * flat[..., self.idx10] + self.w11 * flat[..., self.idx11])
        return out

    def adjoint(self, values):
        """values [...,p] -> H^T(values) [...,82,121,240]."""
        values = np.asarray(values, dtype=np.float64)
        lead = values.shape[:-1]
        flat = np.zeros(lead + (82 * NLAT * NLON,), dtype=np.float64)
        v = values.reshape(-1, self.p) if lead else values[None]
        f = flat.reshape(-1, 82 * NLAT * NLON)
        for idx, w in ((self.idx00, self.w00), (self.idx01, self.w01),
                       (self.idx10, self.w10), (self.idx11, self.w11)):
            np.add.at(f.T, idx, (v * w).T)
        return flat.reshape(lead + (82, NLAT, NLON))

    def tangent_linear(self, dstate):
        return self.forward(dstate)
